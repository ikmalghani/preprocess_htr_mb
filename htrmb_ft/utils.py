"""Small shared helpers: seeding, device/AMP selection, atomic saves, EMA."""
from __future__ import annotations

import copy
import os
import random
import sys
import tempfile

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(requested)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")
    return dev


def resolve_amp(mode: str, device: torch.device):
    """Return ``(dtype or None, use_grad_scaler)``.

    * ``auto`` (CUDA): bfloat16 on compute capability >= 8.0 (Ampere and later, including Blackwell),
      float16 + GradScaler on 7.x, off on older GPUs. On CPU, ``auto`` is off.
    * ``bf16``: bfloat16, never uses a GradScaler (safe on Ampere/Ada/Blackwell; also honoured on CPU for tests).
    * ``fp16``: float16 + GradScaler on CUDA; ignored on CPU.
    * ``off``: always full float32.
    """
    if mode == "off":
        return None, False
    if mode not in ("auto", "fp16", "bf16"):
        raise ValueError(f"unknown --amp mode {mode!r}")
    if device.type != "cuda":
        # explicit bf16 is honoured on CPU (used by the tests); auto/fp16 stay off
        return (torch.bfloat16, False) if mode == "bf16" else (None, False)
    cc = torch.cuda.get_device_capability(device)
    if mode == "bf16":
        return torch.bfloat16, False
    if mode == "fp16":
        return torch.float16, True
    # auto
    if cc >= (8, 0) and torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    if cc >= (7, 0):
        return torch.float16, True
    return None, False  # Pascal (e.g. GTX 1050): no tensor cores, fp16 gives no speed-up


def default_num_workers() -> int:
    if sys.platform.startswith("win"):
        return 0
    return min(4, os.cpu_count() or 1)


def atomic_save(obj, path) -> None:
    """torch.save to a temp file in the same folder, then rename (a crash cannot leave a half-written checkpoint)."""
    path = str(path)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", suffix=".tmp")
    os.close(fd)
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


class ModelEma:
    """Exponential moving average of the weights and buffers with the usual warm-up min(decay, (1+n)/(10+n))."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.9999):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: torch.nn.Module, num_updates: int) -> None:
        d = min(self.decay, (1 + num_updates) / (10 + num_updates))
        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src, alpha=1.0 - d)
            else:
                v.copy_(src)
