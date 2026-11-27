"""AMP selection, including bfloat16 (no GradScaler)."""
import torch

from htrmb_ft.engine import autocast_ctx, ctc_loss
from htrmb_ft.model import ModelConfig, build_model
from htrmb_ft.utils import resolve_amp


def test_resolve_amp_bf16_never_uses_scaler():
    dtype, use_scaler = resolve_amp("bf16", torch.device("cpu"))
    assert dtype == torch.bfloat16 and use_scaler is False
    assert resolve_amp("off", torch.device("cpu")) == (None, False)
    assert resolve_amp("auto", torch.device("cpu")) == (None, False)
    assert resolve_amp("fp16", torch.device("cpu")) == (None, False)


def test_bf16_cpu_forward_backward_and_ctc():
    """Explicit --amp bf16 is honoured on CPU; CTC stays in float32; no GradScaler is involved."""
    torch.manual_seed(0)
    model = build_model(20, ModelConfig(depth=1, img_width=256, bilstm_layers=1)).train()
    images = torch.rand(2, 1, 64, 256)
    dtype, use_scaler = resolve_amp("bf16", torch.device("cpu"))
    assert use_scaler is False
    with autocast_ctx(torch.device("cpu"), dtype):
        logits = model(images)
    assert logits.dtype == torch.bfloat16
    loss = ctc_loss(logits, torch.randint(1, 20, (8,), dtype=torch.int32),
                    torch.tensor([3, 5], dtype=torch.int32))
    assert loss.dtype == torch.float32
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
