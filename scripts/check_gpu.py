#!/usr/bin/env python
"""Print a short report on the GPU, the PyTorch build, and (if installed) mamba-ssm.

    python scripts/check_gpu.py

Exit status 0 if CUDA is available and the build lists the device architecture (or, on CPU, if torch imports).
Exit status 2 if CUDA is available but the build does not list this GPU's architecture (the usual cause of
'no kernel image is available').
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    print("python", sys.version.split()[0], sys.executable)
    if shutil.which("nvidia-smi"):
        subprocess.run(["nvidia-smi"], check=False)
    else:
        print("nvidia-smi: not on PATH (no NVIDIA driver, or a CPU-only machine)")

    import torch
    print(f"torch {torch.__version__}  built for CUDA {torch.version.cuda}")
    print(f"cuda available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("No GPU visible to this torch. If you expected one, you almost certainly installed a CPU wheel, "
              "or the driver is missing. See the README.")
        return 0

    name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    arches = torch.cuda.get_arch_list()
    print(f"device: {name}  compute capability {cc[0]}.{cc[1]}")
    print(f"build covers: {arches}")
    tag = f"sm_{cc[0]}{cc[1]}"
    ok_arch = tag in arches or any(a.startswith(tag) for a in arches)
    print(f"build lists {tag}: {ok_arch}")
    if not ok_arch:
        print(f"This wheel was not built for {tag}. A later kernel launch will typically fail with "
              "'no kernel image is available for execution on the device'.\n"
              "For an RTX 5090 (sm_120) install a CUDA 12.8+ wheel (cu130 or cu132), not cu126. See the README.")
        return 2

    x = torch.randn(1024, 1024, device="cuda")
    y = (x @ x).sum()
    torch.cuda.synchronize()
    print(f"matmul ok on {y.device}")

    try:
        from htrmb_ft.mamba2 import mamba_ssm_usable
        usable, why = mamba_ssm_usable()
        print(f"mamba_ssm usable: {usable}  ({why})")
    except Exception as exc:
        print(f"mamba_ssm check skipped: {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
