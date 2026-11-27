#!/usr/bin/env python
"""Check that htrmb_ft.model is numerically equivalent to the upstream HTR-MB model.

Clones https://github.com/FilippoBotti/HTR-MB at a pinned commit into a temporary folder (nothing from upstream is
stored in this project), imports its ``model.HTR_VT`` with ``mamba_ssm.Mamba2`` replaced by this project's pure-PyTorch
Mamba-2 (so no GPU or CUDA build is needed), copies the upstream state_dict into our model and compares

  1. the parameter names and shapes (state_dict keys),
  2. the fixed positional embedding,
  3. the forward output (eval mode) on random images.

Needs: git, network access, and ``pip install timm einops`` (upstream imports them).
Usage:  python scripts/verify_against_upstream.py [--commit SHA] [--upstream-dir PATH]
"""
import argparse
import subprocess
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from htrmb_ft import mamba2 as ours_mamba  # noqa: E402
from htrmb_ft.model import HTRMB, ModelConfig  # noqa: E402

REPO = "https://github.com/FilippoBotti/HTR-MB"
PINNED = "e68248e81d8436bccdc7a5daf67bddc70da8e0a5"  # "Update readme", the commit this project was written against


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", default=PINNED)
    ap.add_argument("--upstream-dir", default=None, help="an existing checkout (skips cloning)")
    ap.add_argument("--nb-cls", type=int, default=70)
    ap.add_argument("--width", type=int, default=256)
    args = ap.parse_args()

    if args.upstream_dir:
        up = Path(args.upstream_dir)
    else:
        up = Path(tempfile.mkdtemp(prefix="htrmb_upstream_"))
        subprocess.run(["git", "clone", "-q", REPO, str(up)], check=True)
        subprocess.run(["git", "-C", str(up), "checkout", "-q", args.commit], check=True)
    print("upstream:", up)

    # upstream does `from mamba_ssm import Mamba2`; give it our pure-PyTorch layer instead
    fake = types.ModuleType("mamba_ssm")
    fake.Mamba2 = ours_mamba.Mamba2Torch
    sys.modules["mamba_ssm"] = fake
    sys.path.insert(0, str(up))
    from model import HTR_VT  # noqa: E402  (upstream package)

    uargs = types.SimpleNamespace(architecture="bidimamba", head_type="bilstm", depth=4, drop_path=0.0,
                                  mamba_single_direction=False, use_shuffle=False,
                                  bilstm_hidden_dim=512, bilstm_num_layers=2, bilstm_dropout=0.1)
    torch.manual_seed(0)
    theirs = HTR_VT.create_model(nb_cls=args.nb_cls, img_size=[64, args.width], args=uargs).eval()
    ours = HTRMB(args.nb_cls, ModelConfig(img_width=args.width)).eval()

    ts, os_ = theirs.state_dict(), ours.state_dict()
    only_t, only_o = sorted(set(ts) - set(os_)), sorted(set(os_) - set(ts))
    shape_bad = [k for k in set(ts) & set(os_) if ts[k].shape != os_[k].shape]
    print(f"tensors: upstream {len(ts)}, ours {len(os_)}; only upstream {only_t}; only ours {only_o}; shape mismatches {shape_bad}")
    ok = not (only_t or only_o or shape_bad)

    pos_diff = float((ts["pos_embed"] - os_["pos_embed"]).abs().max())
    print(f"max |pos_embed difference| (both freshly built, no weights copied): {pos_diff:.3e}")
    ok &= pos_diff < 1e-6

    ours.load_state_dict(ts, strict=True)
    x = torch.rand(3, 1, 64, args.width)
    with torch.no_grad():
        a, b = theirs(x), ours(x)
    diff = float((a - b).abs().max())
    print(f"forward output shape {tuple(a.shape)} vs {tuple(b.shape)}; max |difference| = {diff:.3e}")
    ok &= a.shape == b.shape and diff < 1e-4
    n_t = sum(p.numel() for p in theirs.parameters() if p.requires_grad)
    n_o = sum(p.numel() for p in ours.parameters() if p.requires_grad)
    print(f"trainable parameters: upstream {n_t:,}  ours {n_o:,}")
    ok &= n_t == n_o
    print("RESULT:", "EQUIVALENT" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
