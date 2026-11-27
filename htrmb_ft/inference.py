"""Rebuild a trained model + its pre-processing from a checkpoint written by train.py."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from . import mamba2, preprocess as pp
from .charset import Charset
from .model import ModelConfig, build_model


def add_model_override_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("overrides (default: the values stored in the checkpoint)")
    g.add_argument("--preprocess", default=None, help="pre-processing chain; must match what the model was trained with")
    g.add_argument("--preprocess-module", default=None)
    g.add_argument("--resize-mode", choices=["stretch", "keep_aspect"], default=None)
    g.add_argument("--mamba-backend", choices=["auto", "mamba_ssm", "torch"], default="auto")
    g.add_argument("--device", default="auto")
    g.add_argument("--amp", choices=["auto", "fp16", "bf16", "off"], default="off",
                   help="inference precision (off = fp32, the safest; the pure-PyTorch Mamba path always scans in fp32)")


def load_checkpoint(path, args):
    """Return dict(model, charset, pipeline, cfg, height, width, resize_mode, ck)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "state_dict_ema" not in ck or "chars" not in ck:
        raise KeyError(f"{path} is not a checkpoint written by train.py (expected 'state_dict_ema' and 'chars'). "
                       "Official HTR-MB checkpoints use another character set; fine-tune first.")
    cfg = ck.get("config", {})
    mcfg = ModelConfig(**ck["model_config"])
    pp.load_extra_methods(args.preprocess_module or cfg.get("preprocess_module"))
    spec = args.preprocess if args.preprocess is not None else cfg.get("preprocess", "none")
    mamba2.set_backend(mamba2.resolve_backend(args.mamba_backend))
    charset = Charset(ck["chars"])
    model = build_model(charset.nb_cls, mcfg)
    model.load_state_dict(ck["state_dict_ema"])
    return dict(model=model, charset=charset, pipeline=pp.Pipeline(spec), cfg=cfg, height=mcfg.img_height,
                width=mcfg.img_width, resize_mode=args.resize_mode or cfg.get("resize_mode", "stretch"), ck=ck,
                preprocess=spec)
