"""Command-line / YAML configuration.

Every option can be given on the command line or in a YAML file (``--config file.yaml``; keys are the option names with
underscores, e.g. ``batch_size: 8``). Command-line values override the YAML file, which overrides the built-in defaults.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from .datasets import DATASETS, DEFAULT_COLUMNS, DEFAULT_ROOTS, canonical_dataset
from .utils import default_num_workers


def _cli_has(argv, flag: str) -> bool:
    return any(a == flag or a.startswith(flag + "=") for a in argv)


def apply_dataset_defaults(args: argparse.Namespace, argv: list[str]) -> argparse.Namespace:
    """Fill dataset-specific defaults without overriding explicit CLI flags.

    YAML configs still carry the RxHandBD ``data_root`` / column names; passing ``--dataset docbd`` switches those
    unless the user also set ``--data-root`` / ``--image-col`` / ``--text-col``.
    """
    args.dataset = canonical_dataset(getattr(args, "dataset", "rxhandbd"))
    rx_root, rx_cols = DEFAULT_ROOTS["rxhandbd"], DEFAULT_COLUMNS["rxhandbd"]
    if args.dataset != "rxhandbd":
        if not _cli_has(argv, "--data-root") and args.data_root == rx_root:
            args.data_root = DEFAULT_ROOTS[args.dataset]
        if not _cli_has(argv, "--image-col") and args.image_col == rx_cols[0]:
            args.image_col = DEFAULT_COLUMNS[args.dataset][0]
        if not _cli_has(argv, "--text-col") and args.text_col == rx_cols[1]:
            args.text_col = DEFAULT_COLUMNS[args.dataset][1]
    return args


def build_train_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Fine-tune HTR-MB (Mamba + BiLSTM handwriting recogniser) on RxHandBD or Doctor's Handwritten Prescription BD.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--config", help="YAML file with option defaults (command line wins)")

    g = p.add_argument_group("data")
    g.add_argument("--dataset", choices=list(DATASETS), default="rxhandbd",
                   help="rxhandbd = RxHandBD (default, unchanged); docbd = prepared Doctor's Handwritten Prescription BD")
    g.add_argument("--data-root", default="data/RxHandBD",
                   help="folder containing the dataset CSVs and image folders (DocBD default: data/DoctorsHandwrittenPrescriptionBD)")
    g.add_argument("--train-csv"); g.add_argument("--val-csv"); g.add_argument("--test-csv")
    g.add_argument("--train-dir"); g.add_argument("--val-dir"); g.add_argument("--test-dir")
    g.add_argument("--image-col", default="Images"); g.add_argument("--text-col", default="Text")
    g.add_argument("--val-fraction", type=float, default=0.10, help="share of the official training set held out for validation")
    g.add_argument("--val-split", choices=["label", "random", "by_label", "official"], default="label",
                   help="label = label-disjoint (no validation word occurs in training; 'by_label' is the old name); "
                        "random = image-level random split (the old default; validation CER is optimistic); "
                        "official = DocBD cleaned official validation folder (not available for RxHandBD)")
    g.add_argument("--split-seed", type=int, default=None,
                   help="seed for the validation split (default: the same as --seed)")
    g.add_argument("--charset-file", help="JSON/text file with the characters to use (default: built from the training labels)")
    g.add_argument("--max-train-samples", type=int, default=0, help="debug: use only N training images (0 = all)")

    g = p.add_argument_group("pre-processing / input")
    g.add_argument("--preprocess", default="none", help="chain of methods joined by '+', e.g. 'clahe+deskew' (see README)")
    g.add_argument("--preprocess-module", help="python file registering extra pre-processing methods")
    g.add_argument("--img-height", type=int, default=64, help="must be 64 for HTR-MB")
    g.add_argument("--img-width", type=int, default=256, help="multiple of 64 (the IAM model used 512)")
    g.add_argument("--resize-mode", choices=["stretch", "keep_aspect"], default="stretch")
    g.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)

    g = p.add_argument_group("model")
    g.add_argument("--depth", type=int, default=4, help="number of BiMamba blocks (4 = published HTR-MB)")
    g.add_argument("--bilstm-hidden", type=int, default=512)
    g.add_argument("--bilstm-layers", type=int, default=2)
    g.add_argument("--bilstm-dropout", type=float, default=0.1)
    g.add_argument("--mamba-backend", choices=["auto", "mamba_ssm", "torch"], default="auto")
    g.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=False,
                   help="recompute block activations in the backward pass (less VRAM, ~30%% slower)")
    g.add_argument("--masking", action=argparse.BooleanOptionalAction, default=True, help="span masking of the token sequence while training")
    g.add_argument("--mask-ratio", type=float, default=0.4)
    g.add_argument("--max-span", type=int, default=8)

    g = p.add_argument_group("pretrained checkpoint")
    g.add_argument("--pretrained", help="path to the HTR-MB checkpoint (e.g. checkpoints/iam.pth); omit to train from scratch")
    g.add_argument("--pretrained-weights", choices=["ema", "model"], default="ema")
    g.add_argument("--head-init", choices=["reinit", "align"], default="reinit",
                   help="output layer: random re-initialisation, or copy rows by measured character alignment (experimental)")
    g.add_argument("--allow-partial", action="store_true", help="do not abort if backbone tensors are missing in the checkpoint")

    g = p.add_argument_group("optimisation")
    g.add_argument("--epochs", type=int, default=40)
    g.add_argument("--batch-size", type=int, default=8, help="images per forward pass (micro-batch)")
    g.add_argument("--accum-steps", type=int, default=8, help="gradient accumulation; effective batch = batch-size x accum-steps")
    g.add_argument("--lr", type=float, default=1e-4, help="peak learning rate (fine-tuning; 1e-3 is the from-scratch value in HTR-MB)")
    g.add_argument("--min-lr", type=float, default=1e-7)
    g.add_argument("--warmup-frac", type=float, default=0.02)
    g.add_argument("--weight-decay", type=float, default=0.5)
    g.add_argument("--no-decay-1d", action="store_true", help="exclude biases / norm / SSM scalars from weight decay (upstream decays everything)")
    g.add_argument("--grad-clip", type=float, default=1.0, help="max gradient norm (0 = off)")
    g.add_argument("--ema-decay", type=float, default=0.9999)
    g.add_argument("--ema", action=argparse.BooleanOptionalAction, default=True, help="validate/save the EMA weights (as upstream)")
    g.add_argument("--freeze-backbone-epochs", type=int, default=0, help="train only the head for the first N epochs")
    g.add_argument("--amp", choices=["auto", "fp16", "bf16", "off"], default="auto")
    g.add_argument("--patience", type=int, default=15, help="early stopping: epochs without validation-CER improvement")
    g.add_argument("--eval-every", type=int, default=1)
    g.add_argument("--seed", type=int, default=123)
    g.add_argument("--device", default="auto")
    g.add_argument("--num-workers", type=int, default=-1, help="-1 = auto (0 on Windows, up to 4 elsewhere)")

    g = p.add_argument_group("output")
    g.add_argument("--out-dir", default="runs")
    g.add_argument("--run-name", help="sub-folder of --out-dir (default: derived from the options)")
    g.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True, help="continue from <run>/last.pth if present")
    g.add_argument("--save-last-every", type=int, default=1, help="epochs between full resume checkpoints (each is ~1.3 GB)")
    g.add_argument("--stop-after-epoch", type=int, default=0, help="debug: stop (and save last.pth) after this epoch, as if interrupted")
    g.add_argument("--log-every", type=int, default=20, help="print a progress line every N optimiser steps (0 = per epoch only)")
    return p


def parse_with_yaml(parser: argparse.ArgumentParser, argv=None) -> argparse.Namespace:
    argv = list(sys.argv[1:] if argv is None else argv)
    pre, _ = parser.parse_known_args(argv)
    if getattr(pre, "config", None):
        cfg = yaml.safe_load(Path(pre.config).read_text(encoding="utf-8")) or {}
        known = {a.dest for a in parser._actions}
        unknown = [k for k in cfg if k.replace("-", "_") not in known]
        if unknown:
            parser.error(f"unknown key(s) in {pre.config}: {unknown}")
        parser.set_defaults(**{k.replace("-", "_"): v for k, v in cfg.items()})
    args = parser.parse_args(argv)
    if hasattr(args, "num_workers") and args.num_workers < 0:
        args.num_workers = default_num_workers()
    if getattr(args, "val_split", None) == "by_label":
        args.val_split = "label"
    if hasattr(args, "dataset"):
        apply_dataset_defaults(args, argv)
    return args


def method_slug(preprocess: str) -> str:
    """File-name-safe form of a pre-processing chain: 'clahe+deskew' -> 'clahe-deskew'."""
    return preprocess.replace("+", "-").replace(":", "").replace(";", "").replace("=", "").replace(" ", "").replace("/", "")


def effective_split_seed(a) -> int:
    ss = getattr(a, "split_seed", None)
    return a.seed if ss is None else ss


def derive_run_name(a: argparse.Namespace) -> str:
    """e.g. ft_clahe-deskew_w256_vlabel_s123 (method, input width, validation split mode, seed).

    RxHandBD names are unchanged. Other datasets insert their id: ``ft_docbd_clahe_w256_vlabel_s123``.
    """
    base = "ft" if a.pretrained else "scratch"
    pp = method_slug(a.preprocess)
    split = getattr(a, "val_split", "label")
    split = "label" if split == "by_label" else split
    ss = getattr(a, "split_seed", None)
    ss = f"_ss{ss}" if ss is not None and ss != a.seed else ""
    dataset = getattr(a, "dataset", "rxhandbd") or "rxhandbd"
    ds = "" if dataset == "rxhandbd" else f"{dataset}_"
    return f"{base}_{ds}{pp}_w{a.img_width}_v{split}{ss}_s{a.seed}"
