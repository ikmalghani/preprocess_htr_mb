#!/usr/bin/env python
"""Recognise the text in one image or in every image of a folder.

    python infer.py --checkpoint runs/<run>/best.pth --input word.jpg
    python infer.py --checkpoint runs/<run>/best.pth --input some_folder/ --output predictions.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from htrmb_ft.data import prepare_image, read_gray
from htrmb_ft.engine import autocast_ctx
from htrmb_ft.inference import add_model_override_args, load_checkpoint
from htrmb_ft.utils import pick_device, resolve_amp

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input", required=True, help="image file or folder")
    p.add_argument("--output", help="optional CSV with file, prediction, confidence")
    p.add_argument("--batch-size", type=int, default=16)
    add_model_override_args(p)
    args = p.parse_args(argv)

    device = pick_device(args.device)
    amp_dtype, _ = resolve_amp(args.amp, device)
    b = load_checkpoint(args.checkpoint, args)
    model, charset = b["model"].to(device).eval(), b["charset"]
    src = Path(args.input)
    files = [src] if src.is_file() else sorted(f for f in src.rglob("*") if f.suffix.lower() in EXTS)
    if not files:
        raise SystemExit(f"no images found in {src}")
    results = []
    with torch.no_grad():
        for i in range(0, len(files), args.batch_size):
            chunk = files[i:i + args.batch_size]
            batch = np.stack([prepare_image(read_gray(str(f)), b["pipeline"], b["height"], b["width"], b["resize_mode"]) for f in chunk])
            x = torch.from_numpy(batch).float().div_(255.0).unsqueeze(1).to(device)
            with autocast_ctx(device, amp_dtype):
                logits = model(x)
            logits = logits.float()
            ids = logits.argmax(-1).cpu()
            probs = logits.softmax(-1).max(-1).values.cpu()
            for f, text, p_row, i_row in zip(chunk, charset.decode_greedy(ids), probs, ids):
                keep = i_row != 0
                conf = float(p_row[keep].log().mean().exp()) if keep.any() else 0.0
                results.append((str(f), text, conf))
                print(f"{f}\t{text}\t{conf:.3f}")
    if args.output:
        with open(args.output, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "prediction", "confidence"])
            w.writerows(results)
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
