#!/usr/bin/env python
"""Tiny synthetic stand-in for Doctor's Handwritten Prescription BD (same folders, CSV columns and PNG words).

For smoke tests only. Some images are RGBA with a transparent background so the alpha-compositing path is exercised.
    python scripts/make_synthetic_docbd.py --out data/synthetic_docbd_raw --train 24 --val 8 --test 8
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORDS = ["Napa", "Ace", "Maxpro", "Fexo", "Monas", "Sergel", "Alatrol", "Baclofen", "Lucan-R", "Napa Extend"]


def find_font(size):
    for name in ("DejaVuSans.ttf", "DejaVuSerif.ttf", "LiberationSans-Regular.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render(text, rng, rgba=False):
    w, h = int(rng.integers(90, 180)), int(rng.integers(36, 70))
    if rgba:
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        fill = (int(rng.integers(0, 50)), int(rng.integers(0, 50)), int(rng.integers(0, 50)), 255)
    else:
        img = Image.new("RGB", (w, h), (int(rng.integers(220, 255)),) * 3)
        fill = (int(rng.integers(0, 60)),) * 3
    d = ImageDraw.Draw(img)
    d.text((6, 8), text, fill=fill, font=find_font(int(rng.integers(18, 28))))
    return img


def make_split(root: Path, folder: str, words: str, csv_name: str, n: int, rng, start: int):
    img_dir = root / folder / words
    img_dir.mkdir(parents=True, exist_ok=True)
    with open(root / folder / csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["IMAGE", "MEDICINE_NAME", "GENERIC_NAME"])
        for i in range(n):
            text = WORDS[int(rng.integers(len(WORDS)))]
            name = f"{start + i}.png"
            render(text, rng, rgba=(i % 3 == 0)).save(img_dir / name)
            w.writerow([name, text, text])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic_docbd_raw")
    ap.add_argument("--train", type=int, default=24)
    ap.add_argument("--val", type=int, default=8)
    ap.add_argument("--test", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    make_split(out, "Training", "training_words", "training_labels.csv", a.train, rng, 0)
    make_split(out, "Validation", "validation_words", "validation_labels.csv", a.val, rng, 1000)
    make_split(out, "Testing", "testing_words", "testing_labels.csv", a.test, rng, 2000)
    print("wrote", out.resolve())


if __name__ == "__main__":
    main()
