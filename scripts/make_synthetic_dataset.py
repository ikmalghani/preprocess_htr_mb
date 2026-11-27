#!/usr/bin/env python
"""Create a tiny synthetic stand-in for RxHandBD (same folder layout, CSV columns and 128x128 JPEG size).

For smoke tests only: the "handwriting" is a rendered font with random jitter. It tests the code, not the science.
    python scripts/make_synthetic_dataset.py --out data/synthetic_rx --train 96 --test 32
"""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORDS = ["Napa", "Seclo", "Tab", "Cap", "Inj", "Dexter", "Maxpro", "Ace", "Losectil", "Monas", "Zimax", "Neuro-B",
         "Calcor-D", "Rolac", "10", "20mg", "500", "Syrup", "Vit-C", "Fexo", "Pantonix", "Orsaline", "Algin", "Bizoran"]


def find_font(size):
    for name in ("DejaVuSans.ttf", "DejaVuSerif.ttf", "LiberationSans-Regular.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render(text, rng):
    big = Image.new("L", (360, 120), int(rng.integers(200, 255)))
    d = ImageDraw.Draw(big)
    font = find_font(int(rng.integers(44, 64)))
    d.text((int(rng.integers(8, 30)), int(rng.integers(10, 30))), text, fill=int(rng.integers(0, 70)), font=font)
    big = big.rotate(float(rng.uniform(-6, 6)), fillcolor=255, resample=Image.BICUBIC)
    bbox = Image.eval(big, lambda v: 255 - v).getbbox() or (0, 0, 360, 120)
    crop = big.crop((max(0, bbox[0] - 4), max(0, bbox[1] - 4), min(360, bbox[2] + 4), min(120, bbox[3] + 4)))
    return crop.resize((128, 128), Image.BICUBIC)  # RxHandBD words are stretched to 128x128


def make(split_dir, csv_path, n, rng):
    split_dir.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Images", "Text"])
        for i in range(n):
            text = WORDS[int(rng.integers(len(WORDS)))]
            name = f"P{i + (1 if 'Train' in csv_path.name else 9001)}.jpg"
            render(text, rng).save(split_dir / name, quality=92)
            w.writerow([name, text])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic_rx")
    ap.add_argument("--train", type=int, default=96)
    ap.add_argument("--test", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    random.seed(a.seed)
    out = Path(a.out)
    make(out / "Train_Set", out / "Train_Label.csv", a.train, rng)
    make(out / "Test_Set", out / "Test_Labels.csv", a.test, rng)
    print("wrote", out.resolve())


if __name__ == "__main__":
    main()
