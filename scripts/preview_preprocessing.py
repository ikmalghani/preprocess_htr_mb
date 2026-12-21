#!/usr/bin/env python
"""Save a contact sheet showing the same images under several pre-processing chains (useful for the thesis figures).

    python scripts/preview_preprocessing.py --data-root data/RxHandBD --methods none clahe otsu sauvola deskew clahe+deskew --n 6
    python scripts/preview_preprocessing.py --dataset docbd --methods none clahe otsu sauvola deskew --n 6
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from htrmb_ft import preprocess as pp  # noqa: E402
from htrmb_ft.data import prepare_image, read_gray, read_split  # noqa: E402
from htrmb_ft.datasets import DATASETS, canonical_dataset, default_columns, default_data_root, locate_dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(DATASETS), default="rxhandbd")
    ap.add_argument("--data-root", default=None, help="default: data/RxHandBD, or the prepared DocBD folder with --dataset docbd")
    ap.add_argument("--methods", nargs="+", default=["none", "normalise", "clahe", "otsu", "adaptive", "sauvola", "deskew"])
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="preprocessing_preview.png")
    ap.add_argument("--preprocess-module")
    a = ap.parse_args()
    pp.load_extra_methods(a.preprocess_module)
    dataset = canonical_dataset(a.dataset)
    data_root = a.data_root or default_data_root(dataset)
    paths = locate_dataset(dataset, data_root)
    image_col, text_col = default_columns(dataset)
    samples = read_split(paths["train_csv"], paths["train_dir"], image_col, text_col)
    pick = np.random.RandomState(a.seed).choice(len(samples), a.n, replace=False)
    pipes = [pp.Pipeline(m) for m in a.methods]
    cell_w, cell_h, label_w = 256, 64, 150
    sheet = np.full((cell_h * a.n, label_w + cell_w * len(pipes), 3), 255, np.uint8)
    for r, i in enumerate(pick):
        gray = read_gray(samples[i].path)
        for c, pipe in enumerate(pipes):
            img = prepare_image(gray, pipe, 64, 256, "stretch")
            sheet[r * cell_h:(r + 1) * cell_h, label_w + c * cell_w:label_w + (c + 1) * cell_w] = img[..., None]
        cv2.putText(sheet, samples[i].label[:14], (4, r * cell_h + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 160), 1, cv2.LINE_AA)
    head = np.full((22, sheet.shape[1], 3), 255, np.uint8)
    for c, m in enumerate(a.methods):
        cv2.putText(head, m[:30], (label_w + c * cell_w + 4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(a.out, np.vstack([head, sheet]))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
