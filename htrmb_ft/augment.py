"""Light, label-preserving augmentation for word images (training only). Operates on uint8 HxW arrays.

Same families of augmentation as HTR-MB's training (geometric jitter, stroke-width change, photometric jitter),
re-implemented with OpenCV/NumPy; the exact parameters here are this project's own choices.
"""
from __future__ import annotations

import cv2
import numpy as np


def _bg(img: np.ndarray) -> int:
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    return int(np.median(border))


def random_affine(img, rng, max_rot=3.0, max_shear=0.15, scale=(0.92, 1.05), max_shift=0.04):
    h, w = img.shape
    ang = np.deg2rad(rng.uniform(-max_rot, max_rot))
    shear = rng.uniform(-max_shear, max_shear)
    sx, sy = rng.uniform(*scale), rng.uniform(*scale)
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    lin = rot @ np.array([[1.0, shear], [0.0, 1.0]]) @ np.diag([sx, sy])
    centre = np.array([w / 2.0, h / 2.0])
    shift = np.array([rng.uniform(-max_shift, max_shift) * w, rng.uniform(-max_shift, max_shift) * h])
    m = np.hstack([lin, (centre - lin @ centre + shift)[:, None]])
    return cv2.warpAffine(img, m.astype(np.float32), (w, h), flags=cv2.INTER_LINEAR, borderValue=_bg(img))


def stroke_width(img, rng, max_kernel=2):
    k = np.ones((int(rng.integers(1, max_kernel + 1)), int(rng.integers(1, max_kernel + 1))), np.uint8)
    # ink is dark: eroding the grey image thickens strokes, dilating thins them
    return cv2.erode(img, k) if rng.random() < 0.5 else cv2.dilate(img, k)


def photometric(img, rng):
    alpha = rng.uniform(0.7, 1.3)          # contrast
    beta = rng.uniform(-25, 25)            # brightness
    out = img.astype(np.float32) * alpha + beta
    return np.clip(out, 0, 255).astype(np.uint8)


def blur_or_noise(img, rng):
    if rng.random() < 0.5:
        return cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 1.0))
    noise = rng.normal(0, rng.uniform(2, 8), img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


class Augmenter:
    def __init__(self, p_affine=0.5, p_stroke=0.25, p_photo=0.5, p_blur_noise=0.2):
        self.p = dict(affine=p_affine, stroke=p_stroke, photo=p_photo, blur_noise=p_blur_noise)

    def __call__(self, img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if rng.random() < self.p["affine"]:
            img = random_affine(img, rng)
        if rng.random() < self.p["stroke"]:
            img = stroke_width(img, rng)
        if rng.random() < self.p["photo"]:
            img = photometric(img, rng)
        if rng.random() < self.p["blur_noise"]:
            img = blur_or_noise(img, rng)
        return img
