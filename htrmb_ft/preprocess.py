"""Pluggable image pre-processing for the thesis comparison of pre-processing techniques.

Every method is a function ``f(gray: np.ndarray[uint8, HxW], **params) -> np.ndarray[uint8, HxW]`` applied to the
original greyscale image *before* it is resized to the network input. Methods are chained with ``+`` and can take
parameters after a colon, separated by ``;``::

    --preprocess none
    --preprocess clahe
    --preprocess clahe+deskew
    --preprocess "clahe:clip=3.0;grid=4+otsu"
    --preprocess sauvola:window=25;k=0.2

Available: none, normalise, clahe, denoise, median, sharpen, otsu (alias binarise), adaptive, sauvola, deskew.
Add your own with the ``@register("name")`` decorator (see the bottom of this file) and use it from the CLI via
``--preprocess-module my_module.py`` (a Python file that registers extra methods).
"""
from __future__ import annotations

import importlib.util
from typing import Callable

import cv2
import numpy as np

Method = Callable[..., np.ndarray]
REGISTRY: dict[str, Method] = {}
ALIASES = {"gray": "none", "grayscale": "none", "greyscale": "none", "binarise": "otsu", "binarize": "otsu",
           "normalize": "normalise", "bilateral": "denoise"}


def register(name: str):
    def deco(fn: Method) -> Method:
        REGISTRY[name] = fn
        return fn
    return deco


def _background(img: np.ndarray) -> int:
    """Estimate the paper colour as the median of the one-pixel border (used as fill value when rotating)."""
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    return int(np.median(border))


@register("none")
def none(img):
    """Greyscale only (the network always receives one channel)."""
    return img


@register("normalise")
def normalise(img, low=1.0, high=99.0):
    """Percentile contrast stretch."""
    lo, hi = np.percentile(img, [low, high])
    if hi - lo < 1:
        return img
    return np.clip((img.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)


@register("clahe")
def clahe(img, clip=2.0, grid=8):
    """Contrast-limited adaptive histogram equalisation."""
    return cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(grid), int(grid))).apply(img)


@register("denoise")
def denoise(img, d=5, sigma_colour=50, sigma_space=50):
    """Edge-preserving bilateral filter."""
    return cv2.bilateralFilter(img, int(d), float(sigma_colour), float(sigma_space))


@register("median")
def median(img, k=3):
    return cv2.medianBlur(img, int(k) | 1)


@register("sharpen")
def sharpen(img, amount=1.0, sigma=1.0):
    """Unsharp mask."""
    blur = cv2.GaussianBlur(img, (0, 0), float(sigma))
    return cv2.addWeighted(img, 1.0 + float(amount), blur, -float(amount), 0)


@register("otsu")
def otsu(img, blur=1):
    """Global Otsu binarisation (output is 0/255, ink = 0)."""
    src = cv2.GaussianBlur(img, (3, 3), 0) if int(blur) else img
    return cv2.threshold(src, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


@register("adaptive")
def adaptive(img, window=25, c=10):
    """Local Gaussian-weighted adaptive threshold."""
    return cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, int(window) | 1, float(c))


@register("sauvola")
def sauvola(img, window=25, k=0.2, r=128.0):
    """Sauvola local binarisation: T = m * (1 + k * (s / R - 1)) over a box window."""
    w = int(window) | 1
    f = img.astype(np.float32)
    mean = cv2.boxFilter(f, -1, (w, w), borderType=cv2.BORDER_REFLECT)
    sq = cv2.boxFilter(f * f, -1, (w, w), borderType=cv2.BORDER_REFLECT)
    std = np.sqrt(np.maximum(sq - mean * mean, 0))
    thr = mean * (1.0 + float(k) * (std / float(r) - 1.0))
    return np.where(f > thr, 255, 0).astype(np.uint8)


def _ink_mask(img: np.ndarray) -> np.ndarray:
    """Binary mask with ink = 1 (ink is assumed to be the minority class)."""
    blur = cv2.GaussianBlur(img, (3, 3), 0)
    inv = cv2.threshold(blur, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    if inv.mean() > 0.5:
        inv = 1 - inv
    return inv.astype(np.float32)


@register("deskew")
def deskew(img, max_angle=10.0, step=1.0):
    """Rotate so that the horizontal projection profile of the ink is sharpest (search over +-max_angle degrees)."""
    ink = _ink_mask(img)
    if ink.sum() < 10:
        return img
    h, w = img.shape
    centre = (w / 2.0, h / 2.0)
    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-float(max_angle), float(max_angle) + 1e-6, float(step)):
        m = cv2.getRotationMatrix2D(centre, float(angle), 1.0)
        rot = cv2.warpAffine(ink, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        prof = rot.sum(axis=1)
        score = float(np.sum(np.diff(prof) ** 2))
        if score > best_score:
            best_angle, best_score = float(angle), score
    if abs(best_angle) < 1e-6:
        return img
    m = cv2.getRotationMatrix2D(centre, best_angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=_background(img))


# ---------------------------------------------------------------- parsing
def load_extra_methods(path: str | None) -> None:
    """Import a Python file that calls ``htrmb_ft.preprocess.register`` (for user-defined methods)."""
    if not path:
        return
    spec = importlib.util.spec_from_file_location("htrmb_user_preprocess", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)


def _parse_value(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(v.lower(), v)


class Pipeline:
    """A chain of methods built from a spec string such as ``clahe+deskew`` (see module docstring)."""

    def __init__(self, spec: str | None):
        self.spec = (spec or "none").strip() or "none"
        self.steps: list[tuple[str, Method, dict]] = []
        for part in self.spec.split("+"):
            part = part.strip()
            if not part:
                continue
            name, _, params = part.partition(":")
            name = ALIASES.get(name.strip().lower(), name.strip().lower())
            if name not in REGISTRY:
                raise ValueError(f"unknown pre-processing method {name!r}; available: {sorted(REGISTRY)}")
            kwargs = {}
            for kv in filter(None, params.split(";")):
                key, _, val = kv.partition("=")
                kwargs[key.strip()] = _parse_value(val.strip())
            self.steps.append((name, REGISTRY[name], kwargs))

    def __call__(self, gray: np.ndarray) -> np.ndarray:
        if gray.ndim != 2 or gray.dtype != np.uint8:
            raise ValueError("pre-processing expects a 2-D uint8 greyscale image")
        for _, fn, kwargs in self.steps:
            gray = fn(gray, **kwargs)
        return gray

    def __repr__(self):
        return f"Pipeline({self.spec!r})"


def available_methods() -> list[str]:
    return sorted(REGISTRY)
