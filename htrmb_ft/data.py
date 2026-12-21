"""Dataset loading, validation split, and the image dataset.

RxHandBD (Islam, Zenodo record 18478741, MIT licence): 5,578 cropped handwritten prescription *words*, all stored as
128x128 JPEGs, pre-split 80/20 into ``Train_Set`` (4,463) and ``Test_Set`` (1,115), with CSV files that have the columns
``Images,Text`` (``Train_Label.csv`` and ``Test_Labels.csv`` in the "AI compatible" ``RxHandBD.zip``). Folder discovery here
is case-insensitive and tolerant of an extra top-level folder, and every path can be overridden explicitly.

Doctor's Handwritten Prescription BD (``--dataset docbd``) is loaded from a *prepared* folder written by
``scripts/prepare_docbd.py`` (see ``htrmb_ft.docbd`` and ``htrmb_ft.datasets``). Image reading composites PNG alpha onto
white before greyscale conversion so both datasets share the same pre-processing pipeline.
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .augment import Augmenter
from .preprocess import Pipeline


@dataclass
class Sample:
    file: str      # name as written in the CSV
    path: str      # absolute path to the image
    label: str     # whitespace-normalised transcription


def normalise_label(text: str) -> str:
    """Collapse runs of whitespace (as HTR-MB's label reader does)."""
    return " ".join(text.split())


# ---------------------------------------------------------------- locating files
def _find_file(root: Path, patterns: list[str]) -> Path | None:
    hits = []
    for dirpath, _dirs, files in os.walk(root):
        for f in files:
            low = f.lower()
            if low.endswith(".csv") and any(p in low for p in patterns):
                hits.append(Path(dirpath) / f)
    hits.sort(key=lambda p: (len(p.parts), str(p)))
    return hits[0] if hits else None


def locate_rxhandbd(root, train_csv=None, test_csv=None, train_dir=None, test_dir=None) -> dict:
    """Return dict(train_csv, test_csv, train_dir, test_dir) as Paths, using explicit values where given."""
    root = Path(root)
    tr_csv = Path(train_csv) if train_csv else (_find_file(root, ["train_label", "train_labels"]) if root.exists() else None)
    te_csv = Path(test_csv) if test_csv else (_find_file(root, ["test_label", "test_labels"]) if root.exists() else None)
    if tr_csv is None or not Path(tr_csv).is_file():
        raise FileNotFoundError(
            f"Could not find the training label CSV (looked for *Train_Label*.csv under {root.resolve()}). "
            "Download the dataset with `python scripts/download_rxhandbd.py` or pass --train-csv / --data-root.")
    tr_csv = Path(tr_csv)
    tr_dir = Path(train_dir) if train_dir else tr_csv.parent / "Train_Set"
    out = dict(train_csv=tr_csv, train_dir=tr_dir, test_csv=None, test_dir=None)
    if te_csv is not None and Path(te_csv).is_file():
        out["test_csv"] = Path(te_csv)
        out["test_dir"] = Path(test_dir) if test_dir else Path(te_csv).parent / "Test_Set"
    for key in ("train_dir", "test_dir"):
        if out[key] is not None and not Path(out[key]).is_dir():
            raise FileNotFoundError(f"image folder not found: {out[key]} (override with --{key.replace('_', '-')})")
    return out


def read_split(csv_path, img_dir, image_col="Images", text_col="Text", strict=True) -> list[Sample]:
    samples, missing = [], []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [c.strip() for c in reader.fieldnames or []]
        if image_col not in reader.fieldnames or text_col not in reader.fieldnames:
            raise KeyError(f"{csv_path} has columns {reader.fieldnames}; expected {image_col!r} and {text_col!r} "
                           "(change with --image-col / --text-col)")
        for row in reader:
            name = (row[image_col] or "").strip()
            label = normalise_label(row[text_col] or "")
            if not name or not label:
                continue
            p = Path(img_dir) / name
            if not p.is_file():
                missing.append(str(p))
                continue
            samples.append(Sample(name, str(p.resolve()), label))
    if missing and strict:
        raise FileNotFoundError(f"{len(missing)} images listed in {csv_path} are missing, e.g. {missing[:3]}")
    return samples


VAL_SPLIT_MODES = ("label", "random", "official")
_VAL_SPLIT_ALIASES = {"by_label": "label", "label": "label", "random": "random", "official": "official"}


def canonical_val_split(mode: str) -> str:
    """'label' (also accepts the old name 'by_label'), 'random', or 'official' (DocBD cleaned official val split)."""
    try:
        return _VAL_SPLIT_ALIASES[mode]
    except KeyError:
        raise ValueError(f"unknown val split mode {mode!r}; use one of {VAL_SPLIT_MODES}") from None


def label_group_key(label: str) -> str:
    """Key used to group images for the label-disjoint split: whitespace-normalised and case-folded,
    so that 'Napa' and 'NAPA' count as the same word and can never sit on both sides of the split."""
    return normalise_label(label).casefold()


def split_validation(samples: list[Sample], fraction: float, mode: str, seed: int):
    """Split the official training set into (train, val). Deterministic for a given (samples, fraction, mode, seed).

    mode 'label'  : label-disjoint split (default). Images are grouped by label (``label_group_key``); whole groups are
                    held out until the validation set reaches roughly ``fraction`` of the images, so no validation word
                    occurs in training. Validation CER then measures generalisation to unseen words, as about half of the
                    official test set does. (Old name: 'by_label'.)
    mode 'random' : image-level random split (the behaviour of the first version of this package). The same word can be
                    in both train and val, so validation CER is optimistic.
    """
    mode = canonical_val_split(mode)
    if mode == "official":
        raise ValueError("--val-split official uses a dataset's own validation folder; it is not an image-level split of the training set")
    if not 0.0 <= fraction < 1.0:
        raise ValueError("val fraction must be in [0, 1)")
    rng = np.random.RandomState(seed)
    n = len(samples)
    if fraction == 0 or n == 0:
        return list(samples), []
    target = max(1, int(round(fraction * n)))
    if mode == "random":
        perm = rng.permutation(n)
        val_idx = set(perm[:target].tolist())
    else:
        counts: dict[str, int] = {}
        for s in samples:
            k = label_group_key(s.label)
            counts[k] = counts.get(k, 0) + 1
        keys = sorted(counts)
        if len(keys) < 2:
            raise ValueError("a label-disjoint split needs at least two distinct labels; use --val-split random")
        order = rng.permutation(len(keys))
        chosen, total = set(), 0
        # Walk the label groups in a seeded random order and take each group that still fits under the target, so a few
        # very frequent words cannot push the validation set far past the requested fraction.
        for i in order:
            k = keys[i]
            if total + counts[k] <= target:
                chosen.add(k)
                total += counts[k]
                if total == target:
                    break
        if not chosen:  # every group is larger than the target: take the smallest one (ties broken by the random order)
            chosen.add(min((keys[i] for i in order), key=lambda k: counts[k]))
        if len(chosen) == len(keys):  # never put every word in validation
            chosen.discard(keys[order[-1]])
        val_idx = {i for i, s in enumerate(samples) if label_group_key(s.label) in chosen}
    train = [s for i, s in enumerate(samples) if i not in val_idx]
    val = [s for i, s in enumerate(samples) if i in val_idx]
    return train, val


def split_report(train: list[Sample], val: list[Sample]) -> dict:
    """Counts for the log, plus the label overlap between train and val (0 for a label-disjoint split)."""
    tr_keys = {label_group_key(s.label) for s in train}
    va_keys = {label_group_key(s.label) for s in val}
    overlap = tr_keys & va_keys
    total = len(train) + len(val)
    return dict(train_images=len(train), val_images=len(val), train_labels=len(tr_keys), val_labels=len(va_keys),
                val_share=round(len(val) / total, 4) if total else 0.0, overlapping_labels=len(overlap),
                val_images_with_train_label=sum(1 for s in val if label_group_key(s.label) in tr_keys),
                overlap_examples=sorted(overlap)[:10])


# ---------------------------------------------------------------- images
def _as_uint8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    if np.issubdtype(img.dtype, np.integer):
        info = np.iinfo(img.dtype)
        return np.clip(np.round(img.astype(np.float32) * (255.0 / info.max)), 0, 255).astype(np.uint8)
    return np.clip(np.round(img.astype(np.float32) * (255.0 if img.max() <= 1.0 else 1.0)), 0, 255).astype(np.uint8)


def composite_to_gray(img: np.ndarray) -> np.ndarray:
    """Turn a decoded image into uint8 greyscale.

    RGBA / grey+alpha images are composited onto a white background first, so transparent pixels become paper-white
    rather than whatever colour happened to sit in the RGB channels (often black). Images without alpha keep the same
    greyscale conversion as ``cv2.IMREAD_GRAYSCALE``.
    """
    img = _as_uint8(img)
    if img.ndim == 2:
        return img
    if img.ndim != 3:
        raise ValueError(f"unsupported image shape {img.shape}")
    channels = img.shape[2]
    if channels == 1:
        return img[:, :, 0]
    if channels == 2:  # grey + alpha
        gray = img[:, :, 0].astype(np.float32)
        alpha = img[:, :, 1].astype(np.float32) / 255.0
        return np.clip(np.round(gray * alpha + 255.0 * (1.0 - alpha)), 0, 255).astype(np.uint8)
    if channels == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if channels == 4:  # BGRA
        bgr = img[:, :, :3].astype(np.float32)
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        composited = np.clip(np.round(bgr * alpha + 255.0 * (1.0 - alpha)), 0, 255).astype(np.uint8)
        return cv2.cvtColor(composited, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"unsupported channel count {channels}")


def _image_has_alpha(img: np.ndarray) -> bool:
    return img.ndim == 3 and img.shape[2] in (2, 4)


def read_gray(path: str) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)  # np.fromfile + imdecode handles non-ASCII paths on Windows
    raw = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise IOError(f"could not read image {path}")
    if _image_has_alpha(raw):
        return composite_to_gray(raw)
    # No alpha: keep the historical RxHandBD path (JPEG greyscale decode) so existing runs stay bit-identical.
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"could not read image {path}")
    return img


def resize_to_input(gray: np.ndarray, height: int, width: int, mode: str) -> np.ndarray:
    """'stretch': resize to (width, height). 'keep_aspect': height fixed, keep ratio, pad white on the right (HTR-MB's way)."""
    if mode == "stretch":
        return cv2.resize(gray, (width, height), interpolation=cv2.INTER_CUBIC)
    if mode == "keep_aspect":
        h, w = gray.shape
        new_w = max(1, min(int(round(w * height / h)), width))
        out = np.full((height, width), 255, np.uint8)
        out[:, :new_w] = cv2.resize(gray, (new_w, height), interpolation=cv2.INTER_CUBIC)
        return out
    raise ValueError(f"unknown resize mode {mode!r}")


def prepare_image(gray: np.ndarray, pipeline: Pipeline, height: int, width: int, mode: str) -> np.ndarray:
    """Pre-processing (original resolution) followed by the resize to the network input."""
    return resize_to_input(pipeline(gray), height, width, mode)


class WordImageDataset(Dataset):
    """Pre-processes every image once (cached as uint8) and optionally augments on the fly."""

    def __init__(self, samples: list[Sample], pipeline: Pipeline, height: int, width: int, resize_mode: str = "stretch",
                 train: bool = False, augment: bool = False):
        self.samples = samples
        self.train = train
        self.augmenter = Augmenter() if (train and augment) else None
        self._rng = None
        self._rng_pid = None
        self.images = [prepare_image(read_gray(s.path), pipeline, height, width, resize_mode) for s in samples]

    def __len__(self):
        return len(self.samples)

    def _get_rng(self):
        pid = os.getpid()
        if self._rng is None or self._rng_pid != pid:  # one stream per DataLoader worker
            self._rng = np.random.default_rng((torch.initial_seed() + pid) % (2**32))
            self._rng_pid = pid
        return self._rng

    def __getitem__(self, i):
        img = self.images[i]
        if self.augmenter is not None:
            img = self.augmenter(img, self._get_rng())
        x = torch.from_numpy(np.ascontiguousarray(img)).float().div_(255.0).unsqueeze(0)
        return x, self.samples[i].label, i


def collate(batch):
    xs, labels, idx = zip(*batch)
    return torch.stack(xs), list(labels), list(idx)
