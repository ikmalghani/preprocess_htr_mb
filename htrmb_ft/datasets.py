"""Dataset registry: RxHandBD (default) and prepared Doctor's Handwritten Prescription BD."""
from __future__ import annotations

from pathlib import Path

from .data import Sample, locate_rxhandbd, read_split, split_report, split_validation
from .docbd import IMAGE_COL, PREPARED_MARKER, RAW_SPLITS, TEXT_COL, find_raw_dataset_root

DATASETS = ("rxhandbd", "docbd")
DATASET_ALIASES = {
    "rxhandbd": "rxhandbd",
    "rxhandbd.zip": "rxhandbd",
    "docbd": "docbd",
    "doctorsbd": "docbd",
    "doctors-handwritten-prescription-bd": "docbd",
}
DEFAULT_ROOTS = {
    "rxhandbd": "data/RxHandBD",
    "docbd": "data/DoctorsHandwrittenPrescriptionBD",
}
DEFAULT_COLUMNS = {
    "rxhandbd": ("Images", "Text"),
    "docbd": (IMAGE_COL, TEXT_COL),
}
DISPLAY_NAMES = {
    "rxhandbd": "RxHandBD",
    "docbd": "Doctor's Handwritten Prescription BD",
}


def canonical_dataset(name: str | None) -> str:
    key = (name or "rxhandbd").strip().lower()
    try:
        return DATASET_ALIASES[key]
    except KeyError:
        raise ValueError(f"unknown dataset {name!r}; use one of {DATASETS}") from None


def default_data_root(dataset: str) -> str:
    return DEFAULT_ROOTS[canonical_dataset(dataset)]


def default_columns(dataset: str) -> tuple[str, str]:
    return DEFAULT_COLUMNS[canonical_dataset(dataset)]


def display_name(dataset: str) -> str:
    return DISPLAY_NAMES[canonical_dataset(dataset)]


def locate_docbd(root, train_csv=None, val_csv=None, test_csv=None, train_dir=None, val_dir=None, test_dir=None) -> dict:
    """Locate a *prepared* DocBD tree (``dataset.json`` marker written by ``scripts/prepare_docbd.py``)."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(
            f"Doctor's Handwritten Prescription BD folder not found: {root.resolve()}. "
            "Prepare it with `python scripts/prepare_docbd.py --raw <extracted Dataset/>`.")
    try:
        prepared = find_raw_dataset_root(root)
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"Could not find a prepared DocBD layout under {root.resolve()} "
            "(Training/Validation/Testing CSVs). Run `python scripts/prepare_docbd.py`.") from e
    marker = prepared / PREPARED_MARKER
    if not marker.is_file():
        raise FileNotFoundError(
            f"{prepared} looks like the raw Doctor's Handwritten Prescription BD layout but has no {PREPARED_MARKER}. "
            "Raw data must be cleaned first: `python scripts/prepare_docbd.py --raw "
            f"{prepared} --out data/DoctorsHandwrittenPrescriptionBD`.")
    out = dict(root=prepared, train_csv=None, train_dir=None, val_csv=None, val_dir=None, test_csv=None, test_dir=None)
    overrides = {
        "train": (train_csv, train_dir),
        "val": (val_csv, val_dir),
        "test": (test_csv, test_dir),
    }
    for key, folder, words, csv_name in RAW_SPLITS:
        csv_over, dir_over = overrides[key]
        csv_path = Path(csv_over) if csv_over else prepared / folder / csv_name
        img_dir = Path(dir_over) if dir_over else prepared / folder / words
        if not csv_path.is_file():
            raise FileNotFoundError(f"DocBD {key} CSV not found: {csv_path}")
        if not img_dir.is_dir():
            raise FileNotFoundError(f"DocBD {key} image folder not found: {img_dir}")
        out[f"{key}_csv"] = csv_path
        out[f"{key}_dir"] = img_dir
    return out


def locate_dataset(dataset, root, train_csv=None, test_csv=None, train_dir=None, test_dir=None,
                   val_csv=None, val_dir=None) -> dict:
    dataset = canonical_dataset(dataset)
    if dataset == "rxhandbd":
        paths = locate_rxhandbd(root, train_csv, test_csv, train_dir, test_dir)
        paths.update(val_csv=None, val_dir=None, dataset=dataset)
        return paths
    paths = locate_docbd(root, train_csv, val_csv, test_csv, train_dir, val_dir, test_dir)
    paths["dataset"] = dataset
    return paths


def _read(csv_path, img_dir, image_col, text_col, prefix: str | None = None) -> list[Sample]:
    samples = read_split(csv_path, img_dir, image_col, text_col)
    if prefix:
        samples = [Sample(f"{prefix}/{s.file}", s.path, s.label) for s in samples]
    return samples


def load_splits(dataset, paths, image_col, text_col, val_split, val_fraction, split_seed, max_train_samples=0):
    """Return ``(train, val, test, charset_samples, split_info)``.

    RxHandBD: official train is split into train/val; official test is returned when present.
    DocBD ``--val-split official``: cleaned official train / val / test.
    DocBD ``label`` / ``random``: official train+val are pooled (the RxHandBD analogue of "the official training set"),
    then split with the same ``split_validation`` helper; official test stays held out.
    """
    dataset = canonical_dataset(dataset)
    val_split = val_split or "label"
    if dataset == "rxhandbd":
        if val_split == "official":
            raise ValueError("RxHandBD has no official validation split; use --val-split label or --val-split random")
        pool = read_split(paths["train_csv"], paths["train_dir"], image_col, text_col)
        if max_train_samples:
            pool = pool[:max_train_samples]
        train, val = split_validation(pool, val_fraction, val_split, split_seed)
        test = None
        if paths.get("test_csv") is not None:
            test = read_split(paths["test_csv"], paths["test_dir"], image_col, text_col)
        info = split_report(train, val)
        info.update(dataset=dataset, pool_images=len(pool), official_val=False)
        return train, val, test, pool, info

    official_train = _read(paths["train_csv"], paths["train_dir"], image_col, text_col)
    official_val = _read(paths["val_csv"], paths["val_dir"], image_col, text_col)
    official_test = _read(paths["test_csv"], paths["test_dir"], image_col, text_col)
    if val_split == "official":
        train, val = official_train, official_val
        if max_train_samples:
            train = train[:max_train_samples]
        pool = list(train) + list(val)
        info = split_report(train, val)
        info.update(dataset=dataset, pool_images=len(official_train) + len(official_val), official_val=True,
                    official_train_images=len(official_train), official_val_images=len(official_val),
                    official_test_images=len(official_test))
        return train, val, official_test, pool, info

    pool = (_read(paths["train_csv"], paths["train_dir"], image_col, text_col, prefix="Training")
            + _read(paths["val_csv"], paths["val_dir"], image_col, text_col, prefix="Validation"))
    if max_train_samples:
        pool = pool[:max_train_samples]
    train, val = split_validation(pool, val_fraction, val_split, split_seed)
    info = split_report(train, val)
    info.update(dataset=dataset, pool_images=len(pool), official_val=False,
                official_train_images=len(official_train), official_val_images=len(official_val),
                official_test_images=len(official_test))
    return train, val, official_test, pool, info
