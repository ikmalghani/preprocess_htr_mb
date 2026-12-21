"""Doctor's Handwritten Prescription BD preparation, loading, and RGBA greyscale conversion."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from htrmb_ft.config import derive_run_name, parse_with_yaml, build_train_parser
from htrmb_ft.data import composite_to_gray, read_gray, split_validation
from htrmb_ft.datasets import load_splits, locate_dataset, locate_docbd
from htrmb_ft.docbd import deduplicate_rows, load_raw_rows, prepare_docbd
from htrmb_ft.preprocess import Pipeline
from htrmb_ft.data import WordImageDataset


def _write_png(path: Path, color, size=(12, 8), alpha=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if alpha is None:
        Image.new("RGB", size, color).save(path)
    else:
        Image.new("RGBA", size, (*color, alpha)).save(path)


def _write_raw_dataset(root: Path, rows_by_split: dict):
    layout = {
        "train": ("Training", "training_words", "training_labels.csv"),
        "val": ("Validation", "validation_words", "validation_labels.csv"),
        "test": ("Testing", "testing_words", "testing_labels.csv"),
    }
    for split, rows in rows_by_split.items():
        folder, words, csv_name = layout[split]
        img_dir = root / folder / words
        img_dir.mkdir(parents=True, exist_ok=True)
        with open(root / folder / csv_name, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["IMAGE", "MEDICINE_NAME", "GENERIC_NAME"])
            for name, label, color, payload in rows:
                dest = img_dir / name
                if payload is None:
                    _write_png(dest, color)
                else:
                    dest.write_bytes(payload)
                w.writerow([name, label, label])
    return root


def test_dedup_drops_conflicts_and_cross_split_leaks_and_keeps_clean_rows(tmp_path):
    raw = tmp_path / "Dataset"
    # Unique clean images
    _write_raw_dataset(raw, {
        "train": [
            ("0.png", "Napa", (10, 10, 10), None),
            ("1.png", "Ace", (20, 20, 20), None),
            ("2.png", "Maxpro", (30, 30, 30), None),  # will be duplicated into val with same label
            ("3.png", "Fexo", (40, 40, 40), None),    # conflict with test
            ("4.png", "Monas", (50, 50, 50), None),   # within-train duplicate of 5.png
            ("5.png", "Monas", (50, 50, 50), None),
        ],
        "val": [
            ("0.png", "Sergel", (60, 60, 60), None),
            ("1.png", "Maxpro", (30, 30, 30), None),  # same pixels as train/2.png
        ],
        "test": [
            ("0.png", "Alatrol", (70, 70, 70), None),
            ("1.png", "Baclofen", (40, 40, 40), None),  # same pixels as train/3.png, different label
        ],
    })
    # Force exact byte identity for the duplicate pairs (PIL PNG encodings of the same colour already match,
    # but copy bytes to be sure).
    (raw / "Validation" / "validation_words" / "1.png").write_bytes(
        (raw / "Training" / "training_words" / "2.png").read_bytes())
    (raw / "Testing" / "testing_words" / "1.png").write_bytes(
        (raw / "Training" / "training_words" / "3.png").read_bytes())
    (raw / "Training" / "training_words" / "5.png").write_bytes(
        (raw / "Training" / "training_words" / "4.png").read_bytes())

    splits = load_raw_rows(raw)
    result = deduplicate_rows(splits)
    report = result.report
    assert report["before"]["conflicting_label_groups"] == 1
    assert report["removed"]["conflicting_label_groups"] == 1
    assert report["removed"]["images_in_conflicting_groups"] == 2
    assert report["before"]["cross_split_pairs"]["train_val"] == 1
    assert report["removed"]["cross_split_duplicate_groups"] == 1
    assert report["removed"]["within_split_duplicate_groups"] == 1
    assert report["leakage_after"] == {"train_val": 0, "train_test": 0, "val_test": 0}

    kept_labels = {(r.split, r.image, r.label) for rows in result.kept.values() for r in rows}
    # clean unique rows preserved
    assert ("train", "0.png", "Napa") in kept_labels
    assert ("train", "1.png", "Ace") in kept_labels
    assert ("val", "0.png", "Sergel") in kept_labels
    assert ("test", "0.png", "Alatrol") in kept_labels
    # cross-split duplicate kept in test? No: Maxpro copy in val is preferred over train
    assert ("val", "1.png", "Maxpro") in kept_labels
    assert ("train", "2.png", "Maxpro") not in kept_labels
    # conflicting group dropped completely
    assert ("train", "3.png", "Fexo") not in kept_labels
    assert ("test", "1.png", "Baclofen") not in kept_labels
    # within-train duplicate: earliest CSV row kept
    assert ("train", "4.png", "Monas") in kept_labels
    assert ("train", "5.png", "Monas") not in kept_labels
    assert report["after"]["duplicate_groups"] == 0
    assert report["after"]["images"] == 6  # 10 raw - 2 conflict - 1 cross-split extra - 1 within-split extra


def test_prepare_writes_report_and_leaves_raw_untouched(tmp_path):
    raw = tmp_path / "Dataset"
    _write_raw_dataset(raw, {
        "train": [("0.png", "Napa", (1, 2, 3), None), ("1.png", "Ace", (4, 5, 6), None)],
        "val": [("0.png", "Fexo", (7, 8, 9), None)],
        "test": [("0.png", "Monas", (11, 12, 13), None)],
    })
    before = (raw / "Training" / "training_words" / "0.png").read_bytes()
    out = tmp_path / "prepared"
    report = prepare_docbd(raw, out, log=None)
    assert (raw / "Training" / "training_words" / "0.png").read_bytes() == before
    assert (out / "dataset.json").is_file() and (out / "prepare_report.json").is_file()
    saved = json.loads((out / "prepare_report.json").read_text())
    assert saved["after"]["images"] == 4 and report["after"]["per_split"]["train"] == 2
    paths = locate_docbd(out)
    train, val, test, pool, info = load_splits("docbd", paths, "IMAGE", "MEDICINE_NAME", "official", 0.1, 123)
    assert [s.label for s in train] == ["Napa", "Ace"] and len(val) == 1 and len(test) == 1
    assert info["official_val"] is True and len(pool) == 3


def test_prepare_refuses_to_overwrite_raw(tmp_path):
    raw = tmp_path / "Dataset"
    _write_raw_dataset(raw, {
        "train": [("0.png", "Napa", (1, 2, 3), None)],
        "val": [("0.png", "Ace", (4, 5, 6), None)],
        "test": [("0.png", "Fexo", (7, 8, 9), None)],
    })
    with pytest.raises(ValueError, match="raw folder"):
        prepare_docbd(raw, raw, log=None)


def test_locate_raw_without_prepare_is_rejected(tmp_path):
    raw = tmp_path / "Dataset"
    _write_raw_dataset(raw, {
        "train": [("0.png", "Napa", (1, 2, 3), None)],
        "val": [("0.png", "Ace", (4, 5, 6), None)],
        "test": [("0.png", "Fexo", (7, 8, 9), None)],
    })
    with pytest.raises(FileNotFoundError, match="prepare_docbd"):
        locate_docbd(raw)


def test_docbd_label_split_pools_official_train_and_val(tmp_path):
    raw = tmp_path / "Dataset"
    train_rows = [(f"{i}.png", f"Drug{i}", (i, i, i), None) for i in range(12)]
    val_rows = [(f"{i}.png", f"Val{i}", (50 + i, 0, 0), None) for i in range(6)]
    test_rows = [(f"{i}.png", f"Test{i}", (0, 50 + i, 0), None) for i in range(4)]
    _write_raw_dataset(raw, {"train": train_rows, "val": val_rows, "test": test_rows})
    out = tmp_path / "prepared"
    prepare_docbd(raw, out, log=None)
    paths = locate_dataset("docbd", out)
    train, val, test, pool, info = load_splits("docbd", paths, "IMAGE", "MEDICINE_NAME", "label", 0.2, 1)
    assert len(pool) == 18 and len(test) == 4
    assert not {s.label.casefold() for s in train} & {s.label.casefold() for s in val}
    assert info["pool_images"] == 18
    # official split keeps the cleaned folders apart
    tr, va, te, _, info2 = load_splits("docbd", paths, "IMAGE", "MEDICINE_NAME", "official", 0.2, 1)
    assert len(tr) == 12 and len(va) == 6 and len(te) == 4 and info2["official_val"] is True


def test_rxhandbd_official_split_rejected(synthetic):
    paths = locate_dataset("rxhandbd", synthetic)
    with pytest.raises(ValueError, match="no official validation"):
        load_splits("rxhandbd", paths, "Images", "Text", "official", 0.1, 1)
    with pytest.raises(ValueError, match="official"):
        split_validation([], 0.1, "official", 1)


def test_rgba_composited_onto_white_before_greyscale(tmp_path):
    path = tmp_path / "ink.png"
    img = np.zeros((6, 8, 4), np.uint8)
    img[:, :, :3] = 0          # transparent pixels often store black RGB
    img[:, :, 3] = 0           # fully transparent background
    img[2:4, 2:6, :3] = 20     # dark ink
    img[2:4, 2:6, 3] = 255
    Image.fromarray(img, mode="RGBA").save(path)
    gray = read_gray(str(path))
    assert gray.shape == (6, 8) and gray.dtype == np.uint8
    assert gray[0, 0] == 255                 # transparent -> white paper
    assert gray[2, 3] < 40                   # ink stays dark
    # naive greyscale decode would keep the transparent background black
    naive = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    assert naive[0, 0] < 10


def test_grey_alpha_and_opaque_rgba_match_expected():
    ga = np.zeros((2, 2, 2), np.uint8)
    ga[:, :, 0] = 10
    ga[:, :, 1] = 0
    assert int(composite_to_gray(ga)[0, 0]) == 255
    rgba = np.zeros((2, 2, 4), np.uint8)
    rgba[:, :, 0] = 30
    rgba[:, :, 1] = 60
    rgba[:, :, 2] = 90
    rgba[:, :, 3] = 255
    bgr = rgba[:, :, :3]
    assert np.array_equal(composite_to_gray(rgba), cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))


def test_jpeg_read_gray_matches_historical_imdecode(tmp_path):
    path = tmp_path / "word.jpg"
    src = np.full((16, 16), 180, np.uint8)
    src[4:12, 4:12] = 40
    cv2.imencode(".jpg", src)[1].tofile(str(path))
    historical = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    assert np.array_equal(read_gray(str(path)), historical)


def test_docbd_dataset_item_uses_pipeline(tmp_path):
    raw = tmp_path / "Dataset"
    _write_raw_dataset(raw, {
        "train": [("0.png", "Napa Extend", (9, 9, 9), None)],
        "val": [("0.png", "Ace", (8, 8, 8), None)],
        "test": [("0.png", "Fexo", (7, 7, 7), None)],
    })
    # rewrite train image as RGBA
    rgba = Image.new("RGBA", (40, 16), (0, 0, 0, 0))
    rgba.paste((10, 10, 10, 255), (4, 4, 30, 12))
    rgba.save(raw / "Training" / "training_words" / "0.png")
    out = tmp_path / "prepared"
    prepare_docbd(raw, out, log=None)
    paths = locate_docbd(out)
    train, *_ = load_splits("docbd", paths, "IMAGE", "MEDICINE_NAME", "official", 0.1, 1)
    ds = WordImageDataset(train, Pipeline("none"), 64, 256, "keep_aspect")
    x, label, i = ds[0]
    assert label == "Napa Extend" and x.shape == (1, 64, 256)
    assert float(x.max()) <= 1.0 and float(x.min()) >= 0.0


def test_rxhandbd_run_name_unchanged_and_docbd_defaults():
    rx = parse_with_yaml(build_train_parser(), ["--pretrained", "x.pth", "--preprocess", "clahe", "--seed", "123"])
    assert rx.dataset == "rxhandbd" and rx.data_root == "data/RxHandBD"
    assert derive_run_name(rx) == "ft_clahe_w256_vlabel_s123"
    doc = parse_with_yaml(build_train_parser(),
                          ["--dataset", "docbd", "--pretrained", "x.pth", "--preprocess", "clahe", "--seed", "123"])
    assert doc.dataset == "docbd"
    assert doc.data_root == "data/DoctorsHandwrittenPrescriptionBD"
    assert doc.image_col == "IMAGE" and doc.text_col == "MEDICINE_NAME"
    assert derive_run_name(doc) == "ft_docbd_clahe_w256_vlabel_s123"
    explicit = parse_with_yaml(build_train_parser(),
                               ["--dataset", "docbd", "--data-root", "elsewhere", "--image-col", "Images"])
    assert explicit.data_root == "elsewhere" and explicit.image_col == "Images"
