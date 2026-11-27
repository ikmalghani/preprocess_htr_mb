import numpy as np
import pytest

from htrmb_ft.data import (WordImageDataset, locate_rxhandbd, read_split, resize_to_input, split_validation, Sample)
from htrmb_ft.preprocess import Pipeline


def test_locate_and_read(synthetic):
    paths = locate_rxhandbd(synthetic)
    assert paths["train_csv"].name == "Train_Label.csv" and paths["test_csv"].name == "Test_Labels.csv"
    tr = read_split(paths["train_csv"], paths["train_dir"])
    assert len(tr) == 24 and all(s.label and s.path for s in tr)


def test_missing_data_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_rxhandbd"):
        locate_rxhandbd(tmp_path)


def test_splits_are_disjoint_and_deterministic():
    samples = [Sample(f"{i}.jpg", f"/x/{i}.jpg", f"w{i % 10}") for i in range(100)]
    for mode in ("random", "by_label"):
        a = split_validation(samples, 0.2, mode, 1)
        b = split_validation(samples, 0.2, mode, 1)
        assert [s.file for s in a[1]] == [s.file for s in b[1]]
        assert not {s.file for s in a[0]} & {s.file for s in a[1]} and len(a[0]) + len(a[1]) == 100
    tr, va = split_validation(samples, 0.2, "by_label", 1)
    assert not {s.label for s in tr} & {s.label for s in va}


def test_resize_modes():
    img = np.full((128, 128), 100, np.uint8)
    assert resize_to_input(img, 64, 256, "stretch").shape == (64, 256)
    k = resize_to_input(img, 64, 256, "keep_aspect")
    assert k.shape == (64, 256) and k[:, -1].min() == 255 and k[:, 0].max() == 100


def test_dataset_item(synthetic):
    paths = locate_rxhandbd(synthetic)
    s = read_split(paths["train_csv"], paths["train_dir"])[:3]
    ds = WordImageDataset(s, Pipeline("none"), 64, 256, train=True, augment=True)
    x, label, i = ds[0]
    assert x.shape == (1, 64, 256) and 0.0 <= float(x.min()) and float(x.max()) <= 1.0 and label == s[0].label
