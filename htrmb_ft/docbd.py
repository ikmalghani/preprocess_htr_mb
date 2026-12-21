"""Prepare Doctor's Handwritten Prescription BD for HTR-MB fine-tuning.

Raw layout (Mendeley Data v2 ``zjjtptvn6f`` / Kaggle ``mamun1113/doctors-handwritten-prescription-bd-dataset``)::

    Dataset/Training/training_words/*.png
    Dataset/Training/training_labels.csv          # IMAGE,MEDICINE_NAME,GENERIC_NAME
    Dataset/Validation/validation_words/*.png
    Dataset/Validation/validation_labels.csv
    Dataset/Testing/testing_words/*.png
    Dataset/Testing/testing_labels.csv

The raw release contains exact duplicate images, including copies that leak across train/val/test and a few groups
whose ``MEDICINE_NAME`` labels disagree. ``prepare_docbd`` never writes into the raw folder: it drops every conflicting
group, keeps one copy of each remaining identical image (preferring test, then validation, then training, so evaluation
images stay put), and writes a clean prepared tree plus a JSON report.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .data import normalise_label

IMAGE_COL = "IMAGE"
TEXT_COL = "MEDICINE_NAME"
GENERIC_COL = "GENERIC_NAME"

# Official folder names and the split key used in reports.
RAW_SPLITS = (
    ("train", "Training", "training_words", "training_labels.csv"),
    ("val", "Validation", "validation_words", "validation_labels.csv"),
    ("test", "Testing", "testing_words", "testing_labels.csv"),
)
# Keep the evaluation copy when the same bytes appear in more than one split.
KEEP_PRIORITY = {"test": 0, "val": 1, "train": 2}

PREPARED_MARKER = "dataset.json"
REPORT_NAME = "prepare_report.json"


@dataclass
class RawRow:
    split: str
    image: str
    label: str
    generic: str
    path: Path
    sha256: str
    order: int  # row index in the original CSV, for a deterministic keep choice


@dataclass
class DedupResult:
    kept: dict[str, list[RawRow]]
    report: dict = field(default_factory=dict)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_raw_dataset_root(path) -> Path:
    """Accept the extracted ``Dataset/`` folder or a parent that contains it."""
    path = Path(path)
    candidates = [path, path / "Dataset"]
    if path.is_dir():
        candidates.extend(sorted(p for p in path.iterdir() if p.is_dir()))
    seen = set()
    for cand in candidates:
        key = str(cand.resolve()) if cand.exists() else str(cand)
        if key in seen:
            continue
        seen.add(key)
        if _looks_like_raw_or_prepared(cand):
            return cand
    raise FileNotFoundError(
        f"Could not find Doctor's Handwritten Prescription BD under {path}. Expected "
        "Training/training_labels.csv, Validation/validation_labels.csv and Testing/testing_labels.csv "
        "(pass the extracted Dataset/ folder).")


def _looks_like_raw_or_prepared(root: Path) -> bool:
    return all((root / folder / csv_name).is_file() for _, folder, _words, csv_name in RAW_SPLITS)


def _split_dirs(root: Path, split_key: str) -> tuple[Path, Path]:
    for key, folder, words, csv_name in RAW_SPLITS:
        if key == split_key:
            return root / folder / csv_name, root / folder / words
    raise KeyError(split_key)


def read_raw_split(root: Path, split_key: str) -> list[RawRow]:
    csv_path, img_dir = _split_dirs(root, split_key)
    if not csv_path.is_file():
        raise FileNotFoundError(f"missing label CSV: {csv_path}")
    if not img_dir.is_dir():
        raise FileNotFoundError(f"missing image folder: {img_dir}")
    rows = []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [c.strip() for c in (reader.fieldnames or [])]
        if IMAGE_COL not in reader.fieldnames or TEXT_COL not in reader.fieldnames:
            raise KeyError(f"{csv_path} has columns {reader.fieldnames}; expected {IMAGE_COL!r} and {TEXT_COL!r}")
        missing = []
        for order, row in enumerate(reader):
            name = (row.get(IMAGE_COL) or "").strip()
            label = normalise_label(row.get(TEXT_COL) or "")
            generic = normalise_label(row.get(GENERIC_COL) or "")
            if not name:
                continue
            if not label:
                raise ValueError(f"{csv_path}: empty {TEXT_COL} for image {name!r}")
            img_path = img_dir / name
            if not img_path.is_file():
                missing.append(str(img_path))
                continue
            rows.append(RawRow(split_key, name, label, generic, img_path, file_sha256(img_path), order))
        if missing:
            raise FileNotFoundError(f"{len(missing)} images listed in {csv_path} are missing, e.g. {missing[:3]}")
    return rows


def load_raw_rows(raw_root: Path) -> dict[str, list[RawRow]]:
    raw_root = find_raw_dataset_root(raw_root)
    return {key: read_raw_split(raw_root, key) for key, *_ in RAW_SPLITS}


def _group_stats(rows: list[RawRow]) -> dict:
    by_hash: dict[str, list[RawRow]] = defaultdict(list)
    for r in rows:
        by_hash[r.sha256].append(r)
    dup_groups = {h: g for h, g in by_hash.items() if len(g) > 1}
    extra_images = sum(len(g) - 1 for g in dup_groups.values())
    involved = sum(len(g) for g in dup_groups.values())
    cross = []
    within = []
    for h, g in dup_groups.items():
        splits = {r.split for r in g}
        if len(splits) > 1:
            cross.append(h)
        else:
            within.append(h)
    pair_counts = {"train_val": 0, "train_test": 0, "val_test": 0}
    for h in cross:
        splits = {r.split for r in by_hash[h]}
        if "train" in splits and "val" in splits:
            pair_counts["train_val"] += 1
        if "train" in splits and "test" in splits:
            pair_counts["train_test"] += 1
        if "val" in splits and "test" in splits:
            pair_counts["val_test"] += 1
    conflicting = [h for h, g in dup_groups.items() if len({r.label for r in g}) > 1]
    return dict(
        images=len(rows),
        unique_hashes=len(by_hash),
        duplicate_groups=len(dup_groups),
        duplicate_images_involved=involved,
        extra_duplicate_images=extra_images,
        within_split_duplicate_groups=len(within),
        cross_split_duplicate_groups=len(cross),
        cross_split_pairs=pair_counts,
        conflicting_label_groups=len(conflicting),
        per_split={k: sum(1 for r in rows if r.split == k) for k, *_ in RAW_SPLITS},
        unique_labels=len({r.label for r in rows}),
    )


def deduplicate_rows(splits: dict[str, list[RawRow]]) -> DedupResult:
    """Drop conflicting-label groups entirely; keep one copy of every remaining identical image.

    Cross-split copies are resolved by keeping the test image if present, otherwise the validation image, otherwise
    the training image. Ties inside a split keep the earliest CSV row, then the lexicographically first filename.
    """
    all_rows = [r for key, *_ in RAW_SPLITS for r in splits[key]]
    before = _group_stats(all_rows)
    by_hash: dict[str, list[RawRow]] = defaultdict(list)
    for r in all_rows:
        by_hash[r.sha256].append(r)

    kept_rows: list[RawRow] = []
    dropped_conflict: list[RawRow] = []
    dropped_duplicate: list[RawRow] = []
    conflict_groups = 0
    cross_split_groups_resolved = 0
    within_split_groups_resolved = 0

    for sha, group in by_hash.items():
        labels = {r.label for r in group}
        if len(labels) > 1:
            conflict_groups += 1
            dropped_conflict.extend(group)
            continue
        if len(group) == 1:
            kept_rows.append(group[0])
            continue
        splits_in_group = {r.split for r in group}
        if len(splits_in_group) > 1:
            cross_split_groups_resolved += 1
        else:
            within_split_groups_resolved += 1
        winner = min(group, key=lambda r: (KEEP_PRIORITY[r.split], r.order, r.image, r.split))
        kept_rows.append(winner)
        dropped_duplicate.extend(r for r in group if r is not winner)

    kept = {key: [] for key, *_ in RAW_SPLITS}
    for r in kept_rows:
        kept[r.split].append(r)
    for key in kept:
        kept[key].sort(key=lambda r: (r.order, r.image))

    after_rows = [r for key, *_ in RAW_SPLITS for r in kept[key]]
    after = _group_stats(after_rows)
    hashes_by_split = {key: {r.sha256 for r in kept[key]} for key, *_ in RAW_SPLITS}
    leak_train_val = hashes_by_split["train"] & hashes_by_split["val"]
    leak_train_test = hashes_by_split["train"] & hashes_by_split["test"]
    leak_val_test = hashes_by_split["val"] & hashes_by_split["test"]

    report = dict(
        dataset="docbd",
        before=before,
        removed=dict(
            conflicting_label_groups=conflict_groups,
            images_in_conflicting_groups=len(dropped_conflict),
            cross_split_duplicate_groups=cross_split_groups_resolved,
            within_split_duplicate_groups=within_split_groups_resolved,
            extra_duplicate_images=len(dropped_duplicate),
            images_dropped_total=len(dropped_conflict) + len(dropped_duplicate),
        ),
        after=after,
        leakage_after=dict(
            train_val=len(leak_train_val),
            train_test=len(leak_train_test),
            val_test=len(leak_val_test),
        ),
        keep_priority=["test", "val", "train"],
        label_field=TEXT_COL,
    )
    if any(report["leakage_after"].values()) or after["duplicate_groups"] or after["conflicting_label_groups"]:
        raise RuntimeError(f"internal error: prepared splits are not clean: {report['leakage_after']}")
    return DedupResult(kept=kept, report=report)


def _write_split(out_root: Path, split_key: str, rows: list[RawRow]) -> None:
    for key, folder, words, csv_name in RAW_SPLITS:
        if key != split_key:
            continue
        img_dir = out_root / folder / words
        img_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_root / folder / csv_name
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([IMAGE_COL, TEXT_COL, GENERIC_COL])
            for r in rows:
                dest = img_dir / r.image
                if dest.resolve() != r.path.resolve():
                    shutil.copy2(r.path, dest)
                w.writerow([r.image, r.label, r.generic])
        return
    raise KeyError(split_key)


def format_report(report: dict) -> str:
    b, rem, a = report["before"], report["removed"], report["after"]
    pairs = b["cross_split_pairs"]
    lines = [
        "Doctor's Handwritten Prescription BD preparation",
        f"  before: {b['images']} images | {b['unique_hashes']} unique hashes | "
        f"{b['duplicate_groups']} duplicate groups ({b['duplicate_images_involved']} images involved, "
        f"{b['extra_duplicate_images']} extras)",
        f"          splits train/val/test = {b['per_split']['train']}/{b['per_split']['val']}/{b['per_split']['test']} | "
        f"{b['unique_labels']} distinct {TEXT_COL} labels",
        f"          conflicting-label groups: {b['conflicting_label_groups']}",
        f"          cross-split duplicate groups: {b['cross_split_duplicate_groups']} "
        f"(train/val {pairs['train_val']}, train/test {pairs['train_test']}, val/test {pairs['val_test']})",
        f"          within-split duplicate groups: {b['within_split_duplicate_groups']}",
        f"  removed: {rem['conflicting_label_groups']} conflicting groups "
        f"({rem['images_in_conflicting_groups']} images dropped completely)",
        f"           {rem['cross_split_duplicate_groups']} cross-split leak groups, "
        f"{rem['within_split_duplicate_groups']} within-split duplicate groups "
        f"({rem['extra_duplicate_images']} extra copies dropped)",
        f"           {rem['images_dropped_total']} images dropped in total",
        f"  after:  {a['images']} images | {a['unique_hashes']} unique hashes | "
        f"splits train/val/test = {a['per_split']['train']}/{a['per_split']['val']}/{a['per_split']['test']} | "
        f"{a['unique_labels']} labels",
        f"          remaining duplicate groups: {a['duplicate_groups']} | "
        f"cross-split leakage train/val={report['leakage_after']['train_val']} "
        f"train/test={report['leakage_after']['train_test']} val/test={report['leakage_after']['val_test']}",
    ]
    return "\n".join(lines)


def prepare_docbd(raw_root, out_root, log=print) -> dict:
    """Clean ``raw_root`` into ``out_root``. Raw files are only read. Returns the JSON-serialisable report."""
    raw_root = find_raw_dataset_root(raw_root)
    out_root = Path(out_root)
    if out_root.resolve() == raw_root.resolve():
        raise ValueError("refusing to write the prepared dataset on top of the raw folder; pass a different --out")
    splits = load_raw_rows(raw_root)
    result = deduplicate_rows(splits)
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    for key, *_ in RAW_SPLITS:
        _write_split(out_root, key, result.kept[key])
    report = dict(result.report, raw_root=str(raw_root.resolve()), out_root=str(out_root.resolve()))
    (out_root / REPORT_NAME).write_text(json.dumps(report, indent=1), encoding="utf-8")
    marker = dict(
        name="docbd",
        prepared=True,
        image_col=IMAGE_COL,
        text_col=TEXT_COL,
        generic_col=GENERIC_COL,
        raw_root=str(raw_root.resolve()),
        splits={key: len(result.kept[key]) for key, *_ in RAW_SPLITS},
        report=REPORT_NAME,
    )
    (out_root / PREPARED_MARKER).write_text(json.dumps(marker, indent=1), encoding="utf-8")
    if log:
        log(format_report(report))
        log(f"wrote prepared dataset to {out_root.resolve()}")
        log(f"report: {(out_root / REPORT_NAME).resolve()}")
    return report
