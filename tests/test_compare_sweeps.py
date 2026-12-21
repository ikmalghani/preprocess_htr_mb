import csv
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("compare_sweeps", ROOT / "scripts" / "compare_sweeps.py")
compare_sweeps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare_sweeps)
compare, write_compare = compare_sweeps.compare, compare_sweeps.write_compare


def _write_summary(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["rank", "method", "n_runs", "n_planned", "test_CER_mean", "test_CER_std",
              "test_WER_mean", "test_WER_std", "test_exact_mean", "test_exact_std",
              "unseen_CER_mean", "unseen_CER_std", "val_CER_mean", "val_CER_std"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def test_compare_sweeps_joins_methods(tmp_path):
    rx = tmp_path / "rx.csv"
    doc = tmp_path / "doc.csv"
    _write_summary(rx, [
        dict(rank=1, method="clahe", n_runs=3, n_planned=3, test_CER_mean=25, test_CER_std=1,
             test_WER_mean=50, test_WER_std=2, test_exact_mean=40, test_exact_std=1,
             unseen_CER_mean=28, unseen_CER_std=1, val_CER_mean=12, val_CER_std=0.5),
        dict(rank=2, method="none", n_runs=3, n_planned=3, test_CER_mean=28, test_CER_std=1,
             test_WER_mean=55, test_WER_std=2, test_exact_mean=36, test_exact_std=1,
             unseen_CER_mean=31, unseen_CER_std=1, val_CER_mean=14, val_CER_std=0.5),
    ])
    _write_summary(doc, [
        dict(rank=1, method="none", n_runs=3, n_planned=3, test_CER_mean=30, test_CER_std=1.5,
             test_WER_mean=60, test_WER_std=2, test_exact_mean=33, test_exact_std=1,
             unseen_CER_mean=34, unseen_CER_std=1, val_CER_mean=16, val_CER_std=0.5),
        dict(rank=2, method="clahe", n_runs=3, n_planned=3, test_CER_mean=27, test_CER_std=1,
             test_WER_mean=52, test_WER_std=2, test_exact_mean=38, test_exact_std=1,
             unseen_CER_mean=29, unseen_CER_std=1, val_CER_mean=13, val_CER_std=0.5),
    ])
    rows = compare(compare_sweeps._read_summary(rx), compare_sweeps._read_summary(doc))
    assert [r["method"] for r in rows] == ["clahe", "none"]
    assert rows[0]["delta_test_CER"] == 2.0
    write_compare(rows, tmp_path / "out.csv", tmp_path / "out.md")
    md = (tmp_path / "out.md").read_text()
    assert "25.00 ± 1.00" in md and "27.00 ± 1.00" in md and "+2.00" in md
