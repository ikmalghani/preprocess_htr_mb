"""Helpers for scripts/sweep.py: reading finished runs and aggregating them over seeds (no pandas needed)."""
from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

DEFAULT_METHODS = ["none", "normalise", "clahe", "denoise", "median", "sharpen", "otsu", "adaptive", "sauvola", "deskew"]
DEFAULT_CHAINS = ["clahe+deskew", "denoise+clahe", "clahe+sauvola"]
DEFAULT_SEEDS = [123, 456, 789]

# per-run columns of results/sweep_runs.csv
RUN_FIELDS = ["method", "seed", "val_split", "status", "run_name", "test_CER", "test_WER", "test_exact",
              "seen_CER", "seen_WER", "seen_exact", "seen_n", "unseen_CER", "unseen_WER", "unseen_exact", "unseen_n",
              "test_n", "best_epoch", "epochs_run", "val_CER", "val_WER", "train_min", "wall_min", "error", "run_dir"]

# metrics aggregated (mean ± sample std over seeds) in results/sweep_summary.*
AGG_METRICS = [("test_CER", "test CER %"), ("test_WER", "test WER %"), ("test_exact", "exact match %"),
               ("seen_CER", "seen CER %"), ("unseen_CER", "unseen CER %"), ("val_CER", "val CER %"),
               ("best_epoch", "best epoch"), ("train_min", "train min")]


def _read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def run_status(run_dir: Path) -> str:
    """'done' (trained + evaluated), 'trained' (needs evaluation), 'partial' (has last.pth), or 'new'."""
    run_dir = Path(run_dir)
    if (run_dir / "train_summary.json").is_file() and (run_dir / "best.pth").is_file():
        return "done" if (run_dir / "test_metrics.json").is_file() else "trained"
    if (run_dir / "last.pth").is_file():
        return "partial"
    return "new"


def collect_run(run_dir: Path, method: str, seed: int, val_split: str) -> dict:
    """One row of sweep_runs.csv from the files a run leaves behind."""
    run_dir = Path(run_dir)
    row = {k: "" for k in RUN_FIELDS}
    row.update(method=method, seed=seed, val_split=val_split, run_name=run_dir.name, run_dir=str(run_dir))
    rec = _read_json(run_dir / "sweep_status.json") or {}
    tm = _read_json(run_dir / "test_metrics.json")
    ts = _read_json(run_dir / "train_summary.json")
    if rec.get("wall_seconds") is not None:
        row["wall_min"] = round(rec["wall_seconds"] / 60, 2)
    if tm is None:
        row["status"] = rec.get("status") or "not run"
        row["error"] = rec.get("error", "")
        return row
    row["status"] = "ok"
    for prefix, key in (("test", "all"), ("seen", "seen_labels"), ("unseen", "unseen_labels")):
        m = tm.get(key) or {}
        row[f"{prefix}_CER"] = m.get("CER")
        row[f"{prefix}_WER"] = m.get("WER")
        row[f"{prefix}_exact"] = m.get("exact_match")
        if prefix != "test":
            row[f"{prefix}_n"] = m.get("n")
        else:
            row["test_n"] = m.get("n")
    row["best_epoch"] = tm.get("checkpoint_epoch")
    row["val_CER"] = tm.get("checkpoint_val_CER")
    row["val_WER"] = tm.get("checkpoint_val_WER")
    if ts:
        row["best_epoch"] = ts.get("best_epoch", row["best_epoch"])
        row["val_CER"] = ts.get("best_val_CER", row["val_CER"])
        row["val_WER"] = ts.get("best_val_WER", row["val_WER"])
        row["epochs_run"] = ts.get("epochs_run")
        if ts.get("train_seconds") is not None:
            row["train_min"] = round(ts["train_seconds"] / 60, 2)
    return row


def _num(v):
    if v is None or v == "":
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else x


def mean_std(values) -> tuple[float | None, float | None]:
    xs = [x for x in (_num(v) for v in values) if x is not None]
    if not xs:
        return None, None
    return statistics.fmean(xs), (statistics.stdev(xs) if len(xs) > 1 else None)


def aggregate(rows: list[dict]) -> list[dict]:
    """Group successful runs by (method, val_split); mean and sample standard deviation over seeds; sort by test CER."""
    groups: dict[tuple, list[dict]] = {}
    planned: dict[tuple, int] = {}
    for r in rows:
        key = (r["method"], r.get("val_split", ""))
        planned[key] = planned.get(key, 0) + 1
        if r.get("status") == "ok":
            groups.setdefault(key, []).append(r)
    out = []
    for key, n_planned in planned.items():
        ok = groups.get(key, [])
        rec = dict(method=key[0], val_split=key[1], n_runs=len(ok), n_planned=n_planned,
                   seeds=" ".join(str(r["seed"]) for r in sorted(ok, key=lambda r: int(r["seed"]))))
        for m, _label in AGG_METRICS:
            mu, sd = mean_std(r.get(m) for r in ok)
            rec[f"{m}_mean"], rec[f"{m}_std"] = mu, sd
        out.append(rec)
    out.sort(key=lambda r: (r["test_CER_mean"] is None, r["test_CER_mean"] if r["test_CER_mean"] is not None else 0.0, r["method"]))
    for i, r in enumerate(out, 1):
        r["rank"] = i if r["test_CER_mean"] is not None else ""
    return out


def _fmt(mu, sd, digits=2):
    if mu is None:
        return "n/a"
    return f"{mu:.{digits}f}" if sd is None else f"{mu:.{digits}f} ± {sd:.{digits}f}"


def write_runs_csv(rows: list[dict], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RUN_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def write_summary(summary: list[dict], csv_path: Path, md_path: Path, title_note: str = "",
                 dataset_title: str = "RxHandBD") -> None:
    csv_path, md_path = Path(csv_path), Path(md_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["rank", "method", "val_split", "n_runs", "n_planned", "seeds"]
    for m, _ in AGG_METRICS:
        fields += [f"{m}_mean", f"{m}_std"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in summary:
            w.writerow({k: ("" if r.get(k) is None else (round(r[k], 4) if isinstance(r.get(k), float) else r.get(k)))
                        for k in fields})
    head = ["#", "method", "runs"] + [label for _, label in AGG_METRICS]
    lines = [f"# Pre-processing sweep: {dataset_title} test set", ""]
    if title_note:
        lines += [title_note, ""]
    lines += ["Mean ± sample standard deviation over seeds (a single value means only one run finished). "
              "Sorted by mean test CER (lower is better). 'seen'/'unseen' = test images whose word does / does not occur "
              "in the images the model was trained on.", ""]
    lines.append("| " + " | ".join(head) + " |")
    lines.append("|" + "|".join(["---:", ":---", "---:"] + ["---:"] * len(AGG_METRICS)) + "|")
    for r in summary:
        cells = [str(r["rank"]), f"`{r['method']}`", f"{r['n_runs']}/{r['n_planned']}"]
        for m, _ in AGG_METRICS:
            digits = 1 if m in ("best_epoch", "train_min") else 2
            cells.append(_fmt(r[f"{m}_mean"], r[f"{m}_std"], digits))
        lines.append("| " + " | ".join(cells) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
