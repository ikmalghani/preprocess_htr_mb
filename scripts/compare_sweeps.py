#!/usr/bin/env python
"""Compare RxHandBD and Doctor's Handwritten Prescription BD pre-processing sweep summaries side by side.

    python scripts/compare_sweeps.py
    python scripts/compare_sweeps.py --rxhandbd results/sweep_summary.csv --docbd results/docbd/sweep_summary.csv

Writes ``results/compare_rxhandbd_docbd.csv`` and ``.md`` by default. Methods are joined by name; missing runs stay blank.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

METRICS = [
    ("test_CER_mean", "test_CER_std", "test CER %"),
    ("test_WER_mean", "test_WER_std", "test WER %"),
    ("test_exact_mean", "test_exact_std", "exact match %"),
    ("unseen_CER_mean", "unseen_CER_std", "unseen CER %"),
    ("val_CER_mean", "val_CER_std", "val CER %"),
]


def _read_summary(path: Path) -> dict[str, dict]:
    if not path.is_file():
        raise SystemExit(f"summary not found: {path}")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {r["method"]: r for r in rows}


def _fmt(row: dict | None, mean_key: str, std_key: str) -> str:
    if not row or row.get(mean_key) in (None, ""):
        return ""
    mu = float(row[mean_key])
    sd = row.get(std_key)
    if sd in (None, ""):
        return f"{mu:.2f}"
    return f"{mu:.2f} ± {float(sd):.2f}"


def compare(rx_rows: dict[str, dict], doc_rows: dict[str, dict]) -> list[dict]:
    methods = list(dict.fromkeys([*rx_rows, *doc_rows]))
    # Keep RxHandBD ranking first when available, then any DocBD-only methods.
    ranked = sorted(methods, key=lambda m: (
        rx_rows.get(m, {}).get("rank") in (None, ""),
        int(rx_rows[m]["rank"]) if m in rx_rows and str(rx_rows[m].get("rank", "")).isdigit() else 10**9,
        m,
    ))
    out = []
    for method in ranked:
        rec = {"method": method}
        rx, doc = rx_rows.get(method), doc_rows.get(method)
        rec["rxhandbd_rank"] = (rx or {}).get("rank", "")
        rec["docbd_rank"] = (doc or {}).get("rank", "")
        rec["rxhandbd_runs"] = f"{(rx or {}).get('n_runs', '')}/{(rx or {}).get('n_planned', '')}" if rx else ""
        rec["docbd_runs"] = f"{(doc or {}).get('n_runs', '')}/{(doc or {}).get('n_planned', '')}" if doc else ""
        for mean_key, std_key, _label in METRICS:
            rec[f"rxhandbd_{mean_key}"] = (rx or {}).get(mean_key, "")
            rec[f"rxhandbd_{std_key}"] = (rx or {}).get(std_key, "")
            rec[f"docbd_{mean_key}"] = (doc or {}).get(mean_key, "")
            rec[f"docbd_{std_key}"] = (doc or {}).get(std_key, "")
            rec[f"rxhandbd_{mean_key}_fmt"] = _fmt(rx, mean_key, std_key)
            rec[f"docbd_{mean_key}_fmt"] = _fmt(doc, mean_key, std_key)
        if rx and doc and rx.get("test_CER_mean") not in (None, "") and doc.get("test_CER_mean") not in (None, ""):
            rec["delta_test_CER"] = round(float(doc["test_CER_mean"]) - float(rx["test_CER_mean"]), 4)
        else:
            rec["delta_test_CER"] = ""
        out.append(rec)
    return out


def write_compare(rows: list[dict], csv_path: Path, md_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["method", "rxhandbd_rank", "docbd_rank", "rxhandbd_runs", "docbd_runs"]
    for mean_key, std_key, _ in METRICS:
        fields += [f"rxhandbd_{mean_key}", f"rxhandbd_{std_key}", f"docbd_{mean_key}", f"docbd_{std_key}"]
    fields.append("delta_test_CER")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    head = ["method", "RxHandBD test CER %", "DocBD test CER %", "Δ DocBD−RxHandBD",
            "RxHandBD WER %", "DocBD WER %", "RxHandBD unseen CER %", "DocBD unseen CER %"]
    lines = [
        "# Pre-processing sweep: RxHandBD vs Doctor's Handwritten Prescription BD",
        "",
        "Mean ± sample standard deviation over seeds. Δ is DocBD mean test CER minus RxHandBD mean test CER "
        "(positive = higher error on DocBD). Absolute CER is not a claim that one dataset is harder in isolation: "
        "the official test sets, image sizes and label vocabularies differ.",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "|".join([":---"] + ["---:"] * (len(head) - 1)) + "|",
    ]
    for r in rows:
        delta = r["delta_test_CER"]
        delta_s = "" if delta == "" else f"{float(delta):+.2f}"
        cells = [
            f"`{r['method']}`",
            r["rxhandbd_test_CER_mean_fmt"],
            r["docbd_test_CER_mean_fmt"],
            delta_s,
            r["rxhandbd_test_WER_mean_fmt"],
            r["docbd_test_WER_mean_fmt"],
            r["rxhandbd_unseen_CER_mean_fmt"],
            r["docbd_unseen_CER_mean_fmt"],
        ]
        lines.append("| " + " | ".join(cells) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rxhandbd", default="results/sweep_summary.csv")
    ap.add_argument("--docbd", default="results/docbd/sweep_summary.csv")
    ap.add_argument("--out-csv", default="results/compare_rxhandbd_docbd.csv")
    ap.add_argument("--out-md", default="results/compare_rxhandbd_docbd.md")
    a = ap.parse_args(argv)
    rows = compare(_read_summary(Path(a.rxhandbd)), _read_summary(Path(a.docbd)))
    write_compare(rows, Path(a.out_csv), Path(a.out_md))
    print(Path(a.out_md).read_text(encoding="utf-8"))
    print(f"wrote {a.out_csv} and {a.out_md}")
    return rows


if __name__ == "__main__":
    main()
