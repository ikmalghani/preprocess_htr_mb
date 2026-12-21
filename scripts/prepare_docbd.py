#!/usr/bin/env python
"""Clean Doctor's Handwritten Prescription BD and write a prepared dataset for train.py / evaluate.py / sweep.py.

    python scripts/prepare_docbd.py --raw path/to/Dataset --out data/DoctorsHandwrittenPrescriptionBD

``--raw`` is the extracted ``Dataset/`` folder (Training / Validation / Testing). The raw files are never modified.
Exact-hash duplicates are removed: groups with conflicting MEDICINE_NAME labels are dropped completely, and remaining
identical images are kept once (test preferred over validation over training) so the three splits share no image.
Counts before/after, conflicting groups and cross-split leaks are printed and written to ``prepare_report.json``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from htrmb_ft.docbd import prepare_docbd  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="extracted Dataset/ folder (or a parent that contains it)")
    ap.add_argument("--out", default="data/DoctorsHandwrittenPrescriptionBD",
                    help="prepared output folder (default: data/DoctorsHandwrittenPrescriptionBD)")
    a = ap.parse_args(argv)
    prepare_docbd(a.raw, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
