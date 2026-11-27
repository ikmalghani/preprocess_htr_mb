#!/usr/bin/env python
"""Download RxHandBD (the "AI compatible" RxHandBD.zip, ~32 MB) from Zenodo, check its MD5 and unzip it.

Source:  https://zenodo.org/records/18478741   (A. "RxHandBD: A Handwritten Prescription Word Image Dataset", MIT licence)
Usage:   python scripts/download_rxhandbd.py [--dest data/RxHandBD]
"""
import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/api/records/18478741/files/RxHandBD.zip/content"
MD5 = "c096859fcccb33655edaf34e4c1e7a06"  # as published in the Zenodo record's file metadata


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="data/RxHandBD")
    ap.add_argument("--keep-zip", action="store_true")
    a = ap.parse_args()
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    zpath = dest.parent / "RxHandBD.zip"
    if not (zpath.is_file() and md5(zpath) == MD5):
        print(f"downloading {URL} -> {zpath}")
        req = urllib.request.Request(URL, headers={"User-Agent": "htrmb-ft-downloader"})
        with urllib.request.urlopen(req) as r, open(zpath, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
    got = md5(zpath)
    if got != MD5:
        sys.exit(f"MD5 mismatch: expected {MD5}, got {got}. Download RxHandBD.zip manually from https://zenodo.org/records/18478741")
    print("MD5 OK; extracting ...")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(dest)
    if not a.keep_zip:
        zpath.unlink()
    print("done:", dest.resolve())
    for p in sorted(dest.rglob("*.csv")):
        print("  ", p)


if __name__ == "__main__":
    main()
