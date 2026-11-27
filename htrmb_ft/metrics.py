"""CER / WER (corpus level) with Levenshtein distance.

CER = sum of character edit distances / total number of reference characters.
WER = sum of word edit distances (words = whitespace-separated tokens) / total number of reference words.
Both are returned in per cent. Most RxHandBD labels are single words (about 13 % contain a space).
"""
from __future__ import annotations

from rapidfuzz.distance import Levenshtein


def per_sample(refs, hyps):
    rows = []
    for r, h in zip(refs, hyps):
        rw, hw = r.split(), h.split()
        rows.append(dict(ref_chars=len(r), char_edits=Levenshtein.distance(r, h),
                         ref_words=len(rw), word_edits=Levenshtein.distance(rw, hw), exact=int(r == h)))
    return rows


def summarise(rows) -> dict:
    n = len(rows)
    if n == 0:
        return dict(n=0, CER=float("nan"), WER=float("nan"), exact_match=float("nan"))
    rc = sum(r["ref_chars"] for r in rows)
    rw = sum(r["ref_words"] for r in rows)
    return dict(n=n,
                CER=100.0 * sum(r["char_edits"] for r in rows) / max(1, rc),
                WER=100.0 * sum(r["word_edits"] for r in rows) / max(1, rw),
                exact_match=100.0 * sum(r["exact"] for r in rows) / n)


def cer_wer(refs, hyps) -> tuple[float, float]:
    s = summarise(per_sample(refs, hyps))
    return s["CER"], s["WER"]
