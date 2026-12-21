#!/usr/bin/env python
"""Evaluate a fine-tuned checkpoint: CER / WER on the dataset test split (or the validation split) + predictions CSV.

    python evaluate.py --checkpoint runs/<run>/best.pth
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from htrmb_ft.data import WordImageDataset, collate
from htrmb_ft.datasets import canonical_dataset, default_columns, default_data_root, display_name, load_splits, locate_dataset
from htrmb_ft.engine import predict
from htrmb_ft.inference import add_model_override_args, load_checkpoint
from htrmb_ft.metrics import per_sample, summarise
from htrmb_ft.utils import pick_device, resolve_amp


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", choices=["test", "val"], default="test")
    p.add_argument("--dataset", default=None, help="default: the value used for training (rxhandbd if the checkpoint predates --dataset)")
    p.add_argument("--data-root", default=None, help="default: the value used for training")
    p.add_argument("--train-csv"); p.add_argument("--val-csv"); p.add_argument("--test-csv")
    p.add_argument("--train-dir"); p.add_argument("--val-dir"); p.add_argument("--test-dir")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--out-dir", default=None, help="default: next to the checkpoint")
    p.add_argument("--tag", default=None, help="suffix for the output file names")
    add_model_override_args(p)
    args = p.parse_args(argv)

    device = pick_device(args.device)
    amp_dtype, _ = resolve_amp(args.amp, device)
    bundle = load_checkpoint(args.checkpoint, args)
    cfg, charset = bundle["cfg"], bundle["charset"]
    model = bundle["model"].to(device)

    dataset = canonical_dataset(args.dataset or cfg.get("dataset", "rxhandbd"))
    data_root = args.data_root or cfg.get("data_root") or default_data_root(dataset)
    try:
        paths = locate_dataset(dataset, data_root,
                               args.train_csv or cfg.get("train_csv"), args.test_csv or cfg.get("test_csv"),
                               args.train_dir or cfg.get("train_dir"), args.test_dir or cfg.get("test_dir"),
                               args.val_csv or cfg.get("val_csv"), args.val_dir or cfg.get("val_dir"))
    except (FileNotFoundError, ValueError, KeyError) as e:
        raise SystemExit(str(e)) from e
    default_image, default_text = default_columns(dataset)
    image_col = cfg.get("image_col", default_image)
    text_col = cfg.get("text_col", default_text)
    # rebuild exactly the split used in training (checkpoints from before the label split have val_split 'random')
    val_split = cfg.get("val_split", "random")
    split_seed = cfg.get("split_seed")
    split_seed = cfg.get("seed", 123) if split_seed is None else split_seed
    try:
        train_s, val_s, test_s, _pool, _info = load_splits(
            dataset, paths, image_col, text_col, val_split, cfg.get("val_fraction", 0.1), split_seed,
            cfg.get("max_train_samples") or 0)
    except (FileNotFoundError, ValueError, KeyError) as e:
        raise SystemExit(str(e)) from e
    if args.split == "val":
        samples = val_s
    else:
        if not test_s:
            raise SystemExit("test CSV not found (looked for *Test_Label*.csv); pass --test-csv / --test-dir")
        samples = test_s
    seen = {s.label for s in train_s}  # labels present in the training images actually used for fitting
    unknown = sorted({c for s in samples for c in charset.unknown(s.label)})
    if unknown:
        print(f"note: reference characters outside the training charset (the model cannot output them): {unknown}")

    ds = WordImageDataset(samples, bundle["pipeline"], bundle["height"], bundle["width"], bundle["resize_mode"])
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate)
    res = predict(model, loader, charset, device, amp_dtype, with_confidence=True)
    rows = per_sample(res["refs"], res["preds"])
    for r, i in zip(rows, res["idx"]):
        r["file"] = samples[i].file
        r["seen_label"] = samples[i].label in seen

    out_dir = Path(args.out_dir) if args.out_dir else Path(args.checkpoint).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    csv_path = out_dir / f"{args.split}_predictions{tag}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "reference", "prediction", "correct", "char_edits", "ref_chars", "word_edits", "ref_words",
                    "seen_label", "confidence"])
        for r, ref, hyp, conf in zip(rows, res["refs"], res["preds"], res["conf"]):
            w.writerow([r["file"], ref, hyp, r["exact"], r["char_edits"], r["ref_chars"], r["word_edits"], r["ref_words"],
                        int(r["seen_label"]), f"{conf:.4f}"])
    metrics = dict(split=args.split, dataset=dataset, checkpoint=str(args.checkpoint), preprocess=bundle["preprocess"],
                   checkpoint_epoch=bundle["ck"].get("epoch"), checkpoint_val_CER=bundle["ck"].get("val_cer"),
                   checkpoint_val_WER=bundle["ck"].get("val_wer"), seed=cfg.get("seed"), val_split=val_split,
                   split_seed=split_seed, run_dir=str(Path(args.checkpoint).resolve().parent), all=summarise(rows),
                   seen_labels=summarise([r for r in rows if r["seen_label"]]),
                   unseen_labels=summarise([r for r in rows if not r["seen_label"]]))
    (out_dir / f"{args.split}_metrics{tag}.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")

    print(f"{display_name(dataset)} {args.split} split, checkpoint epoch {metrics['checkpoint_epoch']}, "
          f"pre-processing '{bundle['preprocess']}'")
    for k in ("all", "seen_labels", "unseen_labels"):
        m = metrics[k]
        print(f"  {k:14s} n={m['n']:5d}  CER {m['CER']:6.2f}%  WER {m['WER']:6.2f}%  exact match {m['exact_match']:6.2f}%")
    print(f"predictions: {csv_path}")
    return metrics


if __name__ == "__main__":
    main()
