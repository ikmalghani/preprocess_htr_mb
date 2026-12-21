#!/usr/bin/env python
"""Fine-tune (or train) HTR-MB on RxHandBD or Doctor's Handwritten Prescription BD.

Example (4 GB GPU, fine-tuning from the IAM checkpoint):
    python train.py --config configs/gtx1050_4gb.yaml --pretrained checkpoints/iam.pth --preprocess clahe
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from htrmb_ft import mamba2, preprocess as pp
from htrmb_ft.charset import Charset
from htrmb_ft.checkpoint import load_pretrained, load_state_dict_from_file, measure_head_alignment
from htrmb_ft.config import build_train_parser, derive_run_name, effective_split_seed, parse_with_yaml
from htrmb_ft.data import WordImageDataset, collate
from htrmb_ft.datasets import display_name, load_splits, locate_dataset
from htrmb_ft.engine import autocast_ctx, ctc_loss, predict
from htrmb_ft.metrics import per_sample, summarise
from htrmb_ft.model import ModelConfig, build_model, count_parameters
from htrmb_ft.utils import ModelEma, atomic_save, pick_device, resolve_amp, seed_everything


class Tee:
    """Mirror stdout to a log file."""

    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8", buffering=1)
        self.out = sys.stdout

    def write(self, s):
        self.out.write(s); self.f.write(s)

    def flush(self):
        self.out.flush(); self.f.flush()

    def isatty(self):
        return False


def lr_at(step, total, warm, max_lr, min_lr):
    if step < warm:
        return max_lr * (step + 1) / (warm + 1)
    prog = (step - warm) / max(1, total - warm)
    return min_lr + (max_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def set_backbone_frozen(model, frozen: bool):
    for name, child in model.named_children():
        if name == "head":
            continue
        for n, p in child.named_parameters(recurse=True):
            p.requires_grad_(not frozen)
    model.pos_embed.requires_grad_(False)


def make_optimizer(model, args):
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if args.no_decay_1d:
        no_decay = lambda n, p: p.ndim <= 1 or n.endswith(("A_log", ".D", "dt_bias", "mask_token"))
        groups = [dict(params=[p for n, p in params if not no_decay(n, p)], weight_decay=args.weight_decay),
                  dict(params=[p for n, p in params if no_decay(n, p)], weight_decay=0.0)]
    else:
        groups = [dict(params=[p for _, p in params], weight_decay=args.weight_decay)]
    return torch.optim.AdamW(groups, lr=args.min_lr, betas=(0.9, 0.99))


def run_signature(args, charset):
    return dict(img_width=args.img_width, resize_mode=args.resize_mode, preprocess=args.preprocess, depth=args.depth,
                bilstm=[args.bilstm_hidden, args.bilstm_layers], effective_batch=args.batch_size * args.accum_steps,
                epochs=args.epochs, lr=args.lr, pretrained=Path(args.pretrained).name if args.pretrained else None,
                head_init=args.head_init, ema=args.ema, seed=args.seed, val_split=args.val_split,
                val_fraction=args.val_fraction, split_seed=effective_split_seed(args),
                dataset=getattr(args, "dataset", "rxhandbd"),
                charset=hashlib.md5("".join(charset.chars).encode()).hexdigest())


def main(argv=None):
    stdout = sys.stdout
    try:
        return _main(argv)
    finally:
        if isinstance(sys.stdout, Tee):
            sys.stdout.f.close()
        sys.stdout = stdout


def _main(argv=None):
    parser = build_train_parser()
    args = parse_with_yaml(parser, argv)
    pp.load_extra_methods(args.preprocess_module)
    pipeline = pp.Pipeline(args.preprocess)
    seed_everything(args.seed)
    device = pick_device(args.device)
    amp_dtype, use_scaler = resolve_amp(args.amp, device)
    backend = mamba2.resolve_backend(args.mamba_backend)
    mamba2.set_backend(backend)

    # ------------------------------------------------------------ data
    try:
        paths = locate_dataset(args.dataset, args.data_root, args.train_csv, args.test_csv, args.train_dir, args.test_dir,
                               getattr(args, "val_csv", None), getattr(args, "val_dir", None))
        split_seed = effective_split_seed(args)
        train_s, val_s, _test_s, full_train, split_info = load_splits(
            args.dataset, paths, args.image_col, args.text_col, args.val_split, args.val_fraction, split_seed,
            args.max_train_samples)
    except (FileNotFoundError, ValueError, KeyError) as e:
        raise SystemExit(str(e)) from e
    if not val_s:
        raise SystemExit("validation set is empty; use --val-fraction > 0 or --val-split official "
                         "(early stopping and best-model selection need a validation set)")
    # RxHandBD: train+val is exactly the official training set (charset must cover validation labels).
    # DocBD official: include the official validation labels too, otherwise validation CTC encoding can fail.
    charset_samples = list(train_s) + list(val_s)
    charset = Charset.load(args.charset_file) if args.charset_file else Charset.from_labels([s.label for s in charset_samples])
    bad = sorted({c for s in charset_samples for c in charset.unknown(s.label)})
    if bad:
        raise SystemExit(f"training labels contain characters missing from the charset: {bad}")

    run_dir = Path(args.out_dir) / (args.run_name or derive_run_name(args))
    run_dir.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(run_dir / "train.log")
    print(f"run folder: {run_dir.resolve()}")
    charset.save(run_dir / "charset.json")
    (run_dir / "config.yaml").write_text(yaml.safe_dump(vars(args), sort_keys=True), encoding="utf-8")

    print(f"dataset: {display_name(args.dataset)} ({args.dataset}) | data root {Path(args.data_root)}")
    print(f"data: train {len(train_s)} | val {len(val_s)} (split={args.val_split}, fraction={args.val_fraction}, "
          f"split seed {split_seed}) | charset {len(charset)} characters (+ CTC blank = {charset.nb_cls} classes)")
    print(f"validation split: train {split_info['train_images']} images / {split_info['train_labels']} unique labels | "
          f"val {split_info['val_images']} images / {split_info['val_labels']} unique labels "
          f"({100 * split_info['val_share']:.1f}% of images) | labels in both: {split_info['overlapping_labels']}")
    if args.val_split == "label":
        if split_info["overlapping_labels"]:
            raise SystemExit(f"internal error: label-disjoint split shares labels {split_info['overlap_examples']}")
        print("label-disjoint check passed: no validation label occurs in the training images")
    elif args.val_split == "official":
        print(f"note: official validation split; {split_info['val_images_with_train_label']}/{split_info['val_images']} "
              "validation images have a label that also occurs in training")
    else:
        print(f"note: random split; {split_info['val_images_with_train_label']}/{split_info['val_images']} validation images "
              "have a label that also occurs in training, so validation CER is optimistic")
    (run_dir / "split_info.json").write_text(json.dumps(dict(split_info, val_split=args.val_split, val_fraction=args.val_fraction,
                                                             split_seed=split_seed, dataset=args.dataset), indent=1), encoding="utf-8")
    (run_dir / "val_files.txt").write_text("".join(f"{x.file}\t{x.label}\n" for x in val_s), encoding="utf-8")
    print(f"pre-processing: {pipeline!r} | input {args.img_height}x{args.img_width} ({args.resize_mode}) | augmentation: {args.augment}")
    t0 = time.time()
    ds_train = WordImageDataset(train_s, pipeline, args.img_height, args.img_width, args.resize_mode, train=True, augment=args.augment)
    ds_val = WordImageDataset(val_s, pipeline, args.img_height, args.img_width, args.resize_mode)
    print(f"images pre-processed and cached in {time.time() - t0:.1f} s")
    pin = device.type == "cuda"
    train_loader = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True, drop_last=len(ds_train) >= args.batch_size,
                              num_workers=args.num_workers, collate_fn=collate, pin_memory=pin,
                              persistent_workers=args.num_workers > 0,
                              generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(ds_val, batch_size=max(1, args.batch_size * 2), shuffle=False, num_workers=0, collate_fn=collate)

    # ------------------------------------------------------------ model
    mcfg = ModelConfig(depth=args.depth, bilstm_hidden=args.bilstm_hidden, bilstm_layers=args.bilstm_layers,
                       bilstm_dropout=args.bilstm_dropout, img_height=args.img_height, img_width=args.img_width)
    model = build_model(charset.nb_cls, mcfg)
    model.use_checkpoint = args.grad_checkpoint
    sig = run_signature(args, charset)
    last_path, best_path = run_dir / "last.pth", run_dir / "best.pth"
    resume_ck = None
    if args.resume and last_path.is_file():
        resume_ck = torch.load(last_path, map_location="cpu", weights_only=False)
        old_sig = dict(resume_ck.get("signature") or {})
        old_sig.setdefault("dataset", "rxhandbd")  # checkpoints written before --dataset existed
        if old_sig != sig:
            diff = {k: (old_sig.get(k), sig[k]) for k in sig if old_sig.get(k) != sig[k]}
            raise SystemExit(f"{last_path} was made with different settings {diff}. Use another --run-name, or --no-resume "
                             "to start this run again from the beginning (the old files in the folder are overwritten).")

    pretrained_info = None
    if args.pretrained and resume_ck is None:
        sd, info = load_state_dict_from_file(args.pretrained, args.pretrained_weights)
        head_rows, align_stats = None, None
        if args.head_init == "align":
            def build_src(n):
                return build_model(n, mcfg)
            align_loader = DataLoader(WordImageDataset(train_s, pipeline, args.img_height, args.img_width, args.resize_mode),
                                      batch_size=32, shuffle=False, num_workers=0, collate_fn=collate)
            head_rows, align_stats = measure_head_alignment(sd, info["source_nb_cls"], build_src, align_loader, charset, device)
            print("head alignment:", align_stats)
        pretrained_info = load_pretrained(model, sd, info, args.allow_partial, head_rows)
        print(f"pretrained {Path(args.pretrained).name}: weights '{info['weights_used']}', source classes {info['source_nb_cls']}; "
              f"loaded {pretrained_info['loaded_tensors']}/{pretrained_info['model_tensors']} tensors; "
              f"output layer re-initialised ({pretrained_info['head_rows_copied']}/{charset.nb_cls} rows copied from the source); "
              f"skipped: {pretrained_info['skipped'] or 'none'}")
        del sd
        mode = "fine-tuning"
    elif args.pretrained:
        mode = "fine-tuning (resumed)"
    else:
        mode = "training from scratch (no --pretrained given)"
    print("mode:", mode)
    model.to(device)
    n_params = count_parameters(model)
    print(f"parameters: {n_params / 1e6:.1f} M | device {device}"
          f"{' (' + torch.cuda.get_device_name(device) + ')' if device.type == 'cuda' else ''} | Mamba-2 backend: {backend} | "
          f"AMP: {str(amp_dtype).replace('torch.', '') if amp_dtype else 'off'} | grad checkpointing: {args.grad_checkpoint} | "
          f"effective batch {args.batch_size * args.accum_steps} = {args.batch_size} x {args.accum_steps}")

    # ------------------------------------------------------------ optimiser, EMA, schedule
    opt = make_optimizer(model, args)
    ema = ModelEma(model, args.ema_decay) if args.ema else None
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    n_batches = len(train_loader)
    steps_per_epoch = math.ceil(n_batches / args.accum_steps)
    total_steps = args.epochs * steps_per_epoch
    warm = max(1, int(args.warmup_frac * total_steps))
    print(f"{n_batches} micro-batches/epoch -> {steps_per_epoch} optimiser steps/epoch x {args.epochs} epochs = {total_steps} steps (warm-up {warm})")

    state = dict(epoch=0, step=0, best_cer=float("inf"), best_wer=float("inf"), best_epoch=0, no_improve=0,
                 history=[], elapsed=0.0, skipped=0)
    if resume_ck is not None:
        model.load_state_dict(resume_ck["model"])
        opt.load_state_dict(resume_ck["opt"])
        if ema is not None and resume_ck.get("ema"):
            ema.module.load_state_dict(resume_ck["ema"])
        if resume_ck.get("scaler"):
            scaler.load_state_dict(resume_ck["scaler"])
        state = resume_ck["state"]
        print(f"RESUMED from {last_path}: epoch {state['epoch']}/{args.epochs}, best val CER {state['best_cer']:.2f}%")
    del resume_ck

    def save_last():
        atomic_save(dict(model=model.state_dict(), ema=ema.module.state_dict() if ema else None, opt=opt.state_dict(),
                         scaler=scaler.state_dict() if use_scaler else None, state=state, signature=sig), last_path)

    def validate():
        net = ema.module if ema is not None else model
        res = predict(net, val_loader, charset, device, amp_dtype, with_loss=True)
        s = summarise(per_sample(res["refs"], res["preds"]))
        return res["loss"], s["CER"], s["WER"], s["exact_match"]

    # ------------------------------------------------------------ training loop
    t_start = time.time() - state["elapsed"]
    try:
        for epoch in range(state["epoch"] + 1, args.epochs + 1):
            ep_t0 = time.time()
            frozen = epoch <= args.freeze_backbone_epochs
            set_backbone_frozen(model, frozen)
            model.train()
            if frozen:
                for name, child in model.named_children():
                    if name != "head":
                        child.eval()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            loss_sum, n_steps, group_loss, in_group = 0.0, 0, 0.0, 0
            opt.zero_grad(set_to_none=True)
            for bi, (imgs, labels, _) in enumerate(train_loader):
                group_start = (bi // args.accum_steps) * args.accum_steps
                group_n = min(args.accum_steps, n_batches - group_start)
                targets, lengths = charset.encode_batch(labels)
                with autocast_ctx(device, amp_dtype):
                    logits = model(imgs.to(device, non_blocking=True), args.mask_ratio, args.max_span, use_masking=args.masking)
                loss = ctc_loss(logits, targets, lengths)
                scaler.scale(loss / group_n).backward()
                group_loss += float(loss.detach())
                in_group += 1
                if in_group == group_n:
                    lr = lr_at(state["step"], total_steps, warm, args.lr, args.min_lr)
                    for g in opt.param_groups:
                        g["lr"] = lr
                    scaler.unscale_(opt)
                    gnorm = torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]],
                                                           args.grad_clip if args.grad_clip > 0 else float("inf"))
                    finite = bool(torch.isfinite(gnorm))
                    prev_scale = scaler.get_scale() if use_scaler else None
                    if use_scaler:
                        scaler.step(opt); scaler.update()
                        finite = finite and scaler.get_scale() >= prev_scale
                    elif finite:
                        opt.step()
                    opt.zero_grad(set_to_none=True)
                    if finite:
                        if ema is not None:
                            ema.update(model, state["step"])
                        loss_sum += group_loss / group_n
                        n_steps += 1
                    else:
                        state["skipped"] += 1
                    state["step"] += 1
                    group_loss, in_group = 0.0, 0
                    if args.log_every and state["step"] % args.log_every == 0:
                        print(f"  epoch {epoch} step {state['step']}/{total_steps} | loss {loss_sum / max(1, n_steps):.3f} | lr {lr:.2e} "
                              f"| {(time.time() - ep_t0) / max(1, bi + 1):.2f} s/batch", flush=True)
            rec = dict(epoch=epoch, train_loss=loss_sum / max(1, n_steps), lr=lr_at(max(0, state["step"] - 1), total_steps, warm, args.lr, args.min_lr))
            flag = ""
            if epoch % args.eval_every == 0 or epoch == args.epochs:
                v_loss, v_cer, v_wer, v_exact = validate()
                rec.update(val_loss=v_loss, val_cer=v_cer, val_wer=v_wer, val_exact=v_exact)
                if v_cer < state["best_cer"]:
                    state.update(best_cer=v_cer, best_wer=v_wer, best_epoch=epoch, no_improve=0)
                    best_model = ema.module if ema is not None else model
                    atomic_save(dict(state_dict_ema=best_model.state_dict(), epoch=epoch, val_cer=v_cer, val_wer=v_wer,
                                     chars=charset.chars, model_config=mcfg.as_dict(), config=vars(args),
                                     mamba_backend=backend, weights="ema" if ema is not None else "raw"), best_path)
                    flag = "  *best*"
                else:
                    state["no_improve"] += args.eval_every
            rec["epoch_time_s"] = time.time() - ep_t0
            rec["peak_gpu_mem_gb"] = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
            state["history"].append(rec)
            state["epoch"] = epoch
            state["elapsed"] = time.time() - t_start
            eta = (args.epochs - epoch) * state["elapsed"] / max(1, len(state["history"]))
            print(f"epoch {epoch:3d}/{args.epochs} | train loss {rec['train_loss']:.3f} | val loss {rec.get('val_loss', float('nan')):.3f} "
                  f"CER {rec.get('val_cer', float('nan')):6.2f}% WER {rec.get('val_wer', float('nan')):6.2f}% | "
                  f"{rec['epoch_time_s']:.0f} s | peak GPU {rec['peak_gpu_mem_gb']:.2f} GB | ETA {eta / 60:.0f} min | "
                  f"skipped steps {state['skipped']}{flag}", flush=True)
            if epoch % args.save_last_every == 0 or epoch == args.epochs:
                save_last()
            _write_history(run_dir, state["history"])
            if args.stop_after_epoch and epoch == args.stop_after_epoch:
                print(f"--stop-after-epoch {epoch}: stopping (resume by running the same command again)")
                save_last()
                return
            if state["no_improve"] >= args.patience:
                print(f"early stopping: no validation-CER improvement for {state['no_improve']} epochs")
                break
    except KeyboardInterrupt:
        print("interrupted: saving resume checkpoint ...")
        save_last()
        sys.exit(130)
    except torch.cuda.OutOfMemoryError:
        print("\nCUDA out of memory. Try: --batch-size 4 (and --accum-steps 16), --grad-checkpoint, --amp off/fp16, "
              "--img-width 256, close other GPU programs. See README 'Tips for 4 GB VRAM'.")
        sys.exit(2)

    save_last()
    _plot(run_dir, state["history"])
    summary = dict(mode=mode, best_epoch=state["best_epoch"], best_val_CER=state["best_cer"], best_val_WER=state["best_wer"],
                   epochs_run=state["epoch"], train_seconds=state["elapsed"], parameters=n_params, backend=backend,
                   preprocess=args.preprocess, pretrained=pretrained_info, signature=sig, seed=args.seed,
                   val_split=args.val_split, split_seed=effective_split_seed(args), split=split_info,
                   dataset=args.dataset)
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(f"done: best epoch {state['best_epoch']} | val CER {state['best_cer']:.2f}% WER {state['best_wer']:.2f}% | {state['elapsed'] / 60:.1f} min")
    print(f"next: python evaluate.py --checkpoint {best_path}")


def _write_history(run_dir, history):
    import csv
    keys = ["epoch", "train_loss", "val_loss", "val_cer", "val_wer", "val_exact", "lr", "epoch_time_s", "peak_gpu_mem_gb"]
    with open(run_dir / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(history)


def _plot(run_dir, history):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    ev = [h for h in history if "val_cer" in h]
    if not ev:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].plot([h["epoch"] for h in history], [h["train_loss"] for h in history], label="train")
    ax[0].plot([h["epoch"] for h in ev], [h["val_loss"] for h in ev], label="val")
    ax[0].set_title("CTC loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot([h["epoch"] for h in ev], [h["val_cer"] for h in ev], label="CER")
    ax[1].plot([h["epoch"] for h in ev], [h["val_wer"] for h in ev], label="WER")
    ax[1].set_title("validation (%)"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(run_dir / "training_curves.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
