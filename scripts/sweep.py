#!/usr/bin/env python
"""Pre-processing sweep: train + evaluate every method/chain x seed, then build one comparison table.

    python scripts/sweep.py --config configs/rtx5090_32gb.yaml --pretrained checkpoints/iam.pth

Options this script does not know (--config, --pretrained, --epochs, --batch-size, ...) are passed to train.py unchanged.
The sweep is resume-friendly: run the same command again and finished runs are skipped, interrupted runs continue from
their last.pth, and failed runs are tried again. One failing run does not stop the others.

Outputs (default --results-dir results):
    results/sweep_runs.csv      one row per (method, seed): test CER/WER/exact match (all, seen, unseen words), best epoch,
                                validation CER, training time, status
    results/sweep_summary.csv   one row per method: mean and standard deviation over seeds, sorted by test CER
    results/sweep_summary.md    the same table in Markdown (paste into the thesis draft)
    results/logs/<run>.log      full console output of each train/evaluate call
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from htrmb_ft import preprocess as pp  # noqa: E402
from htrmb_ft.config import build_train_parser, derive_run_name, parse_with_yaml  # noqa: E402
from htrmb_ft.datasets import DATASETS, canonical_dataset, display_name  # noqa: E402
from htrmb_ft.sweep import (DEFAULT_CHAINS, DEFAULT_METHODS, DEFAULT_SEEDS, aggregate, collect_run, run_status,  # noqa: E402
                            write_runs_csv, write_summary)

OWNED = {"--preprocess", "--seed", "--run-name", "--out-dir", "--val-split", "--dataset"}  # set per run by the sweep
DEFAULT_OUT_DIR = "runs/sweep"
DEFAULT_RESULTS_DIR = "results"


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", nargs="+", default=DEFAULT_METHODS,
                   help=f"single methods or chains to run (default: {' '.join(DEFAULT_METHODS)})")
    p.add_argument("--chains", nargs="*", default=DEFAULT_CHAINS,
                   help=f"extra chains added after --methods (default: {' '.join(DEFAULT_CHAINS)}; give '--chains' alone for none)")
    p.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    p.add_argument("--dataset", choices=list(DATASETS), default="rxhandbd",
                   help="rxhandbd (default) or docbd; DocBD runs write to runs/sweep_docbd and results/docbd unless overridden")
    p.add_argument("--val-split", choices=["label", "random", "official"], default="label")
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="parent folder of the run folders")
    p.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--keep-last", action="store_true",
                   help="keep each finished run's last.pth (~1.3 GB, only needed to resume); by default it is deleted "
                        "once the run is trained and evaluated. best.pth is always kept.")
    p.add_argument("--retry-failed", action=argparse.BooleanOptionalAction, default=True,
                   help="re-run runs that failed in an earlier sweep")
    p.add_argument("--stop-on-error", action="store_true", help="stop the sweep at the first failed run")
    p.add_argument("--dry-run", action="store_true", help="print the plan and commands; run nothing, write nothing")
    p.add_argument("--collect-only", action="store_true", help="only rebuild the result tables from existing run folders")
    return p


def plan_runs(args, train_argv):
    """List of dict(method, seed, run_name, run_dir, train_cmd, eval_cmd)."""
    methods = list(dict.fromkeys(list(args.methods) + list(args.chains or [])))
    for m in methods:
        pp.Pipeline(m)  # fail early on a typo, before hours of training
    plan = []
    for m in methods:
        for seed in args.seeds:
            extra = ["--preprocess", m, "--seed", str(seed), "--val-split", args.val_split, "--out-dir", args.out_dir]
            if args.dataset != "rxhandbd":
                extra += ["--dataset", args.dataset]
            targs = parse_with_yaml(build_train_parser(), train_argv + extra)
            name = derive_run_name(targs)
            run_dir = Path(args.out_dir) / name
            train_cmd = [sys.executable, str(ROOT / "train.py"), *train_argv, *extra, "--run-name", name]
            eval_cmd = [sys.executable, str(ROOT / "evaluate.py"), "--checkpoint", str(run_dir / "best.pth"),
                        "--batch-size", str(args.eval_batch_size), "--mamba-backend", targs.mamba_backend,
                        "--device", targs.device]
            plan.append(dict(method=m, seed=seed, run_name=name, run_dir=run_dir, train_cmd=train_cmd, eval_cmd=eval_cmd))
    return plan


def run_logged(cmd, log_path: Path) -> int:
    """Run cmd, echo its output to the console and append it to log_path; return the exit code."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n$ {' '.join(cmd)}\n")
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        interrupted = False
        while True:
            try:
                for line in proc.stdout:
                    sys.stdout.write(line)
                    log.write(line)
                break
            except KeyboardInterrupt:
                # Ctrl-C also reaches train.py, which then saves last.pth; keep reading its output until it has finished
                # (closing the pipe early would make its final prints fail before the checkpoint is written)
                interrupted = True
        rc = proc.wait()
        if interrupted:
            raise KeyboardInterrupt
        return rc


def _status_file(run_dir: Path, **kw):
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "sweep_status.json"
    old = {}
    if path.is_file():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            old = {}
    old.update(kw)
    path.write_text(json.dumps(old, indent=1), encoding="utf-8")
    return old


def _prev_status(run_dir: Path) -> str:
    try:
        return json.loads((run_dir / "sweep_status.json").read_text(encoding="utf-8")).get("status", "")
    except (OSError, ValueError):
        return ""


def write_results(plan, args):
    rows = [collect_run(r["run_dir"], r["method"], r["seed"], args.val_split) for r in plan]
    res = Path(args.results_dir)
    write_runs_csv(rows, res / "sweep_runs.csv")
    summary = aggregate(rows)
    note = (f"Dataset: `{args.dataset}`; validation split: `{args.val_split}`; seeds {' '.join(map(str, args.seeds))}; "
            f"run folders under `{args.out_dir}`; generated {datetime.now():%Y-%m-%d %H:%M}.")
    write_summary(summary, res / "sweep_summary.csv", res / "sweep_summary.md", note,
                  dataset_title=display_name(args.dataset))
    return rows, summary


def _apply_dataset_output_defaults(args, argv) -> None:
    args.dataset = canonical_dataset(args.dataset)
    argv = argv or []
    cli_out = any(a == "--out-dir" or a.startswith("--out-dir=") for a in argv)
    cli_res = any(a == "--results-dir" or a.startswith("--results-dir=") for a in argv)
    if args.dataset != "rxhandbd":
        if not cli_out and args.out_dir == DEFAULT_OUT_DIR:
            args.out_dir = f"runs/sweep_{args.dataset}"
        if not cli_res and args.results_dir == DEFAULT_RESULTS_DIR:
            args.results_dir = f"results/{args.dataset}"
    if args.dataset == "rxhandbd" and args.val_split == "official":
        raise SystemExit("RxHandBD has no official validation split; use --val-split label or random")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args, train_argv = build_parser().parse_known_args(argv)
    clash = sorted({a.split("=")[0] for a in train_argv} & OWNED)
    if clash:
        raise SystemExit(f"{clash} are set by the sweep itself; use --methods / --seeds / --val-split / --out-dir / --dataset instead")
    _apply_dataset_output_defaults(args, argv)
    plan = plan_runs(args, train_argv)
    n_methods = len({r["method"] for r in plan})
    print(f"sweep: {display_name(args.dataset)} | {n_methods} methods x {len(args.seeds)} seeds = {len(plan)} runs | "
          f"val split '{args.val_split}' | runs in {args.out_dir} | tables in {args.results_dir}")
    if train_argv:
        print("passed to train.py:", " ".join(train_argv))

    todo = []
    for r in plan:
        st = run_status(r["run_dir"])
        if st != "done" and not args.retry_failed and _prev_status(r["run_dir"]) == "failed":
            st = "failed (skipped: --no-retry-failed)"
        r["status_before"] = st
        if st in ("new", "partial", "trained"):
            todo.append(r)
    for r in plan:
        print(f"  [{r['status_before']:>8s}] {r['method']:<16s} seed {r['seed']:<6d} -> {r['run_dir']}")
    print(f"{len(plan) - len(todo)} already finished or skipped, {len(todo)} to run")

    if args.dry_run:
        for r in todo:
            if r["status_before"] != "trained":
                print("$ " + " ".join(r["train_cmd"]))
            print("$ " + " ".join(r["eval_cmd"]))
        print("dry run: nothing was executed")
        return dict(plan=plan, todo=todo)
    if args.collect_only:
        rows, summary = write_results(plan, args)
        _print_summary(summary, args)
        return dict(plan=plan, rows=rows, summary=summary)

    failures = 0
    t_sweep = time.time()
    try:
        for k, r in enumerate(todo, 1):
            print(f"\n=== [{k}/{len(todo)}] {r['method']} | seed {r['seed']} | {r['run_name']} ===", flush=True)
            log = Path(args.results_dir) / "logs" / f"{r['run_name']}.log"
            t0 = time.time()
            prev = _status_file(r["run_dir"], status="running", started=datetime.now().isoformat(timespec="seconds"),
                                method=r["method"], seed=r["seed"], val_split=args.val_split, log=str(log), error="")
            stage, rc = "train", 0
            if run_status(r["run_dir"]) != "trained":
                rc = run_logged(r["train_cmd"], log)
            if rc == 0 and not (r["run_dir"] / "best.pth").is_file():
                rc = -1
            if rc == 0:
                stage = "evaluate"
                rc = run_logged(r["eval_cmd"], log)
            wall = time.time() - t0 + float(prev.get("wall_seconds_before", 0) or 0)
            if rc == 130:
                raise KeyboardInterrupt
            if rc == 0 and (r["run_dir"] / "test_metrics.json").is_file():
                _status_file(r["run_dir"], status="ok", wall_seconds=wall, wall_seconds_before=wall,
                             finished=datetime.now().isoformat(timespec="seconds"))
                last = r["run_dir"] / "last.pth"
                if not args.keep_last and last.is_file():
                    last.unlink()
                print(f"=== finished {r['run_name']} in {wall / 60:.1f} min ===")
            else:
                failures += 1
                err = f"{stage} failed (exit code {rc}); see {log}"
                _status_file(r["run_dir"], status="failed", stage=stage, returncode=rc, error=err, wall_seconds=wall,
                             wall_seconds_before=wall, finished=datetime.now().isoformat(timespec="seconds"))
                print(f"=== FAILED {r['run_name']}: {err} ===")
                if args.stop_on_error:
                    break
            write_results(plan, args)
            done_k = k
            avg = (time.time() - t_sweep) / done_k
            print(f"sweep progress: {done_k}/{len(todo)} | about {avg * (len(todo) - done_k) / 60:.0f} min left", flush=True)
    except KeyboardInterrupt:
        print("\nsweep interrupted; run the same command again to continue (finished runs are skipped)")
        write_results(plan, args)
        sys.exit(130)

    rows, summary = write_results(plan, args)
    _print_summary(summary, args)
    if failures:
        print(f"{failures} run(s) failed; their rows in sweep_runs.csv say why. Run the same command again to retry them.")
    return dict(plan=plan, rows=rows, summary=summary, failures=failures)


def _print_summary(summary, args):
    md = Path(args.results_dir) / "sweep_summary.md"
    print("\n" + md.read_text(encoding="utf-8"))
    print(f"tables: {Path(args.results_dir) / 'sweep_runs.csv'}, {Path(args.results_dir) / 'sweep_summary.csv'}, {md}")


if __name__ == "__main__":
    main()
