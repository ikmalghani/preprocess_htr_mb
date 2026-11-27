"""Label-disjoint validation split and sweep aggregation."""
import json
import math
import random

import pytest

from htrmb_ft.data import Sample, canonical_val_split, label_group_key, split_report, split_validation
from htrmb_ft.sweep import aggregate, collect_run, mean_std, run_status, write_runs_csv, write_summary


def zipf_samples(n=2000, n_labels=300, seed=0):
    """Long-tailed label frequencies, like RxHandBD's repeated medicine names; includes case/space variants."""
    rng = random.Random(seed)
    weights = [1.0 / (k + 1) for k in range(n_labels)]
    labels = rng.choices([f"Drug{k}" for k in range(n_labels)], weights=weights, k=n)
    out = []
    for i, lab in enumerate(labels):
        if i % 17 == 0:
            lab = lab.upper()          # same word, other case
        if i % 23 == 0:
            lab = lab + " 500"         # a two-word label
        out.append(Sample(f"P{i}.jpg", f"/x/P{i}.jpg", lab))
    return out


def test_label_split_no_overlap_casefolded():
    s = zipf_samples()
    tr, va = split_validation(s, 0.10, "label", 123)
    assert va and tr
    assert not {label_group_key(x.label) for x in tr} & {label_group_key(x.label) for x in va}
    assert len(tr) + len(va) == len(s) and not {x.file for x in tr} & {x.file for x in va}
    rep = split_report(tr, va)
    assert rep["overlapping_labels"] == 0 and rep["val_images_with_train_label"] == 0


def test_label_split_deterministic_and_seed_dependent():
    s = zipf_samples()
    a = split_validation(s, 0.10, "label", 7)[1]
    b = split_validation(s, 0.10, "label", 7)[1]
    c = split_validation(s, 0.10, "label", 8)[1]
    assert [x.file for x in a] == [x.file for x in b]
    assert {x.file for x in a} != {x.file for x in c}


@pytest.mark.parametrize("frac", [0.05, 0.10, 0.20, 0.30])
@pytest.mark.parametrize("seed", [123, 456, 789])
def test_label_split_fraction_close_to_target(frac, seed):
    s = zipf_samples()
    _, va = split_validation(s, frac, "label", seed)
    share = len(va) / len(s)
    assert share <= frac + 1e-9                 # groups are only added while they fit under the target
    assert share >= frac - 0.02                 # and the small groups fill it up closely


def test_label_split_big_group_and_alias():
    s = [Sample(f"{i}.jpg", "", "Napa") for i in range(50)] + [Sample(f"b{i}.jpg", "", f"w{i}") for i in range(3)]
    tr, va = split_validation(s, 0.10, "by_label", 1)   # old name still works
    assert canonical_val_split("by_label") == "label"
    assert va and all(x.label != "Napa" for x in va) and len(va) <= 5
    with pytest.raises(ValueError):
        split_validation([Sample("a", "", "x"), Sample("b", "", "X")], 0.5, "label", 1)   # one word only
    with pytest.raises(ValueError):
        split_validation(s, 0.1, "nonsense", 1)


def test_random_split_still_available():
    s = zipf_samples()
    tr, va = split_validation(s, 0.10, "random", 123)
    assert len(va) == 200 and split_report(tr, va)["overlapping_labels"] > 0   # leaks labels, as documented


def _fake_run(root, name, cer, wer, exact, seen, unseen, best_epoch=20, val_cer=12.0, secs=210.0):
    d = root / name
    d.mkdir(parents=True)
    (d / "best.pth").write_bytes(b"x")
    (d / "train_summary.json").write_text(json.dumps(dict(best_epoch=best_epoch, best_val_CER=val_cer, best_val_WER=40.0,
                                                          epochs_run=best_epoch + 15, train_seconds=secs)))
    m = lambda c, n: dict(n=n, CER=c, WER=wer, exact_match=exact)
    (d / "test_metrics.json").write_text(json.dumps(dict(checkpoint_epoch=best_epoch, all=m(cer, 1115),
                                                         seen_labels=m(seen, 542), unseen_labels=m(unseen, 573))))
    return d


def test_sweep_aggregation_on_fake_metrics(tmp_path):
    runs = tmp_path / "runs"
    rows = []
    data = {"none": [28.0, 29.0, 27.0], "clahe": [25.0, 26.0, 24.0], "otsu": [35.0, None, None]}
    for method, cers in data.items():
        for seed, cer in zip([123, 456, 789], cers):
            name = f"ft_{method}_w256_vlabel_s{seed}"
            if cer is None:
                d = runs / name
                d.mkdir(parents=True)
                (d / "sweep_status.json").write_text(json.dumps(dict(status="failed", error="train failed (exit code 1)")))
            else:
                d = _fake_run(runs, name, cer, cer * 2, 100 - cer * 2, cer - 3, cer + 3)
            assert run_status(d) in ("done", "new")
            rows.append(collect_run(d, method, seed, "label"))
    assert [r["status"] for r in rows].count("failed") == 2
    summary = aggregate(rows)
    assert [r["method"] for r in summary] == ["clahe", "none", "otsu"]           # sorted by mean test CER
    top = summary[0]
    assert top["n_runs"] == 3 and math.isclose(top["test_CER_mean"], 25.0) and math.isclose(top["test_CER_std"], 1.0)
    assert math.isclose(top["unseen_CER_mean"], 28.0) and math.isclose(top["train_min_mean"], 3.5)
    otsu = summary[2]
    assert otsu["n_runs"] == 1 and otsu["n_planned"] == 3 and otsu["test_CER_std"] is None

    write_runs_csv(rows, tmp_path / "res" / "sweep_runs.csv")
    write_summary(summary, tmp_path / "res" / "sweep_summary.csv", tmp_path / "res" / "sweep_summary.md")
    md = (tmp_path / "res" / "sweep_summary.md").read_text()
    assert "25.00 ± 1.00" in md and "| 1 | `clahe` | 3/3 |" in md and "1/3" in md
    assert len((tmp_path / "res" / "sweep_runs.csv").read_text().strip().splitlines()) == 10


def test_mean_std_ignores_blanks():
    assert mean_std([]) == (None, None)
    assert mean_std(["", None, 2.0]) == (2.0, None)
    mu, sd = mean_std([1, 2, 3, float("nan")])
    assert mu == 2 and sd == 1
