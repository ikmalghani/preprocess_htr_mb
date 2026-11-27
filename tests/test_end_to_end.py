"""Tiny end-to-end run on the synthetic dataset (CPU, a few seconds per epoch)."""
import json

import torch

import evaluate
import infer
import train
from htrmb_ft.model import ModelConfig, build_model


def test_train_resume_evaluate_infer(synthetic, tmp_path):
    fake = tmp_path / "iam_like.pth"   # same architecture, different charset size and input width
    torch.save({"state_dict_ema": {"module." + k: v for k, v in build_model(80, ModelConfig(img_width=512)).state_dict().items()}}, fake)
    base = ["--data-root", str(synthetic), "--pretrained", str(fake), "--epochs", "2", "--batch-size", "4", "--accum-steps", "2",
            "--out-dir", str(tmp_path / "runs"), "--run-name", "r", "--num-workers", "0", "--preprocess", "clahe+deskew",
            "--val-fraction", "0.2", "--log-every", "0", "--grad-checkpoint", "--freeze-backbone-epochs", "1"]
    train.main(base + ["--stop-after-epoch", "1"])          # interrupted after epoch 1
    run = tmp_path / "runs" / "r"
    assert (run / "last.pth").is_file() and not (run / "train_summary.json").exists()
    train.main(base)                                         # resumes at epoch 2
    log = (run / "train.log").read_text()
    assert "RESUMED" in log and "epoch   2/2" in log
    assert (run / "best.pth").is_file() and (run / "history.csv").is_file() and (run / "charset.json").is_file()

    m = evaluate.main(["--checkpoint", str(run / "best.pth")])
    assert m["all"]["n"] == 8 and (run / "test_predictions.csv").is_file()
    json.loads((run / "test_metrics.json").read_text())
    out = tmp_path / "inf.csv"
    infer.main(["--checkpoint", str(run / "best.pth"), "--input", str(synthetic / "Test_Set"), "--output", str(out)])
    assert len(out.read_text().strip().splitlines()) == 9
