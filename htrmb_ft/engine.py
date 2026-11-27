"""Loss, evaluation loop and prediction helpers shared by train / evaluate / infer."""
from __future__ import annotations

import contextlib

import torch
import torch.nn.functional as F

from .charset import Charset


def ctc_loss(logits: torch.Tensor, targets: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """CTC loss in float32. logits [B,T,C]; returns the mean over the batch of the per-sample loss."""
    lp = F.log_softmax(logits.float(), dim=-1).permute(1, 0, 2)  # [T,B,C]
    in_len = torch.full((lp.size(1),), lp.size(0), dtype=torch.int32, device=lp.device)
    with torch.backends.cudnn.flags(enabled=False):  # as upstream: the cuDNN CTC kernel is fussy about dtypes
        return F.ctc_loss(lp, targets.to(lp.device), in_len, lengths.to(lp.device), blank=0, reduction="none",
                          zero_infinity=True).mean()


def autocast_ctx(device: torch.device, dtype):
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


@torch.no_grad()
def predict(model, loader, charset: Charset, device: torch.device, amp_dtype=None, with_loss=False, with_confidence=False):
    """Run the model over a loader of (images, labels, idx). Returns dict(preds, refs, idx, loss, conf)."""
    model.eval()
    preds, refs, idxs, conf = [], [], [], []
    tot, nb = 0.0, 0
    for imgs, labels, idx in loader:
        with autocast_ctx(device, amp_dtype):
            logits = model(imgs.to(device, non_blocking=True))
        logits = logits.float()
        ids = logits.argmax(-1)
        preds += charset.decode_greedy(ids.cpu())
        refs += list(labels)
        idxs += list(idx)
        if with_confidence:
            probs = logits.softmax(-1).max(-1).values.cpu()
            for p_row, i_row in zip(probs, ids.cpu()):
                keep = i_row != 0
                conf.append(float(p_row[keep].log().mean().exp()) if keep.any() else 0.0)
        if with_loss:
            targets, lengths = charset.encode_batch(labels)
            tot += float(ctc_loss(logits, targets, lengths))
            nb += 1
    return dict(preds=preds, refs=refs, idx=idxs, loss=(tot / nb if nb else float("nan")), conf=conf)
