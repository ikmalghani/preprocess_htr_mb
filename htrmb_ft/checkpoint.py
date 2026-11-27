"""Loading a pretrained HTR-MB checkpoint into a model with a different character set (partial loading)."""
from __future__ import annotations

from collections import Counter

import torch

from .charset import Charset


def load_state_dict_from_file(path: str, weights: str = "ema"):
    """Return (state_dict, info). Accepts the official layout (``state_dict_ema`` / ``model``) or a bare state_dict."""
    ck = torch.load(path, map_location="cpu", weights_only=False)  # trusted file: official checkpoints hold non-tensor objects
    keys = sorted(ck.keys()) if isinstance(ck, dict) else None
    sd, used = ck, "raw state_dict"
    if isinstance(ck, dict):
        order = ["state_dict_ema", "model", "state_dict"] if weights == "ema" else ["model", "state_dict", "state_dict_ema"]
        for k in order:
            if k in ck and isinstance(ck[k], dict):
                sd, used = ck[k], k
                break
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items() if torch.is_tensor(v)}
    if "head.fc.weight" not in sd:
        raise KeyError(f"{path}: no 'head.fc.weight' -- this does not look like an HTR-MB (bidimamba + bilstm) checkpoint. "
                       f"Top-level keys: {keys}")
    info = dict(path=str(path), top_level_keys=keys, weights_used=used, n_tensors=len(sd),
                source_nb_cls=int(sd["head.fc.weight"].shape[0]))
    return sd, info


def load_pretrained(model: torch.nn.Module, sd: dict, info: dict, allow_partial: bool = False,
                    head_rows: dict[int, int] | None = None) -> dict:
    """Copy every tensor whose name and shape match. The CTC output layer (``head.fc``) and the fixed positional
    embedding are never copied: ``head.fc`` is re-initialised (only the CTC blank row, index 0, is copied, plus any
    ``head_rows`` {new_index: source_index} from character alignment) and ``pos_embed`` is regenerated for the
    configured input width.
    """
    own = model.state_dict()
    loaded, skipped = {}, []
    for k, v in sd.items():
        if k.startswith("head.fc.") or k == "pos_embed":
            continue
        if k in own and own[k].shape == v.shape:
            loaded[k] = v
        else:
            skipped.append(f"{k} {tuple(v.shape)} vs {tuple(own[k].shape) if k in own else 'absent in model'}")
    missing = [k for k in own if k not in loaded and not k.startswith("head.fc.") and k != "pos_embed"]
    if (missing or skipped) and not allow_partial:
        raise RuntimeError(
            f"checkpoint does not match the model architecture.\n  missing in checkpoint: {missing[:6]}{'...' if len(missing) > 6 else ''}"
            f"\n  skipped (shape/name): {skipped[:6]}\nCheck --depth/--bilstm-hidden/--bilstm-layers, or pass --allow-partial.")
    model.load_state_dict(loaded, strict=False)
    copied_rows = ["blank"]
    with torch.no_grad():
        w, b = sd["head.fc.weight"], sd["head.fc.bias"]
        fc = model.head.fc
        if w.shape[1] == fc.weight.shape[1]:
            fc.weight[0].copy_(w[0]); fc.bias[0].copy_(b[0])
            for new_i, src_i in (head_rows or {}).items():
                fc.weight[new_i].copy_(w[src_i]); fc.bias[new_i].copy_(b[src_i])
                copied_rows.append(new_i)
    info = dict(info, loaded_tensors=len(loaded), model_tensors=len(own), skipped=skipped, missing=missing,
                head_rows_copied=len(copied_rows), head_rows_total=model.nb_cls)
    return info


@torch.no_grad()
def measure_head_alignment(sd: dict, source_nb_cls: int, build_source_model, loader, charset: Charset, device,
                           min_count: int = 5, min_purity: float = 0.5, max_batches: int | None = None):
    """Pair the source model's output classes with this dataset's characters (experimental).

    The pretrained model is run on training images. Whenever the number of decoded characters equals the label length,
    the i-th decoded class is paired with the i-th label character. A character is mapped to a source class when the
    pair occurs at least ``min_count`` times and the class is that pair's majority (>= ``min_purity``). Returns
    ``({new_class_index: source_class_index}, stats)``. With an IAM model on prescription words most pairs are poor
    (different scripts/styles), so use ``--head-init reinit`` unless you have checked the statistics.
    """
    model = build_source_model(source_nb_cls).to(device).eval()
    own = model.state_dict()
    model.load_state_dict({k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}, strict=False)
    pairs, used, total = Counter(), 0, 0
    for bi, (imgs, labels, _) in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        ids = model(imgs.to(device)).float().argmax(-1).cpu().tolist()
        for row, lab in zip(ids, labels):
            total += 1
            prev, seq = 0, []
            for k in row:
                if k != prev and k != 0:
                    seq.append(k)
                prev = k
            if len(seq) == len(lab):
                used += 1
                pairs.update(zip(seq, lab))
    per_source = Counter()
    for (k, _c), n in pairs.items():
        per_source[k] += n
    mapping, taken = {}, set()
    for (k, c), n in sorted(pairs.items(), key=lambda t: -t[1]):
        if c in mapping or k in taken or c not in charset.stoi:
            continue
        if n >= min_count and n / per_source[k] >= min_purity:
            mapping[c] = k
            taken.add(k)
    del model
    return {charset.stoi[c]: k for c, k in mapping.items()}, dict(images=total, images_used=used, pairs=sum(pairs.values()),
                                                                 mapped_chars="".join(sorted(mapping)))
