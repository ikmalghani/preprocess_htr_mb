"""Character set <-> CTC class indices. Index 0 is the CTC blank; characters are 1..N."""
from __future__ import annotations

import json
from pathlib import Path


class Charset:
    def __init__(self, chars: list[str]):
        if len(set(chars)) != len(chars):
            raise ValueError("duplicate characters in charset")
        self.chars = list(chars)
        self.stoi = {c: i + 1 for i, c in enumerate(self.chars)}

    @classmethod
    def from_labels(cls, labels) -> "Charset":
        return cls(sorted(set("".join(labels))))

    @classmethod
    def load(cls, path) -> "Charset":
        p = Path(path)
        if p.suffix == ".json":
            return cls(list(json.loads(p.read_text(encoding="utf-8"))["chars"]))
        return cls(list(dict.fromkeys(p.read_text(encoding="utf-8").replace("\n", ""))))  # plain text: one char each

    def save(self, path) -> None:
        Path(path).write_text(json.dumps({"chars": self.chars, "blank_index": 0}, ensure_ascii=False, indent=1),
                              encoding="utf-8")

    def __len__(self):
        return len(self.chars)

    @property
    def nb_cls(self) -> int:
        return len(self.chars) + 1

    def unknown(self, text: str) -> list[str]:
        return sorted({c for c in text if c not in self.stoi})

    def encode_batch(self, labels):
        """-> (flat int32 targets, int32 lengths); characters outside the charset raise KeyError."""
        import torch
        lengths = torch.tensor([len(s) for s in labels], dtype=torch.int32)
        flat = torch.tensor([self.stoi[c] for s in labels for c in s], dtype=torch.int32)
        return flat, lengths

    def decode_greedy(self, class_ids) -> list[str]:
        """class_ids: [B, T] integer array/tensor (argmax per frame) -> strings (collapse repeats, drop blanks)."""
        out = []
        for row in class_ids.tolist():
            prev, chars = 0, []
            for k in row:
                if k != prev and k != 0:
                    chars.append(self.chars[k - 1])
                prev = k
            out.append("".join(chars))
        return out
