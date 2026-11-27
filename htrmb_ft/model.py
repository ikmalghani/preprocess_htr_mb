"""HTR-MB: ResNet patch embedding -> bidirectional Mamba-2 blocks -> BiLSTM head -> CTC logits.

This is an independent re-implementation of the architecture published in

    F. Botti, V. Bernuzzi, T. Fontanini, M. Bertozzi, A. Prati,
    "HTR-MB: Combining Mamba and BiLSTM for Handwritten Text Recognition", Pattern Recognition (2027),
    doi:10.1016/j.patcog.2026.114858   (code: https://github.com/FilippoBotti/HTR-MB)

It is written so that its ``state_dict`` has exactly the same parameter names and shapes as the upstream model
(configuration ``--architecture bidimamba --head_type bilstm``), which lets the official checkpoints (``iam.pth`` etc.)
be loaded. No upstream source file is copied (the upstream repository ships no licence file); numerical equivalence
with the upstream code is checked by ``scripts/verify_against_upstream.py``. Positional-embedding and transformer
style conventions originate from MAE/ViT/HTR-VT; see NOTICE.md.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .mamba2 import Mamba2

PATCH_H, PATCH_W = 4, 64  # patch size used by HTR-MB's create_model (only enters the positional-embedding grid)
EMBED_DIM = 768


@dataclass
class ModelConfig:
    depth: int = 4
    bilstm_hidden: int = 512
    bilstm_layers: int = 2
    bilstm_dropout: float = 0.1
    img_height: int = 64
    img_width: int = 256
    mlp_ratio: float = 4.0

    def as_dict(self):
        return asdict(self)


# ---------------------------------------------------------------- ResNet-18 style patch embedding
class BasicBlock(nn.Module):
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class ResNetEmbed(nn.Module):
    """Three residual stages; strides (2,1)+(2,1)+(2,1) then 2 and 2 in height/width: [B,1,64,W] -> [B,768,1,W/4]."""

    def __init__(self, nb_feat=EMBED_DIM):
        super().__init__()
        self.inplanes = nb_feat // 4
        self.conv1 = nn.Conv2d(1, nb_feat // 4, 3, stride=(2, 1), padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(nb_feat // 4)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=(2, 1), padding=1)
        self.layer1 = self._make_layer(nb_feat // 4, 2, stride=(2, 1))
        self.layer2 = self._make_layer(nb_feat // 2, 2, stride=2)
        self.layer3 = self._make_layer(nb_feat, 2, stride=2)

    def _make_layer(self, planes, blocks, stride):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(nn.Conv2d(self.inplanes, planes, 1, stride=stride, bias=False),
                                       nn.BatchNorm2d(planes))
        layers = [BasicBlock(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        layers += [BasicBlock(planes, planes) for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer3(self.layer2(self.layer1(x)))
        return self.maxpool(x)


# ---------------------------------------------------------------- sequence blocks
class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class BiMamba(nn.Module):
    """Forward Mamba-2 on the sequence + Mamba-2 on the flipped sequence (flipped back), outputs summed."""

    def __init__(self, dim, d_state=16):
        super().__init__()
        self.fwd_mamba = Mamba2(dim, d_state=d_state)
        self.bwd_mamba = Mamba2(dim, d_state=d_state)

    def forward(self, x):
        return self.fwd_mamba(x) + self.bwd_mamba(x.flip(1)).flip(1)


class BiMambaBlock(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0):
        super().__init__()
        ln = partial(nn.LayerNorm, eps=1e-6)
        self.norm1 = ln(dim)
        self.attn = BiMamba(dim)
        self.norm2 = ln(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class BiLSTMHead(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, nb_cls, dropout=0.1):
        super().__init__()
        self.bilstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True, bidirectional=True,
                              dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Linear(hidden_dim * 2, nb_cls)

    def forward(self, x):
        out, _ = self.bilstm(x)
        return self.fc(out)


# ---------------------------------------------------------------- positional embedding
def _sincos_1d(dim: int, pos: np.ndarray) -> np.ndarray:
    omega = 1.0 / 10000 ** (np.arange(dim // 2, dtype=np.float64) / (dim / 2.0))
    out = np.outer(pos.reshape(-1).astype(np.float64), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def sincos_pos_embed_2d(dim: int, grid_h: int, grid_w: int) -> np.ndarray:
    """Fixed 2-D sine-cosine embedding, shape [grid_h*grid_w, dim]. First half encodes the column index, second the row."""
    rows, cols = np.meshgrid(np.arange(grid_h), np.arange(grid_w), indexing="ij")
    return np.concatenate([_sincos_1d(dim // 2, cols), _sincos_1d(dim // 2, rows)], axis=1)


class NormalisePerImage(nn.Module):
    """Layer norm over (C,H,W) of each image without learnable parameters (the first op of HTR-MB)."""

    def forward(self, x):
        return F.layer_norm(x, x.size()[1:], weight=None, bias=None, eps=1e-5)


# ---------------------------------------------------------------- full model
class HTRMB(nn.Module):
    def __init__(self, nb_cls: int, cfg: ModelConfig | None = None):
        super().__init__()
        cfg = cfg or ModelConfig()
        if cfg.img_height != 64 or cfg.img_width % 64 != 0:
            raise ValueError("HTR-MB's positional embedding grid requires height 64 and a width that is a multiple "
                             f"of 64 (got {cfg.img_height}x{cfg.img_width}).")
        self.cfg, self.nb_cls = cfg, nb_cls
        self.use_checkpoint = False
        self.layer_norm = NormalisePerImage()
        self.patch_embed = ResNetEmbed(EMBED_DIM)
        grid_h, grid_w = cfg.img_height // PATCH_H, cfg.img_width // PATCH_W
        self.num_tokens = grid_h * grid_w  # == img_width / 4 for height 64
        self.mask_token = nn.Parameter(torch.zeros(1, 1, EMBED_DIM))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_tokens, EMBED_DIM), requires_grad=False)
        self.blocks = nn.ModuleList([BiMambaBlock(EMBED_DIM, cfg.mlp_ratio) for _ in range(cfg.depth)])
        self.norm = nn.LayerNorm(EMBED_DIM, eps=1e-6)
        self.head = BiLSTMHead(EMBED_DIM, cfg.bilstm_hidden, cfg.bilstm_layers, nb_cls, cfg.bilstm_dropout)
        self._init_weights(grid_h, grid_w)

    def _init_weights(self, grid_h, grid_w):
        self.pos_embed.data.copy_(torch.from_numpy(sincos_pos_embed_2d(EMBED_DIM, grid_h, grid_w)).float()[None])
        nn.init.normal_(self.mask_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @staticmethod
    def span_mask(n, length, mask_ratio, max_span, device):
        """Random span masking: ~mask_ratio of the tokens covered by spans of ``max_span`` tokens. 1 = keep, 0 = masked."""
        mask = torch.ones(n, length, 1, device=device)
        num_spans = int(length * mask_ratio) // max(1, max_span)
        if num_spans == 0 or length <= max_span:
            return mask
        pos = torch.arange(length, device=device)[None, :]
        for _ in range(num_spans):
            start = torch.randint(0, length - max_span, (n, 1), device=device)
            mask = mask * (~((pos >= start) & (pos < start + max_span))).float().unsqueeze(-1)
        return mask

    def forward(self, x, mask_ratio: float = 0.0, max_span: int = 1, use_masking: bool = False):
        x = self.patch_embed(self.layer_norm(x))          # [B, 768, 1, T]
        b, c = x.shape[:2]
        x = x.reshape(b, c, -1).permute(0, 2, 1)           # [B, T, 768]
        if x.shape[1] != self.pos_embed.shape[1]:
            raise ValueError(f"got {x.shape[1]} tokens but the positional embedding has {self.pos_embed.shape[1]}")
        if use_masking and self.training:
            m = self.span_mask(b, x.shape[1], mask_ratio, max_span, x.device).to(x.dtype)
            x = x * m + (1 - m) * self.mask_token.to(x.dtype)
        x = x + self.pos_embed.to(x.dtype)
        for blk in self.blocks:
            if self.use_checkpoint and self.training and torch.is_grad_enabled():
                x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return self.head(self.norm(x))                     # [B, T, nb_cls]


def build_model(nb_cls: int, cfg: ModelConfig | None = None) -> HTRMB:
    return HTRMB(nb_cls, cfg)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
