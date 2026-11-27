"""Mamba-2 layer with two interchangeable backends.

* ``mamba_ssm``: the official ``mamba_ssm.modules.mamba2.Mamba2`` (Triton SSD kernels; needs an NVIDIA GPU with
  compute capability >= 7.0 and a working ``mamba-ssm`` install).
* ``torch``: ``Mamba2Torch``, a pure-PyTorch implementation of the same layer. It has the same parameter names and
  shapes as the official layer, so checkpoints are interchangeable. It runs on any GPU (including Pascal, e.g. a
  GTX 1050) and on the CPU, but is slower and uses more memory.

The chunked state-space-duality (SSD) algorithm in ``ssd_minimal`` follows "Listing 1" of
Dao & Gu (2024), "Transformers are SSMs" (arXiv:2405.21060); the reference code in the ``state-spaces/mamba``
repository is Apache-2.0 licensed. The layer wiring follows the official ``Mamba2`` module (Apache-2.0).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

_BACKEND = {"name": "torch"}


def set_backend(name: str) -> None:
    if name not in ("torch", "mamba_ssm"):
        raise ValueError(f"unknown Mamba backend {name!r}")
    _BACKEND["name"] = name


def get_backend() -> str:
    return _BACKEND["name"]


def mamba_ssm_usable(verbose: bool = False) -> tuple[bool, str]:
    """Return (usable, reason). Checks the import, CUDA and the compute capability (Triton needs >= 7.0)."""
    try:
        import mamba_ssm  # noqa: F401
        from mamba_ssm.modules.mamba2 import Mamba2  # noqa: F401
    except Exception as exc:  # ImportError, or a broken CUDA extension
        return False, f"mamba_ssm is not importable ({type(exc).__name__}: {str(exc)[:120]})"
    if not torch.cuda.is_available():
        return False, "CUDA is not available"
    cc = torch.cuda.get_device_capability(0)
    if cc < (7, 0):
        return False, f"GPU compute capability {cc[0]}.{cc[1]} < 7.0 (the Triton kernels do not support it)"
    try:  # tiny smoke forward/backward on the GPU
        m = Mamba2(d_model=64, d_state=16, headdim=16, use_mem_eff_path=False).cuda()
        x = torch.randn(1, 8, 64, device="cuda", requires_grad=True)
        m(x).sum().backward()
    except Exception as exc:
        return False, f"mamba_ssm smoke test failed ({type(exc).__name__}: {str(exc)[:120]})"
    return True, "ok"


def resolve_backend(requested: str) -> str:
    """'auto' -> mamba_ssm if usable, else torch. Explicit choices are validated."""
    if requested == "torch":
        return "torch"
    ok, why = mamba_ssm_usable()
    if requested == "mamba_ssm":
        if not ok:
            raise RuntimeError(f"--mamba-backend mamba_ssm requested but unusable: {why}. Use 'torch' or 'auto'.")
        return "mamba_ssm"
    if requested == "auto":
        if not ok:
            print(f"[mamba] using the pure-PyTorch backend ({why})")
        return "mamba_ssm" if ok else "torch"
    raise ValueError(requested)


def _segsum(x: torch.Tensor) -> torch.Tensor:
    """Stable segment sum: out[..., i, j] = sum_{k=j+1..i} x[..., k] for j <= i, -inf above the diagonal."""
    t = x.size(-1)
    x = x.unsqueeze(-1).expand(*x.shape, t)
    mask = torch.tril(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=-1)
    x = x.masked_fill(~mask, 0)
    x = torch.cumsum(x, dim=-2)
    mask = torch.tril(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=0)
    return x.masked_fill(~mask, -torch.inf)


def ssd_minimal(X, A, B, C, block_len: int):
    """X:(b,l,h,p)  A:(b,l,h)  B,C:(b,l,h,n)  ->  Y:(b,l,h,p). ``l`` must be a multiple of ``block_len``."""
    b, L, h, p = X.shape
    n = B.shape[-1]
    c = L // block_len
    X = X.reshape(b, c, block_len, h, p)
    B = B.reshape(b, c, block_len, h, n)
    C = C.reshape(b, c, block_len, h, n)
    A = A.reshape(b, c, block_len, h).permute(0, 3, 1, 2)  # b h c l
    A_cs = torch.cumsum(A, dim=-1)
    Lm = torch.exp(_segsum(A))
    Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C, B, Lm, X)
    decay_states = torch.exp(A_cs[:, :, :, -1:] - A_cs)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B, decay_states, X)
    states = torch.cat([torch.zeros_like(states[:, :1]), states], dim=1)
    decay_chunk = torch.exp(_segsum(F.pad(A_cs[:, :, :, -1], (1, 0))))
    new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)[:, :-1]
    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", C, new_states, torch.exp(A_cs))
    return (Y_diag + Y_off).reshape(b, L, h, p)


class RMSNormGated(nn.Module):
    """RMS norm with a SiLU gate applied *before* the norm (``norm_before_gate=False`` as in Mamba2)."""

    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        x = x.float() * F.silu(z.float())
        out = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.weight.float()
        return out.to(dt)


class Mamba2Torch(nn.Module):
    """Pure-PyTorch Mamba-2 block (same parameter names/shapes as ``mamba_ssm.modules.mamba2.Mamba2``)."""

    def __init__(self, d_model, d_state=128, d_conv=4, expand=2, headdim=64, ngroups=1,
                 A_init_range=(1, 16), dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4,
                 bias=False, conv_bias=True, chunk_size=256, **_ignored):
        super().__init__()
        self.d_model, self.d_state, self.d_conv = d_model, d_state, d_conv
        self.d_inner = expand * d_model
        self.headdim, self.ngroups = headdim, ngroups
        assert self.d_inner % headdim == 0
        self.nheads = self.d_inner // headdim
        self.chunk_size = chunk_size
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner + 2 * ngroups * d_state + self.nheads, bias=bias)
        conv_dim = self.d_inner + 2 * ngroups * d_state
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, kernel_size=d_conv, groups=conv_dim, padding=d_conv - 1,
                                bias=conv_bias)
        dt = torch.exp(torch.rand(self.nheads) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        dt = dt.clamp(min=dt_init_floor)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus
        self.A_log = nn.Parameter(torch.log(torch.empty(self.nheads).uniform_(*A_init_range)))
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.norm = RMSNormGated(self.d_inner, eps=1e-5)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        b, L, _ = u.shape
        z, xBC, dt = torch.split(self.in_proj(u),
                                 [self.d_inner, self.d_inner + 2 * self.ngroups * self.d_state, self.nheads], dim=-1)
        dt = F.softplus(dt.float() + self.dt_bias.float())
        xBC = F.silu(self.conv1d(xBC.transpose(1, 2))[..., :L].transpose(1, 2))
        x, Bm, Cm = torch.split(xBC, [self.d_inner, self.ngroups * self.d_state, self.ngroups * self.d_state], dim=-1)
        rep = self.nheads // self.ngroups
        x = x.reshape(b, L, self.nheads, self.headdim).float()
        Bm = Bm.reshape(b, L, self.ngroups, self.d_state).float().repeat_interleave(rep, dim=2)
        Cm = Cm.reshape(b, L, self.ngroups, self.d_state).float().repeat_interleave(rep, dim=2)
        A = -torch.exp(self.A_log.float())
        cs = min(self.chunk_size, L)
        pad = (-L) % cs  # the scan is causal, so zero padding at the end does not change earlier outputs
        xp, dtp, Bp, Cp = x, dt, Bm, Cm
        if pad:
            xp, dtp, Bp, Cp = [F.pad(t, (0, 0) * (t.dim() - 2) + (0, pad)) for t in (x, dt, Bm, Cm)]
        with torch.autocast(device_type=u.device.type, enabled=False):
            y = ssd_minimal(xp * dtp.unsqueeze(-1), A * dtp, Bp, Cp, cs)[:, :L]
        y = y + x * self.D.float().view(1, 1, -1, 1)
        y = self.norm(y.reshape(b, L, self.d_inner).to(u.dtype), z)
        return self.out_proj(y)


def Mamba2(d_model: int, d_state: int = 16, **kwargs) -> nn.Module:
    """Factory used by the model; honours the backend chosen with :func:`set_backend`."""
    if _BACKEND["name"] == "mamba_ssm":
        from mamba_ssm.modules.mamba2 import Mamba2 as OfficialMamba2
        try:
            import causal_conv1d  # noqa: F401
            fused = True
        except Exception:
            fused = False  # the fused path needs causal-conv1d; the unfused path does not
        kwargs.setdefault("use_mem_eff_path", fused)
        return OfficialMamba2(d_model=d_model, d_state=d_state, **kwargs)
    return Mamba2Torch(d_model, d_state=d_state, **kwargs)
