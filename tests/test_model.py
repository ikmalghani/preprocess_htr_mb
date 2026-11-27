import torch
import torch.nn.functional as F

from htrmb_ft.checkpoint import load_pretrained
from htrmb_ft.mamba2 import Mamba2Torch
from htrmb_ft.model import ModelConfig, build_model, count_parameters


def sequential_reference(m, u):
    """Plain recurrent form of Mamba-2 (slow, obviously correct)."""
    b, L, _ = u.shape
    z, xBC, dt = torch.split(m.in_proj(u), [m.d_inner, m.d_inner + 2 * m.d_state, m.nheads], -1)
    dt = F.softplus(dt + m.dt_bias)
    xBC = F.silu(m.conv1d(xBC.transpose(1, 2))[..., :L].transpose(1, 2))
    x, B, C = torch.split(xBC, [m.d_inner, m.d_state, m.d_state], -1)
    x = x.reshape(b, L, m.nheads, m.headdim)
    A = -torch.exp(m.A_log)
    h = torch.zeros(b, m.nheads, m.headdim, m.d_state, dtype=u.dtype)
    ys = []
    for t in range(L):
        h = h * torch.exp(dt[:, t] * A)[..., None, None] + torch.einsum("bh,bhp,bn->bhpn", dt[:, t], x[:, t], B[:, t])
        ys.append(torch.einsum("bhpn,bn->bhp", h, C[:, t]) + x[:, t] * m.D[None, :, None])
    y = torch.stack(ys, 1).reshape(b, L, m.d_inner) * F.silu(z)
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-5) * m.norm.weight
    return m.out_proj(y)


def test_mamba2_matches_recurrence():
    torch.manual_seed(0)
    m = Mamba2Torch(96, d_state=16).double()
    for L, chunk in [(64, 256), (50, 16), (300, 256)]:
        m.chunk_size = chunk
        u = torch.randn(2, L, 96, dtype=torch.double)
        assert (m(u) - sequential_reference(m, u)).abs().max() < 1e-5  # the layer computes internally in float32


def test_model_shapes_and_parameter_count():
    for width in (256, 512):
        m = build_model(70, ModelConfig(img_width=width)).eval()
        out = m(torch.rand(2, 1, 64, width))
        assert out.shape == (2, width // 4, 70)
    # the published configuration (depth 4, BiLSTM 512x2, embedding 768) has this many trainable parameters
    assert count_parameters(build_model(70)) == 84_230_470 and len(build_model(70).state_dict()) == 214


def test_masking_only_in_training():
    m = build_model(10, ModelConfig(depth=1)).eval()
    x = torch.rand(1, 1, 64, 256)
    assert torch.equal(m(x, 0.4, 8, use_masking=True), m(x))
    m.train()
    torch.manual_seed(0)
    assert not torch.equal(m(x, 0.4, 8, use_masking=True), m(x, 0.0, 1, use_masking=False))


def test_partial_loading_reinitialises_head():
    src = build_model(80, ModelConfig(img_width=512))
    sd = {k: v for k, v in src.state_dict().items()}
    dst = build_model(40, ModelConfig(img_width=256))
    info = load_pretrained(dst, sd, dict(source_nb_cls=80))
    assert info["loaded_tensors"] == len(dst.state_dict()) - 3 and info["skipped"] == []
    assert torch.equal(dst.head.bilstm.weight_ih_l0, src.head.bilstm.weight_ih_l0)
    assert torch.equal(dst.head.fc.weight[0], src.head.fc.weight[0])          # blank row copied
    assert not torch.equal(dst.head.fc.weight[1], src.head.fc.weight[1])      # characters re-initialised
    bad = build_model(80, ModelConfig(depth=2))
    try:
        load_pretrained(dst, bad.state_dict(), dict(source_nb_cls=80))
    except RuntimeError:
        pass
    else:
        raise AssertionError("a depth mismatch must be reported")
