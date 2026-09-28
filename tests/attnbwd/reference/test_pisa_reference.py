"""CPU fp64 checks of the PiSA reference (``backends/_pisa_reference.py``): the closed-form
backward equals autograd, keeping every chunk equals dense attention, gradcheck on a tiny
problem, and fp32/bf16 smoke against fp64."""

from __future__ import annotations

import math

import pytest
import torch

from nunchux.attnbwd.backends import _pisa_reference as ref

F64 = torch.float64


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.detach(), b.detach()
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-300))


def make_inputs(B, H, S, D, seed):
    g = torch.Generator().manual_seed(seed)
    q, k, v = (
        torch.randn(B, S, H, D, generator=g, dtype=F64, requires_grad=True) for _ in range(3)
    )
    dO = torch.randn(B, S, H, D, generator=g, dtype=F64)
    return q, k, v, dO, g


@pytest.mark.parametrize("S", [640, 555], ids=["5-full-chunks", "last-chunk-43-rows"])
@pytest.mark.parametrize("order", [1, 2])
def test_manual_backward_equals_autograd(S, order):
    q, k, v, dO, g = make_inputs(2, 3, S, 16, 1234 + S + order)
    kept = ref.random_kept(2, 3, S, 2, generator=g)
    scale = 1.0 / math.sqrt(16)
    out, LSE = ref.pisa_forward(q, k, v, kept, scale, order)
    auto = torch.autograd.grad(out, (q, k, v), dO)
    manual = ref.pisa_backward(q, k, v, dO, kept, scale, order, out, LSE)
    errs = [rel_err(m, a) for m, a in zip(manual, auto, strict=True)]
    assert max(errs) < 1e-10, errs


@pytest.mark.parametrize("order", [1, 2])
def test_all_kept_equals_dense(order):
    B, H, S, D = 2, 3, 555, 16
    N, Tq = math.ceil(S / ref.CHUNK), math.ceil(S / ref.TILE)
    q, k, v, dO, _ = make_inputs(B, H, S, D, 7)
    kept = torch.arange(N, dtype=torch.int32).expand(B * H, Tq, N).contiguous()
    scale = 1.0 / math.sqrt(D)
    out, LSE = ref.pisa_forward(q, k, v, kept, scale, order)
    out_d, LSEd = ref.dense_forward(q, k, v, scale)
    assert torch.allclose(out, out_d, atol=1e-12, rtol=1e-12)
    assert torch.allclose(LSE, LSEd, atol=1e-12, rtol=1e-12)
    g_p = torch.autograd.grad(out, (q, k, v), dO)
    g_d = torch.autograd.grad(out_d, (q, k, v), dO)
    g_m = ref.pisa_backward(q, k, v, dO, kept, scale, order, out, LSE)
    errs = [max(rel_err(a, b), rel_err(m, b)) for a, m, b in zip(g_p, g_m, g_d, strict=True)]
    assert max(errs) < 1e-12, errs


@pytest.mark.parametrize("order", [1, 2])
def test_gradcheck(order):
    B, H, S, D, NS = 1, 1, 300, 2, 1  # N=3 chunks (last has 44 rows), Tq=2 tiles
    q, k, v, _, g = make_inputs(B, H, S, D, 99)
    kept = ref.random_kept(B, H, S, NS, generator=g)
    scale = 1.0 / math.sqrt(D)

    def fn(q_, k_, v_):
        return ref.pisa_forward(q_, k_, v_, kept, scale, order)[0]

    assert torch.autograd.gradcheck(fn, (q, k, v), eps=1e-6, atol=1e-6, rtol=1e-4, fast_mode=True)


@pytest.mark.parametrize(
    "dtype,tol", [(torch.float32, 1e-4), (torch.bfloat16, 1.5e-1)], ids=["fp32", "bf16"]
)
def test_low_precision_smoke(dtype, tol):
    B, H, S, D, NS = 1, 2, 555, 16, 2
    q, k, v, dO, g = make_inputs(B, H, S, D, 5)
    kept = ref.random_kept(B, H, S, NS, generator=g)
    scale = 1.0 / math.sqrt(D)
    out64, LSE64 = ref.pisa_forward(q, k, v, kept, scale, 2)
    g64 = ref.pisa_backward(q, k, v, dO, kept, scale, 2, out64, LSE64)
    cast = [t.detach().to(dtype) for t in (q, k, v, dO)]
    out, LSE = ref.pisa_forward(*cast[:3], kept, scale, 2)
    grads = ref.pisa_backward(*cast, kept, scale, 2, out, LSE)
    assert out.dtype == dtype
    assert all(torch.isfinite(t).all() for t in (out, LSE, *grads))
    errs = [rel_err(out.double(), out64)] + [
        rel_err(a.double(), b) for a, b in zip(grads, g64, strict=True)
    ]
    assert max(errs) < tol, errs


def test_kept_masks_agree():
    """The per-query skip mask and the per-token attend mask describe the same keep set."""
    B, H, S = 1, 2, 300
    _, _, _, _, g = make_inputs(B, H, S, 2, 3)
    kept = ref.random_kept(B, H, S, 1, generator=g)
    skipped = ref.kept_to_skipped(kept, S, H)
    tok = ref.kept_token_mask(kept, S, H)
    chunk_of = torch.arange(S) // ref.CHUNK
    assert torch.equal(tok, ~skipped[:, :, :, chunk_of])
    with pytest.raises(ValueError, match="tiles"):
        ref.kept_to_skipped(kept[:, :1], S, H)
