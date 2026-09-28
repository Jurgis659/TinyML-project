"""The fp32 reference backend against autograd, on the CPU in fp64."""

from __future__ import annotations

import math

import pytest
import torch

from nunchux.attnbwd.backends.reference import reference_backward, reference_forward

pytestmark = pytest.mark.parametrize("causal", [False, True])


def _inputs(B=2, S=48, Skv=None, H=4, Hkv=None, D=32, dtype=torch.float64):
    g = torch.Generator().manual_seed(0)
    Skv = S if Skv is None else Skv
    Hkv = H if Hkv is None else Hkv
    q = torch.randn(B, S, H, D, generator=g, dtype=dtype, requires_grad=True)
    k = torch.randn(B, Skv, Hkv, D, generator=g, dtype=dtype, requires_grad=True)
    v = torch.randn(B, Skv, Hkv, D, generator=g, dtype=dtype, requires_grad=True)
    dout = torch.randn(B, S, H, D, generator=g, dtype=dtype)
    return q, k, v, dout


def _dense(q, k, v, scale, causal):
    heads = q.shape[2]
    kk = k.repeat_interleave(heads // k.shape[2], dim=2) if k.shape[2] != heads else k
    vv = v.repeat_interleave(heads // v.shape[2], dim=2) if v.shape[2] != heads else v
    s = (q.transpose(1, 2) * scale) @ kk.transpose(1, 2).transpose(-1, -2)
    if causal:
        sq, sk = s.shape[-2], s.shape[-1]
        i = torch.arange(sq).view(-1, 1)
        j = torch.arange(sk).view(1, -1)
        s = s.masked_fill(j > i + (sk - sq), float("-inf"))
    return (torch.softmax(s, -1) @ vv.transpose(1, 2)).transpose(1, 2)


@pytest.mark.parametrize("gqa", [False, True])
@pytest.mark.parametrize("rect", [False, True])
def test_reference_matches_autograd(causal, gqa, rect):
    q, k, v, dout = _inputs(Hkv=2 if gqa else None, Skv=64 if rect else None)
    scale = 1 / math.sqrt(q.shape[-1])
    out, lse = reference_forward(q, k, v, scale=scale, causal=causal)
    expect = _dense(q, k, v, scale, causal)
    torch.testing.assert_close(out, expect, rtol=1e-12, atol=1e-12)
    dq_a, dk_a, dv_a = torch.autograd.grad(expect, (q, k, v), dout)
    dq, dk, dv = reference_backward(q, k, v, out, dout, lse, scale=scale, causal=causal)
    for a, b in ((dq, dq_a), (dk, dk_a), (dv, dv_a)):
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)


def test_lse_is_natural_log(causal):
    q, k, v, _ = _inputs()
    scale = 0.3
    _, lse = reference_forward(q, k, v, scale=scale, causal=causal)
    s = (q.transpose(1, 2) * scale) @ k.transpose(1, 2).transpose(-1, -2)
    if causal:
        i = torch.arange(s.shape[-2]).view(-1, 1)
        j = torch.arange(s.shape[-1]).view(1, -1)
        s = s.masked_fill(j > i, float("-inf"))
    torch.testing.assert_close(lse, torch.logsumexp(s, -1), rtol=1e-12, atol=1e-12)
    assert lse.dtype == torch.float64 and tuple(lse.shape) == (2, 4, 48)
