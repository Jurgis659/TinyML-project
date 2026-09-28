"""Triton backend: plain-bf16 mode against FA4 and the reference; MXFP8 mode against
autograd of the fake-quantized reference; determinism; the CUDA preprocess hook."""

from __future__ import annotations

import math

import pytest
import torch

from nunchux.attnbwd import attention, attention_backward
from nunchux.attnbwd.backends.reference import reference_forward
from tests._helpers import bf16_reference, floor_check, grads_of, maxabs, rel_l2
from tests._inputs import make_qkv
from tests.conftest import requires_triton

pytestmark = [pytest.mark.gpu, pytest.mark.triton, requires_triton]
LABELS = ("out", "dq", "dk", "dv")


@pytest.mark.parametrize("seq", [1024, 2091, 4224])
def test_plain_bf16_matches_reference(seq):
    q, k, v, dout = make_qkv(1, seq, 2, 128, device="cuda")
    scale = 1 / math.sqrt(128)
    truth = grads_of(
        lambda a, b, c: reference_forward(a.float(), b.float(), c.float(), scale=scale)[0],
        q,
        k,
        v,
        dout,
    )
    floor = grads_of(lambda a, b, c: bf16_reference(a, b, c), q, k, v, dout)
    kernel = grads_of(
        lambda a, b, c: attention(a, b, c, backend="reference", bwd_backend="triton"),
        q,
        k,
        v,
        dout,
    )
    floor_check(kernel, truth, floor)


@pytest.mark.parametrize("seq", [1024, 2091])
def test_plain_bf16_vs_fa4_same_inputs(seq):
    pytest.importorskip("flash_attn")
    q, k, v, dout = make_qkv(1, seq, 2, 128, device="cuda")
    out, lse = reference_forward(q, k, v, scale=128**-0.5)
    tq, tk, tv = attention_backward(q, k, v, out, dout, lse, backend="triton")
    fq, fk, fv = attention_backward(q, k, v, out, dout, lse, backend="fa4")
    # plain mode folds q into bf16 before the kernel (one extra rounding FA4 does not make),
    # so dq/dk sit at bf16 output-rounding distance; dv shares the same P and dout
    assert rel_l2(tq, fq) < 5e-3 and rel_l2(tk, fk) < 5e-3
    assert rel_l2(tv, fv) < 5e-3


def test_deterministic():
    q, k, v, dout = make_qkv(1, 2091, 2, 128, device="cuda")
    out, lse = reference_forward(q, k, v, scale=128**-0.5)
    a = attention_backward(q, k, v, out, dout, lse, backend="triton")
    b = attention_backward(q, k, v, out, dout, lse, backend="triton")
    assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def test_cuda_preprocess_matches_triton():
    from nunchux.attnbwd import _ext

    if not _ext.HAS_CUDA_EXT:
        pytest.skip(f"extension absent: {_ext.EXT_ERROR}")
    q, k, v, dout = make_qkv(1, 1024, 2, 128, device="cuda")
    out, lse = reference_forward(q, k, v, scale=128**-0.5)
    a = attention_backward(q, k, v, out, dout, lse, backend="triton", preprocess="triton")
    b = attention_backward(q, k, v, out, dout, lse, backend="triton", preprocess="cuda")
    for x, y in zip(a, b, strict=True):
        assert maxabs(x, y) <= 2 * float(y.float().abs().max()) * 2**-8


# ---------------------------------------------------------------- MXFP8 mode


def _bf16_floor_mxfp8(q, k, v, dout, scale, hb, p_mode):
    """A genuinely bf16 implementation of the fake-quantized function (score and PV matmuls
    in bf16)."""
    ref = pytest.importorskip("nunchux.attnbwd.mxfp8_reference")
    with torch.no_grad():
        qh, kh, vh = (
            t.to(torch.bfloat16) for t in ref.prepare(q, k, v, scale=scale, hb=hb, quant=True)
        )
    qb, kb, vb = (t.clone().requires_grad_(True) for t in (qh, kh, vh))
    s2 = qb.transpose(1, 2) @ kb.transpose(1, 2).transpose(-1, -2)
    u = s2.float() - s2.float().amax(-1, keepdim=True)
    e = torch.exp2(u)
    l = e.sum(-1, keepdim=True)  # noqa: E741
    p = e / l
    if p_mode == "exact":
        pt = p
    elif p_mode == "mx":
        pt = ref.mx_quant(e, axis=-1) / l
    else:
        pt = ref.byte_exp2(u, axis=-1) / l
    o = (ref.ste(p, pt).to(torch.bfloat16) @ vb.transpose(1, 2)).transpose(1, 2)
    g = torch.autograd.grad(o, (qb, kb, vb), dout.to(o.dtype))
    dq, dk, dv = ref.core_to_input_grads(
        g[0].float(), g[1].float(), g[2].float(), scale=scale, hb=hb
    )
    return o.detach().float(), dq, dk, dv


@pytest.mark.parametrize("seq", [1024, 2091])
@pytest.mark.parametrize(
    "p_mode,d_from,p_byte",
    [
        ("exact", "ref", False),
        ("byte", "ref", True),
        ("byte", "kernel", True),
        ("mx", "ref", False),
    ],
)
def test_mxfp8_mode_matches_autograd(seq, p_mode, d_from, p_byte, log_metrics):
    ref = pytest.importorskip("nunchux.attnbwd.mxfp8_reference")
    from nunchux.attnbwd import mxfp8_attention

    q, k, v, dout = make_qkv(1, seq, 2, 128, device="cuda", q_scale=2.5)
    scale, hb = 1 / math.sqrt(128), 64
    truth = grads_of(
        lambda a, b, c: ref.mxfp8_attention(
            a.float(), b.float(), c.float(), scale=scale, hb=hb, p_mode=p_mode
        )[0],
        q,
        k,
        v,
        dout,
    )
    floor = _bf16_floor_mxfp8(q, k, v, dout, scale, hb, p_mode)
    kernel = grads_of(
        lambda a, b, c: mxfp8_attention(
            a,
            b,
            c,
            scale=scale,
            hb=hb,
            p_mode=p_mode,
            d_from=d_from,
            p_byte=p_byte,
            bwd_backend="triton",
        ),
        q,
        k,
        v,
        dout,
    )
    rows = floor_check(
        kernel, truth, floor, limits=(2.0, 3.0, 3.0, 3.0 if p_byte or p_mode == "exact" else 1e9)
    )
    for lbl, _err, _fl, ratio in rows:
        log_metrics(
            f"mxfp8 {p_mode}/{d_from}/byte={p_byte} S={seq} {lbl} ratio={ratio:.2f}",
            kernel[LABELS.index(lbl)],
            truth[LABELS.index(lbl)],
        )


def test_mxfp8_mode_through_fa4():
    """The same MXFP8 forward with FA4 as the core backward (exact P in dV)."""
    pytest.importorskip("flash_attn")
    ref = pytest.importorskip("nunchux.attnbwd.mxfp8_reference")
    from nunchux.attnbwd import mxfp8_attention

    q, k, v, dout = make_qkv(1, 1024, 2, 128, device="cuda", q_scale=2.5)
    scale = 1 / math.sqrt(128)
    truth = grads_of(
        lambda a, b, c: ref.mxfp8_attention(
            a.float(), b.float(), c.float(), scale=scale, hb=64, p_mode="exact"
        )[0],
        q,
        k,
        v,
        dout,
    )
    floor = _bf16_floor_mxfp8(q, k, v, dout, scale, 64, "exact")
    fa4 = grads_of(
        lambda a, b, c: mxfp8_attention(a, b, c, scale=scale, bwd_backend="fa4"), q, k, v, dout
    )
    tri = grads_of(
        lambda a, b, c: mxfp8_attention(a, b, c, scale=scale, bwd_backend="triton"), q, k, v, dout
    )
    floor_check(fa4, truth, floor)
    assert torch.equal(fa4[3], tri[3]), (
        "dv must be bit-identical between FA4 and Triton with exact P"
    )
