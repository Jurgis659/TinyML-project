"""CPU fp64 tests for :mod:`nunchux.attnbwd.mxfp8_reference`. Never touches a GPU.

Ported from the ``backward-kernels`` script suite (75 checks). Every check of the
original is kept; the three bit-exact comparisons against nunchux-omni's
``_fake_mxfp8`` skip where omni is not installed, and the inline copy of that rule
(the original's fallback) runs everywhere.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import pytest
import torch

from nunchux.attnbwd import mxfp8_reference as ref
from nunchux.attnbwd.mxfp8_reference import (
    LOG2E,
    attention_backward,
    attention_forward,
    byte_exp2,
    core_to_input_grads,
    hadamard,
    mx_quant,
    mxfp8_attention,
    prepare,
    rotate,
    unrotate,
)

F64 = torch.float64
D = 128
HB = 64

FakeMXFP8 = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
]


def rel_max_err(a: torch.Tensor, b: torch.Tensor) -> float:
    """max|a - b| / max|b| (``b`` is the truth)."""
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-300)).item()


def rel_fro(a: torch.Tensor, b: torch.Tensor) -> float:
    """||a - b||_F / ||b||_F."""
    return ((a - b).norm() / b.norm()).item()


def make_qkv(
    b: int, s: int, h: int, d: int, *, seed: int, q_gain: float = 1.0, dtype: torch.dtype = F64
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random NHD q, k, v (q scaled by ``q_gain`` for sharper softmax rows)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(b, s, h, d, generator=g, dtype=dtype) * q_gain
    k = torch.randn(b, s, h, d, generator=g, dtype=dtype)
    v = torch.randn(b, s, h, d, generator=g, dtype=dtype)
    return q, k, v


# --------------------------------------------------------------------------
# 1. hadamard / rotate / unrotate
# --------------------------------------------------------------------------


def test_hadamard_orthogonal_and_symmetric():
    h = hadamard(HB, "cpu", F64)
    eye = torch.eye(HB, dtype=F64)
    assert (h @ h.T - eye).abs().max().item() < 1e-15
    assert torch.equal(h, h.T)


def test_rotate_roundtrip_and_score_invariance():
    q, _, _ = make_qkv(2, 64, 3, D, seed=1)
    rt = unrotate(rotate(q, HB), HB)
    assert (rt - q).abs().max().item() < 1e-14
    # score invariance: (qH)(kH)^T == q k^T
    _, k, _ = make_qkv(2, 64, 3, D, seed=2)
    s_rot = rotate(q, HB).transpose(1, 2) @ rotate(k, HB).transpose(1, 2).transpose(-1, -2)
    s_raw = q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2)
    assert rel_max_err(s_rot, s_raw) < 1e-14


def test_rotate_hb0_is_identity():
    q, _, _ = make_qkv(2, 64, 3, D, seed=1)
    assert rotate(q, 0) is q
    assert unrotate(q, 0) is q


# --------------------------------------------------------------------------
# 2. mx_quant vs the omni house rule
# --------------------------------------------------------------------------


def _outlier_qkv() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """fp32 q, k, v with a few outliers so the ue8m0 scale varies between blocks."""
    q, k, v = make_qkv(2, 96, 3, D, seed=3, q_gain=3.0, dtype=torch.float32)
    q[0, 0, 0, 5] = 900.0
    k[1, 7, 2, 70] = -300.0
    v[0, 3, 1, 33] = 250.0
    return q, k, v


def _inline_fake_mxfp8(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inline copy of omni's ``_fake_mxfp8`` (fp32, q/k returned unrotated, v per head dim)."""

    def roundtrip(x: torch.Tensor, rot: bool) -> torch.Tensor:
        shape = x.shape
        vals = x.float()
        if rot:
            h = hadamard(HB, x.device, torch.float32)
            vals = (vals.reshape(*shape[:-1], shape[-1] // HB, HB) @ h).reshape(shape)
        blocks = vals.reshape(*shape[:-1], shape[-1] // 32, 32)
        amax = blocks.abs().amax(dim=-1, keepdim=True)
        e = torch.where(amax > 0, (amax / 448.0).log2().ceil(), torch.zeros_like(amax))
        sc = torch.exp2(e)
        out = ((blocks / sc).to(torch.float8_e4m3fn).float() * sc).reshape(shape)
        if rot:
            ht = hadamard(HB, x.device, torch.float32).T
            out = (out.reshape(*shape[:-1], shape[-1] // HB, HB) @ ht).reshape(shape)
        return out.to(x.dtype)

    return roundtrip(q, True), roundtrip(k, True), roundtrip(v, False)


def _check_prepare_matches_fake(fake: FakeMXFP8) -> None:
    """``prepare`` with the fold set to 1 reproduces ``fake`` bit-exactly.

    ``_fake_mxfp8`` computes in fp32 and returns q, k UNROTATED, and it quantizes v
    along the head dim; so compare in fp32, after ``unrotate``, and check v with
    ``mx_quant(v, axis=-1)`` (``prepare`` blocks v along the KV axis, which is the
    kernel's layout, not ``_fake_mxfp8``'s).
    """
    scale = 1.0 / LOG2E
    assert scale * LOG2E == 1.0, "fold is not exactly 1"
    q, k, v = _outlier_qkv()
    fq, fk, fv = fake(q, k, v)
    qh, kh, _ = prepare(q, k, v, scale=scale, hb=HB)
    q_back, k_back = unrotate(qh, HB), unrotate(kh, HB)
    assert torch.equal(q_back, fq), f"q mismatches: {(q_back != fq).sum().item()}"
    assert torch.equal(k_back, fk), f"k mismatches: {(k_back != fk).sum().item()}"
    v_headdim = mx_quant(v, axis=-1)
    assert torch.equal(v_headdim, fv), f"v mismatches: {(v_headdim != fv).sum().item()}"


def test_mx_quant_matches_omni_fake_mxfp8():
    identity = pytest.importorskip("nunchux.omni.engine.substrate.attention.identity")
    assert identity.MXFP8.hadamard_block == HB, identity.MXFP8.hadamard_block
    _check_prepare_matches_fake(identity._fake_mxfp8)


def test_mx_quant_matches_inline_house_rule():
    _check_prepare_matches_fake(_inline_fake_mxfp8)


def test_mx_quant_v_axis_and_dtype_paths():
    q, k, v = _outlier_qkv()
    scale = 1.0 / LOG2E
    qh, _, vh = prepare(q, k, v, scale=scale, hb=HB)
    # prepare's v is blocked along the KV axis: same rule, transposed
    vt = mx_quant(v.transpose(1, 3).contiguous(), axis=-1).transpose(1, 3)
    assert torch.equal(vh, vt), f"v axis=1 mismatches: {(vh != vt).sum().item()}"
    # all decoded values are e4m3 codes times a power of two: they survive a bf16 cast
    assert torch.equal(qh.bfloat16().float(), qh)
    # bf16 input path (upcast, quantize, cast back) matches the fp32 path
    qb = q.bfloat16()
    assert torch.equal(mx_quant(qb, -1).float(), mx_quant(qb.float(), -1))
    # fp64 input path: identical rule, so within an e4m3 tie of the fp32 result
    q64 = q.double()
    assert rel_max_err(mx_quant(q64, -1), mx_quant(q, -1).double()) < 1e-6


# --------------------------------------------------------------------------
# 2b. byte_exp2
# --------------------------------------------------------------------------


def test_byte_exp2_integer_window():
    """Integer u within the e4m3 window (at most 13 binades below the block max)
    decodes exactly to 2**u with beta=0; entries 14 or more binades below the block
    max flush to 0 (the format's floor)."""
    u = -(torch.arange(32, dtype=F64) % 7).reshape(1, 32)
    exact = byte_exp2(u, axis=-1, beta=0.0)
    assert torch.equal(exact, torch.exp2(u))
    u = torch.arange(-32, 0, dtype=F64).reshape(1, 32)
    est = byte_exp2(u, axis=-1, beta=0.0)
    assert bool((est[0, :18] == 0).all()), "entries >= 14 binades under block max nonzero"
    assert torch.equal(est[0, 18:], torch.exp2(u[0, 18:]))


def test_byte_exp2_masked_and_random():
    """Masked entries give 0, everything is finite, and the default beta keeps the
    relative error on random u <= 0 small."""
    g = torch.Generator().manual_seed(4)
    u = -torch.rand(4, 320, generator=g, dtype=F64) * 12
    u[0, :32] = -math.inf
    u[1, 5] = -math.inf
    est = byte_exp2(u, axis=-1)
    assert bool((est[u == -math.inf] == 0).all()), "masked entries nonzero"
    assert bool(torch.isfinite(est).all())
    fin = u != -math.inf
    err = ((est[fin] - torch.exp2(u[fin])).abs() / torch.exp2(u[fin])).max().item()
    assert err < 0.1


# --------------------------------------------------------------------------
# 3. manual backward == autograd through the STE graph
# --------------------------------------------------------------------------

BWD_CASES = [("exact", 2, 320, 3), ("mx", 2, 320, 3), ("byte", 2, 320, 3), ("byte", 1, 1024, 2)]
BWD_TOL = 1e-10


@dataclass
class BwdCase:
    """One forward + autograd + manual backward run, shared by the backward tests."""

    p_mode: str
    b: int
    s: int
    h: int
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    qh: torch.Tensor
    kh: torch.Tensor
    vh: torch.Tensor
    o: torch.Tensor
    lse: torch.Tensor
    aux: dict[str, torch.Tensor]
    do: torch.Tensor
    dqh: torch.Tensor
    dkh: torch.Tensor
    dvh: torch.Tensor


@pytest.fixture(scope="module", params=BWD_CASES, ids=lambda c: f"{c[0]}-S{c[2]}")
def bwd_case(request: pytest.FixtureRequest) -> BwdCase:
    p_mode, b, s, h = request.param
    q, k, v = make_qkv(b, s, h, D, seed=5, q_gain=2.5)
    q.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)
    scale = 1.0 / math.sqrt(D)
    qh, kh, vh = prepare(q, k, v, scale=scale, hb=HB)
    for t in (qh, kh, vh):
        t.retain_grad()
    o, lse, aux = attention_forward(qh, kh, vh, p_mode=p_mode, return_aux=True)
    g = torch.Generator().manual_seed(6)
    do = torch.randn(o.shape, generator=g, dtype=o.dtype)
    (o * do).sum().backward()
    dqh, dkh, dvh = attention_backward(
        qh.detach(),
        kh.detach(),
        vh.detach(),
        do,
        o.detach(),
        lse.detach(),
        p_mode=p_mode,
        d_from="ref",
        dv_with="ptilde",
    )
    return BwdCase(p_mode, b, s, h, q, k, v, qh, kh, vh, o, lse, aux, do, dqh, dkh, dvh)


def test_backward_core_grads_match_autograd(bwd_case: BwdCase):
    c = bwd_case
    for lbl, man, auto in (
        ("dQh", c.dqh, c.qh.grad),
        ("dKh", c.dkh, c.kh.grad),
        ("dVh", c.dvh, c.vh.grad),
    ):
        e = rel_max_err(man, auto)
        assert e < BWD_TOL, f"{lbl} rel-max vs autograd = {e:.3e}"


def test_backward_input_grads_match_autograd(bwd_case: BwdCase):
    c = bwd_case
    scale = 1.0 / math.sqrt(D)
    dq, dk, dv = core_to_input_grads(c.dqh, c.dkh, c.dvh, scale=scale, hb=HB)
    for lbl, man, auto in (("dq", dq, c.q.grad), ("dk", dk, c.k.grad), ("dv", dv, c.v.grad)):
        e = rel_max_err(man, auto)
        assert e < BWD_TOL, f"{lbl} rel-max vs autograd = {e:.3e}"


def test_backward_d_from_o(bwd_case: BwdCase):
    """The D = rowsum(dO * O) variant only agrees with autograd when O == O_ref."""
    c = bwd_case
    if c.p_mode == "exact":
        dqh2, dkh2, _ = attention_backward(
            c.qh.detach(),
            c.kh.detach(),
            c.vh.detach(),
            c.do,
            c.o.detach(),
            c.lse.detach(),
            p_mode=c.p_mode,
            d_from="o",
        )
        e = max(rel_max_err(dqh2, c.qh.grad), rel_max_err(dkh2, c.kh.grad))
        assert e < BWD_TOL, f"d_from='o' rel-max vs autograd = {e:.3e}"
    else:
        dqh2, _, _ = attention_backward(
            c.qh.detach(),
            c.kh.detach(),
            c.vh.detach(),
            c.do,
            c.aux["o_ref"],
            c.lse.detach(),
            p_mode=c.p_mode,
            d_from="o",
        )
        e = rel_max_err(dqh2, c.qh.grad)
        assert e < BWD_TOL, f"d_from='o' with o_ref rel-max vs autograd = {e:.3e}"


def test_backward_aux_contract(bwd_case: BwdCase):
    c = bwd_case
    lse_from_aux = (c.aux["rowmax2"] + torch.log2(c.aux["l"])) / LOG2E
    assert rel_max_err(lse_from_aux, c.lse.detach()) < 1e-14
    if c.p_mode == "exact":
        assert torch.equal(c.aux["o_ref"], c.o.detach())
    else:
        assert rel_fro(c.o.detach(), c.aux["o_ref"]) > 0, "quantized P should move O"


def test_backward_shapes_and_dtypes(bwd_case: BwdCase):
    c = bwd_case
    assert c.lse.dtype == F64
    assert tuple(c.o.shape) == (c.b, c.s, c.h, D) and c.o.dtype == F64
    assert tuple(c.lse.shape) == (c.b, c.h, c.s)


# --------------------------------------------------------------------------
# 4. degenerate case == plain softmax attention
# --------------------------------------------------------------------------


def test_degenerate_plain_softmax():
    """quant=False, hb=0, exact -> softmax(scale q k^T) v, forward and backward."""
    q, k, v = make_qkv(2, 320, 3, D, seed=7, q_gain=2.0)
    scale = 1.0 / math.sqrt(D)
    q1, k1, v1 = (t.clone().requires_grad_(True) for t in (q, k, v))
    q2, k2, v2 = (t.clone().requires_grad_(True) for t in (q, k, v))
    o1, lse1 = mxfp8_attention(q1, k1, v1, scale=scale, hb=0, quant=False, p_mode="exact")
    s = (q2.transpose(1, 2) @ k2.transpose(1, 2).transpose(-1, -2)) * scale
    p = torch.softmax(s, dim=-1)
    o2 = (p @ v2.transpose(1, 2)).transpose(1, 2)
    lse2 = torch.logsumexp(s, dim=-1)
    g = torch.Generator().manual_seed(8)
    do = torch.randn(o1.shape, generator=g, dtype=F64)
    (o1 * do).sum().backward()
    (o2 * do).sum().backward()
    assert (o1 - o2).abs().max().item() < 1e-12
    assert (lse1 - lse2).abs().max().item() < 1e-12
    for lbl, a, b in (
        ("dq", q1.grad, q2.grad),
        ("dk", k1.grad, k2.grad),
        ("dv", v1.grad, v2.grad),
    ):
        e = (a - b).abs().max().item()
        assert e < 1e-12, f"max|{lbl} - plain| = {e:.3e}"


# --------------------------------------------------------------------------
# 5. single-head numbers
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("mode", "expect"), [("byte", 0.018), ("mx", 0.014)])
def test_single_head_ptilde_error(mode: str, expect: float):
    """|Pt - P|_F / |P|_F for the byte and mx estimates at S=1024, D=128, q*2.5
    (single head, seed 0, scale 1/sqrt(D)). Expected about 0.018 (byte) and 0.014
    (mx); asserted loosely since the original script's seed is unknown."""
    q, k, v = make_qkv(1, 1024, 1, D, seed=0, q_gain=2.5)
    scale = 1.0 / math.sqrt(D)
    qh, kh, _ = prepare(q, k, v, scale=scale, hb=HB)
    s2 = ref._scores(qh, kh)
    p, _, _, _ = ref._probabilities(s2, "exact", -0.35)
    _, pt, _, _ = ref._probabilities(s2, mode, -0.35)
    e = rel_fro(pt, p)
    assert expect / 2 <= e <= 2 * expect, f"|Pt-P|_F/|P|_F {mode} = {e:.4f}, expect ~{expect}"
    # each Pt row is normalized by the exact l, so it is not exactly a distribution
    rs = (pt.sum(-1) - 1).abs().max().item()
    assert rs < 0.05
