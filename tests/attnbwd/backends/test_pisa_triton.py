# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Triton PiSA backward (``backends/pisa_triton.py``): parity at the bf16 floor with the fp32
reference of the same function and keep set; density 1.0 reproduces the dense Triton
backward; determinism; a dead chunk gets its scatter term alone; padded and duplicated keep
sets change nothing; the folded (MXFP8) mode; byte-P dV; opcheck, torch.compile and
SMOKE-grade timing; sharp-attention regimes; the backend-level surface."""

from __future__ import annotations

import logging
import math

import pytest
import torch

from nunchux.attnbwd import attention_backward, explain
from nunchux.attnbwd.backends import _pisa_reference as ref
from nunchux.attnbwd.utils import LOG2E
from tests._helpers import floor_check, grads_of, maxabs, rel_l2
from tests._inputs import REGIMES, channel_gain, logit_spread_std, make_qkv, make_qkv_sharp
from tests._pisa_gate import gate_kept
from tests.conftest import requires_pisa, requires_sm, requires_triton

pytestmark = [pytest.mark.gpu, pytest.mark.triton, requires_triton]
log = logging.getLogger("attnbwd.tests")
LABELS = ("out", "dq", "dk", "dv")
B, H, D = 1, 2, 128
SCALE = 1.0 / math.sqrt(D)
KEEPS = ["ns2", "ns6", "gate25", "gate50"]


# ------------------------------------------------------------------ helpers


def _kernel():
    """The kernel entry point; the module's absence skips the test."""
    return pytest.importorskip("nunchux.attnbwd.backends.pisa_triton").pisa_triton_backward


def _kept(kind: str, q, k, v, seq: int, seed: int = 11) -> torch.Tensor:
    """``nsK``: ``random_kept`` with K chunks per tile; ``gateP``: the torch gate at P%."""
    if kind.startswith("ns"):
        g = torch.Generator().manual_seed(seed)
        return ref.random_kept(B, H, seq, int(kind[2:]), generator=g).to(q.device)
    return gate_kept(q, k, v, SCALE, int(kind.removeprefix("gate")) / 100)


def _kept_all(seq: int, device) -> torch.Tensor:
    n, tq = math.ceil(seq / ref.CHUNK), math.ceil(seq / ref.TILE)
    return torch.arange(n, dtype=torch.int32, device=device).view(1, 1, n).expand(B * H, tq, n)


def _forward(q, k, v, kept, order: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(out bf16, lse fp32)`` of the fp32 reference forward with this keep set."""
    with torch.no_grad():
        out, lse = ref.pisa_forward(q.float(), k.float(), v.float(), kept, SCALE, order)
    return out.to(q.dtype).contiguous(), lse.contiguous()


def _run(q, k, v, dout, kept, order: int, **kw) -> tuple[torch.Tensor, ...]:
    """``(out, dq, dk, dv)`` fp32 with the kernel's gradients; ``out`` is the reference's."""
    out, lse = _forward(q, k, v, kept, order)
    dq, dk, dv = _kernel()(q, k, v, out, dout, lse, kept, scale=SCALE, order=order, **kw)
    return out.float(), dq.float(), dk.float(), dv.float()


def _truth_and_floor(q, k, v, dout, kept, order: int):
    truth = grads_of(
        lambda a, b, c: ref.pisa_forward(a.float(), b.float(), c.float(), kept, SCALE, order)[0],
        q,
        k,
        v,
        dout,
    )
    floor = grads_of(
        lambda a, b, c: ref.pisa_forward(a, b, c, kept, SCALE, order)[0], q, k, v, dout
    )
    return truth, floor


def _parts(q, k, v, dout, kept, order: int, out, lse) -> dict[str, torch.Tensor]:
    """The reference decomposition in the dtype of ``q``."""
    with torch.no_grad():
        return ref.pisa_backward(
            q, k, v, dout.to(q.dtype), kept, SCALE, order, out.to(q.dtype), lse, return_parts=True
        )[3]


def _time_ms(fn, iters: int = 20, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


# ------------------------------------------------------------------ 1. parity


@pytest.mark.parametrize("seq", [1024, 2091, 4224])
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("keep", KEEPS)
def test_parity_with_reference(seq, order, keep, log_metrics):
    """Kernel vs fp32 autograd of ``pisa_forward`` with the SAME keep set, bf16 autograd of
    the same function as the floor (limits 2, 3, 3, 3)."""
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    kept = _kept(keep, q, k, v, seq)
    truth, floor = _truth_and_floor(q, k, v, dout, kept, order)
    kernel = _run(q, k, v, dout, kept, order)
    rows = floor_check(kernel, truth, floor)
    for lbl, err, fl, ratio in rows:
        log_metrics(
            f"pisa_triton S={seq} order={order} keep={keep} {lbl} "
            f"kernel={err:.3e} floor={fl:.3e} ratio={ratio:.2f}",
            kernel[LABELS.index(lbl)],
            truth[LABELS.index(lbl)],
        )


# ------------------------------------------------------- 1b. every chunk virtual


@pytest.mark.parametrize("seq", [1024, 2091])
@pytest.mark.parametrize("order", [1, 2])
def test_all_virtual_matches_reference(seq, order, log_metrics):
    """``kept = -1`` everywhere: the virtual half alone (no exact chunks) sits at the floor."""
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    tq = math.ceil(seq / ref.TILE)
    kept = torch.full((B * H, tq, 1), -1, dtype=torch.int32, device=q.device)
    truth, floor = _truth_and_floor(q, k, v, dout, kept, order)
    kernel = _run(q, k, v, dout, kept, order)
    rows = floor_check(kernel, truth, floor)
    for lbl, err, fl, ratio in rows:
        log_metrics(
            f"pisa_triton all-virtual S={seq} order={order} {lbl} "
            f"kernel={err:.3e} floor={fl:.3e} ratio={ratio:.2f}",
            kernel[LABELS.index(lbl)],
            truth[LABELS.index(lbl)],
        )


# ------------------------------------------------------------- 2. density 1.0


@pytest.mark.parametrize("seq", [1024, 2091])
@pytest.mark.parametrize("order", [1, 2])
def test_density_one_matches_dense_triton(seq, order):
    """Every chunk kept: no virtual tokens, so on the folded operands dv is the dense Triton
    backward bit for bit and dq/dk sit within bf16 rounding (both return dQ-hat)."""
    from nunchux.attnbwd.backends.triton_kernels import triton_core_backward

    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    kept = _kept_all(seq, q.device)
    with torch.no_grad():
        out, lse = ref.dense_forward(q.float(), k.float(), v.float(), SCALE)
    out = out.to(q.dtype).contiguous()
    q_hat = (q.float() * SCALE * LOG2E).to(q.dtype)
    dq_d, dk_d, dv_d = triton_core_backward(q_hat, k, v, out, dout, lse)
    dq_p, dk_p, dv_p = _kernel()(
        q_hat,
        k,
        v,
        out,
        dout,
        lse,
        kept,
        scale=SCALE,
        order=order,
        folded=True,
        preprocess="triton",
    )
    assert torch.equal(dv_p, dv_d), f"dv differs from the dense kernel: {maxabs(dv_p, dv_d):.3e}"
    assert rel_l2(dq_p, dq_d) < 1e-2, f"dq rel_l2 {rel_l2(dq_p, dq_d):.3e}"
    assert rel_l2(dk_p, dk_d) < 1e-2, f"dk rel_l2 {rel_l2(dk_p, dk_d):.3e}"


# ------------------------------------------------------------ 3. determinism


def test_deterministic():
    q, k, v, dout = make_qkv(B, 2091, H, D, device="cuda")
    kept = _kept("gate50", q, k, v, 2091)
    out, lse = _forward(q, k, v, kept, 2)
    a = _kernel()(q, k, v, out, dout, lse, kept, scale=SCALE, order=2)
    b = _kernel()(q, k, v, out, dout, lse, kept, scale=SCALE, order=2)
    assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


# -------------------------------------------------------------- 4. dead chunk


@pytest.mark.parametrize("order", [1, 2])
def test_dead_chunk_gets_scatter_only(order, log_metrics):
    """A chunk no tile keeps has no exact half: its dk/dv rows are the reference's
    ``dk_scatter``/``dv_scatter`` alone, within the bf16 floor of that part."""
    seq = 2091
    n, tq = math.ceil(seq / ref.CHUNK), math.ceil(seq / ref.TILE)
    dead = n // 2
    g = torch.Generator().manual_seed(5)
    scores = torch.rand(B * H, tq, n, generator=g)
    scores[..., dead] = -1.0  # never in the top 3
    kept = scores.topk(3, dim=-1).indices.sort(dim=-1).values.to(torch.int32).cuda()
    assert not bool((kept == dead).any())
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    out, lse = _forward(q, k, v, kept, order)
    _dq, dk, dv = _kernel()(q, k, v, out, dout, lse, kept, scale=SCALE, order=order)
    p32 = _parts(q.float(), k.float(), v.float(), dout, kept, order, out, lse)
    p16 = _parts(q, k, v, dout, kept, order, out, lse)
    rows = slice(dead * ref.CHUNK, (dead + 1) * ref.CHUNK)
    assert float(p32["dk_exact"][:, rows].abs().max()) == 0.0  # the chunk really is dead
    for name, got in (("dk_scatter", dk), ("dv_scatter", dv)):
        truth, floor = p32[name][:, rows], p16[name][:, rows].float()
        ke, fe = maxabs(got[:, rows], truth), maxabs(floor, truth)
        ratio = ke / fe if fe > 0 else (0.0 if ke == 0 else float("inf"))
        log_metrics(
            f"dead chunk order={order} {name} kernel={ke:.3e} floor={fe:.3e} ratio={ratio:.2f}",
            got[:, rows],
            truth,
        )
        assert ratio <= 3.0, f"{name}: kernel err {ke:.3e} vs floor {fe:.3e} (ratio {ratio:.2f})"


# ------------------------------------------------- 5. invalid / duplicate ids


def test_padding_and_duplicates_change_nothing():
    """Entries outside ``[0, N)`` and consecutive duplicates contribute exactly nothing."""
    seq = 2091
    n = math.ceil(seq / ref.CHUNK)
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    kept = _kept("ns3", q, k, v, seq)
    out, lse = _forward(q, k, v, kept, 2)
    base = _kernel()(q, k, v, out, dout, lse, kept, scale=SCALE, order=2)
    neg, big = torch.full_like(kept[..., :1], -1), torch.full_like(kept[..., :1], n)
    variants = {
        "-1 after": torch.cat([kept, neg], -1),
        "N twice after": torch.cat([kept, big, big], -1),
        "-1 before": torch.cat([neg, kept], -1),
        "last id repeated": torch.cat([kept, kept[..., -1:]], -1),
        "every id twice": kept.repeat_interleave(2, dim=-1),
        "-1 before and after": torch.cat([neg, kept, neg], -1),
    }
    for name, kp in variants.items():
        got = _kernel()(q, k, v, out, dout, lse, kp.contiguous(), scale=SCALE, order=2)
        for lbl, a, b in zip(LABELS[1:], got, base, strict=True):
            assert torch.equal(a, b), f"{name}: {lbl} changed by {maxabs(a, b):.3e}"


# ------------------------------------------------------------ 6. folded mode


def test_folded_matches_plain():
    """``folded=True`` on ``q_hat = bf16(q * scale * log2e)`` returns the gradient w.r.t.
    ``q_hat`` (the dense Triton convention); folded back it matches the plain call within
    the bf16 rounding of ``q_hat``."""
    seq = 2091
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    kept = _kept("gate50", q, k, v, seq)
    out, lse = _forward(q, k, v, kept, 2)
    plain = _kernel()(q, k, v, out, dout, lse, kept, scale=SCALE, order=2)
    fold = SCALE * LOG2E
    q_hat = (q.float() * fold).to(q.dtype)
    dq_f, dk_f, dv_f = _kernel()(
        q_hat, k, v, out, dout, lse, kept, scale=SCALE, order=2, folded=True
    )
    folded = (dq_f.float() * fold, dk_f, dv_f)
    for lbl, a, b in zip(LABELS[1:], folded, plain, strict=True):
        assert rel_l2(a, b) < 5e-3, f"{lbl}: rel_l2 {rel_l2(a, b):.3e}"


# ---------------------------------------------------------------- 7. p_byte


def test_p_byte_dv_matches_byte_model(log_metrics):
    """``p_byte=True``: dv uses the e4m3 byte estimate of ``2^(s2 - lse2)`` per 32 kept
    tokens (no rowmax: bytes relative to lse2) in ``P^T dO``; dq, dk are untouched."""
    from nunchux.attnbwd.mxfp8_reference import byte_exp2

    seq = 1024
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    kept = _kept("gate50", q, k, v, seq)
    out, lse = _forward(q, k, v, kept, 2)
    exact = _kernel()(q, k, v, out, dout, lse, kept, scale=SCALE, order=2)
    byte = _kernel()(q, k, v, out, dout, lse, kept, scale=SCALE, order=2, p_byte=True)
    assert torch.equal(byte[0], exact[0]) and torch.equal(byte[1], exact[1]), (
        "dq/dk must not depend on p_byte"
    )
    with torch.no_grad():
        s2 = torch.einsum("bihd,bjhd->bhij", q.float(), k.float()) * (SCALE * LOG2E)
        u = (s2 - (lse * LOG2E)[..., None]).masked_fill(
            ~ref.kept_token_mask(kept, seq, H), float("-inf")
        )
        pt = byte_exp2(u, axis=-1)  # [B,H,S,S] fp32, 0 outside the kept tokens
        dob = dout.transpose(1, 2)
        p32 = _parts(q.float(), k.float(), v.float(), dout, kept, 2, out, lse)
        p16 = _parts(q, k, v, dout, kept, 2, out, lse)
        truth = (pt.transpose(-1, -2) @ dob.float()).transpose(1, 2) + p32["dv_scatter"]
        floor = (pt.to(q.dtype).transpose(-1, -2) @ dob).transpose(1, 2).float()
        floor = floor + p16["dv_scatter"].float()
        truth_exact = p32["dv_exact"] + p32["dv_scatter"]
    dv = byte[2].float()
    ke, fe = maxabs(dv, truth), maxabs(floor, truth)
    ratio = ke / fe if fe > 0 else float("inf")
    log_metrics(f"p_byte dv kernel={ke:.3e} floor={fe:.3e} ratio={ratio:.2f}", dv, truth)
    log_metrics("p_byte dv vs exact-P dv (the byte effect)", dv, truth_exact)
    assert ratio <= 3.0, f"dv: kernel err {ke:.3e} vs floor {fe:.3e} (ratio {ratio:.2f})"
    assert ke < maxabs(dv, truth_exact), "p_byte had no visible effect on dv"


# -------------------------------------------- 8. opcheck, compile, timing


def _op_args(q, k, v, out, dout, lse, kept) -> tuple:
    """Positional arguments of ``nunchux_attnbwd::pisa_triton_bwd`` in schema order: the
    seven operands, the chunk statistics ``(kc, vbar [B,H,N,D] bf16, h [B*H,D,D] fp32)``,
    ``rowmax``, ``delta``, then the scalars."""
    kc, vbar, h, _lens = ref.chunk_stats(k.float(), v.float())
    kc, vbar = kc.to(q.dtype).contiguous(), vbar.to(q.dtype).contiguous()
    h = h.reshape(B * H, D, D).contiguous()
    scalars = (SCALE, 2, False, False, -0.35, "triton", 64, 128, 32, 8, 2)
    return (q, k, v, out, dout, lse, kept, kc, vbar, h, None, None, *scalars)


def test_opcheck_custom_op():
    _kernel()
    op = torch.ops.nunchux_attnbwd.pisa_triton_bwd
    q, k, v, dout = make_qkv(B, 512, H, D, device="cuda")
    kept = _kept("ns2", q, k, v, 512)
    out, lse = _forward(q, k, v, kept, 2)
    torch.library.opcheck(
        op,
        _op_args(q, k, v, out, dout, lse, kept),
        test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_dynamic"),
    )


def test_compile_smoke():
    kernel = _kernel()
    q, k, v, dout = make_qkv(B, 1024, H, D, device="cuda")
    kept = _kept("gate50", q, k, v, 1024)
    out, lse = _forward(q, k, v, kept, 2)

    def fn(a, b, c, o, do, ls):
        return kernel(a, b, c, o, do, ls, kept, scale=SCALE, order=2)

    eager = fn(q, k, v, out, dout, lse)
    compiled = torch.compile(fn, fullgraph=False)(q, k, v, out, dout, lse)
    for lbl, a, b in zip(LABELS[1:], compiled, eager, strict=True):
        assert torch.isfinite(a).all(), lbl
        assert rel_l2(a, b) < 1e-3, f"{lbl}: compiled rel_l2 {rel_l2(a, b):.3e}"


@pytest.mark.slow
@pytest.mark.parametrize("density", [0.25, 0.5])
def test_timing_smoke(density):
    """SMOKE-grade on a shared GPU: ms of the PiSA kernel at S=4096, H=8 against the dense
    Triton backward and dense x density. Logged, no assertion."""
    from nunchux.attnbwd.backends.triton_kernels import triton_core_backward

    seq, heads = 4096, 8
    q, k, v, dout = make_qkv(1, seq, heads, D, device="cuda")
    kept = gate_kept(q, k, v, SCALE, density)
    outs, lses = [], []
    with torch.no_grad():  # one head at a time bounds the [S, S] fp32 temporaries
        for h in range(heads):
            sl = slice(h, h + 1)
            o, ls = ref.pisa_forward(
                q[:, :, sl].float(), k[:, :, sl].float(), v[:, :, sl].float(), kept[sl], SCALE, 2
            )
            outs.append(o.to(q.dtype))
            lses.append(ls)
    out, lse = torch.cat(outs, 2).contiguous(), torch.cat(lses, 1).contiguous()
    q_hat = (q.float() * SCALE * LOG2E).to(q.dtype)
    kernel = _kernel()
    pisa_ms = _time_ms(lambda: kernel(q, k, v, out, dout, lse, kept, scale=SCALE, order=2))
    dense_ms = _time_ms(lambda: triton_core_backward(q_hat, k, v, out, dout, lse))
    log.info(
        "SMOKE timing S=%d H=%d density=%.2f NS=%d: pisa_triton %.3f ms | dense triton "
        "%.3f ms | dense x density %.3f ms | pisa / (dense x density) %.2f",
        seq,
        heads,
        density,
        kept.shape[-1],
        pisa_ms,
        dense_ms,
        dense_ms * density,
        pisa_ms / (dense_ms * density),
    )


# ----------------------------------------------------------- 9. sharp regimes


@pytest.mark.parametrize("regime", list(REGIMES))
def test_sharp_regime_vs_reference(regime, log_metrics):
    """Attention sharpness from flat to extreme (``make_qkv_sharp``: QK-norm-like gains on 8
    channels of q and k), gate50 keep set, order 2. The regime number is the logit-spread
    multiplier: the nominal target is the flat case's measured spread times it (0.25 ->
    1.5, 12, 36), the per-channel gain is derived from it (``channel_gain``: both sides
    carry the gain, so the sharpened channels' logit variance grows as gain**4), and the
    measured spread must sit within [0.5x, 2x] of the nominal. flat/typical/sharp: the
    floor rule (2, 3, 3, 3); extreme: every output finite, the ratios logged."""
    seq, mult = 2091, REGIMES[regime]
    gain = channel_gain(mult, D)
    q, k, v, dout = make_qkv_sharp(B, seq, H, D, gain=gain, device="cuda")
    flat_q, flat_k, _, _ = make_qkv_sharp(B, seq, H, D, gain=1.0, device="cuda")
    nominal = logit_spread_std(flat_q, flat_k, SCALE) * mult
    spread = logit_spread_std(q, k, SCALE)
    log.info(
        "regime=%s gain=%.3f logit spread std %.3f (nominal %.3f)", regime, gain, spread, nominal
    )
    assert 0.5 * nominal <= spread <= 2.0 * nominal, (
        f"spread {spread:.3f} vs nominal {nominal:.3f}"
    )

    kept = _kept("gate50", q, k, v, seq)
    truth, floor = _truth_and_floor(q, k, v, dout, kept, 2)
    kernel = _run(q, k, v, dout, kept, 2)
    for lbl, t in zip(LABELS, kernel, strict=True):
        assert torch.isfinite(t).all(), f"{lbl} has non-finite entries"
    limits = (math.inf,) * 4 if regime == "extreme" else (2.0, 3.0, 3.0, 3.0)
    rows = floor_check(kernel, truth, floor, limits=limits)
    for lbl, err, fl, ratio in rows:
        log_metrics(
            f"pisa_triton regime={regime} {lbl} kernel={err:.3e} floor={fl:.3e} ratio={ratio:.2f}",
            kernel[LABELS.index(lbl)],
            truth[LABELS.index(lbl)],
        )


# ----------------------------------------------------------- backend surface


def test_backend_matches_function():
    seq = 2091
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    kept = _kept("gate50", q, k, v, seq)
    out, lse = _forward(q, k, v, kept, 2)
    want = _kernel()(q, k, v, out, dout, lse, kept, scale=SCALE, order=2)
    got = attention_backward(q, k, v, out, dout, lse, backend="pisa_triton", kept=kept, order=2)
    for lbl, a, b in zip(LABELS[1:], got, want, strict=True):
        assert torch.equal(a, b), f"{lbl} differs from the function call by {maxabs(a, b):.3e}"


def test_backend_needs_kept():
    _kernel()
    q, k, v, dout = make_qkv(B, 1024, H, D, device="cuda")
    out, lse = torch.zeros_like(q), torch.zeros(B, H, 1024, device="cuda")
    with pytest.raises(ValueError, match="kept"):
        attention_backward(q, k, v, out, dout, lse, backend="pisa_triton")


def test_listed_but_never_auto_selected():
    _kernel()
    q, k, v, _ = make_qkv(B, 1024, H, D, device="cuda")
    for kw in ({}, {"deterministic": True}):
        text = explain(q, k, v, **kw)
        chosen = next(line for line in text.splitlines() if line.startswith("->"))
        assert "pisa_triton" not in chosen, text
        assert any(line.split()[:2] == ["pisa_triton", "ok"] for line in text.splitlines()), text
    text = explain(q, k, v, backend="pisa_triton")
    chosen = next(line for line in text.splitlines() if line.startswith("->"))
    assert chosen.split()[1] == "pisa_triton", text


@requires_pisa
@requires_sm(100, 110)
def test_coupled_pisa_backend_untouched(log_metrics):
    """``attention(backend="pisa")`` (omni gate, FA4 exact half) still sits at the floor, and
    the Triton kernel on that forward's ``(out, lse)`` agrees with it."""
    from nunchux.attnbwd import attention
    from nunchux.attnbwd.backends.pisa import pisa_select
    from nunchux.attnbwd.registry import get_backend
    from nunchux.attnbwd.spec import AttnSpec

    seq = 2091
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    kept = pisa_select(q, k, v, SCALE, 0.5)
    truth, floor = _truth_and_floor(q, k, v, dout, kept, 2)
    fa4 = grads_of(
        lambda a, b, c: attention(a, b, c, backend="pisa", kept=kept, order=2), q, k, v, dout
    )
    floor_check(fa4, truth, floor)
    spec = AttnSpec.from_tensors(q, k, v, extras={"kept": kept, "order": 2})
    out, lse = get_backend("pisa", "fwd").forward(spec, q, k, v, kept=kept, order=2)
    tri = _kernel()(q, k, v, out, dout, lse, kept, scale=SCALE, order=2)
    for lbl, a, b in zip(LABELS[1:], tri, fa4[1:], strict=True):
        m = log_metrics(f"pisa_triton vs pisa(fa4) {lbl}", a, b)
        assert m["rrmse"] < 2e-2, lbl
