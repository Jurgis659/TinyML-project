# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""tcgen05 PiSA backward (``backends/pisa_cuda.py``, ``kernels/tcgen05/pisa_bwd.cu``): parity at
the bf16 floor with the fp32 reference of the same function and keep set; agreement with the
Triton kernels it mirrors; determinism; a dead chunk gets its scatter term alone; padded,
duplicated and unsorted keep sets change nothing; the folded mode and an explicit row term;
tiny, unaligned and long sequences; sharp-attention regimes; the backend-level surface and the
coupled ``engine="cuda"``; SMOKE-grade timing."""

from __future__ import annotations

import logging
import math

import pytest
import torch

from nunchux.attnbwd import attention_backward, explain
from nunchux.attnbwd.backends import _pisa_reference as ref
from nunchux.attnbwd.backends import pisa_cuda
from nunchux.attnbwd.utils import LOG2E
from tests._helpers import floor_check, grads_of, maxabs, rel_l2
from tests._inputs import REGIMES, channel_gain, make_qkv, make_qkv_sharp
from tests._pisa_gate import gate_kept
from tests.conftest import HAS_CUDA, requires_pisa, requires_sm

_LIB_ERROR = pisa_cuda.library_error() if HAS_CUDA else "no CUDA device"
pytestmark = [
    pytest.mark.gpu,
    requires_sm(100, 110),
    pytest.mark.skipif(
        _LIB_ERROR is not None, reason=f"needs the tcgen05 PiSA library: {_LIB_ERROR}"
    ),
]
log = logging.getLogger("attnbwd.tests")
LABELS = ("out", "dq", "dk", "dv")
B, H, D = 1, 2, 128
SCALE = 1.0 / math.sqrt(D)
KEEPS = ["ns2", "ns6", "gate25", "gate50"]


# ------------------------------------------------------------------ helpers


def _kept(kind: str, q, k, v, seq: int, seed: int = 11, batch: int = B, heads: int = H):
    """``nsK``: ``random_kept`` with K chunks per tile; ``gateP``: the torch gate at P%."""
    if kind.startswith("ns"):
        g = torch.Generator().manual_seed(seed)
        return ref.random_kept(batch, heads, seq, int(kind[2:]), generator=g).to(q.device)
    return gate_kept(q, k, v, SCALE, int(kind.removeprefix("gate")) / 100)


def _forward(q, k, v, kept, order: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(out bf16, lse fp32)`` of the fp32 reference forward with this keep set."""
    with torch.no_grad():
        out, lse = ref.pisa_forward(q.float(), k.float(), v.float(), kept, SCALE, order)
    return out.to(q.dtype).contiguous(), lse.contiguous()


def _run(q, k, v, dout, kept, order: int, **kw) -> tuple[torch.Tensor, ...]:
    """``(out, dq, dk, dv)`` fp32 with the kernel's gradients; ``out`` is the reference's."""
    out, lse = _forward(q, k, v, kept, order)
    dq, dk, dv = pisa_cuda.pisa_cuda_backward(
        q, k, v, out, dout, lse, kept, scale=SCALE, order=order, **kw
    )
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


def _triton():
    """The Triton engine and its chunk statistics; their absence skips the test."""
    mod = pytest.importorskip("nunchux.attnbwd.backends.pisa_triton")
    return mod.pisa_triton_backward, mod._stats_from_kv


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
            f"pisa_cuda S={seq} order={order} keep={keep} {lbl} "
            f"kernel={err:.3e} floor={fl:.3e} ratio={ratio:.2f}",
            kernel[LABELS.index(lbl)],
            truth[LABELS.index(lbl)],
        )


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
            f"pisa_cuda all-virtual S={seq} order={order} {lbl} "
            f"kernel={err:.3e} floor={fl:.3e} ratio={ratio:.2f}",
            kernel[LABELS.index(lbl)],
            truth[LABELS.index(lbl)],
        )


def test_batch_and_heads(log_metrics):
    """B = 3, H = 5, an unaligned length: the (batch, head) indexing of every kernel."""
    batch, heads, seq = 3, 5, 900
    q, k, v, dout = make_qkv(batch, seq, heads, D, device="cuda")
    kept = _kept("ns3", q, k, v, seq, batch=batch, heads=heads)
    truth, floor = _truth_and_floor(q, k, v, dout, kept, 2)
    kernel = _run(q, k, v, dout, kept, 2)
    for lbl, err, fl, ratio in floor_check(kernel, truth, floor):
        log_metrics(
            f"pisa_cuda B=3 H=5 {lbl} kernel={err:.3e} floor={fl:.3e} ratio={ratio:.2f}",
            kernel[LABELS.index(lbl)],
            truth[LABELS.index(lbl)],
        )


# --------------------------------------------------- 2. the Triton engine it mirrors


@pytest.mark.parametrize("seq", [1024, 2091, 4224])
@pytest.mark.parametrize("keep", ["ns2", "gate50", "all"])
def test_matches_triton_engine(seq, keep, log_metrics):
    """Same inputs, same chunk statistics: the two engines differ by fp32 reduction order
    only (well under the bf16 floor), and with every chunk kept ``dv`` is bit-identical."""
    triton_backward, stats_from_kv = _triton()
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    if keep == "all":
        n, tq = math.ceil(seq / ref.CHUNK), math.ceil(seq / ref.TILE)
        kept = torch.arange(n, dtype=torch.int32, device=q.device).expand(B * H, tq, n)
        kept = kept.contiguous()
    else:
        kept = _kept(keep, q, k, v, seq)
    out, lse = _forward(q, k, v, kept, 2)
    stats = stats_from_kv(k, v)
    tri = triton_backward(q, k, v, out, dout, lse, kept, scale=SCALE, order=2, chunk_stats=stats)
    cud = pisa_cuda.pisa_cuda_backward(
        q, k, v, out, dout, lse, kept, scale=SCALE, order=2, chunk_stats=stats
    )
    for lbl, a, b in zip(LABELS[1:], cud, tri, strict=True):
        m = log_metrics(f"pisa_cuda vs pisa_triton S={seq} keep={keep} {lbl}", a, b)
        assert m["rrmse"] < 1e-3, f"{lbl}: rRMSE {m['rrmse']:.3e}"
    if keep == "all":
        assert torch.equal(cud[2], tri[2]), f"dv differs by {maxabs(cud[2], tri[2]):.3e}"


# ------------------------------------------------------------ 3. determinism


def test_deterministic():
    q, k, v, dout = make_qkv(B, 2091, H, D, device="cuda")
    kept = _kept("gate50", q, k, v, 2091)
    out, lse = _forward(q, k, v, kept, 2)
    a = pisa_cuda.pisa_cuda_backward(q, k, v, out, dout, lse, kept, scale=SCALE, order=2)
    b = pisa_cuda.pisa_cuda_backward(q, k, v, out, dout, lse, kept, scale=SCALE, order=2)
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
    _dq, dk, dv = pisa_cuda.pisa_cuda_backward(
        q, k, v, out, dout, lse, kept, scale=SCALE, order=order
    )

    def parts(a, b, c):
        with torch.no_grad():
            return ref.pisa_backward(
                a,
                b,
                c,
                dout.to(a.dtype),
                kept,
                SCALE,
                order,
                out.to(a.dtype),
                lse,
                return_parts=True,
            )[3]

    p32, p16 = parts(q.float(), k.float(), v.float()), parts(q, k, v)
    rows = slice(dead * ref.CHUNK, (dead + 1) * ref.CHUNK)
    assert float(p32["dk_exact"][:, rows].abs().max()) == 0.0  # the chunk really is dead
    for name, got in (("dk_scatter", dk), ("dv_scatter", dv)):
        truth, floor = p32[name][:, rows], p16[name][:, rows].float()
        ke, fe = maxabs(got[:, rows], truth), maxabs(floor, truth)
        ratio = ke / fe if fe > 0 else (0.0 if ke == 0 else float("inf"))
        log_metrics(
            f"pisa_cuda dead chunk order={order} {name} kernel={ke:.3e} floor={fe:.3e} "
            f"ratio={ratio:.2f}",
            got[:, rows],
            truth,
        )
        assert ratio <= 3.0, f"{name}: kernel err {ke:.3e} vs floor {fe:.3e} (ratio {ratio:.2f})"


# ------------------------------------------------- 5. invalid / duplicate ids


def test_padding_duplicates_and_order_change_nothing():
    """Entries outside ``[0, N)``, duplicates and the order of a keep row contribute
    exactly nothing (the kernels walk a tile's chunks in ascending order)."""
    seq = 2091
    n = math.ceil(seq / ref.CHUNK)
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    kept = _kept("ns3", q, k, v, seq)
    out, lse = _forward(q, k, v, kept, 2)
    base = pisa_cuda.pisa_cuda_backward(q, k, v, out, dout, lse, kept, scale=SCALE, order=2)
    neg, big = torch.full_like(kept[..., :1], -1), torch.full_like(kept[..., :1], n)
    variants = {
        "-1 after": torch.cat([kept, neg], -1),
        "N twice after": torch.cat([kept, big, big], -1),
        "-1 before": torch.cat([neg, kept], -1),
        "last id repeated": torch.cat([kept, kept[..., -1:]], -1),
        "every id twice": kept.repeat_interleave(2, dim=-1),
        "-1 before and after": torch.cat([neg, kept, neg], -1),
        "descending": kept.flip(-1),
    }
    for name, kp in variants.items():
        got = pisa_cuda.pisa_cuda_backward(
            q, k, v, out, dout, lse, kp.contiguous(), scale=SCALE, order=2
        )
        for lbl, a, b in zip(LABELS[1:], got, base, strict=True):
            assert torch.equal(a, b), f"{name}: {lbl} changed by {maxabs(a, b):.3e}"


# ----------------------------------------------- 6. folded mode, explicit row term


def test_folded_matches_plain():
    """``folded=True`` on ``q_hat = bf16(q * scale * log2e)`` returns the gradient w.r.t.
    ``q_hat``; folded back it matches the plain call within the bf16 rounding of ``q_hat``."""
    seq = 2091
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    kept = _kept("gate50", q, k, v, seq)
    out, lse = _forward(q, k, v, kept, 2)
    plain = pisa_cuda.pisa_cuda_backward(q, k, v, out, dout, lse, kept, scale=SCALE, order=2)
    fold = SCALE * LOG2E
    q_hat = (q.float() * fold).to(q.dtype)
    dq_f, dk_f, dv_f = pisa_cuda.pisa_cuda_backward(
        q_hat, k, v, out, dout, lse, kept, scale=SCALE, order=2, folded=True
    )
    folded = (dq_f.float() * fold, dk_f, dv_f)
    for lbl, a, b in zip(LABELS[1:], folded, plain, strict=True):
        assert rel_l2(a, b) < 5e-3, f"{lbl}: rel_l2 {rel_l2(a, b):.3e}"


def test_explicit_delta_matches_computed():
    """A row term passed in (``dO . O`` in fp32) reproduces the kernel's own within fp32
    reduction order."""
    seq = 2091
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    kept = _kept("ns6", q, k, v, seq)
    out, lse = _forward(q, k, v, kept, 2)
    base = pisa_cuda.pisa_cuda_backward(q, k, v, out, dout, lse, kept, scale=SCALE, order=2)
    delta = (dout.float() * out.float()).sum(-1).transpose(1, 2).reshape(B * H, seq)
    got = pisa_cuda.pisa_cuda_backward(
        q, k, v, out, dout, lse, kept, scale=SCALE, order=2, delta=delta
    )
    for lbl, a, b in zip(LABELS[1:], got, base, strict=True):
        assert rel_l2(a, b) < 1e-3, f"{lbl}: rel_l2 {rel_l2(a, b):.3e}"


def test_v_sum_matches_explicit_mean():
    """``v_sum=True`` with the chunk SUM of v (omni's ``vc``, bf16) is the call with
    ``bf16(fp32(vc) / L)`` bit for bit: the launch does the division the caller would."""
    seq = 2091
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    kept = _kept("gate50", q, k, v, seq)
    out, lse = _forward(q, k, v, kept, 2)
    kc, vbar, h, lens = ref.chunk_stats(k.float(), v.float())
    vc = (vbar * lens.view(1, 1, -1, 1)).to(torch.bfloat16)  # a bf16 chunk sum, as omni stores it
    mean = (vc.float() / lens.view(1, 1, -1, 1)).to(torch.bfloat16)
    kw = {"scale": SCALE, "order": 2}
    want = pisa_cuda.pisa_cuda_backward(
        q, k, v, out, dout, lse, kept, chunk_stats=(kc, mean, h), **kw
    )
    got = pisa_cuda.pisa_cuda_backward(
        q, k, v, out, dout, lse, kept, chunk_stats=(kc, vc, h), v_sum=True, **kw
    )
    for lbl, a, b in zip(LABELS[1:], got, want, strict=True):
        assert torch.equal(a, b), f"{lbl} differs by {maxabs(a, b):.3e}"


# ----------------------------------------------------- 7. sizes and geometry


@pytest.mark.parametrize("seq", [64, 128, 129, 256, 257, 513, 777])
@pytest.mark.parametrize("order", [1, 2])
def test_tiny_and_unaligned_lengths(seq, order, log_metrics):
    """One partial tile, one or two programs, lengths off every block boundary: finite,
    at the floor, deterministic (the pipeline's one-, two- and three-item start-up paths)."""
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    kept = _kept("ns1", q, k, v, seq)
    truth, floor = _truth_and_floor(q, k, v, dout, kept, order)
    kernel = _run(q, k, v, dout, kept, order)
    again = _run(q, k, v, dout, kept, order)
    for lbl, a, b in zip(LABELS[1:], kernel[1:], again[1:], strict=True):
        assert torch.isfinite(a).all(), f"{lbl} has non-finite entries"
        assert torch.equal(a, b), f"{lbl} is not deterministic"
    for lbl, err, fl, ratio in floor_check(kernel, truth, floor):
        log_metrics(
            f"pisa_cuda S={seq} order={order} {lbl} kernel={err:.3e} floor={fl:.3e} "
            f"ratio={ratio:.2f}",
            kernel[LABELS.index(lbl)],
            truth[LABELS.index(lbl)],
        )


@pytest.mark.parametrize(("seq", "ns"), [(16384, 6), (16500, 6), (20000, 40)])
def test_long_sequence_matches_triton(seq, ns, log_metrics):
    """More than 128 chunks: several virtual-token blocks per query tile and several chunk
    blocks in the virtual dK/dV, which then has a kernel of its own; 16384 rows are exactly
    128 chunks, the longest the dq programs still form it for. No ``[S, S]`` reference at
    this size, so the forward state is synthetic (a random ``out``, a flat ``lse``) and the
    Triton engine is the yardstick."""
    triton_backward, stats_from_kv = _triton()
    q, k, v, dout = make_qkv(1, seq, H, D, device="cuda")
    out = make_qkv(1, seq, H, D, device="cuda", seed=9)[0]
    lse = torch.full((1, H, seq), math.log(seq), device="cuda")
    kept = _kept(f"ns{ns}", q, k, v, seq, batch=1)
    stats = stats_from_kv(k, v)
    tri = triton_backward(q, k, v, out, dout, lse, kept, scale=SCALE, order=2, chunk_stats=stats)
    cud = pisa_cuda.pisa_cuda_backward(
        q, k, v, out, dout, lse, kept, scale=SCALE, order=2, chunk_stats=stats
    )
    for lbl, a, b in zip(LABELS[1:], cud, tri, strict=True):
        assert torch.isfinite(a.float()).all(), f"{lbl} has non-finite entries"
        m = log_metrics(f"pisa_cuda vs pisa_triton S={seq} NS={ns} {lbl}", a, b)
        assert m["rrmse"] < 2e-3, f"{lbl}: rRMSE {m['rrmse']:.3e}"


# ----------------------------------------------------------- 8. sharp regimes


@pytest.mark.parametrize("regime", list(REGIMES))
def test_sharp_regime_vs_reference(regime, log_metrics):
    """Attention sharpness from flat to extreme (``make_qkv_sharp``), gate50 keep set, order
    2. flat/typical/sharp: the floor rule (2, 3, 3, 3); extreme: every output finite, the
    ratios logged."""
    seq = 2091
    q, k, v, dout = make_qkv_sharp(
        B, seq, H, D, gain=channel_gain(REGIMES[regime], D), device="cuda"
    )
    kept = _kept("gate50", q, k, v, seq)
    truth, floor = _truth_and_floor(q, k, v, dout, kept, 2)
    kernel = _run(q, k, v, dout, kept, 2)
    for lbl, t in zip(LABELS, kernel, strict=True):
        assert torch.isfinite(t).all(), f"{lbl} has non-finite entries"
    limits = (math.inf,) * 4 if regime == "extreme" else (2.0, 3.0, 3.0, 3.0)
    for lbl, err, fl, ratio in floor_check(kernel, truth, floor, limits=limits):
        log_metrics(
            f"pisa_cuda regime={regime} {lbl} kernel={err:.3e} floor={fl:.3e} ratio={ratio:.2f}",
            kernel[LABELS.index(lbl)],
            truth[LABELS.index(lbl)],
        )


# ----------------------------------------------------------- backend surface


def test_backend_matches_function():
    seq = 2091
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    kept = _kept("gate50", q, k, v, seq)
    out, lse = _forward(q, k, v, kept, 2)
    want = pisa_cuda.pisa_cuda_backward(q, k, v, out, dout, lse, kept, scale=SCALE, order=2)
    got = attention_backward(q, k, v, out, dout, lse, backend="pisa_cuda", kept=kept, order=2)
    for lbl, a, b in zip(LABELS[1:], got, want, strict=True):
        assert torch.equal(a, b), f"{lbl} differs from the function call by {maxabs(a, b):.3e}"


def test_backend_needs_kept():
    q, k, v, dout = make_qkv(B, 1024, H, D, device="cuda")
    out, lse = torch.zeros_like(q), torch.zeros(B, H, 1024, device="cuda")
    with pytest.raises(ValueError, match="kept"):
        attention_backward(q, k, v, out, dout, lse, backend="pisa_cuda")


def test_rejects_what_it_cannot_run():
    q, k, v, dout = make_qkv(B, 1024, H, D, device="cuda")
    out, lse = torch.zeros_like(q), torch.zeros(B, H, 1024, device="cuda")
    kept = _kept("ns2", q, k, v, 1024)
    run = pisa_cuda.pisa_cuda_backward
    with pytest.raises(ValueError, match="head_dim"):
        run(*(t[..., :64] for t in (q, k, v, out, dout)), lse, kept, scale=SCALE)
    with pytest.raises(ValueError, match="bf16"):
        run(*(t.float() for t in (q, k, v, out, dout)), lse, kept, scale=SCALE)
    with pytest.raises(ValueError, match="kept"):
        run(q, k, v, out, dout, lse, kept[:, :-1], scale=SCALE)
    with pytest.raises(ValueError, match="lse"):
        run(q, k, v, out, dout, lse[..., :-1], kept, scale=SCALE)


def test_listed_but_never_auto_selected():
    q, k, v, _ = make_qkv(B, 1024, H, D, device="cuda")
    for kw in ({}, {"deterministic": True}):
        text = explain(q, k, v, **kw)
        chosen = next(line for line in text.splitlines() if line.startswith("->"))
        assert "pisa_cuda" not in chosen, text
        assert any(line.split()[:2] == ["pisa_cuda", "ok"] for line in text.splitlines()), text
    text = explain(q, k, v, backend="pisa_cuda")
    chosen = next(line for line in text.splitlines() if line.startswith("->"))
    assert chosen.split()[1] == "pisa_cuda", text


@requires_pisa
def test_coupled_engine_cuda_matches_triton(log_metrics):
    """``attention(backend="pisa", engine="cuda")`` on omni's production forward: the same
    gradients as ``engine="triton"`` (same keep set and chunk statistics) and at the floor
    against the fp32 reference of the same function."""
    from nunchux.attnbwd import attention
    from nunchux.attnbwd.backends.pisa import pisa_select

    seq = 2091
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    kept = pisa_select(q, k, v, SCALE, 0.5)
    truth, floor = _truth_and_floor(q, k, v, dout, kept, 2)

    def run(engine):
        return grads_of(
            lambda a, b, c: attention(a, b, c, backend="pisa", kept=kept, order=2, engine=engine),
            q,
            k,
            v,
            dout,
        )

    cud, tri = run("cuda"), run("triton")
    floor_check(cud, truth, floor)
    for lbl, a, b in zip(LABELS[1:], cud[1:], tri[1:], strict=True):
        m = log_metrics(f"pisa(engine=cuda) vs pisa(engine=triton) {lbl}", a, b)
        assert m["rrmse"] < 1e-3, lbl


# ------------------------------------------------------------------ timing


@pytest.mark.slow
@pytest.mark.parametrize(
    ("seq", "heads", "density"), [(4096, 8, 0.25), (4096, 8, 0.5), (8192, 8, 0.25)]
)
def test_timing_smoke(seq, heads, density):
    """SMOKE-grade on a shared GPU: ms of the CUDA backward against the Triton kernels on
    the same inputs (synthetic forward state, chunk statistics given). Logged, no assertion."""
    triton_backward, stats_from_kv = _triton()
    q, k, v, dout = make_qkv(1, seq, heads, D, device="cuda")
    out = make_qkv(1, seq, heads, D, device="cuda", seed=9)[0]
    lse = torch.full((1, heads, seq), math.log(seq), device="cuda")
    ns = max(1, round(density * math.ceil(seq / ref.CHUNK)))
    kept = _kept(f"ns{ns}", q, k, v, seq, batch=1, heads=heads)
    stats = stats_from_kv(k, v)
    args, kw = (q, k, v, out, dout, lse, kept), {"scale": SCALE, "order": 2, "chunk_stats": stats}
    tri_ms = _time_ms(lambda: triton_backward(*args, **kw))
    cud_ms = _time_ms(lambda: pisa_cuda.pisa_cuda_backward(*args, **kw))
    log.info(
        "SMOKE timing S=%d H=%d density=%.2f NS=%d: pisa_cuda %.3f ms | pisa_triton %.3f ms | "
        "triton / cuda %.2fx",
        seq,
        heads,
        density,
        ns,
        cud_ms,
        tri_ms,
        tri_ms / cud_ms,
    )
