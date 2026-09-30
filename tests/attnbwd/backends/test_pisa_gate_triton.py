"""Fused Triton PiSA gate: bitwise parity with omni's ``pooled_scores`` + ``select_kept``,
the selection law on the kernel's own scores, the transposed index vs torch, determinism
and SMOKE timing against omni's two-stage gate."""

from __future__ import annotations

import logging
import math
import statistics

import pytest
import torch

from tests._inputs import make_qkv
from tests.conftest import requires_pisa, requires_sm, requires_triton

log = logging.getLogger("attnbwd.tests")
pytestmark = [pytest.mark.gpu, requires_sm(90, 130)]
B, H, D = 1, 2, 128
SEQS = [2091, 4224]


def _gate():
    return pytest.importorskip("nunchux.attnbwd.backends.pisa_gate_triton")


def _omni():
    kernels = pytest.importorskip("nunchux.omni.engine.substrate.attention.backends.pisa.kernels")
    gate = pytest.importorskip("nunchux.omni.engine.substrate.attention.backends.pisa.gate")
    kernels.install_tma_allocator()
    return kernels, gate


def _torch_chunk_stats(k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Omni-free stand-ins for ``fused_chunk_reduce_nhd``'s ``(kc, bias)``: chunk K-means in
    bf16 and a positive per-chunk bias (the gate only needs their shapes and dtypes)."""
    b, s, h, d = k.shape
    n = math.ceil(s / 128)
    kp = torch.nn.functional.pad(k.float(), (0, 0, 0, 0, 0, n * 128 - s))
    lens = torch.full((n,), 128.0, device=k.device)
    lens[-1] = s - (n - 1) * 128
    kc = kp.view(b, n, 128, h, d).sum(2).permute(0, 2, 1, 3) / lens.view(1, 1, n, 1)
    bias = kc.float().norm(dim=-1).reshape(b * h, n) * 37.0 + 0.5
    return kc.to(torch.bfloat16).contiguous(), bias.contiguous()


def _select_torch(score: torch.Tensor, ns: int) -> torch.Tensor:
    """Omni's ``select_kept_ids`` with no band: stable descending sort, first NS, ascending."""
    order = score.sort(dim=-1, descending=True, stable=True).indices
    return order[:, :, :ns].sort(dim=-1).values.to(torch.int32)


# ---------------------------------------------------------------- (a) parity with omni


@pytest.mark.pisa
@requires_pisa
@pytest.mark.parametrize("density", [0.25, 0.5])
@pytest.mark.parametrize("seq", SEQS)
def test_parity_with_omni(seq, density):
    """The fused gate reproduces omni's keep set (and its fp32 scores) bit for bit."""
    kernels, gate = _omni()
    mod = _gate()
    q, k, v, _ = make_qkv(B, seq, H, D, device="cuda")
    scale = 1.0 / math.sqrt(D)
    kc, _vc, _h, bias = kernels.fused_chunk_reduce_nhd(k, v)
    score = kernels.pooled_scores(q, kc, bias, scale)
    kept_omni = gate.select_kept(score, density)
    kept_triton, score_triton = mod.pisa_gate_triton(
        q, kc, bias, scale, density, return_scores=True
    )
    assert kept_triton.shape == kept_omni.shape and kept_triton.dtype == torch.int32
    assert torch.equal(score_triton, score), "pooled scores differ from omni's"
    assert torch.equal(kept_triton, kept_omni), "keep set differs from omni's"


# ------------------------------------------- (e) selection law on the kernel's own scores


@pytest.mark.triton
@requires_triton
@pytest.mark.parametrize("density", [0.25, 0.5, 1.0])
@pytest.mark.parametrize("seq", [300, *SEQS, 8192])
def test_selection_matches_stable_sort(seq, density):
    """Given the kernel's own scores, the keep set is torch's stable top-NS (ties by ascending
    id), ascending; and the scores are the fp32 pooled formula to rounding."""
    mod = _gate()
    q, k, _v, _ = make_qkv(B, seq, H, D, device="cuda")
    scale = 1.0 / math.sqrt(D)
    kc, bias = _torch_chunk_stats(k)
    n = kc.shape[2]
    ns = mod.keep_count(density, n)
    kept, score = mod.pisa_gate_triton(q, kc, bias, scale, density, return_scores=True)
    assert kept.shape == (B * H, math.ceil(seq / 256), ns)
    assert torch.equal(kept, _select_torch(score, ns))
    # the scores themselves, against an fp32 torch evaluation of the same formula
    tq = math.ceil(seq / 256)
    qp = torch.nn.functional.pad(q.float(), (0, 0, 0, 0, 0, tq * 256 - seq))
    lens = torch.full((tq,), 256.0, device=q.device)
    lens[-1] = seq - (tq - 1) * 256
    qp = qp.view(B, tq, 256, H, D).sum(2).permute(0, 2, 1, 3) / lens.view(1, 1, tq, 1)
    ref = (qp.reshape(B * H, tq, D) @ kc.float().reshape(B * H, n, D).transpose(-1, -2)) * scale
    ref = ref + torch.log(bias.view(B * H, 1, n) + 1e-5)
    assert torch.allclose(score, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.triton
@requires_triton
def test_tie_break_is_ascending_id():
    """Equal scores are kept by ascending chunk id (omni's stable-sort law): with a constant
    q every tile scores every chunk by bias alone, and a constant bias ties them all."""
    mod = _gate()
    seq = 2091
    q = torch.ones(B, seq, H, D, device="cuda", dtype=torch.bfloat16)
    n = math.ceil(seq / 128)
    kc = torch.zeros(B * H, n, D, device="cuda", dtype=torch.bfloat16)
    bias = torch.full((B * H, n), 2.0, device="cuda")
    kept = mod.pisa_gate_triton(q, kc, bias, 0.1, 0.5)
    ns = mod.keep_count(0.5, n)
    tq = math.ceil(seq / 256)
    want = torch.arange(ns, dtype=torch.int32, device="cuda").expand(B * H, tq, ns)
    assert torch.equal(kept, want)


# ------------------------------------------------------------ (b) transposed index


@pytest.mark.triton
@requires_triton
@pytest.mark.parametrize("seq, ns", [(2091, 4), (4224, 16), (8192, 33), (300, 1)])
def test_transpose_kept_matches_mask(seq, ns):
    """``transpose_kept`` is the column view of ``kept_to_block_mask``: per chunk the ascending
    tiles keeping it, ``-1`` past the count."""
    from nunchux.attnbwd.backends._pisa_reference import random_kept
    from nunchux.attnbwd.backends.pisa import kept_to_block_mask

    mod = _gate()
    n, tq = math.ceil(seq / 128), math.ceil(seq / 256)
    g = torch.Generator().manual_seed(seq * 31 + ns)
    kept = random_kept(B, H, seq, ns, generator=g).cuda()
    qt_cnt, qt_idx = mod.transpose_kept(kept, n)
    mask = kept_to_block_mask(kept, B, H, n).reshape(B * H, tq, n)  # [BH, Tq, N]
    assert qt_cnt.shape == (B * H, n) and qt_idx.shape == (B * H, n, tq)
    assert torch.equal(qt_cnt, mask.sum(1).to(torch.int32))
    tiles = torch.arange(tq, device="cuda", dtype=torch.int32)
    for bh in range(B * H):
        for j in range(n):
            want = tiles[mask[bh, :, j]]
            c = int(qt_cnt[bh, j])
            assert torch.equal(qt_idx[bh, j, :c], want)
            assert bool((qt_idx[bh, j, c:] == -1).all())


# -------------------------------------------------------------- (c) determinism


@pytest.mark.triton
@requires_triton
def test_deterministic():
    mod = _gate()
    q, k, _v, _ = make_qkv(B, 4224, H, D, device="cuda", seed=3)
    kc, bias = _torch_chunk_stats(k)
    n = kc.shape[2]
    first = mod.pisa_gate_triton(q, kc, bias, 1.0 / math.sqrt(D), 0.5)
    cnt0, idx0 = mod.transpose_kept(first, n)
    for _ in range(10):
        again = mod.pisa_gate_triton(q, kc, bias, 1.0 / math.sqrt(D), 0.5)
        assert torch.equal(again, first)
        cnt, idx = mod.transpose_kept(again, n)
        assert torch.equal(cnt, cnt0) and torch.equal(idx, idx0)


# ------------------------------------------------------------------ (d) timing


@pytest.mark.slow
@pytest.mark.pisa
@requires_pisa
def test_timing_vs_omni_smoke():
    """SMOKE-grade (shared GPU): the fused gate vs omni's ``pooled_scores + select_kept``."""
    kernels, gate = _omni()
    mod = _gate()
    seq, heads, density = 8192, 8, 0.5
    q, k, v, _ = make_qkv(1, seq, heads, D, device="cuda")
    scale = 1.0 / math.sqrt(D)
    kc, _vc, _h, bias = kernels.fused_chunk_reduce_nhd(k, v)

    def omni_gate():
        return gate.select_kept(kernels.pooled_scores(q, kc, bias, scale), density)

    def triton_gate():
        return mod.pisa_gate_triton(q, kc, bias, scale, density)

    def with_transpose():
        return mod.transpose_kept(triton_gate(), kc.shape[2])

    assert torch.equal(omni_gate(), triton_gate())

    def timed(fn, iters=50):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        ms = []
        for _ in range(iters):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            ms.append(s.elapsed_time(e))
        return statistics.median(ms)

    def device_us(fn, iters=20):
        from torch.profiler import ProfilerActivity, profile

        fn()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(iters):
                fn()
            torch.cuda.synchronize()
        return sum(e.device_time for e in prof.events() if e.device_type.name == "CUDA") / iters

    t_omni, t_tri, t_tri_t = timed(omni_gate), timed(triton_gate), timed(with_transpose)
    d_omni, d_tri, d_tri_t = (
        device_us(omni_gate),
        device_us(triton_gate),
        device_us(with_transpose),
    )
    log.info(
        "gate S=%d H=%d density=%.2f wall (median): omni pooled_scores+select_kept %.1f us, "
        "triton fused gate %.1f us (%.2fx), + transpose_kept %.1f us",
        seq,
        heads,
        density,
        t_omni * 1e3,
        t_tri * 1e3,
        t_omni / t_tri,
        t_tri_t * 1e3,
    )
    log.info(
        "gate S=%d H=%d density=%.2f device (profiler): omni %.1f us, triton fused gate %.1f us "
        "(%.2fx), + transpose_kept %.1f us",
        seq,
        heads,
        density,
        d_omni,
        d_tri,
        d_omni / d_tri,
        d_tri_t,
    )
