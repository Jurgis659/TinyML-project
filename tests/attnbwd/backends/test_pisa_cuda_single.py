# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Single-pass tcgen05 PiSA backward (``pisa_cuda_backward(..., single_pass=True)``).

The dK/dV programs evaluate P and dS once and also give every kept block pair its part of
``dq`` through an fp32 accumulator. So: parity at the bf16 floor with the fp32 reference;
``dk`` and ``dv`` bit-identical to the two-pass kernels and ``dq`` within a small fraction of
its rounding error of them; ``dq`` close between runs (its adds race) with ``dk`` / ``dv``
bit-reproducible; all-virtual, dead chunks, padded keep rows, the folded mode, an explicit row
term, omni's chunk sums; tiny, unaligned and long sequences; sharp regimes; the backend surface
and the coupled ``engine="cuda_single"``; SMOKE-grade timing against the two-pass kernels."""

from __future__ import annotations

import logging
import math

import pytest
import torch

from nunchux.attnbwd import attention_backward
from nunchux.attnbwd.backends import _pisa_reference as ref
from nunchux.attnbwd.backends import pisa_cuda
from nunchux.attnbwd.utils import LOG2E
from tests._helpers import floor_check, grads_of, rel_l2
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
DQ_CLOSE = 1e-3
"""Relative L2 allowed between two ``dq`` that differ by fp32 summation order alone: each sum is
rounded to bf16 afterwards, so a handful of elements move by one ulp (measured 1e-5 to 1e-4)."""


# ------------------------------------------------------------------ helpers


def _kept(kind: str, q, k, v, seq: int, seed: int = 11, batch: int = B, heads: int = H):
    """``nsK``: K random chunks per tile; ``gateP``: the torch gate at P%; ``all``; ``none``."""
    n, tq = math.ceil(seq / ref.CHUNK), math.ceil(seq / ref.TILE)
    if kind == "all":
        ids = torch.arange(n, dtype=torch.int32, device=q.device)
        return ids.expand(batch * heads, tq, n).contiguous()
    if kind == "none":
        return torch.full((batch * heads, tq, 1), -1, dtype=torch.int32, device=q.device)
    if kind.startswith("ns"):
        g = torch.Generator().manual_seed(seed)
        return ref.random_kept(batch, heads, seq, int(kind[2:]), generator=g).to(q.device)
    return gate_kept(q, k, v, SCALE, int(kind.removeprefix("gate")) / 100)


def _forward(q, k, v, kept, order: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(out bf16, lse fp32)`` of the fp32 reference forward with this keep set."""
    with torch.no_grad():
        out, lse = ref.pisa_forward(q.float(), k.float(), v.float(), kept, SCALE, order)
    return out.to(q.dtype).contiguous(), lse.contiguous()


def _both(q, k, v, dout, kept, order: int = 2, **kw):
    """``(two-pass, single-pass)`` gradients on the same forward state."""
    out, lse = _forward(q, k, v, kept, order)
    two = pisa_cuda.pisa_cuda_backward(
        q, k, v, out, dout, lse, kept, scale=SCALE, order=order, **kw
    )
    one = pisa_cuda.pisa_cuda_backward(
        q, k, v, out, dout, lse, kept, scale=SCALE, order=order, single_pass=True, **kw
    )
    return two, one


def _assert_same_function(two, one, what: str) -> float:
    """``dk`` / ``dv`` equal bit for bit, ``dq`` within ``DQ_CLOSE``; returns the dq distance."""
    assert torch.equal(one[1], two[1]), f"{what}: dk differs from the two-pass kernels"
    assert torch.equal(one[2], two[2]), f"{what}: dv differs from the two-pass kernels"
    dist = rel_l2(one[0].float(), two[0].float())
    assert dist < DQ_CLOSE, f"{what}: dq is {dist:.2e} from the two-pass kernels"
    return dist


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
@pytest.mark.parametrize("keep", [*KEEPS, "none", "all"])
def test_parity_with_reference(seq, order, keep, log_metrics):
    """Against fp32 autograd of ``pisa_forward`` with the SAME keep set, bf16 autograd of the
    same function as the floor (limits 2, 3, 3, 3); from every chunk virtual to every chunk
    kept."""
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    kept = _kept(keep, q, k, v, seq)
    truth, floor = _truth_and_floor(q, k, v, dout, kept, order)
    out, lse = _forward(q, k, v, kept, order)
    dq, dk, dv = pisa_cuda.pisa_cuda_backward(
        q, k, v, out, dout, lse, kept, scale=SCALE, order=order, single_pass=True
    )
    kernel = (out.float(), dq.float(), dk.float(), dv.float())
    for lbl, err, fl, ratio in floor_check(kernel, truth, floor):
        log_metrics(
            f"pisa_cuda single S={seq} order={order} keep={keep} {lbl} "
            f"kernel={err:.3e} floor={fl:.3e} ratio={ratio:.2f}",
            kernel[LABELS.index(lbl)],
            truth[LABELS.index(lbl)],
        )


# -------------------------------------------- 2. the two-pass kernels it replaces


@pytest.mark.parametrize("seq", [1024, 2091, 4224])
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("keep", [*KEEPS, "none", "all"])
def test_matches_two_pass(seq, order, keep):
    """Same P, same dS, same matmuls for ``dk`` and ``dv``: bit-identical. ``dq`` is the same
    sum in another fp32 order."""
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    kept = _kept(keep, q, k, v, seq)
    two, one = _both(q, k, v, dout, kept, order)
    dist = _assert_same_function(two, one, f"S={seq} order={order} keep={keep}")
    log.info("single vs two pass S=%d order=%d keep=%s: dq rel L2 %.2e", seq, order, keep, dist)


def test_batch_and_heads():
    """B = 3, H = 5 on an unaligned length: every (b, h) reads its own keep rows and adds to
    its own slice of the accumulator."""
    seq, batch, heads = 1500, 3, 5
    q, k, v, dout = make_qkv(batch, seq, heads, D, device="cuda")
    kept = _kept("ns3", q, k, v, seq, batch=batch, heads=heads)
    two, one = _both(q, k, v, dout, kept)
    _assert_same_function(two, one, "B=3 H=5")


# ------------------------------------------------------ 3. what is reproducible


def test_dk_dv_reproducible_dq_close():
    """Two runs: ``dk`` and ``dv`` never leave their program and are bit-identical; ``dq`` is
    added to the accumulator in whatever order the programs get there."""
    seq = 4224
    q, k, v, dout = make_qkv(B, seq, 4, D, device="cuda")
    kept = _kept("gate50", q, k, v, seq, heads=4)
    out, lse = _forward(q, k, v, kept, 2)
    runs = [
        pisa_cuda.pisa_cuda_backward(
            q, k, v, out, dout, lse, kept, scale=SCALE, order=2, single_pass=True
        )
        for _ in range(4)
    ]
    worst = 0.0
    for other in runs[1:]:
        assert torch.equal(other[1], runs[0][1])
        assert torch.equal(other[2], runs[0][2])
        worst = max(worst, rel_l2(other[0].float(), runs[0][0].float()))
    log.info("single pass, 4 runs: dq rel L2 between runs at most %.2e", worst)
    assert worst < DQ_CLOSE


# ------------------------------------------------- 4. dead chunks, odd keep rows


def test_dead_chunk_and_invalid_ids():
    """A chunk no tile keeps (its program has no item and only scatters), ids out of range,
    duplicates and a descending order: the same answers as the two-pass kernels, and the keep
    row's order and padding change nothing in ``dk`` / ``dv``."""
    seq = 2091
    n, tq = math.ceil(seq / ref.CHUNK), math.ceil(seq / ref.TILE)
    g = torch.Generator().manual_seed(5)
    scores = torch.rand(B * H, tq, n, generator=g)
    scores[..., n // 2] = -1.0  # never in the top 3
    base = scores.topk(3, dim=-1).indices.sort(dim=-1).values.to(torch.int32).cuda()
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    two, one = _both(q, k, v, dout, base)
    _assert_same_function(two, one, "dead chunk")

    pad = torch.full((B * H, tq, 2), -1, dtype=torch.int32, device="cuda")
    big = torch.full((B * H, tq, 1), n + 7, dtype=torch.int32, device="cuda")
    messy = torch.cat([base.flip(-1), pad, base[..., :1], big], dim=-1).contiguous()
    out, lse = _forward(q, k, v, base, 2)
    alt = pisa_cuda.pisa_cuda_backward(
        q, k, v, out, dout, lse, messy, scale=SCALE, order=2, single_pass=True
    )
    assert torch.equal(alt[1], one[1])
    assert torch.equal(alt[2], one[2])
    assert rel_l2(alt[0].float(), one[0].float()) < DQ_CLOSE


# ----------------------------------------------- 5. folded mode, explicit row term


def test_folded_matches_plain():
    """``q_hat = q * scale * log2(e)`` with the folded scalars: the same gradients up to the
    rounding of ``q_hat`` (the output scale is 1 / log2(e) there, which K4 applies)."""
    seq = 1024
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    kept = _kept("ns4", q, k, v, seq)
    out, lse = _forward(q, k, v, kept, 2)
    kw = {"scale": SCALE, "order": 2, "single_pass": True}
    plain = pisa_cuda.pisa_cuda_backward(q, k, v, out, dout, lse, kept, **kw)
    q_hat = (q.float() * (SCALE * LOG2E)).to(q.dtype)
    fold = pisa_cuda.pisa_cuda_backward(q_hat, k, v, out, dout, lse, kept, folded=True, **kw)
    dq = fold[0].float() * (SCALE * LOG2E)
    assert rel_l2(dq, plain[0].float()) < 5e-3
    assert rel_l2(fold[1].float(), plain[1].float()) < 5e-3
    assert rel_l2(fold[2].float(), plain[2].float()) < 5e-3


def test_explicit_delta_and_v_sum():
    """A caller's row term ``dO . O`` and omni's chunk SUM of v (``v_sum``): both reach the
    single-pass kernels the way they reach the two-pass ones."""
    seq = 2091
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    kept = _kept("gate50", q, k, v, seq)
    out, lse = _forward(q, k, v, kept, 2)
    delta = (dout.float() * out.float()).sum(-1).transpose(1, 2).reshape(B * H, seq).contiguous()
    kw = {"scale": SCALE, "order": 2, "single_pass": True}
    base = pisa_cuda.pisa_cuda_backward(q, k, v, out, dout, lse, kept, **kw)
    with_delta = pisa_cuda.pisa_cuda_backward(q, k, v, out, dout, lse, kept, delta=delta, **kw)
    for a, b in zip(with_delta, base, strict=True):
        assert rel_l2(a.float(), b.float()) < 1e-3

    with torch.no_grad():
        kc, vbar, hmat, lens = ref.chunk_stats(k.float(), v.float())
    vsum = (vbar * lens.view(1, 1, -1, 1)).to(torch.bfloat16)
    mean = (vsum.float() / lens.view(1, 1, -1, 1)).to(torch.bfloat16)
    a = pisa_cuda.pisa_cuda_backward(
        q, k, v, out, dout, lse, kept, chunk_stats=(kc, mean, hmat), **kw
    )
    b = pisa_cuda.pisa_cuda_backward(
        q, k, v, out, dout, lse, kept, chunk_stats=(kc, vsum, hmat), v_sum=True, **kw
    )
    assert torch.equal(a[1], b[1])
    assert torch.equal(a[2], b[2])
    assert rel_l2(a[0].float(), b[0].float()) < DQ_CLOSE


# ----------------------------------------------------- 6. sizes and geometry


@pytest.mark.parametrize("seq", [64, 128, 129, 256, 257, 513, 777])
@pytest.mark.parametrize("keep", ["ns1", "all"])
def test_tiny_and_unaligned_lengths(seq, keep, log_metrics):
    """One chunk, one tile, a short last chunk, a last tile with one half: at the floor, and
    the two-pass answers."""
    q, k, v, dout = make_qkv(B, seq, 3, D, device="cuda")
    kept = _kept(keep, q, k, v, seq, heads=3)
    two, one = _both(q, k, v, dout, kept)
    _assert_same_function(two, one, f"S={seq} keep={keep}")
    truth, floor = _truth_and_floor(q, k, v, dout, kept, 2)
    out, _ = _forward(q, k, v, kept, 2)
    kernel = (out.float(), *(t.float() for t in one))
    for lbl, err, fl, ratio in floor_check(kernel, truth, floor):
        log_metrics(
            f"pisa_cuda single S={seq} keep={keep} {lbl} "
            f"kernel={err:.3e} floor={fl:.3e} ratio={ratio:.2f}",
            kernel[LABELS.index(lbl)],
            truth[LABELS.index(lbl)],
        )


@pytest.mark.parametrize(("seq", "ns"), [(16384, 6), (16500, 6), (20000, 40)])
def test_long_sequence(seq, ns):
    """More than 128 chunks (two blocks of virtual tokens, more than 32 words of tile mask
    would need 262144 rows; here 129 and 157 chunks) against the two-pass kernels, and
    exactly 128, the last length where the dq programs form the virtual dK/dV themselves."""
    q, k, v, dout = make_qkv(B, seq, 1, D, device="cuda")
    kept = _kept(f"ns{ns}", q, k, v, seq, heads=1)
    two, one = _both(q, k, v, dout, kept)
    _assert_same_function(two, one, f"S={seq} ns={ns}")


# ----------------------------------------------------------- 7. sharp regimes


@pytest.mark.parametrize("regime", list(REGIMES))
def test_sharp_regime(regime):
    """Attention sharpness from flat to extreme (``make_qkv_sharp``): still the two-pass
    ``dk`` / ``dv`` and a ``dq`` within its tolerance of the two-pass one, all finite."""
    seq = 2091
    q, k, v, dout = make_qkv_sharp(
        B, seq, H, D, gain=channel_gain(REGIMES[regime], D), device="cuda"
    )
    kept = _kept("gate50", q, k, v, seq)
    two, one = _both(q, k, v, dout, kept)
    assert all(torch.isfinite(t.float()).all() for t in one)
    _assert_same_function(two, one, regime)


# ----------------------------------------------------------- backend surface


def test_backend_extra_matches_function():
    seq = 1024
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    kept = _kept("ns4", q, k, v, seq)
    out, lse = _forward(q, k, v, kept, 2)
    direct = pisa_cuda.pisa_cuda_backward(
        q, k, v, out, dout, lse, kept, scale=SCALE, order=2, single_pass=True
    )
    via = attention_backward(
        q, k, v, out, dout, lse, backend="pisa_cuda", kept=kept, order=2, single_pass=True
    )
    assert torch.equal(via[1], direct[1])
    assert torch.equal(via[2], direct[2])
    assert rel_l2(via[0].float(), direct[0].float()) < DQ_CLOSE


@requires_pisa
def test_coupled_engine_cuda_single_matches_cuda():
    """``PisaBackend`` on omni's production forward: ``engine="cuda_single"`` returns the
    ``engine="cuda"`` gradients (``dk`` / ``dv`` bit for bit) from the same saved state."""
    from nunchux.attnbwd.backends.pisa import PisaBackend, pisa_select  # noqa: PLC0415
    from nunchux.attnbwd.spec import AttnSpec  # noqa: PLC0415

    seq, heads = 2304, 4
    q, k, v, dout = make_qkv(B, seq, heads, D, device="cuda")
    kept = pisa_select(q, k, v, SCALE, 0.5)
    backend = PisaBackend()
    spec = AttnSpec.from_tensors(q, k, v, extras={"kept": kept, "order": 2})
    out, lse, (kept_, kc, vc, h) = backend.forward_with_state(spec, q, k, v, kept=kept, order=2)

    def run(engine: str):
        return backend.backward(
            spec,
            q,
            k,
            v,
            out,
            dout,
            lse,
            kept=kept_,
            order=2,
            chunk_stats=(kc, vc, h),
            engine=engine,
        )

    _assert_same_function(run("cuda"), run("cuda_single"), "coupled engine")


def test_engine_names():
    from nunchux.attnbwd.backends.pisa import ENGINES, _check_engine  # noqa: PLC0415

    assert "cuda_single" in ENGINES
    _check_engine("cuda_single", False)
    with pytest.raises(ValueError, match="p_byte needs engine='triton'"):
        _check_engine("cuda_single", True)
    with pytest.raises(ValueError, match="engine must be one of"):
        _check_engine("cuda_fused", False)


# ------------------------------------------------------------------ timing


@pytest.mark.slow
@pytest.mark.parametrize(
    ("seq", "heads", "density"), [(4096, 8, 0.5), (4224, 24, 0.5), (8192, 8, 0.5)]
)
def test_timing_smoke(seq, heads, density):
    """SMOKE grade (shared GPUs): the single pass against the two-pass kernels on a keep set
    with ``density`` of the chunks per tile. Logged; only a gross regression fails."""
    q, k, v, dout = make_qkv(B, seq, heads, D, device="cuda")
    ns = max(1, round(density * math.ceil(seq / ref.CHUNK)))
    kept = _kept(f"ns{ns}", q, k, v, seq, heads=heads)
    out, lse = _forward(q, k, v, kept, 2)
    with torch.no_grad():
        kc, vbar, hmat, _ = ref.chunk_stats(k.float(), v.float())
    stats = (kc.to(torch.bfloat16), vbar.to(torch.bfloat16), hmat)

    def run(single: bool):
        return lambda: pisa_cuda.pisa_cuda_backward(
            q,
            k,
            v,
            out,
            dout,
            lse,
            kept,
            scale=SCALE,
            order=2,
            chunk_stats=stats,
            single_pass=single,
        )

    two, one = _time_ms(run(False)), _time_ms(run(True))
    log.info(
        "SMOKE pisa_cuda S=%d H=%d density=%.2f: two pass %.3f ms, single pass %.3f ms (%.2fx)",
        seq,
        heads,
        density,
        two,
        one,
        two / one,
    )
    assert one < 2.0 * two, f"single pass {one:.3f} ms against two-pass {two:.3f} ms"
