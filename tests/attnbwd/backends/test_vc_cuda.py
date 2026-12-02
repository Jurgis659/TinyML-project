# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""tcgen05 VC-Attention backward (``backends/vc_cuda.py``, ``kernels/tcgen05/vc_bwd.cu``).

E4M3 round trip of the torch codec; the kernel against its torch reference on prepared
operands (bit for bit after the bf16 store, up to rare byte-boundary flips); the CUDA
preparation against the torch one; what the FP8 products cost against the same rule without
them and against the surrogate's own gradient; value smoothing, tiny, unaligned, non-square and
multi-head shapes; determinism of dk / dv; the training wrapper on a function fit."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch
from torch import Tensor

from nunchux.attnbwd import mxfp8_reference as mx
from nunchux.attnbwd.backends import _vc_reference as ref
from nunchux.attnbwd.backends import vc_cuda
from tests.conftest import HAS_CUDA, requires_sm

_LIB_ERROR = vc_cuda.library_error() if HAS_CUDA else "no CUDA device"
D = 128
EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "regression_fit" / "run_vc.py"
# (B, Sq, Sk, H, value block means, factor on q)
SHAPES = [
    (1, 256, 256, 1, False, 1.0),
    (1, 1024, 1024, 2, True, 1.0),
    (1, 1024, 1024, 2, True, 2.5),
    (1, 777, 777, 3, True, 1.0),
    (1, 300, 300, 2, False, 2.5),
    (1, 64, 64, 2, True, 1.0),
    (1, 128, 128, 1, True, 1.0),
    (1, 129, 385, 2, True, 1.0),
    (1, 640, 1100, 2, True, 1.0),
    (2, 2091, 2091, 3, True, 1.0),
]


def _operands(B: int, Sq: int, Sk: int, H: int, means: bool, peak: float, seed: int = 0) -> tuple:
    """Decoded MXFP8 operands (E4M3 with a power-of-two scale per 32, as the forward makes them)
    and a forward consistent with them (exact softmax)."""
    g = torch.Generator().manual_seed(seed + 131 * Sq + 7 * H)
    r = lambda *s: torch.randn(*s, generator=g).cuda()  # noqa: E731
    bf = lambda t: t.to(torch.bfloat16)  # noqa: E731
    qh = bf(mx.mx_quant(r(B, Sq, H, D) * 0.1275 * peak, axis=-1))
    kh = bf(mx.mx_quant(r(B, Sk, H, D), axis=-1))
    rh, dout = bf(mx.mx_quant(0.5 * r(B, Sk, H, D), axis=1)), bf(r(B, Sq, H, D))
    mu = bf(0.7 * r(B, math.ceil(Sk / 128), H, D)) if means else None
    s2 = torch.einsum("bqhd,bkhd->bhqk", qh.double(), kh.double())
    lse = torch.logsumexp(s2 * math.log(2), -1).float()
    veff = rh.double() + (mu.double().repeat_interleave(128, 1)[:, :Sk] if means else 0)
    out = torch.einsum("bhqk,bkhd->bqhd", torch.softmax(s2 * math.log(2), -1), veff)
    return qh, kh, rh, out.to(torch.bfloat16), dout, lse, mu


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm())


# ------------------------------------------------------------------ the codec (CPU)


def test_e4m3_round_trip_and_rounding() -> None:
    codes = torch.cat([torch.arange(0, 127), torch.arange(128, 255)]).to(torch.uint8)
    values = vc_cuda.e4m3_decode(codes, torch.float64)
    assert torch.equal(vc_cuda.e4m3_encode(values)[1:], codes[1:])  # +0 and -0 both decode to 0
    # ties go to the even mantissa, values past 448 saturate
    x = torch.tensor(
        [23.0, 31.0, -31.0, 449.0, 1e9, 2.0**-9, 1.5 * 2.0**-9, 0.0], dtype=torch.float64
    )
    want = torch.tensor(
        [24.0, 32.0, -32.0, 448.0, 448.0, 2.0**-9, 2.0**-8, 0.0], dtype=torch.float64
    )
    assert torch.equal(vc_cuda.e4m3_decode(vc_cuda.e4m3_encode(x), torch.float64), want)


# ------------------------------------------------------------------ the kernel


@pytest.mark.gpu
@requires_sm(100, 110)
@pytest.mark.skipif(_LIB_ERROR is not None, reason=f"needs the tcgen05 VC library: {_LIB_ERROR}")
class TestVcCuda:
    @pytest.mark.parametrize(
        "shape", SHAPES, ids=lambda s: f"B{s[0]}_Sq{s[1]}_Sk{s[2]}_H{s[3]}_mu{int(s[4])}_x{s[5]}"
    )
    @pytest.mark.parametrize("prepare", ["torch", "cuda"])
    def test_kernel_matches_reference(self, shape: tuple, prepare: str) -> None:
        """Same numbers as the torch reference of the kernel: identical after the bf16 store."""
        ops = _operands(*shape)
        prep = (vc_cuda.prepare if prepare == "torch" else vc_cuda.prepare_cuda)(
            *ops[:6], mu=ops[6]
        )
        got = vc_cuda.launch(prep)
        want = ref.emulate_backward(prep)
        for name, g, w in zip(("dq", "dk", "dv"), got, want, strict=True):
            assert torch.isfinite(g.float()).all(), name
            w16 = w.to(torch.bfloat16)
            same = float((g == w16).float().mean())
            # an fp32 score or product one ulp apart can land on the other side of a code boundary
            assert same > 0.999, f"{name}: {same:.5f} of the elements identical"
            assert _rel(g, w16) < 2e-4, name

    @pytest.mark.parametrize(
        "shape", SHAPES, ids=lambda s: f"B{s[0]}_Sq{s[1]}_Sk{s[2]}_H{s[3]}_mu{int(s[4])}_x{s[5]}"
    )
    @pytest.mark.parametrize("ramp", [1.0, 60.0], ids=["flat", "ramp"])
    def test_forward_matches_model(self, shape: tuple, ramp: float) -> None:
        """The forward kernel against the fp64 model, within the bf16 noise floor.

        ``ramp`` grows the keys along the sequence, so a row's largest score sits hundreds of
        octaves above its first key tile's and the running reference has to move.
        """
        from nunchux.attnbwd.vc import forward_model  # noqa: PLC0415

        qh, kh, rh, _, _, _, mu = _operands(*shape)
        grow = torch.linspace(1.0, ramp, kh.shape[1], device=kh.device).view(1, -1, 1, 1)
        kh = mx.mx_quant(kh.float() * grow, axis=-1).to(torch.bfloat16)
        want, want_lse = forward_model(qh, kh, rh, mu)
        got, got_lse = vc_cuda.forward_cuda(vc_cuda.prepare_operands(qh, kh, rh), mu)
        assert torch.isfinite(got.float()).all()
        assert _rel(got, want) < 2 * _rel(want.to(torch.bfloat16), want)
        # a score one fp32 ulp apart can land on the other side of a byte boundary
        assert float(((got_lse - want_lse).abs() < 1e-3).float().mean()) > 0.98

    def test_grouping_is_reused_between_refreshes(self) -> None:
        """A layer's grouping runs k-means every ``every`` calls; a stale order still trains."""
        from nunchux.attnbwd.vc import ValueGrouping, vc_attention  # noqa: PLC0415

        g = torch.Generator().manual_seed(3)
        q, k, v = (
            torch.randn(1, 640, 2, 128, generator=g).to("cuda", torch.bfloat16) for _ in range(3)
        )
        grouping = ValueGrouping(every=4)
        first = grouping(v)
        drifted = v + 0.05 * torch.randn_like(v)
        assert all(grouping(drifted) is first for _ in range(3))
        assert grouping(drifted) is not first
        fresh = vc_attention(q, k, drifted, fwd="cuda")
        grouping.pi = first  # the order of the values before they drifted
        stale = vc_attention(q, k, drifted, grouping=grouping, fwd="cuda")
        assert grouping.pi is first
        assert _rel(stale, fresh) < 0.1

    @pytest.mark.parametrize("shape", [(1, 1024, 2), (2, 777, 3), (1, 129, 2)], ids=str)
    @pytest.mark.parametrize("hb", [64, 0], ids=["hb64", "hb0"])
    @pytest.mark.parametrize("smooth", [True, False], ids=["smooth", "plain"])
    def test_quantize_operands_matches_torch(self, shape: tuple, hb: int, smooth: bool) -> None:
        """The fused preparation against the torch one; fp32 summation order moves few codes."""
        from nunchux.attnbwd import vc  # noqa: PLC0415

        batch, seq, heads = shape
        g = torch.Generator().manual_seed(7)
        q, k, v = (
            torch.randn(batch, seq, heads, 128, generator=g).to("cuda", torch.bfloat16)
            for _ in range(3)
        )
        v = v + torch.randn(batch, 1, heads, 128, generator=g).to(v)  # a mean worth removing
        pi = vc.value_permutation(v)
        qh, kh, rh, mu = vc._operands(q, k, v, 0.11, hb, smooth, pi)
        want = vc_cuda.prepare_operands(qh, kh, rh)
        got, got_mu = vc_cuda.quantize_operands(q, k, v, pi, scale=0.11, hb=hb, smooth=smooth)
        for name in ("qq", "kq", "rq"):
            same = float((getattr(got, name) == getattr(want, name)).float().mean())
            assert same > 0.999, (name, same)
        for name in ("eq", "ek", "er"):
            assert torch.equal(getattr(got, name), getattr(want, name)), name
        assert _rel(got.rnorm, want.rnorm) < 1e-3
        assert (got_mu is None) == (mu is None)
        if smooth:
            assert _rel(got_mu, mu) < 1e-3
        out, _ = vc_cuda.forward_cuda(got, got_mu)
        ref, _ = vc_cuda.forward_cuda(want, mu)
        assert _rel(out, ref) < 5e-3

    @pytest.mark.parametrize("shape", [(1, 1024, 2), (2, 777, 3), (1, 100, 1)], ids=str)
    def test_kmeans_kernel_groups_like_torch(self, shape: tuple) -> None:
        """The k-means kernels: a permutation, reproducible, and as good a grouping as torch's."""
        from nunchux.attnbwd import vc  # noqa: PLC0415

        batch, seq, heads = shape
        g = torch.Generator().manual_seed(11)
        modes = torch.randn(batch, 8, heads, 128, generator=g) * 3
        v = modes[:, torch.randint(0, 8, (seq,), generator=g)] + torch.randn(
            batch, seq, heads, 128, generator=g
        )
        v = v.to("cuda", torch.bfloat16)

        def residual(pi: Tensor) -> float:  # what V-Smooth leaves to quantise
            vp = vc._gather(v, pi).float()
            return float((vp - vc._expand_blocks(vc._block_means(vp), seq)).square().mean())

        got = vc_cuda.kmeans_order(v, vc._seed_centroids(v), 6)
        assert torch.equal(got.sort(-1).values, torch.arange(seq, device="cuda").expand_as(got))
        assert torch.equal(got, vc_cuda.kmeans_order(v, vc._seed_centroids(v), 6))
        assert residual(got) < 1.05 * residual(vc.value_permutation(v))
        grouping = vc.ValueGrouping(every=1, kernel=True)
        assert residual(grouping(v)) == residual(got)
        assert residual(grouping(v)) < 1.05 * residual(got)  # two more iterations, warm

    def test_cuda_preparation_matches_torch(self) -> None:
        ops = _operands(1, 1024, 1024, 2, True, 1.0)
        a, b = vc_cuda.prepare(*ops[:6], mu=ops[6]), vc_cuda.prepare_cuda(*ops[:6], mu=ops[6])
        for name in ("kq", "rq", "qq", "ek", "er"):
            assert torch.equal(getattr(a, name), getattr(b, name)), name
        # dO passes through 2^(n - LSE2) in fp32 on the GPU, fp64 in torch: a code may differ
        assert float((a.hq == b.hq).float().mean()) > 0.9999
        assert torch.equal(a.aux, b.aux)
        assert torch.equal(a.cb8, b.cb8)
        cold_err = _rel(b.cold, a.cold)
        assert cold_err < 1e-3, cold_err

    def test_dk_dv_are_reproducible(self) -> None:
        ops = _operands(1, 1024, 1024, 2, True, 1.0)
        prep = vc_cuda.prepare_cuda(*ops[:6], mu=ops[6])
        first, second = vc_cuda.launch(prep), vc_cuda.launch(prep)
        assert torch.equal(first[1], second[1]) and torch.equal(first[2], second[2])
        # dq is summed over the KV chunks by atomic adds, in the order the programs get there
        assert _rel(first[0], second[0]) < 1e-3

    @pytest.mark.parametrize("peak", [1.0, 2.5])
    def test_cost_of_the_fp8_products(self, peak: float) -> None:
        """Against the same rule without the backward's own quantisation (fp64)."""
        ops = _operands(1, 1024, 1024, 2, True, peak)
        got = vc_cuda.vc_cuda_backward(*ops[:6], mu=ops[6])
        want = ref.ideal_backward(*ops[:6], mu=ops[6])
        for name, g, w, limit in zip(
            ("dq", "dk", "dv"), got, want, (0.06, 0.06, 0.04), strict=True
        ):
            err = _rel(g, w)
            cos = float(
                torch.nn.functional.cosine_similarity(g.double().flatten(), w.flatten(), dim=0)
            )
            assert err < limit, f"{name}: rel-L2 {err:.4f}"
            assert cos > 0.998, f"{name}: cosine {cos:.5f}"

    def test_block_means_change_only_the_score_gradient(self) -> None:
        """dv = W^T dO does not see the means; dq and dk do, through G."""
        ops = _operands(1, 512, 512, 2, True, 1.0)
        with_mu = vc_cuda.vc_cuda_backward(*ops[:6], mu=ops[6])
        without = vc_cuda.vc_cuda_backward(*ops[:6], mu=None)
        assert torch.equal(with_mu[2], without[2])
        assert _rel(with_mu[0], without[0]) > 0.05

    def test_training_wrapper_fits_sin(self) -> None:
        """The low-bit forward with the FP8 backward trains the attention regressor on sin(x)."""
        spec = importlib.util.spec_from_file_location("run_vc_example", EXAMPLE)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)  # puts its own directory on sys.path for ``common``
        cfg = mod.Config(batch=1, seq=512)
        res = mod.train(
            mod.new_model(cfg, "cuda"),
            mod.variants()["vc_cuda"],
            mod.make_problem(cfg, "sin", "cuda"),
            cfg,
            "sin",
            steps=150,
        )
        assert min(r["r2"] for r in res["eval_fit"]) > 0.99
