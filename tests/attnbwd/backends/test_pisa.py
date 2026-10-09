"""PiSA backend: the kernel path is the gradient of its own forward (fp32 reference of the
same function with the same keep set, bf16 eager as the floor); density 1.0 reproduces
FA4 dense; the decoupled backward matches the autograd Function; the coupling is
enforced; the distance to dense attention is logged; the two backward engines agree on
one forward state and through autograd; sharp-attention regimes (engine parity, the
compensation's sensitivity to bf16 chunk means, the dS row-sum identity under bf16
rounding); the gradient is the directional derivative of the PRODUCTION forward."""

from __future__ import annotations

import logging
import math

import pytest
import torch

from nunchux.attnbwd import BackendSelectionError, attention, attention_backward, explain
from nunchux.attnbwd.backends.pisa import PisaBackend, kept_to_block_mask
from nunchux.attnbwd.spec import AttnSpec
from tests._helpers import cosine, floor_check, grads_of, maxabs, rel_l2
from tests._inputs import REGIMES, channel_gain, logit_spread_std, make_qkv, make_qkv_sharp
from tests.conftest import requires_pisa, requires_sm

pytestmark = [pytest.mark.gpu, pytest.mark.pisa, requires_pisa, requires_sm(100, 110)]
log = logging.getLogger("attnbwd.tests")
LABELS = ("out", "dq", "dk", "dv")
ENGINES = ("fa4", "triton")
B, H, D = 1, 2, 128
SCALE = 1.0 / math.sqrt(D)


def _ref():
    return pytest.importorskip("nunchux.attnbwd.backends._pisa_reference")


def _select(q, k, v, density):
    from nunchux.attnbwd.backends.pisa import pisa_select

    return pisa_select(q, k, v, 1.0 / math.sqrt(D), density)


def _kept_all(seq, device):
    n, tq = math.ceil(seq / 128), math.ceil(seq / 256)
    return torch.arange(n, dtype=torch.int32, device=device).view(1, 1, n).expand(B * H, tq, n)


@pytest.mark.parametrize("seq", [2091, 4224])
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("density", [0.2, 0.5])
def test_parity_with_reference(seq, order, density, log_metrics):
    """bf16 kernels vs the fp32 reference of the SAME function (same keep set), at the floor."""
    ref = _ref()
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    scale = 1.0 / math.sqrt(D)
    kept = _select(q, k, v, density)
    truth = grads_of(
        lambda a, b, c: ref.pisa_forward(a.float(), b.float(), c.float(), kept, scale, order)[0],
        q,
        k,
        v,
        dout,
    )
    floor = grads_of(
        lambda a, b, c: ref.pisa_forward(a, b, c, kept, scale, order)[0], q, k, v, dout
    )
    kernel = grads_of(
        lambda a, b, c: attention(a, b, c, backend="pisa", kept=kept, order=order), q, k, v, dout
    )
    rows = floor_check(kernel, truth, floor)
    for lbl, _err, _fl, ratio in rows:
        log_metrics(
            f"pisa S={seq} order={order} density={density} {lbl} ratio={ratio:.2f}",
            kernel[LABELS.index(lbl)],
            truth[LABELS.index(lbl)],
        )


@pytest.mark.parametrize("seq", [2091, 4224])
@pytest.mark.parametrize("order", [1, 2])
def test_density_one_reproduces_fa4_dense(seq, order):
    """All chunks kept: no virtual tokens, so out/dk/dv are FA4 dense bit for bit; dq differs
    only by FA4's atomic accumulation order."""
    pytest.importorskip("flash_attn")
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    kept = _kept_all(seq, q.device)
    dense = grads_of(lambda a, b, c: attention(a, b, c, backend="fa4"), q, k, v, dout)
    pisa = grads_of(
        lambda a, b, c: attention(a, b, c, backend="pisa", kept=kept, order=order), q, k, v, dout
    )
    assert torch.equal(pisa[0], dense[0]), "out"
    assert maxabs(pisa[1], dense[1]) <= 1e-4, "dq"
    assert torch.equal(pisa[2], dense[2]), "dk"
    assert torch.equal(pisa[3], dense[3]), "dv"


def test_decoupled_backward_matches_function():
    """``attention_backward(backend="pisa", kept=...)`` on the forward's ``(out, lse)`` gives
    the Function's gradients (chunk statistics recomputed instead of saved)."""
    from nunchux.attnbwd.registry import get_backend
    from nunchux.attnbwd.spec import AttnSpec

    q, k, v, dout = make_qkv(B, 2091, H, D, device="cuda")
    kept = _select(q, k, v, 0.5)
    spec = AttnSpec.from_tensors(q, k, v, extras={"kept": kept, "order": 2})
    out, lse = get_backend("pisa", "fwd").forward(spec, q, k, v, kept=kept, order=2)
    assert lse.shape == (B, H, 2091) and lse.dtype == torch.float32
    dq, dk, dv = attention_backward(q, k, v, out, dout, lse, backend="pisa", kept=kept, order=2)
    fn = grads_of(
        lambda a, b, c: attention(a, b, c, backend="pisa", kept=kept, order=2), q, k, v, dout
    )
    assert torch.equal(out.float(), fn[0])
    for got, want, lbl in zip((dq, dk, dv), fn[1:], LABELS[1:], strict=True):
        assert rel_l2(got, want) < 1e-3, lbl


def test_p_byte_through_backend(log_metrics):
    """``attention(backend="pisa", engine="triton", p_byte=True)`` reaches the Triton kernel
    (its missing-``rowmax`` warning is the signature) and, on one forward state, changes
    ``dv`` alone: ``dq``/``dk`` are bit-identical with ``p_byte`` on and off and ``dv`` moves
    by the byte estimate (a few percent). The exact identity is pinned on the decoupled
    backward with a shared state because omni folds ``h`` with fp32 atomics, so two
    forwards of the same inputs agree only to rounding; the autograd path is checked
    against that state at rounding distance."""
    from nunchux.attnbwd.backends.pisa import PisaBackend
    from nunchux.attnbwd.spec import AttnSpec

    q, k, v, dout = make_qkv(B, 2091, H, D, device="cuda")
    kept = _select(q, k, v, 0.5)

    def fn(p_byte):
        return grads_of(
            lambda a, b, c: attention(
                a, b, c, backend="pisa", kept=kept, order=2, engine="triton", p_byte=p_byte
            ),
            q,
            k,
            v,
            dout,
        )

    off = fn(False)
    with pytest.warns(UserWarning, match="rowmax"):
        on = fn(True)

    backend = PisaBackend()
    spec = AttnSpec.from_tensors(q, k, v, extras={"kept": kept, "order": 2})
    out, lse, (_kept, kc, vc, h) = backend.forward_with_state(spec, q, k, v, kept=kept, order=2)

    def run(p_byte):
        return backend.backward(
            spec,
            q,
            k,
            v,
            out,
            dout,
            lse,
            kept=kept,
            order=2,
            chunk_stats=(kc, vc, h),
            engine="triton",
            p_byte=p_byte,
        )

    dq0, dk0, dv0 = run(False)
    with pytest.warns(UserWarning, match="rowmax"):
        dq1, dk1, dv1 = run(True)
    assert torch.equal(dq1, dq0), "dq must not depend on p_byte"
    assert torch.equal(dk1, dk0), "dk must not depend on p_byte"
    assert not torch.equal(dv1, dv0), "p_byte had no effect on dv"
    m = log_metrics("p_byte dv on vs off (same state)", dv1, dv0)
    assert m["rrmse"] < 5e-2, f"dv rrmse {m['rrmse']:.3e}"
    for lbl, got, want in zip(LABELS[1:], on[1:], (dq1, dk1, dv1), strict=True):
        assert rel_l2(got, want) < 1e-3, f"{lbl} (p_byte on): autograd vs decoupled"
    for lbl, got, want in zip(LABELS[1:], off[1:], (dq0, dk0, dv0), strict=True):
        assert rel_l2(got, want) < 1e-3, f"{lbl} (p_byte off): autograd vs decoupled"


def test_p_byte_rejected_on_fa4():
    """``p_byte`` needs the Triton engine: the composite path refuses it at the forward
    call and in the decoupled backward."""
    q, k, v, dout = make_qkv(B, 1024, H, D, device="cuda")
    kept = _kept_all(1024, q.device)
    with pytest.raises(ValueError, match="p_byte needs engine='triton'"):
        attention(q, k, v, backend="pisa", kept=kept, p_byte=True)
    with pytest.raises(ValueError, match="p_byte needs engine='triton'"):
        attention(q, k, v, backend="pisa", kept=kept, engine="fa4", p_byte=True)
    out, lse = torch.zeros_like(q), torch.zeros(B, H, 1024, device="cuda")
    with pytest.raises(ValueError, match="p_byte needs engine='triton'"):
        attention_backward(q, k, v, out, dout, lse, backend="pisa", kept=kept, p_byte=True)


def test_backward_needs_kept():
    q, k, v, dout = make_qkv(B, 1024, H, D, device="cuda")
    out, lse = torch.zeros_like(q), torch.zeros(B, H, 1024, device="cuda")
    with pytest.raises(ValueError, match="kept"):
        attention_backward(q, k, v, out, dout, lse, backend="pisa")


def test_coupled_backend_rejects_other_backward():
    q, k, v, _ = make_qkv(B, 1024, H, D, device="cuda")
    with pytest.raises(BackendSelectionError, match="coupled"):
        attention(q, k, v, backend="pisa", bwd_backend="reference")


def test_listed_but_never_auto_selected():
    q, k, v, _ = make_qkv(B, 1024, H, D, device="cuda")
    text = explain(q, k, v)
    chosen = next(line for line in text.splitlines() if line.startswith("->"))
    assert "pisa" not in chosen
    assert any(line.split()[:2] == ["pisa", "ok"] for line in text.splitlines()), text


def test_head_dim_and_causal_are_refused():
    q, k, v, _ = make_qkv(B, 1024, H, 64, device="cuda")
    with pytest.raises(BackendSelectionError, match="head_dim 64"):
        attention(q, k, v, backend="pisa")
    q, k, v, _ = make_qkv(B, 1024, H, D, device="cuda")
    with pytest.raises(BackendSelectionError, match="causal"):
        attention(q, k, v, backend="pisa", causal=True)


@pytest.mark.parametrize("engine", ["fa4", "triton"])
def test_checkpoint_recompute_has_allocator(engine, log_metrics):
    """Non-reentrant activation checkpointing recomputes the forward on the autograd
    engine's thread, where Triton's allocator ContextVar is unset: the recompute must
    still launch omni's kernels (no "no allocator was set") and give the eager
    gradients. omni folds ``h`` with fp32 atomics, so the recomputed forward is not
    bit-reproducible and the gradients are compared at bf16-rounding distance."""
    import torch.utils.checkpoint as cp

    q, k, v, dout = make_qkv(B, 2091, H, D, device="cuda")

    def fn(a, b, c):
        return attention(a, b, c, backend="pisa", engine=engine, density=0.5, order=2)

    def run(checkpointed: bool):
        a, b, c = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
        out = cp.checkpoint(fn, a, b, c, use_reentrant=False) if checkpointed else fn(a, b, c)
        out.backward(dout)
        return a.grad, b.grad, c.grad

    eager = run(False)
    recomputed = run(True)  # the recompute runs on the engine thread: must not raise
    for lbl, got, want in zip(LABELS[1:], recomputed, eager, strict=True):
        m = log_metrics(f"checkpoint recompute engine={engine} {lbl}", got, want)
        assert m["rrmse"] < 1e-3, f"{lbl}: checkpointed vs eager rrmse {m['rrmse']:.3e}"


@pytest.mark.slow
def test_distance_to_dense(log_metrics):
    """How far PiSA's gradient is from DENSE attention's (approximation quality, logged).
    The only assertion is that the output stays close to dense at every setting; note the
    order-2 correction is not monotone in density on random inputs."""
    ref = _ref()
    q, k, v, dout = make_qkv(B, 2091, H, D, device="cuda")
    scale = 1.0 / math.sqrt(D)
    truth = grads_of(
        lambda a, b, c: ref.dense_forward(a.float(), b.float(), c.float(), scale)[0], q, k, v, dout
    )
    out_cos = {}
    for order in (1, 2):
        for density in (0.25, 0.5):
            kept = _select(q, k, v, density)
            g = grads_of(
                lambda a, b, c, kept=kept, order=order: attention(
                    a, b, c, backend="pisa", kept=kept, order=order
                ),
                q,
                k,
                v,
                dout,
            )
            for i, lbl in enumerate(LABELS):
                m = log_metrics(
                    f"pisa vs dense order={order} density={density} {lbl}", g[i], truth[i]
                )
                assert math.isfinite(m["rrmse"])
            out_cos[order, density] = cosine(g[0], truth[0])
    assert min(out_cos.values()) > 0.95, out_cos


# ------------------------------------------------------------ engine parity


def _state(q, k, v, density: float):
    """One production forward: ``(backend, spec, out, lse, kept, (kc, vc, h))``."""
    backend = PisaBackend()
    spec = AttnSpec.from_tensors(q, k, v, extras={"order": 2})
    kept = _select(q, k, v, density)
    out, lse, (kept, kc, vc, h) = backend.forward_with_state(
        spec, q, k, v, kept=kept, order=2, density=density
    )
    return backend, spec, out, lse, kept, (kc, vc, h)


def _reference_backward(q, k, v, dout, kept, out, lse, dtype):
    """``ref.pisa_backward`` on the production ``(out, lse)`` in ``dtype`` (fp32 = truth,
    bf16 = the floor), as fp32 ``(dq, dk, dv)``."""
    ref = _ref()
    with torch.no_grad():
        args = tuple(t.to(dtype) for t in (q, k, v, dout))
        grads = ref.pisa_backward(*args, kept, SCALE, 2, out.to(dtype), lse)
    return tuple(g.float() for g in grads)


@pytest.mark.parametrize("seq", [2091, 4432])
@pytest.mark.parametrize("density", [0.25, 0.5])
def test_engine_triton_matches_fa4_same_state(seq, density, log_metrics):
    """Both engines on ONE forward state (same out, lse, kept and chunk statistics): each at
    the floor of the fp32 closed form on that state (limits 3, 3, 3) and within 1e-2 of
    each other per tensor."""
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    backend, spec, out, lse, kept, stats = _state(q, k, v, density)
    grads = {
        e: tuple(
            t.float()
            for t in backend.backward(
                spec, q, k, v, out, dout, lse, kept=kept, order=2, chunk_stats=stats, engine=e
            )
        )
        for e in ENGINES
    }
    truth = _reference_backward(q, k, v, dout, kept, out, lse, torch.float32)
    floor = _reference_backward(q, k, v, dout, kept, out, lse, q.dtype)
    for e in ENGINES:
        rows = floor_check(grads[e], truth, floor, limits=(3.0, 3.0, 3.0), labels=LABELS[1:])
        for lbl, err, fl, ratio in rows:
            log_metrics(
                f"pisa {e} same-state S={seq} density={density} {lbl} "
                f"kernel={err:.3e} floor={fl:.3e} ratio={ratio:.2f}",
                grads[e][LABELS[1:].index(lbl)],
                truth[LABELS[1:].index(lbl)],
            )
    for lbl, a, b in zip(LABELS[1:], grads["triton"], grads["fa4"], strict=True):
        m = log_metrics(f"triton vs fa4 same-state S={seq} density={density} {lbl}", a, b)
        assert m["rrmse"] < 1e-2, f"{lbl}: engines differ, rrmse {m['rrmse']:.3e}"


@pytest.mark.parametrize("seq", [2091, 4432])
@pytest.mark.parametrize("density", [0.25, 0.5])
def test_engine_triton_matches_fa4_autograd(seq, density, log_metrics):
    """Separate ``attention()`` calls per engine with the same keep set agree within 1e-2."""
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    kept = _select(q, k, v, density)
    grads = {
        e: grads_of(
            lambda a, b, c, e=e: attention(a, b, c, backend="pisa", kept=kept, order=2, engine=e),
            q,
            k,
            v,
            dout,
        )
        for e in ENGINES
    }
    for lbl, a, b in zip(LABELS, grads["triton"], grads["fa4"], strict=True):
        m = log_metrics(f"triton vs fa4 autograd S={seq} density={density} {lbl}", a, b)
        assert m["rrmse"] < 1e-2, f"{lbl}: engines differ, rrmse {m['rrmse']:.3e}"


# ------------------------------------------------------------ sharp regimes


def _sharp_inputs(regime: str, seq: int = 2091):
    """``(q, k, v, dout)`` of the regime (the logit-spread multiplier of ``REGIMES``, the
    per-channel gain from ``channel_gain``), its spread logged and checked against the
    nominal (flat spread times the multiplier) within [0.5x, 2x]."""
    mult = REGIMES[regime]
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
    return q, k, v, dout


@pytest.mark.parametrize("regime", list(REGIMES))
def test_sharp_regime_engines(regime, log_metrics):
    """Production forward, both engines, on sharpened inputs. flat/typical: each engine at
    the floor of the fp32 reference of the same function (the file's parity rule) and the
    engines within 1e-2 of each other; sharp/extreme: engines within 5e-2 only, the
    reference ratios logged."""
    ref = _ref()
    q, k, v, dout = _sharp_inputs(regime)
    kept = _select(q, k, v, 0.5)
    strict = regime in ("flat", "typical")
    grads = {
        e: grads_of(
            lambda a, b, c, e=e: attention(a, b, c, backend="pisa", kept=kept, order=2, engine=e),
            q,
            k,
            v,
            dout,
        )
        for e in ENGINES
    }
    truth = grads_of(
        lambda a, b, c: ref.pisa_forward(a.float(), b.float(), c.float(), kept, SCALE, 2)[0],
        q,
        k,
        v,
        dout,
    )
    floor = grads_of(lambda a, b, c: ref.pisa_forward(a, b, c, kept, SCALE, 2)[0], q, k, v, dout)
    limits = (2.0, 3.0, 3.0, 3.0) if strict else (math.inf,) * 4
    for e in ENGINES:
        for lbl, t in zip(LABELS, grads[e], strict=True):
            assert torch.isfinite(t).all(), f"{e} {lbl} has non-finite entries"
        rows = floor_check(grads[e], truth, floor, limits=limits)
        for lbl, err, fl, ratio in rows:
            log_metrics(
                f"pisa {e} regime={regime} {lbl} "
                f"kernel={err:.3e} floor={fl:.3e} ratio={ratio:.2f}",
                grads[e][LABELS.index(lbl)],
                truth[LABELS.index(lbl)],
            )
    tol = 1e-2 if strict else 5e-2
    for lbl, a, b in zip(LABELS, grads["triton"], grads["fa4"], strict=True):
        m = log_metrics(f"triton vs fa4 regime={regime} {lbl}", a, b)
        assert m["rrmse"] < tol, f"{lbl}: engines differ, rrmse {m['rrmse']:.3e} (tol {tol})"


@pytest.mark.parametrize("regime", list(REGIMES))
def test_kc_rounding_sensitivity(regime, log_metrics):
    """The composite compensation with ``kc`` from the fp32 reference chunk statistics vs
    the same ``kc`` rounded to bf16 (what omni's reduce kernel emits), everything else
    identical: rel-L2 of ``dq_c``, ``dk_s``, ``dv_s``. A sharper softmax amplifies the
    rounding of the virtual logits ``scale q.kc``; asserted below 1e-2 for flat only,
    logged for the rest."""
    ref = _ref()
    q, k, v, dout = _sharp_inputs(regime)
    kept = _select(q, k, v, 0.5)
    with torch.no_grad():
        out, lse = ref.pisa_forward(q.float(), k.float(), v.float(), kept, SCALE, 2)
        out = out.to(q.dtype)
        kc, vbar, h, lens = ref.chunk_stats(k.float(), v.float())
        vc = vbar * lens.float().view(1, 1, -1, 1)  # omni's vc is the chunk SUM of v
        keep = kept_to_block_mask(kept, B, H, kc.shape[2])
        exact = PisaBackend._compensation(q, k, v, out, dout, lse, keep, kc, vc, h, SCALE, 2)
        rounded = PisaBackend._compensation(
            q, k, v, out, dout, lse, keep, kc.to(q.dtype), vc, h, SCALE, 2
        )
    for lbl, a, b in zip(("dq_c", "dk_s", "dv_s"), rounded, exact, strict=True):
        m = log_metrics(f"kc bf16 rounding regime={regime} {lbl}", a, b)
        if regime == "flat":
            assert m["rrmse"] < 1e-2, f"{lbl}: rel-L2 {m['rrmse']:.3e} from rounding kc"


@pytest.mark.parametrize("regime", list(REGIMES))
def test_ds_rowsum_identity(regime, log_metrics):
    """From the fp32 reference pieces (``P``, ``dP``, ``Dvec`` on the fp32 forward's ``O``),
    the augmented row ``[dS | dz]`` (exact tokens, then the virtual tokens) sums to zero:
    ``sum_j P_ij (dP_ij - D_i) = D_i - D_i``. Rounding the row to bf16, as the kernels do
    before the ``dS @ K`` product, breaks the identity and the leak lands in
    ``dq = scale (dS k + dz kc)`` (the dS-mediated part of dq, without the order-2 term's
    direct ``gamma dO h^T``): the rel-L2 of that ``dq`` from bf16 dS vs fp32 dS is asserted
    below 1e-2 for flat/typical and logged for sharp/extreme. The fp32 identity itself is
    asserted for flat/typical at 1e-5 of its cancellation scale ``|D_i| + sum_j P_ij
    |dP_ij|`` (a peaked row cancels to fp32 eps of ``|D_i|``, far above 1e-5 of its tiny
    row norm) and reported relative to the row norm as well, fp32 and bf16."""
    ref = _ref()
    q, k, v, dout = _sharp_inputs(regime)
    seq = q.shape[1]
    kept = _select(q, k, v, 0.5)
    strict = regime in ("flat", "typical")
    with torch.no_grad():
        qb, kb, vb, dob = (t.float().transpose(1, 2) for t in (q, k, v, dout))
        o32, lse = ref.pisa_forward(q.float(), k.float(), v.float(), kept, SCALE, 2)
        ob = o32.transpose(1, 2)
        kc, vbar, h, lens = ref.chunk_stats(k.float(), v.float())
        n = kc.shape[2]
        skipped = ref.kept_to_skipped(kept, seq, H)
        kept_tok = ref.kept_token_mask(kept, seq, H)
        lse4 = lse[..., None]
        s_real = (SCALE * (qb @ kb.transpose(-1, -2))).masked_fill(~kept_tok, -math.inf)
        s_bar = SCALE * (qb @ kc.transpose(-1, -2)) + torch.log(lens.float()).view(1, 1, 1, n)
        s_bar = s_bar.masked_fill(~skipped, -math.inf)
        p, pt = torch.exp(s_real - lse4), torch.exp(s_bar - lse4)
        dvec = (dob * ob).sum(-1, keepdim=True)
        dp = dob @ vb.transpose(-1, -2)
        dpt = dob @ vbar.transpose(-1, -2) + (SCALE / seq) * (dob * (qb @ h)).sum(-1, keepdim=True)
        row32 = torch.cat([p * (dp - dvec), pt * (dpt - dvec)], -1)  # [B,H,S,S+N]
        row16 = row32.to(q.dtype).float()
        norm = row32.norm(dim=-1).clamp_min(1e-30)
        cancel = (p * dp.abs()).sum(-1) + (pt * dpt.abs()).sum(-1) + dvec.abs().squeeze(-1)
        rel32, rel16 = row32.sum(-1).abs() / norm, row16.sum(-1).abs() / norm
        ident32 = row32.sum(-1).abs() / cancel.clamp_min(1e-30)
        dq32 = SCALE * (row32[..., :seq] @ kb + row32[..., seq:] @ kc)
        dq16 = SCALE * (row16[..., :seq] @ kb + row16[..., seq:] @ kc)
    log.info(
        "dS row sum regime=%s: fp32 / cancellation scale max %.3e | / row norm fp32 max %.3e "
        "median %.3e, bf16 max %.3e median %.3e",
        regime,
        float(ident32.max()),
        float(rel32.max()),
        float(rel32.median()),
        float(rel16.max()),
        float(rel16.median()),
    )
    m = log_metrics(f"dq from bf16 dS vs fp32 dS regime={regime}", dq16, dq32)
    if strict:
        assert float(ident32.max()) < 1e-5, f"fp32 row-sum identity: {float(ident32.max()):.3e}"
        assert m["rrmse"] < 1e-2, f"bf16 dS leaks into dq: rel-L2 {m['rrmse']:.3e}"


# ------------------------------------------------ directional derivative


DIRECTIONS = ("q", "k", "v", "joint")


def _bf16_ulp(x: torch.Tensor) -> torch.Tensor:
    """Spacing of the bf16 grid at ``|x|`` (fp32 in, fp32 out)."""
    e = torch.floor(torch.log2(x.abs().clamp_min(torch.finfo(torch.bfloat16).tiny)))
    return torch.exp2(e - 7)


def _perturb(xs, us, eps: float):
    """``x± = bf16(x ± eps u)`` and the realised bf16 displacement ``d = x+ - x-`` (fp32)."""
    plus, minus, disp = [], [], []
    for x, u in zip(xs, us, strict=True):
        xp, xm = (x.float() + eps * u).to(x.dtype), (x.float() - eps * u).to(x.dtype)
        plus.append(xp)
        minus.append(xm)
        disp.append(xp.float() - xm.float())
    return tuple(plus), tuple(minus), tuple(disp)


def _dot(grads, disp) -> float:
    return sum(float((g.float() * d).sum()) for g, d in zip(grads, disp, strict=True))


@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("engine", ENGINES)
def test_directional_derivative_production_forward(engine, direction, log_metrics):
    """The engine's gradient is the derivative of the PRODUCTION forward (omni gate and
    compensation kernels, FA4 exact half), not only of the reference: a central finite
    difference of that forward along random bf16 directions, ``x± = bf16(x ± eps u rms(x))``
    with the realised displacement ``d = x+ - x-`` in the inner product, against
    ``<dq, d_q> + <dk, d_k> + <dv, d_v>``; the keep set is fixed from the base point.
    Flat regime, S=2091, density 0.5, three direction seeds. ``eps = 2**-4`` is calibrated
    on the fp32 reference first (its FD against ``pisa_backward`` within 2e-3, halving eps
    up to three times). The production forward emits bf16 (and merges FA4's bf16 exact
    half), so its FD carries output-rounding noise: the pass rule is
    ``|FD - <g, d>| <= 2e-2 |<g, d>| + 4 sigma`` with ``sigma`` the std of that noise
    (half-ulp uniform per output element, two outputs, two roundings each, weighted by
    dO)."""
    ref = _ref()
    seq, density = 2091, 0.5
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    kept = _select(q, k, v, density)
    backend = PisaBackend()
    spec = AttnSpec.from_tensors(q, k, v, extras={"kept": kept, "order": 2})
    dof = dout.float()

    def production(a, b, c):
        with torch.no_grad():
            return backend.forward(spec, a, b, c, kept=kept, order=2)[0].float()

    def reference(a, b, c):
        with torch.no_grad():
            return ref.pisa_forward(a.float(), b.float(), c.float(), kept, SCALE, 2)[0]

    with torch.no_grad():
        o_ref, lse_ref = ref.pisa_forward(q.float(), k.float(), v.float(), kept, SCALE, 2)
        g_ref = ref.pisa_backward(
            q.float(), k.float(), v.float(), dof, kept, SCALE, 2, o_ref, lse_ref
        )
    g_eng = grads_of(
        lambda a, b, c: attention(a, b, c, backend="pisa", kept=kept, order=2, engine=engine),
        q,
        k,
        v,
        dout,
    )[1:]

    for seed in (1, 2, 3):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        us = []
        for name, x in zip(("q", "k", "v"), (q, k, v), strict=True):
            u = torch.randn(x.shape, generator=gen, device=x.device, dtype=torch.float32)
            rms = float(x.float().square().mean().sqrt())
            us.append(u * rms if direction in (name, "joint") else torch.zeros_like(u))
        eps = 2.0**-4
        for _ in range(4):  # calibrate: the reference FD must agree with its closed form
            plus, minus, disp = _perturb((q, k, v), us, eps)
            fd_ref = float((dof * (reference(*plus) - reference(*minus))).sum())
            pred_ref = _dot(g_ref, disp)
            trunc = abs(fd_ref - pred_ref) / abs(pred_ref)
            if trunc < 2e-3:
                break
            eps /= 2
        else:
            pytest.fail(f"reference FD vs closed form {trunc:.3e} after 3 halvings (eps={eps})")

        f_plus, f_minus = production(*plus), production(*minus)
        fd = float((dof * (f_plus - f_minus)).sum())
        pred = _dot(g_eng, disp)
        noise_var = dof.square() * (_bf16_ulp(f_plus).square() + _bf16_ulp(f_minus).square()) / 12
        sigma = float(noise_var.sum().sqrt()) * math.sqrt(2.0)  # two roundings per output
        mismatch = abs(fd - pred)
        log.info(
            "directional derivative engine=%s dir=%s seed=%d eps=%.4g trunc=%.2e: FD %.6e "
            "pred %.6e rel mismatch %.3e sigma/|pred| %.3e",
            engine,
            direction,
            seed,
            eps,
            trunc,
            fd,
            pred,
            mismatch / abs(pred),
            sigma / abs(pred),
        )
        assert mismatch <= 2e-2 * abs(pred) + 4 * sigma, (
            f"engine={engine} dir={direction} seed={seed}: FD {fd:.6e} vs <g, d> {pred:.6e} "
            f"(rel {mismatch / abs(pred):.3e}, noise sigma {sigma:.3e})"
        )
