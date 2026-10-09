"""PiSA backend: the kernel path is the gradient of its own forward (fp32 reference of the
same function with the same keep set, bf16 eager as the floor); density 1.0 reproduces
FA4 dense; the decoupled backward matches the autograd Function; the coupling is
enforced; the distance to dense attention is logged."""

from __future__ import annotations

import math

import pytest
import torch

from nunchux.attnbwd import BackendSelectionError, attention, attention_backward, explain
from tests._helpers import cosine, floor_check, grads_of, maxabs, rel_l2
from tests._inputs import make_qkv
from tests.conftest import requires_pisa, requires_sm

pytestmark = [pytest.mark.gpu, pytest.mark.pisa, requires_pisa, requires_sm(100, 110)]
LABELS = ("out", "dq", "dk", "dv")
B, H, D = 1, 2, 128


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
