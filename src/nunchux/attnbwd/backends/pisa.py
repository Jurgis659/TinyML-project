# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""PiSA (piecewise-sparse attention) training backend: a coupled forward/backward.

Forward = nunchux-omni's production gate and compensation kernels, with the exact half
computed by the FA4 block-sparse kernel in bf16. Backward = FA4's block-sparse backward
on the kept blocks (fed the FINAL output and the MERGED lse) plus the compensation and
chunk-statistic gradients in eager fp32 torch. The keep set is a stop-gradient. The
math is the fp64 oracle in ``backends/_pisa_reference.py``; this backend is tested
against it.

The backend is *coupled*: the keep set the gate picks in the forward is hidden state
the backward needs, so ``attention(backend="pisa")`` runs this module's own autograd
Function and ``bwd_backend`` cannot replace it. The pieces are still exposed under the
package contract: :meth:`PisaBackend.forward` returns ``(out, lse)`` with the merged
lse, and :meth:`PisaBackend.backward` serves a decoupled call when the keep set is
passed as the ``kept`` extra.

Extras: ``density`` (gate density, default 0.5), ``order`` (1 or 2, default 2),
``kept`` (int32 ``[B*H, Tq, NS]`` chunk ids per 256-row query tile; overrides the
gate), ``protected_ranges`` (token ranges the gate always keeps), ``chunk_stats``
(backward only: the forward's ``(kc, vc, h)``, recomputed when absent), ``engine``
(the backward implementation: ``"fa4"``, the composite above, ``"triton"``, the
fused deterministic kernels of :mod:`.pisa_triton`, ``"cuda"``, their tcgen05
counterpart in :mod:`.pisa_cuda`, or ``"cuda_single"``, the single-pass variant of
the latter (faster; ``dq`` not bit-reproducible), all fed the same keep set and chunk
statistics), ``p_byte`` (``engine="triton"`` only: the byte-estimated P in the exact
half's ``dV`` product; the byte grid is taken relative to the merged lse because no
PiSA forward exposes a row max).

Layout ``[B, S, H, D]`` bf16, head_dim 128, non-causal, square, SM100/SM103 (where
the omni kernels and FA4's sparse backward run).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, ClassVar

import torch

from nunchux.attnbwd.backends.base import Capabilities, CoupledBackend
from nunchux.attnbwd.backends.fa4 import (
    KV_BLOCK,
    Q_BLOCK,
    FA4Backend,
    block_mask_to_bst,
    pad_rows,
)
from nunchux.attnbwd.spec import AttnSpec

__all__ = ["PisaBackend", "kept_to_block_mask", "pisa_attention", "pisa_select"]

TILE_Q, CHUNK_K = Q_BLOCK, KV_BLOCK  # PiSA gate tile x KV chunk == FA4's SM100 sparse block
_OMNI_PISA = "nunchux.omni.engine.substrate.attention.backends.pisa"


def _pisa_kernels() -> tuple[Any, Any]:
    """omni's ``(kernels, gate)`` modules, with the TMA allocator installed in this context.

    Triton keeps its allocator in a ``ContextVar`` (``triton.runtime._allocation``), so
    an allocator installed once per process is invisible to every other context: the
    non-reentrant activation checkpoint recomputes the forward on the autograd engine's
    thread, whose context still holds Triton's ``NullAllocator``, and the kernels fail
    with "no allocator was set". Installing whenever the current context has none is a
    ContextVar read per call and makes the recompute safe.
    """
    from nunchux.omni.engine.substrate.attention.backends.pisa import (  # noqa: PLC0415
        gate,
        kernels,
    )

    if _allocator_missing():
        kernels.install_tma_allocator()
    return kernels, gate


def _allocator_missing() -> bool:
    """``True`` unless Triton's allocator ContextVar holds a real allocator in this context.

    Falls back to ``True`` (install on every call) when Triton does not expose the
    ContextVar under the expected names.
    """
    try:
        from triton.runtime import _allocation  # noqa: PLC0415

        return isinstance(_allocation._allocator.get(), _allocation.NullAllocator)
    # Parenthesised on purpose: the benchmark runtime is Python 3.12.
    except (AttributeError, ImportError):  # fmt: skip
        return True


def _geometry(seq: int) -> tuple[int, int, int]:
    """``(N chunks, Tq tiles, Sp rows padded to a whole tile)`` for a sequence length."""
    n, tq = math.ceil(seq / CHUNK_K), math.ceil(seq / TILE_Q)
    return n, tq, tq * TILE_Q


# ---------------------------------------------------------------- selection


def kept_to_block_mask(kept: torch.Tensor, batch: int, heads: int, n_chunks: int) -> torch.Tensor:
    """Gate keep set ``[B*H, Tq, NS]`` int -> bool ``[B, H, Tq, N]``.

    Entries outside ``[0, N)`` are ignored (the gate pads with -1), duplicates are
    harmless.
    """
    rows, tq, _ = kept.shape
    mask = torch.zeros(rows, tq, n_chunks + 1, dtype=torch.bool, device=kept.device)
    idx = kept.long()
    safe = torch.where((idx >= 0) & (idx < n_chunks), idx, torch.full_like(idx, n_chunks))
    mask.scatter_(-1, safe, True)
    return mask[:, :, :n_chunks].view(batch, heads, tq, n_chunks)


def pisa_select(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    density: float,
    protected_ranges: Sequence[tuple[int, int]] = (),
) -> torch.Tensor:
    """The production keep set: chunk stats -> pooled scores -> protected band and top-k.

    Returns ``kept [B*H, Tq, NS]`` int32, sorted. Not differentiable by design.
    """
    kernels, gate = _pisa_kernels()
    with torch.no_grad():
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        kc, _vc, _h, bias = kernels.fused_chunk_reduce_nhd(k, v)
        score = kernels.pooled_scores(q, kc, bias, scale)
        protected = gate.protected_chunks(protected_ranges, q.shape[1])
        return gate.select_kept(score, density, protected=protected)


# ------------------------------------------------------------------ backend


class PisaBackend(CoupledBackend):
    """PiSA piecewise-sparse attention with the composite training backward."""

    name: ClassVar[str] = "pisa"
    description: ClassVar[str] = (
        "PiSA: omni gate + compensation kernels, FA4 block-sparse exact half (SM100/103)"
    )
    capabilities: ClassVar[Capabilities] = Capabilities(
        arches=frozenset({100, 103}),
        head_dims=frozenset({128}),
        dtypes=frozenset({torch.bfloat16}),
        requires=(_OMNI_PISA + ".kernels", "flash_attn.cute.interface"),
        causal=False,
        sparse=False,
        deterministic=False,
        gqa=False,
        square_only=True,
        coupled=True,
        extras=frozenset(
            {"density", "order", "kept", "protected_ranges", "chunk_stats", "engine", "p_byte"}
        ),
    )

    def __init__(self) -> None:
        self._fa4 = FA4Backend()
        self._triton: Any = None
        self._cuda: Any = None

    # ----------------------------------------------------------------- forward

    def forward(
        self, spec: AttnSpec, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kw: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(out, lse)`` with the merged (exact + virtual tokens) lse in nats."""
        out, lse, _state = self.forward_with_state(spec, q, k, v, **kw)
        return out, lse

    def forward_with_state(
        self,
        spec: AttnSpec,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        kept: torch.Tensor | None = None,
        order: int = 2,
        density: float = 0.5,
        protected_ranges: Sequence[tuple[int, int]] = (),
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
        """The forward plus the state its backward needs: ``(out, lse, (kept, kc, vc, h))``."""
        from flash_attn.cute.interface import flash_attn_func  # noqa: PLC0415

        kernels, gate = _pisa_kernels()
        scale = spec.effective_scale
        with torch.no_grad():
            q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
            B, S, H, D = q.shape
            N, Tq, Sp = _geometry(S)
            if kept is None:
                kept = pisa_select(q, k, v, scale, density, protected_ranges)
            kept = kept.to(device=q.device, dtype=torch.int32).contiguous()
            if kept.shape[:2] != (B * H, Tq):
                raise ValueError(
                    f"kept must be [B*H={B * H}, Tq={Tq}, NS]; got {tuple(kept.shape)}"
                )

            kc, vc, h, _bias = kernels.fused_chunk_reduce_nhd(k, v)  # [B,H,N,D] x2, [B*H,D,D]
            keep = kept_to_block_mask(kept, B, H, N)
            bst_fwd = block_mask_to_bst(keep)
            bst_bwd = block_mask_to_bst(keep.transpose(-1, -2).contiguous())

            # exact half on the kept blocks; q padded to whole 256-row tiles
            key = ("fwd", H, D, spec.dtype, False, True)  # same signature as FA4Backend's
            o_e, lse_e = FA4Backend._guarded(
                key,
                flash_attn_func,
                pad_rows(q, Sp),
                k,
                v,
                softmax_scale=scale,
                causal=False,
                block_sparse_tensors=bst_fwd,
                block_sparse_tensors_bwd=bst_bwd,
                return_lse=True,
            )  # o_e [B,Sp,H,D] bf16, lse_e [B,H,Sp] fp32 nats

            # virtual tokens for the skipped chunks, merged into out and lse
            comp_idx = gate.kept_for_compensation(kept, S)
            out, lse_m, _g = kernels.pisa_compensate(
                q,
                o_e[:, :S].contiguous(),
                lse_e[..., :S].contiguous(),
                kc,
                vc,
                h,
                comp_idx,
                scale,
                skv=S,
                real_tokens=S,
                order=order,
                emit_partial=True,
            )  # out [B,S,H,D] bf16; lse_m [B*H, S] fp32 merged, nats
        return out, lse_m.view(B, H, S), (kept, kc, vc, h)

    # ---------------------------------------------------------------- backward

    def backward(
        self,
        spec: AttnSpec,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        dout: torch.Tensor,
        lse: torch.Tensor,
        *,
        kept: torch.Tensor | None = None,
        order: int = 2,
        chunk_stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        engine: str = "fa4",
        p_byte: bool = False,
        **_gate_kw: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(dq, dk, dv)`` from the forward's ``(out, lse)`` and its keep set.

        ``density`` and ``protected_ranges`` are accepted and ignored (the keep set is
        already decided). Without ``chunk_stats`` the chunk statistics are recomputed
        with omni's reduce kernel; with them (captured production tensors, say) neither
        engine needs omni.
        ``engine="triton"`` hands the same tuple to :class:`.pisa_triton.PisaTritonBackend`
        and ``engine="cuda"`` / ``"cuda_single"`` to :class:`.pisa_cuda.PisaCudaBackend`
        (two passes over the kept block pairs, or one);
        ``p_byte`` (the Triton engine only) uses the byte-estimated P in the exact half's
        ``dv`` product, on a grid relative to the merged lse (no row max is available).
        """
        if kept is None:
            raise ValueError("the pisa backward needs the forward's keep set: pass kept=...")
        _check_engine(engine, p_byte)
        scale = spec.effective_scale
        with torch.no_grad():
            q, k, v, out, dout = (t.contiguous() for t in (q, k, v, out, dout))
            B, S, H, D = q.shape
            N, _Tq, _Sp = _geometry(S)
            kept = kept.to(device=q.device, dtype=torch.int32)
            if chunk_stats is None:  # omni's reduce kernel: the only omni call on this path
                kernels, _gate = _pisa_kernels()
                kc, vc, h, _bias = kernels.fused_chunk_reduce_nhd(k, v)
            else:
                kc, vc, h = chunk_stats
            if engine in ("triton", "cuda", "cuda_single"):
                return self._fused_backward(
                    engine, spec, q, k, v, out, dout, lse, kept, order, kc, vc, h, p_byte
                )
            keep = kept_to_block_mask(kept, B, H, N)

            # exact half: FA4's block-sparse backward with the FINAL out and the MERGED
            # lse; FA4Backend applies the 256-row padding the b25 kernel needs
            fa4_spec = replace(spec, sparse=True, extras=frozenset({"block_mask"}))
            dq_e, dk_e, dv_e = self._fa4.backward(
                fa4_spec, q, k, v, out, dout, lse, block_mask=keep
            )

            dq_c, dk_s, dv_s = self._compensation(
                q, k, v, out, dout, lse, keep, kc, vc, h, scale, order
            )
            dq = (dq_e.float() + dq_c.transpose(1, 2)).to(q.dtype)
            dk = (dk_e.float() + dk_s.transpose(1, 2)).to(q.dtype)
            dv = (dv_e.float() + dv_s.transpose(1, 2)).to(q.dtype)
        return dq, dk, dv

    def _fused_backward(
        self,
        engine: str,
        spec: AttnSpec,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        dout: torch.Tensor,
        lse: torch.Tensor,
        kept: torch.Tensor,
        order: int,
        kc: torch.Tensor,
        vc: torch.Tensor,
        h: torch.Tensor,
        p_byte: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The fused engines: omni's ``(kc, vc, h)`` as ``(kc, vc / L, h)``.

        ``engine="triton"`` runs :class:`.pisa_triton.PisaTritonBackend`, ``engine="cuda"``
        and ``"cuda_single"`` :class:`.pisa_cuda.PisaCudaBackend`. ``p_byte`` (Triton only)
        goes through without a ``rowmax`` (none of the PiSA forwards keeps one), so the
        Triton backend takes the byte grid relative to the merged lse.
        """
        B, S, H, D = q.shape
        hmat = h.reshape(B * H, D, D)
        if engine != "triton":  # the launch divides omni's chunk sums by the chunk lengths itself
            if self._cuda is None:
                from nunchux.attnbwd.backends.pisa_cuda import PisaCudaBackend  # noqa: PLC0415

                self._cuda = PisaCudaBackend()
            return self._cuda.backward(
                spec,
                q,
                k,
                v,
                out,
                dout,
                lse,
                kept=kept,
                order=order,
                chunk_stats=(kc, vc, hmat),
                v_sum=True,
                single_pass=engine == "cuda_single",
            )
        N = kc.shape[2]
        lens = torch.full((N,), float(CHUNK_K), device=q.device, dtype=torch.float32)
        lens[-1] = S - (N - 1) * CHUNK_K
        vbar = (vc.float() / lens.view(1, 1, N, 1)).to(vc.dtype)
        stats = (kc, vbar, hmat)
        if self._triton is None:
            from nunchux.attnbwd.backends.pisa_triton import PisaTritonBackend  # noqa: PLC0415

            self._triton = PisaTritonBackend()
        return self._triton.backward(
            spec,
            q,
            k,
            v,
            out,
            dout,
            lse,
            kept=kept,
            order=order,
            chunk_stats=stats,
            p_byte=p_byte,
        )

    @staticmethod
    def _compensation(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        dout: torch.Tensor,
        lse: torch.Tensor,
        keep: torch.Tensor,
        kc: torch.Tensor,
        vc: torch.Tensor,
        h: torch.Tensor,
        scale: float,
        order: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gradients through the virtual tokens and the chunk statistics, fp32 eager.

        Returns ``(dq_c, dk_s, dv_s)`` as ``[B, H, S, D]`` fp32 (see
        ``_pisa_reference.pisa_backward`` for the derivation).
        """
        B, S, H, D = q.shape
        N = kc.shape[2]
        f32 = torch.float32
        qf, kf, vf, dof, of = (t.transpose(1, 2).to(f32) for t in (q, k, v, dout, out))
        kcf = kc.to(f32)  # [B,H,N,D]
        lens = torch.full((N,), float(CHUNK_K), device=q.device, dtype=f32)
        lens[-1] = S - (N - 1) * CHUNK_K
        vbar = vc.to(f32) / lens.view(1, 1, N, 1)
        hf = h.to(f32).view(B, H, D, D)
        lse4 = lse.to(f32).view(B, H, S, 1)
        rt = float(S)
        rows = torch.arange(S, device=q.device)

        skipped = ~keep[:, :, rows // TILE_Q, :]  # [B,H,S,N]
        s_bar = scale * (qf @ kcf.transpose(-1, -2)) + torch.log(lens).view(1, 1, 1, N)
        s_bar = s_bar.masked_fill(~skipped, float("-inf"))
        pt = torch.exp(s_bar - lse4)  # [B,H,S,N] virtual-token probabilities
        dvec = (dof * of).sum(-1, keepdim=True)  # [B,H,S,1]
        dpt = dof @ vbar.transpose(-1, -2)
        if order >= 2:
            r = qf @ hf  # h^T q_i as rows
            dpt = dpt + (scale / rt) * (dof * r).sum(-1, keepdim=True)
        dz = pt * (dpt - dvec)
        dq_c = scale * (dz @ kcf)
        dkc = scale * (dz.transpose(-1, -2) @ qf)  # [B,H,N,D]
        dvbar = pt.transpose(-1, -2) @ dof  # [B,H,N,D]
        chunk_of = rows // CHUNK_K
        inv_len = (1.0 / lens)[chunk_of].view(1, 1, S, 1)
        dk_s = dkc[:, :, chunk_of] * inv_len
        dv_s = dvbar[:, :, chunk_of] * inv_len
        if order >= 2:
            gamma = pt.sum(-1, keepdim=True)  # [B,H,S,1]
            dq_c = dq_c + (scale / rt) * gamma * (dof @ hf.transpose(-1, -2))
            dh = (scale / rt) * ((gamma * qf).transpose(-1, -2) @ dof)  # [B,H,D,D]
            dk_s = dk_s + (vf - vbar[:, :, chunk_of]) @ dh.transpose(-1, -2)
            dv_s = dv_s + (kf - kcf[:, :, chunk_of]) @ dh
        return dq_c, dk_s, dv_s

    # --------------------------------------------------------------- autograd

    def attention(
        self, spec: AttnSpec, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kw: Any
    ) -> torch.Tensor:
        """Differentiable PiSA attention; the backward is this backend's own."""
        allowed = {"density", "order", "kept", "protected_ranges", "engine", "p_byte"}
        unknown = set(kw) - allowed
        if unknown:
            raise TypeError(f"pisa attention does not take {sorted(unknown)}")
        engine, p_byte = str(kw.get("engine", "fa4")), bool(kw.get("p_byte", False))
        _check_engine(engine, p_byte)  # fail at the forward call, not in the backward
        return _PisaFn.apply(
            q,
            k,
            v,
            kw.get("kept"),
            spec,
            self,
            int(kw.get("order", 2)),
            float(kw.get("density", 0.5)),
            tuple(kw.get("protected_ranges", ())),
            engine,
            p_byte,
        )


ENGINES = ("fa4", "triton", "cuda", "cuda_single")
"""The backward implementations of the coupled backend."""


def _check_engine(engine: str, p_byte: bool) -> None:
    """Validate the ``engine`` / ``p_byte`` combination."""
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {', '.join(map(repr, ENGINES))}, got {engine!r}")
    if p_byte and engine != "triton":
        raise ValueError("p_byte needs engine='triton'")


class _PisaFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, kept, spec, backend, order, density, protected, engine, p_byte):  # noqa: ANN001, ANN205, D102
        out, lse, (kept, kc, vc, h) = backend.forward_with_state(
            spec, q, k, v, kept=kept, order=order, density=density, protected_ranges=protected
        )
        ctx.save_for_backward(q, k, v, out, lse, kept, kc, vc, h)
        ctx.backend, ctx.spec, ctx.order = backend, spec, order
        ctx.engine, ctx.p_byte = engine, p_byte
        return out

    @staticmethod
    def backward(ctx, dout):  # noqa: ANN001, ANN205, D102
        q, k, v, out, lse, kept, kc, vc, h = ctx.saved_tensors
        dq, dk, dv = ctx.backend.backward(
            ctx.spec,
            q,
            k,
            v,
            out,
            dout.contiguous().to(q.dtype),
            lse,
            kept=kept,
            order=ctx.order,
            chunk_stats=(kc, vc, h),
            engine=ctx.engine,
            p_byte=ctx.p_byte,
        )
        return dq, dk, dv, None, None, None, None, None, None, None, None


def pisa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    density: float = 0.5,
    order: int = 2,
    kept: torch.Tensor | None = None,
    protected_ranges: Sequence[tuple[int, int]] = (),
    engine: str = "fa4",
    p_byte: bool = False,
) -> torch.Tensor:
    """Differentiable PiSA attention on ``[B, S, H, D]`` bf16 tensors.

    ``kept`` overrides the gate (tests share a keep set with the reference); otherwise
    the production gate selects at ``density``. ``engine`` picks the backward
    (``"fa4"`` composite, ``"triton"`` fused or ``"cuda"`` fused on tcgen05); ``p_byte``
    (Triton only) uses the byte-estimated P in the exact half's ``dv`` product. Equivalent to
    ``attention(q, k, v, backend="pisa", ...)``.
    """
    from nunchux.attnbwd.api import attention  # noqa: PLC0415

    return attention(
        q,
        k,
        v,
        scale=scale,
        backend="pisa",
        density=density,
        order=order,
        kept=kept,
        protected_ranges=protected_ranges,
        engine=engine,
        p_byte=p_byte,
    )
