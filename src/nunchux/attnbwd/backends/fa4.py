# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""FlashAttention-4 (``flash_attn.cute``) backend: dense and block-sparse, forward and backward.

The backward is ``flash_attn.cute.interface._flash_attn_bwd`` called directly with the
saved ``(out, lse)``, so it can serve a forward computed by any other backend, and the
``folded`` extra lets it consume operands that already carry ``scale * log2(e)`` (the
MXFP8 mode).

Block-sparse calls take a ``block_mask`` extra: a bool tensor ``[nq, nkv]`` or
``[B, H, nq, nkv]`` over (256 x 128) blocks, True = attend. Kept blocks go on FA4's
"full" list (no per-token masking) and the transposed pattern is built for the
backward.

Known flash-attn 4.0.0b25 bug, worked around here: the SM100 sparse backward
corrupts dk/dv when ``seq_q`` is not a multiple of 256 (the trailing half-empty sparse
Q block leaks into the accumulation). Sparse backwards therefore zero-pad q, out and
dout to a multiple of 256 (lse gets a finite pad) and slice dq. Padded rows have
dout = 0 and contribute nothing to dk/dv.
"""

from __future__ import annotations

import math
import threading
from typing import Any, ClassVar

import torch
import torch.nn.functional as F  # noqa: N812 - the torch idiom

from nunchux.attnbwd.backends.base import BackwardBackend, Capabilities, ForwardBackend
from nunchux.attnbwd.spec import AttnSpec
from nunchux.attnbwd.utils import LOG2E

__all__ = ["FA4Backend", "Q_BLOCK", "KV_BLOCK", "block_mask_to_bst", "pad_rows"]

Q_BLOCK, KV_BLOCK = 256, 128  # the SM100 sparse block; also PiSA's (tile, chunk) geometry

_JIT_LOCK = threading.Lock()
_WARMED: set[tuple] = set()


# ------------------------------------------------------------- sparse metadata


def _cnt_idx(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[B,H,rows,cols] bool -> (cnt [B,H,rows] int32, idx [B,H,rows,max] int32), ascending."""
    cnt = mask.sum(-1, dtype=torch.int32)
    max_cnt = max(int(cnt.max()), 1)
    order = torch.argsort(~mask, dim=-1, stable=True)
    idx = order[..., :max_cnt].to(torch.int32)
    slot = torch.arange(max_cnt, device=mask.device).view(1, 1, 1, -1)
    idx = torch.where(slot < cnt.unsqueeze(-1), idx, torch.zeros_like(idx))
    return cnt.contiguous(), idx.contiguous()


def block_mask_to_bst(mask: torch.Tensor) -> Any:
    """Kept-block mask [B,H,rows,cols] -> ``BlockSparseTensorsTorch`` with kept blocks on the
    FULL list and the mask list explicit but empty (both lists must exist; ``None`` crashes
    the cute trace)."""
    from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch  # noqa: PLC0415

    cnt, idx = _cnt_idx(mask)
    return BlockSparseTensorsTorch(
        mask_block_cnt=torch.zeros_like(cnt),
        mask_block_idx=torch.zeros(*cnt.shape, 1, dtype=torch.int32, device=mask.device),
        full_block_cnt=cnt,
        full_block_idx=idx,
        block_size=(Q_BLOCK, KV_BLOCK),
    )


def _normalize_block_mask(
    block_mask: torch.Tensor, spec: AttnSpec, device: torch.device
) -> torch.Tensor:
    nq, nkv = math.ceil(spec.seq_q / Q_BLOCK), math.ceil(spec.seq_kv / KV_BLOCK)
    m = block_mask.to(device=device, dtype=torch.bool)
    if m.dim() == 2:
        m = m.view(1, 1, *m.shape).expand(spec.batch, spec.heads, *m.shape)
    if m.shape != (spec.batch, spec.heads, nq, nkv):
        raise ValueError(
            f"block_mask must be [{nq}, {nkv}] or [{spec.batch}, {spec.heads}, {nq}, {nkv}] "
            f"for blocks ({Q_BLOCK}, {KV_BLOCK}); got {tuple(block_mask.shape)}"
        )
    return m.contiguous()


def pad_rows(x: torch.Tensor, rows: int, value: float = 0.0) -> torch.Tensor:
    """Pad dim 1 of ``[B, S, ...]`` up to ``rows``."""
    if x.shape[1] == rows:
        return x
    pad = [0, 0] * (x.dim() - 2) + [0, rows - x.shape[1]]
    return F.pad(x, pad, value=value)


# --------------------------------------------------------------------- backend


class FA4Backend(ForwardBackend, BackwardBackend):
    """FlashAttention-4 cute-DSL kernels (Hopper and Blackwell)."""

    name: ClassVar[str] = "fa4"
    description: ClassVar[str] = "flash_attn.cute dense + block-sparse (SM90/100/103/120)"
    capabilities: ClassVar[Capabilities] = Capabilities(
        arches=frozenset({90, 100, 103, 120}),
        head_dims=frozenset({64, 96, 128, 192, 256}),
        dtypes=frozenset({torch.bfloat16, torch.float16}),
        requires=("flash_attn.cute.interface",),
        causal=True,
        sparse=True,
        deterministic=True,
        gqa=True,
        extras=frozenset({"block_mask", "folded"}),
    )

    @classmethod
    def not_supported_reasons(cls, spec: AttnSpec) -> list[str]:
        reasons = super().not_supported_reasons(spec)
        if spec.sm is not None and spec.sm // 10 == 12:
            if spec.sparse:
                reasons.append("block sparsity backward is not supported on SM 12.x")
            if spec.deterministic:
                reasons.append("deterministic backward is not supported on SM 12.x")
        if spec.sparse and spec.causal:
            reasons.append("block-sparse + causal not supported together")
        return reasons

    # ----------------------------------------------------------------- helpers

    @staticmethod
    def _scale(spec: AttnSpec, kw: dict[str, Any]) -> float:
        # ``folded``: q already carries scale*log2(e), so the kernel must apply 1/log2(e)
        return 1.0 / LOG2E if kw.get("folded") else spec.effective_scale

    @staticmethod
    def _guarded(key: tuple, fn: Any, *args: Any, **kwargs: Any) -> Any:
        """Serialise the first cute-DSL compile per signature (not thread-safe)."""
        if key in _WARMED:
            return fn(*args, **kwargs)
        with _JIT_LOCK:
            result = fn(*args, **kwargs)
            _WARMED.add(key)
        return result

    def _sparse_meta(
        self, spec: AttnSpec, kw: dict[str, Any], device: torch.device
    ) -> tuple[Any, Any] | None:
        block_mask = kw.get("block_mask")
        if block_mask is None:
            return None
        keep = _normalize_block_mask(block_mask, spec, device)
        return block_mask_to_bst(keep), block_mask_to_bst(keep.transpose(-1, -2).contiguous())

    # ----------------------------------------------------------------- forward

    def forward(
        self, spec: AttnSpec, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kw: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from flash_attn.cute.interface import flash_attn_func  # noqa: PLC0415

        meta = self._sparse_meta(spec, kw, q.device)
        key = ("fwd", spec.heads, spec.head_dim, spec.dtype, spec.causal, meta is not None)
        out, lse = self._guarded(
            key,
            flash_attn_func,
            q,
            k,
            v,
            softmax_scale=self._scale(spec, kw),
            causal=spec.causal,
            block_sparse_tensors=meta[0] if meta else None,
            block_sparse_tensors_bwd=meta[1] if meta else None,
            return_lse=True,
        )
        return out, lse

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
        **kw: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from flash_attn.cute.interface import _flash_attn_bwd  # noqa: PLC0415

        meta = self._sparse_meta(spec, kw, q.device)
        q, k, v, out, dout = (t.contiguous() for t in (q, k, v, out, dout))
        lse = lse.contiguous()
        seq = spec.seq_q
        if meta is not None:
            # flash-attn 4.0.0b25: sparse dk/dv are wrong unless seq_q % 256 == 0 (see module doc)
            rows = math.ceil(seq / Q_BLOCK) * Q_BLOCK
            q, out, dout = pad_rows(q, rows), pad_rows(out, rows), pad_rows(dout, rows)
            if rows != seq:
                lse = F.pad(lse, (0, rows - seq), value=0.0)
        key = (
            "bwd",
            spec.heads,
            spec.head_dim,
            spec.dtype,
            spec.causal,
            meta is not None,
            spec.deterministic,
        )
        dq, dk, dv = self._guarded(
            key,
            _flash_attn_bwd,
            q,
            k,
            v,
            out,
            dout,
            lse,
            softmax_scale=self._scale(spec, kw),
            causal=spec.causal,
            deterministic=spec.deterministic,
            block_sparse_tensors=meta[1] if meta else None,
        )
        return dq[:, :seq], dk, dv
