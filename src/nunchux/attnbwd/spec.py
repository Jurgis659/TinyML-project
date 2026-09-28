# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""The attention problem description a backend is asked to support.

An :class:`AttnSpec` is built from the tensors once per call and handed to every
backend's ``not_supported_reasons``. It carries no tensors, so selection logic can be
tested on the CPU with an injected ``sm``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import torch

from nunchux.attnbwd.utils import default_scale, get_cuda_sm

__all__ = ["AttnSpec"]


@dataclass(frozen=True)
class AttnSpec:
    """Shape, dtype, device and mode of one attention call.

    Layout is ``[B, S, H, D]`` for q and ``[B, S_kv, H_kv, D]`` for k and v.
    """

    batch: int
    seq_q: int
    seq_kv: int
    heads: int
    heads_kv: int
    head_dim: int
    dtype: torch.dtype
    device_type: str
    sm: int | None
    causal: bool = False
    scale: float | None = None
    sparse: bool = False
    deterministic: bool = False
    extras: frozenset[str] = frozenset()

    @classmethod
    def from_tensors(
        cls,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        causal: bool = False,
        scale: float | None = None,
        sparse: bool = False,
        deterministic: bool = False,
        sm: int | None = None,
        extras: dict[str, Any] | None = None,
    ) -> AttnSpec:
        """Describe a call from its tensors; ``sm`` defaults to the device's capability."""
        if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
            raise ValueError(
                f"q, k, v must be [B, S, H, D]; got {tuple(q.shape)}, {tuple(k.shape)}, "
                f"{tuple(v.shape)}"
            )
        if k.shape != v.shape:
            raise ValueError(f"k and v must match; got {tuple(k.shape)} vs {tuple(v.shape)}")
        if q.shape[0] != k.shape[0] or q.shape[-1] != k.shape[-1]:
            raise ValueError(
                f"q and k must share batch and head_dim; got {tuple(q.shape)} vs {tuple(k.shape)}"
            )
        if not (q.dtype == k.dtype == v.dtype):
            raise ValueError(f"q, k, v dtypes differ: {q.dtype}, {k.dtype}, {v.dtype}")
        device_type = q.device.type
        if sm is None and device_type == "cuda":
            sm = get_cuda_sm(q.device)
        keys = frozenset(name for name, value in (extras or {}).items() if value is not None)
        return cls(
            batch=q.shape[0],
            seq_q=q.shape[1],
            seq_kv=k.shape[1],
            heads=q.shape[2],
            heads_kv=k.shape[2],
            head_dim=q.shape[3],
            dtype=q.dtype,
            device_type=device_type,
            sm=sm,
            causal=causal,
            scale=scale,
            sparse=sparse,
            deterministic=deterministic,
            extras=keys,
        )

    @property
    def square(self) -> bool:
        """Same query and key length."""
        return self.seq_q == self.seq_kv

    @property
    def gqa(self) -> bool:
        """Fewer KV heads than query heads."""
        return self.heads_kv != self.heads

    @property
    def effective_scale(self) -> float:
        """The scale a backend must apply: the caller's, or ``1/sqrt(D)``."""
        return self.scale if self.scale is not None else default_scale(self.head_dim)

    def with_sm(self, sm: int | None) -> AttnSpec:
        """Copy with another target architecture (used by ``explain(sm=...)`` and tests)."""
        return replace(self, sm=sm, device_type="cuda" if sm is not None else "cpu")
