# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""torch SDPA (flash kernel) backend: forward and a decoupled backward on any CUDA GPU.

Uses the aten ops directly so the backward can be run from a saved ``(out, lse)`` of
another backend: ``_scaled_dot_product_flash_attention`` returns the LSE in nats, and
``_scaled_dot_product_flash_attention_backward`` takes it back. Verified on torch
2.13+cu130 / sm103 against the SDPA autograd path.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch

from nunchux.attnbwd.backends.base import BackwardBackend, Capabilities, ForwardBackend
from nunchux.attnbwd.spec import AttnSpec

__all__ = ["SdpaBackend"]


class SdpaBackend(ForwardBackend, BackwardBackend):
    """aten flash-attention ops; the always-available CUDA fallback."""

    name: ClassVar[str] = "sdpa"
    description: ClassVar[str] = "torch aten flash SDPA (fwd + decoupled bwd), any CUDA arch"
    capabilities: ClassVar[Capabilities] = Capabilities(
        arches=None,
        head_dims=frozenset(range(8, 257, 8)),
        dtypes=frozenset({torch.bfloat16, torch.float16}),
        causal=True,
        sparse=False,
        deterministic=False,
        gqa=True,
    )

    @staticmethod
    def _hnd(t: torch.Tensor) -> torch.Tensor:
        return t.transpose(1, 2)

    def forward(
        self, spec: AttnSpec, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kw: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
            self._hnd(q),
            self._hnd(k),
            self._hnd(v),
            0.0,
            spec.causal,
            False,
            scale=spec.effective_scale,
        )
        return out.transpose(1, 2), lse.contiguous()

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
        seed = torch.zeros(2, dtype=torch.uint64, device=q.device)
        offset = torch.zeros((), dtype=torch.uint64, device=q.device)
        dq, dk, dv = torch.ops.aten._scaled_dot_product_flash_attention_backward(
            self._hnd(dout).contiguous(),
            self._hnd(q).contiguous(),
            self._hnd(k).contiguous(),
            self._hnd(v).contiguous(),
            self._hnd(out).contiguous(),
            lse.contiguous(),
            None,
            None,
            spec.seq_q,
            spec.seq_kv,
            0.0,
            spec.causal,
            seed,
            offset,
            scale=spec.effective_scale,
        )
        return dq.transpose(1, 2), dk.transpose(1, 2), dv.transpose(1, 2)
