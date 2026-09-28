# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""The native CUDA backward backend (placeholder).

The compiled extension ships two building blocks today, ``bwd_preprocess`` and
``mxfp8_decode`` (see :mod:`nunchux.attnbwd.ops`); the fused attention backward
itself is not written yet. The backend is registered so ``list_backends`` and
``explain`` show it with its declared limits and the reason it is never chosen.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch

from nunchux.attnbwd.backends.base import BackwardBackend, Capabilities
from nunchux.attnbwd.spec import AttnSpec

__all__ = ["CudaBackend"]

NOT_IMPLEMENTED = (
    "full CUDA attention backward not implemented yet "
    "(extension ships bwd_preprocess and mxfp8_decode)"
)


class CudaBackend(BackwardBackend):
    """Native CUDA backward: declared for sm_90 / sm_100 / sm_103 / sm_120, D = 128."""

    name: ClassVar[str] = "cuda"
    description: ClassVar[str] = "nunchux-attnbwd CUDA extension (fused backward pending)"
    capabilities: ClassVar[Capabilities] = Capabilities(
        arches=frozenset({90, 100, 103, 120}),
        head_dims=frozenset({128}),
        needs_cuda_ext=True,
        square_only=True,
        causal=False,
    )

    @classmethod
    def not_supported_reasons(cls, spec: AttnSpec) -> list[str]:
        """The generic checks, then the one reason that always applies for now."""
        reasons = super().not_supported_reasons(spec)
        reasons.append(NOT_IMPLEMENTED)
        return reasons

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
        """Not available yet; ``not_supported_reasons`` keeps ``auto`` away from it."""
        raise NotImplementedError(NOT_IMPLEMENTED)
