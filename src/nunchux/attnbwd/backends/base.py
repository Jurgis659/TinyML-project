# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""The backend contract.

A backend declares what it can do (:class:`Capabilities`), answers
``not_supported_reasons(spec)`` with every reason it cannot serve a call, and
implements ``forward`` and/or ``backward`` on ``[B, S, H, D]`` tensors.

Contract shared by every forward and backward:

* ``out`` is ``[B, S, H, D]`` in the input dtype;
* ``lse`` is ``[B, H, S]`` fp32 in natural log units (``log sum_j exp(scale * q.k_j)``);
* a backward receives the same ``(q, k, v, out, lse)`` the forward produced and returns
  ``(dq, dk, dv)`` in the input dtype.

Because the tuple is the same for every pair, any forward can be combined with any
backward that supports the spec. Backends whose forward and backward cannot be
separated (they carry hidden state) derive from :class:`CoupledBackend` and provide
their own autograd Function.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from typing import Any, ClassVar

import torch

from nunchux.attnbwd.spec import AttnSpec

__all__ = ["Backend", "BackwardBackend", "Capabilities", "CoupledBackend", "ForwardBackend"]


@dataclass(frozen=True)
class Capabilities:
    """What a backend supports. Every field is a declared, testable limit."""

    arches: frozenset[int] | None = None
    """SM numbers (``major*10+minor``) the kernel runs on; ``None`` = any CUDA device."""
    device_types: frozenset[str] = frozenset({"cuda"})
    head_dims: frozenset[int] | None = None
    """Allowed head dims; ``None`` = any."""
    dtypes: frozenset[torch.dtype] = frozenset({torch.bfloat16, torch.float16})
    requires: tuple[str, ...] = ()
    """Importable modules the backend needs (probed with ``find_spec``, never imported)."""
    needs_cuda_ext: bool = False
    """Needs the compiled ``nunchux.attnbwd._C`` extension."""
    causal: bool = True
    sparse: bool = False
    """Accepts a block-sparse mask (``block_mask`` extra)."""
    deterministic: bool = False
    """Bit-reproducible run to run (no atomics), or honours ``deterministic=True``."""
    gqa: bool = True
    square_only: bool = False
    seq_multiple: int | None = None
    """Sequence length must be a multiple of this (``None`` = any)."""
    coupled: bool = False
    """Forward and backward cannot be separated."""
    extras: frozenset[str] = field(default_factory=frozenset)
    """Extra keyword arguments the backend understands (``p_byte``, ``rowmax`` ...)."""


class Backend:
    """Common behaviour: availability probe and capability checks."""

    name: ClassVar[str] = "abstract"
    description: ClassVar[str] = ""
    capabilities: ClassVar[Capabilities] = Capabilities()

    @classmethod
    def unavailable_reason(cls) -> str | None:
        """Why the backend cannot be constructed here (missing module, extension)."""
        for module in cls.capabilities.requires:
            try:
                found = importlib.util.find_spec(module) is not None
            except ModuleNotFoundError:  # a parent package is missing
                found = False
            if not found:
                return f"module {module!r} is not installed"
        if cls.capabilities.needs_cuda_ext:
            from nunchux.attnbwd import _ext  # noqa: PLC0415

            if not _ext.HAS_CUDA_EXT:
                return f"nunchux.attnbwd._C is not built ({_ext.EXT_ERROR})"
        return None

    @classmethod
    def is_available(cls) -> bool:
        """``True`` when :meth:`unavailable_reason` is ``None``."""
        return cls.unavailable_reason() is None

    @classmethod
    def not_supported_reasons(cls, spec: AttnSpec) -> list[str]:
        """Every reason this backend cannot serve ``spec`` (empty list = supported).

        Subclasses extend the list; they should call ``super()`` first so the generic
        checks come before the kernel-specific ones.
        """
        cap = cls.capabilities
        reasons: list[str] = []
        if spec.device_type not in cap.device_types:
            reasons.append(f"device {spec.device_type!r} not in {sorted(cap.device_types)}")
        if spec.device_type == "cuda" and cap.arches is not None:
            if spec.sm is None or spec.sm not in cap.arches:
                reasons.append(f"sm{spec.sm} not in {sorted(cap.arches)}")
        if cap.head_dims is not None and spec.head_dim not in cap.head_dims:
            reasons.append(f"head_dim {spec.head_dim} not in {sorted(cap.head_dims)}")
        if spec.dtype not in cap.dtypes:
            reasons.append(f"dtype {spec.dtype} not in {sorted(str(d) for d in cap.dtypes)}")
        if spec.causal and not cap.causal:
            reasons.append("causal not supported")
        if spec.sparse and not cap.sparse:
            reasons.append("block-sparse mask not supported")
        if spec.deterministic and not cap.deterministic:
            reasons.append("deterministic mode not supported")
        if spec.gqa and not cap.gqa:
            reasons.append(f"GQA (H={spec.heads}, H_kv={spec.heads_kv}) not supported")
        if cap.square_only and not spec.square:
            reasons.append(f"seq_q {spec.seq_q} != seq_kv {spec.seq_kv} (square only)")
        if cap.seq_multiple and (spec.seq_q % cap.seq_multiple or spec.seq_kv % cap.seq_multiple):
            reasons.append(f"sequence length must be a multiple of {cap.seq_multiple}")
        unknown = spec.extras - cap.extras
        if unknown:
            reasons.append(f"extras not understood: {sorted(unknown)}")
        return reasons


class ForwardBackend(Backend):
    """A backend that can run the forward and emit the ``(out, lse)`` contract."""

    def forward(
        self, spec: AttnSpec, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kw: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(out [B,S,H,D], lse [B,H,S] fp32 nats)`` without autograd."""
        raise NotImplementedError


class BackwardBackend(Backend):
    """A backend that computes ``(dq, dk, dv)`` from the saved forward tuple."""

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
        """Return ``(dq, dk, dv)`` in the input dtype."""
        raise NotImplementedError


class CoupledBackend(ForwardBackend, BackwardBackend):
    """Forward and backward inseparable: provides its own autograd entry point."""

    capabilities: ClassVar[Capabilities] = Capabilities(coupled=True)

    def attention(
        self, spec: AttnSpec, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kw: Any
    ) -> torch.Tensor:
        """Autograd-capable attention; the backward is this backend's own."""
        raise NotImplementedError
