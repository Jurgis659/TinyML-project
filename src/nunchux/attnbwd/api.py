# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Public API: attention with independently selectable forward and backward backends.

Resolution order for a backend name, highest first: the call's argument,
:func:`use_backend` (innermost), :func:`set_default_backend`, the environment
(``NUNCHUX_ATTNBWD_BACKEND`` for the backward, ``NUNCHUX_ATTNBWD_FWD_BACKEND`` for
the forward), and finally ``"auto"``.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import torch

from nunchux.attnbwd.backends.base import CoupledBackend, ForwardBackend
from nunchux.attnbwd.registry import Kind, backend_names, get_backend
from nunchux.attnbwd.select import AUTO, BackendSelectionError, matrix, render, resolve
from nunchux.attnbwd.spec import AttnSpec
from nunchux.attnbwd.utils import get_cuda_sm

__all__ = [
    "BackendInfo",
    "BackendSelectionError",
    "attention",
    "attention_backward",
    "explain",
    "get_cuda_sm",
    "list_backends",
    "set_default_backend",
    "use_backend",
]

ENV_BWD = "NUNCHUX_ATTNBWD_BACKEND"
ENV_FWD = "NUNCHUX_ATTNBWD_FWD_BACKEND"

_DEFAULTS: dict[Kind, str | None] = {"fwd": None, "bwd": None}
_CONTEXT: contextvars.ContextVar[tuple[str | None, str | None]] = contextvars.ContextVar(
    "nunchux_attnbwd_backend", default=(None, None)
)


def set_default_backend(fwd: str | None = None, bwd: str | None = None) -> None:
    """Process-wide defaults (``None`` leaves a kind unchanged; ``"auto"`` resets it)."""
    if fwd is not None:
        _DEFAULTS["fwd"] = None if fwd == AUTO else fwd
    if bwd is not None:
        _DEFAULTS["bwd"] = None if bwd == AUTO else bwd


@contextlib.contextmanager
def use_backend(fwd: str | None = None, bwd: str | None = None) -> Iterator[None]:
    """Select backends for the calls inside the block (nestable, thread-safe)."""
    outer_fwd, outer_bwd = _CONTEXT.get()
    token = _CONTEXT.set(
        (fwd if fwd is not None else outer_fwd, bwd if bwd is not None else outer_bwd)
    )
    try:
        yield
    finally:
        _CONTEXT.reset(token)


def effective_name(explicit: str | None, kind: Kind) -> str:
    """Apply the resolution order and return a backend name or ``"auto"``."""
    if explicit is not None:
        return explicit
    ctx_fwd, ctx_bwd = _CONTEXT.get()
    ctx = ctx_fwd if kind == "fwd" else ctx_bwd
    if ctx is not None:
        return ctx
    if _DEFAULTS[kind] is not None:
        return _DEFAULTS[kind]  # type: ignore[return-value]
    env = os.environ.get(ENV_FWD if kind == "fwd" else ENV_BWD)
    if env:
        return env
    return AUTO


@dataclass(frozen=True)
class BackendInfo:
    """One registered backend as seen by :func:`list_backends`."""

    name: str
    kind: str
    available: bool
    reason: str | None
    description: str
    arches: tuple[int, ...] | None


def list_backends(kind: Kind = "bwd") -> list[BackendInfo]:
    """Every registered backend of ``kind`` with its availability on this machine."""
    infos = []
    for name in backend_names(kind):
        try:
            b = get_backend(name, kind)
        except (ImportError, OSError) as err:
            infos.append(BackendInfo(name, kind, False, f"import failed: {err}", "", None))
            continue
        cap = b.capabilities
        infos.append(
            BackendInfo(
                name,
                kind,
                b.is_available(),
                b.unavailable_reason(),
                b.description,
                tuple(sorted(cap.arches)) if cap.arches is not None else None,
            )
        )
    return infos


def explain(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    kind: Kind = "bwd",
    sm: int | None = None,
    causal: bool = False,
    scale: float | None = None,
    sparse: bool = False,
    deterministic: bool = False,
    backend: str | None = None,
) -> str:
    """The selection matrix for this call, with the backend ``auto`` would pick marked.

    ``sm`` overrides the device's architecture so the matrix for another GPU can be
    inspected from anywhere.
    """
    spec = AttnSpec.from_tensors(
        q, k, v, causal=causal, scale=scale, sparse=sparse, deterministic=deterministic, sm=sm
    )
    if sm is not None:
        spec = spec.with_sm(sm)
    name = effective_name(backend, kind)
    chosen: str | None
    try:
        chosen = resolve(name, spec, kind).name
    except BackendSelectionError:
        chosen = None
    return render(matrix(spec, kind, chosen=chosen), spec, kind)


# ------------------------------------------------------------------ calls


def attention_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    *,
    scale: float | None = None,
    causal: bool = False,
    backend: str | None = None,
    deterministic: bool = False,
    **kw: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one backward backend on the saved forward tuple and return ``(dq, dk, dv)``.

    ``kw`` carries backend-specific extras (``block_mask`` for FA4's sparse path,
    ``p_byte``/``rowmax``/``preprocess`` for the Triton backend); a backend that does
    not understand an extra rejects the call.
    """
    spec = AttnSpec.from_tensors(
        q,
        k,
        v,
        causal=causal,
        scale=scale,
        sparse="block_mask" in kw,
        deterministic=deterministic,
        extras=kw,
    )
    b = resolve(effective_name(backend, "bwd"), spec, "bwd")
    return b.backward(spec, q, k, v, out, dout, lse, **kw)  # type: ignore[attr-defined]


class _AttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, fwd_name, bwd_name, spec, kw):  # noqa: ANN001, ANN205, D102
        fwd = resolve(fwd_name, spec, "fwd")
        out, lse = fwd.forward(spec, q, k, v, **kw)  # type: ignore[attr-defined]
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.bwd_name, ctx.spec, ctx.kw = bwd_name, spec, kw
        return out

    @staticmethod
    def backward(ctx, dout):  # noqa: ANN001, ANN205, D102
        q, k, v, out, lse = ctx.saved_tensors
        bwd = resolve(ctx.bwd_name, ctx.spec, "bwd")
        dq, dk, dv = bwd.backward(ctx.spec, q, k, v, out, dout.contiguous(), lse, **ctx.kw)  # type: ignore[attr-defined]
        return dq, dk, dv, None, None, None, None


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    causal: bool = False,
    backend: str | None = None,
    bwd_backend: str | None = None,
    deterministic: bool = False,
    **kw: Any,
) -> torch.Tensor:
    """Attention ``[B, S, H, D] -> [B, S, H, D]`` with autograd.

    ``backend`` selects the forward (and, when ``bwd_backend`` is not given, the backward
    if that backend has one); ``bwd_backend`` selects the backward independently. Either
    may be a name or ``"auto"``. Coupled backends (``pisa``) ignore ``bwd_backend``.
    """
    spec = AttnSpec.from_tensors(
        q,
        k,
        v,
        causal=causal,
        scale=scale,
        sparse="block_mask" in kw,
        deterministic=deterministic,
        extras=kw,
    )
    fwd_name = effective_name(backend, "fwd")
    fwd = resolve(fwd_name, spec, "fwd")
    if isinstance(fwd, CoupledBackend):
        if bwd_backend is not None and bwd_backend not in (AUTO, fwd.name):
            raise BackendSelectionError(
                f"{fwd.name!r} is a coupled backend; its backward cannot be replaced by "
                f"{bwd_backend!r}"
            )
        return fwd.attention(spec, q, k, v, **kw)
    if bwd_backend is None:
        # same backend for the backward when it has one, else the resolution order
        bwd_name = fwd.name if fwd.name in backend_names("bwd") and backend is not None else None
        bwd_name = effective_name(bwd_name, "bwd")
    else:
        bwd_name = bwd_backend
    # validate the backward now so a bad choice fails at the forward call, not later
    resolve(bwd_name, spec, "bwd")
    if not isinstance(fwd, ForwardBackend):  # a bwd-only backend registered as fwd by mistake
        raise BackendSelectionError(f"{fwd.name!r} has no forward implementation")
    return _AttentionFn.apply(q, k, v, fwd.name, bwd_name, spec, kw)
