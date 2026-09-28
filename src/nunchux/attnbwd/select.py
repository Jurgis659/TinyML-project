# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Backend selection: priority tables per architecture and the resolution matrix.

``auto`` walks the priority list for the spec's architecture and takes the first
backend that is installed and reports no reason against the spec. An explicit name is
never replaced: if it is unavailable or unsupported the call fails with the full
matrix, so a training run cannot silently switch kernels.
"""

from __future__ import annotations

from dataclasses import dataclass

from nunchux.attnbwd.backends.base import Backend
from nunchux.attnbwd.registry import Kind, backend_names, get_backend
from nunchux.attnbwd.spec import AttnSpec
from nunchux.attnbwd.utils import sm_family, sm_name

__all__ = ["AUTO", "BackendSelectionError", "Row", "candidates", "matrix", "resolve"]

AUTO = "auto"

# Priority per target. Keys: exact SM, then SM family (100 covers 100..109), then
# "cuda" (any other CUDA device), then "cpu". FA4 refuses sparse/deterministic on
# sm120 through its own capabilities, so the same order works there.
PRIORITY: dict[Kind, dict[int | str, tuple[str, ...]]] = {
    "bwd": {
        100: ("fa4", "triton", "sdpa", "reference"),
        103: ("fa4", "triton", "sdpa", "reference"),
        120: ("fa4", "triton", "sdpa", "reference"),
        90: ("fa4", "triton", "sdpa", "reference"),
        "cuda": ("sdpa", "triton", "reference"),
        "cpu": ("reference",),
    },
    "fwd": {
        100: ("fa4", "sdpa", "reference"),
        103: ("fa4", "sdpa", "reference"),
        120: ("fa4", "sdpa", "reference"),
        90: ("fa4", "sdpa", "reference"),
        "cuda": ("sdpa", "reference"),
        "cpu": ("reference",),
    },
}


class BackendSelectionError(RuntimeError):
    """No backend could serve the call; the message carries the full matrix."""


@dataclass(frozen=True)
class Row:
    """One line of the selection matrix."""

    name: str
    available: bool
    reasons: tuple[str, ...]
    chosen: bool = False

    @property
    def supported(self) -> bool:
        """Installed and no reason against the spec."""
        return self.available and not self.reasons


def candidates(kind: Kind, spec: AttnSpec) -> tuple[str, ...]:
    """The ordered names ``auto`` will try for ``spec``."""
    table = PRIORITY[kind]
    if spec.device_type != "cuda" or spec.sm is None:
        return table["cpu"]
    if spec.sm in table:
        return table[spec.sm]
    fam = sm_family(spec.sm)
    if fam in table:
        return table[fam]
    return table["cuda"]


def _row(name: str, kind: Kind, spec: AttnSpec) -> Row:
    try:
        backend = get_backend(name, kind)
    except KeyError:
        return Row(name, False, ("not registered",))
    except (ImportError, OSError) as err:
        return Row(name, False, (f"import failed: {err}",))
    reason = backend.unavailable_reason()
    if reason is not None:
        return Row(name, False, (reason,))
    return Row(name, True, tuple(backend.not_supported_reasons(spec)))


def matrix(spec: AttnSpec, kind: Kind, *, chosen: str | None = None) -> list[Row]:
    """Every registered backend of ``kind`` with its verdict for ``spec``.

    Candidates for the spec's architecture come first in priority order, then the
    remaining registered backends alphabetically.
    """
    order = list(candidates(kind, spec))
    order += sorted(n for n in backend_names(kind) if n not in order)
    rows = [_row(n, kind, spec) for n in order]
    return [Row(r.name, r.available, r.reasons, r.name == chosen) for r in rows]


def resolve(name: str, spec: AttnSpec, kind: Kind) -> Backend:
    """Return the backend for ``name`` (or the first supported candidate for ``auto``)."""
    if name == AUTO:
        for cand in candidates(kind, spec):
            row = _row(cand, kind, spec)
            if row.supported:
                return get_backend(cand, kind)
        raise BackendSelectionError(
            f"no {kind} backend can serve this call on {sm_name(spec.sm)}\n"
            + render(matrix(spec, kind), spec, kind)
        )
    row = _row(name, kind, spec)
    if row.supported:
        return get_backend(name, kind)
    raise BackendSelectionError(
        f"{kind} backend {name!r} cannot serve this call: {'; '.join(row.reasons)}\n"
        + render(matrix(spec, kind), spec, kind)
    )


def render(rows: list[Row], spec: AttnSpec, kind: Kind) -> str:
    """Plain-text matrix (also used by :func:`nunchux.attnbwd.explain`)."""
    head = (
        f"{kind} backends for {sm_name(spec.sm)} B={spec.batch} S={spec.seq_q}x{spec.seq_kv} "
        f"H={spec.heads} D={spec.head_dim} {spec.dtype}"
        f"{' causal' if spec.causal else ''}{' sparse' if spec.sparse else ''}"
        f"{' deterministic' if spec.deterministic else ''}"
    )
    lines = [head]
    width = max((len(r.name) for r in rows), default=8)
    for r in rows:
        mark = "->" if r.chosen else "  "
        if not r.available:
            verdict = "unavailable: " + "; ".join(r.reasons)
        elif r.reasons:
            verdict = "unsupported: " + "; ".join(r.reasons)
        else:
            verdict = "ok"
        lines.append(f"{mark} {r.name:<{width}}  {verdict}")
    return "\n".join(lines)
