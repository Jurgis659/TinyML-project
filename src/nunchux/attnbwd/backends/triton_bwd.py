# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""The Triton backward backend, exposed as the custom op ``nunchux_attnbwd::triton_bwd``.

Two modes share one kernel:

* plain: ``q`` is an ordinary bf16 tensor; the wrapper folds ``scale * log2(e)`` into a
  bf16 copy, runs the core kernel and scales dq back;
* ``folded=True`` (the MXFP8 mode): ``q`` already carries the fold (the decoded Q̂), and
  the core gradients are returned as they are; the caller applies the fold and the
  Hadamard transpose.

The row term uses the CUDA extension's ``bwd_preprocess`` when it is built and
``preprocess`` is ``"auto"`` or ``"cuda"``, else the Triton preprocess.
"""

from __future__ import annotations

import warnings
from typing import Any, ClassVar

import torch

from nunchux.attnbwd.backends.base import BackwardBackend, Capabilities
from nunchux.attnbwd.spec import AttnSpec
from nunchux.attnbwd.utils import LOG2E

__all__ = ["TritonBackend", "triton_bwd"]


def _delta(out: torch.Tensor, dout: torch.Tensor, preprocess: str) -> torch.Tensor | None:
    from nunchux.attnbwd import _ext  # noqa: PLC0415

    if preprocess == "triton":
        return None
    if preprocess in ("auto", "cuda"):
        if _ext.HAS_CUDA_EXT:
            from nunchux.attnbwd.ops import bwd_preprocess  # noqa: PLC0415

            return bwd_preprocess(out, dout).reshape(-1, out.shape[1])
        if preprocess == "cuda":
            raise RuntimeError(
                f"preprocess='cuda' requested but the extension is unavailable: {_ext.EXT_ERROR}"
            )
        return None
    raise ValueError(f"preprocess must be 'auto', 'triton' or 'cuda', got {preprocess!r}")


@torch.library.custom_op("nunchux_attnbwd::triton_bwd", mutates_args=())
def triton_bwd(
    q_hat: torch.Tensor,
    k_hat: torch.Tensor,
    v_hat: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    rowmax: torch.Tensor | None,
    p_byte: bool,
    beta: float,
    preprocess: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Core gradients on folded operands (see :mod:`.triton_kernels`)."""
    from nunchux.attnbwd.backends.triton_kernels import triton_core_backward  # noqa: PLC0415

    return triton_core_backward(
        q_hat,
        k_hat,
        v_hat,
        out,
        dout,
        lse,
        p_byte=p_byte,
        beta=beta,
        rowmax=rowmax,
        delta=_delta(out, dout, preprocess),
    )


@triton_bwd.register_fake
def _(q_hat, k_hat, v_hat, out, dout, lse, rowmax, p_byte, beta, preprocess):  # noqa: ANN001, ANN202
    return torch.empty_like(q_hat), torch.empty_like(k_hat), torch.empty_like(v_hat)


class TritonBackend(BackwardBackend):
    """Deterministic Triton backward (D = 128, square, non-causal); any CUDA arch."""

    name: ClassVar[str] = "triton"
    description: ClassVar[str] = "Triton FA2-style backward, no atomics; MXFP8 byte-P mode"
    capabilities: ClassVar[Capabilities] = Capabilities(
        arches=None,
        head_dims=frozenset({128}),
        dtypes=frozenset({torch.bfloat16}),
        requires=("triton",),
        causal=False,
        sparse=False,
        deterministic=True,
        gqa=False,
        square_only=True,
        extras=frozenset({"folded", "p_byte", "beta", "rowmax", "preprocess"}),
    )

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
        folded = bool(kw.get("folded", False))
        fold = spec.effective_scale * LOG2E
        q_hat = q if folded else (q.float() * fold).to(q.dtype)
        rowmax = kw.get("rowmax")
        if kw.get("p_byte", False) and rowmax is None:
            warnings.warn(
                "triton: p_byte=True without rowmax takes the byte grid relative to the lse, "
                "which is not the forward's byte grid; pass rowmax or leave p_byte off",
                stacklevel=2,
            )
        dq, dk, dv = triton_bwd(
            q_hat,
            k,
            v,
            out,
            dout,
            lse,
            rowmax.contiguous() if rowmax is not None else None,
            bool(kw.get("p_byte", False)),
            float(kw.get("beta", -0.35)),
            str(kw.get("preprocess", "auto")),
        )
        if not folded:
            dq = (dq.float() * fold).to(q.dtype)
        return dq, dk, dv
