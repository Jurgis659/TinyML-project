# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Gradients of the VC backward kernel back to the model's q, k, v: one pass per tensor.

The kernel returns gradients with respect to the decoded operands: ``Q^`` and ``K^`` are
Hadamard-rotated (``Q^`` also carries the folded softmax scale) and ``K^``, ``V`` are in the
value-guided order. :func:`finish_grads` undoes all three, per tensor, in one streaming kernel
that reads bf16 rows and writes bf16 rows at their original positions. It replaces the fp32
upcast, the scaling, the matmul, the downcast and the scatter of
:func:`nunchux.attnbwd.mxfp8_reference.core_to_input_grads`, which each sweep the tensor.

The rotation is a bf16 tensor-core product with fp32 accumulation. The Hadamard entries
``+-1/sqrt(hb)`` are exact in bf16 for ``hb`` a power of four, so the result is the fp32 matmul
up to summation order.
"""

from __future__ import annotations

import functools
import math

import torch
import triton
import triton.language as tl
from torch import Tensor

from nunchux.attnbwd import mxfp8_reference as mx

__all__ = ["finish_grads"]

BM = 64


@triton.jit
def _finish(
    X,
    OUT,
    PERM,
    M,
    S: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    GAIN: tl.constexpr,
    ROTATE: tl.constexpr,
    PERMUTE: tl.constexpr,
    ROWS: tl.constexpr,
):
    bh = tl.program_id(1)
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, D)
    live = rows < S
    x = tl.load(
        X + ((bh // H * S + rows[:, None]) * H + bh % H) * D + cols[None, :], live[:, None], 0.0
    )
    if ROTATE:
        m = tl.load(M + cols[:, None] * D + cols[None, :])
        x = (tl.dot(x, m) * GAIN).to(tl.bfloat16)
    if PERMUTE:
        rows = tl.load(PERM + bh * S + rows, live, 0)
    tl.store(
        OUT + ((bh // H * S + rows[:, None]) * H + bh % H) * D + cols[None, :], x, live[:, None]
    )


@functools.cache
def _unrotation(hb: int, width: int, device: torch.device) -> Tensor:
    """bf16 ``[width, width]``: ``H.T`` of order ``hb`` on every diagonal block."""
    assert math.log2(hb) % 2 == 0, "1/sqrt(hb) must be exact in bf16"
    block = mx.hadamard(hb, device, torch.float32).T
    return torch.block_diag(*[block] * (width // hb)).to(torch.bfloat16).contiguous()


def _apply(x: Tensor, pi: Tensor | None, gain: float, hb: int) -> Tensor:
    batch, seq, heads, width = x.shape
    out = torch.empty_like(x)
    _finish[(triton.cdiv(seq, BM), batch * heads)](
        x.contiguous(),
        out,
        x if pi is None else pi.contiguous(),
        _unrotation(hb, width, x.device) if hb else x,
        seq,
        heads,
        width,
        gain,
        hb > 0,
        pi is not None,
        BM,
        num_warps=4,
    )
    return out


def finish_grads(
    dqh: Tensor, dkh: Tensor, dvp: Tensor, pi: Tensor | None, *, scale: float, hb: int
) -> tuple[Tensor, Tensor, Tensor]:
    """``(dq, dk, dv)`` for the model's operands from the kernel's ``(dQ^, dK^, dV)``.

    Parameters
    ----------
    dqh, dkh, dvp : Tensor
        ``[B, S, H, 128]`` bf16 gradients from :func:`nunchux.attnbwd.backends.vc_cuda.launch`.
    pi : Tensor or None
        ``[B, H, S]`` the forward's value-guided order of K and V, or ``None``.
    scale : float
        The softmax scale folded into ``Q^``.
    hb : int
        Hadamard block of the q / k rotation (0: none).
    """
    assert dqh.dtype == dkh.dtype == dvp.dtype == torch.bfloat16
    dq = (
        _apply(dqh, None, scale * mx.LOG2E, hb)
        if hb
        else (dqh.float() * (scale * mx.LOG2E)).to(dqh.dtype)
    )
    dk = _apply(dkh, pi, 1.0, hb) if hb or pi is not None else dkh
    dv = _apply(dvp, pi, 1.0, 0) if pi is not None else dvp
    return dq, dk, dv
