# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""VC-Attention forward on decoded operands as one streaming Triton kernel.

The same numbers as :func:`nunchux.attnbwd.vc.forward_model` without its dense ``[Sq, Sk]``
fp64 matrices: a program holds 32 query rows and walks the keys 32 at a time (one ExpCast
group), so memory stays ``O(S)``. Scores and the two value products accumulate in fp32 on the
bf16 tensor core, where the model uses fp64; the two agree to fp32 rounding except where that
rounding moves a score across a byte boundary or a group maximum across an integer.

This is a bf16 kernel, not an FP8 one: it removes the forward model's cost, not FA4's lead.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice

__all__ = ["forward_triton"]

GROUP = 32
ROWS = 128


@triton.jit
def _offset(bh, seq, rows, cols, H: tl.constexpr, D: tl.constexpr):
    return ((bh // H * seq + rows[:, None]) * H + bh % H) * D + cols[None, :]


@triton.jit
def _forward(
    Q,
    K,
    R,
    MU,
    O,
    LSE,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    SMOOTH: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    bh = tl.program_id(1)
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.arange(0, D)
    q = tl.load(Q + _offset(bh, NQ, rows, cols, H, D), rows[:, None] < NQ, 0.0)
    # Accumulators carry the factor 2^-(top - 7): top is the largest group ceiling seen so far.
    top = tl.full((BM,), -1.0e30, tl.float32)
    den = tl.full((BM,), 0.0, tl.float32)
    num = tl.full((BM, D), 0.0, tl.float32)
    for tile in tl.range(0, triton.cdiv(NK, BN)):
        keys = tile * BN + tl.arange(0, BN)
        live = keys[None, :] < NK
        offset = _offset(bh, NK, keys, cols, H, D)
        k = tl.load(K + offset, keys[:, None] < NK, 0.0)
        r = tl.load(R + offset, keys[:, None] < NK, 0.0)
        s2 = tl.dot(q, tl.trans(k))
        ceil = tl.ceil(tl.max(tl.where(live, s2, -1.0e30), axis=1))
        t = 8.0 * s2 + (8.0 * (7.0 - ceil) + 55.65)[:, None]
        byte = tl.minimum(tl.maximum(libdevice.rint(tl.where(live, t, 0.0)), 0.0), 255.0)
        w = byte.to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
        new_top = tl.maximum(top, ceil)
        keep = tl.exp2(top - new_top)
        gain = tl.exp2(ceil - new_top)
        mass = gain * tl.sum(w.to(tl.float32), axis=1)
        num = num * keep[:, None] + gain[:, None] * tl.dot(w, r)
        if SMOOTH:
            mean_offset = (
                (bh // H * triton.cdiv(NK, BLOCK) + tile * BN // BLOCK) * H + bh % H
            ) * D
            num += mass[:, None] * tl.load(MU + mean_offset + cols).to(tl.float32)[None, :]
        den = den * keep + mass
        top = new_top
    tl.store(O + _offset(bh, NQ, rows, cols, H, D), num / den[:, None], rows[:, None] < NQ)
    tl.store(LSE + bh * NQ + rows, tl.log(den) + (top - 7.0) * 0.6931471805599453, rows < NQ)


def forward_triton(qh: Tensor, kh: Tensor, rh: Tensor, mu: Tensor | None) -> tuple[Tensor, Tensor]:
    """The VC forward on decoded bf16 operands: ``(out [B, Sq, H, 128] fp32, lse [B, H, Sq])``.

    Parameters
    ----------
    qh, kh, rh : Tensor
        ``[B, S, H, 128]`` bf16 decoded ``Q^``, ``K^`` and value residual ``R^``.
    mu : Tensor or None
        ``[B, NK, H, 128]`` bf16 value block means (one per 128 rows), or ``None``.
    """
    assert qh.dtype == kh.dtype == rh.dtype == torch.bfloat16 and qh.is_cuda
    batch, queries, heads, width = qh.shape
    keys = kh.shape[1]
    assert mu is None or mu.shape == (batch, triton.cdiv(keys, ROWS), heads, width)
    out = torch.empty(qh.shape, device=qh.device, dtype=torch.float32)
    lse = torch.empty((batch, heads, queries), device=qh.device, dtype=torch.float32)
    _forward[(triton.cdiv(queries, 32), batch * heads)](
        qh.contiguous(),
        kh.contiguous(),
        rh.contiguous(),
        rh if mu is None else mu.contiguous(),
        out,
        lse,
        queries,
        keys,
        heads,
        width,
        mu is not None,
        32,
        GROUP,
        ROWS,
        num_warps=4,
    )
    return out, lse
