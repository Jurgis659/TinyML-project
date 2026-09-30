# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""A pure-torch re-implementation of nunchux-omni's PiSA gate: realistic keep sets for tests.

Follows omni's formulas without importing omni (``kernels._reduce_nhd_kernel``,
``kernels._pool_score_kernel``, ``gate.keep_count`` and ``gate.select_kept``):

* chunk statistics from ``_pisa_reference.chunk_stats`` (``kc`` = mean of k over the
  chunk's real rows, in the input dtype);
* per-chunk bias = Frobenius norm of the bf16-rounded first-order block ``(k - kc)^T v``;
* per-tile score = ``scale * mean(q over the tile's real rows) . kc_j + log(bias_j + 1e-5)``
  (the softmax omni drops is monotone, only the ordering feeds selection);
* ``NS = max(1, round(density * N))`` (no protected band), the top ``NS`` by a stable
  descending sort, returned sorted ascending as int32 ``[B*H, Tq, NS]``.

Not claimed bitwise-identical to omni's kernels: the accumulation order of the pooled dot
and of the norm differ, so near-tied chunks may be ranked differently. The keep sets have
the production gate's shape and statistics, which is what the kernel tests need.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from nunchux.attnbwd.backends import _pisa_reference as ref

__all__ = ["chunk_bias", "gate_kept", "keep_count", "pooled_scores", "select_kept"]


def keep_count(density: float, n_chunks: int, band: int = 0) -> int:
    """omni's uniform keep count: ``band + max(1, round(density * (N - band)))``, capped at N."""
    if not (0.0 < density <= 1.0):
        raise ValueError(f"density must be in (0, 1], got {density}")
    if band < 0 or band > n_chunks:
        raise ValueError(f"protected band {band} outside [0, {n_chunks}]")
    if band == n_chunks:
        return n_chunks
    return min(n_chunks, band + max(1, round(density * (n_chunks - band))))


def chunk_bias(k: Tensor, v: Tensor, chunk: int = ref.CHUNK) -> Tensor:
    """``[B*H, N]`` fp32: Frobenius norm of the bf16-rounded ``(k - kc)^T v`` of each chunk."""
    B, S, H, D = k.shape
    kc, _vbar, _h, _lens = ref.chunk_stats(k, v, chunk)
    N = kc.shape[2]
    pad = (0, 0, 0, N * chunk - S)
    kp = torch.nn.functional.pad(k.transpose(1, 2), pad).reshape(B, H, N, chunk, D)
    vp = torch.nn.functional.pad(v.transpose(1, 2), pad).reshape(B, H, N, chunk, D)
    # padded rows carry v = 0 and contribute nothing; the block is rounded to bf16 before
    # the norm exactly as omni's reduce kernel does
    centred = (kp - kc[:, :, :, None, :]).to(torch.bfloat16)
    hc = centred.transpose(-1, -2) @ vp.to(torch.bfloat16)  # [B,H,N,D,D] bf16
    return hc.float().square().sum((-1, -2)).sqrt().reshape(B * H, N)


def pooled_scores(
    q: Tensor, kc: Tensor, bias: Tensor, scale: float, tile: int = ref.TILE
) -> Tensor:
    """``[B*H, Tq, N]`` fp32 selection scores (higher = keep), omni's ``pooled_scores``."""
    B, S, H, D = q.shape
    Tq = math.ceil(S / tile)
    qp = torch.nn.functional.pad(q.transpose(1, 2).float(), (0, 0, 0, Tq * tile - S))
    qp = qp.reshape(B, H, Tq, tile, D).sum(3)
    rows = torch.arange(Tq, device=q.device) * tile
    cnt = torch.clamp(S - rows, max=tile).float()  # real rows per tile
    qp = qp / cnt[:, None]
    s = torch.einsum("bhtd,bhnd->bhtn", qp, kc.float()) * scale
    s = s.reshape(B * H, Tq, -1) + torch.log(bias + 1e-5)[:, None, :]
    return s.contiguous()


def select_kept(score: Tensor, density: float) -> Tensor:
    """Top ``keep_count`` chunks per tile by a stable descending sort, sorted ascending."""
    ns = keep_count(density, score.shape[-1])
    order = score.sort(dim=-1, descending=True, stable=True).indices
    return order[..., :ns].sort(dim=-1).values.to(torch.int32).contiguous()


def gate_kept(q: Tensor, k: Tensor, v: Tensor, scale: float, density: float) -> Tensor:
    """The keep set omni's gate would pick (up to accumulation order), ``[B*H, Tq, NS]`` int32.

    Parameters
    ----------
    q, k, v : Tensor
        ``[B, S, H, D]``.
    scale : float
        Softmax scale.
    density : float
        Keep ratio in ``(0, 1]``.
    """
    with torch.no_grad():
        kc, _vbar, _h, _lens = ref.chunk_stats(k, v)
        bias = chunk_bias(k, v)
        return select_kept(pooled_scores(q, kc, bias, scale), density)
