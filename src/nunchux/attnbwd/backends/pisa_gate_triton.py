# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Fused Triton top-k gate for PiSA: pooled scores and the keep set in one launch.

Reproduces nunchux-omni's production gate (``kernels.pooled_scores`` followed by
``gate.select_kept`` with no protected band) for the same ``(q, kc, bias)``:

    qp[t]      = mean over the real rows of query tile t of q          (fp32)
    score[t,n] = (qp[t] . kc[n]) * scale + log(bias[n] + 1e-5)
    kept[t]    = the NS chunks with the highest score, ties broken by ascending chunk
                 id, listed ascending

The scoring half mirrors omni's ``_pool_score_kernel`` operation for operation (same
TMA loads, tile shapes, reduction axes, ``num_warps``) so the fp32 scores come out bit
for bit identical; the selection half packs each score into a sortable int64 key,
``(monotone_int32(score) << 32) | (0x7FFFFFFF - n)``, so a plain descending
``tl.topk`` gives omni's stable-sort order, and a second ascending ``tl.sort`` of the
winners' ids gives the sorted keep set. One program per ``(query tile, batch*head)``.

The scores are staged through a ``[B*H, Tq, N]`` fp32 buffer (omni's score tensor
layout) between the scoring loop and the selection, because a Triton program cannot
assemble the per-block scores into one register tensor; ``return_scores=True`` returns
that buffer for parity checks.

``transpose_kept`` builds the backward's transposed index without atomics: ``kept`` is
scattered into a dense ``[B*H, Tq, N]`` mask (one byte per kept id, distinct addresses),
and one program per ``(chunk block, batch*head)`` compacts each chunk's column into
``(count, ascending tile list)`` with an exclusive prefix sum over the tiles.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

__all__ = ["keep_count", "pisa_gate_triton", "transpose_kept"]

TILE_Q = 256  # the PiSA gate query tile (omni's TILE_Q)
CHUNK_K = 128  # the KV chunk (omni's CHUNK_K)
_MIN_KEY = tl.constexpr(-(2**63))  # the pad key: below every candidate
_ID_SENTINEL = tl.constexpr(0x7FFFFFFF)  # an id beyond every chunk: sorts after the kept ids

_allocator_installed = False


def _install_allocator() -> None:
    """Install the scratch allocator ``tl.make_tensor_descriptor`` needs, once."""
    global _allocator_installed  # noqa: PLW0603
    if _allocator_installed:
        return

    def alloc_fn(size: int, alignment: int, stream: int | None) -> torch.Tensor:
        return torch.empty(size, device="cuda", dtype=torch.int8)

    triton.set_allocator(alloc_fn)
    _allocator_installed = True


def keep_count(density: float, n_chunks: int) -> int:
    """The uniform keep count with no protected band: ``min(N, max(1, round(density N)))``.

    Mirrors omni's ``gate.keep_count(density, N, band=0)`` including Python's
    round-half-to-even.

    Parameters
    ----------
    density : float
        Keep ratio in ``(0, 1]``.
    n_chunks : int
        Number of KV chunks ``N``.

    Returns
    -------
    int
        Chunks kept per query tile.
    """
    if not (0.0 < density <= 1.0):
        raise ValueError(f"density must be in (0, 1], got {density}")
    return min(n_chunks, max(1, int(round(density * n_chunks))))


@triton.jit
def _gate_kernel(
    q,
    kc,
    bias,
    score,
    kept,
    S,
    scale,
    H: tl.constexpr,
    D: tl.constexpr,
    N: tl.constexpr,
    NP: tl.constexpr,
    Tq: tl.constexpr,
    TQ: tl.constexpr,
    BN: tl.constexpr,
    NS: tl.constexpr,
    NSP: tl.constexpr,
):
    """One program per (query tile, batch*head): scores, then the sorted top-NS ids."""
    i_q, i_bh = tl.program_id(0), tl.program_id(1)
    b = i_bh // H
    hh = i_bh % H
    row0 = i_q * TQ
    cnt = tl.minimum(TQ, S - row0).to(tl.float32)

    # --- scoring: operation for operation omni's _pool_score_kernel -------------------
    p_q = tl.make_tensor_descriptor(q + b * S * H * D + hh * D, (S, D), (H * D, 1), (TQ, D))
    b_q = p_q.load([row0, 0]).to(tl.float32)  # [TQ, D]; OOB rows TMA zero-fill
    qp = tl.sum(b_q, axis=0) / cnt  # [D]

    row = score + i_bh * Tq * N + i_q * N
    for start_n in range(0, N, BN):
        p_kc = tl.make_tensor_descriptor(kc + i_bh * N * D, (N, D), (D, 1), (BN, D))
        b_kc = p_kc.load([start_n, 0]).to(tl.float32)  # [BN, D]
        s = tl.sum(qp[None, :] * b_kc, axis=1) * scale  # [BN]
        offs_n = start_n + tl.arange(0, BN)
        b_bias = tl.load(bias + i_bh * N + offs_n, mask=offs_n < N, other=1.0).to(tl.float32)
        s = s + tl.log(b_bias + 1e-5)
        tl.store(row + offs_n, s, mask=offs_n < N)
    # the program's own stores become visible to all its threads after the barrier
    tl.debug_barrier()

    # --- selection: top-NS by (score desc, id asc), then ids ascending ----------------
    offs = tl.arange(0, NP)
    s_all = tl.load(row + offs, mask=offs < N, other=0.0)
    s_all = tl.where(s_all == 0.0, 0.0, s_all)  # -0.0 == +0.0 for torch's sort
    bits = s_all.to(tl.int32, bitcast=True)
    key = bits ^ ((bits >> 31) & 0x7FFFFFFF)  # fp32 order == signed int32 order
    packed = (key.to(tl.int64) << 32) | (_ID_SENTINEL - offs).to(tl.int64)
    packed = tl.where(offs < N, packed, tl.full([NP], _MIN_KEY, tl.int64))
    top = tl.topk(packed, NSP)  # descending, all keys distinct
    rank = tl.arange(0, NSP)
    ids = (_ID_SENTINEL - (top & 0xFFFFFFFF)).to(tl.int32)
    ids = tl.where(rank < NS, ids, _ID_SENTINEL)
    ids = tl.sort(ids)  # ascending; the NS kept ids come first
    tl.store(kept + i_bh * Tq * NS + i_q * NS + rank, ids, mask=rank < NS)


@triton.jit
def _scatter_kernel(
    kept, mask, Tq: tl.constexpr, N: tl.constexpr, NS: tl.constexpr, NSP: tl.constexpr
):
    """One program per (tile, batch*head): mark the tile's kept chunks in the dense mask."""
    i_q, i_bh = tl.program_id(0), tl.program_id(1)
    rank = tl.arange(0, NSP)
    ids = tl.load(kept + i_bh * Tq * NS + i_q * NS + rank, mask=rank < NS, other=-1)
    ok = (ids >= 0) & (ids < N)
    ids = tl.where(ok, ids, 0)
    tl.store(mask + (i_bh * Tq + i_q) * N + ids, tl.full([NSP], 1, tl.int8), mask=ok)


@triton.jit
def _compact_kernel(
    mask,
    qt_cnt,
    qt_idx,
    Tq: tl.constexpr,
    TQP: tl.constexpr,
    N: tl.constexpr,
    BJ: tl.constexpr,
):
    """One program per (chunk block, batch*head): per chunk, the ascending tiles keeping it."""
    i_j, i_bh = tl.program_id(0), tl.program_id(1)
    offs_t = tl.arange(0, TQP)
    offs_j = i_j * BJ + tl.arange(0, BJ)
    ok = (offs_t[:, None] < Tq) & (offs_j[None, :] < N)
    src = mask + (i_bh * Tq + offs_t[:, None]) * N + offs_j[None, :]
    mem = tl.load(src, mask=ok, other=0).to(tl.int32)  # [TQP, BJ]
    pos = tl.cumsum(mem, axis=0) - mem  # exclusive prefix over tiles: the slot of tile t
    cnt = tl.sum(mem, axis=0)  # [BJ]
    tl.store(qt_cnt + i_bh * N + offs_j, cnt, mask=offs_j < N)
    base = qt_idx + (i_bh * N + offs_j)[None, :] * Tq
    tiles = tl.broadcast_to(offs_t[:, None], [TQP, BJ])
    tl.store(base + pos, tiles, mask=mem != 0)
    tail = (offs_t[:, None] >= cnt[None, :]) & ok
    tl.store(base + offs_t[:, None], tl.full([TQP, BJ], -1, tl.int32), mask=tail)


def _flat_bh(t: torch.Tensor, name: str, rows: int, n: int, *trailing: int) -> torch.Tensor:
    """``t`` as a contiguous ``[rows, n, *trailing]`` tensor, accepting a leading ``[B, H]``."""
    want = (rows, n, *trailing)
    if t.ndim == len(want) + 1:
        t = t.reshape(t.shape[0] * t.shape[1], *t.shape[2:])
    if tuple(t.shape) != want:
        raise ValueError(f"{name} must be {list(want)} or [B, H, ...]; got {list(t.shape)}")
    return t.contiguous()


def pisa_gate_triton(
    q: torch.Tensor,
    kc: torch.Tensor,
    bias: torch.Tensor,
    scale: float,
    density: float,
    *,
    return_scores: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """The PiSA keep set from the chunk statistics, in one Triton launch.

    Parameters
    ----------
    q : Tensor
        Queries ``[B, S, H, D]`` bf16, contiguous.
    kc : Tensor
        Chunk K-means ``[B*H, N, D]`` (or ``[B, H, N, D]``) bf16, from
        ``fused_chunk_reduce_nhd``.
    bias : Tensor
        Per-chunk bias ``[B*H, N]`` (or ``[B, H, N]``) fp32.
    scale : float
        Softmax scale applied to the pooled dot product.
    density : float
        Keep ratio in ``(0, 1]``; ``NS = keep_count(density, N)``.
    return_scores : bool
        Also return the fp32 score buffer ``[B*H, Tq, N]`` (omni's ``pooled_scores``).

    Returns
    -------
    Tensor or tuple[Tensor, Tensor]
        ``kept [B*H, Tq, NS]`` int32, ascending per tile, equal to omni's
        ``select_kept(pooled_scores(q, kc, bias, scale), density)``; with
        ``return_scores`` the pair ``(kept, score)``.

    Notes
    -----
    ``N``, ``NS`` and ``Tq`` are compile-time constants: each new ``(S, N, NS)`` triple
    compiles a new kernel. ``N`` is padded to a power of two for the in-register sort,
    so very long sequences (``N`` in the thousands) cost registers and compile time;
    ``D <= 128`` and ``N * D * 2`` bytes must be TMA-addressable (16-byte aligned).
    """
    if q.ndim != 4 or q.dtype != torch.bfloat16 or not q.is_contiguous():
        raise ValueError("q must be a contiguous bf16 [B, S, H, D] tensor")
    B, S, H, D = q.shape
    if D > 128 or D & (D - 1):
        raise ValueError(f"head_dim must be a power of two <= 128, got {D}")
    rows = B * H
    N = kc.shape[-2]
    if N != math.ceil(S / CHUNK_K):
        raise ValueError(f"kc has {N} chunks; S={S} needs {math.ceil(S / CHUNK_K)}")
    kc_bh = _flat_bh(kc, "kc", rows, N, D)
    bias_bh = _flat_bh(bias, "bias", rows, N).to(torch.float32)
    Tq = math.ceil(S / TILE_Q)
    NS = keep_count(density, N)
    NP = max(2, triton.next_power_of_2(N))
    NSP = max(2, triton.next_power_of_2(NS))
    _install_allocator()
    score = torch.empty(rows, Tq, N, device=q.device, dtype=torch.float32)
    kept = torch.empty(rows, Tq, NS, device=q.device, dtype=torch.int32)
    _gate_kernel[(Tq, rows)](
        q,
        kc_bh,
        bias_bh,
        score,
        kept,
        S,
        float(scale),
        H=H,
        D=D,
        N=N,
        NP=NP,
        Tq=Tq,
        TQ=TILE_Q,
        BN=128,
        NS=NS,
        NSP=NSP,
        num_warps=8,
        num_stages=3,
    )
    return (kept, score) if return_scores else kept


def transpose_kept(kept: torch.Tensor, n_chunks: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The backward's transposed index: per chunk, the ascending tiles that keep it.

    Three launches, none with atomics: a memset, a scatter of ``kept`` into a dense
    ``[B*H, Tq, N]`` int8 mask (every kept id writes its own byte), and a compaction that
    turns each chunk's column into ``(count, tile list)`` with an exclusive prefix sum
    over the tiles.

    Parameters
    ----------
    kept : Tensor
        Keep set ``[B*H, Tq, NS]`` int32; entries outside ``[0, n_chunks)`` are ignored.
    n_chunks : int
        Number of KV chunks ``N``.

    Returns
    -------
    tuple[Tensor, Tensor]
        ``qt_cnt [B*H, N]`` int32, the number of tiles keeping each chunk, and
        ``qt_idx [B*H, N, Tq]`` int32 with the first ``qt_cnt[j]`` entries the ascending
        tile ids and the rest ``-1``. Deterministic: every slot is written by exactly one
        thread.
    """
    if kept.ndim != 3 or kept.dtype != torch.int32:
        raise ValueError("kept must be an int32 [B*H, Tq, NS] tensor")
    kept = kept.contiguous()
    rows, Tq, NS = kept.shape
    TQP = max(2, triton.next_power_of_2(Tq))
    BJ = max(2, min(128, triton.next_power_of_2(n_chunks), 16384 // TQP))
    mask = torch.zeros(rows, Tq, n_chunks, device=kept.device, dtype=torch.int8)
    qt_cnt = torch.empty(rows, n_chunks, device=kept.device, dtype=torch.int32)
    qt_idx = torch.empty(rows, n_chunks, Tq, device=kept.device, dtype=torch.int32)
    _scatter_kernel[(Tq, rows)](
        kept, mask, Tq=Tq, N=n_chunks, NS=NS, NSP=max(2, triton.next_power_of_2(NS)), num_warps=1
    )
    _compact_kernel[(triton.cdiv(n_chunks, BJ), rows)](
        mask, qt_cnt, qt_idx, Tq=Tq, TQP=TQP, N=n_chunks, BJ=BJ, num_warps=4
    )
    return qt_cnt, qt_idx
