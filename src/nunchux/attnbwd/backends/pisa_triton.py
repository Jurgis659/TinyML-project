# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Triton PiSA (piecewise-sparse) backward, the custom op ``nunchux_attnbwd::pisa_triton_bwd``.

The math is ``_pisa_reference.pisa_backward``: an exact block-sparse half on the kept
KV chunks (fed the FINAL output and the MERGED lse) plus the virtual-token half (one
token per skipped chunk with logit ``scale q.kc_j + log L_j`` and value ``vbar_j``) and,
for order 2, the Taylor term ``(scale / S) gamma_i (q_i h)``. Six launches, no atomics,
no ``[B, S, H, D]`` fp32 temporaries::

    K0  preprocess      delta[bh, i] = sum_d dO O                      (Triton or the CUDA ext)
    K4  transpose_kept  kept [B*H, Tq, NS] -> per chunk: (count, ascending tile list)
    K1  dq              exact chunks of the tile + all skipped chunks; emits gamma, c
    K2  dh              taylor * (gamma q)^T dO per head                (torch bmm, order 2)
    K3b dkcv            dkc / dvbar of every chunk as virtual token     (dense over Q blocks)
    K3  dkdv            exact dk / dv over the tiles that keep the chunk + the scatter
                        epilogue dkc / L + (v - vbar) dh^T, dvbar / L + (k - kc) dh

Base-2 softmax like the dense kernel (``triton_kernels.py``). Two scalar knobs cover the
plain and the ``folded`` (MXFP8) modes: ``qk_scale_log2`` multiplies the scores before
``exp2`` (``scale log2e`` or 1), ``out_scale`` multiplies dq / dk / dkc (``scale`` or
``1 / log2e``) and ``taylor`` is the order-2 coefficient (``scale / S`` or
``1 / (S log2e)``). With every chunk kept the virtual half contributes exact zeros and
the exact half runs the dense kernel's dots in the dense kernel's order, so ``dv`` is
bit-identical to ``triton_core_backward`` on the same operands.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, ClassVar

import torch
import triton
import triton.language as tl

from nunchux.attnbwd.backends._pisa_reference import CHUNK, TILE
from nunchux.attnbwd.backends.base import BackwardBackend, Capabilities
from nunchux.attnbwd.backends.triton_bwd import _delta
from nunchux.attnbwd.backends.triton_kernels import _byte_exp2_tile, triton_preprocess
from nunchux.attnbwd.spec import AttnSpec
from nunchux.attnbwd.utils import LOG2E

__all__ = ["PisaTritonBackend", "pisa_triton_backward", "pisa_triton_bwd", "transpose_kept"]


CHUNK_ROWS: tl.constexpr = tl.constexpr(CHUNK)
"""KV chunk length (one virtual token each), as a Triton constant."""
TILE_ROWS: tl.constexpr = tl.constexpr(TILE)
"""Query tile length (rows sharing a keep set), as a Triton constant."""
VN_SPLIT_ROWS = 512
"""Q rows per program of the virtual-token dK/dV kernel (its grid is tiny otherwise)."""


# ------------------------------------------------------------------- kernels


@triton.jit
def _kept_meta(
    KEPT,
    KEPT_CLEAN,
    QT_CNT,
    QT_IDX,
    N,
    TQ,
    NS,
    BLOCK_T: tl.constexpr,
    NS_P2: tl.constexpr,
):
    """Programs ``[0, N)``: for chunk j of head bh, the ascending list of tiles whose keep
    set contains j (``match[t] = any_s(kept[t, s] == j)``, duplicates match once,
    out-of-range ids never; positions are an exclusive cumsum over tiles, so the list is
    sorted and every slot is written exactly once). Programs ``[N, N + TQ)``: the cleaned
    keep row of tile ``pid - N`` (out-of-range ids and repeats of an earlier entry -> -1),
    so the dq kernel needs no reduction per kept chunk."""
    pid = tl.program_id(0)
    pid_bh = tl.program_id(1)
    offs_s = tl.arange(0, NS_P2)
    row = KEPT + pid_bh * TQ * NS
    if pid < N:
        j = pid
        offs_bt = tl.arange(0, BLOCK_T)
        out = QT_IDX + (pid_bh * N + j) * TQ
        count = tl.zeros([], dtype=tl.int32)
        for t0 in range(0, TQ, BLOCK_T):
            offs_t = t0 + offs_bt
            ok = (offs_t < TQ)[:, None] & (offs_s < NS)[None, :]
            tile = tl.load(row + offs_t[:, None] * NS + offs_s[None, :], mask=ok, other=-1)
            match = tl.max((tile == j).to(tl.int32), axis=1)
            pos = count + tl.cumsum(match, axis=0) - match
            tl.store(out + pos, offs_t, mask=match == 1)
            count += tl.sum(match, axis=0)
        tl.store(QT_CNT + pid_bh * N + j, count)
    else:
        t = pid - N
        ids = tl.load(row + t * NS + offs_s, mask=offs_s < NS, other=-1)
        earlier = (ids[:, None] == ids[None, :]) & (offs_s[None, :] < offs_s[:, None])
        dup = tl.max(earlier.to(tl.int32), axis=1)
        valid = (ids >= 0) & (ids < N) & (dup == 0)
        clean = tl.where(valid, ids, -1)
        tl.store(KEPT_CLEAN + pid_bh * TQ * NS + t * NS + offs_s, clean, mask=offs_s < NS)


@triton.jit
def _chunk_stats(
    K,
    V,
    KC,
    VBAR,
    HP,
    S,
    H,
    N,
    stride_b,
    stride_s,
    stride_h,
    chunks_per_prog,
    D: tl.constexpr,
):
    """Chunk means ``kc``, ``vbar`` (bf16) and a partial of ``h = sum_t (k_t - kc) v_t^T``
    (fp32, tf32 dots of the fp32-centred rows) over ``chunks_per_prog`` consecutive chunks;
    the partials are summed in split order on the host. Two passes over 64-row halves
    (means, then the centred dot; the second load hits L2) keep the fp32 tiles small."""
    pid_s = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    HALF: tl.constexpr = CHUNK_ROWS // 2
    base = b * stride_b + h * stride_h
    offs_r = tl.arange(0, HALF)
    offs_d = tl.arange(0, D)
    hacc = tl.zeros([D, D], dtype=tl.float32)
    j_lo = pid_s * chunks_per_prog
    j_hi = tl.minimum(j_lo + chunks_per_prog, N)
    for j in range(j_lo, j_hi):
        ksum = tl.zeros([D], dtype=tl.float32)
        vsum = tl.zeros([D], dtype=tl.float32)
        for half in tl.static_range(2):
            rows = j * CHUNK_ROWS + half * HALF + offs_r
            mask_r = rows < S
            ptr = base + rows[:, None] * stride_s + offs_d[None, :]
            k = tl.load(K + ptr, mask=mask_r[:, None], other=0.0).to(tl.float32)
            v = tl.load(V + ptr, mask=mask_r[:, None], other=0.0).to(tl.float32)
            ksum += tl.sum(k, axis=0)
            vsum += tl.sum(v, axis=0)
        inv_l = 1.0 / tl.minimum(S - j * CHUNK_ROWS, CHUNK_ROWS).to(tl.float32)
        kc = ksum * inv_l
        vb = vsum * inv_l
        c_off = pid_bh * N * D + j * D + offs_d
        tl.store(KC + c_off, kc.to(KC.dtype.element_ty))
        tl.store(VBAR + c_off, vb.to(VBAR.dtype.element_ty))
        for half in tl.static_range(2):
            rows = j * CHUNK_ROWS + half * HALF + offs_r
            mask_r = rows < S
            ptr = base + rows[:, None] * stride_s + offs_d[None, :]
            k = tl.load(K + ptr, mask=mask_r[:, None], other=0.0).to(tl.float32)
            v = tl.load(V + ptr, mask=mask_r[:, None], other=0.0).to(tl.float32)
            km = tl.where(mask_r[:, None], k - kc[None, :], 0.0)
            hacc += tl.dot(tl.trans(km), v, input_precision="tf32")
    tl.store(
        HP + (pid_s * tl.num_programs(1) + pid_bh) * D * D + offs_d[:, None] * D + offs_d[None, :],
        hacc,
    )


@triton.jit
def _pisa_bwd_dq(
    Q,
    K,
    V,
    dO,
    LSE2,
    Delta,
    KEPT,
    KC,
    VBAR,
    HB,
    dQ,
    GAMMA,
    CVEC,
    S,
    H,
    N,
    TQ,
    NS,
    stride_b,
    stride_s,
    stride_h,
    qk_scale_log2,
    out_scale,
    taylor,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_VN: tl.constexpr,
    NS_P2: tl.constexpr,
    D: tl.constexpr,
    ORDER2: tl.constexpr,
):
    """dq of one Q block: the tile's kept chunks exactly, every other chunk virtually.

    Also stores ``gamma_i = sum_j Pt_ij`` and the order-2 row term
    ``c_i = taylor * dO_i . (q_i h)`` for the dh and dkcv kernels.
    """
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    SUBS: tl.constexpr = TILE_ROWS // BLOCK_M
    tile = pid_m // SUBS
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    mask_m = offs_m < S
    base = b * stride_b + h * stride_h
    q_ptr = base + offs_m[:, None] * stride_s + offs_d[None, :]
    q = tl.load(Q + q_ptr, mask=mask_m[:, None], other=0.0)
    do = tl.load(dO + q_ptr, mask=mask_m[:, None], other=0.0)
    lse2 = tl.load(LSE2 + pid_bh * S + offs_m, mask=mask_m, other=float("inf"))
    delta = tl.load(Delta + pid_bh * S + offs_m, mask=mask_m, other=0.0)

    offs_s = tl.arange(0, NS_P2)
    kept_base = KEPT + (pid_bh * TQ + tile) * NS
    kept_row = tl.load(kept_base + offs_s, mask=offs_s < NS, other=-1)

    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

    # exact half: the kept chunks of this tile, in list order (fixed trip count NS). The
    # row is the cleaned copy (invalid and repeated ids are -1), the next id is prefetched
    # one iteration ahead (a loop-carried scalar; two ahead defeats the pipeliner) and
    # nothing in the loop reduces across warps, so the k / v loads pipeline.
    j_next = tl.load(kept_base, mask=NS > 0, other=-1)
    for s in range(NS):
        j = j_next
        j_next = tl.load(kept_base + s + 1, mask=s + 1 < NS, other=-1)
        valid = (j >= 0) & (j < N)
        jj = tl.maximum(j, 0)
        for sub in tl.static_range(CHUNK_ROWS // BLOCK_N):
            offs_n = jj * CHUNK_ROWS + sub * BLOCK_N + tl.arange(0, BLOCK_N)
            mask_n = (offs_n < S) & valid
            kv_ptr = base + offs_n[:, None] * stride_s + offs_d[None, :]
            k = tl.load(K + kv_ptr, mask=mask_n[:, None], other=0.0)
            v = tl.load(V + kv_ptr, mask=mask_n[:, None], other=0.0)
            s2 = tl.dot(q, tl.trans(k)) * qk_scale_log2
            ok = mask_m[:, None] & mask_n[None, :]
            p = tl.math.exp2(tl.where(ok, s2 - lse2[:, None], float("-inf")))
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            acc += tl.dot(ds.to(tl.bfloat16), k)

    # virtual half: every chunk not in the keep set, as one token each
    gamma = tl.zeros([BLOCK_M], dtype=tl.float32)
    if ORDER2:
        hb = tl.load(HB + pid_bh * D * D + offs_d[:, None] * D + offs_d[None, :])
        r = tl.dot(q, hb)
        c = taylor * tl.sum(do.to(tl.float32) * r, axis=1)
    else:
        c = tl.zeros([BLOCK_M], dtype=tl.float32)
    offs_vn = tl.arange(0, BLOCK_VN)
    for n0 in range(0, N, BLOCK_VN):
        offs_n = n0 + offs_vn
        mask_vn = offs_n < N
        c_ptr = pid_bh * N * D + offs_n[:, None] * D + offs_d[None, :]
        kc = tl.load(KC + c_ptr, mask=mask_vn[:, None], other=0.0)
        vb = tl.load(VBAR + c_ptr, mask=mask_vn[:, None], other=0.0)
        lens = tl.maximum(tl.minimum(S - offs_n * CHUNK_ROWS, CHUNK_ROWS), 1).to(tl.float32)
        log2l = tl.math.log2(lens)
        is_kept = tl.max((offs_n[:, None] == kept_row[None, :]).to(tl.int32), axis=1)
        skip = mask_vn & (is_kept == 0)
        sbar2 = tl.dot(q, tl.trans(kc)) * qk_scale_log2 + log2l[None, :]
        ok = mask_m[:, None] & skip[None, :]
        pt = tl.math.exp2(tl.where(ok, sbar2 - lse2[:, None], float("-inf")))
        gamma += tl.sum(pt, axis=1)
        dpt = tl.dot(do, tl.trans(vb)) + c[:, None]
        dz = pt * (dpt - delta[:, None])
        acc += tl.dot(dz.to(tl.bfloat16), kc)

    dq = acc * out_scale
    if ORDER2:
        dq += (taylor * gamma)[:, None] * tl.dot(do, tl.trans(hb))
    tl.store(dQ + q_ptr, dq.to(dQ.dtype.element_ty), mask=mask_m[:, None])
    tl.store(GAMMA + pid_bh * S + offs_m, gamma, mask=mask_m)
    tl.store(CVEC + pid_bh * S + offs_m, c, mask=mask_m)


@triton.jit
def _pisa_bwd_dkcv(
    Q,
    dO,
    LSE2,
    Delta,
    CVEC,
    KEPT,
    KC,
    VBAR,
    dKC,
    dVBAR,
    S,
    H,
    N,
    TQ,
    NS,
    stride_b,
    stride_s,
    stride_h,
    split_rows,
    split_stride,
    qk_scale_log2,
    out_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_VN: tl.constexpr,
    NS_P2: tl.constexpr,
    D: tl.constexpr,
):
    """dkc / dvbar of a block of chunks as virtual tokens: the dense dK/dV kernel with
    K := kc, V := vbar, a chunk masked out for the tiles that keep it. The Q loop is split
    over ``program_id(2)`` in ranges of ``split_rows``; every split stores its partial sum
    (the dK/dV kernel adds the partials in split order)."""
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_s = tl.program_id(2)
    b = pid_bh // H
    h = pid_bh % H
    offs_n = pid_n * BLOCK_VN + tl.arange(0, BLOCK_VN)
    offs_d = tl.arange(0, D)
    mask_vn = offs_n < N
    c_ptr = pid_bh * N * D + offs_n[:, None] * D + offs_d[None, :]
    kc = tl.load(KC + c_ptr, mask=mask_vn[:, None], other=0.0)
    vb = tl.load(VBAR + c_ptr, mask=mask_vn[:, None], other=0.0)
    lens = tl.maximum(tl.minimum(S - offs_n * CHUNK_ROWS, CHUNK_ROWS), 1).to(tl.float32)
    log2l = tl.math.log2(lens)
    base = b * stride_b + h * stride_h
    offs_s = tl.arange(0, NS_P2)
    kept_bh = KEPT + pid_bh * TQ * NS

    dkc = tl.zeros([BLOCK_VN, D], dtype=tl.float32)
    dvb = tl.zeros([BLOCK_VN, D], dtype=tl.float32)
    m_lo = pid_s * split_rows
    m_hi = tl.minimum(m_lo + split_rows, S)
    for start_m in range(m_lo, m_hi, BLOCK_M):
        tile = start_m // TILE_ROWS
        kept_row = tl.load(kept_bh + tile * NS + offs_s, mask=offs_s < NS, other=-1)
        is_kept = tl.max((offs_n[:, None] == kept_row[None, :]).to(tl.int32), axis=1)
        skip = mask_vn & (is_kept == 0)
        offs_m = start_m + tl.arange(0, BLOCK_M)
        mask_m = offs_m < S
        q_ptr = base + offs_m[:, None] * stride_s + offs_d[None, :]
        q = tl.load(Q + q_ptr, mask=mask_m[:, None], other=0.0)
        do = tl.load(dO + q_ptr, mask=mask_m[:, None], other=0.0)
        lse2 = tl.load(LSE2 + pid_bh * S + offs_m, mask=mask_m, other=float("inf"))
        delta = tl.load(Delta + pid_bh * S + offs_m, mask=mask_m, other=0.0)
        c = tl.load(CVEC + pid_bh * S + offs_m, mask=mask_m, other=0.0)

        sbar2 = tl.dot(kc, tl.trans(q)) * qk_scale_log2 + log2l[:, None]
        ok = skip[:, None] & mask_m[None, :]
        pt = tl.math.exp2(tl.where(ok, sbar2 - lse2[None, :], float("-inf")))
        dpt = tl.dot(vb, tl.trans(do)) + c[None, :]
        dz = pt * (dpt - delta[None, :])
        dkc += tl.dot(dz.to(tl.bfloat16), q)
        dvb += tl.dot(pt.to(tl.bfloat16), do)

    tl.store(dKC + pid_s * split_stride + c_ptr, dkc * out_scale, mask=mask_vn[:, None])
    tl.store(dVBAR + pid_s * split_stride + c_ptr, dvb, mask=mask_vn[:, None])


@triton.jit
def _pisa_bwd_dkdv(
    Q,
    K,
    V,
    dO,
    LSE2,
    M2,
    Delta,
    QT_CNT,
    QT_IDX,
    KC,
    VBAR,
    dKC,
    dVBAR,
    DH,
    ORDER,
    dK,
    dV,
    S,
    H,
    N,
    TQ,
    stride_b,
    stride_s,
    stride_h,
    n_split,
    split_stride,
    qk_scale_log2,
    out_scale,
    taylor,
    beta,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
    P_BYTE: tl.constexpr,
    HAS_M: tl.constexpr,
    ORDER2: tl.constexpr,
):
    """Exact dk / dv of ``BLOCK_N`` rows of chunk j over the tiles that keep j, then the
    chunk's scatter term. Programs take the (head, chunk) pairs in ``ORDER`` (most tiles
    first, so the long programs start early); the next tile id is prefetched one
    iteration ahead (a loop-carried scalar) so the q / dO loads behind it pipeline."""
    pid = tl.program_id(0)
    SUBN: tl.constexpr = CHUNK_ROWS // BLOCK_N
    SUBS: tl.constexpr = TILE_ROWS // BLOCK_M
    packed = tl.load(ORDER + pid // SUBN)
    pid_bh = (packed // N).to(tl.int32)
    j = (packed % N).to(tl.int32)
    b = pid_bh // H
    h = pid_bh % H
    offs_n = j * CHUNK_ROWS + (pid % SUBN) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    mask_n = offs_n < S
    base = b * stride_b + h * stride_h
    kv_ptr = base + offs_n[:, None] * stride_s + offs_d[None, :]
    k = tl.load(K + kv_ptr, mask=mask_n[:, None], other=0.0)
    v = tl.load(V + kv_ptr, mask=mask_n[:, None], other=0.0)

    dk = tl.zeros([BLOCK_N, D], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, D], dtype=tl.float32)

    cnt = tl.load(QT_CNT + pid_bh * N + j)
    idx_base = QT_IDX + (pid_bh * N + j) * TQ
    n_it = cnt * SUBS
    t_cur = tl.load(idx_base, mask=cnt > 0, other=0)
    for it in range(0, n_it):
        start_m = t_cur * TILE_ROWS + (it % SUBS) * BLOCK_M
        nxt = it + 1
        t_cur = tl.load(idx_base + nxt // SUBS, mask=nxt < n_it, other=0)
        offs_m = start_m + tl.arange(0, BLOCK_M)
        mask_m = offs_m < S
        q_ptr = base + offs_m[:, None] * stride_s + offs_d[None, :]
        q = tl.load(Q + q_ptr, mask=mask_m[:, None], other=0.0)
        do = tl.load(dO + q_ptr, mask=mask_m[:, None], other=0.0)
        lse2 = tl.load(LSE2 + pid_bh * S + offs_m, mask=mask_m, other=float("inf"))
        delta = tl.load(Delta + pid_bh * S + offs_m, mask=mask_m, other=0.0)

        s2 = tl.dot(q, tl.trans(k)) * qk_scale_log2
        valid = mask_m[:, None] & mask_n[None, :]
        u = tl.where(valid, s2 - lse2[:, None], float("-inf"))
        p = tl.math.exp2(u)
        if P_BYTE:
            # the forward wrote its bytes relative to the row max m and divided by
            # l = 2^(lse2 - m): P~ = byte(s2 - m) * 2^(m - lse2)
            if HAS_M:
                m2 = tl.load(M2 + pid_bh * S + offs_m, mask=mask_m, other=0.0)
                u_m = tl.where(valid, s2 - m2[:, None], float("-inf"))
                p_v = (
                    _byte_exp2_tile(u_m, beta, BLOCK_M, BLOCK_N) * tl.math.exp2(m2 - lse2)[:, None]
                )
            else:
                p_v = _byte_exp2_tile(u, beta, BLOCK_M, BLOCK_N)
        else:
            p_v = p
        dv += tl.dot(tl.trans(p_v.to(tl.bfloat16)), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk += tl.dot(tl.trans(ds.to(tl.bfloat16)), q)

    # scatter epilogue: dk += dkc_j / L_j + (v - vbar_j) dh^T ; dv += dvbar_j / L_j + (k - kc_j) dh
    c_off = pid_bh * N * D + j * D + offs_d
    dkc_j = tl.zeros([D], dtype=tl.float32)
    dvb_j = tl.zeros([D], dtype=tl.float32)
    for sp in range(0, n_split):
        dkc_j += tl.load(dKC + sp * split_stride + c_off)
        dvb_j += tl.load(dVBAR + sp * split_stride + c_off)
    inv_l = 1.0 / tl.minimum(S - j * CHUNK_ROWS, CHUNK_ROWS).to(tl.float32)
    dk = dk * out_scale + dkc_j[None, :] * inv_l
    dv = dv + dvb_j[None, :] * inv_l
    if ORDER2:
        kc_j = tl.load(KC + c_off).to(tl.float32)
        vb_j = tl.load(VBAR + c_off).to(tl.float32)
        dh = tl.load(DH + pid_bh * D * D + offs_d[:, None] * D + offs_d[None, :])
        dhb = (dh * taylor).to(tl.bfloat16)
        vm = (v.to(tl.float32) - vb_j[None, :]).to(tl.bfloat16)
        km = (k.to(tl.float32) - kc_j[None, :]).to(tl.bfloat16)
        dk += tl.dot(vm, tl.trans(dhb))
        dv += tl.dot(km, dhb)
    tl.store(dK + kv_ptr, dk.to(dK.dtype.element_ty), mask=mask_n[:, None])
    tl.store(dV + kv_ptr, dv.to(dV.dtype.element_ty), mask=mask_n[:, None])


# ------------------------------------------------------------------ wrappers


def _kept_metadata(
    kept: torch.Tensor, n_chunks: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(qt_cnt, qt_idx, kept_clean)`` from the keep set in one launch (see ``_kept_meta``)."""
    rows, tq, ns = kept.shape
    qt_cnt = torch.empty(rows, n_chunks, dtype=torch.int32, device=kept.device)
    qt_idx = torch.empty(rows, n_chunks, tq, dtype=torch.int32, device=kept.device)
    clean = torch.empty_like(kept)
    _kept_meta[(n_chunks + tq, rows)](
        kept,
        clean,
        qt_cnt,
        qt_idx,
        n_chunks,
        tq,
        ns,
        BLOCK_T=min(32, triton.next_power_of_2(tq)),
        NS_P2=max(2, triton.next_power_of_2(ns)),
        num_warps=4,
    )
    return qt_cnt, qt_idx, clean


def transpose_kept(kept: torch.Tensor, n_chunks: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-chunk tile lists from the per-tile keep set (the dK/dV kernel's walk order).

    Parameters
    ----------
    kept : Tensor
        int32 ``[B*H, Tq, NS]`` contiguous, chunk ids per 256-row query tile; entries
        outside ``[0, N)`` are ignored and duplicates count once.
    n_chunks : int
        ``N``, the number of 128-row KV chunks.

    Returns
    -------
    qt_cnt : Tensor
        int32 ``[B*H, N]``, how many tiles keep each chunk.
    qt_idx : Tensor
        int32 ``[B*H, N, Tq]``; ``qt_idx[bh, j, :qt_cnt[bh, j]]`` is the ascending list of
        those tiles (the remaining slots are unspecified).
    """
    qt_cnt, qt_idx, _clean = _kept_metadata(kept, n_chunks)
    return qt_cnt, qt_idx


def _dh(q: torch.Tensor, dout: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    """``(gamma q)^T dO`` per head, fp32 ``[B*H, D, D]`` (K2; a batched bmm on bf16 operands).

    ``gamma q`` is rounded to bf16 (the floor's rounding) and accumulated in fp32; the
    ``taylor`` factor and the bf16 cast happen where the dK/dV kernel loads it.
    """
    B, S, H, D = q.shape
    qg = torch.empty(B, H, S, D, dtype=q.dtype, device=q.device)
    torch.mul(q.transpose(1, 2), gamma.view(B, H, S, 1), out=qg)
    do = dout.transpose(1, 2).reshape(B * H, S, D)
    return torch.bmm(qg.view(B * H, S, D).transpose(1, 2), do, out_dtype=torch.float32)


def _launch(  # noqa: PLR0913
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    kept: torch.Tensor,
    kc: torch.Tensor,
    vbar: torch.Tensor,
    hmat: torch.Tensor,
    rowmax: torch.Tensor | None,
    delta: torch.Tensor | None,
    scale: float,
    order: int,
    folded: bool,
    p_byte: bool,
    beta: float,
    preprocess: str,
    block_m: int,
    block_n: int,
    block_vn: int,
    num_warps: int,
    num_stages: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validate, derive the scalar knobs and run K0, K4, K1, K2, K3b, K3."""
    B, S, H, D = q.shape
    if D != 128:
        raise ValueError(f"pisa_triton supports head_dim 128 only, got {D}")
    if q.dtype != torch.bfloat16:
        raise ValueError(f"pisa_triton needs bf16 operands, got {q.dtype}")
    for name, t in (("k", k), ("v", v), ("out", out), ("dout", dout)):
        if t.shape != q.shape or t.dtype != q.dtype:
            raise ValueError(f"{name} must match q in shape and dtype")
    if TILE % block_m or CHUNK % block_n or block_vn % 16:
        raise ValueError("block_m must divide 256, block_n 128 and block_vn be a multiple of 16")
    n_chunks, n_tiles = math.ceil(S / CHUNK), math.ceil(S / TILE)
    if kept.dtype != torch.int32 or kept.dim() != 3 or kept.shape[:2] != (B * H, n_tiles):
        raise ValueError(
            f"kept must be int32 [B*H={B * H}, Tq={n_tiles}, NS]; got {kept.dtype} "
            f"{tuple(kept.shape)}"
        )
    if kc.shape != (B, H, n_chunks, D) or vbar.shape != kc.shape:
        raise ValueError(f"kc and vbar must be [B, H, N={n_chunks}, D]; got {tuple(kc.shape)}")
    if hmat.shape != (B * H, D, D):
        raise ValueError(f"h must be [B*H, D, D]; got {tuple(hmat.shape)}")
    if lse.shape != (B, H, S):
        raise ValueError(f"lse must be [B, H, S]; got {tuple(lse.shape)}")
    ns = kept.shape[2]

    q, k, v, out, dout = (t.contiguous() for t in (q, k, v, out, dout))
    kept = kept.contiguous()
    q_unit = scale * LOG2E if folded else 1.0
    qk_scale_log2 = 1.0 if folded else scale * LOG2E
    out_scale = scale / q_unit
    taylor = scale / (S * q_unit)
    order2 = order >= 2

    lse2 = (lse.reshape(B * H, S).float() * LOG2E).contiguous()
    has_m = rowmax is not None
    m2 = rowmax.reshape(B * H, S).float().contiguous() if has_m else lse2
    if delta is None:
        delta = _delta(out, dout, preprocess)
    if delta is None:
        delta = triton_preprocess(out, dout, block_m=block_m)
    else:
        delta = delta.reshape(B * H, S).float().contiguous()
    kc2 = kc.reshape(B * H, n_chunks, D).to(torch.bfloat16).contiguous()
    vbar2 = vbar.reshape(B * H, n_chunks, D).to(torch.bfloat16).contiguous()
    hb = hmat.to(torch.bfloat16).contiguous()

    qt_cnt, qt_idx, kept = _kept_metadata(kept, n_chunks)  # kept: the cleaned copy
    stride_b, stride_s, stride_h = S * H * D, H * D, D
    ns_p2 = max(2, triton.next_power_of_2(ns))
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    gamma = torch.empty(B * H, S, dtype=torch.float32, device=q.device)
    cvec = torch.empty(B * H, S, dtype=torch.float32, device=q.device)
    _pisa_bwd_dq[(triton.cdiv(S, block_m), B * H)](
        q,
        k,
        v,
        dout,
        lse2,
        delta,
        kept,
        kc2,
        vbar2,
        hb,
        dq,
        gamma,
        cvec,
        S,
        H,
        n_chunks,
        n_tiles,
        ns,
        stride_b,
        stride_s,
        stride_h,
        qk_scale_log2,
        out_scale,
        taylor,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_VN=block_vn,
        NS_P2=ns_p2,
        D=D,
        ORDER2=order2,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    dh = _dh(q, dout, gamma) if order2 else hmat
    # the virtual-token dK/dV: split the Q loop so the grid fills the GPU
    split_rows = max(block_m, (VN_SPLIT_ROWS // block_m) * block_m)
    n_split = triton.cdiv(S, split_rows)
    dkc = torch.empty(n_split, B * H, n_chunks, D, dtype=torch.float32, device=q.device)
    dvbar = torch.empty_like(dkc)
    _pisa_bwd_dkcv[(triton.cdiv(n_chunks, block_vn), B * H, n_split)](
        q,
        dout,
        lse2,
        delta,
        cvec,
        kept,
        kc2,
        vbar2,
        dkc,
        dvbar,
        S,
        H,
        n_chunks,
        n_tiles,
        ns,
        stride_b,
        stride_s,
        stride_h,
        split_rows,
        B * H * n_chunks * D,
        qk_scale_log2,
        out_scale,
        BLOCK_M=block_m,
        BLOCK_VN=block_vn,
        NS_P2=ns_p2,
        D=D,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    # longest programs first: (head, chunk) pairs by tile count, descending, stable
    order = torch.sort(qt_cnt.view(-1), descending=True, stable=True).indices
    _pisa_bwd_dkdv[(n_chunks * B * H * (CHUNK // block_n),)](
        q,
        k,
        v,
        dout,
        lse2,
        m2,
        delta,
        qt_cnt,
        qt_idx,
        kc2,
        vbar2,
        dkc,
        dvbar,
        dh,
        order,
        dk,
        dv,
        S,
        H,
        n_chunks,
        n_tiles,
        stride_b,
        stride_s,
        stride_h,
        n_split,
        B * H * n_chunks * D,
        qk_scale_log2,
        out_scale,
        taylor,
        beta,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        D=D,
        P_BYTE=p_byte,
        HAS_M=has_m,
        ORDER2=order2,
        num_warps=num_warps,
        num_stages=min(num_stages + 1, 3),  # half-size tiles per iteration: one more fits
    )
    return dq, dk, dv


@torch.library.custom_op("nunchux_attnbwd::pisa_triton_bwd", mutates_args=())
def pisa_triton_bwd(  # noqa: PLR0913
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    kept: torch.Tensor,
    kc: torch.Tensor,
    vbar: torch.Tensor,
    h: torch.Tensor,
    rowmax: torch.Tensor | None,
    delta: torch.Tensor | None,
    scale: float,
    order: int,
    folded: bool,
    p_byte: bool,
    beta: float,
    preprocess: str,
    block_m: int,
    block_n: int,
    block_vn: int,
    num_warps: int,
    num_stages: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The PiSA backward as a custom op (tensors and scalars only; see the module doc)."""
    return _launch(
        q,
        k,
        v,
        out,
        dout,
        lse,
        kept,
        kc,
        vbar,
        h,
        rowmax,
        delta,
        scale,
        order,
        folded,
        p_byte,
        beta,
        preprocess,
        block_m,
        block_n,
        block_vn,
        num_warps,
        num_stages,
    )


@pisa_triton_bwd.register_fake
def _(q, k, v, out, dout, lse, kept, kc, vbar, h, rowmax, delta, *scalars):  # noqa: ANN001, ANN202
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _stats_from_kv(
    k: torch.Tensor, v: torch.Tensor, chunks_per_prog: int = 8
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(kc [B,H,N,D], vbar [B,H,N,D], h [B*H,D,D] fp32)`` from the operands the kernel sees.

    One launch: means in fp32, ``h`` from tf32 dots of the fp32-centred chunk rows, its
    partials over ``chunks_per_prog`` chunks summed in a fixed order (deterministic).
    Same definitions as ``_pisa_reference.chunk_stats``.
    """
    B, S, H, D = k.shape
    k, v = k.contiguous(), v.contiguous()
    n_chunks = math.ceil(S / CHUNK)
    n_split = math.ceil(n_chunks / chunks_per_prog)
    kc = torch.empty(B, H, n_chunks, D, dtype=k.dtype, device=k.device)
    vbar = torch.empty_like(kc)
    hp = torch.empty(n_split, B * H, D, D, dtype=torch.float32, device=k.device)
    _chunk_stats[(n_split, B * H)](
        k,
        v,
        kc,
        vbar,
        hp,
        S,
        H,
        n_chunks,
        S * H * D,
        H * D,
        D,
        chunks_per_prog,
        D=D,
        num_warps=8,
        num_stages=2,
    )
    return kc, vbar, hp.sum(0) if n_split > 1 else hp[0]


def pisa_triton_backward(  # noqa: PLR0913
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    kept: torch.Tensor,
    *,
    scale: float,
    order: int = 2,
    chunk_stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    folded: bool = False,
    p_byte: bool = False,
    beta: float = -0.35,
    rowmax: torch.Tensor | None = None,
    delta: torch.Tensor | None = None,
    preprocess: str = "auto",
    block_m: int = 64,
    block_n: int = 128,
    block_vn: int = 64,
    num_warps: int = 8,
    num_stages: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """PiSA backward on ``[B, S, H, D]`` bf16 tensors with a per-tile keep set.

    Parameters
    ----------
    q, k, v, out, dout : Tensor
        ``[B, S, H, D]`` bf16, D = 128, square, non-causal. ``out`` is the FINAL PiSA
        output (order-2 term included). In ``folded`` mode ``q`` is ``q_hat = q * scale
        * log2(e)`` and ``k``, ``v`` the decoded operands.
    lse : Tensor
        ``[B, H, S]`` fp32, the MERGED logsumexp in nats.
    kept : Tensor
        int32 ``[B*H, Tq, NS]``: per 256-row query tile the chunk ids attended exactly,
        sorted ascending; ids outside ``[0, N)`` are ignored, duplicates count once.
    scale : float
        Softmax scale.
    order : int, default 2
        1 for the augmented softmax alone, 2 with the Taylor correction.
    chunk_stats : tuple of Tensor or None
        ``(kc [B,H,N,D], vbar [B,H,N,D], h [B*H,D,D] fp32)`` as
        ``_pisa_reference.chunk_stats`` defines them (``vbar`` is the MEAN of v);
        computed from ``k``, ``v`` when ``None``.
    folded : bool, default False
        ``q`` already carries ``scale * log2(e)`` (the MXFP8 mode).
    p_byte : bool, default False
        Use the byte-estimated P in the ``dv = P^T dO`` product of the exact half.
    beta : float, default -0.35
        Rounding bias of the byte estimate.
    rowmax : Tensor or None
        The forward's base-2 row maxima ``[B, H, S]`` for ``p_byte``.
    delta : Tensor or None
        Precomputed ``[B*H, S]`` fp32 row term ``dO . O``; else ``preprocess`` decides.
    preprocess : str, default "auto"
        ``"auto"`` / ``"cuda"`` / ``"triton"`` for the row term (as ``triton_bwd``).
    block_m, block_n, block_vn, num_warps, num_stages : int
        Tile sizes (Q rows, KV rows within a 128-row chunk, chunks per virtual block)
        and launch configuration. ``num_stages`` is the dq and virtual dK/dV kernels'
        pipeline depth (2 is the shared-memory limit for dq at 64 x 128); the exact
        dK/dV kernel, whose per-iteration tiles are half the size, runs one stage
        deeper (capped at 3).

    Returns
    -------
    tuple[Tensor, Tensor, Tensor]
        ``(dq, dk, dv)`` bf16 ``[B, S, H, D]``.
    """
    if p_byte and rowmax is None:
        warnings.warn(
            "pisa_triton: p_byte=True without rowmax takes the byte grid relative to the lse, "
            "which is not the forward's byte grid (dv differs by a few percent); pass the "
            "forward's row max or leave p_byte off",
            stacklevel=2,
        )
    if chunk_stats is None:
        kc, vbar, hmat = _stats_from_kv(k, v)
    else:
        kc, vbar, hmat = chunk_stats
    kept = kept.to(device=q.device, dtype=torch.int32).contiguous()
    return pisa_triton_bwd(
        q,
        k,
        v,
        out,
        dout,
        lse,
        kept,
        kc,
        vbar,
        hmat,
        rowmax.contiguous() if rowmax is not None else None,
        delta,
        float(scale),
        int(order),
        bool(folded),
        bool(p_byte),
        float(beta),
        str(preprocess),
        int(block_m),
        int(block_n),
        int(block_vn),
        int(num_warps),
        int(num_stages),
    )


# ------------------------------------------------------------------- backend


class PisaTritonBackend(BackwardBackend):
    """Deterministic Triton PiSA backward (D = 128, square, non-causal); any CUDA arch."""

    name: ClassVar[str] = "pisa_triton"
    description: ClassVar[str] = "PiSA backward in Triton: exact kept chunks + virtual tokens"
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
        extras=frozenset(
            {
                "kept",
                "order",
                "chunk_stats",
                "folded",
                "p_byte",
                "beta",
                "rowmax",
                "preprocess",
                "density",
                "protected_ranges",
            }
        ),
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
        *,
        kept: torch.Tensor | None = None,
        order: int = 2,
        chunk_stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        folded: bool = False,
        p_byte: bool = False,
        beta: float = -0.35,
        rowmax: torch.Tensor | None = None,
        preprocess: str = "auto",
        **_gate_kw: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(dq, dk, dv)`` from the forward's ``(out, lse)`` and its keep set.

        ``density`` and ``protected_ranges`` are accepted and ignored (the keep set is
        already decided); ``kept`` is required.
        """
        if kept is None:
            raise ValueError("the pisa_triton backward needs the keep set: pass kept=...")
        return pisa_triton_backward(
            q,
            k,
            v,
            out,
            dout,
            lse,
            kept,
            scale=spec.effective_scale,
            order=order,
            chunk_stats=chunk_stats,
            folded=folded,
            p_byte=p_byte,
            beta=beta,
            rowmax=rowmax,
            preprocess=preprocess,
        )
