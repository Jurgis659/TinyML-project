# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Triton kernels for the attention-core backward on decoded MXFP8 (or plain bf16) operands.

Verified in backward-kernels (2026-09-24): within 1.2x the bf16 noise floor of autograd,
dv bit-identical to FA4 with exact P, identity-quantizer case equal to the FA4 dense
backward. Base-2 throughout: Q̂ carries ``scale * log2(e)`` so the scores are ``Q̂ K̂ᵀ``.

    preprocess   D_i  = Σ_d dO_id O_id
    recompute    P_ij = 2^(S2_ij - LSE2_i)                      exact fp32 exponential
    dV̂  = P̃ᵀ dO          P̃ = P, or the byte-estimated e4m3 value the forward used
    dP   = dO V̂ᵀ, dS = P (dP - D)                             fp32
    dQ̂  = dS K̂ / log2 e,  dK̂ = dSᵀ Q̂ / log2 e             (== FA4 with softmax_scale 1/log2 e)

Three kernels in the FlashAttention-2 shape: dK/dV with KV blocks in the grid and Q blocks
in the loop, dQ the other way round. No atomics, so the result is deterministic.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from nunchux.attnbwd.utils import LOG2E

__all__ = ["triton_core_backward", "triton_preprocess"]


@triton.jit
def _bwd_preprocess(
    O, dO, Delta, S, H, stride_b, stride_s, stride_h, BLOCK_M: tl.constexpr, D: tl.constexpr
):
    """Delta[bh, i] = sum_d dO[b, i, h, d] * O[b, i, h, d]  (fp32)."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    mask_m = offs_m < S
    ptr = b * stride_b + h * stride_h + offs_m[:, None] * stride_s + offs_d[None, :]
    o = tl.load(O + ptr, mask=mask_m[:, None], other=0.0).to(tl.float32)
    do = tl.load(dO + ptr, mask=mask_m[:, None], other=0.0).to(tl.float32)
    delta = tl.sum(o * do, axis=1)
    tl.store(Delta + pid_bh * S + offs_m, delta, mask=mask_m)


@triton.jit
def _byte_exp2_tile(u, beta, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """ExpCast-style e4m3 estimate of 2^u for a [BLOCK_M, BLOCK_N] tile, ue8m0 scale per 32
    columns: sc = floor(max_32(u)) - 7; code = clip(round(8 (u - sc) + 56 + beta), 0, 126);
    value = decode(code) * 2^sc. Masked entries (u = -inf) decode to 0. No exponential of a
    real argument is evaluated: the two exp2 below take integer exponents."""
    u3 = tl.reshape(u, [BLOCK_M, BLOCK_N // 32, 32])
    bmax = tl.max(u3, axis=2)
    sc = tl.floor(bmax) - 7.0
    sc3 = tl.broadcast_to(sc[:, :, None], [BLOCK_M, BLOCK_N // 32, 32])
    sc2 = tl.reshape(sc3, [BLOCK_M, BLOCK_N])
    y = u - sc2
    code = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(8.0 * y + 56.0 + beta), 0.0), 126.0)
    E = tl.floor(code / 8.0)
    m = code - 8.0 * E
    normal = tl.math.exp2(E - 7.0) * (1.0 + m / 8.0)
    sub = 0.015625 * (m / 8.0)
    val = tl.where(E > 0, normal, sub)
    val = tl.where(u == float("-inf"), 0.0, val)
    return val * tl.math.exp2(sc2)


@triton.jit
def _bwd_dkdv(
    Q,
    K,
    V,
    dO,
    LSE2,
    M2,
    Delta,
    dK,
    dV,
    S,
    H,
    stride_b,
    stride_s,
    stride_h,
    inv_log2e,
    beta,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
    P_BYTE: tl.constexpr,
    HAS_M: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    mask_n = offs_n < S
    base = b * stride_b + h * stride_h
    kv_ptr = base + offs_n[:, None] * stride_s + offs_d[None, :]
    k = tl.load(K + kv_ptr, mask=mask_n[:, None], other=0.0)
    v = tl.load(V + kv_ptr, mask=mask_n[:, None], other=0.0)

    dk = tl.zeros([BLOCK_N, D], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, D], dtype=tl.float32)

    for start_m in range(0, S, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        mask_m = offs_m < S
        q_ptr = base + offs_m[:, None] * stride_s + offs_d[None, :]
        q = tl.load(Q + q_ptr, mask=mask_m[:, None], other=0.0)
        do = tl.load(dO + q_ptr, mask=mask_m[:, None], other=0.0)
        lse2 = tl.load(LSE2 + pid_bh * S + offs_m, mask=mask_m, other=float("inf"))
        delta = tl.load(Delta + pid_bh * S + offs_m, mask=mask_m, other=0.0)

        s2 = tl.dot(q, tl.trans(k))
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

    tl.store(dK + kv_ptr, (dk * inv_log2e).to(dK.dtype.element_ty), mask=mask_n[:, None])
    tl.store(dV + kv_ptr, dv.to(dV.dtype.element_ty), mask=mask_n[:, None])


@triton.jit
def _bwd_dq(
    Q,
    K,
    V,
    dO,
    LSE2,
    Delta,
    dQ,
    S,
    H,
    stride_b,
    stride_s,
    stride_h,
    inv_log2e,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    mask_m = offs_m < S
    base = b * stride_b + h * stride_h
    q_ptr = base + offs_m[:, None] * stride_s + offs_d[None, :]
    q = tl.load(Q + q_ptr, mask=mask_m[:, None], other=0.0)
    do = tl.load(dO + q_ptr, mask=mask_m[:, None], other=0.0)
    lse2 = tl.load(LSE2 + pid_bh * S + offs_m, mask=mask_m, other=float("inf"))
    delta = tl.load(Delta + pid_bh * S + offs_m, mask=mask_m, other=0.0)

    dq = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    for start_n in range(0, S, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < S
        kv_ptr = base + offs_n[:, None] * stride_s + offs_d[None, :]
        k = tl.load(K + kv_ptr, mask=mask_n[:, None], other=0.0)
        v = tl.load(V + kv_ptr, mask=mask_n[:, None], other=0.0)
        s2 = tl.dot(q, tl.trans(k))
        valid = mask_m[:, None] & mask_n[None, :]
        p = tl.math.exp2(tl.where(valid, s2 - lse2[:, None], float("-inf")))
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(tl.bfloat16), k)
    tl.store(dQ + q_ptr, (dq * inv_log2e).to(dQ.dtype.element_ty), mask=mask_m[:, None])


# ------------------------------------------------------------------- wrappers


def triton_preprocess(out: torch.Tensor, dout: torch.Tensor, *, block_m: int = 64) -> torch.Tensor:
    """``Delta[b*H+h, s] = sum_d dout * out`` in fp32 for contiguous [B,S,H,D] tensors."""
    B, S, H, D = out.shape
    delta = torch.empty(B * H, S, device=out.device, dtype=torch.float32)
    _bwd_preprocess[(triton.cdiv(S, block_m), B * H)](
        out, dout, delta, S, H, S * H * D, H * D, D, BLOCK_M=block_m, D=D, num_warps=4
    )
    return delta


def triton_core_backward(
    q_hat: torch.Tensor,
    k_hat: torch.Tensor,
    v_hat: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    *,
    p_byte: bool = False,
    beta: float = -0.35,
    rowmax: torch.Tensor | None = None,
    delta: torch.Tensor | None = None,
    block_m: int = 64,
    block_n: int = 64,
    num_warps: int = 8,
    num_stages: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Core gradients ``(dQ̂, dK̂, dV̂)`` on the decoded operands.

    ``q_hat`` [B,S,H,D] bf16 must already carry ``scale * log2(e)``; ``lse`` is [B,H,S]
    fp32 in nats. ``delta`` may be supplied precomputed ([B*H, S] fp32, e.g. from the CUDA
    extension), else the Triton preprocess runs. ``p_byte`` uses the byte-estimated P̃ in
    the dV matmul; pass the forward's base-2 ``rowmax`` [B,H,S] so the bytes are written
    where the forward wrote them.
    """
    B, S, H, D = q_hat.shape
    if D != 128:
        raise ValueError(f"triton backward supports head_dim 128 only, got {D}")
    if block_n % 32:
        raise ValueError("block_n must be a multiple of 32")
    q_hat, k_hat, v_hat, out, dout = (t.contiguous() for t in (q_hat, k_hat, v_hat, out, dout))
    for t in (k_hat, v_hat, out, dout):
        if t.shape != q_hat.shape or t.dtype != q_hat.dtype:
            raise ValueError("all NHD operands must match q_hat in shape and dtype")
    lse2 = (lse.reshape(B * H, S).float() * LOG2E).contiguous()
    has_m = rowmax is not None
    m2 = rowmax.reshape(B * H, S).float().contiguous() if has_m else lse2
    if delta is None:
        delta = triton_preprocess(out, dout, block_m=block_m)
    else:
        delta = delta.reshape(B * H, S).float().contiguous()
    dq, dk, dv = torch.empty_like(q_hat), torch.empty_like(k_hat), torch.empty_like(v_hat)
    stride_b, stride_s, stride_h = S * H * D, H * D, D
    _bwd_dkdv[(triton.cdiv(S, block_n), B * H)](
        q_hat,
        k_hat,
        v_hat,
        dout,
        lse2,
        m2,
        delta,
        dk,
        dv,
        S,
        H,
        stride_b,
        stride_s,
        stride_h,
        1.0 / LOG2E,
        beta,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        D=D,
        P_BYTE=p_byte,
        HAS_M=has_m,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    _bwd_dq[(triton.cdiv(S, block_m), B * H)](
        q_hat,
        k_hat,
        v_hat,
        dout,
        lse2,
        delta,
        dq,
        S,
        H,
        stride_b,
        stride_s,
        stride_h,
        1.0 / LOG2E,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        D=D,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return dq, dk, dv
