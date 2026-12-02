"""Non-causal VC-Attention training prototype, with fixed grouping during each backward pass.

BF16 Q/K, FP8-quantized V residuals, and the paper's direct E4M3 probability encoding.
The reference module provides grouping and V preprocessing. Triton streams key tiles and
saves their running row maxima so backward can reconstruct the precise probability codes.
"""

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _offset(bh, seq, rows, cols, H: tl.constexpr, D: tl.constexpr):
    return ((bh // H * seq + rows[:, None]) * H + bh % H) * D + cols[None, :]


@triton.jit
def _expcast(delta_log2):
    byte = tl.minimum(tl.maximum(libdevice.rint(8.0 * delta_log2 + 119.65), 0.0), 120.0).to(
        tl.uint8
    )
    return byte.to(tl.float8e4nv, bitcast=True).to(tl.float32) * (1.0 / 256.0)


@triton.jit
def _right_fp32_dot(a, b):
    # b includes the FP32 channel scale or block mean. A two-term BF16 expansion
    # preserves that precision while allowing tensor-core multiplies.
    high = b.to(tl.bfloat16)
    low = (b - high.to(tl.float32)).to(tl.bfloat16)
    return tl.dot(a, high) + tl.dot(a, low)


@triton.jit
def _left_fp32_dot(a, b):
    high = a.to(tl.bfloat16)
    low = (a - high.to(tl.float32)).to(tl.bfloat16)
    return tl.dot(high, b) + tl.dot(low, b)


@triton.jit
def _forward(
    Q,
    K,
    R,
    MU,
    O,
    LSE,
    PREFIX,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    SCALE2: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    bh = tl.program_id(1)
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.arange(0, D)
    q = tl.load(Q + _offset(bh, NQ, rows, cols, H, D), rows[:, None] < NQ, 0.0)
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    normalizer = tl.full((BM,), 0.0, tl.float32)
    numerator = tl.full((BM, D), 0.0, tl.float32)
    blocks: tl.constexpr = triton.cdiv(NK, BN)
    for tile in tl.range(0, blocks):
        keys = tile * BN + tl.arange(0, BN)
        offset = _offset(bh, NK, keys, cols, H, D)
        k = tl.load(K + offset, keys[:, None] < NK, 0.0)
        r = tl.load(R + offset, keys[:, None] < NK, 0.0).to(tl.float32)
        mean_offset = ((bh // H * NK + tile * BN) * H + bh % H) * D + cols
        mean = tl.load(MU + mean_offset).to(tl.float32)
        scores = tl.dot(q, tl.trans(k)) * SCALE2
        scores = tl.where(keys[None, :] < NK, scores, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(scores, axis=1))
        delta = scores - new_max[:, None]
        mass = tl.sum(tl.exp2(delta), axis=1)
        old_scale = tl.exp2(maximum - new_max)
        cast_p = _expcast(delta).to(tl.bfloat16)
        numerator = (
            numerator * old_scale[:, None]
            + _right_fp32_dot(cast_p, r)
            + mass[:, None] * mean[None, :]
        )
        normalizer = normalizer * old_scale + mass
        maximum = new_max
        tl.store(PREFIX + (bh * blocks + tile) * NQ + rows, maximum, rows < NQ)
    tl.store(
        O + _offset(bh, NQ, rows, cols, H, D), numerator / normalizer[:, None], rows[:, None] < NQ
    )
    tl.store(LSE + bh * NQ + rows, maximum + tl.log2(normalizer), rows < NQ)


@triton.jit
def _backward_q(
    Q,
    K,
    R,
    MU,
    G,
    LSE,
    DELTA,
    DQ,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    SCALE: tl.constexpr,
    SCALE2: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    bh = tl.program_id(1)
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.arange(0, D)
    q_offset = _offset(bh, NQ, rows, cols, H, D)
    q = tl.load(Q + q_offset, rows[:, None] < NQ, 0.0)
    g = tl.load(G + q_offset, rows[:, None] < NQ, 0.0)
    lse = tl.load(LSE + bh * NQ + rows, rows < NQ, 0.0)
    delta = tl.load(DELTA + bh * NQ + rows, rows < NQ, 0.0)
    dq = tl.full((BM, D), 0.0, tl.float32)
    for tile in tl.range(0, triton.cdiv(NK, BN)):
        keys = tile * BN + tl.arange(0, BN)
        offset = _offset(bh, NK, keys, cols, H, D)
        k = tl.load(K + offset, keys[:, None] < NK, 0.0)
        r = tl.load(R + offset, keys[:, None] < NK, 0.0).to(tl.float32)
        mean_offset = ((bh // H * NK + tile * BN) * H + bh % H) * D + cols
        mean = tl.load(MU + mean_offset).to(tl.float32)
        scores = tl.dot(q, tl.trans(k)) * SCALE2
        p = tl.where(keys[None, :] < NK, tl.exp2(scores - lse[:, None]), 0.0)
        dp = _right_fp32_dot(g, tl.trans(r + mean[None, :]))
        ds = p * (dp - delta[:, None])
        dq += _left_fp32_dot(ds, k)
    tl.store(DQ + q_offset, dq * SCALE, rows[:, None] < NQ)


@triton.jit
def _backward_kv(
    Q,
    K,
    R,
    MU,
    G,
    LSE,
    PREFIX,
    DELTA,
    PI,
    DK,
    DR,
    CORR,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    SCALE: tl.constexpr,
    SCALE2: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    GROUP: tl.constexpr,
):
    tile = tl.program_id(0)
    bh = tl.program_id(1)
    keys = tile * BN + tl.arange(0, BN)
    cols = tl.arange(0, D)
    key_offset = _offset(bh, NK, keys, cols, H, D)
    k = tl.load(K + key_offset, keys[:, None] < NK, 0.0)
    r = tl.load(R + key_offset, keys[:, None] < NK, 0.0).to(tl.float32)
    group = (tile * BN) // GROUP
    mean_offset = ((bh // H * NK + group * GROUP) * H + bh % H) * D + cols
    mean = tl.load(MU + mean_offset).to(tl.float32)
    v_ste = r + mean[None, :]
    dk = tl.full((BN, D), 0.0, tl.float32)
    dr = tl.full((BN, D), 0.0, tl.float32)
    dmean_total = tl.full((D,), 0.0, tl.float32)
    for query_tile in tl.range(0, triton.cdiv(NQ, BM)):
        rows = query_tile * BM + tl.arange(0, BM)
        q_offset = _offset(bh, NQ, rows, cols, H, D)
        q = tl.load(Q + q_offset, rows[:, None] < NQ, 0.0)
        g = tl.load(G + q_offset, rows[:, None] < NQ, 0.0)
        lse = tl.load(LSE + bh * NQ + rows, rows < NQ, 0.0)
        delta = tl.load(DELTA + bh * NQ + rows, rows < NQ, 0.0)
        prefix = tl.load(
            PREFIX + (bh * triton.cdiv(NK, GROUP) + group) * NQ + rows, rows < NQ, 0.0
        )
        scores = tl.dot(k, tl.trans(q)) * SCALE2
        valid = (keys[:, None] < NK) & (rows[None, :] < NQ)
        p = tl.where(valid, tl.exp2(scores - lse[None, :]), 0.0)
        cast_p = tl.where(
            valid, _expcast(scores - prefix[None, :]) * tl.exp2(prefix - lse)[None, :], 0.0
        )
        dp = _left_fp32_dot(v_ste, tl.trans(g))
        dk += _left_fp32_dot(p * (dp - delta[None, :]), q)
        dr += _left_fp32_dot(cast_p, g)
        dmean_total += tl.sum(tl.sum(p, axis=0)[:, None] * g.to(tl.float32), axis=0)
    original = tl.load(PI + bh * NK + keys, keys < NK, 0)
    original_offset = _offset(bh, NK, original, cols, H, D)
    tl.store(DK + original_offset, dk * SCALE, keys[:, None] < NK)
    tl.store(DR + key_offset, dr, keys[:, None] < NK)
    # Accumulate corrections over smaller key subtiles to fit Blackwell tensor memory.
    correction_offset = (bh * triton.cdiv(NK, BN) + tile) * D + cols
    tl.store(CORR + correction_offset, dmean_total - tl.sum(dr, axis=0))


@triton.jit
def _complete_value_gradient(
    DR,
    CORR,
    PI,
    DV,
    NK: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    SUB: tl.constexpr,
    GROUP: tl.constexpr,
):
    group = tl.program_id(0)
    bh = tl.program_id(1)
    keys = group * GROUP + tl.arange(0, GROUP)
    cols = tl.arange(0, D)
    subtiles = group * (GROUP // SUB) + tl.arange(0, GROUP // SUB)
    sub_count: tl.constexpr = triton.cdiv(NK, SUB)
    partial_offset = (bh * sub_count + subtiles[:, None]) * D + cols[None, :]
    partial = tl.load(CORR + partial_offset, subtiles[:, None] < sub_count, 0.0)
    correction = tl.sum(partial, axis=0) / tl.minimum(GROUP, NK - group * GROUP)
    dr = tl.load(DR + _offset(bh, NK, keys, cols, H, D), keys[:, None] < NK, 0.0)
    original = tl.load(PI + bh * NK + keys, keys < NK, 0)
    tl.store(
        DV + _offset(bh, NK, original, cols, H, D), dr + correction[None, :], keys[:, None] < NK
    )


class _VCAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, permutation, block_size):
        from .vc_reference import prepare_values

        batch, queries, heads, width = q.shape
        keys = k.shape[1]
        q = q.contiguous()
        sorted_indices = permutation.transpose(1, 2).unsqueeze(-1).expand_as(k)
        sorted_k = torch.gather(k, 1, sorted_indices).contiguous()
        residual, means = prepare_values(v, permutation, block_size=block_size)
        residual = residual.float().contiguous()
        means = means.float().contiguous()
        blocks = triton.cdiv(keys, block_size)
        output = torch.empty_like(q, dtype=torch.float32)
        lse = torch.empty((batch, heads, queries), device=q.device, dtype=torch.float32)
        prefix = torch.empty((batch, heads, blocks, queries), device=q.device, dtype=torch.float32)
        scale = 1 / math.sqrt(width)
        _forward[(triton.cdiv(queries, 32), batch * heads)](
            q,
            sorted_k,
            residual,
            means,
            output,
            lse,
            prefix,
            queries,
            keys,
            heads,
            width,
            scale * math.log2(math.e),
            32,
            block_size,
            num_warps=4,
        )
        ctx.save_for_backward(q, sorted_k, residual, means, output, lse, prefix, permutation)
        ctx.block_size = block_size
        return output.to(q.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        q, k, residual, means, output, lse, prefix, permutation = ctx.saved_tensors
        g = grad_output.contiguous()
        batch, nq, heads, width = q.shape
        nk = k.shape[1]
        block_size = ctx.block_size
        scale = 1 / math.sqrt(width)
        scale2 = scale * math.log2(math.e)
        delta = (g.float() * output).sum(-1).transpose(1, 2).contiguous()
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(k)
        _backward_q[(triton.cdiv(nq, 32), batch * heads)](
            q,
            k,
            residual,
            means,
            g,
            lse,
            delta,
            dq,
            nq,
            nk,
            heads,
            width,
            scale,
            scale2,
            32,
            block_size,
            num_warps=4,
        )
        subtile = 32
        subtiles = triton.cdiv(nk, subtile)
        dr = torch.empty_like(k, dtype=torch.float32)
        corrections = torch.empty(
            (batch, heads, subtiles, width), device=q.device, dtype=torch.float32
        )
        _backward_kv[(subtiles, batch * heads)](
            q,
            k,
            residual,
            means,
            g,
            lse,
            prefix,
            delta,
            permutation,
            dk,
            dr,
            corrections,
            nq,
            nk,
            heads,
            width,
            scale,
            scale2,
            32,
            subtile,
            block_size,
            num_warps=4,
            num_stages=1,
        )
        _complete_value_gradient[(triton.cdiv(nk, block_size), batch * heads)](
            dr,
            corrections,
            permutation,
            dv,
            nk,
            heads,
            width,
            subtile,
            block_size,
            num_warps=4,
        )
        return dq, dk, dv, None, None


def vc_attention(q, k, v, permutation=None, *, block_size=128):
    """BSHD BF16 attention, non-causal; optional fixed, per-head key/value permutation [B,H,Sk]."""
    from .vc_reference import value_permutation

    assert q.ndim == 4 and q.shape[1] > 0 and k.shape[1] > 0 and k.shape == v.shape
    assert q.shape[0] == k.shape[0] and q.shape[2:] == k.shape[2:] and q.shape[-1] in (64, 128)
    assert q.is_cuda and k.device == v.device == q.device
    assert q.dtype == k.dtype == v.dtype == torch.bfloat16 and block_size == 128
    if permutation is None:
        permutation = value_permutation(v.detach(), block_size=block_size)
    else:
        # Backward scatters into original K/V rows. Duplicate or invalid indices must
        # never reach the kernel because they would race or address an unrelated row.
        expected = torch.arange(k.shape[1], device=q.device).expand(v.shape[0], v.shape[2], -1)
        if not torch.equal(permutation.sort(dim=-1).values, expected):
            raise ValueError("Expected each key exactly once per batch and head")
    assert permutation.shape == (v.shape[0], v.shape[2], v.shape[1])
    assert permutation.dtype == torch.long and permutation.device == q.device
    return _VCAttention.apply(q, k, v, permutation.contiguous(), block_size)
