"""Independent non-causal reconstruction of Algorithms 1–2 in arXiv:2603.02170.

Inputs use BSHD layout. This is our implementation, not the authors' SageBwd release.
"""

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

TILE = 64


@triton.jit
def _block_scale(x):
    maximum = tl.max(tl.max(tl.abs(x), axis=1), axis=0)
    return tl.where(maximum > 0.0, maximum / 127.0, 1.0)


@triton.jit
def _encode(x, scale):
    return libdevice.rint(tl.maximum(-127.0, tl.minimum(127.0, x / scale))).to(tl.int8)


@triton.jit
def _quantize_blocks(X, I8, Scales, N: tl.constexpr, D: tl.constexpr, T: tl.constexpr):
    block, bh = tl.program_id(0), tl.program_id(1)
    rows = block * T + tl.arange(0, T)
    offsets = (bh * N + rows[:, None]) * D + tl.arange(0, D)[None, :]
    x = tl.load(X + offsets, mask=rows[:, None] < N, other=0).to(tl.float32)
    scale = _block_scale(x)
    tl.store(I8 + offsets, _encode(x, scale), mask=rows[:, None] < N)
    tl.store(Scales + bh * tl.cdiv(N, T) + block, scale)


@triton.jit
def _forward(
    Q,
    K,
    V,
    Sq,
    Sk,
    Sv,
    O,
    LSE,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    D: tl.constexpr,
    T: tl.constexpr,
    SCALE: tl.constexpr,
):
    qb, bh = tl.program_id(0), tl.program_id(1)
    qrows = qb * T + tl.arange(0, T)
    dim = tl.arange(0, D)
    qaddr = (bh * NQ + qrows[:, None]) * D + dim[None, :]
    q = tl.load(Q + qaddr, mask=qrows[:, None] < NQ, other=0)
    qs = tl.load(Sq + bh * tl.cdiv(NQ, T) + qb)
    maximum = tl.full((T,), -float("inf"), tl.float32)
    denom = tl.full((T,), 0, tl.float32)
    acc = tl.full((T, D), 0, tl.float32)
    for kb in range(tl.cdiv(NK, T)):
        krows = kb * T + tl.arange(0, T)
        kaddr = (bh * NK + krows[:, None]) * D + dim[None, :]
        k = tl.load(K + kaddr, mask=krows[:, None] < NK, other=0)
        v = tl.load(V + kaddr, mask=krows[:, None] < NK, other=0)
        ks = tl.load(Sk + bh * tl.cdiv(NK, T) + kb)
        vs = tl.load(Sv + bh * tl.cdiv(NK, T) + kb)
        logits = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32) * (qs * ks * SCALE)
        logits = tl.where(krows[None, :] < NK, logits, -float("inf"))
        tile_max = tl.max(logits, axis=1)
        new_max = tl.maximum(maximum, tile_max)
        old_weight = tl.exp(maximum - new_max)
        tile_weight = tl.exp(tile_max - new_max)
        p_tile = tl.exp(logits - tile_max[:, None])
        p8 = libdevice.rint(p_tile * 127.0).to(tl.int8)
        acc = acc * old_weight[:, None] + tl.dot(p8, v, out_dtype=tl.int32).to(tl.float32) * (
            tile_weight[:, None] * (vs / 127.0)
        )
        denom = denom * old_weight + tile_weight * tl.sum(p_tile, axis=1)
        maximum = new_max
    tl.store(O + qaddr, acc / denom[:, None], mask=qrows[:, None] < NQ)
    tl.store(LSE + bh * NQ + qrows, maximum + tl.log(denom), mask=qrows < NQ)


@triton.jit
def _backward(
    Q,
    K,
    Vfp,
    Sq,
    Sk,
    DO,
    DO8,
    Sdo,
    LSE,
    Delta,
    DQ,
    DK,
    DV,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    D: tl.constexpr,
    T: tl.constexpr,
    SCALE: tl.constexpr,
    DQ_PASS: tl.constexpr,
):
    fixed, bh = tl.program_id(0), tl.program_id(1)
    lanes = tl.arange(0, T)
    dim = tl.arange(0, D)
    grad = tl.full((T, D), 0, tl.float32)
    grad_v = tl.full((T, D), 0, tl.float32)
    for variable in range(tl.cdiv(NK if DQ_PASS else NQ, T)):
        qb = fixed if DQ_PASS else variable
        kb = variable if DQ_PASS else fixed
        qr, kr = qb * T + lanes, kb * T + lanes
        qa = (bh * NQ + qr[:, None]) * D + dim[None, :]
        ka = (bh * NK + kr[:, None]) * D + dim[None, :]
        q = tl.load(Q + qa, mask=qr[:, None] < NQ, other=0)
        k = tl.load(K + ka, mask=kr[:, None] < NK, other=0)
        qs = tl.load(Sq + bh * tl.cdiv(NQ, T) + qb)
        ks = tl.load(Sk + bh * tl.cdiv(NK, T) + kb)
        lse = tl.load(LSE + bh * NQ + qr, mask=qr < NQ, other=0)
        delta = tl.load(Delta + bh * NQ + qr, mask=qr < NQ, other=0)
        logits = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32) * (qs * ks * SCALE)
        p = tl.exp(
            tl.where((qr[:, None] < NQ) & (kr[None, :] < NK), logits - lse[:, None], -float("inf"))
        )
        do = tl.load(DO + qa, mask=qr[:, None] < NQ, other=0).to(tl.float16)
        v = tl.load(Vfp + ka, mask=kr[:, None] < NK, other=0).to(tl.float16)
        # dP is the sole backward matmul with FP16 inputs. Apply the attention scale to dS once.
        dp = tl.dot(do, tl.trans(v), out_dtype=tl.float32)
        ds = p * (dp - delta[:, None]) * SCALE
        dss = _block_scale(ds)
        ds8 = _encode(ds, dss)
        if DQ_PASS:
            grad += tl.dot(ds8, k, out_dtype=tl.int32).to(tl.float32) * (dss * ks)
        else:
            grad += tl.dot(tl.trans(ds8), q, out_dtype=tl.int32).to(tl.float32) * (dss * qs)
            do8 = tl.load(DO8 + qa, mask=qr[:, None] < NQ, other=0)
            dos = tl.load(Sdo + bh * tl.cdiv(NQ, T) + qb)
            ps = _block_scale(p)
            p8 = _encode(p, ps)
            grad_v += tl.dot(tl.trans(p8), do8, out_dtype=tl.int32).to(tl.float32) * (ps * dos)
    rows = fixed * T + lanes
    if DQ_PASS:
        addr = (bh * NQ + rows[:, None]) * D + dim[None, :]
        tl.store(DQ + addr, grad, mask=rows[:, None] < NQ)
    else:
        addr = (bh * NK + rows[:, None]) * D + dim[None, :]
        tl.store(DK + addr, grad, mask=rows[:, None] < NK)
        tl.store(DV + addr, grad_v, mask=rows[:, None] < NK)


def _quantize(x):
    b, h, n, d = x.shape
    blocks = triton.cdiv(n, TILE)
    quant = torch.empty_like(x, dtype=torch.int8)
    scales = torch.empty((b, h, blocks), dtype=torch.float32, device=x.device)
    _quantize_blocks[(blocks, b * h)](x, quant, scales, n, d, TILE)
    return quant, scales


class _SageBwdReconstruction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value):
        q, k, v = (a.transpose(1, 2).contiguous() for a in (query, key, value))
        b, h, nq, d = q.shape
        nk = k.shape[2]
        k32 = k.float()
        qi, qs = _quantize(q)
        ki, ks = _quantize(k32 - k32.mean(dim=2, keepdim=True))
        vi, vs = _quantize(v)
        out = torch.empty_like(q)
        lse = torch.empty((b, h, nq), device=q.device, dtype=torch.float32)
        _forward[(triton.cdiv(nq, TILE), b * h)](
            qi, ki, vi, qs, ks, vs, out, lse, nq, nk, d, TILE, 1 / math.sqrt(d)
        )
        ctx.save_for_backward(qi, ki, v, qs, ks, out, lse)
        return out.transpose(1, 2)

    @staticmethod
    def backward(ctx, grad_out):
        qi, ki, v, qs, ks, out, lse = ctx.saved_tensors
        b, h, nq, d = qi.shape
        nk = ki.shape[2]
        do = grad_out.transpose(1, 2).contiguous()
        do8, dos = _quantize(do)
        delta = (out.float() * do.float()).sum(-1)
        dq = torch.empty_like(out)
        # Centering is part of the forward graph. Accumulate dK in FP32 before its mean projection.
        dk = torch.empty_like(v, dtype=torch.float32)
        dv = torch.empty_like(v)
        args = (
            qi,
            ki,
            v,
            qs,
            ks,
            do,
            do8,
            dos,
            lse,
            delta,
            dq,
            dk,
            dv,
            nq,
            nk,
            d,
            TILE,
            1 / math.sqrt(d),
        )
        _backward[(triton.cdiv(nq, TILE), b * h)](*args, True)
        _backward[(triton.cdiv(nk, TILE), b * h)](*args, False)
        dk = (dk - dk.mean(dim=2, keepdim=True)).to(out.dtype)
        return tuple(a.transpose(1, 2) for a in (dq, dk, dv))


def sagebwd_reconstruction(query, key, value):
    """Dense non-causal attention, with K centering and a quantized surrogate gradient."""
    if query.ndim != 4 or key.ndim != 4 or key.shape != value.shape:
        raise ValueError("Expected BSHD query and same-shape BSHD key/value")
    if (
        query.shape[0] != key.shape[0]
        or query.shape[2:] != key.shape[2:]
        or min(query.shape + key.shape) < 1
    ):
        raise ValueError("Incompatible or empty batch, sequence, head or feature dimensions")
    if query.shape[-1] not in (64, 128):
        raise ValueError("Supported head widths are 64 and 128")
    if not query.is_cuda or not query.device == key.device == value.device:
        raise ValueError("Q, K and V must share a CUDA device")
    if (
        query.dtype not in (torch.float16, torch.bfloat16)
        or not query.dtype == key.dtype == value.dtype
    ):
        raise ValueError("Q, K and V must use the same FP16 or BF16 storage")
    return _SageBwdReconstruction.apply(query, key, value)
