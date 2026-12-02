# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""VC-Attention training mode: the low-bit forward of arXiv 2609.15810, an FP8 backward behind it.

The forward is a torch model of VC-Attention on top of the MXFP8 operand rules of
:mod:`nunchux.attnbwd.mxfp8_reference` (Hadamard rotation of q and k, the softmax scale times
log2(e) folded into q, E4M3 with a power-of-two scale per 32):

V-Smooth
    The value tokens are grouped by a small k-means and K, V are permuted together (the output
    does not change in exact math). Each block of 128 permuted value rows gives up its mean,
    which is kept in bf16; only the residual is quantised. The mean is restored from the row
    sum of the probabilities.
ExpCast
    The probability byte is written from the log2-domain score against the ceiling of the
    maximum of its row's 32-key block, ``byte = rne(8 (s - ceil) + 8 * 7 + 55.65)``; the row
    sum is the sum of the decoded bytes, and the LSE is its logarithm.

It stands in for a forward kernel with those two mechanisms. The internal MXFP8 kernel has the
second one only, with the same byte rule, but accumulates its row sum in E4M3 pairs
(``QADD4``), which moves the output by 0.1 to 0.3% from the model here.

Three backwards for the same forward:

``cuda``
    :mod:`nunchux.attnbwd.backends.vc_cuda`, every product on the FP8 tensor core.
``ideal``
    The same rule without the backward's own quantisation, fp64 (what ``cuda`` approximates).
``ste`` (:func:`vc_attention_ste`)
    Autograd of the straight-through graph of the notes: the exact softmax Jacobian with the
    row term from the reference probabilities ("rule A"). The surrogate's own gradient.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from nunchux.attnbwd import mxfp8_reference as mx
from nunchux.attnbwd.backends import _vc_reference as ref
from nunchux.attnbwd.backends.vc_cuda import GROUP, LN2, ROWS, e4m3_decode, pow2

__all__ = ["VCAttention", "forward_model", "value_permutation", "vc_attention", "vc_attention_ste"]


def value_permutation(v: Tensor, iters: int = 6) -> Tensor:
    """``pi [B, H, S]``: the value tokens of every head sorted by k-means label (Lloyd, seeded).

    ``ceil(S / 128)`` clusters, so a cluster fills about one hardware block.
    """
    B, S, H, D = v.shape
    x = v.permute(0, 2, 1, 3).reshape(B * H, S, D).float()
    k = max(1, math.ceil(S / ROWS))
    cent = x[:, torch.linspace(0, S - 1, k, device=v.device).round().long()]
    label = torch.zeros(B * H, S, dtype=torch.long, device=v.device)
    for _ in range(iters):
        label = torch.cdist(x, cent).argmin(-1)
        one = torch.nn.functional.one_hot(label, k).float()
        count = one.sum(1).clamp_min(1.0)
        cent = torch.where(
            (one.sum(1) > 0).unsqueeze(-1), (one.transpose(1, 2) @ x) / count.unsqueeze(-1), cent
        )
    return torch.argsort(label, dim=-1, stable=True).reshape(B, H, S)


def _gather(x: Tensor, pi: Tensor) -> Tensor:
    """Rows of ``x [B, S, H, D]`` in the order ``pi [B, H, S]``."""
    return torch.gather(x, 1, pi.permute(0, 2, 1).unsqueeze(-1).expand_as(x))


def _scatter(x: Tensor, pi: Tensor) -> Tensor:
    """The inverse of :func:`_gather`: ``out[pi] = x``."""
    return torch.zeros_like(x).scatter(1, pi.permute(0, 2, 1).unsqueeze(-1).expand_as(x), x)


def _block_means(vp: Tensor) -> Tensor:
    """Means of the 128-row blocks of ``vp [B, S, H, D]`` (a short last block: over its rows)."""
    B, S, H, D = vp.shape
    nk = math.ceil(S / ROWS)
    pad = torch.nn.functional.pad(vp, (0, 0, 0, 0, 0, nk * ROWS - S))
    count = torch.full((nk,), float(ROWS), device=vp.device, dtype=vp.dtype)
    count[-1] = S - (nk - 1) * ROWS
    return pad.reshape(B, nk, ROWS, H, D).sum(2) / count.view(1, nk, 1, 1)


def _expand_blocks(mu: Tensor, s: int) -> Tensor:
    """``[B, NK, H, D]`` -> ``[B, S, H, D]``: every row gets its block's mean."""
    return mu.repeat_interleave(ROWS, dim=1)[:, :s]


def _bytes(qh: Tensor, kh: Tensor) -> tuple[Tensor, Tensor]:
    """Scores ``[B, H, Sq, Sk]`` (log2 units, fp64) and the unnormalised byte probabilities."""
    s2 = torch.einsum("bqhd,bkhd->bhqk", qh.double(), kh.double())
    sk = s2.shape[-1]
    pad = torch.nn.functional.pad(s2, (0, (-sk) % GROUP), value=-math.inf)
    ceil = torch.ceil(pad.reshape(*s2.shape[:3], -1, GROUP).amax(-1))
    ceil = ceil.repeat_interleave(GROUP, -1)[..., :sk]
    t = (8.0 * s2).float() + ((8.0 * (7.0 - ceil)).float() + 55.65)
    w = e4m3_decode(torch.round(t).clamp(0, 255).to(torch.uint8), torch.float64)
    return s2, w * pow2(ceil - 7)


def forward_model(qh: Tensor, kh: Tensor, rh: Tensor, mu: Tensor | None) -> tuple[Tensor, Tensor]:
    """The VC forward on decoded operands: ``(out [B, Sq, H, D] fp64, lse [B, H, Sq] fp32 nats)``.

    ``out = (W R^ + rowsum_block(W) mu) / rowsum(W)`` with ``W`` the decoded probability bytes.
    """
    _, w = _bytes(qh, kh)
    den = w.sum(-1)
    veff = rh.double()
    if mu is not None:
        veff = veff + _expand_blocks(mu.double(), rh.shape[1])
    out = torch.einsum("bhqk,bkhd->bqhd", w / den.unsqueeze(-1), veff)
    return out, torch.log(den).float()


def _operands(
    q: Tensor, k: Tensor, v: Tensor, scale: float, hb: int, smooth: bool, pi: Tensor | None
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    """Decoded ``(Q^, K^ permuted, R^, mu)`` in bf16 from the model's q, k, v."""
    qh, kh, _ = mx.prepare(q, k, v, scale=scale, hb=hb, quant=True)
    if pi is not None:
        kh, v = _gather(kh, pi), _gather(v, pi)
    if smooth:
        mu = _block_means(v.float()).to(torch.bfloat16)
        r = v.float() - _expand_blocks(mu.float(), v.shape[1])
    else:
        mu, r = None, v.float()
    return qh, kh, mx.mx_quant(r, axis=1).to(torch.bfloat16), mu


class VCAttention(torch.autograd.Function):
    """VC forward model; ``cuda`` (FP8 kernel) or ``ideal`` (fp64, unquantised) backward."""

    @staticmethod
    def forward(ctx, q, k, v, scale, hb, smooth, permute, bwd):  # noqa: ANN001, ANN205, D102
        with torch.no_grad():
            pi = value_permutation(v) if permute else None
            qh, kh, rh, mu = _operands(q, k, v, scale, hb, smooth, pi)
            out, lse = forward_model(qh, kh, rh, mu)
            out = out.to(torch.bfloat16)
        ctx.saved = (qh, kh, rh, mu, out, lse, pi)
        ctx.cfg = (scale, hb, bwd)
        return out.to(q.dtype)

    @staticmethod
    def backward(ctx, dout):  # noqa: ANN001, ANN205, D102
        qh, kh, rh, mu, out, lse, pi = ctx.saved
        scale, hb, bwd = ctx.cfg
        dout = dout.to(torch.bfloat16)
        if bwd == "cuda":
            from nunchux.attnbwd.backends.vc_cuda import vc_cuda_backward  # noqa: PLC0415

            dqh, dkh, dvp = vc_cuda_backward(qh, kh, rh, out, dout, lse, mu)
        elif bwd == "ideal":
            dqh, dkh, dvp = (
                t.to(torch.bfloat16) for t in ref.ideal_backward(qh, kh, rh, out, dout, lse, mu)
            )
        else:
            raise ValueError(f"unknown backward {bwd!r}")
        dq, dk, dv = mx.core_to_input_grads(dqh, dkh, dvp, scale=scale, hb=hb)
        if pi is not None:
            dk, dv = _scatter(dk, pi), _scatter(dv, pi)
        return dq, dk, dv, None, None, None, None, None


def vc_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    scale: float | None = None,
    hb: int = 64,
    smooth: bool = True,
    permute: bool = True,
    bwd: str = "cuda",
) -> Tensor:
    """VC-Attention on ``[B, S, H, 128]`` operands, trainable.

    Parameters
    ----------
    q, k, v : Tensor
        ``[B, S, H, 128]`` bf16.
    scale : float or None
        Softmax scale; ``1 / sqrt(128)`` when ``None``.
    hb : int, default 64
        Hadamard block of the q / k rotation (0: none).
    smooth : bool, default True
        V-Smooth block demeaning.
    permute : bool, default True
        V-Smooth value-guided permutation of K and V.
    bwd : {"cuda", "ideal"}
        The backward: the FP8 tensor-core kernel, or the same rule in fp64 without the
        backward's own quantisation.
    """
    scale = 1.0 / math.sqrt(q.shape[-1]) if scale is None else scale
    return VCAttention.apply(q, k, v, scale, hb, smooth, permute, bwd)


def vc_attention_ste(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    scale: float | None = None,
    hb: int = 64,
    smooth: bool = True,
    permute: bool = True,
) -> Tensor:
    """The same forward value, differentiated by autograd through the straight-through graph.

    Every quantised quantity keeps its forward value and borrows the derivative of its smooth
    counterpart: the operands the identity, the byte probabilities the exact softmax. This is
    the gradient the surrogate defines ("rule A" of the notes), in fp64.
    """
    scale = 1.0 / math.sqrt(q.shape[-1]) if scale is None else scale
    with torch.no_grad():
        pi = value_permutation(v) if permute else None
        qh, kh, rh, mu = _operands(q, k, v, scale, hb, smooth, pi)
        _, w = _bytes(qh, kh)
        pt = w / w.sum(-1, keepdim=True)
    s = q.shape[1]
    fold = scale * mx.LOG2E
    qs = mx.ste(mx.rotate(q.double(), hb) * fold, qh.double())
    kp = k if pi is None else _gather(k, pi)
    vp = (v if pi is None else _gather(v, pi)).double()
    ks = mx.ste(mx.rotate(kp.double(), hb), kh.double())
    if smooth:
        mean = _block_means(vp)
        res = vp - _expand_blocks(mean, s)
        rs, ms = mx.ste(res, rh.double()), mx.ste(mean, mu.double())
    else:
        rs, ms = mx.ste(vp, rh.double()), None
    p = torch.softmax(torch.einsum("bqhd,bkhd->bhqk", qs, ks) * LN2, dim=-1)
    c = mx.ste(p, pt)
    out = torch.einsum("bhqk,bkhd->bqhd", c, rs)
    if ms is not None:
        nk = ms.shape[1]

        def blocks(x: Tensor) -> Tensor:  # row sums over each 128-key block
            return (
                torch.nn.functional.pad(x, (0, nk * ROWS - s))
                .reshape(*x.shape[:3], nk, ROWS)
                .sum(-1)
            )

        out = out + torch.einsum("bhqn,bnhd->bqhd", mx.ste(blocks(p), blocks(pt)), ms)
    return out.to(q.dtype)
