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

__all__ = [
    "VCAttention",
    "ValueGrouping",
    "forward_model",
    "value_permutation",
    "vc_attention",
    "vc_attention_ste",
]


def value_permutation(v: Tensor, iters: int = 6) -> Tensor:
    """``pi [B, H, S]``: the value tokens of every head sorted by k-means label (Lloyd, seeded).

    ``ceil(S / 128)`` clusters, so a cluster fills about one hardware block.
    """
    B, S, H, D = v.shape
    x = v.permute(0, 2, 1, 3).reshape(B * H, S, D).float()
    cent = _seed_centroids(v)
    k = cent.shape[1]
    label = torch.zeros(B * H, S, dtype=torch.long, device=v.device)
    for _ in range(iters):
        label = torch.cdist(x, cent).argmin(-1)
        one = torch.nn.functional.one_hot(label, k).float()
        count = one.sum(1).clamp_min(1.0)
        cent = torch.where(
            (one.sum(1) > 0).unsqueeze(-1), (one.transpose(1, 2) @ x) / count.unsqueeze(-1), cent
        )
    return torch.argsort(label, dim=-1, stable=True).reshape(B, H, S)


def _seed_centroids(v: Tensor) -> Tensor:
    """fp32 ``[B * H, K, D]``: ``ceil(S / 128)`` value rows of every head, evenly spaced."""
    B, S, H, D = v.shape
    k = max(1, math.ceil(S / ROWS))
    rows = v[:, torch.linspace(0, S - 1, k, device=v.device).round().long()]
    return rows.permute(0, 2, 1, 3).reshape(B * H, k, D).float().contiguous()


class ValueGrouping:
    """The value-guided order of one attention layer, recomputed every ``every`` calls.

    The paper reuses a grouping across steps (it recomputes every 4): k-means costs more than
    the attention kernel, and a stale order is still a permutation, so the output is the same
    in exact math; only how well the block means smooth the values drifts.

    Parameters
    ----------
    every : int, default 4
        Calls between two k-means runs.
    kernel : bool, default False
        Run k-means in the CUDA kernels of :mod:`nunchux.attnbwd.backends.vc_cuda`, starting
        each run after the first from the centroids of the one before (``warm`` iterations
        instead of 6). ``False``: :func:`value_permutation`, from scratch every time.
    warm : int, default 2
        Lloyd iterations of a warm run.
    """

    def __init__(self, every: int = 4, kernel: bool = False, warm: int = 2) -> None:
        self.every, self.kernel, self.warm = every, kernel, warm
        self.calls = 0
        self.pi: Tensor | None = None
        self.cent: Tensor | None = None

    def __call__(self, v: Tensor) -> Tensor:
        """``pi [B, H, S]`` for ``v [B, S, H, D]``."""
        cold = self.pi is None or self.pi.shape != (v.shape[0], v.shape[2], v.shape[1])
        if cold or self.calls % self.every == 0:
            self.pi = self._kmeans(v, cold) if self.kernel else value_permutation(v)
        self.calls += 1
        return self.pi

    def _kmeans(self, v: Tensor, cold: bool) -> Tensor:
        from nunchux.attnbwd.backends.vc_cuda import kmeans_order  # noqa: PLC0415

        if cold:
            self.cent = _seed_centroids(v)
        return kmeans_order(v, self.cent, 6 if cold else self.warm)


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
    def forward(ctx, q, k, v, scale, hb, smooth, pi, bwd, fwd):  # noqa: ANN001, ANN205, D102
        with torch.no_grad():
            if (
                fwd == bwd == "cuda"
            ):  # no decoded operand is needed: the model's rows to code tiles
                from nunchux.attnbwd.backends.vc_cuda import (  # noqa: PLC0415
                    forward_cuda,
                    quantize_operands,
                )

                saved = quantize_operands(q, k, v, pi, scale=scale, hb=hb, smooth=smooth)
                out, lse = forward_cuda(*saved)
            else:
                qh, kh, rh, mu = saved = _operands(q, k, v, scale, hb, smooth, pi)
                if fwd == "cuda":
                    from nunchux.attnbwd.backends.vc_cuda import (  # noqa: PLC0415
                        forward_cuda,
                        prepare_operands,
                    )

                    out, lse = forward_cuda(prepare_operands(qh, kh, rh), mu)
                elif fwd == "triton":
                    from nunchux.attnbwd.backends.vc_forward_triton import (  # noqa: PLC0415
                        forward_triton,
                    )

                    out, lse = forward_triton(qh, kh, rh, mu)
                elif fwd == "model":
                    out, lse = forward_model(qh, kh, rh, mu)
                else:
                    raise ValueError(f"unknown forward {fwd!r}")
                if bwd == "cuda":  # the backward reads code tiles: form them once, drop the bf16
                    from nunchux.attnbwd.backends.vc_cuda import prepare_operands  # noqa: PLC0415

                    saved = (prepare_operands(qh, kh, rh), mu)
            out = out.to(torch.bfloat16)
        # the returned tensor points at this node: saving that same object would be a cycle that
        # keeps every operand on the GPU until the garbage collector runs
        ctx.saved = (*saved, out.detach(), lse, pi)
        ctx.cfg = (scale, hb, bwd)
        return out.to(q.dtype)

    @staticmethod
    def backward(ctx, dout):  # noqa: ANN001, ANN205, D102
        scale, hb, bwd = ctx.cfg
        dout = dout.to(torch.bfloat16)
        if bwd == "cuda":
            from nunchux.attnbwd.backends.vc_cuda import launch, prepare_gradient  # noqa: PLC0415
            from nunchux.attnbwd.backends.vc_finish_triton import finish_grads  # noqa: PLC0415

            ops, mu, out, lse, pi = ctx.saved
            grads = launch(prepare_gradient(ops, out, dout, lse, mu))
            dq, dk, dv = finish_grads(*grads, pi, scale=scale, hb=hb)
        elif bwd == "ideal":
            qh, kh, rh, mu, out, lse, pi = ctx.saved
            dqh, dkh, dvp = (
                t.to(torch.bfloat16) for t in ref.ideal_backward(qh, kh, rh, out, dout, lse, mu)
            )
            dq, dk, dv = mx.core_to_input_grads(dqh, dkh, dvp, scale=scale, hb=hb)
            if pi is not None:
                dk, dv = _scatter(dk, pi), _scatter(dv, pi)
        else:
            raise ValueError(f"unknown backward {bwd!r}")
        return dq, dk, dv, None, None, None, None, None, None


def vc_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    scale: float | None = None,
    hb: int = 64,
    smooth: bool = True,
    permute: bool = True,
    grouping: ValueGrouping | None = None,
    bwd: str = "cuda",
    fwd: str = "model",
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
    grouping : ValueGrouping or None
        The layer's reused permutation; ``None`` runs k-means on every call.
    bwd : {"cuda", "ideal"}
        The backward: the FP8 tensor-core kernel, or the same rule in fp64 without the
        backward's own quantisation.
    fwd : {"model", "triton", "cuda"}
        The forward on the decoded operands: the fp64 torch model, the streaming bf16 Triton
        kernel of :mod:`nunchux.attnbwd.backends.vc_forward_triton` (same numbers to fp32
        rounding), or the FP8 tensor-core kernel
        (:func:`nunchux.attnbwd.backends.vc_cuda.forward_cuda`).
    """
    scale = 1.0 / math.sqrt(q.shape[-1]) if scale is None else scale
    with torch.no_grad():
        pi = (grouping or value_permutation)(v) if permute else None
    return VCAttention.apply(q, k, v, scale, hb, smooth, pi, bwd, fwd)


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
