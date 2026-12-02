# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Reference of the VC-Attention backward kernel: the same numbers in torch, fp64 products.

``emulate_backward`` takes what the kernel takes (``vc_cuda.Prepared``) and rounds where the
kernel rounds: the score times eight plus its column term in fp32, the ExpCast byte, the dS
product in fp32 and its E4M3 code, the scale codes clamped to a byte.
Products of codes are exact here and fp32-accumulated on the tensor core, so the two agree to
fp32 rounding except where that rounding moves a value across a byte boundary.

``ideal_backward`` is the same surrogate without the backward's own quantisation (no E4M3
``dO``, no E4M3 dS): what the FP8 products cost is the distance between the two.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from nunchux.attnbwd.backends.vc_cuda import (
    GROUP,
    LN2,
    LOG2E,
    ROWS,
    Prepared,
    e4m3_decode,
    e4m3_encode,
    pow2,
)

__all__ = ["emulate_backward", "ideal_backward", "probabilities"]

F64 = torch.float64


def _tile_exp(e: Tensor, rows_per: int) -> Tensor:
    """Per-group exponents ``[BH, G]`` -> per-row factors ``2^e`` ``[BH, G * rows_per, 1]``."""
    return pow2(e).repeat_interleave(rows_per, dim=1).unsqueeze(-1)


def _sf(e: Tensor) -> Tensor:
    """The value of a UE8M0 scale code for exponent ``e``: the code is clamped to 0..254."""
    return pow2((e + 127).clamp(0, 254) - 127)


def _unbh(x: Tensor, b: int, h: int, s: int) -> Tensor:
    """``[B * H, S_pad, D]`` -> ``[B, S, H, D]``."""
    return x[:, :s].reshape(b, h, s, -1).permute(0, 2, 1, 3)


def emulate_backward(prep: Prepared) -> tuple[Tensor, Tensor, Tensor]:
    """``(dq, dk, dv)`` fp64 ``[B, S, H, 128]`` as the kernel forms them, before the bf16 store."""
    B, H, Sq, Sk = prep.shape
    nq, nk, nb = prep.nq, prep.nk, prep.nb
    dev = prep.kq.device
    aux = prep.aux.long()
    eq, eh, eg = aux[:, 0, :, 0], aux[:, 0, :, 1:5].reshape(B * H, nq * 4), aux[..., 5]
    kd = e4m3_decode(prep.kq, F64) * _tile_exp(prep.ek.long(), ROWS)  # K^
    rd = e4m3_decode(prep.rq, F64) * _tile_exp(prep.er.long(), ROWS)  # R^
    qd = e4m3_decode(prep.qq, F64) * _tile_exp(eq, ROWS)  # Q^
    hn = e4m3_decode(prep.hq, F64)  # H^ / 2^eh
    live = (torch.arange(nk * ROWS, device=dev) < Sk).view(1, -1, 1)

    dq = torch.zeros(B * H, nq * ROWS, 128, device=dev, dtype=F64)
    dk = torch.zeros(B * H, nk * ROWS, 128, device=dev, dtype=F64)
    dv = torch.zeros_like(dk)
    for x in range(B * H):  # one head at a time: the [Sk, Sq] matrices are the memory
        # t = 8 (S2 - n), fp32; a key row past the end of the sequence has no bytes
        t = (8.0 * (kd[x] @ qd[x].T)).float() + prep.cb8[x].unsqueeze(0)
        t = torch.where(live[0], t, torch.full_like(t, -1.0e30))
        mx = t.reshape(nk * 4, GROUP, nq * 4, GROUP).amax(dim=(1, 3))
        ag = torch.clamp(torch.ceil(mx * 0.125), min=-1000.0)  # [NK * 4, NQ * 4], integer valued
        agf = ag.repeat_interleave(GROUP, 0).repeat_interleave(GROUP, 1)
        pb = (8.0 * (7.0 - agf)).float() + torch.tensor(55.65, dtype=torch.float32, device=dev)
        byte = torch.round(t + pb).clamp(0, 255).to(torch.uint8)
        byte = torch.where(live[0], byte, torch.zeros_like(byte))
        w = e4m3_decode(byte, F64)  # the forward's unnormalised probability, / 2^(A - 7)

        ehc = eh[x].repeat_interleave(GROUP).view(1, -1)  # per query column
        dv[x] = (w * _sf(agf.long() - 7 + ehc)) @ hn[x]

        # G = R^ H^T + cold, in units of 2^(eh + eg - 1); dS = E4M3(W * G), fp32 product
        blk = (
            torch.arange(nk, device=dev)
            if nb == nk
            else torch.zeros(nk, dtype=torch.long, device=dev)
        )
        egc = eg[x][blk].repeat_interleave(ROWS, 0).repeat_interleave(ROWS, 1)  # [Sk_pad, Sq_pad]
        cold = prep.cold[x][blk].repeat_interleave(ROWS, 0)
        g = ((rd[x] @ hn[x].T) * pow2(1 - egc)).float() + cold
        y = e4m3_decode(e4m3_encode(w.float() * g), F64)
        scale = egc + agf.long() + ehc - 8
        eqc = eq[x].repeat_interleave(ROWS).view(1, -1)
        ekr = prep.ek[x].long().repeat_interleave(ROWS).view(-1, 1)
        # the scale code of dS carries the exponent of the other operand's tile, as in the kernel
        dk[x] = LN2 * ((y * _sf(scale + eqc)) @ (e4m3_decode(prep.qq[x], F64)))
        dq[x] = LN2 * ((y * _sf(scale + ekr)).T @ (e4m3_decode(prep.kq[x], F64)))
    return _unbh(dq, B, H, Sq), _unbh(dk, B, H, Sk), _unbh(dv, B, H, Sk)


def probabilities(qh: Tensor, kh: Tensor, lse: Tensor) -> tuple[Tensor, Tensor]:
    """The forward's byte-estimated probabilities ``[Sq, Sk]`` of ONE head, and the exact softmax.

    ``qh [Sq, 128]``, ``kh [Sk, 128]`` decoded operands, ``lse [Sq]`` the forward's LSE (nats).
    The byte is written against the ceiling of the maximum of its row's 32-key block, as the
    forward does.
    """
    s2 = qh.double() @ kh.double().T
    sq, sk = s2.shape
    pad = (-sk) % GROUP
    sp = torch.nn.functional.pad(s2, (0, pad), value=-math.inf)
    ceil = torch.ceil(sp.reshape(sq, -1, GROUP).amax(-1)).repeat_interleave(GROUP, 1)[:, :sk]
    t = (
        (8.0 * s2).float()
        + (8.0 * (7.0 - ceil)).float()
        + torch.tensor(55.65, dtype=torch.float32)
    )
    byte = torch.round(t).clamp(0, 255).to(torch.uint8)
    w = e4m3_decode(byte, F64) * pow2(ceil - 7)
    lse2 = lse.double() * LOG2E
    return w * torch.exp2(-lse2).unsqueeze(-1), torch.softmax(s2 * LN2, dim=-1)


def ideal_backward(
    qh: Tensor,
    kh: Tensor,
    rh: Tensor,
    out: Tensor,
    dout: Tensor,
    lse: Tensor,
    mu: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Rule B without the backward's own quantisation, fp64: ``(dq, dk, dv)`` ``[B, S, H, 128]``.

    ``dS = P~ (G - dO . O)`` with the forward's byte probabilities ``P~``, ``G = dO Veff^T``,
    ``Veff = R^ + mu`` of the row's block; ``dq = ln2 dS K^``, ``dk = ln2 dS^T Q^``,
    ``dv = P~^T dO``. Arguments as :func:`~nunchux.attnbwd.backends.vc_cuda.prepare`.
    """
    B, Sq, H, _ = qh.shape
    Sk = kh.shape[1]
    dq = torch.zeros(B, Sq, H, 128, dtype=F64, device=qh.device)
    dk = torch.zeros(B, Sk, H, 128, dtype=F64, device=qh.device)
    dv = torch.zeros_like(dk)
    for b in range(B):
        for h in range(H):
            q, k = qh[b, :, h].double(), kh[b, :, h].double()
            veff = rh[b, :, h].double()
            if mu is not None:
                veff = veff + mu[b, :, h].double().repeat_interleave(ROWS, 0)[:Sk]
            do, o = dout[b, :, h].double(), out[b, :, h].double()
            pt, _ = probabilities(qh[b, :, h], kh[b, :, h], lse[b, h])
            g = do @ veff.T
            ds = pt * (g - (do * o).sum(-1, keepdim=True))
            dq[b, :, h] = LN2 * (ds @ k)
            dk[b, :, h] = LN2 * (ds.T @ q)
            dv[b, :, h] = pt.T @ do
    return dq, dk, dv
