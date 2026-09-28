# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""MXFP8 training mode: decoded operands in the forward, any core backward behind it.

The forward here is the pure-torch model of the nunchux MXFP8 kernel
(:mod:`nunchux.attnbwd.mxfp8_reference`): Hadamard rotation of q and k, the softmax
scale times log2(e) folded into q before quantization, e4m3 + ue8m0 per-32 rounding of
Q, K (along D) and V (along S), and probabilities formed exactly, rounded to MXFP8, or
byte-estimated. It stands in for the closed kernel until that kernel exposes its
LSE and row max for training.

The backward calls a registered backend on the decoded ``(Q̂, K̂, V̂, out, lse)`` with the
``folded`` extra (so FA4 and Triton apply ``1/log2(e)``), then maps the core gradients
back through the fold and the Hadamard transpose.
"""

from __future__ import annotations

from typing import Any

import torch

from nunchux.attnbwd.api import effective_name
from nunchux.attnbwd.select import resolve
from nunchux.attnbwd.spec import AttnSpec

__all__ = ["MXFP8Attention", "mxfp8_attention"]


class MXFP8Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, scale, hb, p_mode, beta, d_from, p_byte, bwd_name):  # noqa: ANN001, ANN205, D102
        from nunchux.attnbwd import mxfp8_reference as ref  # noqa: PLC0415

        with torch.no_grad():
            qh, kh, vh = ref.prepare(q, k, v, scale=scale, hb=hb, quant=True)
            qh, kh, vh = (
                t.to(torch.bfloat16) for t in (qh, kh, vh)
            )  # decoded MX values are exact in bf16
            o, lse, aux = ref.attention_forward(
                qh, kh, vh, p_mode=p_mode, beta=beta, ste=False, return_aux=True
            )
        ctx.save_for_backward(
            qh, kh, vh, o.to(torch.bfloat16), aux["o_ref"].to(torch.bfloat16), lse, aux["rowmax2"]
        )
        ctx.cfg = (scale, hb, beta, d_from, p_byte, bwd_name)
        return o.to(q.dtype)

    @staticmethod
    def backward(ctx, dout):  # noqa: ANN001, ANN205, D102
        from nunchux.attnbwd import mxfp8_reference as ref  # noqa: PLC0415

        qh, kh, vh, o, o_ref, lse, rowmax = ctx.saved_tensors
        scale, hb, beta, d_from, p_byte, bwd_name = ctx.cfg
        out = o_ref if d_from == "ref" else o
        extras: dict[str, Any] = {"folded": True}
        if p_byte:
            extras.update(p_byte=True, beta=beta, rowmax=rowmax)
        spec = AttnSpec.from_tensors(qh, kh, vh, scale=1.0, extras=extras)
        backend = resolve(bwd_name, spec, "bwd")
        dqh, dkh, dvh = backend.backward(
            spec, qh, kh, vh, out, dout.to(torch.bfloat16).contiguous(), lse, **extras
        )  # type: ignore[attr-defined]
        dq, dk, dv = ref.core_to_input_grads(
            dqh.float(), dkh.float(), dvh.float(), scale=scale, hb=hb
        )
        return (
            dq.to(dout.dtype),
            dk.to(dout.dtype),
            dv.to(dout.dtype),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def mxfp8_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    hb: int = 64,
    p_mode: str = "exact",
    beta: float = -0.35,
    d_from: str = "ref",
    p_byte: bool = False,
    bwd_backend: str | None = None,
) -> torch.Tensor:
    """MXFP8 attention with autograd on ``[B, S, H, D]`` bf16 inputs.

    ``p_mode`` forms the forward probabilities (``exact``, ``mx``, ``byte``); ``d_from``
    picks the row-term output (``ref`` = exact-P output, ``kernel`` = the forward's
    output); ``p_byte`` asks the backward for the byte-estimated P̃ in dV (Triton only).
    ``bwd_backend`` follows the usual resolution order.
    """
    if scale is None:
        scale = q.shape[-1] ** -0.5
    return MXFP8Attention.apply(
        q, k, v, scale, hb, p_mode, beta, d_from, p_byte, effective_name(bwd_backend, "bwd")
    )
