# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""The fp32 closed-form reference backend: any device, any head dim, causal or not.

It materialises the ``[B, H, S, S]`` score matrix, so it is the oracle for tests and
the last resort of ``auto``, not a training kernel. The backward is the standard
FlashAttention decomposition written out with plain tensor ops, so it also documents
what every other backend computes.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch

from nunchux.attnbwd.backends.base import BackwardBackend, Capabilities, ForwardBackend
from nunchux.attnbwd.spec import AttnSpec

__all__ = ["ReferenceBackend", "reference_backward", "reference_forward"]


def _causal_mask(seq_q: int, seq_kv: int, device: torch.device) -> torch.Tensor:
    """Bottom-right aligned causal mask (True = attend), as FlashAttention defines it."""
    i = torch.arange(seq_q, device=device).view(-1, 1)
    j = torch.arange(seq_kv, device=device).view(1, -1)
    return j <= i + (seq_kv - seq_q)


def _expand_kv(x: torch.Tensor, heads: int) -> torch.Tensor:
    """Repeat KV heads for GQA: [B, S, H_kv, D] -> [B, S, H, D]."""
    hkv = x.shape[2]
    if hkv == heads:
        return x
    return x.repeat_interleave(heads // hkv, dim=2)


def _reduce_kv(g: torch.Tensor, heads_kv: int) -> torch.Tensor:
    """Sum GQA head groups back: [B, S, H, D] -> [B, S, H_kv, D]."""
    b, s, h, d = g.shape
    if h == heads_kv:
        return g
    return g.view(b, s, heads_kv, h // heads_kv, d).sum(3)


def _compute_dtype(t: torch.Tensor) -> torch.dtype:
    """fp64 stays fp64 (the oracle); everything else is computed in fp32."""
    return torch.float64 if t.dtype == torch.float64 else torch.float32


def reference_forward(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, scale: float, causal: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 (fp64 for fp64 inputs) attention: ``(out in q.dtype, lse [B,H,S] in nats)``."""
    heads, cd = q.shape[2], _compute_dtype(q)
    qf = q.to(cd).transpose(1, 2)
    kf = _expand_kv(k, heads).to(cd).transpose(1, 2)
    vf = _expand_kv(v, heads).to(cd).transpose(1, 2)
    s = (qf * scale) @ kf.transpose(-1, -2)
    if causal:
        s = s.masked_fill(~_causal_mask(s.shape[-2], s.shape[-1], s.device), float("-inf"))
    lse = torch.logsumexp(s, dim=-1)
    p = torch.exp(s - lse.unsqueeze(-1))
    out = (p @ vf).transpose(1, 2)
    return out.to(q.dtype), lse.contiguous()


def reference_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    *,
    scale: float,
    causal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The five-matmul backward from the saved ``(out, lse)`` (fp32, or fp64 for fp64 inputs)."""
    heads, heads_kv, cd = q.shape[2], k.shape[2], _compute_dtype(q)
    qf = q.to(cd).transpose(1, 2)
    kf = _expand_kv(k, heads).to(cd).transpose(1, 2)
    vf = _expand_kv(v, heads).to(cd).transpose(1, 2)
    of = out.to(cd).transpose(1, 2)
    dof = dout.to(cd).transpose(1, 2)
    s = (qf * scale) @ kf.transpose(-1, -2)
    if causal:
        s = s.masked_fill(~_causal_mask(s.shape[-2], s.shape[-1], s.device), float("-inf"))
    p = torch.exp(s - lse.to(cd).unsqueeze(-1))
    delta = (dof * of).sum(-1, keepdim=True)
    dp = dof @ vf.transpose(-1, -2)
    ds = p * (dp - delta)
    dq = scale * (ds @ kf)
    dk = scale * (ds.transpose(-1, -2) @ qf)
    dv = p.transpose(-1, -2) @ dof
    dq = dq.transpose(1, 2).to(q.dtype)
    dk = _reduce_kv(dk.transpose(1, 2), heads_kv).to(k.dtype)
    dv = _reduce_kv(dv.transpose(1, 2), heads_kv).to(v.dtype)
    return dq, dk, dv


class ReferenceBackend(ForwardBackend, BackwardBackend):
    """fp32 closed-form attention on any device."""

    name: ClassVar[str] = "reference"
    description: ClassVar[str] = "fp32 closed form, materialises S x S; the oracle"
    capabilities: ClassVar[Capabilities] = Capabilities(
        arches=None,
        device_types=frozenset({"cuda", "cpu"}),
        head_dims=None,
        dtypes=frozenset({torch.bfloat16, torch.float16, torch.float32, torch.float64}),
        causal=True,
        deterministic=True,
        gqa=True,
    )

    def forward(
        self, spec: AttnSpec, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kw: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return reference_forward(q, k, v, scale=spec.effective_scale, causal=spec.causal)

    def backward(
        self,
        spec: AttnSpec,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        dout: torch.Tensor,
        lse: torch.Tensor,
        **kw: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return reference_backward(
            q, k, v, out, dout, lse, scale=spec.effective_scale, causal=spec.causal
        )
