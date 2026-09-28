"""Deterministic random inputs in the package layout ``[B, S, H, D]``."""

from __future__ import annotations

import torch


def make_qkv(
    batch: int,
    seq: int,
    heads: int,
    dim: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cuda",
    seed: int = 7,
    q_scale: float = 1.0,
    heads_kv: int | None = None,
    seq_kv: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(q, k, v, dout)`` drawn as N(0, 0.25); ``q_scale`` sharpens the attention."""
    g = torch.Generator(device=device).manual_seed(seed)
    heads_kv = heads if heads_kv is None else heads_kv
    seq_kv = seq if seq_kv is None else seq_kv

    def draw(shape: tuple[int, ...]) -> torch.Tensor:
        return (torch.randn(shape, device=device, generator=g, dtype=torch.float32) * 0.5).to(
            dtype
        )

    q = draw((batch, seq, heads, dim)) * q_scale
    k = draw((batch, seq_kv, heads_kv, dim))
    v = draw((batch, seq_kv, heads_kv, dim))
    dout = draw((batch, seq, heads, dim))
    return q.to(dtype), k, v, dout
