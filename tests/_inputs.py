"""Deterministic random inputs in the package layout ``[B, S, H, D]``."""

from __future__ import annotations

import math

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


REGIMES: dict[str, float] = {"flat": 1.0, "typical": 6.0, "sharp": 48.0, "extreme": 144.0}
"""Attention-sharpness regimes: the logit-spread multiplier over the flat case (plain
:func:`make_qkv`, spread std 0.25 at D = 128), realised by :func:`make_qkv_sharp` with
the per-channel gain :func:`channel_gain` (about 1, 4.9, 13.9 and 24 at D = 128)."""

SHARP_CHANNELS = 8
"""Default number of leading channels :func:`make_qkv_sharp` scales."""


def make_qkv_sharp(
    batch: int,
    seq: int,
    heads: int,
    dim: int,
    *,
    channels: int = SHARP_CHANNELS,
    gain: float = 1.0,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 7,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """:func:`make_qkv` with the first ``channels`` features of q AND k times ``gain``.

    Both sides carry the gain, as large QK-norm weights do, so those channels' logit
    contribution grows as ``gain**2`` and the logit spread as
    :func:`sharp_spread_factor`. ``gain=1`` is :func:`make_qkv` exactly.
    """
    q, k, v, dout = make_qkv(batch, seq, heads, dim, dtype=dtype, device=device, seed=seed)
    if gain != 1.0:
        q[..., :channels] = (q[..., :channels].float() * gain).to(dtype)
        k[..., :channels] = (k[..., :channels].float() * gain).to(dtype)
    return q, k, v, dout


def sharp_spread_factor(gain: float, dim: int, channels: int = SHARP_CHANNELS) -> float:
    """Predicted logit-spread ratio of :func:`make_qkv_sharp` at ``gain`` to the flat case.

    With iid features the logit variance is the sum over channels of the per-channel
    product variance; the sharpened channels contribute ``gain**4`` times theirs.
    """
    return math.sqrt((channels * gain**4 + (dim - channels)) / dim)


def channel_gain(spread: float, dim: int, channels: int = SHARP_CHANNELS) -> float:
    """The :func:`make_qkv_sharp` gain whose :func:`sharp_spread_factor` is ``spread``
    (``spread >= 1``): the inverse of that formula."""
    if spread < 1.0:
        raise ValueError(f"spread multiplier must be >= 1, got {spread}")
    return ((dim * spread**2 - (dim - channels)) / channels) ** 0.25


def logit_spread_std(
    q: torch.Tensor,
    k: torch.Tensor,
    scale: float,
    chunk: int = 128,
    n_query: int = 256,
    seed: int = 0,
) -> float:
    """Std of ``scale * q_i . (k_j - kc_chunk(j))`` over ``n_query`` random queries and
    every key, in fp32: the within-chunk logit spread a PiSA virtual token cannot carry.

    ``kc`` is the mean of k over the chunk's real rows (``[B, S, H, D]`` layout).
    """
    B, S, H, D = q.shape
    kf = k.float().transpose(1, 2)  # [B,H,S,D]
    n = math.ceil(S / chunk)
    kp = torch.nn.functional.pad(kf, (0, 0, 0, n * chunk - S)).reshape(B, H, n, chunk, D)
    lens = torch.full((n,), float(chunk), device=q.device)
    lens[-1] = S - (n - 1) * chunk
    kc = kp.sum(3) / lens.view(1, 1, n, 1)
    centred = kf - kc[:, :, torch.arange(S, device=q.device) // chunk]
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(S, generator=g)[: min(n_query, S)].to(q.device)
    qf = q.float().transpose(1, 2)[:, :, idx]  # [B,H,n_query,D]
    return float((scale * (qf @ centred.transpose(-1, -2))).std())
