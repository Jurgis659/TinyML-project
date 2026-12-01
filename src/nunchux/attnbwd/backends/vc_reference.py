# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Noncausal training reference for V-Smooth and ExpCast-FP8 (arXiv:2609.15810, eqs. 4, 6, 7)."""

from __future__ import annotations

import math

import torch
from torch import Tensor


def _work_dtype(value: Tensor) -> torch.dtype:
    return torch.float64 if value.dtype == torch.float64 else torch.float32


@torch.no_grad()
def value_permutation(v: Tensor, block_size: int = 128, iterations: int = 3) -> Tensor:
    """Cluster value tokens separately for each head. Return stable (batch, head, key) indices."""
    if v.ndim != 4 or v.shape[1] < 1 or block_size < 1 or iterations < 1:
        raise ValueError("Expected nonempty BSHD values, a positive block size and iterations")
    values = v.detach().transpose(1, 2).to(_work_dtype(v))
    batch, heads, length, width = values.shape
    # Uneven cluster sizes are allowed. Physical tiles are formed after sorting labels.
    nclusters = min(32, math.ceil(length / block_size))
    token_indices = torch.arange(length, device=v.device)
    if nclusters == 1:
        return token_indices.expand(batch, heads, length)
    initial = torch.arange(nclusters, device=v.device) * length // nclusters
    centers = values.index_select(2, initial)
    for _ in range(iterations):
        # The squared norm of each token is constant across its candidate centers.
        score = 2 * (values @ centers.transpose(-2, -1)) - centers.square().sum(-1).unsqueeze(-2)
        labels = score.argmax(dim=-1)
        weights = torch.nn.functional.one_hot(labels, nclusters).to(values.dtype)
        counts = weights.sum(-2).unsqueeze(-1)
        center_sum = weights.transpose(-2, -1) @ values
        centers = torch.where(counts > 0, center_sum / counts.clamp_min(1), centers)
    score = 2 * (values @ centers.transpose(-2, -1)) - centers.square().sum(-1).unsqueeze(-2)
    return score.argmax(dim=-1).argsort(dim=-1, stable=True)


def gather_tokens(values: Tensor, permutation: Tensor) -> Tensor:
    batch, length, heads, width = values.shape
    if permutation.shape != (batch, heads, length) or permutation.dtype != torch.long:
        raise ValueError("Expected BHS int64 permutation")
    return values.gather(1, permutation.transpose(1, 2).unsqueeze(-1).expand(-1, -1, -1, width))


def prepare_values(v: Tensor, permutation: Tensor, block_size: int = 128) -> tuple[Tensor, Tensor]:
    """Return decoded E4M3 residuals (identity STE) and broadcast block means, both BSHD."""
    if block_size < 1:
        raise ValueError("Expected a positive block size")
    ordered = gather_tokens(v.to(_work_dtype(v)), permutation)
    means = torch.cat(
        [tile.mean(1, keepdim=True).expand_as(tile) for tile in ordered.split(block_size, dim=1)],
        dim=1,
    )
    residuals = ordered - means
    with torch.no_grad():
        max_abs = residuals.abs().amax(dim=1, keepdim=True)
        scale = torch.where(max_abs > 0, max_abs / 448.0, torch.ones_like(max_abs))
        decoded = (residuals / scale).clamp(-448, 448).to(torch.float8_e4m3fn).to(
            ordered.dtype
        ) * scale
    return decoded + (residuals - residuals.detach()), means


@torch.no_grad()
def expcast_weight(shifted_score: Tensor) -> Tensor:
    """Encode exp(s - running_max) in a byte and undo the 256× probability scale."""
    codes = torch.round(shifted_score * (8 * math.log2(math.e)) + 119.65).clamp(0, 120)
    exponents = torch.floor(codes / 8)
    mantissas = codes - 8 * exponents
    normal = torch.exp2(exponents - 7) * (1 + mantissas / 8)
    subnormal = mantissas / 512
    return torch.where(exponents == 0, subnormal, normal) / 256


def vc_attention_reference(
    q: Tensor, k: Tensor, v: Tensor, permutation: Tensor | None = None, *, block_size: int = 128
) -> Tensor:
    """Apply the training prototype. Accumulate in FP64 for FP64 inputs and FP32 otherwise."""
    if q.ndim != 4 or k.ndim != 4 or k.shape != v.shape or q.shape[0] != k.shape[0]:
        raise ValueError("Expected BSHD inputs with matching K and V")
    if q.shape[2:] != k.shape[2:] or min(k.shape) < 1 or q.shape[1] < 1 or block_size < 1:
        raise ValueError("Query and key head dimensions must match and inputs must be nonempty")
    if not (q.dtype == k.dtype == v.dtype and q.device == k.device == v.device):
        raise ValueError("Q, K and V must share a floating dtype and device")
    if q.dtype not in (torch.float64, torch.float32, torch.bfloat16, torch.float16):
        raise TypeError("Unsupported Q/K/V dtype")
    if permutation is None:
        permutation = value_permutation(v, block_size)
    else:
        ordered_ids = permutation.sort(-1).values
        expected_ids = torch.arange(k.shape[1], device=k.device).expand_as(permutation)
        if not torch.equal(ordered_ids, expected_ids):
            raise ValueError("Every token must occur exactly once per head")
    query = q.to(_work_dtype(q)).transpose(1, 2)
    key = gather_tokens(k.to(query.dtype), permutation).transpose(1, 2)
    residuals, means = prepare_values(v, permutation, block_size)
    residuals, means = residuals.transpose(1, 2), means.transpose(1, 2)
    scale = 1 / math.sqrt(q.shape[-1])
    maximum = torch.full_like(query[..., :1], -torch.inf)
    denominator = torch.zeros_like(maximum)
    numerator = torch.zeros_like(query)
    for offset in range(0, key.shape[-2], block_size):
        chunk = slice(offset, offset + block_size)
        scores = (query @ key[..., chunk, :].transpose(-2, -1)) * scale
        new_max = torch.maximum(maximum, scores.detach().amax(dim=-1, keepdim=True))
        carry = (maximum - new_max).exp()
        shifted = scores - new_max
        exact = shifted.exp()
        approximate = expcast_weight(shifted) + (exact - exact.detach())
        mass = exact.sum(dim=-1, keepdim=True)
        numerator = (
            carry * numerator
            + approximate @ residuals[..., chunk, :]
            + mass * means[..., offset : offset + 1, :]
        )
        denominator = carry * denominator + mass
        maximum = new_max
    return (numerator / denominator).transpose(1, 2).to(q.dtype)
