# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Independent dense adjoint and directional finite-difference tests for the VC surrogate."""

import math

import pytest
import torch
from torch import Tensor

from nunchux.attnbwd.backends.vc_reference import (
    expcast_weight,
    value_permutation,
    vc_attention_reference,
)


def _ordered(x: Tensor, pi: Tensor) -> Tensor:
    """B,H,S,D order used by the separate dense oracle."""
    return torch.take_along_dim(x.transpose(1, 2), pi.unsqueeze(-1), dim=2)


def _tile_means(v: Tensor, block: int) -> Tensor:
    return torch.cat([x.mean(-2, keepdim=True).expand_as(x) for x in v.split(block, -2)], -2)


def _dense_oracle(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    dout: Tensor,
    pi: Tensor,
    block: int,
) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor], tuple[Tensor, Tensor, Tensor]]:
    """Use one materialized score matrix and manual adjoints, independent of online recurrence."""
    qs = q.transpose(1, 2)
    ks, vs = _ordered(k, pi), _ordered(v, pi)
    means = _tile_means(vs, block)
    residual = vs - means
    value_scale = residual.abs().amax(-2, keepdim=True) / 448.0
    value_scale = torch.where(value_scale == 0, torch.ones_like(value_scale), value_scale)
    rounded = (residual / value_scale).clamp(-448, 448).to(
        torch.float8_e4m3fn
    ).double() * value_scale
    scores = (qs @ ks.mT) / math.sqrt(q.shape[-1])
    prefix_maxima = torch.cummax(scores, dim=-1).values
    m = torch.cat([s[..., -1:].expand_as(s) for s in prefix_maxima.split(block, -1)], -1)
    base2 = (scores - m) / math.log(2)
    code = (8 * (base2 + 8) + 56 - 0.35).round().clamp(0, 120).byte()
    decoded = code.contiguous().view(torch.float8_e4m3fn).double() / 256
    lse = torch.logsumexp(scores, dim=-1, keepdim=True)
    approximate_weights = decoded * (m - lse).exp()
    exact_weights = (scores - lse).exp()
    output = approximate_weights @ rounded + exact_weights @ means
    grad_o = dout.transpose(1, 2)
    grad_s = exact_weights * (
        grad_o @ (rounded + means).mT - (grad_o * output).sum(-1, keepdim=True)
    )
    scale = q.shape[-1] ** -0.5
    grad_q = grad_s @ ks * scale
    grad_k = grad_s.mT @ qs * scale
    grad_r = approximate_weights.mT @ grad_o
    grad_v = grad_r + _tile_means((exact_weights - approximate_weights).mT @ grad_o, block)
    inverse = pi.argsort(-1).unsqueeze(-1)
    grads = (
        grad_q.transpose(1, 2),
        grad_k.take_along_dim(inverse, 2).transpose(1, 2),
        grad_v.take_along_dim(inverse, 2).transpose(1, 2),
    )
    # Offsets fix the quantization error at this operating point for a continuous local model.
    frozen = m, decoded - (scores - m).exp(), rounded - residual
    return output.transpose(1, 2), grads, frozen


def _local_model(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    pi: Tensor,
    block: int,
    frozen: tuple[Tensor, Tensor, Tensor],
) -> Tensor:
    m, prob_error, value_error = frozen
    ks, vs = _ordered(k, pi), _ordered(v, pi)
    means = _tile_means(vs, block)
    score = q.transpose(1, 2) @ ks.mT / math.sqrt(q.shape[-1])
    weight = (score - m).exp()
    rebase = (m - m.amax(-1, keepdim=True)).exp()
    weighted_residual = ((weight + prob_error) * rebase) @ (vs - means + value_error)
    exact_weight = weight * rebase
    return (
        (weighted_residual + exact_weight @ means) / exact_weight.sum(-1, keepdim=True)
    ).transpose(1, 2)


@pytest.mark.parametrize("peaked", [False, True])
def test_vc_dense_adjoint_and_local_surrogate(peaked: bool) -> None:
    rng = torch.Generator().manual_seed(20261130)

    def random(shape: tuple[int, ...]) -> Tensor:
        return torch.randn(shape, dtype=torch.float64, generator=rng)

    block = 128
    q = random((1, 13, 2, 128))
    k, v = random((1, 261, 2, 128)), random((1, 261, 2, 128))
    if peaked:
        q = 3 * k[:, ::19][:, : q.shape[1]].contiguous()
    dout = random(tuple(q.shape))
    pi = value_permutation(v, block)
    assert torch.equal(pi, value_permutation(v, block))
    assert torch.equal(pi.sort(-1).values, torch.arange(k.shape[1]).expand_as(pi))
    assert not torch.equal(pi, torch.arange(k.shape[1]).expand_as(pi))
    out_ref, manual, frozen = _dense_oracle(q, k, v, dout, pi, block)
    variables = tuple(x.detach().requires_grad_() for x in (q, k, v))
    output = vc_attention_reference(*variables, pi, block_size=block)
    automatic = torch.autograd.grad(output, variables, dout)
    torch.testing.assert_close(output, out_ref, atol=3e-13, rtol=1e-12)
    for analytical, measured in zip(manual, automatic, strict=True):
        torch.testing.assert_close(analytical, measured, atol=6e-13, rtol=1e-11)
    eps = 1e-5
    for i, variable in enumerate(variables):
        direction = random(tuple(variable.shape))
        direction /= direction.norm()
        perturbations = [torch.zeros_like(x) for x in (q, k, v)]
        perturbations[i] = direction
        positive = [x + eps * delta for x, delta in zip((q, k, v), perturbations, strict=True)]
        negative = [x - eps * delta for x, delta in zip((q, k, v), perturbations, strict=True)]
        d_out = (
            _local_model(*positive, pi, block, frozen) - _local_model(*negative, pi, block, frozen)
        ) / (2 * eps)
        torch.testing.assert_close(
            (d_out * dout).sum(), (direction * automatic[i]).sum(), atol=1e-8, rtol=3e-6
        )


def test_vc_e4m3_and_shifted_values() -> None:
    # Cross-check bit interpretation including the subnormal boundary and exact endpoint.
    code = torch.arange(0, 121, dtype=torch.uint8)
    s = ((code.double() - 119.65) / 8) * math.log(2)
    torch.testing.assert_close(
        expcast_weight(s), code.view(torch.float8_e4m3fn).double() / 256, rtol=0, atol=0
    )
    assert expcast_weight(torch.tensor([-1e4, 0.0])).tolist() == [0.0, 1.0]
    assert expcast_weight(torch.tensor([-1.6 * math.log(2)])).item() == 88 / 256
    q = torch.zeros(1, 5, 2, 4, dtype=torch.float64)
    k = torch.zeros(1, 131, 2, 4, dtype=torch.float64)
    constant = torch.arange(8, dtype=torch.float64).reshape(1, 1, 2, 4)
    for v in (constant.expand_as(k), torch.zeros_like(k)):
        y = vc_attention_reference(q, k, v)
        torch.testing.assert_close(y, v[:, :5], atol=0, rtol=0)


def test_vc_rejects_duplicate_key_positions() -> None:
    x = torch.ones(1, 8, 1, 2)
    with pytest.raises(ValueError, match="exactly once"):
        vc_attention_reference(x, x, x, torch.zeros(1, 1, 8, dtype=torch.long))
