"""Numeric helpers shared by the backend tests: the noise-floor rule and gradient runs."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

LOG2E = 1.4426950408889634


def maxabs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().float() - b.detach().float()).abs().max())


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.detach().float(), b.detach().float()
    return float((a - b).norm() / b.norm().clamp(min=1e-30))


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        torch.nn.functional.cosine_similarity(
            a.detach().float().flatten(), b.detach().float().flatten(), dim=0
        )
    )


def grads_of(
    fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dout: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(out, dq, dk, dv)`` in fp32 for ``fn`` via ``torch.autograd.grad`` (no accumulation)."""
    q_, k_, v_ = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    out = fn(q_, k_, v_)
    out = out[0] if isinstance(out, tuple) else out
    dq, dk, dv = torch.autograd.grad(out, (q_, k_, v_), dout.to(out.dtype))
    return out.detach().float(), dq.float(), dk.float(), dv.float()


def bf16_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    causal: bool = False,
) -> torch.Tensor:
    """A genuinely bf16 attention with the scale applied to K: the noise-floor implementation.

    It differs from the fp32 reference in every rounding step, which is what makes its
    error against fp32 a fair floor for a bf16 kernel.
    """
    scale = 1.0 / math.sqrt(q.shape[-1]) if scale is None else scale
    if k.shape[2] != q.shape[2]:  # GQA: repeat KV heads
        rep = q.shape[2] // k.shape[2]
        k, v = k.repeat_interleave(rep, dim=2), v.repeat_interleave(rep, dim=2)
    qh, kh, vh = (t.to(torch.bfloat16).transpose(1, 2) for t in (q, k, v))
    s = qh @ (kh * scale).transpose(-1, -2)
    if causal:
        sq, sk = s.shape[-2], s.shape[-1]
        i = torch.arange(sq, device=s.device).view(-1, 1)
        j = torch.arange(sk, device=s.device).view(1, -1)
        s = s.masked_fill(j > i + (sk - sq), float("-inf"))
    p = torch.softmax(s.float(), dim=-1).to(torch.bfloat16)
    return (p @ vh).transpose(1, 2)


def floor_check(
    kernel: tuple[torch.Tensor, ...],
    truth: tuple[torch.Tensor, ...],
    floor: tuple[torch.Tensor, ...],
    *,
    limits: tuple[float, ...] = (2.0, 3.0, 3.0, 3.0),
    labels: tuple[str, ...] = ("out", "dq", "dk", "dv"),
) -> list[tuple[str, float, float, float]]:
    """The FlashAttention pass rule. Returns rows (label, kernel_err, floor_err, ratio) and
    raises AssertionError listing every failing tensor."""
    rows, failures = [], []
    for lbl, kt, tt, ft, lim in zip(labels, kernel, truth, floor, limits, strict=True):
        ke, fe = maxabs(kt, tt), maxabs(ft, tt)
        ratio = ke / fe if fe > 0 else (0.0 if ke == 0 else float("inf"))
        rows.append((lbl, ke, fe, ratio))
        if ratio > lim:
            failures.append(
                f"{lbl}: kernel err {ke:.3e} vs floor {fe:.3e} (ratio {ratio:.2f} > {lim})"
            )
    assert not failures, "; ".join(failures)
    return rows
