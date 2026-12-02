# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Pure-PyTorch reference for MXFP8 attention: STE forward and closed-form backward.

This module is the numerics spec for the ``sm100_mxfp8_attention`` kernel and its
backward. Everything is batched over ``[B, S, H, D]`` (NHD layout), non-causal,
square attention. There are no Python loops over batch or heads; every contraction
is a batched matmul on ``[B, H, S, D]`` transposes.

Number system (see ``nunchux.omni.engine.substrate.attention.identity``):

* Q and K are rotated along the head dim by a block-diagonal Sylvester Hadamard
  (``hb`` = 64), normalized ``1/sqrt(hb)``, orthogonal and symmetric. V is never
  rotated.
* MX rounding: e4m3 values under a shared ue8m0 (power-of-two) scale per 32
  contiguous elements along one axis, ``scale = 2**ceil(log2(amax / 448))``. Q, K
  blocks run along the head dim; V blocks run along the KV (sequence) axis, since V
  is the B operand of the PV matmul.
* The softmax scale and ``log2(e)`` are folded into Q BEFORE quantization, so
  ``Qh @ Kh^T`` is already a base-2 score.
* The forward's probabilities can be exact (``p_mode="exact"``), the exact
  exponential rounded to MX along the KV axis (``"mx"``), or the ExpCast-style byte
  estimate of ``2**u`` (``"byte"``). The row sum ``l`` always sums the EXACT
  exponentials.

Gradients: rounding is wrapped in an identity straight-through estimator, so autograd
through :func:`mxfp8_attention` gives the "regular softmax Jacobian at exact P" rule
with ``dV = Pt^T dO``; :func:`attention_backward` writes the same thing in closed form
and is verified against it in ``tests/attnbwd/reference/test_mxfp8_reference.py``.

Everything works in fp64, fp32 and bf16 (bf16 is upcast to fp32 internally). The GPU
harness depends on these numerics: do not change them without re-verifying the kernels.
"""

from __future__ import annotations

import functools
import math

import torch
from torch import Tensor
from torch.autograd.function import FunctionCtx

LOG2E = 1.4426950408889634
"""log2(e): the base change folded into Q so the kernel can use exp2."""

E4M3_MAX = 448.0
"""Largest finite e4m3 magnitude (``float8_e4m3fn`` has no infinity)."""

MX_BLOCK = 32
"""Elements per shared ue8m0 scale (OCP MX)."""


# --------------------------------------------------------------------------
# dtype helpers
# --------------------------------------------------------------------------


def _compute_dtype(*tensors: Tensor) -> torch.dtype:
    """fp64 if any input is fp64, else fp32 (bf16 and fp16 are upcast)."""
    for t in tensors:
        if t.dtype == torch.float64:
            return torch.float64
    return torch.float32


def _upcast(x: Tensor) -> Tensor:
    """Return ``x`` in fp32 unless it already is fp32 or fp64."""
    if x.dtype in (torch.float32, torch.float64):
        return x
    return x.float()


# --------------------------------------------------------------------------
# straight-through estimator
# --------------------------------------------------------------------------


class _STE(torch.autograd.Function):
    """Identity straight-through estimator.

    Forward returns ``actual`` exactly (bit for bit); backward routes the incoming
    gradient to ``ref`` unchanged. This is the same function as
    ``ref + (actual - ref).detach()`` but avoids the one-ulp rounding of that
    expression, so quantized values stay bit-exact.
    """

    @staticmethod
    def forward(ctx: FunctionCtx, ref: Tensor, actual: Tensor) -> Tensor:  # type: ignore[override]
        ctx.ref_dtype = ref.dtype
        return actual.clone()

    @staticmethod
    def backward(ctx: FunctionCtx, grad: Tensor) -> tuple[Tensor, None]:  # type: ignore[override]
        return grad.to(ctx.ref_dtype), None


def ste(ref: Tensor, actual: Tensor) -> Tensor:
    """Identity straight-through estimator.

    Parameters
    ----------
    ref : Tensor
        The differentiable value; receives the incoming gradient unchanged.
    actual : Tensor
        The value returned in the forward pass (its graph is detached).

    Returns
    -------
    Tensor
        ``actual``, bit for bit, whose gradient flows to ``ref``.
    """
    return _STE.apply(ref, actual.detach())


_ste = ste
"""Alias used where a keyword argument named ``ste`` shadows the function."""


# --------------------------------------------------------------------------
# Hadamard rotation
# --------------------------------------------------------------------------


@functools.cache
def hadamard(hb: int, device: torch.device | str | None, dtype: torch.dtype) -> Tensor:
    """Normalized Sylvester Hadamard matrix of order ``hb``.

    Cached per ``(hb, device, dtype)``: building it costs more than a small rotation. Callers
    must not modify the result in place.

    Parameters
    ----------
    hb : int
        Order of the matrix; a positive power of two.
    device : torch.device or str or None
        Device of the result.
    dtype : torch.dtype
        Dtype of the result.

    Returns
    -------
    Tensor
        ``[hb, hb]`` matrix scaled by ``1/sqrt(hb)``, so it is orthogonal and
        symmetric: ``H @ H.T == I``.

    Raises
    ------
    ValueError
        If ``hb`` is not a positive power of two.
    """
    if hb <= 0 or (hb & (hb - 1)) != 0:
        raise ValueError(f"hadamard block {hb} must be a positive power of two")
    h = torch.ones((1, 1), dtype=dtype, device=device)
    n = 1
    while n < hb:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        n *= 2
    return h / math.sqrt(hb)


def rotate(x: Tensor, hb: int) -> Tensor:
    """Blockwise ``x @ H`` along the last dim.

    Parameters
    ----------
    x : Tensor
        Any shape ``[..., D]`` with ``D`` a multiple of ``hb``. bf16 input is
        rotated in fp32 and cast back to bf16.
    hb : int
        Hadamard block size; ``0`` returns ``x`` itself (the identity).

    Returns
    -------
    Tensor
        The rotated tensor, same shape and dtype as ``x``.

    Raises
    ------
    ValueError
        If ``D`` is not a multiple of ``hb``.
    """
    if hb == 0:
        return x
    d = x.shape[-1]
    if d % hb:
        raise ValueError(f"head dim {d} is not a multiple of the hadamard block {hb}")
    xc = _upcast(x)
    h = hadamard(hb, x.device, xc.dtype)
    y = (xc.reshape(*x.shape[:-1], d // hb, hb) @ h).reshape(x.shape)
    return y.to(x.dtype)


def unrotate(x: Tensor, hb: int) -> Tensor:
    """Blockwise ``x @ H.T`` along the last dim: the inverse of :func:`rotate`.

    Parameters
    ----------
    x : Tensor
        Any shape ``[..., D]`` with ``D`` a multiple of ``hb``.
    hb : int
        Hadamard block size; ``0`` returns ``x`` itself (the identity).

    Returns
    -------
    Tensor
        The un-rotated tensor, same shape and dtype as ``x``.

    Raises
    ------
    ValueError
        If ``D`` is not a multiple of ``hb``.
    """
    if hb == 0:
        return x
    d = x.shape[-1]
    if d % hb:
        raise ValueError(f"head dim {d} is not a multiple of the hadamard block {hb}")
    xc = _upcast(x)
    h = hadamard(hb, x.device, xc.dtype)
    y = (xc.reshape(*x.shape[:-1], d // hb, hb) @ h.T).reshape(x.shape)
    return y.to(x.dtype)


# --------------------------------------------------------------------------
# MX rounding
# --------------------------------------------------------------------------


def _blocks_along(x: Tensor, axis: int) -> tuple[Tensor, int]:
    """Move ``axis`` last and split it into blocks of 32; returns (blocks, axis)."""
    axis = axis % x.ndim
    n = x.shape[axis]
    if n % MX_BLOCK:
        raise ValueError(f"axis {axis} of length {n} is not a multiple of {MX_BLOCK}")
    moved = x.movedim(axis, -1)
    blocks = moved.reshape(*moved.shape[:-1], n // MX_BLOCK, MX_BLOCK)
    return blocks, axis


def _unblock(blocks: Tensor, axis: int, shape: torch.Size) -> Tensor:
    """Inverse of :func:`_blocks_along`."""
    moved_shape = list(shape)
    moved_shape.append(moved_shape.pop(axis))
    return blocks.reshape(moved_shape).movedim(-1, axis)


def mx_quant(x: Tensor, axis: int) -> Tensor:
    """Fake MXFP8 roundtrip: e4m3 values under one ue8m0 scale per 32 elements.

    Scale rule (house rule from ``_fake_mxfp8``): ``2**ceil(log2(amax/448))`` per
    block of 32 contiguous elements along ``axis``, ``1`` for an all-zero block. A
    ragged axis is zero-padded to a multiple of 32, quantized and sliced back; zero
    entries never raise a block's amax, so the real entries round exactly as in the
    kernel, which pads the sequence internally. Not differentiable; wrap with
    :func:`ste`.

    Parameters
    ----------
    x : Tensor
        Input of any shape; bf16 and fp16 are quantized in fp32.
    axis : int
        The axis along which the 32-blocks run.

    Returns
    -------
    Tensor
        The decoded values, in the input dtype and shape (bf16 holds MX values
        losslessly).
    """
    n = x.shape[axis]
    if n % 32:
        # Ragged axis (e.g. S = 2091 along KV): zero-pad to a 32-multiple, quantize,
        # slice. Zero rows never raise a block's amax, so the real entries round
        # exactly as they would in the kernel, which pads S internally.
        pad = 32 - n % 32
        xp = torch.nn.functional.pad(x.movedim(axis, -1), (0, pad)).movedim(-1, axis)
        return mx_quant(xp, axis).narrow(axis, 0, n)
    xc = _upcast(x)
    blocks, ax = _blocks_along(xc, axis)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    exp = torch.where(amax > 0, (amax / E4M3_MAX).log2().ceil(), torch.zeros_like(amax))
    scale = torch.exp2(exp)
    q = (blocks / scale).to(torch.float8_e4m3fn).to(xc.dtype) * scale
    return _unblock(q, ax, xc.shape).to(x.dtype)


# --------------------------------------------------------------------------
# ExpCast-style byte estimate of 2**u
# --------------------------------------------------------------------------


def _e4m3_decode(code: Tensor) -> Tensor:
    """Decode a non-negative e4m3 byte (0..126) to its value, in ``code.dtype``."""
    e = torch.div(code, 8, rounding_mode="floor")
    m = code - 8 * e
    normal = torch.exp2(e - 7) * (1 + m / 8)
    subnormal = (2.0**-6) * (m / 8)
    return torch.where(e > 0, normal, subnormal)


def byte_exp2(u: Tensor, axis: int, beta: float = -0.35) -> Tensor:
    """ExpCast-style estimate of ``2**u`` written straight as e4m3 bytes.

    Per 32-block along ``axis``: ue8m0 scale exponent ``sc = floor(max u) - 7``,
    byte ``code = clamp(round(8*(u - sc) + 56 + beta), 0, 126)`` (round half to
    even), value ``e4m3_decode(code) * 2**sc``. A ragged axis is padded with
    ``-inf`` (decodes to 0 and never sets a block scale) and sliced back. Not
    differentiable; wrap with :func:`ste`.

    Parameters
    ----------
    u : Tensor
        Base-2 exponents, typically ``S2 - rowmax`` so every entry is ``<= 0``.
        Masked entries (``u == -inf``) give exactly 0.
    axis : int
        The axis along which the 32-blocks run.
    beta : float, default -0.35
        Rounding bias added before the byte rounding.

    Returns
    -------
    Tensor
        The estimate of ``2**u``, in the input dtype and shape.
    """
    n = u.shape[axis]
    if n % 32:
        # Ragged KV axis: pad with -inf (decodes to 0 and never sets a block scale),
        # slice after.
        pad = 32 - n % 32
        up = torch.nn.functional.pad(u.movedim(axis, -1), (0, pad), value=float("-inf")).movedim(
            -1, axis
        )
        return byte_exp2(up, axis, beta).narrow(axis, 0, n)
    uc = _upcast(u)
    blocks, ax = _blocks_along(uc, axis)
    bmax = blocks.amax(dim=-1, keepdim=True)
    bmax = torch.where(torch.isfinite(bmax), bmax, torch.zeros_like(bmax))
    sc = bmax.floor() - 7
    code = torch.round(8 * (blocks - sc) + 56 + beta).clamp(0, 126)
    val = _e4m3_decode(code) * torch.exp2(sc)
    val = torch.where(blocks == -math.inf, torch.zeros_like(val), val)
    return _unblock(val, ax, uc.shape).to(u.dtype)


# --------------------------------------------------------------------------
# prepare: rotate, fold, quantize
# --------------------------------------------------------------------------


def prepare(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    scale: float,
    hb: int = 64,
    quant: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Produce the decoded MXFP8 operands the kernel consumes.

    ``Qh = mx_quant(rotate(q, hb) * scale * LOG2E, axis=-1)`` (fold before
    quantizing), ``Kh = mx_quant(rotate(k, hb), axis=-1)``, ``Vh = mx_quant(v, axis=1)``
    (per 32 along the KV axis). Rounding is wrapped in an identity STE so gradients
    reach ``q, k, v``.

    Parameters
    ----------
    q, k, v : Tensor
        ``[B, S, H, D]`` with ``D`` a multiple of 32 and of ``hb``. bf16 inputs are
        processed in fp32 and cast back (lossless for MX values).
    scale : float
        The softmax scale, folded into ``Qh`` together with ``LOG2E``.
    hb : int, default 64
        Hadamard block size for ``q`` and ``k``; ``0`` disables the rotation.
    quant : bool, default True
        ``False`` skips the rounding (still rotates and folds): the identity
        quantizer.

    Returns
    -------
    tuple[Tensor, Tensor, Tensor]
        ``(Qh, Kh, Vh)`` in the input dtypes.

    Raises
    ------
    ValueError
        If the shapes differ, are not 4-D, or ``D`` is not a multiple of 32 and
        ``hb``.
    """
    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError(
            f"q/k/v shapes differ: {tuple(q.shape)} {tuple(k.shape)} {tuple(v.shape)}"
        )
    if q.ndim != 4:
        raise ValueError(f"expected [B, S, H, D], got {tuple(q.shape)}")
    d = q.shape[-1]
    if d % MX_BLOCK or (hb and d % hb):
        raise ValueError(f"head dim {d} must be a multiple of 32 and of hb={hb}")
    fold = scale * LOG2E
    qr = rotate(_upcast(q), hb) * fold
    kr = rotate(_upcast(k), hb)
    vr = _upcast(v)
    if quant:
        qh = ste(qr, mx_quant(qr, axis=-1))
        kh = ste(kr, mx_quant(kr, axis=-1))
        vh = ste(vr, mx_quant(vr, axis=1))
    else:
        qh, kh, vh = qr, kr, vr
    return qh.to(q.dtype), kh.to(k.dtype), vh.to(v.dtype)


# --------------------------------------------------------------------------
# forward
# --------------------------------------------------------------------------


def _nhd_to_bhsd(x: Tensor) -> Tensor:
    """``[B, S, H, D] -> [B, H, S, D]``."""
    return x.transpose(1, 2)


def _scores(qh: Tensor, kh: Tensor) -> Tensor:
    """Base-2 scores ``Qh @ Kh^T`` per (b, h): ``[B, H, S, S]``."""
    return _nhd_to_bhsd(qh) @ _nhd_to_bhsd(kh).transpose(-1, -2)


def _probabilities(s2: Tensor, p_mode: str, beta: float) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """From base-2 scores return ``(P, Pt, m, l)``.

    ``m`` is the (detached) row max, ``u = s2 - m``, ``E = exp2(u)``, ``l = sum(E)``
    over the exact exponentials, ``P = E / l``, and ``Pt`` is the mode's estimate:
    exact ``P``, ``mx_quant(E)/l`` or ``byte_exp2(u)/l``.
    """
    m = s2.detach().amax(dim=-1, keepdim=True)
    u = s2 - m
    e = torch.exp2(u)
    l = e.sum(dim=-1, keepdim=True)
    p = e / l
    if p_mode == "exact":
        pt = p
    elif p_mode == "mx":
        pt = mx_quant(e.detach(), axis=-1) / l.detach()
    elif p_mode == "byte":
        pt = byte_exp2(u.detach(), axis=-1, beta=beta) / l.detach()
    else:
        raise ValueError(f"unknown p_mode {p_mode!r}; expected exact, mx or byte")
    return p, pt, m, l


def attention_forward(
    Qh: Tensor,
    Kh: Tensor,
    Vh: Tensor,
    *,
    p_mode: str = "exact",
    beta: float = -0.35,
    ste: bool = True,
    return_aux: bool = False,
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, dict[str, Tensor]]:
    """Attention on decoded MXFP8 operands.

    ``S2 = Qh @ Kh^T`` (base 2; ``Qh`` carries ``scale * LOG2E``), ``m`` the row max,
    ``u = S2 - m``, ``E = exp2(u)``, ``l = sum(E)``, ``P = E / l``. The estimate
    ``Pt`` follows ``p_mode``; the output is ``O = P* @ Vh``. Materializes
    ``[B, H, S, S]``.

    Parameters
    ----------
    Qh, Kh, Vh : Tensor
        Decoded operands ``[B, S, H, D]`` from :func:`prepare`.
    p_mode : {"exact", "mx", "byte"}, default "exact"
        Which probability estimate ``Pt`` the output uses.
    beta : float, default -0.35
        Rounding bias of :func:`byte_exp2` (``p_mode="byte"`` only).
    ste : bool, default True
        With ``ste`` the output uses ``Pt`` in the forward pass and ``P``'s
        gradient; otherwise ``Pt`` directly.
    return_aux : bool, default False
        Also return the auxiliary dict described below.

    Returns
    -------
    O : Tensor
        ``[B, S, H, D]`` in ``Vh``'s dtype.
    LSE : Tensor
        ``[B, H, S]`` in nats, ``(m + log2 l) / LOG2E``, in the compute dtype (fp32
        for bf16/fp32 inputs, fp64 for fp64).
    aux : dict[str, Tensor]
        Only with ``return_aux=True``. Detached tensors: ``"o_ref"`` (``P @ Vh`` with
        the exact ``P``, same shape and dtype as ``O``), ``"rowmax2"`` (the base-2
        row max ``m``, ``[B, H, S]``) and ``"l"`` (the row sum of exact
        exponentials, ``[B, H, S]``), the latter two in the compute dtype.
    """
    cdt = _compute_dtype(Qh, Kh, Vh)
    qh, kh, vh = Qh.to(cdt), Kh.to(cdt), Vh.to(cdt)
    v_bhsd = _nhd_to_bhsd(vh)
    s2 = _scores(qh, kh)
    p, pt, m, l = _probabilities(s2, p_mode, beta)
    p_star = _ste(p, pt) if ste else pt
    o = (p_star @ v_bhsd).transpose(1, 2).to(Vh.dtype)
    lse = (m + torch.log2(l)).squeeze(-1) / LOG2E
    if not return_aux:
        return o, lse
    with torch.no_grad():
        o_ref = (p.detach() @ v_bhsd.detach()).transpose(1, 2).to(Vh.dtype)
    aux = {
        "o_ref": o_ref,
        "rowmax2": m.squeeze(-1).detach(),
        "l": l.squeeze(-1).detach(),
    }
    return o, lse, aux


# --------------------------------------------------------------------------
# manual backward
# --------------------------------------------------------------------------


def attention_backward(
    Qh: Tensor,
    Kh: Tensor,
    Vh: Tensor,
    dO: Tensor,
    O: Tensor,
    LSE_nats: Tensor,
    *,
    p_mode: str = "exact",
    beta: float = -0.35,
    d_from: str = "ref",
    dv_with: str = "ptilde",
) -> tuple[Tensor, Tensor, Tensor]:
    """Closed-form backward w.r.t. the DECODED operands ``Qh, Kh, Vh``.

    ``P = exp2(S2 - LSE * LOG2E)``, ``G = dO @ Vh^T``, ``dS = P * (G - D)`` in natural
    units, ``dQh = dS @ Kh / LOG2E``, ``dKh = dS^T @ Qh / LOG2E``. The caller applies
    :func:`core_to_input_grads`.

    Parameters
    ----------
    Qh, Kh, Vh : Tensor
        Decoded operands ``[B, S, H, D]``.
    dO, O : Tensor
        Output gradient and forward output, ``[B, S, H, D]``.
    LSE_nats : Tensor
        ``[B, H, S]`` logsumexp in nats from :func:`attention_forward`.
    p_mode : {"exact", "mx", "byte"}, default "exact"
        The forward's probability estimate (used for ``dVh`` with
        ``dv_with="ptilde"``).
    beta : float, default -0.35
        Rounding bias of :func:`byte_exp2` (``p_mode="byte"`` only).
    d_from : {"ref", "o"}, default "ref"
        ``D = rowsum(P * G)`` (``"ref"``) or ``rowsum(dO * O)`` (``"o"``).
    dv_with : {"ptilde", "p"}, default "ptilde"
        ``dVh = Pt^T @ dO`` (``"ptilde"``) or ``P^T @ dO`` (``"p"``).

    Returns
    -------
    tuple[Tensor, Tensor, Tensor]
        ``(dQh, dKh, dVh)`` in the operands' dtypes, shaped ``[B, S, H, D]``.

    Raises
    ------
    ValueError
        If ``d_from`` or ``dv_with`` is not one of the listed options.
    """
    if d_from not in ("ref", "o"):
        raise ValueError(f"d_from must be 'ref' or 'o', got {d_from!r}")
    if dv_with not in ("ptilde", "p"):
        raise ValueError(f"dv_with must be 'ptilde' or 'p', got {dv_with!r}")
    cdt = _compute_dtype(Qh, Kh, Vh, dO, O, LSE_nats)
    qh, kh, vh = (
        _nhd_to_bhsd(Qh.to(cdt)),
        _nhd_to_bhsd(Kh.to(cdt)),
        _nhd_to_bhsd(Vh.to(cdt)),
    )
    do, o = _nhd_to_bhsd(dO.to(cdt)), _nhd_to_bhsd(O.to(cdt))
    s2 = qh @ kh.transpose(-1, -2)
    p = torch.exp2(s2 - LSE_nats.to(cdt).unsqueeze(-1) * LOG2E)
    g = do @ vh.transpose(-1, -2)
    if d_from == "ref":
        dvec = (p * g).sum(dim=-1, keepdim=True)
    else:
        dvec = (do * o).sum(dim=-1, keepdim=True)
    ds = p * (g - dvec)
    dqh = (ds @ kh) / LOG2E
    dkh = (ds.transpose(-1, -2) @ qh) / LOG2E
    if dv_with == "ptilde" and p_mode != "exact":
        _, pt, _, _ = _probabilities(s2, p_mode, beta)
    else:
        pt = p
    dvh = pt.transpose(-1, -2) @ do
    return (
        dqh.transpose(1, 2).to(Qh.dtype),
        dkh.transpose(1, 2).to(Kh.dtype),
        dvh.transpose(1, 2).to(Vh.dtype),
    )


def core_to_input_grads(
    dQh: Tensor, dKh: Tensor, dVh: Tensor, *, scale: float, hb: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Map gradients w.r.t. the decoded operands to gradients w.r.t. ``q, k, v``.

    Under the identity STE: ``dq = unrotate(dQh * scale * LOG2E, hb)``,
    ``dk = unrotate(dKh, hb)``, ``dv = dVh``.

    Parameters
    ----------
    dQh, dKh, dVh : Tensor
        Gradients from :func:`attention_backward`, ``[B, S, H, D]``.
    scale : float
        The softmax scale passed to :func:`prepare`.
    hb : int
        The Hadamard block size passed to :func:`prepare`.

    Returns
    -------
    tuple[Tensor, Tensor, Tensor]
        ``(dq, dk, dv)`` in the input dtypes, shaped ``[B, S, H, D]``.
    """
    dq = unrotate(_upcast(dQh) * (scale * LOG2E), hb).to(dQh.dtype)
    dk = unrotate(dKh, hb)
    return dq, dk, dVh


# --------------------------------------------------------------------------
# end-to-end convenience
# --------------------------------------------------------------------------


def mxfp8_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    scale: float,
    hb: int = 64,
    quant: bool = True,
    p_mode: str = "exact",
    beta: float = -0.35,
) -> tuple[Tensor, Tensor]:
    """:func:`prepare` followed by :func:`attention_forward` with STE.

    The fully differentiable end-to-end reference (autograd truth for the tests).

    Parameters
    ----------
    q, k, v : Tensor
        ``[B, S, H, D]`` inputs.
    scale : float
        The softmax scale.
    hb : int, default 64
        Hadamard block size; ``0`` disables the rotation.
    quant : bool, default True
        ``False`` skips the MX rounding.
    p_mode : {"exact", "mx", "byte"}, default "exact"
        Which probability estimate the output uses.
    beta : float, default -0.35
        Rounding bias of :func:`byte_exp2` (``p_mode="byte"`` only).

    Returns
    -------
    tuple[Tensor, Tensor]
        ``(O [B, S, H, D], LSE_nats [B, H, S])``.
    """
    qh, kh, vh = prepare(q, k, v, scale=scale, hb=hb, quant=quant)
    return attention_forward(qh, kh, vh, p_mode=p_mode, beta=beta, ste=True)


__all__ = [
    "LOG2E",
    "attention_backward",
    "attention_forward",
    "byte_exp2",
    "core_to_input_grads",
    "hadamard",
    "mx_quant",
    "mxfp8_attention",
    "prepare",
    "rotate",
    "ste",
    "unrotate",
]
