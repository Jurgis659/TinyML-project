# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Python entry points of the compiled extension's ops, plus the MXFP8 encoder.

The ops themselves register under ``torch.ops.nunchux_attnbwd`` when
``nunchux.attnbwd._C`` loads. The wrappers here add the layout plumbing (any
block axis for the decode) and :func:`mxfp8_encode`, the pure-torch encoder that
fixes the block format :func:`mxfp8_decode` expects:

* blocks of 32 along ``axis``;
* scale exponent ``e = ceil(log2(amax / 448))`` per block (``0`` when ``amax == 0``),
  stored as the ue8m0 byte ``e + 127``;
* codes ``(x / 2^e)`` cast to ``float8_e4m3fn`` and viewed as bytes.

Every function that needs the extension raises ``ImportError`` with the recorded
reason when it is not built.
"""

from __future__ import annotations

import torch

from nunchux.attnbwd import _ext
from nunchux.attnbwd._fakes import INT_TO_DTYPE

__all__ = [
    "bwd_preprocess",
    "compiled_archs",
    "cuda_sm",
    "mxfp8_decode",
    "mxfp8_encode",
]

BLOCK = 32
"""Codes per MXFP8 scale."""

E4M3_MAX = 448.0
"""Largest finite float8_e4m3fn value."""

_DTYPE_TO_INT: dict[torch.dtype, int] = {dtype: code for code, dtype in INT_TO_DTYPE.items()}
_DTYPE_MAP_CHECKED = False


def _dtype_to_int(dtype: torch.dtype) -> int:
    """The ``c10::ScalarType`` integer the ops take for ``dtype`` (bf16 -> 15, fp32 -> 6).

    The table is fixed on the Python side; its first use checks it against the
    enum values compiled into the extension.
    """
    global _DTYPE_MAP_CHECKED  # noqa: PLW0603
    try:
        code = _DTYPE_TO_INT[dtype]
    except KeyError:
        raise TypeError(
            f"nunchux_attnbwd: dtype {dtype} is not supported; use one of "
            f"{sorted(str(d) for d in _DTYPE_TO_INT)}"
        ) from None
    if not _DTYPE_MAP_CHECKED:
        compiled = _ext.get_ext().scalar_type_ints()
        for d, c in _DTYPE_TO_INT.items():
            name = str(d).removeprefix("torch.")
            if compiled.get(name) != c:
                raise RuntimeError(
                    f"nunchux_attnbwd: dtype table mismatch for {name}: python {c}, "
                    f"extension {compiled.get(name)}"
                )
        _DTYPE_MAP_CHECKED = True
    return code


def compiled_archs() -> list[str]:
    """CUDA architectures compiled into the extension, e.g. ``['90', '100', '103', '120']``."""
    return list(_ext.get_ext().compiled_archs())


def cuda_sm() -> int:
    """Compute capability of the current CUDA device as ``major * 100 + minor * 10``."""
    return int(_ext.get_ext().cuda_sm())


def bwd_preprocess(o: torch.Tensor, dout: torch.Tensor) -> torch.Tensor:
    """``delta[b, h, s] = sum_d dout[b, s, h, d] * o[b, s, h, d]`` in fp32.

    Parameters
    ----------
    o, dout : torch.Tensor
        ``[B, S, H, D]`` CUDA tensors of the same shape and dtype (bf16, fp16 or
        fp32) with a contiguous last dim.

    Returns
    -------
    torch.Tensor
        ``[B, H, S]`` fp32.
    """
    _ext.get_ext()
    return torch.ops.nunchux_attnbwd.bwd_preprocess(o, dout)


def _pow2_from_ue8m0(scales: torch.Tensor) -> torch.Tensor:
    """``2^(scales - 127)`` as exact fp32 bit patterns (0 -> 2^-127, 255 -> NaN)."""
    e = scales.to(torch.int32)
    bits = torch.where(e == 0, 0x00400000, torch.where(e == 255, 0x7FC00000, e << 23))
    return bits.view(torch.float32)


def mxfp8_encode(x: torch.Tensor, axis: int = -1) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode ``x`` as MXFP8 along ``axis`` with the house block rule (pure torch).

    Parameters
    ----------
    x : torch.Tensor
        Any float dtype; ``x.shape[axis]`` must be a multiple of 32.
    axis : int
        The axis the 32-element blocks run along.

    Returns
    -------
    codes : torch.Tensor
        uint8, ``x.shape``: float8_e4m3fn bytes of ``x / 2^e``.
    scales : torch.Tensor
        uint8, ``x.shape`` with ``axis`` divided by 32: the ue8m0 bytes ``e + 127``.
    """
    xm = x.movedim(axis, -1)
    n = xm.shape[-1]
    if n % BLOCK:
        raise ValueError(f"mxfp8_encode: axis {axis} has size {n}, not a multiple of {BLOCK}")
    blocks = xm.float().reshape(*xm.shape[:-1], n // BLOCK, BLOCK)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    e = torch.where(amax > 0, torch.ceil(torch.log2(amax / E4M3_MAX)), torch.zeros_like(amax))
    scale_bytes = (e.clamp_(-127, 128) + 127).to(torch.uint8)
    q = (blocks / _pow2_from_ue8m0(scale_bytes)).clamp_(-E4M3_MAX, E4M3_MAX)
    codes = q.to(torch.float8_e4m3fn).view(torch.uint8).reshape(xm.shape)
    scales = scale_bytes.squeeze(-1)
    return codes.movedim(-1, axis), scales.movedim(-1, axis)


def mxfp8_decode(
    codes: torch.Tensor,
    scales: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    axis: int = -1,
) -> torch.Tensor:
    """Decode MXFP8 ``codes`` / ``scales`` (as :func:`mxfp8_encode` lays them out).

    Parameters
    ----------
    codes : torch.Tensor
        uint8 CUDA tensor of float8_e4m3fn bytes; ``codes.shape[axis] % 32 == 0``.
    scales : torch.Tensor
        uint8 CUDA tensor of ue8m0 bytes, ``codes.shape`` with ``axis`` divided by 32.
    out_dtype : torch.dtype
        ``torch.bfloat16`` or ``torch.float32``.
    axis : int
        The block axis.

    Returns
    -------
    torch.Tensor
        ``codes.shape`` in ``out_dtype``; bit-exact with
        ``codes.view(float8_e4m3fn).float() * 2^(scales - 127)`` cast to ``out_dtype``.
    """
    _ext.get_ext()
    code = _dtype_to_int(out_dtype)
    cm = codes.movedim(axis, -1).contiguous()
    sm = scales.movedim(axis, -1).contiguous()
    out = torch.ops.nunchux_attnbwd.mxfp8_decode(cm, sm, code)
    return out.movedim(-1, axis)
