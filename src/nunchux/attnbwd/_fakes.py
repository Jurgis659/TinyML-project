# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Fake (meta) implementations of the ``nunchux_attnbwd::*`` custom ops.

They let ``torch.compile`` trace through the CUDA ops by reporting output shape,
dtype and device without running a kernel. ``_ext`` calls :func:`register_fakes`
right after the extension loads; registering twice is a no-op.

The op schemas carry dtypes as ``c10::ScalarType`` integers, so this module also
holds the small integer <-> ``torch.dtype`` table the ops understand (checked
against the extension's own enum values in ``ops`` and the tests).
"""

from __future__ import annotations

import torch

__all__ = ["INT_TO_DTYPE", "register_fakes"]

#: ``c10::ScalarType`` integer -> ``torch.dtype`` for the dtypes the ops accept.
INT_TO_DTYPE: dict[int, torch.dtype] = {6: torch.float32, 15: torch.bfloat16}

_REGISTERED = False


def _int_to_dtype(code: int) -> torch.dtype:
    try:
        return INT_TO_DTYPE[code]
    except KeyError:
        raise ValueError(
            f"nunchux_attnbwd: out_dtype {code} is not one of {sorted(INT_TO_DTYPE)}"
        ) from None


def register_fakes() -> None:
    """Register the fake impls once (safe to call again)."""
    global _REGISTERED  # noqa: PLW0603
    if _REGISTERED:
        return

    @torch.library.register_fake("nunchux_attnbwd::bwd_preprocess")
    def _(o: torch.Tensor, dout: torch.Tensor) -> torch.Tensor:
        b, s, h, _ = o.shape
        return o.new_empty((b, h, s), dtype=torch.float32)

    @torch.library.register_fake("nunchux_attnbwd::mxfp8_decode")
    def _(codes: torch.Tensor, scales: torch.Tensor, out_dtype: int) -> torch.Tensor:
        return codes.new_empty(codes.shape, dtype=_int_to_dtype(out_dtype))

    _REGISTERED = True
