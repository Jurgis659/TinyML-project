# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""nunchux.attnbwd: attention backward-pass backends for training.

Public surface (see :mod:`nunchux.attnbwd.api`):

* :func:`attention` computes attention with autograd; the forward and the backward
  backend are chosen independently, by name or automatically for the GPU.
* :func:`attention_backward` runs one backward backend on ``(q, k, v, out, dout, lse)``.
* :func:`use_backend`, :func:`set_default_backend`, the ``NUNCHUX_ATTNBWD_BACKEND``
  environment variable, :func:`list_backends` and :func:`explain` control and inspect
  the selection.
* :func:`mxfp8_attention` is the MXFP8 training mode (decoded operands + any backward).

Importing this package never imports flash_attn or triton; backends load lazily. The
compiled extension is optional: :data:`HAS_CUDA_EXT` says whether it loaded.
"""

from __future__ import annotations

from nunchux.attnbwd._ext import EXT_ERROR, HAS_CUDA_EXT
from nunchux.attnbwd._version import __version__
from nunchux.attnbwd.api import (
    BackendInfo,
    BackendSelectionError,
    attention,
    attention_backward,
    explain,
    get_cuda_sm,
    list_backends,
    set_default_backend,
    use_backend,
)
from nunchux.attnbwd.registry import register_backend
from nunchux.attnbwd.spec import AttnSpec

__all__ = [
    "EXT_ERROR",
    "HAS_CUDA_EXT",
    "AttnSpec",
    "BackendInfo",
    "BackendSelectionError",
    "__version__",
    "attention",
    "attention_backward",
    "explain",
    "get_cuda_sm",
    "list_backends",
    "register_backend",
    "set_default_backend",
    "use_backend",
]


def __getattr__(name: str) -> object:
    # MXFP8 and PiSA entry points import their kernels lazily; keep package import cheap.
    if name == "mxfp8_attention":
        from nunchux.attnbwd.mxfp8 import mxfp8_attention  # noqa: PLC0415

        return mxfp8_attention
    if name == "pisa_attention":
        from nunchux.attnbwd.backends.pisa import pisa_attention  # noqa: PLC0415

        return pisa_attention
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
