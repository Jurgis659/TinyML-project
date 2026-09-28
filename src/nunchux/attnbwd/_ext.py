# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Probe and load the optional compiled extension ``nunchux.attnbwd._C``.

The extension is built by scikit-build-core when a CUDA toolchain is present and
``NUNCHUX_ATTNBWD_CUDA`` is not ``0``. Everything else in the package works without
it; backends that need it declare ``needs_cuda_ext=True`` and report
:data:`EXT_ERROR` as their unavailability reason.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import warnings
from types import ModuleType

__all__ = ["EXT_ERROR", "HAS_CUDA_EXT", "get_ext"]

_C: ModuleType | None = None
HAS_CUDA_EXT: bool = False
EXT_ERROR: str | None = None


def _load() -> None:
    global _C, HAS_CUDA_EXT, EXT_ERROR  # noqa: PLW0603
    if importlib.util.find_spec("nunchux.attnbwd._C") is None:
        EXT_ERROR = "extension not built (install with a CUDA toolchain, NUNCHUX_ATTNBWD_CUDA=1)"
        return
    try:
        ext = importlib.import_module("nunchux.attnbwd._C")
    except (ImportError, OSError) as err:
        EXT_ERROR = f"extension failed to load: {err}"
        return
    _C = ext
    HAS_CUDA_EXT = True
    try:
        from nunchux.attnbwd._fakes import register_fakes  # noqa: PLC0415

        register_fakes()
    except Exception as err:  # noqa: BLE001 - fakes only matter under torch.compile
        warnings.warn(f"nunchux.attnbwd: fake-op registration failed: {err!r}", stacklevel=2)
    info = getattr(ext, "build_info", None)
    if info is not None:
        import torch  # noqa: PLC0415

        built = str(info().get("torch", "")).split("+")[0]
        running = torch.__version__.split("+")[0]
        if built and built != running:
            warnings.warn(
                f"nunchux.attnbwd._C was built against torch {built} but torch {running} is "
                "running; rebuild the extension (make rebuild)",
                RuntimeWarning,
                stacklevel=2,
            )


_load()

if os.environ.get("NUNCHUX_ATTNBWD_REQUIRE_EXT") == "1" and not HAS_CUDA_EXT:
    raise ImportError(
        f"NUNCHUX_ATTNBWD_REQUIRE_EXT=1 but the extension is unavailable: {EXT_ERROR}"
    )


def get_ext() -> ModuleType:
    """The loaded extension module, or ``ImportError`` with the recorded reason."""
    if _C is None:
        raise ImportError(f"nunchux.attnbwd._C unavailable: {EXT_ERROR}")
    return _C
