"""Shared pytest configuration: skip helpers and the metrics logger."""

from __future__ import annotations

import importlib.util
import logging

import pytest
import torch

log = logging.getLogger("attnbwd.tests")


def _has(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:  # a parent package is missing
        return False


HAS_CUDA = torch.cuda.is_available()
HAS_FA4 = _has("flash_attn")
HAS_TRITON = _has("triton")
HAS_PISA = _has("nunchux.omni.engine.substrate.attention.backends.pisa.kernels")


def cuda_sm() -> int | None:
    if not HAS_CUDA:
        return None
    major, minor = torch.cuda.get_device_capability()
    return major * 10 + minor


requires_cuda = pytest.mark.skipif(not HAS_CUDA, reason="needs a CUDA device")
requires_fa4 = pytest.mark.skipif(not (HAS_CUDA and HAS_FA4), reason="needs flash_attn on CUDA")
requires_triton = pytest.mark.skipif(not (HAS_CUDA and HAS_TRITON), reason="needs triton on CUDA")
requires_pisa = pytest.mark.skipif(not (HAS_CUDA and HAS_PISA), reason="needs nunchux-omni PiSA")


def requires_sm(lo: int, hi: int) -> pytest.MarkDecorator:
    """Skip unless ``lo <= sm < hi`` (e.g. ``requires_sm(100, 120)`` for Blackwell datacenter)."""
    sm = cuda_sm()
    return pytest.mark.skipif(
        sm is None or not (lo <= sm < hi), reason=f"needs sm in [{lo},{hi}), have {sm}"
    )


def requires_ext() -> pytest.MarkDecorator:
    from nunchux.attnbwd import _ext

    return pytest.mark.skipif(
        not _ext.HAS_CUDA_EXT, reason=f"needs the CUDA extension: {_ext.EXT_ERROR}"
    )


@pytest.fixture
def log_metrics():
    """Log max-abs, cosine and rRMSE of ``got`` against ``ref`` under ``label``."""

    def _log(label: str, got: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
        g, r = got.detach().float().flatten(), ref.detach().float().flatten()
        maxabs = float((g - r).abs().max())
        cos = float(torch.nn.functional.cosine_similarity(g, r, dim=0))
        rrmse = float((g - r).norm() / r.norm().clamp(min=1e-30))
        log.info("%-40s maxabs %.3e  cos %.6f  rRMSE %.3e", label, maxabs, cos, rrmse)
        return {"maxabs": maxabs, "cos": cos, "rrmse": rrmse}

    return _log
