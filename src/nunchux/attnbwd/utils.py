# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Small shared helpers: GPU architecture detection and constants."""

from __future__ import annotations

import math

import torch

LOG2E: float = 1.4426950408889634
"""log2(e). The Triton and FA4 core backwards work in base 2 with this folded into Q."""

__all__ = ["LOG2E", "default_scale", "get_cuda_sm", "sm_family", "sm_name"]


def get_cuda_sm(device: torch.device | int | None = None) -> int | None:
    """Compute capability of ``device`` as ``major * 10 + minor`` (103 for a B300).

    Returns ``None`` when CUDA is unavailable, so selection logic can fall through to
    CPU backends without touching the CUDA runtime.
    """
    if not torch.cuda.is_available():
        return None
    major, minor = torch.cuda.get_device_capability(device)
    return major * 10 + minor


def sm_family(sm: int) -> int:
    """Major family of an SM number: 103 -> 100, 121 -> 120, 90 -> 90."""
    return (sm // 10) * 10


def sm_name(sm: int | None) -> str:
    """Human name for the priority tables and error messages."""
    if sm is None:
        return "cpu"
    return f"sm{sm}"


def default_scale(head_dim: int) -> float:
    """The softmax scale every backend uses when the caller passes none."""
    return 1.0 / math.sqrt(head_dim)
