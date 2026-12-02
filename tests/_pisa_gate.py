"""Compatibility import for existing gate tests and the original regression-fit script."""

from nunchux.attnbwd.backends.pisa_gate_torch import (
    chunk_bias,
    gate_kept,
    keep_count,
    pooled_scores,
    select_kept,
)

__all__ = ["chunk_bias", "gate_kept", "keep_count", "pooled_scores", "select_kept"]
