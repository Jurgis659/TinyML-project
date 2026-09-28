# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Shared harness for the attention backward benchmarks.

Conventions (flash-attention's benchmark plus the house measurement rule):

* CUDA-event timing per iteration, warmup past JIT and autotune, median reported;
* fwd FLOPs = 4 * B * H * Sq * Skv * D (times the keep fraction for sparse), bwd = 2.5x,
  fwd+bwd = 3.5x;
* the backward is timed through ``torch.autograd.grad`` (never ``.backward()``, which
  accumulates);
* foreign GPU processes are detected and stamped into every result file: a contended
  run is SMOKE-grade, never a claim.
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

RESULTS_DIR = Path(__file__).parent / "results"


# --------------------------------------------------------------------------- env


def check_env() -> None:
    if os.environ.get("PYTHON_GIL") != "0":
        print("WARNING: PYTHON_GIL != 0; importing triton re-enables the GIL on 3.14t")


def foreign_gpu_procs() -> list[str]:
    """Compute processes on the GPUs that are not this process (the contention stamp)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        ).stdout
    except OSError, subprocess.SubprocessError:
        return ["<nvidia-smi unavailable>"]
    me = str(os.getpid())
    return [ln.strip() for ln in out.splitlines() if ln.strip() and not ln.startswith(me)]


def gpu_name() -> str:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------------ inputs


def make_qkv(
    batch: int,
    seqlen: int,
    heads: int,
    dim: int,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    seed: int = 7,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(q, k, v, dout)`` in ``[B, S, H, D]``; q, k, v require grad."""
    g = torch.Generator(device=device).manual_seed(seed)

    def draw() -> torch.Tensor:
        t = torch.randn(batch, seqlen, heads, dim, device=device, generator=g)
        return (t * 0.5).to(dtype)

    q, k, v = (draw().requires_grad_(True) for _ in range(3))
    return q, k, v, draw()


# ------------------------------------------------------------------------ timing


@dataclass
class TimingStats:
    reps: int
    mean_ms: float
    p50_ms: float
    p90_ms: float
    min_ms: float
    max_ms: float

    @classmethod
    def from_times(cls, times_ms: list[float]) -> TimingStats:
        ordered = sorted(times_ms)
        n = len(ordered)
        q = statistics.quantiles(ordered, n=100, method="inclusive") if n > 1 else None
        return cls(
            reps=n,
            mean_ms=sum(ordered) / n,
            p50_ms=q[49] if q else ordered[0],
            p90_ms=q[89] if q else ordered[0],
            min_ms=ordered[0],
            max_ms=ordered[-1],
        )


def bench(fn: Callable[[], object], warmup: int = 5, iters: int = 20) -> TimingStats:
    """CUDA-event timing per iteration; warmup covers JIT and autotune."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    return TimingStats.from_times([s.elapsed_time(e) for s, e in zip(starts, ends, strict=True)])


def _bwd_only(out, q, k, v, dout) -> Callable[[], object]:
    # a closure over the retained graph; freed with the closure once timing is done
    return lambda: torch.autograd.grad(out, (q, k, v), dout, retain_graph=True)


def bench_attention(attn_fn, q, k, v, dout, warmup: int = 5, iters: int = 20):
    """Time three phases of one attention callable.

    fwd: forward under no_grad. bwd: ``autograd.grad`` on a retained graph (the backward
    kernels only). fwd_bwd: fresh forward + backward per iteration (the training-step
    cost).
    """

    def fwd_only() -> None:
        with torch.no_grad():
            attn_fn(q, k, v)

    t_fwd = bench(fwd_only, warmup, iters)
    t_bwd = bench(_bwd_only(attn_fn(q, k, v), q, k, v, dout), warmup, iters)

    def fwd_bwd() -> None:
        o = attn_fn(q, k, v)
        torch.autograd.grad(o, (q, k, v), dout)

    return t_fwd, t_bwd, bench(fwd_bwd, warmup, iters)


# ------------------------------------------------------------------------- flops


def attention_flops(
    batch: int,
    seqlen_q: int,
    seqlen_k: int,
    heads: int,
    dim: int,
    mode: str = "fwd",
    keep_fraction: float = 1.0,
) -> float:
    """fwd = 4*B*H*Sq*Skv*D; bwd = 2.5x; fwd+bwd = 3.5x; ``keep_fraction`` scales Skv."""
    f = 4.0 * batch * heads * seqlen_q * (seqlen_k * keep_fraction) * dim
    return {"fwd": f, "bwd": 2.5 * f, "fwd_bwd": 3.5 * f}[mode]


def tflops(flop: float, ms: float) -> float:
    return flop / (ms / 1e3) / 1e12 if ms > 0 else 0.0


# ------------------------------------------------------------------------ report


@dataclass
class Row:
    backend: str
    status: str  # ok | unavailable | failed
    note: str = ""
    batch: int = 0
    seqlen: int = 0
    heads: int = 0
    dim: int = 0
    dtype: str = "bfloat16"
    keep_fraction: float = 1.0
    fwd: TimingStats | None = None
    bwd: TimingStats | None = None
    fwd_bwd: TimingStats | None = None
    fwd_tflops: float = 0.0
    bwd_tflops: float = 0.0
    fwd_bwd_tflops: float = 0.0
    extra: dict = field(default_factory=dict)


def finish_row(row: Row) -> Row:
    for mode, stats in (("fwd", row.fwd), ("bwd", row.bwd), ("fwd_bwd", row.fwd_bwd)):
        if stats is None:
            continue
        flop = attention_flops(
            row.batch, row.seqlen, row.seqlen, row.heads, row.dim, mode, row.keep_fraction
        )
        setattr(row, f"{mode}_tflops", tflops(flop, stats.p50_ms))
    return row


def print_table(rows: list[Row]) -> None:
    header = (
        f"{'backend':<26} {'S':>6} {'keep':>5} | {'fwd ms':>8} {'TF/s':>7} | "
        f"{'bwd ms':>8} {'TF/s':>7} | {'f+b ms':>8} {'TF/s':>7} | status"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        if row.status != "ok":
            print(
                f"{row.backend:<26} {row.seqlen:>6} {'':>5} | {'-':>8} {'-':>7} | "
                f"{'-':>8} {'-':>7} | {'-':>8} {'-':>7} | {row.status}: {row.note}"
            )
            continue
        print(
            f"{row.backend:<26} {row.seqlen:>6} {row.keep_fraction:>5.2f} | "
            f"{row.fwd.p50_ms:>8.3f} {row.fwd_tflops:>7.1f} | "
            f"{row.bwd.p50_ms:>8.3f} {row.bwd_tflops:>7.1f} | "
            f"{row.fwd_bwd.p50_ms:>8.3f} {row.fwd_bwd_tflops:>7.1f} | ok {row.note}"
        )


def save_results(rows: list[Row], name: str) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    foreign = foreign_gpu_procs()
    payload = {
        "name": name,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gpu": gpu_name(),
        "torch": torch.__version__,
        "grade": "SMOKE (contended)" if foreign else "SMOKE (quiet)",
        "foreign_gpu_procs": foreign,
        "rows": [asdict(r) for r in rows],
    }
    path = RESULTS_DIR / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(payload, indent=2))
    print(f"\n[{payload['grade']}] {len(foreign)} foreign GPU process(es) during run -> {path}")
    return path
