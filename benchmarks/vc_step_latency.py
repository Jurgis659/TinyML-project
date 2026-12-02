# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Forward, backward and whole-step latency of VC-Attention's CUDA path against FA2 and FA4.

Every row is timed twice: GPU time (the profiler's kernel events, so launches and Python do
not count) and synchronized wall-clock time, each the mean over ``--runs`` calls after
``--warmup``. The VC forward is also split into its stages, which are called directly.
"""

import argparse
import json
import math
import time
from collections.abc import Callable
from pathlib import Path

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

from benchmarks.study_evaluation.methods import attention
from nunchux.attnbwd import vc
from nunchux.attnbwd.backends import vc_cuda

SHAPES = [(1, 8192, 2), (1, 8192, 8), (1, 4224, 24), (2, 4224, 24)]  # batch, sequence, heads
SCALE = 1.0 / math.sqrt(128)


def timed(fn: Callable[[], object], runs: int, warmup: int) -> dict[str, float]:
    """``{"gpu_ms", "wall_ms"}`` of one call of ``fn``."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(runs):
        fn()
    torch.cuda.synchronize()
    wall = (time.perf_counter() - start) * 1e3 / runs
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(runs):
            fn()
        torch.cuda.synchronize()
    # an operator's CPU-side event repeats its kernels' time: count the device events only
    gpu = sum(
        e.self_device_time_total for e in prof.key_averages() if e.device_type == DeviceType.CUDA
    )
    return {"gpu_ms": gpu / runs / 1e3, "wall_ms": wall}


def measure(batch: int, seq: int, heads: int, runs: int, warmup: int) -> dict[str, object]:
    g = torch.Generator().manual_seed(1)
    q, k, v, dout = (
        torch.randn(batch, seq, heads, 128, generator=g).to("cuda", torch.bfloat16)
        for _ in range(4)
    )
    leaves = [t.clone().requires_grad_(True) for t in (q, k, v)]
    grouping = vc.ValueGrouping(kernel=True)
    methods = {
        "fa2": attention("fa2", 1.0),
        "fa4": attention("dense-fa4", 1.0),
        "vc": lambda a, b, c: vc.vc_attention(a, b, c, scale=SCALE, grouping=grouping, fwd="cuda"),
    }
    rows: dict[str, object] = {"batch": batch, "sequence": seq, "heads": heads}
    for name, fn in methods.items():
        out = fn(*leaves)
        with torch.no_grad():
            rows[f"{name}_forward"] = timed(lambda fn=fn: fn(q, k, v), runs, warmup)
        rows[f"{name}_backward"] = timed(
            lambda out=out: torch.autograd.grad(out, leaves, dout, retain_graph=True), runs, warmup
        )
        rows[f"{name}_step"] = timed(
            lambda fn=fn: torch.autograd.grad(fn(*leaves), leaves, dout), runs, warmup
        )
    with torch.no_grad():
        pi = grouping(v)
        ops, mu = vc_cuda.quantize_operands(q, k, v, pi, scale=SCALE, hb=64, smooth=True)
        stages = {
            "vc_forward_kernel": lambda: vc_cuda.forward_cuda(ops, mu),
            "vc_quantize": lambda: vc_cuda.quantize_operands(
                q, k, v, pi, scale=SCALE, hb=64, smooth=True
            ),
            "vc_kmeans_cold": lambda: vc_cuda.kmeans_order(v, vc._seed_centroids(v), 6),
            "vc_kmeans_warm": lambda: vc_cuda.kmeans_order(v, grouping.cent, grouping.warm),
            "vc_kmeans_torch": lambda: vc.value_permutation(v),
            "vc_forward_kmeans_every_call": lambda: vc.vc_attention(
                q, k, v, scale=SCALE, fwd="cuda"
            ),
        }
        for name, fn in stages.items():
            rows[name] = timed(fn, runs, warmup)
    return rows


def main() -> None:
    """Measure every shape and write one JSON."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {
        "hardware": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "runs": args.runs,
        "warmup": args.warmup,
        "shapes": [measure(*shape, args.runs, args.warmup) for shape in SHAPES],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for row in result["shapes"]:
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
