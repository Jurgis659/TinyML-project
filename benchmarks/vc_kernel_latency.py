# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Backward-pass latency per kernel: mean of N synchronized runs after warmup, one B200.

Dense FA2, dense FA4 and the VC Triton prototype are timed as one autograd backward call.
The VC CUDA backward is timed the same way through its training wrapper, and also split
into its preparation and kernel launch, which are called directly.
"""

import argparse
import json
import math
import statistics
import time
from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor

from benchmarks.study_evaluation.methods import attention
from nunchux.attnbwd import vc
from nunchux.attnbwd.backends import vc_cuda

# (batch, sequence, heads): the study's two-head sweep, then the shapes in docs/backends.md.
SHAPES = [(1, seq, 2) for seq in (512, 1024, 2048, 4096, 8192)] + [
    (1, 4096, 8),
    (1, 8192, 8),
    (1, 4224, 24),
    (2, 4224, 24),
]
SCALE = 1.0 / math.sqrt(128)


def timed(fn: Callable[[], object], runs: int, warmup: int) -> dict[str, float]:
    """Wall-clock statistics of ``fn`` in milliseconds over ``runs`` synchronized calls."""
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(runs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1e3)
    return {
        "mean_ms": statistics.mean(samples),
        "std_ms": statistics.stdev(samples),
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
    }


def autograd_backward(
    fn: Callable[[Tensor, Tensor, Tensor], Tensor], q: Tensor, k: Tensor, v: Tensor, dout: Tensor
) -> Callable[[], object]:
    """Run ``fn`` forward once and return a call that repeats only its backward."""
    leaves = tuple(t.clone().requires_grad_(True) for t in (q, k, v))
    out = fn(*leaves)
    return lambda: torch.autograd.grad(out, leaves, dout, retain_graph=True)


def measure(
    batch: int, seq: int, heads: int, runs: int, warmup: int
) -> dict[str, dict[str, float]]:
    """Time every backward on one ``(batch, seq, heads, 128)`` BF16 input."""
    generator = torch.Generator().manual_seed(22026 + seq + heads)
    q, k, v, dout = (
        torch.randn(batch, seq, heads, 128, generator=generator).to("cuda", torch.bfloat16)
        for _ in range(4)
    )
    cases = {
        "FA2 dense bf16": autograd_backward(attention("fa2", 1.0), q, k, v, dout),
        "FA4 dense bf16": autograd_backward(attention("dense-fa4", 1.0), q, k, v, dout),
        "VC Triton prototype (full backward)": autograd_backward(
            attention("vc", 1.0), q, k, v, dout
        ),
        "VC CUDA (full backward via wrapper)": autograd_backward(
            lambda a, b, c: vc.vc_attention(a, b, c, scale=SCALE, bwd="cuda"), q, k, v, dout
        ),
    }
    with torch.no_grad():
        qh, kh, rh, mu = vc._operands(q, k, v, SCALE, 64, True, vc.value_permutation(v))
        out, lse = vc.forward_model(qh, kh, rh, mu)
        out = out.to(torch.bfloat16)
    plain = vc_cuda.prepare_cuda(qh, kh, rh, out, dout, lse, None)
    means = vc_cuda.prepare_cuda(qh, kh, rh, out, dout, lse, mu)
    cases |= {
        "VC CUDA kernel only": lambda: vc_cuda.launch(plain),
        "VC CUDA kernel only, block means": lambda: vc_cuda.launch(means),
        "VC CUDA prep only": lambda: vc_cuda.prepare_cuda(qh, kh, rh, out, dout, lse, None),
        "VC CUDA prep + kernel": lambda: vc_cuda.vc_cuda_backward(
            qh, kh, rh, out, dout, lse, None
        ),
        "VC CUDA prep + kernel, block means": lambda: vc_cuda.vc_cuda_backward(
            qh, kh, rh, out, dout, lse, mu
        ),
    }
    return {name: timed(fn, runs, warmup) for name, fn in cases.items()}


def main() -> None:
    """Measure every shape and rewrite the JSON report after each one."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert "B200" in torch.cuda.get_device_name(0)
    report = {
        "hardware": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "runs": args.runs,
        "warmup": args.warmup,
        "results": {},
    }
    for batch, seq, heads in SHAPES:
        label = f"B{batch}_S{seq}_H{heads}"
        report["results"][label] = measure(batch, seq, heads, args.runs, args.warmup)
        args.output.write_text(json.dumps(report, indent=1))
        means = {name: round(r["mean_ms"], 3) for name, r in report["results"][label].items()}
        print(label, means, flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
