# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Time every available backward backend on dense bf16 attention (and, with ``--mxfp8``,
the MXFP8 training mode through FA4 and Triton).

Usage::

    PYTHON_GIL=0 CUDA_VISIBLE_DEVICES=0 uv run python benchmarks/bench_backward.py
    ... --seqlens 2048 4096 8192 --batch 2 --heads 8 --backends fa4 triton sdpa --mxfp8

Results go to ``benchmarks/results/*.json`` with the contention stamp. Timing on a
shared GPU is SMOKE-grade.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import (  # noqa: E402
    Row,
    bench_attention,
    check_env,
    finish_row,
    gpu_name,
    make_qkv,
    print_table,
    save_results,
)

from nunchux.attnbwd import (  # noqa: E402
    BackendSelectionError,
    attention,
    get_cuda_sm,
    list_backends,
)

DEFAULT_BACKENDS = ("fa4", "triton", "sdpa", "reference")


def time_backend(name: str, args, seqlen: int, mxfp8: bool) -> Row:
    row = Row(
        backend=f"mxfp8/{name}" if mxfp8 else name,
        status="ok",
        batch=args.batch,
        seqlen=seqlen,
        heads=args.heads,
        dim=args.dim,
    )
    if name == "reference" and seqlen > 2048:
        return Row(row.backend, "skipped", "S x S fp32 materialisation above 2048", seqlen=seqlen)
    q, k, v, dout = make_qkv(args.batch, seqlen, args.heads, args.dim)
    if mxfp8:
        from nunchux.attnbwd import mxfp8_attention  # noqa: PLC0415

        def attn(a, b, c):
            return mxfp8_attention(a, b, c, bwd_backend=name)
    else:
        fwd = name if name in {b.name for b in list_backends("fwd")} else "auto"

        def attn(a, b, c):
            return attention(a, b, c, backend=fwd, bwd_backend=name)

    try:
        row.fwd, row.bwd, row.fwd_bwd = bench_attention(
            attn, q, k, v, dout, warmup=args.warmup, iters=args.iters
        )
    except BackendSelectionError as err:
        row.status, row.note = "unavailable", str(err).splitlines()[0]
    except Exception as err:  # noqa: BLE001 - one broken backend must not stop the table
        row.status, row.note = "failed", f"{type(err).__name__}: {str(err)[:80]}"
    del q, k, v, dout
    torch.cuda.empty_cache()
    return finish_row(row)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--seqlens", type=int, nargs="+", default=[2048, 4096])
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--backends", nargs="+", default=list(DEFAULT_BACKENDS))
    ap.add_argument("--mxfp8", action="store_true", help="also time the MXFP8 mode (fa4, triton)")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()
    check_env()
    torch.backends.cuda.matmul.allow_tf32 = False
    print(f"GPU: {gpu_name()} sm{get_cuda_sm()} | torch {torch.__version__}\n")

    available = {b.name for b in list_backends("bwd") if b.available}
    rows: list[Row] = []
    for seqlen in args.seqlens:
        for name in args.backends:
            if name not in available:
                rows.append(Row(name, "unavailable", "not installed", seqlen=seqlen))
                continue
            rows.append(time_backend(name, args, seqlen, mxfp8=False))
        if args.mxfp8:
            for name in ("fa4", "triton"):
                if name in available and name in args.backends:
                    rows.append(time_backend(name, args, seqlen, mxfp8=True))
    print_table(rows)
    save_results(rows, "bench_backward")


if __name__ == "__main__":
    main()
