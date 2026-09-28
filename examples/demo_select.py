# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Backend selection demo: the matrix for this GPU, and every available backward backend's
gradient distance to the fp32 reference on one problem.

Usage::

    PYTHON_GIL=0 uv run python examples/demo_select.py                # this GPU
    PYTHON_GIL=0 uv run python examples/demo_select.py --sm 120       # what sm120 would pick
    NUNCHUX_ATTNBWD_BACKEND=triton PYTHON_GIL=0 uv run python examples/demo_select.py
"""

from __future__ import annotations

import argparse
import math

import torch

from nunchux.attnbwd import (
    BackendSelectionError,
    attention,
    explain,
    get_cuda_sm,
    list_backends,
    use_backend,
)
from nunchux.attnbwd.backends.reference import reference_forward


def grads(fn, q, k, v, dout):
    q_, k_, v_ = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    out = fn(q_, k_, v_)
    dq, dk, dv = torch.autograd.grad(out, (q_, k_, v_), dout.to(out.dtype))
    return out.detach().float(), dq.float(), dk.float(), dv.float()


def distance(a: torch.Tensor, b: torch.Tensor) -> str:
    a, b = a.flatten(), b.flatten()
    cos = float(torch.nn.functional.cosine_similarity(a, b, dim=0))
    rel = float((a - b).norm() / b.norm().clamp(min=1e-30))
    return f"cos {cos:.6f} relL2 {rel:.2e} maxabs {float((a - b).abs().max()):.2e}"


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--seq", type=int, default=2091, help="sequence length (default 2091)")
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument(
        "--sm", type=int, default=None, help="show the matrix for another architecture"
    )
    args = ap.parse_args()

    on_gpu = torch.cuda.is_available()
    device, dtype = ("cuda", torch.bfloat16) if on_gpu else ("cpu", torch.float32)
    seq = args.seq if on_gpu else min(args.seq, 256)
    g = torch.Generator(device=device).manual_seed(7)
    q, k, v, dout = (
        (torch.randn(1, seq, args.heads, args.dim, device=device, generator=g) * 0.5).to(dtype)
        for _ in range(4)
    )
    print(f"device {device} sm{get_cuda_sm()} torch {torch.__version__}\n")

    print("== registered backward backends")
    for b in list_backends("bwd"):
        state = "available" if b.available else f"unavailable: {b.reason}"
        print(f"  {b.name:<10} {state:<60} {b.description}")
    print()

    print("== selection matrix for this call (auto marked with ->)")
    print(explain(q, k, v))
    print()
    print(explain(q, k, v, kind="fwd"))
    if args.sm is not None:
        print(f"\n== the same call on sm{args.sm}")
        print(explain(q, k, v, sm=args.sm))
    print()

    scale = 1.0 / math.sqrt(args.dim)
    truth = grads(
        lambda a, b, c: reference_forward(a.float(), b.float(), c.float(), scale=scale)[0],
        q,
        k,
        v,
        dout,
    )
    print("== every available backward backend on this problem, distance to the fp32 reference")
    for b in list_backends("bwd"):
        if not b.available:
            continue
        try:
            got = grads(
                lambda a, bb, c, name=b.name: attention(
                    a, bb, c, backend="reference", bwd_backend=name
                ),
                q,
                k,
                v,
                dout,
            )
        except BackendSelectionError as err:
            print(f"  {b.name:<10} skipped: {str(err).splitlines()[0]}")
            continue
        except Exception as err:  # noqa: BLE001 - a demo reports, it does not crash
            print(f"  {b.name:<10} failed: {type(err).__name__}: {str(err)[:80]}")
            continue
        for lbl, x, y in zip(("dq", "dk", "dv"), got[1:], truth[1:], strict=True):
            print(f"  {b.name:<10} {lbl}  {distance(x, y)}")

    print("\n== the context manager and the environment variable")
    with use_backend(bwd="reference"):
        chosen = next(line for line in explain(q, k, v).splitlines() if line.startswith("->"))
        print(f"  use_backend(bwd='reference'):   {chosen}")
    print("  NUNCHUX_ATTNBWD_BACKEND=<name> does the same for the whole process")


if __name__ == "__main__":
    main()
