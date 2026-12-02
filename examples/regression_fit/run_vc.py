# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Does the FP8 VC-Attention backward train? Gradients at the boundary, then function fits.

Four ways to differentiate, the first three on the same low-bit VC forward:

``vc_cuda``   the tensor-core kernel, every product in FP8 (``backends/vc_cuda``)
``vc_ideal``  the same rule in fp64 without the backward's own quantisation
``vc_ste``    autograd of the straight-through graph (the surrogate's own gradient, "rule A")
``exact``     ordinary fp32 attention with its exact gradient (no quantisation anywhere)

Sections, printed as markdown and written to ``--out``:

1. gradients of one attention call on the regressor's own q, k, v: each VC backward against
   ``vc_ste``, and ``vc_ste`` against ``exact`` (what the low-bit forward itself costs);
2. the attention regressor trained on a line, sin(x) and seeded random targets with each of
   the four, same seeds and points: final loss and held-out R^2.

Usage::

    CUDA_VISIBLE_DEVICES=3 PYTHON_GIL=0 PYTHONPATH=src python examples/regression_fit/run_vc.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    EXTRA_TASKS,
    RANDOM_TASKS,
    TASKS,
    AttnFn,
    Config,
    make_problem,
    new_model,
    train,
)

from nunchux.attnbwd.vc import vc_attention, vc_attention_ste  # noqa: E402

ALL_TASKS = {**TASKS, **EXTRA_TASKS, **RANDOM_TASKS}
FIT_TASKS = ("line", "quadratic", "curve", "trig", "sin", *RANDOM_TASKS)
SCALE = 1.0 / math.sqrt(128)


def exact_attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """fp32 softmax attention, autograd."""
    p = torch.softmax(torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()) * SCALE, dim=-1)
    return torch.einsum("bhqk,bkhd->bqhd", p, v.float()).to(q.dtype)


def variants() -> dict[str, AttnFn]:
    """The four attention calls, by name."""
    return {
        "exact": exact_attention,
        "vc_ste": lambda q, k, v: vc_attention_ste(q, k, v, scale=SCALE),
        "vc_ideal": lambda q, k, v: vc_attention(q, k, v, scale=SCALE, bwd="ideal"),
        "vc_cuda": lambda q, k, v: vc_attention(q, k, v, scale=SCALE, bwd="cuda"),
    }


def _dist(a: Tensor, b: Tensor) -> dict[str, float]:
    a, b = a.double().flatten(), b.double().flatten()
    return {
        "rel_l2": float((a - b).norm() / b.norm()),
        "cos": float(torch.nn.functional.cosine_similarity(a, b, dim=0)),
    }


def boundary(cfg: Config, sharp: float = 1.0) -> dict[str, Any]:
    """Gradients of one call w.r.t. q, k, v for a fixed dO; ``sharp`` scales q (peakier rows)."""
    model = new_model(cfg, "cuda")
    prob = make_problem(cfg, "sin", "cuda")
    with torch.no_grad():
        q, k, v = (t.detach() for t in model.qkv(prob["x_eval"]))
        q = (q.float() * sharp).to(torch.bfloat16)
    g = torch.Generator().manual_seed(cfg.seed)
    dout = torch.randn(q.shape, generator=g).cuda().to(torch.bfloat16)
    grads: dict[str, tuple[Tensor, ...]] = {}
    outs: dict[str, Tensor] = {}
    for name, fn in variants().items():
        qq, kk, vv = (t.clone().requires_grad_(True) for t in (q, k, v))
        out = fn(qq, kk, vv)
        grads[name] = torch.autograd.grad(out, (qq, kk, vv), dout)
        outs[name] = out.detach()
    labels = ("dq", "dk", "dv")
    rows = {
        f"{a} vs {b}": {lbl: _dist(grads[a][i], grads[b][i]) for i, lbl in enumerate(labels)}
        for a, b in (
            ("vc_cuda", "vc_ideal"),
            ("vc_cuda", "vc_ste"),
            ("vc_ideal", "vc_ste"),
            ("vc_ste", "exact"),
            ("vc_cuda", "exact"),
        )
    }
    return {
        "shape": list(q.shape),
        "sharp": sharp,
        "out_vs_exact": _dist(outs["vc_cuda"], outs["exact"]),
        "rows": rows,
    }


def fits(cfg: Config, steps: int) -> dict[str, Any]:
    """Train the regressor on every task with every variant."""
    report: dict[str, Any] = {}
    for task in FIT_TASKS:
        prob = make_problem(cfg, task, "cuda")
        runs = {}
        for name, fn in variants().items():
            res = train(new_model(cfg, "cuda"), fn, prob, cfg, task, steps=steps)
            runs[name] = {
                "final_loss": res["final_loss"],
                "loss_first": res["losses"][0],
                "r2": min(r["r2"] for r in res["eval_fit"]),
                "ms_per_step": res["ms_per_step"],
            }
        report[task] = {"formula": ALL_TASKS[task], "runs": runs}
        print(
            f"{task:10s} "
            + " | ".join(
                f"{n} R2 {r['r2']:.4f} loss {r['final_loss']:.2e}" for n, r in runs.items()
            ),
            flush=True,
        )
    return report


def summary(report: dict[str, Any]) -> str:
    """The report as markdown."""
    lines = []
    for b in report["boundary"]:
        lines += [
            f"### Gradients of one call, shape {b['shape']}, q x {b['sharp']} "
            f"(output vs exact attention: rel-L2 {b['out_vs_exact']['rel_l2']:.3f})",
            "",
            "| pair | dq rel-L2 | dq cos | dk rel-L2 | dk cos | dv rel-L2 | dv cos |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for name, r in b["rows"].items():
            lines.append(
                f"| {name} | "
                + " | ".join(
                    f"{r[x]['rel_l2']:.4f} | {r[x]['cos']:.5f}" for x in ("dq", "dk", "dv")
                )
                + " |"
            )
        lines.append("")
    names = list(next(iter(report["fit"].values()))["runs"])
    lines += [
        f"### Fits, {report['steps']} steps: held-out R^2 (worst batch row), final training loss",
        "",
        "| task | target | "
        + " | ".join(f"{n} R^2" for n in names)
        + " | "
        + " | ".join(f"{n} loss" for n in names)
        + " |",
        "| --- | --- | " + " | ".join("---" for _ in range(2 * len(names))) + " |",
    ]
    for task, t in report["fit"].items():
        lines.append(
            f"| {task} | {t['formula']} | "
            + " | ".join(f"{t['runs'][n]['r2']:.4f}" for n in names)
            + " | "
            + " | ".join(f"{t['runs'][n]['final_loss']:.2e}" for n in names)
            + " |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:  # noqa: D103
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--out", default=None, help="write the JSON report here")
    args = ap.parse_args(argv)
    cfg = Config()
    report = {
        "boundary": [boundary(cfg, 1.0), boundary(cfg, 4.0)],
        "steps": args.steps,
        "fit": fits(cfg, args.steps),
    }
    print(summary(report))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
