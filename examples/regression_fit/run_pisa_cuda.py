# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Small optimisation problems through the tcgen05 PiSA backward (``pisa_cuda``).

Every problem is solved several times from the same start, with the same fp32 PiSA
reference forward and a different backward each time: ``truth`` (fp32 autograd of the
reference, the exact gradient of the function being optimised), ``pisa_triton`` (the Triton
kernels), ``pisa_cuda`` (the tcgen05 kernels) and ``pisa_cuda_single`` (their single-pass
variant). A backward that returned a wrong gradient would show up as a loss curve that
leaves the ``truth`` curve or misses the known optimum.

Direct minimisation, the attention operands themselves are the unknowns:

* ``x^2 + x``: minimise ``mean(o^2 + o)`` over ``(q, k, v)``; the optimum is ``-1/4``, at
  ``o = -1/2`` everywhere.
* ``sin``: minimise ``mean(sin(o))``; the optimum is ``-1``, at ``o = -pi/2``.
* ``cos + quadratic``: minimise ``mean(cos(2 o) + o^2 / 2)``; the optimum is about
  ``-0.0202``, at ``|o| = 1.237`` (where ``sin(2 o) = o / 2``).
* ``pattern``: ``v`` is fixed and only ``(q, k)`` move, to make the attention reproduce the
  output of a hidden ``(q*, k*)``. Only ``dq`` and ``dk`` can lower this loss.

Function fitting, the attention regressor of :mod:`common` (attention is the only path from
``x`` to ``y``) trained with Adam on ``y = 2x - 1``, ``y = x^2 + x``, ``y = sin(3x) + 0.5x``,
``y = sin(2x) + cos(3x)``, ``y = sin(x)`` and eight targets drawn from seeded generators
(Fourier series, a cubic, tanh networks, piecewise-linear functions); the gate re-selects the
keep set every step.

Usage (either venv; ``pisa_triton`` is skipped where triton is missing)::

    scripts/build_pisa_cuda.sh
    CUDA_VISIBLE_DEVICES=0 PYTHON_GIL=0 PYTHONPATH=src python \\
        examples/regression_fit/run_pisa_cuda.py

Prints markdown tables and, with ``--out DIR``, writes ``DIR/pisa_cuda_problems.json``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    EXTRA_TASKS,
    RANDOM_TASKS,
    TASKS,
    Config,
    draw_x,
    fit_stats,
    make_problem,
    new_model,
    target,
    trajectory_distance,
)

from nunchux.attnbwd import attention_backward  # noqa: E402
from nunchux.attnbwd.backends import _pisa_reference as ref  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
D = 128
SCALE = 1.0 / math.sqrt(D)
ORDER = 2
ALL_TASKS = {**TASKS, **EXTRA_TASKS, **RANDOM_TASKS}
FIT_TASKS = ("line", "quadratic", "curve", "trig", "sin", *RANDOM_TASKS)
"""The targets :func:`run_all` fits, the seeded random ones last."""

AttnFn = Callable[[Tensor, Tensor, Tensor, Tensor], Tensor]
"""``(q, k, v, kept) -> out``: PiSA attention on bf16 ``[B, S, H, D]`` operands."""


# ------------------------------------------------------------- the attention


class _RefForwardKernelBackward(torch.autograd.Function):
    """fp32 PiSA reference forward (bf16 output) with a kernel backward (``backend``)."""

    @staticmethod
    def forward(ctx, q, k, v, kept, backend, extras):  # noqa: ANN001, ANN205, D102
        with torch.no_grad():
            out, lse = ref.pisa_forward(q.float(), k.float(), v.float(), kept, SCALE, ORDER)
        out = out.to(q.dtype).contiguous()
        ctx.save_for_backward(q, k, v, out, lse.contiguous(), kept)
        ctx.backend, ctx.extras = backend, extras
        return out

    @staticmethod
    def backward(ctx, dout):  # noqa: ANN001, ANN205, D102
        q, k, v, out, lse, kept = ctx.saved_tensors
        dq, dk, dv = attention_backward(
            q,
            k,
            v,
            out,
            dout.to(q.dtype).contiguous(),
            lse,
            backend=ctx.backend,
            kept=kept,
            order=ORDER,
            **ctx.extras,
        )
        return dq, dk, dv, None, None, None


def truth_attention(q: Tensor, k: Tensor, v: Tensor, kept: Tensor) -> Tensor:
    """The reference forward under fp32 autograd: the exact gradient of the function."""
    return ref.pisa_forward(q.float(), k.float(), v.float(), kept, SCALE, ORDER)[0]


def kernel_attention(backend: str, **extras: Any) -> AttnFn:
    """The same forward with ``backend``'s backward (``extras`` go to the backward call)."""
    return lambda q, k, v, kept: _RefForwardKernelBackward.apply(q, k, v, kept, backend, extras)


KERNELS: dict[str, tuple[str, dict[str, Any]]] = {
    "pisa_triton": ("pisa_triton", {}),
    "pisa_cuda": ("pisa_cuda", {}),
    "pisa_cuda_single": ("pisa_cuda", {"single_pass": True}),
}
"""Variant name -> ``(backend, extras)`` of a kernel backward."""


def variants() -> dict[str, AttnFn]:
    """``truth`` first, then every kernel backward available here."""
    out: dict[str, AttnFn] = {"truth": truth_attention}
    for name, (backend, extras) in KERNELS.items():
        if backend != "pisa_triton" or importlib.util.find_spec("triton") is not None:
            out[name] = kernel_attention(backend, **extras)
    return out


def load_gate() -> Callable[[Tensor, Tensor, Tensor, float, float], Tensor]:
    """``tests/_pisa_gate.gate_kept`` (the pure-torch production gate), loaded by file."""
    spec = importlib.util.spec_from_file_location("_pisa_gate", ROOT / "tests" / "_pisa_gate.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.gate_kept


# ------------------------------------------------------- direct minimisation


def _grid_minimum(f: Callable[[Tensor], Tensor]) -> float:
    """The minimum of a pointwise objective over ``[-4, 4]`` (a fine fp64 grid)."""
    return float(f(torch.linspace(-4.0, 4.0, 800001, dtype=torch.float64)).min())


def _objectives() -> dict[str, tuple[str, Callable[[Tensor], Tensor], float]]:
    fs: dict[str, tuple[str, Callable[[Tensor], Tensor]]] = {
        "x^2 + x": ("mean(o^2 + o)", lambda o: o * o + o),
        "sin": ("mean(sin(o))", torch.sin),
        "cos + quadratic": ("mean(cos(2o) + o^2/2)", lambda o: torch.cos(2.0 * o) + 0.5 * o * o),
    }
    return {name: (formula, f, _grid_minimum(f)) for name, (formula, f) in fs.items()}


OBJECTIVES = _objectives()
"""name -> (formula, pointwise objective, its minimum over the reals)."""


def _start(seed: int, seq: int, heads: int, sharp: float = 1.0) -> list[Tensor]:
    g = torch.Generator().manual_seed(seed)
    q, k, v = (0.5 * torch.randn(1, seq, heads, D, generator=g) for _ in range(3))
    return [(q * sharp).cuda(), (k * sharp).cuda(), v.cuda()]


def minimise(
    attn: AttnFn,
    f: Callable[[Tensor], Tensor],
    *,
    seq: int = 1024,
    heads: int = 2,
    ns: int = 4,
    steps: int = 200,
    lr: float = 0.05,
    seed: int = 3,
) -> list[float]:
    """Adam on ``mean(f(out))`` over ``(q, k, v)`` (fp32 leaves, cast to bf16 for the call).

    The keep set is fixed (random, ``ns`` chunks per tile), so every backward sees the same
    function. Returns the loss per step, evaluated before the step.
    """
    params = [t.requires_grad_(True) for t in _start(seed, seq, heads)]
    kept = ref.random_kept(1, heads, seq, ns, generator=torch.Generator().manual_seed(seed)).cuda()
    opt = torch.optim.Adam(params, lr=lr)
    losses = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        out = attn(*(p.to(torch.bfloat16) for p in params), kept)
        loss = f(out.float()).mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def match_pattern(
    attn: AttnFn,
    *,
    seq: int = 1024,
    heads: int = 2,
    ns: int = 4,
    steps: int = 200,
    lr: float = 0.02,
    seed: int = 5,
) -> list[float]:
    """Adam over ``(q, k)`` only, ``v`` fixed: reproduce the output of a hidden ``(q*, k*)``.

    The operands are sharpened (logit spread about 4) so that the attention pattern matters;
    the loss is the relative squared error, 1 where the output carries no information.
    """
    q, k, v = _start(seed, seq, heads, sharp=4.0)
    qs, ks, _ = _start(seed + 1, seq, heads, sharp=4.0)
    kept = ref.random_kept(1, heads, seq, ns, generator=torch.Generator().manual_seed(seed)).cuda()
    vb = v.to(torch.bfloat16)
    with torch.no_grad():
        want = truth_attention(qs.to(torch.bfloat16), ks.to(torch.bfloat16), vb, kept)
        norm = (want - want.mean()).pow(2).mean()
    params = [q.requires_grad_(True), k.requires_grad_(True)]
    opt = torch.optim.Adam(params, lr=lr)
    losses = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        out = attn(q.to(torch.bfloat16), k.to(torch.bfloat16), vb, kept)
        loss = (out.float() - want).pow(2).mean() / norm
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


# ------------------------------------------------------------ function fits


def fit(
    attn: AttnFn,
    task: str,
    gate: Callable[..., Tensor],
    *,
    steps: int = 300,
    density: float = 0.5,
    cfg: Config | None = None,
) -> dict[str, Any]:
    """Train the attention regressor on ``task``; the gate re-selects the keep set each step."""
    cfg = cfg or Config()
    model = new_model(cfg, "cuda")
    prob = make_problem(cfg, task, "cuda")
    g = torch.Generator(device="cpu").manual_seed(cfg.seed + 1)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    def call(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        with torch.no_grad():
            kept = gate(q, k, v, SCALE, density).to(torch.int32).contiguous()
        return attn(q, k, v, kept)

    losses = []
    for _ in range(steps):
        x = draw_x(cfg, g).cuda()
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(x, call), target(x, task))
        loss.backward()
        opt.step()
        losses.append(loss.item())
    with torch.no_grad():
        pred = model(prob["x_eval"], call)
    return {"losses": losses, "eval": fit_stats(pred, prob["x_eval"], prob["y_eval"])}


# ------------------------------------------------------------------ report


def run_all(steps_min: int = 200, steps_fit: int = 300) -> dict[str, Any]:
    """Every problem with every backward; loss curves, optima and gaps to ``truth``."""
    attns, gate = variants(), load_gate()
    report: dict[str, Any] = {"variants": list(attns), "minimise": {}, "fit": {}}
    for name, (formula, f, optimum) in OBJECTIVES.items():
        runs = {vn: minimise(a, f, steps=steps_min) for vn, a in attns.items()}
        report["minimise"][name] = {"formula": formula, "optimum": optimum, "runs": runs}
    runs = {vn: match_pattern(a, steps=steps_min) for vn, a in attns.items()}
    report["minimise"]["pattern"] = {
        "formula": "|o(q, k) - o(q*, k*)|^2 / var, v fixed",
        "optimum": 0.0,
        "runs": runs,
    }
    for task in FIT_TASKS:
        report["fit"][task] = {
            "formula": ALL_TASKS[task],
            "runs": {vn: fit(a, task, gate, steps=steps_fit) for vn, a in attns.items()},
        }
    return report


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(" --- " for _ in headers) + "|"]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def summary(report: dict[str, Any]) -> str:
    """Markdown tables of :func:`run_all`'s result."""
    rows = []
    for name, entry in report["minimise"].items():
        truth = entry["runs"]["truth"]
        for vn, losses in entry["runs"].items():
            gap = trajectory_distance(losses, truth)["max_rel"] if vn != "truth" else 0.0
            rows.append(
                [
                    f"{name}: {entry['formula']}",
                    vn,
                    f"{losses[0]:+.5f}",
                    f"{losses[-1]:+.5f}",
                    f"{entry['optimum']:+.5f}",
                    f"{gap:.2e}",
                ]
            )
    out = ["## Direct minimisation through one PiSA attention call", ""]
    out.append(
        _table(
            ["problem", "backward", "first loss", "last loss", "optimum", "max gap to truth"], rows
        )
    )
    rows = []
    for task, entry in report["fit"].items():
        truth = entry["runs"]["truth"]["losses"]
        for vn, run in entry["runs"].items():
            gap = trajectory_distance(run["losses"], truth)["max_rel"] if vn != "truth" else 0.0
            rows.append(
                [
                    f"{task}: {entry['formula']}",
                    vn,
                    f"{run['losses'][0]:.4f}",
                    f"{run['losses'][-1]:.2e}",
                    " / ".join(f"{e['r2']:.5f}" for e in run["eval"]),
                    f"{gap:.2e}",
                ]
            )
    out += ["", "## Function fitting with the attention regressor (PiSA, density 0.5)", ""]
    out.append(
        _table(
            ["target", "backward", "first loss", "last loss", "held-out R^2", "max gap to truth"],
            rows,
        )
    )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps-min", type=int, default=200, help="steps per minimisation")
    parser.add_argument("--steps-fit", type=int, default=300, help="steps per function fit")
    parser.add_argument("--out", default=None, help="directory for pisa_cuda_problems.json")
    args = parser.parse_args(argv)
    report = run_all(args.steps_min, args.steps_fit)
    print(summary(report))
    if args.out:
        path = Path(args.out)
        path.mkdir(parents=True, exist_ok=True)
        (path / "pisa_cuda_problems.json").write_text(json.dumps(report, indent=1))
        print(f"\nJSON: {path / 'pisa_cuda_problems.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
