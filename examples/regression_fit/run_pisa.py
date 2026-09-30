# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""PiSA half of the regression-fit check: the PiSA backward kernels on the tiny attention
regressor of :mod:`common`.

Every PiSA configuration is measured three ways: (i) gradient parity with the fp32 PiSA
reference of the SAME function and keep set (the bf16 reference as the noise floor, the
house rule 2x for ``out`` and 3x for ``dq, dk, dv``), (ii) the distance to dense
attention (FA4 and the fp32 reference), which is the approximation, not the kernel, and
(iii) what the model does with it: parameter gradients at the initial point and 600 Adam
steps on the line and the curve, against the fp32 truth and the dense FA4 baseline trained
in the same process. Determinism closes each part.

Two parts, one per venv:

* ``--part omni`` (nunchux-omni's venv): the coupled ``pisa`` backend (omni's production
  gate and compensation kernels, FA4 block-sparse exact half) with both backward engines,
  ``fa4`` (the composite) and ``triton`` (the fused kernels of ``pisa_triton``).
* ``--part triton`` (project venv, no omni): the standalone ``pisa_triton`` backward behind
  the fp32 reference forward, with the pure-torch gate of ``tests/_pisa_gate.py``.

Usage::

    CUDA_VISIBLE_DEVICES=7 PYTHON_GIL=0 PYTHONPATH=src ~/nunchux-omni/.venv/bin/python \\
        examples/regression_fit/run_pisa.py --part omni --problem R/problem.pt --out R
    CUDA_VISIBLE_DEVICES=7 PYTHON_GIL=0 uv run --no-sync python \\
        examples/regression_fit/run_pisa.py --part triton --problem R/problem.pt --out R

Writes ``<out>/pisa_<part>.json`` (no tensors) and prints a markdown summary. Every
configuration is wrapped: a failure is recorded verbatim instead of aborting the run.
"""

from __future__ import annotations

import argparse
import copy
import functools
import importlib.metadata
import importlib.util
import json
import math
import os
import sys
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
from common import (
    TASKS,
    AttnFn,
    AttnRegressor,
    Config,
    distance,
    floor_ratio,
    fp32_reference,
    grads_of,
    load_problem,
    loss_and_grads,
    train,
    trajectory_distance,
)
from torch import Tensor

from nunchux.attnbwd import attention, attention_backward, explain, list_backends
from nunchux.attnbwd.backends import _pisa_reference as ref

ROOT = Path(__file__).resolve().parents[2]
SCALE = 1.0 / math.sqrt(128)
LABELS = ("out", "dq", "dk", "dv")
LIMITS = {"out": 2.0, "dq": 3.0, "dk": 3.0, "dv": 3.0}
"""The noise-floor rule: kernel error over floor error, per tensor."""
WEIGHTS = ("wq.weight", "wk.weight", "wv.weight", "embed.weight")
DENSITIES = (1.0, 0.5)
ORDER = 2

Grads = tuple[Tensor, Tensor, Tensor, Tensor]
"""``(out, dq, dk, dv)`` in fp32, as :func:`common.grads_of` returns them."""
Selector = Callable[[Tensor, Tensor, Tensor, float, float], Tensor]
"""``(q, k, v, scale, density) -> kept [B*H, Tq, NS]`` int32."""

fp32_attn: AttnFn = functools.partial(fp32_reference, scale=SCALE)
fa4_attn: AttnFn = functools.partial(attention, backend="fa4")


# ---------------------------------------------------------------- reporting


def log(msg: str) -> None:
    """Progress line on stderr (the summary goes to stdout)."""
    print(msg, file=sys.stderr, flush=True)


def failure(exc: BaseException, lines: int = 4) -> dict[str, str]:
    """Type, the first ``lines`` of the message and the innermost frame, verbatim."""
    text = "\n".join(str(exc).splitlines()[:lines]) or repr(exc)
    frames = traceback.extract_tb(exc.__traceback__)
    where = f"{frames[-1].filename}:{frames[-1].lineno}" if frames else "?"
    return {"type": type(exc).__name__, "message": text, "raised_at": where}


class Report:
    """The JSON blob under construction plus every failure, recorded verbatim."""

    def __init__(self, part: str) -> None:
        self.data: dict[str, Any] = {"part": part, "failures": []}

    def fail(self, where: str, exc: BaseException) -> dict[str, str]:
        entry = {"where": where, **failure(exc)}
        self.data["failures"].append(entry)
        log(f"FAILED {where}: {entry['type']}: {entry['message']}")
        return entry

    def attempt(self, where: str, fn: Callable[[], Any]) -> Any | None:
        """``fn()``, or ``None`` with the exception recorded."""
        try:
            return fn()
        except Exception as exc:
            self.fail(where, exc)
            return None


# ------------------------------------------------------------------ metrics


def maxabs(a: Tensor, b: Tensor) -> float:
    return float((a.detach().float() - b.detach().float()).abs().max())


def tensor_stats(t: Tensor) -> dict[str, Any]:
    f = t.detach().float()
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype).removeprefix("torch."),
        "norm": float(f.norm()),
        "maxabs": float(f.abs().max()),
    }


def parity(kernel: Grads, truth: Grads, floor: Grads) -> dict[str, dict[str, Any]]:
    """Per tensor: the floor ratio and its verdict, plus cos / rRMSE / maxabs vs truth."""
    rows = {}
    for i, lbl in enumerate(LABELS):
        ratio = floor_ratio(kernel[i], truth[i], floor[i])
        rows[lbl] = {
            "floor_ratio": ratio,
            "limit": LIMITS[lbl],
            "pass": ratio <= LIMITS[lbl],
            "kernel_err": maxabs(kernel[i], truth[i]),
            "floor_err": maxabs(floor[i], truth[i]),
            **distance(kernel[i], truth[i]),
        }
    return rows


def against(got: Sequence[Tensor], other: Sequence[Tensor]) -> dict[str, dict[str, float]]:
    """cos / rRMSE / maxabs of ``got`` against ``other``, per tensor."""
    return {lbl: distance(a, b) for lbl, a, b in zip(LABELS, got, other, strict=True)}


def bit_equal(
    got: Sequence[Tensor], other: Sequence[Tensor], labels: Sequence[str] = LABELS
) -> dict[str, dict[str, Any]]:
    return {
        lbl: {"equal": bool(torch.equal(a, b)), "maxabs": maxabs(a, b)}
        for lbl, a, b in zip(labels, got, other, strict=True)
    }


def twice(fn: Callable[[], Any]) -> tuple[Any, Any]:
    return fn(), fn()


# -------------------------------------------------------------- environment


def _version(*names: str) -> str:
    for name in names:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return "not installed"


def env_info(part: str, q: Tensor, k: Tensor, v: Tensor) -> dict[str, Any]:
    """Versions, the device, the backend list and the selection matrix for these tensors."""
    cap = torch.cuda.get_device_capability()
    text = explain(q, k, v)
    chosen = next(line for line in text.splitlines() if line.startswith("->"))
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "torch": torch.__version__,
        "triton": _version("triton"),
        "flash_attn": _version("flash_attn_4", "flash_attn", "flash-attn"),
        "nunchux_omni": _version("nunchux_omni", "nunchux-omni"),
        "nunchux_kernels": _version("nunchux_kernels", "nunchux-kernels"),
        "device": torch.cuda.get_device_name(),
        "sm": f"sm{cap[0]}{cap[1]}",
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
        "backends_bwd": [
            {"name": b.name, "available": b.available, "reason": b.reason}
            for b in list_backends("bwd")
        ],
        "explain": text,
        "auto_choice": chosen.split()[1],
    }
    for name in ("pisa", "pisa_triton"):
        info[f"{name}_listed_ok"] = any(
            line.split()[:2] == [name, "ok"] for line in text.splitlines()
        )
        info[f"{name}_auto_picked"] = name in chosen.split()
    if part == "triton":
        info["explain_explicit_pisa_triton"] = explain(q, k, v, backend="pisa_triton")
    return info


# ------------------------------------------------------------- keep sets


def keep_set(
    select: Selector, source: str, q: Tensor, k: Tensor, v: Tensor, density: float, rep: Report
) -> tuple[Tensor, str]:
    """``kept`` at ``density`` from ``select``; ``ref.random_kept`` (recorded) if it refuses."""
    try:
        return select(q, k, v, SCALE, density).to(torch.int32).contiguous(), source
    except Exception as exc:
        rep.fail(f"keep set at density {density} from {source}", exc)
        B, S, H, _ = q.shape
        ns = max(1, round(density * math.ceil(S / ref.CHUNK)))
        g = torch.Generator().manual_seed(2026)
        kept = ref.random_kept(B, H, S, ns, generator=g).to(q.device)
        return kept, f"fallback ref.random_kept NS={ns} ({source} failed)"


def random_selector(q: Tensor, k: Tensor, v: Tensor, scale: float, density: float) -> Tensor:
    """The last-resort gate: a seeded random keep set of the right shape."""
    B, S, H, _ = q.shape
    ns = max(1, round(density * math.ceil(S / ref.CHUNK)))
    g = torch.Generator().manual_seed(2026)
    return ref.random_kept(B, H, S, ns, generator=g).to(q.device)


def load_gate(rep: Report) -> tuple[Selector, str]:
    """``tests/_pisa_gate.gate_kept`` with the repo root on ``sys.path`` (acceptable for an
    example script); loaded from its file if a foreign ``tests`` package shadows it."""
    sys.path.insert(0, str(ROOT))
    try:
        from tests._pisa_gate import gate_kept

        return gate_kept, "tests/_pisa_gate.gate_kept (pure-torch omni gate)"
    except Exception as exc:
        rep.fail("import tests._pisa_gate", exc)
    try:
        path = ROOT / "tests" / "_pisa_gate.py"
        spec = importlib.util.spec_from_file_location("_pisa_gate", path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.gate_kept, f"{path} loaded by file (pure-torch omni gate)"
    except Exception as exc:
        rep.fail("load tests/_pisa_gate.py by file", exc)
    return random_selector, "fallback ref.random_kept (gate import failed)"


# -------------------------------------------------------- pisa_triton Function


class _RefForwardTritonBackward(torch.autograd.Function):
    """fp32 PiSA reference forward (bf16 output) with the ``pisa_triton`` kernel backward.

    The keep set is taken from the gate on the current ``q, k, v`` when none is passed,
    so a training step re-selects every time the operands change.
    """

    @staticmethod
    def forward(ctx, q, k, v, kept, density, order, gate):  # noqa: ANN001, ANN205, D102
        if kept is None:
            kept = gate(q, k, v, SCALE, density)
        kept = kept.to(device=q.device, dtype=torch.int32).contiguous()
        with torch.no_grad():
            out, lse = ref.pisa_forward(q.float(), k.float(), v.float(), kept, SCALE, order)
        out = out.to(q.dtype).contiguous()
        ctx.save_for_backward(q, k, v, out, lse.contiguous(), kept)
        ctx.order = order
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
            backend="pisa_triton",
            kept=kept,
            order=ctx.order,
        )
        return dq, dk, dv, None, None, None, None


def make_triton_attention(gate: Selector) -> Callable[..., Tensor]:
    """``attn(q, k, v, *, kept=None, density=0.5, order=2)`` on the Function above."""

    def attn(
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        kept: Tensor | None = None,
        density: float = 0.5,
        order: int = ORDER,
    ) -> Tensor:
        return _RefForwardTritonBackward.apply(q, k, v, kept, density, order, gate)

    return attn


def ref_forward(
    q: Tensor, k: Tensor, v: Tensor, kept: Tensor, order: int
) -> tuple[Tensor, Tensor]:
    """``(out bf16, lse fp32)`` of the fp32 reference with this keep set."""
    with torch.no_grad():
        out, lse = ref.pisa_forward(q.float(), k.float(), v.float(), kept, SCALE, order)
    return out.to(q.dtype).contiguous(), lse.contiguous()


# ----------------------------------------------------------- gradient check


def operands(
    model: AttnRegressor, prob: dict[str, Tensor]
) -> tuple[Tensor, Tensor, Tensor, Tensor, float]:
    """``(q, k, v, dout, loss)`` at the initial parameters on the fixed point set.

    ``dout`` is the upstream gradient of the fp32-reference loss, rounded to bf16 once, so
    every backend, the truth and the floor see bit-identical operands and upstream
    gradient.
    """
    res = loss_and_grads(copy.deepcopy(model), fp32_attn, prob["x"], prob["y"])
    dout = res["dout"].to(torch.bfloat16).contiguous()
    return res["q"].contiguous(), res["k"].contiguous(), res["v"].contiguous(), dout, res["loss"]


def truth_and_floor(
    q: Tensor, k: Tensor, v: Tensor, dout: Tensor, kept: Tensor, order: int
) -> tuple[Grads, Grads]:
    """Autograd of ``ref.pisa_forward`` with this keep set: fp32 inputs (truth), bf16 (floor)."""

    def f32(a: Tensor, b: Tensor, c: Tensor) -> Tensor:
        return ref.pisa_forward(a.float(), b.float(), c.float(), kept, SCALE, order)[0]

    def b16(a: Tensor, b: Tensor, c: Tensor) -> Tensor:
        return ref.pisa_forward(a, b, c, kept, SCALE, order)[0]

    return grads_of(f32, q, k, v, dout), grads_of(b16, q, k, v, dout)


def dense_grads(
    q: Tensor, k: Tensor, v: Tensor, dout: Tensor, rep: Report
) -> dict[str, Grads | None]:
    """Dense fp32 reference and dense FA4 gradients on the same operands."""
    return {
        "fp32": rep.attempt(
            "dense fp32 reference grads", lambda: grads_of(fp32_attn, q, k, v, dout)
        ),
        "fa4": rep.attempt("dense fa4 grads", lambda: grads_of(fa4_attn, q, k, v, dout)),
    }


def config_key(engine: str | None, density: float, order: int) -> str:
    head = f"{engine} " if engine else ""
    return f"{head}d={density} o={order}"


def gradient_check(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    dout: Tensor,
    configs: Sequence[tuple[str | None, float, int]],
    run_kernel: Callable[[str | None, Tensor, int], Grads],
    select: Selector,
    source: str,
    rep: Report,
) -> tuple[dict[str, Any], dict[float, Tensor]]:
    """Every ``(engine, density, order)`` against the truth / floor of the same PiSA function
    and keep set, then against dense FA4 and the dense fp32 reference; at density 1.0 the
    bit-equality with dense FA4; engine-vs-engine agreement when two engines are present."""
    out: dict[str, Any] = {
        "operands": {
            n: tensor_stats(t) for n, t in (("q", q), ("k", k), ("v", v), ("dout", dout))
        },
        "dout_rounded_to_bf16": True,
        "kept_source": source,
        "kept": {},
        "configs": {},
        "engine_agreement": {},
        "pisa_truth_vs_dense_fp32": {},
        "dense_fa4_vs_dense_fp32": None,
    }
    dense = dense_grads(q, k, v, dout, rep)
    if dense["fa4"] is not None and dense["fp32"] is not None:
        out["dense_fa4_vs_dense_fp32"] = against(dense["fa4"], dense["fp32"])
    kepts: dict[float, Tensor] = {}
    truths: dict[tuple[float, int], tuple[Grads, Grads]] = {}
    kernels: dict[tuple[str | None, float, int], Grads] = {}
    for engine, density, order in configs:
        if density not in kepts:
            kept, src = keep_set(select, source, q, k, v, density, rep)
            kepts[density] = kept
            out["kept"][str(density)] = {
                "source": src,
                "shape": list(kept.shape),
                "NS": int(kept.shape[-1]),
                "rows": kept.cpu().tolist(),
            }
        kept = kepts[density]
        key = config_key(engine, density, order)
        entry: dict[str, Any] = {
            "engine": engine,
            "density": density,
            "order": order,
            "NS": int(kept.shape[-1]),
        }
        out["configs"][key] = entry
        try:
            if (density, order) not in truths:
                truths[(density, order)] = truth_and_floor(q, k, v, dout, kept, order)
            truth, floor = truths[(density, order)]
            kernel = run_kernel(engine, kept, order)
            torch.cuda.synchronize()
        except Exception as exc:
            entry["error"] = rep.fail(f"gradient check {key}", exc)
            continue
        kernels[(engine, density, order)] = kernel
        entry["vs_truth"] = parity(kernel, truth, floor)
        entry["pass"] = all(r["pass"] for r in entry["vs_truth"].values())
        entry["floor_vs_truth"] = against(floor, truth)
        for name in ("fa4", "fp32"):
            if dense[name] is not None:
                entry[f"vs_dense_{name}"] = against(kernel, dense[name])
        if density == 1.0 and dense["fa4"] is not None:
            entry["bit_equal_dense_fa4"] = bit_equal(kernel, dense["fa4"])
        log(
            f"grad check {key}: floor ratios "
            + " ".join(f"{lbl}={entry['vs_truth'][lbl]['floor_ratio']:.2f}" for lbl in LABELS)
        )
    if dense["fp32"] is not None:
        for (density, order), (truth, _floor) in truths.items():
            out["pisa_truth_vs_dense_fp32"][config_key(None, density, order)] = against(
                truth, dense["fp32"]
            )
    engines = sorted({e for e, _, _ in configs if e is not None})
    if len(engines) == 2:
        first, second = engines
        for _, density, order in configs:
            a, b = kernels.get((first, density, order)), kernels.get((second, density, order))
            if a is not None and b is not None:
                out["engine_agreement"][config_key(None, density, order)] = {
                    "pair": f"{second} vs {first}",
                    "distance": against(b, a),
                    "bit_equal": bit_equal(b, a),
                }
    return out, kepts


# ------------------------------------------------------- parameter gradients


def _flat_params(res: dict[str, Any]) -> Tensor:
    return torch.cat([res["params"][n].flatten() for n in sorted(res["params"])])


def param_grads(
    model: AttnRegressor, prob: dict[str, Tensor], attns: dict[str, AttnFn], rep: Report, task: str
) -> dict[str, Any]:
    """One full-batch loss and backward per attention; parameter gradients vs truth and FA4."""
    results: dict[str, dict[str, Any]] = {}
    for name, attn in attns.items():
        res = rep.attempt(
            f"param grads [{task}] {name}",
            functools.partial(loss_and_grads, copy.deepcopy(model), attn, prob["x"], prob["y"]),
        )
        if res is not None:
            results[name] = res
    table: dict[str, Any] = {}
    for name, res in results.items():
        flat = _flat_params(res)
        row: dict[str, Any] = {
            "loss": res["loss"],
            "n_params": int(flat.numel()),
            "grad_norm": float(flat.norm()),
        }
        for refname in ("truth", "fa4"):
            other = results.get(refname)
            if other is None or refname == name:
                continue
            row[f"vs_{refname}"] = {
                "all": distance(flat, _flat_params(other)),
                **{w: distance(res["params"][w], other["params"][w]) for w in WEIGHTS},
                "boundary": {
                    lbl: distance(res[lbl], other[lbl]) for lbl in ("out", "dq", "dk", "dv")
                },
            }
        table[name] = row
    return table


# ----------------------------------------------------------------- training


def training(
    model: AttnRegressor,
    prob: dict[str, Tensor],
    cfg: Config,
    task: str,
    attns: dict[str, AttnFn],
    rep: Report,
    steps: int | None,
) -> dict[str, Any]:
    """``train`` from the same initial parameters per attention; trajectories vs truth and FA4."""
    runs: dict[str, dict[str, Any]] = {}
    for name, attn in attns.items():
        r = rep.attempt(
            f"training [{task}] {name}",
            functools.partial(train, copy.deepcopy(model), attn, prob, cfg, task, steps=steps),
        )
        if r is not None:
            runs[name] = r
            log(
                f"train [{task}] {name}: final loss {r['final_loss']:.4e}, "
                f"{r['ms_per_step']:.2f} ms/step (SMOKE), r2 "
                + "/".join(f"{f['r2']:.4f}" for f in r["eval_fit"])
            )
    table: dict[str, Any] = {}
    for name, r in runs.items():
        losses = r["losses"]
        row: dict[str, Any] = {
            "steps": len(losses),
            "final_loss": r["final_loss"],
            "mean_last_50": sum(losses[-50:]) / len(losses[-50:]),
            "min_loss": min(losses),
            "ms_per_step_SMOKE": r["ms_per_step"],
            "eval_fit": r["eval_fit"],
            "loss_curve_every_20": [*losses[::20], losses[-1]],
        }
        for refname in ("truth", "fa4"):
            if refname in runs and refname != name:
                row[f"traj_vs_{refname}"] = trajectory_distance(losses, runs[refname]["losses"])
        table[name] = row
    return table


def per_task(problem: str, attns: dict[str, AttnFn], rep: Report, steps: int | None) -> None:
    """Parameter gradients at init and training on both tasks, from the saved init."""
    rep.data["param_grads"], rep.data["training"] = {}, {}
    for task in TASKS:
        cfg, model, prob = load_problem(problem, task, "cuda")
        rep.data["param_grads"][task] = param_grads(model, prob, attns, rep, task)
        rep.data["training"][task] = training(model, prob, cfg, task, attns, rep, steps)


# -------------------------------------------------------------- determinism


def determinism_omni(
    q: Tensor, k: Tensor, v: Tensor, dout: Tensor, kept: Tensor, rep: Report
) -> dict[str, Any]:
    """Both engines twice on one saved forward tuple (backward alone) and the whole Function
    twice (forward + backward); bit-equality per tensor."""
    from nunchux.attnbwd.backends.pisa import pisa_attention
    from nunchux.attnbwd.registry import get_backend
    from nunchux.attnbwd.spec import AttnSpec

    result: dict[str, Any] = {"density": 0.5, "order": ORDER, "NS": int(kept.shape[-1])}
    backend = get_backend("pisa", "fwd")
    spec = AttnSpec.from_tensors(q, k, v, extras={"kept": kept, "order": ORDER})
    state = rep.attempt(
        "determinism forward_with_state",
        lambda: backend.forward_with_state(spec, q, k, v, kept=kept, order=ORDER),  # type: ignore[attr-defined]
    )
    dout_b = dout.to(torch.bfloat16).contiguous()
    for engine in ("fa4", "triton"):
        entry: dict[str, Any] = {}
        result[engine] = entry
        if state is not None:
            out, lse, (kept_, kc, vc, h) = state
            bwd = functools.partial(
                backend.backward,  # type: ignore[attr-defined]
                spec,
                q,
                k,
                v,
                out,
                dout_b,
                lse,
                kept=kept_,
                order=ORDER,
                chunk_stats=(kc, vc, h),
                engine=engine,
            )
            pair = rep.attempt(
                f"determinism backward twice [{engine}]", functools.partial(twice, bwd)
            )
            if pair is not None:
                entry["backward_twice"] = bit_equal(pair[0], pair[1], LABELS[1:])
        fn = functools.partial(pisa_attention, kept=kept, order=ORDER, engine=engine)
        pair = rep.attempt(
            f"determinism function twice [{engine}]",
            functools.partial(twice, functools.partial(grads_of, fn, q, k, v, dout)),
        )
        if pair is not None:
            entry["function_twice"] = bit_equal(pair[0], pair[1])
    return result


def determinism_triton(
    q: Tensor, k: Tensor, v: Tensor, dout: Tensor, kept: Tensor, rep: Report
) -> dict[str, Any]:
    """``attention_backward(backend="pisa_triton")`` twice on one saved tuple."""
    result: dict[str, Any] = {"density": 0.5, "order": ORDER, "NS": int(kept.shape[-1])}
    out, lse = ref_forward(q, k, v, kept, ORDER)
    bwd = functools.partial(
        attention_backward,
        q,
        k,
        v,
        out,
        dout.to(torch.bfloat16).contiguous(),
        lse,
        backend="pisa_triton",
        kept=kept,
        order=ORDER,
    )
    pair = rep.attempt("determinism pisa_triton backward twice", lambda: twice(bwd))
    if pair is not None:
        result["backward_twice"] = bit_equal(pair[0], pair[1], LABELS[1:])
    return result


# -------------------------------------------------------------------- parts


def run_omni(problem: str, rep: Report, steps: int | None) -> None:
    """The coupled ``pisa`` backend (omni venv), engines ``fa4`` and ``triton``."""
    from nunchux.attnbwd.backends.pisa import pisa_attention, pisa_select

    cfg, model, prob = load_problem(problem, "line", "cuda")
    q, k, v, dout, loss0 = operands(model, prob)
    rep.data["env"] = env_info("omni", q, k, v)
    rep.data["problem_cfg"] = cfg.__dict__ | {"init_loss_line_fp32": loss0}
    log("env: " + ", ".join(f"{n}={rep.data['env'][n]}" for n in ("torch", "triton", "sm")))

    configs: list[tuple[str | None, float, int]] = [
        ("fa4", 1.0, 2),
        ("triton", 1.0, 2),
        ("fa4", 0.5, 2),
        ("triton", 0.5, 2),
        ("fa4", 0.5, 1),
        ("triton", 0.5, 1),
    ]

    def run_kernel(engine: str | None, kept: Tensor, order: int) -> Grads:
        fn = functools.partial(pisa_attention, kept=kept, order=order, engine=engine)
        return grads_of(fn, q, k, v, dout)

    source = "omni pisa_select (production gate: fused_chunk_reduce_nhd + pooled_scores)"
    gc, kepts = gradient_check(q, k, v, dout, configs, run_kernel, pisa_select, source, rep)
    rep.data["gradient_check"] = gc

    attns: dict[str, AttnFn] = {"truth": fp32_attn, "fa4": fa4_attn}
    for engine in ("fa4", "triton"):
        for density in DENSITIES:
            attns[f"pisa[{engine}] d={density}"] = functools.partial(
                pisa_attention, density=density, order=ORDER, engine=engine
            )
    per_task(problem, attns, rep, steps)
    if 0.5 in kepts:
        rep.data["determinism"] = determinism_omni(q, k, v, dout, kepts[0.5], rep)


def run_triton(problem: str, rep: Report, steps: int | None) -> None:
    """The standalone ``pisa_triton`` backward (project venv) behind the reference forward."""
    gate, source = load_gate(rep)
    attn_fn = make_triton_attention(gate)
    cfg, model, prob = load_problem(problem, "line", "cuda")
    q, k, v, dout, loss0 = operands(model, prob)
    rep.data["env"] = env_info("triton", q, k, v)
    rep.data["problem_cfg"] = cfg.__dict__ | {"init_loss_line_fp32": loss0}
    log("env: " + ", ".join(f"{n}={rep.data['env'][n]}" for n in ("torch", "triton", "sm")))

    configs: list[tuple[str | None, float, int]] = [
        (None, 1.0, 2),
        (None, 0.5, 2),
        (None, 1.0, 1),
        (None, 0.5, 1),
    ]

    def run_kernel(_engine: str | None, kept: Tensor, order: int) -> Grads:
        return grads_of(functools.partial(attn_fn, kept=kept, order=order), q, k, v, dout)

    gc, kepts = gradient_check(q, k, v, dout, configs, run_kernel, gate, source, rep)
    rep.data["gradient_check"] = gc

    attns: dict[str, AttnFn] = {"truth": fp32_attn, "fa4": fa4_attn}
    for density in DENSITIES:
        attns[f"pisa_triton d={density}"] = functools.partial(
            attn_fn, density=density, order=ORDER
        )
    per_task(problem, attns, rep, steps)
    if 0.5 in kepts:
        rep.data["determinism"] = determinism_triton(q, k, v, dout, kepts[0.5], rep)


# ------------------------------------------------------------------ summary


def _f(x: Any, spec: str = ".3e") -> str:
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int | float):
        return format(x, spec)
    return str(x)


def _cr(d: dict[str, float] | None) -> str:
    """``cos / rrmse`` of one distance dict."""
    return "-" if d is None else f"{d['cos']:.6f} / {d['rrmse']:.3e}"


def md_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(" --- " for _ in headers) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _summary_env(env: dict[str, Any]) -> list[str]:
    keys = (
        "python",
        "torch",
        "triton",
        "flash_attn",
        "nunchux_omni",
        "nunchux_kernels",
        "device",
        "sm",
        "CUDA_VISIBLE_DEVICES",
        "auto_choice",
        "pisa_listed_ok",
        "pisa_auto_picked",
        "pisa_triton_listed_ok",
        "pisa_triton_auto_picked",
    )
    lines = ["## Environment", ""]
    lines += [f"- {k}: {env.get(k)}" for k in keys]
    lines.append(
        "- backends (bwd): "
        + ", ".join(
            f"{b['name']}={'ok' if b['available'] else 'unavailable (' + str(b['reason']) + ')'}"
            for b in env.get("backends_bwd", [])
        )
    )
    lines += ["", "```", env.get("explain", ""), "```"]
    if "explain_explicit_pisa_triton" in env:
        lines += [
            'explicit `backend="pisa_triton"`:',
            "```",
            env["explain_explicit_pisa_triton"],
            "```",
        ]
    return lines


def _summary_gradients(gc: dict[str, Any]) -> list[str]:
    lines = ["## Gradient check (line task, initial parameters, fixed point set)", ""]
    lines.append(f"- keep set: {gc['kept_source']}; dout rounded to bf16 once")
    for dens, info in gc["kept"].items():
        lines.append(f"- density {dens}: NS={info['NS']} shape={info['shape']} ({info['source']})")
    ops = gc["operands"]
    lines.append(
        "- operands: "
        + ", ".join(f"{n} norm {ops[n]['norm']:.3e} maxabs {ops[n]['maxabs']:.3e}" for n in ops)
    )
    lines.append("")
    rows = []
    for key, e in gc["configs"].items():
        if "error" in e:
            rows.append(
                [key, "ERROR", e["error"]["type"], e["error"]["message"], "", "", "", "", "", ""]
            )
            continue
        for lbl in LABELS:
            t = e["vs_truth"][lbl]
            rows.append(
                [
                    key,
                    lbl,
                    f"{t['floor_ratio']:.2f}" + ("" if t["pass"] else " **FAIL**"),
                    _f(t["kernel_err"]),
                    _f(t["floor_err"]),
                    f"{t['cos']:.6f}",
                    _f(t["rrmse"]),
                    _f(t["maxabs"]),
                    _cr(e.get("vs_dense_fa4", {}).get(lbl)),
                    _cr(e.get("vs_dense_fp32", {}).get(lbl)),
                ]
            )
    lines.append(
        md_table(
            [
                "config",
                "tensor",
                "floor ratio",
                "kernel err",
                "floor err",
                "cos vs truth",
                "rrmse vs truth",
                "maxabs vs truth",
                "cos / rrmse vs dense fa4",
                "cos / rrmse vs dense fp32",
            ],
            rows,
        )
    )
    eq_rows = [
        [key, lbl, _f(r["equal"]), _f(r["maxabs"])]
        for key, e in gc["configs"].items()
        for lbl, r in e.get("bit_equal_dense_fa4", {}).items()
    ]
    if eq_rows:
        lines += ["", "Density 1.0 vs dense FA4 (bit-equality):", ""]
        lines.append(md_table(["config", "tensor", "torch.equal", "maxabs"], eq_rows))
    if gc.get("engine_agreement"):
        lines += ["", "Engine agreement (triton engine vs fa4 engine, same keep set):", ""]
        rows = [
            [key, lbl, _cr(d), _f(a["distance"][lbl]["maxabs"]), _f(a["bit_equal"][lbl]["equal"])]
            for key, a in gc["engine_agreement"].items()
            for lbl, d in a["distance"].items()
        ]
        lines.append(md_table(["config", "tensor", "cos / rrmse", "maxabs", "bit-equal"], rows))
    if gc.get("pisa_truth_vs_dense_fp32"):
        lines += ["", "The approximation itself: fp32 PiSA truth vs dense fp32 reference:", ""]
        rows = [
            [key, lbl, _cr(d), _f(d["maxabs"])]
            for key, t in gc["pisa_truth_vs_dense_fp32"].items()
            for lbl, d in t.items()
        ]
        lines.append(md_table(["config", "tensor", "cos / rrmse", "maxabs"], rows))
    if gc.get("dense_fa4_vs_dense_fp32"):
        lines.append(
            "- dense fa4 vs dense fp32: "
            + ", ".join(f"{lbl} {_cr(d)}" for lbl, d in gc["dense_fa4_vs_dense_fp32"].items())
        )
    return lines


def _summary_params(pg: dict[str, Any]) -> list[str]:
    lines = ["## Parameter gradients at the initial parameters", ""]
    for task, table in pg.items():
        lines += [f"### {task} ({TASKS[task]})", ""]
        rows = []
        for name, row in table.items():
            vt, vf = row.get("vs_truth"), row.get("vs_fa4")
            rows.append(
                [
                    name,
                    _f(row["loss"], ".6e"),
                    _cr(vt and vt["all"]),
                    *[_cr(vt and vt[w]) for w in WEIGHTS],
                    _cr(vf and vf["all"]),
                ]
            )
        lines.append(
            md_table(
                [
                    "config",
                    "loss",
                    "all vs truth",
                    *[f"{w} vs truth" for w in WEIGHTS],
                    "all vs fa4",
                ],
                rows,
            )
        )
        lines.append("")
    return lines


def _summary_training(tr: dict[str, Any]) -> list[str]:
    steps = next((row["steps"] for table in tr.values() for row in table.values()), "?")
    lines = [
        f"## Training ({steps} Adam steps, points redrawn each step; ms/step is SMOKE grade)",
        "",
    ]
    for task, table in tr.items():
        lines += [f"### {task} ({TASKS[task]})", ""]
        rows = []
        for name, row in table.items():
            fit = row["eval_fit"]
            vt, vf = row.get("traj_vs_truth"), row.get("traj_vs_fa4")
            rows.append(
                [
                    name,
                    _f(row["final_loss"], ".4e"),
                    _f(row["mean_last_50"], ".4e"),
                    " / ".join(f"{f['r2']:.5f}" for f in fit),
                    " / ".join(f"{f['slope']:.4f}" for f in fit),
                    " / ".join(f"{f['intercept']:.4f}" for f in fit),
                    "-" if vt is None else f"{vt['max_rel']:.3e} / {vt['final_rel']:.3e}",
                    "-" if vf is None else f"{vf['max_rel']:.3e} / {vf['final_rel']:.3e}",
                    f"{row['ms_per_step_SMOKE']:.2f}",
                ]
            )
        lines.append(
            md_table(
                [
                    "config",
                    "final loss",
                    "mean last 50",
                    "eval r2 (row0 / row1)",
                    "slope",
                    "intercept",
                    "traj vs truth (max / final rel)",
                    "traj vs fa4 (max / final rel)",
                    "ms/step",
                ],
                rows,
            )
        )
        lines.append("")
    return lines


def _summary_determinism(det: dict[str, Any]) -> list[str]:
    lines = [f"## Determinism (density {det.get('density')}, order {det.get('order')})", ""]
    for key, val in det.items():
        if not isinstance(val, dict):
            continue
        if "equal" in next(iter(val.values()), {}):  # a bit_equal table (triton part)
            lines.append(
                f"- {key}: "
                + ", ".join(
                    f"{lbl} equal={_f(r['equal'])} maxabs={_f(r['maxabs'])}"
                    for lbl, r in val.items()
                )
            )
            continue
        for kind, table in val.items():
            lines.append(
                f"- engine {key}, {kind}: "
                + ", ".join(
                    f"{lbl} equal={_f(r['equal'])} maxabs={_f(r['maxabs'])}"
                    for lbl, r in table.items()
                )
            )
    return lines


def summary(data: dict[str, Any]) -> str:
    """The markdown summary of one part."""
    lines = [f"# PiSA regression fit, part `{data['part']}`", ""]
    if "env" in data:
        lines += _summary_env(data["env"]) + [""]
    if "gradient_check" in data:
        lines += _summary_gradients(data["gradient_check"]) + [""]
    if data.get("param_grads"):
        lines += _summary_params(data["param_grads"])
    if data.get("training"):
        lines += _summary_training(data["training"])
    if data.get("determinism"):
        lines += _summary_determinism(data["determinism"]) + [""]
    lines += ["## Failures", ""]
    if data["failures"]:
        lines += [
            f"- {f['where']}: {f['type']}: {f['message']} (at {f['raised_at']})"
            for f in data["failures"]
        ]
    else:
        lines.append("none")
    return "\n".join(lines)


# --------------------------------------------------------------------- main


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Tensor):
        return obj.detach().cpu().tolist()
    return str(obj)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", choices=("omni", "triton"), required=True)
    parser.add_argument("--problem", default=None, help="saved problem (default <out>/problem.pt)")
    parser.add_argument("--out", default="results", help="directory for pisa_<part>.json")
    parser.add_argument("--steps", type=int, default=None, help="training steps (default: saved)")
    args = parser.parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    problem = Path(args.problem) if args.problem else out_dir / "problem.pt"

    rep = Report(args.part)
    rep.data["problem"] = str(problem)
    rep.data["steps_override"] = args.steps
    runner = run_omni if args.part == "omni" else run_triton
    try:
        runner(str(problem), rep, args.steps)
    except Exception as exc:
        rep.fail("part driver", exc)
        traceback.print_exc()
    path = out_dir / f"pisa_{args.part}.json"
    path.write_text(json.dumps(rep.data, indent=1, default=_json_default))
    print(summary(rep.data))
    print(f"\nJSON: {path}")
    return 1 if rep.data["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
