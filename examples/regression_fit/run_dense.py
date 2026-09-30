# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Regression-fit check of the dense backward backends: fa4, triton, sdpa, reference, cuda.

Sections, each written to the JSON report and printed as markdown:

1. environment and the selection matrix;
2. gradients at the attention boundary for every (forward, backward) pair on identical
   operands, against the fp32 closed form (truth, with the bf16 noise-floor ratio), FA4,
   and PyTorch's own SDPA autograd;
3. parameter gradients of the regression model at its initial parameters;
4. determinism (two backward runs on the same inputs);
5. the ``cuda`` backend's refusal;
6. training the regression model on the line and the curve with every pair;
7. the MXFP8 training mode with the FA4 and Triton core backwards.

Usage::

    CUDA_VISIBLE_DEVICES=6 PYTHON_GIL=0 uv run --no-sync python \\
        examples/regression_fit/run_dense.py --problem results/problem.pt --out results
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    TASKS,
    AttnFn,
    bf16_reference,
    distance,
    floor_ratio,
    fp32_reference,
    grads_of,
    load_problem,
    loss_and_grads,
    torch_sdpa,
    train,
    trajectory_distance,
)

from nunchux.attnbwd import (  # noqa: E402
    EXT_ERROR,
    HAS_CUDA_EXT,
    BackendSelectionError,
    attention,
    explain,
    get_cuda_sm,
    list_backends,
)
from nunchux.attnbwd.registry import get_backend  # noqa: E402
from nunchux.attnbwd.select import resolve  # noqa: E402
from nunchux.attnbwd.spec import AttnSpec  # noqa: E402

LABELS = ("out", "dq", "dk", "dv")
LIMITS = (2.0, 3.0, 3.0, 3.0)
FWDS = ("fa4", "sdpa", "reference")
BWDS = ("fa4", "triton", "sdpa", "reference")
PAIRS: list[tuple[str, str]] = [(f, b) for f in FWDS for b in BWDS] + [("auto", "auto")]
TRAIN_PAIRS: list[tuple[str, str]] = [
    ("fa4", "fa4"),
    ("fa4", "triton"),
    ("fa4", "sdpa"),
    ("fa4", "reference"),
    ("sdpa", "sdpa"),
    ("reference", "reference"),
    ("auto", "auto"),
]


# ------------------------------------------------------------------ spies


class CallCounter:
    """Counts the ``forward``/``backward`` calls of every registered backend instance."""

    def __init__(self) -> None:
        self.counts: dict[tuple[str, str], int] = {}
        for kind, method in (("fwd", "forward"), ("bwd", "backward")):
            for info in list_backends(kind):
                if not info.available:
                    continue
                inst = get_backend(info.name, kind)
                if not hasattr(inst, method):
                    continue
                self._wrap(inst, method, (kind, info.name))

    def _wrap(self, inst: Any, method: str, key: tuple[str, str]) -> None:
        original = getattr(inst, method)
        self.counts[key] = 0

        def counted(*args: Any, **kw: Any) -> Any:
            self.counts[key] += 1
            return original(*args, **kw)

        setattr(inst, method, counted)

    def snapshot(self) -> dict[tuple[str, str], int]:
        return dict(self.counts)

    def delta(self, before: dict[tuple[str, str], int]) -> dict[str, int]:
        return {
            f"{kind}:{name}": n - before.get((kind, name), 0)
            for (kind, name), n in self.counts.items()
            if n - before.get((kind, name), 0)
        }


def pair_fn(fwd: str, bwd: str, **kw: Any) -> AttnFn:
    return lambda q, k, v: attention(q, k, v, backend=fwd, bwd_backend=bwd, **kw)


def resolved(fwd: str, bwd: str, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> str:
    spec = AttnSpec.from_tensors(q, k, v)
    return f"{resolve(fwd, spec, 'fwd').name}/{resolve(bwd, spec, 'bwd').name}"


# --------------------------------------------------------------- sections


def section_env(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> dict[str, Any]:
    import triton  # noqa: PLC0415

    try:
        from importlib.metadata import version  # noqa: PLC0415

        fa_ver = version("flash-attn-4")
    except Exception:  # noqa: BLE001
        fa_ver = "unknown"
    return {
        "torch": torch.__version__,
        "triton": triton.__version__,
        "flash_attn": fa_ver,
        "sm": get_cuda_sm(),
        "device": torch.cuda.get_device_name(),
        "cuda_ext": HAS_CUDA_EXT,
        "cuda_ext_error": EXT_ERROR,
        "backends": {
            kind: {b.name: (b.available, b.reason) for b in list_backends(kind)}
            for kind in ("fwd", "bwd")
        },
        "explain_bwd": explain(q, k, v),
        "explain_fwd": explain(q, k, v, kind="fwd"),
    }


def section_boundary(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dout: torch.Tensor,
    scale: float,
    spy: CallCounter,
) -> dict[str, Any]:
    truth = grads_of(lambda a, b, c: fp32_reference(a, b, c, scale), q, k, v, dout)
    floor = grads_of(lambda a, b, c: bf16_reference(a, b, c, scale), q, k, v, dout)
    fa4 = grads_of(pair_fn("fa4", "fa4"), q, k, v, dout)
    sdpa_ag = grads_of(lambda a, b, c: torch_sdpa(a, b, c, scale), q, k, v, dout)
    floor_vs_truth = {lbl: distance(floor[i], truth[i]) for i, lbl in enumerate(LABELS)}
    rows: dict[str, Any] = {}
    for fwd, bwd in PAIRS:
        name = f"{fwd}/{bwd}"
        before = spy.snapshot()
        try:
            got = grads_of(pair_fn(fwd, bwd), q, k, v, dout)
        except Exception as err:  # noqa: BLE001
            rows[name] = {"error": f"{type(err).__name__}: {str(err).splitlines()[0]}"}
            continue
        rows[name] = {
            "resolved": resolved(fwd, bwd, q, k, v),
            "calls": spy.delta(before),
            "vs_truth": {
                lbl: {
                    **distance(got[i], truth[i]),
                    "ratio": floor_ratio(got[i], truth[i], floor[i]),
                }
                for i, lbl in enumerate(LABELS)
            },
            "vs_fa4": {lbl: distance(got[i], fa4[i]) for i, lbl in enumerate(LABELS)},
            "vs_torch_sdpa": {lbl: distance(got[i], sdpa_ag[i]) for i, lbl in enumerate(LABELS)},
            "pass": all(
                floor_ratio(got[i], truth[i], floor[i]) <= LIMITS[i] for i in range(len(LABELS))
            ),
        }
    return {
        "shape": list(q.shape),
        "floor_vs_truth": floor_vs_truth,
        "torch_sdpa_vs_truth": {
            lbl: distance(sdpa_ag[i], truth[i]) for i, lbl in enumerate(LABELS)
        },
        "fa4_vs_truth": {lbl: distance(fa4[i], truth[i]) for i, lbl in enumerate(LABELS)},
        "pairs": rows,
    }


def _flat(params: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([params[n].flatten() for n in sorted(params)])


def section_params(model, prob, scale: float) -> dict[str, Any]:  # noqa: ANN001
    keys = ("embed.weight", "wq.weight", "wk.weight", "wv.weight", "head.weight")
    out: dict[str, Any] = {}
    for task in TASKS:
        x, y = prob[task]["x"], prob[task]["y"]
        truth = loss_and_grads(
            copy.deepcopy(model), lambda a, b, c: fp32_reference(a, b, c, scale), x, y
        )
        fa4 = loss_and_grads(copy.deepcopy(model), pair_fn("fa4", "fa4"), x, y)
        sdpa_ag = loss_and_grads(
            copy.deepcopy(model), lambda a, b, c: torch_sdpa(a, b, c, scale), x, y
        )
        rows: dict[str, Any] = {
            "fp32_truth": {"loss": truth["loss"]},
            "torch_sdpa_autograd": {
                "loss": sdpa_ag["loss"],
                "all_vs_truth": distance(_flat(sdpa_ag["params"]), _flat(truth["params"])),
            },
        }
        for fwd, bwd in TRAIN_PAIRS:
            got = loss_and_grads(copy.deepcopy(model), pair_fn(fwd, bwd), x, y)
            rows[f"{fwd}/{bwd}"] = {
                "loss": got["loss"],
                "all_vs_truth": distance(_flat(got["params"]), _flat(truth["params"])),
                "all_vs_fa4": distance(_flat(got["params"]), _flat(fa4["params"])),
                "per_tensor_vs_truth": {
                    k: distance(got["params"][k], truth["params"][k]) for k in keys
                },
                "boundary_vs_truth": {
                    lbl: distance(got[lbl], truth[lbl]) for lbl in ("dq", "dk", "dv")
                },
            }
        out[task] = rows
    return out


def section_determinism(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, dout: torch.Tensor
) -> dict[str, Any]:
    res: dict[str, Any] = {}
    configs = [(b, {}) for b in BWDS] + [("fa4", {"deterministic": True})]
    for bwd, kw in configs:
        name = bwd + ("+deterministic" if kw else "")
        a = grads_of(pair_fn("fa4", bwd, **kw), q, k, v, dout)
        b = grads_of(pair_fn("fa4", bwd, **kw), q, k, v, dout)
        res[name] = {
            lbl: bool(torch.equal(a[i], b[i])) for i, lbl in enumerate(LABELS) if lbl != "out"
        }
        res[name]["maxabs_between_runs"] = max(
            float((a[i] - b[i]).abs().max()) for i in range(1, 4)
        )
    return res


def section_cuda(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> dict[str, Any]:
    try:
        attention(q, k, v, backend="fa4", bwd_backend="cuda")
    except BackendSelectionError as err:
        return {"refused": True, "message": str(err).splitlines()[0]}
    return {"refused": False}


def section_training(model, prob, cfg, scale: float) -> dict[str, Any]:  # noqa: ANN001
    out: dict[str, Any] = {}
    for task in TASKS:
        runs: dict[str, Any] = {}
        runs["fp32_truth"] = train(
            copy.deepcopy(model),
            lambda a, b, c: fp32_reference(a, b, c, scale),
            prob[task],
            cfg,
            task,
        )
        runs["torch_sdpa_autograd"] = train(
            copy.deepcopy(model), lambda a, b, c: torch_sdpa(a, b, c, scale), prob[task], cfg, task
        )
        for fwd, bwd in TRAIN_PAIRS:
            try:
                runs[f"{fwd}/{bwd}"] = train(
                    copy.deepcopy(model), pair_fn(fwd, bwd), prob[task], cfg, task
                )
            except Exception as err:  # noqa: BLE001
                runs[f"{fwd}/{bwd}"] = {
                    "error": f"{type(err).__name__}: {str(err).splitlines()[0]}"
                }
        table: dict[str, Any] = {}
        for name, r in runs.items():
            if "error" in r:
                table[name] = r
                continue
            table[name] = {
                "first_loss": r["losses"][0],
                "final_loss": r["final_loss"],
                "min_loss": min(r["losses"]),
                "eval_fit": r["eval_fit"],
                "ms_per_step": r["ms_per_step"],
                "traj_vs_truth": trajectory_distance(r["losses"], runs["fp32_truth"]["losses"]),
                "traj_vs_fa4": trajectory_distance(r["losses"], runs["fa4/fa4"]["losses"]),
                "pred_vs_truth": distance(r["pred_eval"], runs["fp32_truth"]["pred_eval"]),
            }
        out[task] = table
    return out


def section_mxfp8(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dout: torch.Tensor,
    scale: float,
    model,  # noqa: ANN001
    prob,  # noqa: ANN001
    cfg,  # noqa: ANN001
) -> dict[str, Any]:
    from nunchux.attnbwd import mxfp8_attention  # noqa: PLC0415
    from nunchux.attnbwd import mxfp8_reference as ref  # noqa: PLC0415

    hb = 64

    def bf16_floor(p_mode: str):  # noqa: ANN202
        with torch.no_grad():
            qh, kh, vh = (
                t.to(torch.bfloat16) for t in ref.prepare(q, k, v, scale=scale, hb=hb, quant=True)
            )
        qb, kb, vb = (t.clone().requires_grad_(True) for t in (qh, kh, vh))
        s2 = qb.transpose(1, 2) @ kb.transpose(1, 2).transpose(-1, -2)
        u = s2.float() - s2.float().amax(-1, keepdim=True)
        e = torch.exp2(u)
        l = e.sum(-1, keepdim=True)  # noqa: E741
        p = e / l
        pt = p if p_mode == "exact" else ref.byte_exp2(u, axis=-1) / l
        o = (ref.ste(p, pt).to(torch.bfloat16) @ vb.transpose(1, 2)).transpose(1, 2)
        g = torch.autograd.grad(o, (qb, kb, vb), dout.to(o.dtype))
        dq, dk, dv = ref.core_to_input_grads(
            g[0].float(), g[1].float(), g[2].float(), scale=scale, hb=hb
        )
        return o.detach().float(), dq, dk, dv

    configs: dict[str, dict[str, Any]] = {
        "mxfp8 exact-P / bwd fa4": {"p_mode": "exact", "p_byte": False, "bwd_backend": "fa4"},
        "mxfp8 exact-P / bwd triton": {
            "p_mode": "exact",
            "p_byte": False,
            "bwd_backend": "triton",
        },
        "mxfp8 byte-P / bwd triton p_byte": {
            "p_mode": "byte",
            "p_byte": True,
            "bwd_backend": "triton",
        },
    }
    grads: dict[str, Any] = {}
    kernels: dict[str, tuple[torch.Tensor, ...]] = {}
    for name, kw in configs.items():
        truth = grads_of(
            lambda a, b, c, pm=kw["p_mode"]: ref.mxfp8_attention(
                a.float(), b.float(), c.float(), scale=scale, hb=hb, p_mode=pm
            )[0],
            q,
            k,
            v,
            dout,
        )
        floor = bf16_floor(kw["p_mode"])
        try:
            got = grads_of(
                lambda a, b, c, kw=kw: mxfp8_attention(a, b, c, scale=scale, hb=hb, **kw),
                q,
                k,
                v,
                dout,
            )
        except Exception as err:  # noqa: BLE001
            grads[name] = {"error": f"{type(err).__name__}: {str(err).splitlines()[0]}"}
            continue
        kernels[name] = got
        grads[name] = {
            lbl: {**distance(got[i], truth[i]), "ratio": floor_ratio(got[i], truth[i], floor[i])}
            for i, lbl in enumerate(LABELS)
        }
    if len(kernels) >= 2:
        a, b = kernels["mxfp8 exact-P / bwd fa4"], kernels["mxfp8 exact-P / bwd triton"]
        grads["fa4_vs_triton_exact_P"] = {
            lbl: {**distance(b[i], a[i]), "equal": bool(torch.equal(a[i], b[i]))}
            for i, lbl in enumerate(LABELS)
        }
    training: dict[str, Any] = {}
    task = "line"
    truth_run = train(
        copy.deepcopy(model), lambda a, b, c: fp32_reference(a, b, c, scale), prob[task], cfg, task
    )
    for name, kw in configs.items():
        try:
            r = train(
                copy.deepcopy(model),
                lambda a, b, c, kw=kw: mxfp8_attention(a, b, c, scale=scale, hb=hb, **kw),
                prob[task],
                cfg,
                task,
            )
        except Exception as err:  # noqa: BLE001
            training[name] = {"error": f"{type(err).__name__}: {str(err).splitlines()[0]}"}
            continue
        training[name] = {
            "final_loss": r["final_loss"],
            "eval_fit": r["eval_fit"],
            "ms_per_step": r["ms_per_step"],
            "traj_vs_truth": trajectory_distance(r["losses"], truth_run["losses"]),
        }
    return {"grads": grads, "training_line": training}


# ------------------------------------------------------------------- main


def fmt(d: dict[str, float]) -> str:
    return f"cos {d['cos']:.6f} rRMSE {d['rrmse']:.2e} maxabs {d['maxabs']:.2e}"


def _print_boundary(rep: dict[str, Any]) -> None:
    for shape_key in ("boundary_1024", "boundary_777"):
        sec = rep[shape_key]
        print(f"\n## boundary gradients, shape {sec['shape']} (floor ratio limit 2/3/3/3)")
        print(
            "| fwd/bwd | resolved | calls | out | dq | dk | dv | pass | dq vs fa4 "
            "| dq vs torch sdpa |"
        )
        print("|---|---|---|---|---|---|---|---|---|---|")
        for name, r in sec["pairs"].items():
            if "error" in r:
                print(f"| {name} | ERROR {r['error']} |")
                continue
            cells = " | ".join(
                f"{r['vs_truth'][lbl]['ratio']:.2f} (rRMSE {r['vs_truth'][lbl]['rrmse']:.1e})"
                for lbl in LABELS
            )
            print(
                f"| {name} | {r['resolved']} | {r['calls']} | {cells} | {r['pass']} | "
                f"{r['vs_fa4']['dq']['rrmse']:.1e} | {r['vs_torch_sdpa']['dq']['rrmse']:.1e} |"
            )


def _print_params(rep: dict[str, Any]) -> None:
    print("\n## parameter gradients at init")
    for task, rows in rep["params"].items():
        print(f"\n### {task}")
        print("| config | loss | all params vs truth | vs fa4/fa4 |")
        print("|---|---|---|---|")
        for name, r in rows.items():
            a = fmt(r["all_vs_truth"]) if "all_vs_truth" in r else "-"
            b = fmt(r["all_vs_fa4"]) if "all_vs_fa4" in r else "-"
            print(f"| {name} | {r['loss']:.6f} | {a} | {b} |")
    print("\n## determinism (bit-equal across two runs)")
    for name, r in rep["determinism"].items():
        print(f"- {name}: {r}")
    print(f"\n## cuda backend: {rep['cuda']}")


def _print_training(rep: dict[str, Any]) -> None:
    print("\n## training (600 steps, lr 2e-3)")
    for task, rows in rep["training"].items():
        print(f"\n### {task}")
        print(
            "| config | first | final | min | eval mse | eval r2 | slope | intercept "
            "| traj max rel vs truth | vs fa4 | pred vs truth rRMSE | ms/step |"
        )
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for name, r in rows.items():
            if "error" in r:
                print(f"| {name} | ERROR {r['error']} |")
                continue
            f0 = r["eval_fit"][0]
            print(
                f"| {name} | {r['first_loss']:.4f} | {r['final_loss']:.5f} | "
                f"{r['min_loss']:.5f} | "
                f"{f0['mse']:.5f} | {f0['r2']:.5f} | {f0['slope']:.4f} | {f0['intercept']:.4f} | "
                f"{r['traj_vs_truth']['max_rel']:.3f} | {r['traj_vs_fa4']['max_rel']:.3f} | "
                f"{r['pred_vs_truth']['rrmse']:.2e} | {r['ms_per_step']:.2f} |"
            )


def _print_mxfp8(rep: dict[str, Any]) -> None:
    print("\n## mxfp8 mode")
    for name, r in rep["mxfp8"]["grads"].items():
        if "error" in r:
            print(f"- {name}: {r['error']}")
            continue
        cells = []
        for lbl in LABELS:
            if lbl not in r:
                continue
            cell = f"{lbl} rRMSE {r[lbl]['rrmse']:.1e}"
            if "ratio" in r[lbl]:
                cell += f" ratio {r[lbl]['ratio']:.2f}"
            if "equal" in r[lbl]:
                cell += f" equal={r[lbl]['equal']}"
            cells.append(cell)
        print(f"- {name}: " + "; ".join(cells))
    for name, r in rep["mxfp8"]["training_line"].items():
        print(f"- train line {name}: {r}")


def print_summary(rep: dict[str, Any]) -> None:
    env = rep["env"]
    print(
        f"\n## env\ntorch {env['torch']} triton {env['triton']} flash_attn {env['flash_attn']} "
        f"sm{env['sm']} {env['device']} cuda_ext={env['cuda_ext']}"
    )
    print("```\n" + env["explain_bwd"] + "\n```")
    _print_boundary(rep)
    _print_params(rep)
    _print_training(rep)
    _print_mxfp8(rep)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--problem", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--skip", default="", help="comma-separated sections to skip")
    args = ap.parse_args()
    skip = set(filter(None, args.skip.split(",")))
    device = "cuda"
    cfg, model, prob_line = load_problem(args.problem, "line", device)
    _, _, prob_curve = load_problem(args.problem, "curve", device)
    prob = {"line": prob_line, "curve": prob_curve}
    if args.steps:
        from dataclasses import replace  # noqa: PLC0415

        cfg = replace(cfg, steps=args.steps)
    scale = 1.0 / math.sqrt(cfg.head_dim)
    spy = CallCounter()

    # identical operands for every backend: q, k, v of the initial model on the fixed
    # point set, dout from the fp32 truth's backward
    base = loss_and_grads(
        copy.deepcopy(model),
        lambda a, b, c: fp32_reference(a, b, c, scale),
        prob_line["x"],
        prob_line["y"],
    )
    q, k, v, dout = base["q"], base["k"], base["v"], base["dout"].to(torch.bfloat16)
    rep: dict[str, Any] = {"cfg": cfg.__dict__, "env": section_env(q, k, v)}
    print("env done", flush=True)
    rep["boundary_1024"] = section_boundary(q, k, v, dout, scale, spy)
    print("boundary 1024 done", flush=True)
    s777 = 777
    q7, k7, v7, d7 = (t[:, :s777].contiguous() for t in (q, k, v, dout))
    rep["boundary_777"] = section_boundary(q7, k7, v7, d7, scale, spy)
    print("boundary 777 done", flush=True)
    rep["params"] = section_params(model, prob, scale)
    print("params done", flush=True)
    rep["determinism"] = section_determinism(q, k, v, dout)
    rep["cuda"] = section_cuda(q, k, v)
    print("determinism + cuda done", flush=True)
    if "training" not in skip:
        rep["training"] = section_training(model, prob, cfg, scale)
        print("training done", flush=True)
    if "mxfp8" not in skip:
        rep["mxfp8"] = section_mxfp8(q, k, v, dout, scale, model, prob, cfg)
        print("mxfp8 done", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dense.json").write_text(json.dumps(rep, indent=1, default=str))
    print_summary(rep)


if __name__ == "__main__":
    main()
