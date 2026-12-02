"""Build the offline explorer from measured B200 artifacts and matched Qwen checkpoints."""

import argparse
import base64
import io
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from benchmarks.qwen_image import summarize as qwen  # noqa: E402
from benchmarks.study_evaluation import summarize as sweep  # noqa: E402


def photo(path):
    with Image.open(path) as opened:
        image = opened.convert("RGB")
        image.thumbnail((360, 360), Image.Resampling.LANCZOS)
        output = io.BytesIO()
        image.save(output, "JPEG", quality=87, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode("ascii")


def preflight():
    source = json.loads((ROOT / "docs/evidence/vc-training-preflight-b200.json").read_text())
    assert source["pass"] and source["gpu"] == "NVIDIA B200"
    rows = []
    for case in source["cases"]:
        _, q, k, h, d = case["B_NQ_NK_H_D"]
        rows.append(
            {
                "method": "VC prototype",
                "case": f"Preflight · {case['case']}",
                "seq": f"{q} Q / {k} K",
                "heads": h,
                "width": d,
                "keep": 1,
                "notes": "Preflight against the VC surrogate. Dense-reference errors were not collected for this check.",
                "tensors": [
                    {
                        "name": key,
                        "error": v["against_fp64_surrogate"]["rrmse"],
                        "floor": v["bf16_reference_against_fp64"]["rrmse"],
                        "dense": None,
                        "cosine": v["against_fp64_surrogate"]["cosine"],
                        "repeat": v["repeat_bitwise_identical"],
                    }
                    for key, v in case["metrics"].items()
                ],
            }
        )
    return rows


def checked_rows(roots):
    numeric = sweep.read_rows(roots, "numerics", "NVIDIA B200")
    timed = sweep.read_rows(roots, "timing", "NVIDIA B200")
    fitted = sweep.read_rows(roots, "toy", "NVIDIA B200")
    # Reuse the report's duplicate-configuration, common-settings and matched-initialization checks.
    sweep.numeric_table(numeric)
    sweep.timing_table(timed)
    toy_summary = sweep.toy_table(fitted)
    checks = preflight()
    for r in numeric:
        _, n, h, d = r["shape_bshd"]
        src = r["input_source"]
        scenario = src.get("case", "captured")
        note = "Fixed-method FP64 surrogate and dense FP64 attention use the same input and upstream gradient."
        if scenario == "captured":
            m = src["metadata"]
            note += f" Captured from {m['model']} at block {m['layer']}, before optimizer update {m['step'] + 1}, using {sweep.METHOD_NAMES[m['method']]}."
        checks.append(
            {
                "method": sweep.METHOD_NAMES[r["method"]],
                "case": scenario,
                "seq": str(n),
                "heads": h,
                "width": d,
                "keep": r["keep_fraction"],
                "notes": note,
                "tensors": [
                    {
                        "name": key,
                        "error": v["kernel_vs_surrogate_fp64"]["rrmse"],
                        "floor": v["plain_bf16_vs_surrogate_fp64"]["rrmse"],
                        "dense": v["kernel_vs_dense_fp64"]["rrmse"],
                        "cosine": v["kernel_vs_surrogate_fp64"]["cosine"],
                        "repeat": v["two_automatic_runs_bitwise_equal"],
                    }
                    for key, v in r["comparisons"].items()
                ],
            }
        )
    timings = []
    for r in timed:
        for phase, t in r["timing"].items():
            timings.append(
                {
                    "method": sweep.METHOD_NAMES[r["method"]],
                    "seq": r["shape_bshd"][1],
                    "keep": r["keep_fraction"],
                    "heads": r["shape_bshd"][2],
                    "width": r["shape_bshd"][3],
                    "phase": phase,
                    "us": t["median_us"],
                    "mib": t["pytorch_peak_allocated_bytes"] / 2**20,
                    "reps": r["repetitions"],
                    "warm": r["warmup"],
                }
            )
    toys = []
    for r, summary in zip(fitted, toy_summary, strict=True):
        toys.append(
            {
                "method": summary["method"],
                "task": r["formula"],
                "held": summary["held_out_R2"],
                "step": summary["mean_ms_per_step"],
                "steps": r["steps"],
                "xs": r["x_eval"],
                "target": r["target_eval"],
                "fitted": r["pred_eval"],
            }
        )
    return checks, timings, toys


def component_measures():
    path = ROOT / "benchmarks/results/proposal-study/vc-ablation/metrics.json"
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text())
    assert raw["device"] == "cpu" and raw["accumulation"] == "float64"
    return {
        case: {
            name: {
                tensor: {k: scores[k] for k in ("rrmse", "cosine", "max_abs")}
                for tensor, scores in measures.items()
            }
            for name, measures in entry["vs_dense_fp64"].items()
        }
        for case, entry in raw["cases"].items()
    }


def forward_fixture():
    import torch

    from nunchux.attnbwd.backends.vc_reference import vc_attention_reference

    generator = torch.Generator().manual_seed(22026)
    queries, keys, values = [
        torch.randn(1, count, 1, 64, generator=generator).to(torch.bfloat16)
        for count in (3, 256, 256)
    ]
    scales = (1, 4)
    expected = {
        str(scale): vc_attention_reference(
            queries.double() * scale, keys.double(), values.double()
        )[0, :, 0, :].tolist()
        for scale in scales
    }

    def pack(tensor):
        return base64.b64encode(tensor.view(torch.uint16).numpy().astype("<u2").tobytes()).decode(
            "ascii"
        )

    upstream = torch.randn(1, 1, 1, 64, generator=generator).to(torch.bfloat16)
    adjoints = {}
    for scale in scales:
        adjoints[str(scale)] = []
        for row in range(queries.shape[1]):
            inputs = [
                (scale * queries[:, row : row + 1].double()).requires_grad_(),
                keys.double().requires_grad_(),
                values.double().requires_grad_(),
            ]
            value = vc_attention_reference(*inputs)
            grads = torch.autograd.grad(value, inputs, upstream.double())
            adjoints[str(scale)].append(
                {
                    label: base64.b64encode(grad.detach().numpy().astype("<f4").tobytes()).decode(
                        "ascii"
                    )
                    for label, grad in zip(("dQ", "dK", "dV"), grads, strict=True)
                }
            )
    return {
        "q": pack(queries),
        "k": pack(keys),
        "v": pack(values),
        "upstream": pack(upstream),
        "rows": 256,
        "width": 64,
        "tile": 128,
        "expected": expected,
        "adjoints": adjoints,
        "seed": 22026,
    }


def qwen_results(paths):
    if not paths:
        return {}, {}
    matched = qwen.load(paths)
    samples, training = {}, {}
    for name, (folder, result, rows) in matched.items():
        label = qwen.METHODS[name]
        samples[label] = [
            {
                "step": v["step"],
                "psnr": v["psnr_db"],
                "photo": photo(folder / f"sample-{v['step']:05}.png"),
            }
            for v in result["samples"]
        ]
        bins = []
        for start in range(0, len(rows), 20):
            batch = rows[start : start + 20]
            bins.append(
                {
                    "step": batch[-1]["step"],
                    "seconds": batch[-1]["elapsed_training_seconds"],
                    "mean_loss": sum(r["loss"] for r in batch) / len(batch),
                }
            )
        training[label] = {
            "bins": bins,
            "last20": result["average_last_20_loss"],
            "seconds": result["training_seconds"],
            "peak": result["peak_cuda_bytes"] / 2**30,
        }
    return samples, training


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data",
        type=Path,
        action="append",
        help="An audited study JSON directory; repeat as needed",
    )
    p.add_argument(
        "--qwen-runs",
        type=Path,
        nargs=4,
        help="Four completed paired run directories with all PNGs and losses",
    )
    p.add_argument("--output", type=Path, default=Path(__file__).with_name("index.html"))
    args = p.parse_args()
    roots = args.data or [ROOT / "benchmarks/results/proposal-study"]
    checks, timings, toys = checked_rows(roots)
    sites = {}
    for path in sorted((ROOT / "benchmarks/one_image/scaling-runs").glob("*/measurements.json")):
        cfg = json.loads(path.read_text())
        assert cfg["single_host"] and cfg["hardware"] == "NVIDIA B200"
        sites[path.parent.name] = [
            {k: r.get(k) for k in ("backend", "gpu_count", "milliseconds_per_step", "speedup")}
            for r in cfg["rows"]
        ]
    published_runs = [ROOT / "benchmarks/results/proposal-study/qwen" / m for m in qwen.METHODS]
    qwen_paths = args.qwen_runs or (
        published_runs if all((p / "results.json").is_file() for p in published_runs) else None
    )
    samples, training = qwen_results(qwen_paths)
    payload = {
        "checks": checks,
        "components": component_measures(),
        "fixture": forward_fixture(),
        "timings": timings,
        "toys": toys,
        "scaling": sites,
        "target": photo(ROOT / "benchmarks/qwen_study_inputs/target.png"),
        "prompt": (ROOT / "benchmarks/qwen_study_inputs/prompt.txt").read_text().strip(),
        "samples": samples,
        "training": training,
    }
    template = Path(__file__).with_name("template.html").read_text()
    assert template.count("__EVIDENCE__") == template.count("__FORWARD_CODE__") == 1
    template = template.replace(
        "__FORWARD_CODE__", Path(__file__).with_name("forward.js").read_text()
    )
    result = template.replace(
        "__EVIDENCE__",
        json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c"),
    )
    args.output.write_text(result)
    print(
        f"Built {args.output} with {len(checks)} numerical configurations, {len(timings)} timing records, "
        f"{len(toys)} fitted functions and {len(payload['samples'])} Qwen methods."
    )


if __name__ == "__main__":
    main()
