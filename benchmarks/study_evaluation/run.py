"""Evaluate the proposal's attention implementations on matched inputs."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import torch

from .evaluate import densities, measurement_cases, numerical_result, timing_result
from .methods import METHODS, PROPOSAL_METHODS, SAGE, SPARSE
from .toys import TASK_NAMES, fit


def store(path, data):
    payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
    # Modal Volumes implement exclusive create and rename, but do not support hard links.
    lock = path.with_suffix(".lock")
    with lock.open("x"):
        try:
            if path.exists():
                raise FileExistsError(path)
            with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
                f.write(payload)
                tmp = Path(f.name)
            try:
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
        finally:
            lock.unlink()
    print(f"saved {path.name}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("numerics", "timing", "toy"))
    p.add_argument("--methods", nargs="+", choices=METHODS, default=None)
    p.add_argument(
        "--cases",
        nargs="+",
        choices=("random", "peaked", "captured"),
        default=["random", "peaked"],
    )
    p.add_argument("--fixture", type=Path)
    p.add_argument("--lengths", type=int, nargs="+", default=[512, 1024])
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--densities", type=float, nargs="+", default=[0.25, 0.5])
    p.add_argument("--toy-density", type=float, default=0.25)
    p.add_argument("--toy-length", type=int, default=512)
    p.add_argument("--tasks", nargs="+", choices=tuple(TASK_NAMES), default=list(TASK_NAMES))
    p.add_argument("--seed", type=int, default=22026)
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=15)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    assert args.warmup >= 0 and args.repeats > 0 and args.steps > 0 and args.heads > 0
    assert all(length > 0 for length in args.lengths) and args.toy_length > 0
    assert all(0 < d <= 1 for d in [*args.densities, args.toy_density])
    methods = args.methods or [*(["fp32"] if args.mode == "toy" else []), *PROPOSAL_METHODS]
    assert len(set(methods)) == len(methods)
    assert args.mode == "toy" or "fp32" not in methods, "FP32 reference is a toy training control"
    device = torch.device(args.device)
    if device.type == "cpu":
        assert set(methods) <= {"bf16-control", "fp32"} and args.mode != "timing"
        torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    meta = {
        "torch": str(torch.__version__),
        "cuda_build": torch.version.cuda,
        "seed": args.seed,
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "device": args.device,
        "mode": args.mode,
    }

    def save(method, density, label, result):
        record = {
            **meta,
            "method": method,
            "keep_fraction": density,
            "method_label": "SageBwd independent reconstruction" if method == SAGE else method,
            **result,
        }
        store(args.output / f"{args.mode}_{method}_{label}_keep{density:g}.json", record)

    if args.mode == "numerics":
        for case, length, inputs, source in measurement_cases(args, device):
            for method in methods:
                for d in densities(method, args.densities):
                    result = numerical_result(method, d, inputs)
                    save(method, d, f"{case}_s{length}", {**result, "input_source": source})
    elif args.mode == "timing":
        for length in args.lengths:
            for method in methods:
                for d in densities(method, args.densities):
                    save(method, d, f"s{length}", timing_result(method, d, length, args, device))
    else:
        for method in methods:
            d = args.toy_density if method in SPARSE else 1.0
            for task in args.tasks:
                save(method, d, task, fit(method, task, d, args, device))


if __name__ == "__main__":
    main()
