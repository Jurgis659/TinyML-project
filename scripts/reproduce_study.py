"""Rebuild the published figures on CPU or repeat the full proposal study on a local NVIDIA B200."""

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks/one_image"))
from cuda_runtime import FA4_OVERRIDES, FA4_PACKAGES, QWEN_PACKAGES, TORCH_WHEEL  # noqa: E402

PROPOSAL = ("vc", "fa2", "sparse-fa4", "pisa-fa4")
MEETING = ("dense-fa4", "pisa-single", "sagebwd-study")
PLOT_PACKAGES = ("matplotlib==3.11.2", "numpy==2.5.3", "pillow==13.0.0")
PHASE_COUNTS = {"synthetic": 24, "captured": 6, "timing": 50, "toy": 32}


def figures(python, results, output, kernels_only, dry_run, run):
    study = results / "proposal-study"
    for phase, expected in PHASE_COUNTS.items():
        inputs = study / phase / "raw"
        if not dry_run:
            actual = len(list(inputs.glob("*.json")))
            if actual != expected:
                raise ValueError(
                    f"{inputs}: expected {expected} measurement files, found {actual}"
                )
        run(
            [
                *python,
                "-m",
                "benchmarks.study_evaluation.summarize",
                inputs,
                "--hardware",
                "NVIDIA B200",
                "--output",
                output / phase,
            ]
        )
    if not kernels_only:
        qwen = study / "qwen"
        run(
            [
                *python,
                "benchmarks/qwen_image/summarize.py",
                *(qwen / m for m in PROPOSAL),
                "--output",
                output / "qwen",
            ]
        )
        run(
            [
                *python,
                "docs/report/paired_noise.py",
                output / "qwen/loss-per-step.csv",
                "--output",
                output / "qwen/noise-strata.json",
            ]
        )


def full(args, out, run, env):
    if not args.dry_run:
        if sys.platform != "linux" or not shutil.which("nvcc") or not shutil.which("nvidia-smi"):
            raise SystemExit(
                "Full reproduction needs a Linux B200 host with the CUDA development toolkit."
            )
        gpu_names = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
        )
        if "B200" not in gpu_names:
            raise SystemExit(f"Expected a B200. Visible GPUs: {gpu_names.strip()}")
    venv = out / ".venv"
    python = venv / "bin/python"
    overrides = out / "fa4-overrides.txt"
    if not args.dry_run:
        overrides.write_text("\n".join(FA4_OVERRIDES) + "\n")
    run(["uv", "venv", "--python", "3.12", venv])
    run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            python,
            "--only-binary",
            ":all:",
            "--overrides",
            overrides,
            "--constraints",
            "benchmarks/qwen_image/linux-cu130-py312.txt",
            f"torch @ {TORCH_WHEEL}",
            *FA4_PACKAGES,
            *QWEN_PACKAGES,
            "hf-xet==1.8.0",
            *PLOT_PACKAGES[:2],
        ]
    )
    required_gpus = 8 if args.include_scaling else 1
    run(
        [
            python,
            "-c",
            f"import torch; assert torch.cuda.device_count() >= {required_gpus} and "
            f"all('B200' in torch.cuda.get_device_name(i) for i in range({required_gpus})); "
            "print(torch.__version__, torch.cuda.get_device_name(0))",
        ]
    )
    env["NUNCHUX_ATTNBWD_PISA_CUDA_LIB"] = str(out / "libpisa.so")
    run(["bash", "scripts/build_pisa_cuda.sh", env["NUNCHUX_ATTNBWD_PISA_CUDA_LIB"]])

    results = out / "results"
    study = results / "proposal-study"
    for script, filename in (
        ("proposal_vc_preflight.py", "vc-gpu-check.json"),
        ("check_proposal_baselines.py", "baseline-check.json"),
        ("check_sagebwd.py", "sagebwd-oracle-check.json"),
    ):
        extra = ["--device", "cuda"] if script == "check_sagebwd.py" else []
        run([python, f"benchmarks/{script}", *extra, "--output", out / filename])
    run(
        [
            python,
            "benchmarks/check_proposal_baselines.py",
            "--deterministic-fa2-only",
            "--output",
            out / "fa2-determinism.json",
        ]
    )
    sweep = [python, "-m", "benchmarks.study_evaluation.run"]
    run(
        [
            *sweep,
            "numerics",
            "--methods",
            *PROPOSAL,
            "--cases",
            "random",
            "peaked",
            "--lengths",
            "512",
            "1024",
            "--densities",
            "0.25",
            "0.5",
            "--output",
            study / "synthetic/raw",
        ]
    )
    run(
        [
            *sweep,
            "timing",
            "--methods",
            *PROPOSAL,
            *MEETING,
            "--warmup",
            "5",
            "--repeats",
            "30",
            "--lengths",
            "512",
            "1024",
            "2048",
            "4096",
            "8192",
            "--densities",
            "0.25",
            "0.5",
            "--output",
            study / "timing/raw",
        ]
    )
    run(
        [
            *sweep,
            "toy",
            "--methods",
            "fp32",
            *PROPOSAL,
            *MEETING,
            "--steps",
            "250",
            "--warmup",
            "3",
            "--output",
            study / "toy/raw",
        ]
    )

    model = args.model_dir.resolve()
    run([python, "benchmarks/qwen_image/snapshot.py", model])
    condition = out / "conditioning.pt"
    train = [
        python,
        "benchmarks/qwen_image/train.py",
        "--model",
        model,
        "--target",
        "benchmarks/qwen_study_inputs/target.png",
        "--prompt-file",
        "benchmarks/qwen_study_inputs/prompt.txt",
        "--conditioning-cache",
        condition,
    ]
    run([*train, "--method", "fa2", "--prepare-only", "--output", out / "conditioning"])
    qwen = study / "qwen"
    for method in ("fa2", "sparse-fa4", "pisa-fa4", "vc"):
        run(
            [
                *train,
                "--method",
                method,
                "--steps",
                "1000",
                "--checkpoints",
                "0",
                "1",
                "100",
                "250",
                "500",
                "750",
                "1000",
                "--sample-steps",
                "25",
                "--rank",
                "16",
                "--lr",
                "0.0001",
                "--seed",
                "22026",
                "--density",
                "0.25",
                "--output",
                qwen / method,
            ]
        )
    # The published captured-activation sweep uses layer 30 from the sparse-FA4 arm, before its first update.
    fixture = qwen / "sparse-fa4/qkv.pt"
    run(
        [
            *sweep,
            "numerics",
            "--methods",
            *PROPOSAL,
            "--cases",
            "captured",
            "--fixture",
            fixture,
            "--densities",
            "0.25",
            "0.5",
            "--output",
            study / "captured/raw",
        ]
    )
    run(
        [
            python,
            "benchmarks/proposal_vc_ablation.py",
            "--captured",
            fixture,
            "--output",
            study / "vc-ablation/metrics.json",
        ]
    )
    figures([python], results, out / "figures", False, args.dry_run, run)
    if args.include_scaling:
        qwen_scaling = results / "scaling" / "qwen"
        if not args.dry_run:
            qwen_scaling.mkdir(parents=True)
        run(
            [
                python,
                "-c",
                "import json,sys,torch; from pathlib import Path; "
                "Path(sys.argv[1]).write_text(json.dumps([torch.cuda.get_device_name(i) for i in range(8)]))",
                qwen_scaling / "hardware.json",
            ]
        )
        for workers in (1, 2, 4, 8):
            distributed = [
                python,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc-per-node={workers}",
            ]
            for method in ("fa4", "pisa-single"):
                run(
                    [
                        *distributed,
                        "benchmarks/one_image/scaling.py",
                        "--backend",
                        method,
                        "--steps",
                        "1000",
                        "--warmup",
                        "3",
                        "--output",
                        results / "scaling/coordinate" / f"{method}-{workers}.json",
                    ]
                )
            for method in ("fa2", "vc"):
                run(
                    [
                        *distributed,
                        "benchmarks/qwen_image/fsdp_scaling.py",
                        "--model",
                        model,
                        "--condition",
                        condition,
                        "--method",
                        method,
                        "--warmup",
                        "5",
                        "--steps",
                        "15",
                        "--output",
                        qwen_scaling / f"{method}-{workers}.json",
                    ]
                )
        run(
            [
                python,
                "benchmarks/qwen_image/summarize_fsdp.py",
                qwen_scaling,
                qwen / "fa2/config.json",
                out / "figures/qwen-fsdp",
                "--ranks",
                "1",
                "2",
                "4",
                "8",
            ]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    plot = sub.add_parser(
        "figures", help="regenerate tables and figures from measured results, CPU only"
    )
    plot.add_argument("--results", type=Path, default=ROOT / "benchmarks/results")
    plot.add_argument(
        "--kernels-only",
        action="store_true",
        help="explicitly omit the Qwen loss and sample panels",
    )
    train = sub.add_parser(
        "full", help="install study pins in an isolated venv and run all single-GPU experiments"
    )
    train.add_argument(
        "--include-scaling",
        action="store_true",
        help="also run both fixed-work studies on an eight-B200 node",
    )
    train.add_argument(
        "--model-dir",
        type=Path,
        default=ROOT / "build/pretrained/Qwen-Image",
        help="persist and reuse the pinned public snapshot here",
    )
    for p in (plot, train):
        p.add_argument(
            "--output",
            type=Path,
            help="fresh directory, defaults to a timestamped folder under build",
        )
        p.add_argument(
            "--dry-run",
            action="store_true",
            help="print the plan without writing, installing or running",
        )
    args = parser.parse_args()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    out = (args.output or ROOT / f"build/{args.mode}-{stamp}").resolve()
    if not args.dry_run:
        if not shutil.which("uv"):
            raise SystemExit("Install uv first. See the prerequisites in README.md.")
        out.mkdir(parents=True, exist_ok=False)
    env = {
        **os.environ,
        "MPLBACKEND": "Agg",
        "PYTHONUNBUFFERED": "1",
        "PYTHONPATH": os.pathsep.join(str(ROOT / p) for p in (".", "src", "benchmarks", "tests")),
    }

    def run(command):
        strings = [str(arg) for arg in command]
        print("+ " + shlex.join(strings), flush=True)
        if not args.dry_run:
            subprocess.run(strings, cwd=ROOT, env=env, check=True)

    if args.mode == "figures":
        python = ["uv", "run", "--isolated", "--no-project", "--python", "3.12"]
        for package in PLOT_PACKAGES:
            python.extend(["--with", package])
        figures(
            [*python, "python"], args.results.resolve(), out, args.kernels_only, args.dry_run, run
        )
    else:
        full(args, out, run, env)
    print(f"{'Planned' if args.dry_run else 'Completed'} {args.mode} output: {out}")


if __name__ == "__main__":
    main()
