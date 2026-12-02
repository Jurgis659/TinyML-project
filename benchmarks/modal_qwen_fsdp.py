"""Run a bounded single-node throughput experiment on the already cached pretrained Qwen-Image model."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import modal
from modal_proposal import (
    MODEL_ROOT,
    MODEL_VOLUME,
    REMOTE_REPO,
    RESULT_VOLUME,
    RESULTS,
    experiment_image,
    retrieve,
)


def run_sweep(
    run_id, ranks, methods, warmup, steps, allocated, conditioning_path, timeout_seconds
):
    out = RESULTS / run_id
    out.mkdir(exist_ok=False)
    volume = modal.Volume.from_name(RESULT_VOLUME)
    gpu_names = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True
    ).splitlines()
    assert len(gpu_names) == allocated and all("B200" in name for name in gpu_names)
    assert (MODEL_ROOT / "verified-snapshot.json").is_file() and Path(conditioning_path).is_file()
    (out / "hardware.json").write_text(json.dumps(gpu_names, indent=2))
    volume.commit()
    env = {
        **os.environ,
        "PYTHONPATH": "/repo:/repo/src:/repo/benchmarks:/repo/tests",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONUNBUFFERED": "1",
    }
    for count in ranks:
        for method in methods:
            label = f"{method}-{count}"
            result = out / (label + ".json")
            cmd = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nnodes=1",
                f"--nproc-per-node={count}",
                "benchmarks/qwen_image/fsdp_scaling.py",
                "--method",
                method,
                "--model",
                str(MODEL_ROOT),
                "--condition",
                conditioning_path,
                "--warmup",
                str(warmup),
                "--steps",
                str(steps),
                "--output",
                str(result),
            ]
            print(f"Starting {label} on {allocated}-GPU host", flush=True)
            with (out / (label + ".log")).open("x") as log:
                process = subprocess.run(
                    cmd,
                    cwd=REMOTE_REPO,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=timeout_seconds,
                )
            volume.commit()
            if process.returncode:
                raise RuntimeError(
                    f"{label} exited {process.returncode}. See {RESULT_VOLUME}/{run_id}/{label}.log"
                )
            measurement = json.loads(result.read_text())
            print(
                f"{label}: {measurement['milliseconds_per_step']:.2f} ms/global optimizer step",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allocated", type=int, choices=(1, 2, 4, 8), required=True)
    parser.add_argument("--ranks", type=int, nargs="+", choices=(1, 2, 4, 8), required=True)
    parser.add_argument("--methods", choices=("fa2", "vc"), nargs="+", default=["fa2", "vc"])
    parser.add_argument("--conditioning", default="/results/qwen-prepare-01/conditioning.pt")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--timeout-seconds", type=int, default=1200)
    args = parser.parse_args()
    assert os.environ.get("MODAL_PROFILE"), "Select the workspace to bill explicitly"
    assert (
        args.run_id
        and all(c.isalnum() or c in "-_." for c in args.run_id)
        and args.run_id not in (".", "..")
    )
    assert max(args.ranks) <= args.allocated and len(set(args.ranks)) == len(args.ranks)
    assert len(set(args.methods)) == len(args.methods) and 60 <= args.timeout_seconds <= 1800
    assert 0 < args.steps <= 30 and 0 < args.warmup <= 5
    assert (
        Path(args.conditioning).is_relative_to(RESULTS)
        and ".." not in Path(args.conditioning).parts
    )
    import modal_qwen_fsdp as remote

    with TemporaryDirectory(prefix="tinyml-qwen-fsdp-inputs-") as temp:
        image, _ = experiment_image(Path(temp), qwen=True)
        image = image.add_local_file(Path(__file__), "/root/modal_qwen_fsdp.py")
        app = modal.App("tinyml-pretrained-qwen-fsdp")
        function = app.function(
            image=image,
            gpu=f"B200:{args.allocated}",
            cpu=(16, 16),
            memory=(131072, 131072),
            max_containers=1,
            retries=0,
            timeout=args.timeout_seconds,
            startup_timeout=300,
            scaledown_window=5,
            volumes={
                str(RESULTS): modal.Volume.from_name(RESULT_VOLUME),
                "/models": modal.Volume.from_name(MODEL_VOLUME).with_mount_options(read_only=True),
            },
            include_source=False,
        )(remote.run_sweep)
        with modal.enable_output(), app.run(environment_name="main"):
            function.remote(
                args.run_id,
                args.ranks,
                args.methods,
                args.warmup,
                args.steps,
                args.allocated,
                args.conditioning,
                args.timeout_seconds,
            )
    retrieve(args.run_id, args.output, include_weights=False)


if __name__ == "__main__":
    main()
