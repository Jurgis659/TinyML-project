"""Run the matched rank sweep on one Modal B200 host and retain each result locally and remotely."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import modal

APP_NAME = "tinyml-jurgis-b200-scaling"
VOLUME_NAME = "tinyml-jurgis-b200-scaling-results"
MAX_RUNTIME = 1800
HERE = Path(__file__).resolve().parent
PISA_SHA256 = "95cd6c4c8ccaf8fa20a3e672a1f0dc2cc86021b079b35c742ca7dea8ac50b872"

PISA_COMMIT = "613e89a0423065335070ddf2260136567f2556e3"
PISA_INPUTS = (
    "LICENSE",
    "kernels/include/nunchux_attnbwd/pisa_bwd.h",
    "kernels/tcgen05/pisa_bwd.cu",
    "scripts/build_pisa_cuda.sh",
    "src/nunchux/attnbwd/__init__.py",
    "src/nunchux/attnbwd/_ext.py",
    "src/nunchux/attnbwd/_version.py",
    "src/nunchux/attnbwd/api.py",
    "src/nunchux/attnbwd/registry.py",
    "src/nunchux/attnbwd/select.py",
    "src/nunchux/attnbwd/spec.py",
    "src/nunchux/attnbwd/utils.py",
    "src/nunchux/attnbwd/backends/__init__.py",
    "src/nunchux/attnbwd/backends/_pisa_reference.py",
    "src/nunchux/attnbwd/backends/base.py",
    "src/nunchux/attnbwd/backends/pisa_cuda.py",
    "tests/_pisa_gate.py",
)


def prepare_pisa_archive(existing, scratch):
    if existing:
        assert hashlib.sha256(existing.read_bytes()).hexdigest() == PISA_SHA256, (
            "Unexpected PiSA archive"
        )
        return existing
    repo = HERE.parents[1]
    paths = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", PISA_COMMIT, "--", *PISA_INPUTS],
        cwd=repo,
        text=True,
    ).splitlines()
    assert set(paths) == set(PISA_INPUTS), "Pinned commit lacks a required file"
    archive = Path(scratch) / "pisa-613e89a.tar.gz"
    subprocess.run(
        [
            "git",
            "archive",
            "--format=tar.gz",
            "--prefix=pisa-613e89a/",
            f"--output={archive}",
            PISA_COMMIT,
            "--",
            *PISA_INPUTS,
        ],
        cwd=repo,
        check=True,
    )
    return archive


def benchmark_image(pisa_archive):
    from cuda_runtime import cuda_fa4_image

    image = cuda_fa4_image()
    if pisa_archive:
        image = image.add_local_file(
            pisa_archive,
            "/tmp/pisa-613e89a.tar.gz",  # noqa: S108
            copy=True,
        ).run_commands(
            "mkdir -p /opt/team && tar -xzf /tmp/pisa-613e89a.tar.gz --strip-components=1 -C /opt/team"
            " && cd /opt/team && LIBRARY_PATH=/usr/local/cuda/lib64/stubs bash scripts/build_pisa_cuda.sh"
        )
    names = ["fit.py", "scaling.py", "target.png"]
    if pisa_archive:
        names.append("pisa_image.py")
    for name in names:
        image = image.add_local_file(HERE / name, f"/opt/one_image/{name}")
    return image.add_local_file(HERE / "modal_scaling.py", "/root/modal_scaling.py")


def measure(run_id, allocated, methods, workers, steps):
    out = Path("/evidence") / run_id
    out.mkdir(exist_ok=False)
    volume = modal.Volume.from_name(VOLUME_NAME)
    env = {**os.environ, "PYTHONPATH": "/opt/team/src:/opt/team/tests"}
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"], text=True
    ).splitlines()
    assert len(devices) == allocated and all("B200" in device for device in devices)
    (out / "devices.json").write_text(json.dumps(devices, indent=2))
    volume.commit()

    def checked_command(command, label):
        log_path = out / f"{label}.log"
        with log_path.open("w") as log:
            proc = subprocess.run(
                command, cwd="/opt/one_image", env=env, stdout=log, stderr=subprocess.STDOUT
            )
        volume.commit()
        if proc.returncode:
            raise RuntimeError(f"{label} exited {proc.returncode}: {log_path.read_text()[-4500:]}")

    if "pisa-single" in methods:
        checked_command([sys.executable, "pisa_image.py"], "gradient-check")
    for workers_count in workers:
        for method in methods:
            label = f"{method}-{workers_count}"
            result_path = out / f"{label}.json"
            checked_command(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nnodes=1",
                    f"--nproc-per-node={workers_count}",
                    "scaling.py",
                    "--backend",
                    method,
                    "--steps",
                    str(steps),
                    "--output",
                    str(result_path),
                ],
                label,
            )
            result = json.loads(result_path.read_text())
            yield {"run_id": run_id, "label": label, "devices": devices, "result": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allocated", type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument(
        "--workers", type=int, nargs="+", choices=(1, 2, 4, 8), default=[1, 2, 4, 8]
    )
    parser.add_argument("--methods", nargs="+", choices=("fa4", "pisa-single"), default=["fa4"])
    parser.add_argument("--pisa-archive", type=Path)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--timeout-seconds", type=int, default=MAX_RUNTIME)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--environment", default="main")
    args = parser.parse_args()
    assert 1 <= args.steps <= 1000 and max(args.workers) <= args.allocated
    assert len(set(args.workers)) == len(args.workers) and len(set(args.methods)) == len(
        args.methods
    )
    assert not args.pisa_archive or "pisa-single" in args.methods, (
        "PiSA archive requires PiSA mode"
    )
    assert 60 <= args.timeout_seconds <= MAX_RUNTIME
    args.output.mkdir(parents=True, exist_ok=False)
    run_id = uuid4().hex
    (args.output / "run.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "volume": VOLUME_NAME,
                "allocated": args.allocated,
                "workers": args.workers,
                "methods": args.methods,
                "steps": args.steps,
            },
            indent=2,
        )
        + "\n"
    )
    # Import the stable name so Modal loads this explicitly mounted module by name on the remote 3.12 interpreter.
    import modal_scaling as remote_module

    with TemporaryDirectory(prefix="tinyml-modal-inputs-") as scratch:
        archive = (
            prepare_pisa_archive(args.pisa_archive, scratch)
            if "pisa-single" in args.methods
            else None
        )
        run_remote(args, run_id, remote_module, archive)


def run_remote(args, run_id, remote_module, archive):
    app = modal.App(APP_NAME)
    fn = app.function(
        image=benchmark_image(archive),
        gpu=f"B200:{args.allocated}",
        cpu=(16, 16),
        memory=(65536, 65536),
        volumes={"/evidence": modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)},
        timeout=args.timeout_seconds,
        startup_timeout=600,
        max_containers=1,
        scaledown_window=30,
        include_source=False,
    )(remote_module.measure)
    print(f"Run {run_id}; recover cloud results from {VOLUME_NAME}/{run_id}", flush=True)
    with modal.enable_output(), app.run(environment_name=args.environment):
        for packet in fn.remote_gen(
            run_id, args.allocated, args.methods, args.workers, args.steps
        ):
            file = args.output / (packet["label"] + ".json")
            file.write_text(json.dumps(packet, indent=2, allow_nan=False) + "\n")
            print(
                f"{packet['label']} {packet['result']['milliseconds_per_step']:.3f} ms/step",
                flush=True,
            )


if __name__ == "__main__":
    main()
