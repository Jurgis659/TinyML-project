"""Modal entry points for the team proposal. Calling a remote entry point spends workspace credits."""

import argparse
import fnmatch
import hashlib
import json
import os
import re
from tempfile import TemporaryDirectory
from pathlib import Path

import modal


MODEL_ID = "Qwen/Qwen-Image"
REVISION = "75e0b4be04f60ec59a75f475837eced720f823b6"
MODEL_VOLUME = "tinyml-jurgis-qwen-image-weights"
RESULT_VOLUME = "tinyml-jurgis-proposal-results"
MODEL_ROOT = Path("/models/Qwen-Image")
MODEL_FILES = ("LICENSE", "README.md", "model_index.json", "scheduler/*", "text_encoder/*",
               "tokenizer/*", "transformer/*", "vae/*")
HERE = Path(__file__).resolve().parent


def cache_model():
    from huggingface_hub import HfApi, snapshot_download

    manifest_path = MODEL_ROOT / "verified-snapshot.json"
    model_volume = modal.Volume.from_name(MODEL_VOLUME)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        assert manifest["repo"] == MODEL_ID and manifest["revision"] == REVISION
        assert all((MODEL_ROOT / row["path"]).stat().st_size == row["bytes"] for row in manifest["files"])
        return manifest

    metadata = HfApi(token=False).model_info(MODEL_ID, revision=REVISION, files_metadata=True)
    assert metadata.sha == REVISION and not metadata.gated
    expected = [file for file in metadata.siblings if any(fnmatch.fnmatch(file.rfilename, p) for p in MODEL_FILES)]
    print(f"Downloading {len(expected)} files, {sum(f.size for f in expected):,} bytes", flush=True)
    snapshot_download(MODEL_ID, revision=REVISION, local_dir=MODEL_ROOT, allow_patterns=list(MODEL_FILES),
                      token=False, max_workers=8)
    rows = []
    for file in sorted(expected, key=lambda f: f.rfilename):
        path = MODEL_ROOT / file.rfilename
        assert path.stat().st_size == file.size, f"Wrong size: {file.rfilename}"
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if file.lfs:
            assert digest == file.lfs.sha256, f"Hash mismatch: {file.rfilename}"
        rows.append({"path": file.rfilename, "bytes": file.size, "sha256": digest})
    for index in MODEL_ROOT.glob("*/*.safetensors.index.json"):
        shards = set(json.loads(index.read_text())["weight_map"].values())
        assert shards and all((index.parent / shard).is_file() for shard in shards)
    assert json.loads((MODEL_ROOT / "model_index.json").read_text())["_class_name"] == "QwenImagePipeline"
    manifest = {"repo": MODEL_ID, "revision": REVISION, "bytes": sum(f["bytes"] for f in rows), "files": rows}
    temp = manifest_path.with_suffix(".tmp")
    temp.write_text(json.dumps(manifest, indent=2) + "\n")
    temp.replace(manifest_path)
    model_volume.commit()
    return manifest


RESULTS = Path("/results")
REPO = HERE.parent
REMOTE_REPO = Path("/repo")
TV_WHEEL = "https://download-r2.pytorch.org/whl/cu130/torchvision-0.29.0%2Bcu130-cp312-cp312-manylinux_2_28_x86_64.whl"
QWEN_PACKAGES = (
    "diffusers==0.43.0", "transformers==5.24.1", "accelerate==1.16.0", "peft==0.22.0",
    "safetensors==0.8.0", "huggingface-hub==2.5.0", "ftfy==6.3.1", f"torchvision @ {TV_WHEEL}",
)


def source_inputs():
    files = list((REPO / "src/nunchux/attnbwd").rglob("*.py"))
    for name in ("study_evaluation", "qwen_image", "qwen_study_inputs"):
        files.extend((HERE / name).glob("*.py"))
    for pattern in ("proposal_*.py", "check_proposal_*.py", "check_sage*.py"):
        files.extend(HERE.glob(pattern))
    files.extend([HERE / "qwen_study_inputs/target.png", HERE / "qwen_study_inputs/prompt.txt"])
    files.extend((REPO / "tests").glob("_pisa_gate.py"))
    files.extend(REPO / "examples/regression_fit" / f for f in ("common.py", "run_pisa_cuda.py"))
    files.append(HERE / "one_image/pisa_image.py")
    return sorted(set(file for file in files if file.exists() and not file.is_symlink()))


def experiment_image(scratch, qwen, cuda_single=False):
    from one_image.cuda_runtime import cuda_fa4_image

    image = cuda_fa4_image()
    if qwen:
        from one_image.cuda_runtime import TORCH_WHEEL

        image = image.uv_pip_install(f"torch @ {TORCH_WHEEL}", *QWEN_PACKAGES, extra_options="--only-binary=:all:")
    if cuda_single:
        inputs = ("kernels/include/nunchux_attnbwd/pisa_bwd.h", "kernels/tcgen05/pisa_bwd.cu",
                  "scripts/build_pisa_cuda.sh")
        for relative in inputs:
            image = image.add_local_file(REPO / relative, "/opt/native-pisa/" + relative, copy=True)
        image = image.run_commands(
            "cd /opt/native-pisa && LIBRARY_PATH=/usr/local/cuda/lib64/stubs bash scripts/build_pisa_cuda.sh"
            " /opt/native-pisa/libpisa.so"
        )
    # Agents can edit the worktree during a long CUDA build. Mount the exact bytes we hash.
    checksums = {}
    for path in source_inputs():
        relative = path.relative_to(REPO)
        frozen = scratch / relative
        frozen.parent.mkdir(parents=True, exist_ok=True)
        data = path.read_bytes()
        frozen.write_bytes(data)
        checksums[str(relative)] = hashlib.sha256(data).hexdigest()
        image = image.add_local_file(frozen, str(REMOTE_REPO / relative))
    launcher = scratch / "modal_proposal.py"
    launcher.write_bytes((HERE / launcher.name).read_bytes())
    return image.add_local_file(launcher, "/root/modal_proposal.py"), checksums


def run_experiment(run_id, entry, argv, checksums):
    import importlib.metadata
    import platform
    import subprocess
    import sys
    import time

    result = RESULTS / run_id
    result.mkdir(exist_ok=False)
    volume = modal.Volume.from_name(RESULT_VOLUME)
    for relative, expected in checksums.items():
        assert hashlib.sha256((REMOTE_REPO / relative).read_bytes()).hexdigest() == expected
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], text=True,
    ).strip().splitlines()
    assert len(devices) == 1 and "B200" in devices[0]
    env = {**os.environ, "PYTHONPATH": "/repo:/repo/src:/repo/benchmarks:/repo/tests", "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "PYTHONUNBUFFERED": "1"}
    if "pisa-single" in argv:
        env["NUNCHUX_ATTNBWD_PISA_CUDA_LIB"] = "/opt/native-pisa/libpisa.so"
    if entry.startswith("benchmarks/study_evaluation/"):
        command = [sys.executable, "-m", entry.removesuffix(".py").replace("/", "."), *argv]
    else:
        command = [sys.executable, str(REMOTE_REPO / entry), *argv]
    versions = {}
    for dist in ("torch", "triton", "flash-attn-4", "diffusers", "transformers", "peft", "torchvision"):
        try:
            versions[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            pass
    receipt = {"entry": entry, "args": argv, "run_id": run_id, "source_sha256": checksums,
               "gpu": devices, "python": platform.python_version(), "packages": versions,
               "started_unix": time.time(), "status": "running"}
    receipt_path = result / "execution.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    volume.commit()
    with (result / "stdout.log").open("w", buffering=1) as log, subprocess.Popen(
        command, cwd=REMOTE_REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    ) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        exit_code = process.wait()
    receipt.update(status="completed" if exit_code == 0 else "failed", exit_code=exit_code, finished_unix=time.time())
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    volume.commit()
    if exit_code:
        raise RuntimeError(f"{entry} failed with exit {exit_code}. See {RESULT_VOLUME}/{run_id}/stdout.log")
    return receipt


def retrieve(run_id, destination, include_weights):
    from modal.volume import FileEntryType

    volume = modal.Volume.from_name(RESULT_VOLUME, environment_name="main")
    destination.mkdir(parents=True, exist_ok=True)
    for entry in volume.iterdir(run_id, recursive=True):
        if entry.type != FileEntryType.FILE:
            continue
        path = Path(entry.path)
        if not include_weights and path.suffix.lower() in (".pt", ".pth", ".safetensors", ".bin"):
            continue
        relative = path.relative_to(run_id)
        assert ".." not in relative.parts
        dest = destination / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        staged = dest.with_name(dest.name + ".part")
        with staged.open("wb") as f:
            for chunk in volume.read_file(str(path)):
                f.write(chunk)
        assert staged.stat().st_size == entry.size
        staged.replace(dest)


def gpu_task(args):
    import modal_proposal as remote

    entry = Path(args.entry)
    if entry.is_absolute() or ".." in entry.parts or entry not in {p.relative_to(REPO) for p in source_inputs()}:
        raise ValueError(f"Entry is not one of the approved project sources: {entry}")
    if not 60 <= args.timeout_seconds <= 7200:
        raise ValueError("GPU runtime timeout must be between 60 and 7,200 seconds")
    argv = args.args[1:] if args.args[:1] == ["--"] else args.args
    qwen = entry.parts[:2] == ("benchmarks", "qwen_image") or args.qwen_dependencies
    with TemporaryDirectory(prefix="tinyml-proposal-inputs-") as scratch:
        image, hashes = experiment_image(Path(scratch), qwen, "pisa-single" in argv)
        volumes = {str(RESULTS): modal.Volume.from_name(RESULT_VOLUME, create_if_missing=True)}
        if qwen:
            volumes["/models"] = modal.Volume.from_name(MODEL_VOLUME).with_mount_options(read_only=True)
        app = modal.App("tinyml-proposal-experiments")
        fn = app.function(image=image, gpu="B200", cpu=16, memory=131072 if qwen else 32768,
                          volumes=volumes, timeout=args.timeout_seconds, startup_timeout=300, max_containers=1,
                          scaledown_window=5, retries=0, include_source=False)(remote.run_experiment)
        print(f"Evidence: {RESULT_VOLUME}/{args.run_id}", flush=True)
        with modal.enable_output(), app.run(environment_name="main"):
            receipt = fn.remote(args.run_id, str(entry), argv, hashes)
    print(json.dumps({k: receipt[k] for k in ("run_id", "status", "exit_code", "gpu")}))
    if args.local_results:
        retrieve(args.run_id, args.local_results, False)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    cache = sub.add_parser("cache-model", help="Download and verify the public pinned weights on CPU")
    cache.add_argument("--receipt", type=Path, required=True)
    experiment = sub.add_parser("experiment", help="Run a study script on one B200")
    experiment.add_argument("--entry", required=True)
    experiment.add_argument("--run-id", required=True)
    experiment.add_argument("--timeout-seconds", type=int, default=900)
    experiment.add_argument("--qwen-dependencies", action="store_true")
    experiment.add_argument("--local-results", type=Path)
    experiment.add_argument("args", nargs=argparse.REMAINDER, help="Separate script arguments using --")
    recover = sub.add_parser("retrieve", help="Download files from a committed results directory")
    recover.add_argument("--run-id", required=True)
    recover.add_argument("--output", type=Path, required=True)
    recover.add_argument("--include-weights", action="store_true", help="Include checkpoints and activation tensors")
    args = parser.parse_args()
    if args.action != "cache-model" and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", args.run_id):
        parser.error("Use a simple new run ID (letters, digits, period, underscore, hyphen)")

    if not os.environ.get("MODAL_PROFILE"):
        parser.error("Set MODAL_PROFILE to the workspace to bill")
    import modal_proposal as remote
    if args.action == "experiment":
        gpu_task(args)
    elif args.action == "retrieve":
        retrieve(args.run_id, args.output, args.include_weights)
    elif args.action == "cache-model":
        image = (modal.Image.debian_slim(python_version="3.12")
                 .uv_pip_install("huggingface-hub==2.5.0", "hf-xet==1.8.0")
                 .add_local_file(HERE / "modal_proposal.py", "/root/modal_proposal.py"))
        app = modal.App("tinyml-qwen-model-cache")
        task = app.function(image=image, cpu=8, memory=32768, timeout=1800, startup_timeout=240,
                            scaledown_window=5, max_containers=1, retries=0, include_source=False,
                            volumes={"/models": modal.Volume.from_name(MODEL_VOLUME, create_if_missing=True)})(
            remote.cache_model
        )
        with modal.enable_output(), app.run(environment_name="main"):
            receipt = task.remote()
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(receipt, indent=2) + "\n")
        print(f"Verified {len(receipt['files'])} files, {receipt['bytes']:,} bytes, at {REVISION}")


if __name__ == "__main__":
    main()
