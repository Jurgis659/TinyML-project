"""Audit and summarize one pretrained Qwen FSDP allocation."""

import argparse
import json
import math
from pathlib import Path

SAME_RUN = (
    "adapter_init_sha256",
    "clean_latent_sha256",
    "embedding_sha256",
    "seed",
    "text_tokens",
    "image_tokens",
    "model_revision",
    "base_parameters",
    "adapter_parameters",
    "lora_rank",
    "layers",
    "torch",
    "global_microbatches",
    "timed_steps",
    "warmup_optimizer_steps",
)
CORE_CONFIG = {
    "adapter_init_sha256": "init_sha256",
    "clean_latent_sha256": "clean_sha256",
    "embedding_sha256": "conditioning_sha256",
    "lora_rank": "lora_rank",
    "seed": "seed",
    "image_tokens": "image_tokens",
    "text_tokens": "text_tokens",
    "model_revision": "revision",
    "base_parameters": "base_parameters",
    "adapter_parameters": "trainable_parameters",
}


def summarize(raw, core_config, destination, counts, methods):
    devices = json.loads((raw / "hardware.json").read_text())
    assert len(devices) in (1, 2, 4, 8) and len(set(devices)) == 1 and "B200" in devices[0]
    assert max(counts) <= len(devices) and counts == sorted(set(counts))
    core = json.loads(core_config.read_text())
    rows, same = [], None
    for method in methods:
        reference = None
        for rank in counts:
            data = json.loads((raw / f"{method}-{rank}.json").read_text())
            assert (
                data["method"] == method
                and data["world_size"] == rank
                and "B200" in data["hardware"]
            )
            assert data["global_microbatches"] == data["samples_per_rank_per_step"] * rank == 8
            assert data["layers"] == 60 and data["lora_rank"] == 16
            assert all(data[k] == core[v] for k, v in CORE_CONFIG.items())
            fixed = {k: data[k] for k in SAME_RUN}
            if same is None:
                same = fixed
            assert fixed == same, (
                "Methods and ranks used different model inputs or workload settings"
            )
            elapsed = data["seconds_max_rank"]
            assert math.isfinite(elapsed) and elapsed > 0
            assert math.isclose(
                data["milliseconds_per_step"], elapsed * 1000 / data["timed_steps"]
            )
            assert math.isclose(data["examples_per_second"], 8 * data["timed_steps"] / elapsed)
            assert len(data["loss_curve"]) == data["warmup_optimizer_steps"] + data["timed_steps"]
            assert all(math.isfinite(x) and x >= 0 for x in data["loss_curve"])
            assert (
                data["base_parameters"]
                <= rank * data["local_sharded_base_parameters"]
                <= data["base_parameters"] + (rank - 1) * 61
            )
            if rank == 1:
                reference = data
            item = {
                "method": method,
                "workers": rank,
                "milliseconds_per_step": data["milliseconds_per_step"],
                "examples_per_second": data["examples_per_second"],
                "peak_cuda_bytes_max_rank": data["peak_cuda_bytes_max_rank"],
                "local_sharded_base_parameters": data["local_sharded_base_parameters"],
                "loss_curve": data["loss_curve"],
                "final_adapter_sha256": data["final_adapter_sha256"],
            }
            if reference is not None:
                item["same_host_speedup"] = reference["seconds_max_rank"] / elapsed
                item["max_absolute_loss_difference_from_one_rank"] = max(
                    abs(x - y)
                    for x, y in zip(reference["loss_curve"], data["loss_curve"], strict=True)
                )
            rows.append(item)
    destination.mkdir(parents=True, exist_ok=True)
    artifact = {
        "allocated_gpus": len(devices),
        "hardware": devices[0],
        "workload": same,
        "rows": rows,
    }
    (destination / "measurements.json").write_text(
        json.dumps(artifact, indent=2, allow_nan=False) + "\n"
    )
    lines = [
        "# Pretrained Qwen-Image strong scaling",
        "",
        f"These runs shared one {len(devices)}-B200 host and the pinned weights and conditioning "
        "from the four-way image study. Each optimizer update used eight seeded noise/timestep "
        "examples across ranks. "
        f"We timed {same['timed_steps']} updates after {same['warmup_optimizer_steps']} warmups. "
        "FSDP shards the BF16 backbone. The FP32 LoRA gradients are averaged before each update.",
        "",
        "| Attention | B200s | ms / update | Examples / s | Same-host speedup | Peak GiB / rank |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        speed = f"{r['same_host_speedup']:.2f}×" if "same_host_speedup" in r else "—"
        label = {"fa2": "Dense FA2", "vc": "VC prototype"}[r["method"]]
        lines.append(
            f"| {label} | {r['workers']} | {r['milliseconds_per_step']:.2f} | "
            f"{r['examples_per_second']:.2f} | {speed} | "
            f"{r['peak_cuda_bytes_max_rank'] / 2**30:.2f} |"
        )
    lines.extend(
        [
            "",
            "Timing includes model communication, gradient reduction and optimizer work. "
            "It excludes model loading, initial sharding, warmups and checkpoint sampling. "
            "The single-GPU reference uses the same eight-example global batch. "
            "[Reproduction instructions](../../../../qwen_image/FSDP.md).",
        ]
    )
    (destination / "README.md").write_text("\n".join(lines) + "\n")
    return artifact


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("core_config", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--ranks", type=int, nargs="+", required=True)
    parser.add_argument("--methods", choices=("fa2", "vc"), nargs="+", default=["fa2", "vc"])
    args = parser.parse_args()
    summarize(args.raw, args.core_config, args.destination, args.ranks, args.methods)
