"""Verify the matched four-way Qwen-Image experiment and render loss and image comparisons from measured outputs."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

METHODS = {
    "fa2": "Dense FA2",
    "sparse-fa4": "Sparse (FA4)",
    "pisa-fa4": "PiSA (FA4)",
    "vc": "VC-Attention",
}
MATCH = (
    "model",
    "revision",
    "seed",
    "target_sha256",
    "prompt",
    "trainable_parameters",
    "lora_rank",
    "learning_rate",
    "sparse_density",
    "init_sha256",
    "clean_sha256",
    "conditioning_sha256",
    "text_tokens",
    "image_tokens",
    "target_size",
    "requested_steps",
    "checkpoint_steps",
    "sample_steps",
    "fixed_sampling_seed",
    "optimizer",
    "gradient_clip_norm",
    "noise_schedule",
    "torch",
    "hardware",
)


def verify_pixels(path, result):
    config = result["config"]
    target = path / "target.png"
    assert hashlib.sha256(target.read_bytes()).hexdigest() == config["target_sha256"], (
        "Target file changed"
    )
    with Image.open(target) as image:
        assert list(image.size) == config["target_size"]
        reference = np.asarray(image.convert("RGB"), dtype=np.float64) / 255
    for sample in result["samples"]:
        generated = path / f"sample-{sample['step']:05}.png"
        assert hashlib.sha256(generated.read_bytes()).hexdigest() == sample["sample_sha256"], (
            "Sample file changed"
        )
        with Image.open(generated) as img:
            assert img.mode == "RGB" and list(img.size) == config["target_size"]
            pixels = np.asarray(img, dtype=np.float64) / 255
        error = pixels - reference
        mse = float(np.square(error).mean())
        for key, actual in [
            ("mse", mse),
            ("mae", float(np.abs(error).mean())),
            ("psnr_db", -10 * math.log10(max(mse, 1e-20))),
        ]:
            assert math.isclose(sample[key], actual, rel_tol=1e-9, abs_tol=1e-12), (
                f"Incorrect logged image {key}"
            )


def loss_excursions(loss, window=20, ratio=3.0):
    """Flag excursions above a trailing median for inspection alongside FA2 on identical timesteps."""
    return [
        i + 1
        for i in range(window, len(loss))
        if loss[i] > ratio * np.median(loss[i - window : i])
    ]


def load(paths):
    records = {}
    for path in paths:
        result = json.loads((path / "results.json").read_text())
        config = result["config"]
        method = config["method"]
        assert method in METHODS and method not in records
        rows = [json.loads(line) for line in (path / "loss.jsonl").read_text().splitlines()]
        assert len(rows) == result["completed_steps"] == config["requested_steps"]
        assert [r["step"] for r in rows] == list(range(1, len(rows) + 1))
        assert all(
            np.isfinite(r["loss"])
            and r["loss"] >= 0
            and np.isfinite(r["grad_norm"])
            and np.isfinite(r["elapsed_training_seconds"])
            and np.isfinite(r["sigma"])
            and r["backend_calls_forward"] == 60
            for r in rows
        ), "Nonfinite or incomplete training step"
        tail_mean = float(np.mean([r["loss"] for r in rows[-20:]]))
        for actual, saved in [
            (tail_mean, result["average_last_20_loss"]),
            (rows[-1]["loss"], result["final_loss"]),
            (rows[-1]["elapsed_training_seconds"], result["training_seconds"]),
        ]:
            assert math.isclose(actual, saved, rel_tol=1e-9, abs_tol=1e-12), (
                "Run summary disagrees with loss log"
            )
        assert all(
            b["elapsed_training_seconds"] > a["elapsed_training_seconds"]
            for a, b in zip(rows, rows[1:], strict=False)
        )
        verify_pixels(path, result)
        records[method] = (path, result, rows)
    assert set(records) == set(METHODS), "A complete report requires all four measured methods."
    cfg = records["fa2"][1]["config"]
    schedule = [(r["sigma"], r["noise_sha256"]) for r in records["fa2"][2]]
    for _, result, rows in records.values():
        assert all(result["config"][key] == cfg[key] for key in MATCH)
        assert [(r["sigma"], r["noise_sha256"]) for r in rows] == schedule
        assert [s["step"] for s in result["samples"]] == cfg["checkpoint_steps"]
    return records


def report(records, out):
    out.mkdir(parents=True, exist_ok=True)
    config = records["fa2"][1]["config"]
    schedule = [(r["step"], r["sigma"], r["noise_sha256"]) for r in records["fa2"][2]]
    matched = {key: config[key] for key in MATCH}
    matched["verified_full_noise_schedule_sha256"] = hashlib.sha256(
        json.dumps(schedule, separators=(",", ":")).encode()
    ).hexdigest()
    (out / "matched-inputs.json").write_text(json.dumps(matched, indent=2) + "\n")
    with (out / "loss-per-step.csv").open("w", newline="") as f:
        fields = [
            "method",
            "step",
            "sigma",
            "elapsed_training_seconds",
            "loss",
            "grad_norm",
            "noise_sha256",
        ]
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for method in METHODS:
            for row in records[method][2]:
                writer.writerow({"method": method, **{key: row[key] for key in fields[1:]}})
    (out / "checkpoint-image-scores.json").write_text(
        json.dumps(
            {method: records[method][1]["samples"] for method in METHODS},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    summary = []
    excursions = {}
    base = records["fa2"][1]["average_last_20_loss"]
    paired_fa2 = np.array([r["loss"] for r in records["fa2"][2]])
    assert np.all(paired_fa2 > 0)
    for method, label in METHODS.items():
        _, result, rows = records[method]
        loss = np.array([r["loss"] for r in rows])
        window = min(20, len(loss))
        smooth = np.convolve(loss, np.ones(window) / window, mode="valid")
        xs = [[r["step"] for r in rows], [r["elapsed_training_seconds"] for r in rows]]
        for ax, x in zip(axes, xs, strict=False):
            (line,) = ax.plot(x[window - 1 :], smooth, label=label)
            ax.plot(x, loss, color=line.get_color(), alpha=0.12, linewidth=0.5)
        excursions[method] = loss_excursions(loss)
        ratios = loss / paired_fa2
        summary.append(
            {
                "method": label,
                "loss_excursion_count": len(excursions[method]),
                "steps_over_3x_matched_fa2": int((ratios > 3).sum()),
                "median_step_loss_ratio_to_matched_fa2": float(np.median(ratios)),
                "mean_final_20_loss": result["average_last_20_loss"],
                "final_20_relative_to_fa2": result["average_last_20_loss"] / base,
                "worst_loss": float(loss.max()),
                "final_image_psnr_db": result["samples"][-1]["psnr_db"],
                "final_image_mae": result["samples"][-1]["mae"],
                "training_seconds": result["training_seconds"],
                "peak_cuda_gib": result["peak_cuda_bytes"] / 2**30,
            }
        )
    (out / "loss-excursions.json").write_text(
        json.dumps(
            {
                "definition": "loss > 3x median of preceding 20 steps; first 20 steps excluded",
                "steps": excursions,
            },
            indent=2,
        )
        + "\n"
    )
    for ax, x in zip(axes, ["Optimizer step", "Training wall time (s)"], strict=False):
        ax.set_xlabel(x)
        ax.set_ylabel("Flow-matching MSE")
        ax.set_yscale("log")
        ax.grid(alpha=0.18)
    axes[0].legend()
    fig.savefig(out / "loss-curves.png", dpi=175)
    plt.close(fig)
    steps = records["fa2"][1]["config"]["checkpoint_steps"]
    fig, axes = plt.subplots(
        len(METHODS),
        1 + len(steps),
        figsize=(2.3 * (1 + len(steps)), 2.3 * len(METHODS)),
        squeeze=False,
        constrained_layout=True,
    )
    for row, (method, label) in enumerate(METHODS.items()):
        p = records[method][0]
        for col, f in enumerate(
            [p / "target.png"] + [p / f"sample-{step:05}.png" for step in steps]
        ):
            ax = axes[row, col]
            with Image.open(f) as image:
                ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title("Target" if col == 0 else f"Step {steps[col - 1]}")
            if col == 0:
                ax.set_ylabel(label)
    fig.savefig(out / "fixed-seed-samples.png", dpi=125)
    plt.close(fig)
    fig, panels = plt.subplots(2, 3, figsize=(9.2, 6.0), constrained_layout=True)
    axes_final = panels.ravel()
    with Image.open(records["fa2"][0] / "target.png") as image:
        axes_final[0].imshow(image)
    axes_final[0].set_title("Target")
    for axis, (method, label) in zip(axes_final[1:], METHODS.items(), strict=False):
        path, result, _ = records[method]
        final = result["samples"][-1]
        with Image.open(path / f"sample-{final['step']:05}.png") as image:
            axis.imshow(image)
        axis.set_title(f"{label} · {final['psnr_db']:.2f} dB")
    for axis in axes_final:
        axis.set_axis_off()
    axes_final[-1].text(
        0.05,
        0.5,
        f"Qwen-Image 20.4B\n1 matched prompt / target\n{config['requested_steps']:,} optimizer steps\nFixed sampling seed {config['fixed_sampling_seed']}",
        transform=axes_final[-1].transAxes,
        ha="left",
        va="center",
        fontsize=13,
        linespacing=1.6,
    )
    fig.savefig(out / "final-samples.png", dpi=150)
    plt.close(fig)
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs=4, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report(load(args.runs), args.output)
