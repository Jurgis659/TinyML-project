"""Produce review tables and figures for completed, matched proposal measurements."""

import argparse
import csv
import json
from pathlib import Path

METHOD_NAMES = {
    "fp32": "Full precision",
    "bf16-control": "BF16 reference",
    "vc": "VC prototype",
    "vc-cuda": "VC CUDA",
    "vc-cuda-reuse": "VC CUDA, grouping reused",
    "fa2": "Dense FA2",
    "sparse-fa4": "Sparse FA4",
    "pisa-fa4": "PiSA (FA4)",
    "dense-fa4": "Dense FA4",
    "pisa-single": "PiSA CUDA",
    "sagebwd-study": "SageBwd reconstruction",
}


def read_rows(directories, mode, hardware):
    rows = []
    for path in sorted({p for root in directories for p in root.rglob(f"{mode}_*.json")}):
        record = json.loads(path.read_text())
        assert record["mode"] == mode
        if record["hardware"] == hardware:
            rows.append(record)
    if rows:
        settings = {(r["torch"], r["cuda_build"], r["seed"]) for r in rows}
        assert len(settings) == 1, "Select matching torch/CUDA/seed runs for a single comparison"
    return rows


def write_table(path, rows):
    if not rows:
        return
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def label(r):
    method = METHOD_NAMES[r["method"]]
    return f"{method}, {r['keep_fraction']:.0%} kept" if r["keep_fraction"] != 1 else method


def numeric_table(records):
    captured = {
        r["input_source"]["fixture_sha256"]
        for r in records
        if "fixture_sha256" in r["input_source"]
    }
    assert len(captured) <= 1, "Compare all kernels on the same pretrained input fixture"
    table = []
    unique = set()
    for r in records:
        case = r["input_source"].get("case", "captured")
        shape = str(r["shape_bshd"])
        key = (r["method"], r["keep_fraction"], case, shape)
        assert key not in unique, f"Multiple records for the same configuration: {key}"
        unique.add(key)
        for name, scores in r["comparisons"].items():
            table.append(
                {
                    "method": label(r),
                    "input": case,
                    "BSHD": shape,
                    "tensor": name,
                    "surrogate_rrmse": scores["kernel_vs_surrogate_fp64"]["rrmse"],
                    "surrogate_cosine": scores["kernel_vs_surrogate_fp64"]["cosine"],
                    "bf16_floor_rrmse": scores["plain_bf16_vs_surrogate_fp64"]["rrmse"],
                    "error_over_floor": scores["rrmse_over_bf16_floor"],
                    "dense_rrmse": scores["kernel_vs_dense_fp64"]["rrmse"],
                    "dense_cosine": scores["kernel_vs_dense_fp64"]["cosine"],
                    "automatic_gate_matches_fixed": scores["automatic_choices_match_fixed"],
                    "bitwise_repeat": scores["two_automatic_runs_bitwise_equal"],
                }
            )
    return table


def timing_table(records):
    fixed_settings = {
        (r["shape_bshd"][0], *r["shape_bshd"][2:], r["warmup"], r["repetitions"]) for r in records
    }
    assert len(fixed_settings) <= 1, (
        "Compare the same batch, heads, head width, warmups and repetitions"
    )
    table = []
    unique = set()
    for r in records:
        key = (label(r), tuple(r["shape_bshd"]))
        assert key not in unique, f"Duplicate timing configuration: {key}"
        unique.add(key)
        for phase, timing in r["timing"].items():
            table.append(
                {
                    "method": label(r),
                    "sequence": r["shape_bshd"][1],
                    "phase": phase,
                    "BSHD": str(r["shape_bshd"]),
                    "median_us": timing["median_us"],
                    "allocator_peak_MiB": timing["pytorch_peak_allocated_bytes"] / 2**20,
                    "allocator_extra_MiB": timing["pytorch_extra_peak_bytes"] / 2**20,
                    "repetitions": r["repetitions"],
                    "warmup": r["warmup"],
                }
            )
    return table


def toy_table(records):
    table = []
    unique = set()
    for r in records:
        key = (label(r), r["task"])
        assert key not in unique, f"Duplicate training configuration: {key}"
        unique.add(key)
        peers = [other for other in records if other["task"] == r["task"]]
        assert all(
            other["initial_parameters_sha256"] == r["initial_parameters_sha256"]
            and other["x_eval"] == r["x_eval"]
            and other["target_eval"] == r["target_eval"]
            and other["steps"] == r["steps"]
            and other["lr"] == r["lr"]
            and other["sequence_length"] == r["sequence_length"]
            and other["warmup_without_updates"] == r["warmup_without_updates"]
            for other in peers
        )
        assert len(r["held_out"]) == 1 and len(r["losses"]) == r["steps"]
        table.append(
            {
                "method": label(r),
                "function": r["formula"],
                "steps": r["steps"],
                "held_out_mse": r["held_out"][0]["mse"],
                "held_out_R2": r["held_out"][0]["r2"],
                "final_train_mse": r["losses"][-1],
                "mean_ms_per_step": r["full_step_ms_mean"],
            }
        )
    return table


def plot_toy(records, hardware, output):
    import matplotlib.pyplot as plt

    tasks = sorted({r["task"] for r in records})
    fig, axs = plt.subplots(
        1, len(tasks), figsize=(4.6 * len(tasks), 4.0), squeeze=False, constrained_layout=True
    )
    for ax, task in zip(axs[0], tasks, strict=False):
        for r in sorted((v for v in records if v["task"] == task), key=label):
            # Ten-step bins suppress the scatter from deliberately fresh samples.
            losses = r["losses"]
            starts = list(range(0, len(losses), 10))
            means = [
                sum(losses[start : start + 10]) / len(losses[start : start + 10])
                for start in starts
            ]
            ax.plot([min(start + 10, len(losses)) for start in starts], means, label=label(r))
        ax.set(title=r["formula"], xlabel="Optimizer step", yscale="log")
        ax.grid(axis="y", alpha=0.2)
    axs[0, 0].set_ylabel("Training MSE, ten-step mean")
    axs[0, -1].legend(fontsize=8)
    fig.suptitle(f"Fresh-point function fitting on {hardware}")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_timing(rows, hardware, output):
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(13, 4.3), constrained_layout=True)
    for ax, phase in zip(axs, ("forward", "backward", "combined"), strict=False):
        for name in sorted({r["method"] for r in rows}):
            data = sorted(
                (r for r in rows if r["method"] == name and r["phase"] == phase),
                key=lambda r: r["sequence"],
            )
            ax.plot(
                [r["sequence"] for r in data],
                [r["median_us"] for r in data],
                marker="o",
                label=name,
            )
        ax.set(title=phase.capitalize(), xlabel="Tokens", yscale="log")
        ax.grid(axis="y", alpha=0.2)
    axs[0].set_ylabel("Median synchronized wall time (µs)")
    axs[-1].legend(fontsize=8)
    fig.suptitle(f"Attention latency on {hardware}")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_proposal_tradeoff(records, hardware, output):
    import matplotlib.pyplot as plt

    methods = ("fa2", "vc", "sparse-fa4", "pisa-fa4")
    colors = ("#244565", "#cc4d32", "#007d75", "#756299")
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6), constrained_layout=True)
    for method, color in zip(methods, colors, strict=False):
        cases = sorted(
            (r for r in records if r["method"] == method and r["keep_fraction"] in (1.0, 0.25)),
            key=lambda r: r["shape_bshd"][1],
        )
        if not cases:
            continue
        lengths = [r["shape_bshd"][1] for r in cases]
        ms = [r["timing"]["combined"]["median_us"] / 1000 for r in cases]
        memory = [r["timing"]["combined"]["pytorch_extra_peak_bytes"] / 2**20 for r in cases]
        for ax, values in zip(axs, (ms, memory), strict=False):
            ax.plot(lengths, values, marker="o", color=color, label=label(cases[0]))
    ticks = sorted({r["shape_bshd"][1] for r in records})
    for ax in axs:
        ax.set_xlabel("Sequence length (tokens)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks, [f"{n:,}" for n in ticks], rotation=20)
        ax.grid(axis="y", alpha=0.2)
    axs[0].set_ylabel("Median forward + backward wall time (ms)")
    axs[1].set_ylabel("Incremental peak PyTorch memory (MiB)")
    axs[0].legend(loc="center", bbox_to_anchor=(0.5, 0.80), fontsize=8, ncol=2)
    shape = records[0]["shape_bshd"]
    fig.suptitle(f"Proposal methods on {hardware} · H={shape[2]}, D={shape[3]}")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument(
        "--hardware", required=True, help="Exact hardware name in source JSON, e.g. NVIDIA B200"
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    data = {m: read_rows(args.inputs, m, args.hardware) for m in ("numerics", "timing", "toy")}
    assert any(data.values()), "No completed measurements match the requested hardware"
    args.output.mkdir(parents=True, exist_ok=False)
    numeric = numeric_table(data["numerics"])
    timing = timing_table(data["timing"])
    toy = toy_table(data["toy"])
    write_table(args.output / "numerics.csv", numeric)
    write_table(args.output / "timing.csv", timing)
    write_table(args.output / "regressions.csv", toy)
    if toy:
        plot_toy(data["toy"], args.hardware, args.output / "regression-loss.png")
    if timing:
        plot_timing(timing, args.hardware, args.output / "latency.png")
        if any(r["method"] in ("fa2", "vc", "sparse-fa4", "pisa-fa4") for r in data["timing"]):
            plot_proposal_tradeoff(
                data["timing"], args.hardware, args.output / "proposal-tradeoff.png"
            )


if __name__ == "__main__":
    main()
