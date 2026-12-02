"""Plot strong scaling on one host from an audited measurements.json."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def plot(measurements: Path, output: Path) -> None:
    evidence = json.loads(measurements.read_text())
    rows = evidence["rows"]
    workload = evidence["workload"]
    counts = sorted({r["workers"] for r in rows})
    assert counts[0] == 1 and len(counts) > 1
    fig, (latency, speedup) = plt.subplots(1, 2, figsize=(8.2, 3.5), layout="constrained")
    for method, label, color in (("fa2", "Dense FA2", "#3271a1"), ("vc", "VC", "#ba4e27")):
        series = sorted((r for r in rows if r["method"] == method), key=lambda r: r["workers"])
        assert [r["workers"] for r in series] == counts
        latencies = [r["milliseconds_per_step"] / 1000 for r in series]
        ratios = [r["same_host_speedup"] for r in series]
        for axis, values in ((latency, latencies), (speedup, ratios)):
            axis.plot(counts, values, marker="o", label=label, color=color, linewidth=2)
    speedup.plot(counts, counts, linestyle=":", color="#686868", label="Linear scaling")
    for axis in (latency, speedup):
        axis.set_xscale("log", base=2)
        axis.set_xticks(counts, labels=list(map(str, counts)))
        axis.set_xlabel("Active B200 GPUs on one host")
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", color="#dddddd")
        axis.spines[["top", "right"]].set_visible(False)
    latency.set_ylabel("Seconds per optimizer update")
    speedup.set_ylabel("Speedup relative to one GPU")
    speedup.legend(frameon=False)
    fig.suptitle(
        f"Qwen-Image LoRA strong scaling · {workload['global_microbatches']} examples per update",
        fontsize=13,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, metadata={"Software": "Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.measurements, args.output)
