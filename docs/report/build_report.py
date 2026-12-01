"""Build the report with LaTeX and render figures from measured artifacts."""

# Long LaTeX prose stays readable in one string. Assertions audit trusted local measurements.
# ruff: noqa: E501, S101
import argparse
import csv
import json
import os
import shutil
import statistics
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from paired_noise import noise_strata, read_paired
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ONE_IMAGE = ROOT / "benchmarks" / "one_image"
CORE = ("fa2", "sparse-fa4", "pisa-fa4", "vc")
LABEL = {
    "fa2": "Dense FA2",
    "sparse-fa4": "Sparse (FA4)",
    "pisa-fa4": "PiSA (FA4)",
    "vc": "VC prototype",
    "fp32": "FP32 control",
    "dense-fa4": "Dense FA4",
    "pisa-single": "CUDA PiSA",
    "sagebwd-study": "SageBwd reconstruction",
}
COLORS = {"vc": "#19786e", "fa2": "#203e5a", "pisa-fa4": "#d48751", "sparse-fa4": "#847298"}
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
    }
)


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def emit(work: Path, name: str, value: str) -> None:
    (work / (name + ".tex")).write_text(value + "\n")


def table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    cols = "l" + "r" * (len(headers) - 1)

    def line(cells: Sequence[object]) -> str:
        return " & ".join(map(str, cells)) + r"\\"

    return "\n".join(
        [
            r"\begin{center}\sbox{\reporttable}{\small\begin{tabular}{" + cols + "}",
            r"\toprule",
            line(headers),
            r"\midrule",
            *map(line, rows),
            r"\bottomrule\end{tabular}}",
            r"\ifdim\wd\reporttable>\linewidth\resizebox{\linewidth}{!}{\usebox{\reporttable}}",
            r"\else\usebox{\reporttable}\fi\end{center}",
        ]
    )


def pilot(work: Path) -> None:
    values = np.array([7.0, 8.0, 10.0, 9.0, -4.0, -6.0, -3.0, -5.0, 1.0, 2.0, 0.0, 1.0])
    means = values.reshape(3, 4).mean(axis=1).repeat(4)
    colors = np.repeat(["#19786e", "#203e5a", "#d48751"], 4)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.65), sharey=True, layout="constrained")
    for ax, series, title in zip(
        axes, [values, values - means], ["Grouped values", "Within-tile residuals"], strict=True
    ):
        ax.bar(np.arange(12), series, color=colors, width=0.78)
        ax.axhline(0, color="#505b60", linewidth=0.75)
        ax.set_xticks([1.5, 5.5, 9.5], labels=["Tile 1", "Tile 2", "Tile 3"])
        ax.set_yticks([-5, 0, 5, 10])
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Channel value", fontsize=9)
    for tile in range(3):
        axes[0].hlines(
            means[tile * 4], tile * 4 - 0.45, tile * 4 + 3.45, color="black", linewidth=1.5
        )
    fig.savefig(work / "value-tiles.pdf")
    plt.close(fig)
    data = ONE_IMAGE / "b200-matched"
    fa4, pisa = [read(data / ("measured-" + m) / "results.json") for m in ("fa4", "pisa")]
    for key in (
        "hardware",
        "torch",
        "seed",
        "steps",
        "optimizer",
        "train_pixels",
        "held_out_pixels",
        "head_width",
    ):
        assert fa4[key] == pisa[key]
    rows = [
        [
            name,
            f"{r['final']['train']['psnr_db']:.2f}",
            f"{r['final']['held_out']['psnr_db']:.2f}",
            f"{r['mean_step_wall_ms']:.2f}",
        ]
        for name, r in [("Dense FA4", fa4), ("CUDA PiSA", pisa)]
    ]
    emit(
        work,
        "pilotnumbers",
        table(["Method", "Train PSNR (dB)", "Held-out PSNR (dB)", "ms/step"], rows),
    )
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 1.65), layout="constrained")
    for ax, title, path in zip(
        axes,
        ["Target", "Dense FA4", "CUDA PiSA"],
        [
            ONE_IMAGE / "target.png",
            data / "measured-fa4/reconstruction.png",
            data / "measured-pisa/reconstruction.png",
        ],
        strict=True,
    ):
        with Image.open(path) as image:
            ax.imshow(image.convert("L"), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.savefig(work / "pilot.pdf")
    plt.close(fig)
    rows = []
    scale_files = sorted((ONE_IMAGE / "scaling-runs").glob("*/measurements.json"))
    matched_eight = [
        p for p in scale_files if {r["gpu_count"] for r in read(p)["rows"]} == {1, 2, 4, 8}
    ]
    if matched_eight:
        assert len(matched_eight) == 1
        scale_files = matched_eight
    for path in scale_files:
        packet = read(path)
        assert packet["hardware"] == "NVIDIA B200" and packet["single_host"]
        for row in packet["rows"]:
            host = path.parent.name.split("-")[0]
            speed = row.get("speedup")
            rows.append(
                [
                    host,
                    "Dense FA4" if row["backend"] == "fa4" else "CUDA PiSA",
                    row["gpu_count"],
                    f"{row['milliseconds_per_step']:.2f}",
                    f"{speed:.2f}$\\times$" if speed is not None else "---",
                ]
            )
    rows.sort(
        key=lambda r: ({"one": 1, "two": 2, "four": 4, "eight": 8}.get(r[0], 99), r[2], r[1])
    )
    table_tex = table(["B200s on host", "Method", "Ranks", "ms/step", "Speedup"], rows)
    note = (
        "One allocation supplied every rank count in this comparison."
        if matched_eight
        else "The available logs cover one, two and four GPUs. The eight-GPU measurement is pending. The four-GPU allocation contains no matched one-rank baseline."
    )
    emit(work, "scaling", table_tex + "\n" + note)
    source = (ROOT / "docs/backends.md").read_text().split("Wall, microseconds:", 1)[1]
    rows = []
    for line in source.splitlines():
        cells = [s.strip() for s in line.strip("|").split("|")]
        if (
            len(cells) == 11
            and cells[0] == "1"
            and cells[1] in ("4096", "8192")
            and cells[2:4] == ["8", "0.25"]
        ):
            rows.append([cells[1], cells[4], cells[6], cells[10]])
    assert len(rows) == 2
    emit(work, "b300", table(["Tokens", "Dense FA4", "Sparse FA4", "CUDA PiSA"], rows))


def load_sweeps(folders: Sequence[Path]) -> list[dict[str, Any]]:
    records = {}
    for folder in folders:
        assert folder.is_dir(), folder
        for p in folder.rglob("*.json"):
            if not p.name.startswith(("numerics_", "timing_", "toy_")):
                continue
            row = read(p)
            if row["hardware"] != "NVIDIA B200":
                continue
            key = (row["mode"], row["method"], p.name)
            if key in records and records[key] != row:
                raise ValueError(
                    f"Multiple measurements for {p.name}: select the audited runs explicitly"
                )
            records[key] = row
    return list(records.values())


def qwen_scaling(work: Path) -> None:
    packets = [
        read(p)
        for p in sorted(
            (ROOT / "benchmarks/results/proposal-study/qwen-fsdp").glob("*/measurements.json")
        )
    ]
    if not packets:
        emit(work, "qwen-scaling", "")
        return
    rows = []
    for packet in packets:
        cfg = packet["workload"]
        assert (
            packet["hardware"].split(",")[0] == "NVIDIA B200" and cfg["global_microbatches"] == 8
        )
        for r in packet["rows"]:
            speed = r["same_host_speedup"]
            rows.append(
                [
                    packet["allocated_gpus"],
                    LABEL[r["method"]],
                    r["workers"],
                    f"{r['milliseconds_per_step']:.1f}",
                    f"{r['examples_per_second']:.2f}",
                    f"{r['peak_cuda_bytes_max_rank'] / 2**30:.2f}",
                    f"{speed:.2f}$\\times$" if speed is not None else "---",
                ]
            )
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    status = (
        "The eight-GPU result remained pending when this report was rendered."
        if max(r[2] for r in rows) < 8
        else "The table includes completed eight-GPU measurements."
    )
    emit(
        work,
        "qwen-scaling",
        r"\secname{Pretrained Qwen-Image throughput at fixed work}"
        + "\n"
        + f"The separate throughput study shards the frozen pretrained transformer parameters by block and replicates the FP32 LoRA weights, with one adapter-gradient reduction per optimizer update. Every global update processes the same eight seeded noise/timestep examples of the target image. We time {cfg['timed_steps']} complete optimizer updates after {cfg['warmup_optimizer_steps']} warmup updates and use the maximum rank wall time. Checkpoint sampling is excluded. "
        + status
        + "\n"
        + table(
            ["Host GPUs", "Method", "Ranks", "ms/update", "Ex./s", "GiB/rank", "Speedup"], rows
        )
        + r"\figcap{Peak CUDA allocation is the maximum across ranks. Speedup compares each method to one rank on the same host. This workload measures the pretrained transformer. The separate coordinate-network pilot below uses a much smaller model.}",
    )


def kernel_checks(work: Path) -> None:
    vc_check = read(ROOT / "docs/evidence/vc-training-preflight-b200.json")
    assert vc_check["pass"] and "B200" in vc_check["gpu"]
    metrics = [v for c in vc_check["cases"] for v in c["metrics"].values()]
    assert all(v["repeat_bitwise_identical"] and v["rrmse_pass"] for v in metrics)
    worst = 100 * max(v["against_fp64_surrogate"]["rrmse"] for v in metrics)
    descriptions = {
        "one-key-tile": "single key tile",
        "three-partial-tiles": "three key tiles with a partial last tile",
        "sharply-peaked": "sharply peaked scores",
    }
    shapes = [
        descriptions[c["case"]] + " $(" + ",".join(map(str, c["B_NQ_NK_H_D"])) + ")$"
        for c in vc_check["cases"]
    ]
    emit(
        work,
        "vccheck",
        "The initial VC-only preflight used three shapes, given as $(B,N_Q,N_K,H,D)$: "
        + ", ".join(shapes)
        + f". Each shape generated four comparisons (output and three gradients), for {len(metrics)} in total. All {len(metrics)} repeated bitwise and the largest rRMSE against our FP64 rule was {worst:.3f}\\%. Our systematic numerical study below uses a separate set of inputs. "
        + r"\href{https://github.com/Jurgis659/TinyML-project/blob/7dc8f90/docs/evidence/vc-training-preflight-b200.json}{Preflight records}.",
    )
    ablation = read(ROOT / "benchmarks/results/proposal-study/vc-ablation/metrics.json")
    rows = []
    for name, r in ablation["cases"].items():
        rows.append(
            [name]
            + [
                f"{100 * r['vs_dense_fp64'][v]['out']['rrmse']:.3f}"
                for v in ("v_smooth", "expcast", "both")
            ]
        )
    emit(work, "ablation", table(["Case", "V-Smooth only", "ExpCast only", "Combined"], rows))
    controls = read(ROOT / "benchmarks/results/proposal-baselines/b200-preflight.json")
    sage = read(ROOT / "benchmarks/results/sagebwd/b200-oracle-check.json")
    assert "B200" in controls["gpu"] and "B200" in sage["device"]
    rows = []
    unequal = []
    for method in CORE[:3]:
        cases = [c for c in controls["cases"] if c["method"] == method]
        observed = [
            (c["length"], tensor, values)
            for c in cases
            for tensor, values in c["measurements"].items()
        ]
        assert cases and all(c["measurements"].keys() == {"out", "dq", "dk", "dv"} for c in cases)
        unequal.extend((method, s, t) for s, t, v in observed if not v["repeat_bitwise_equal"])
        rows.append(
            [
                LABEL[method],
                len(cases),
                f"{100 * max(v['implementation']['rrmse'] for _, _, v in observed):.3f}",
                f"{100 * max(v['bf16_control']['rrmse'] for _, _, v in observed):.3f}",
                f"{min(v['implementation']['cosine'] for _, _, v in observed):.5f}",
                f"{sum(v['repeat_bitwise_equal'] for _, _, v in observed)}/{len(observed)}",
            ]
        )
    emit(
        work,
        "baselinechecks",
        table(["Backend", "Cases", r"Err. (\%)", r"Floor (\%)", "Min. cosine", "Equal"], rows),
    )
    assert all(m == "fa2" and t == "dq" for m, _, t in unequal)
    count_baseline = sum(len(c["measurements"]) for c in controls["cases"])
    emit(
        work,
        "unequal",
        f"In this independent baseline preflight, {count_baseline - len(unequal)}/{count_baseline} tensors repeated bitwise. "
        + (
            "The exceptions were dense FA2 query gradients at lengths "
            + ", ".join(str(s) for _, s, _ in unequal)
            + ". "
            if unequal
            else ""
        )
        + r"\href{https://github.com/Jurgis659/TinyML-project/blob/66b0e1d/benchmarks/results/proposal-baselines/b200-preflight.json}{Baseline preflight records}.",
    )
    rows = []
    for dtype in ("torch.bfloat16", "torch.float16"):
        cases = [r for r in sage["cases"] if r["storage_dtype"] == dtype]
        assert len(cases) == 4
        relative = [v["relative_l2"] for c in cases for v in c["kernel_vs_reference"].values()]
        dense = [v["relative_l2"] for c in cases for v in c["quantization_vs_dense_fp64"].values()]
        rows.append(
            [
                dtype.split(".")[-1],
                len(cases),
                f"{100 * max(relative):.3f}",
                f"{100 * max(dense):.2f}",
                f"{sum(c['bitwise_repeat'] for c in cases)}/{len(cases)}",
            ]
        )
    emit(
        work,
        "sagechecks",
        table(
            [
                "Storage dtype",
                "Cases",
                r"Kernel/oracle err. (\%)",
                r"Dense err. (\%)",
                "Equal cases",
            ],
            rows,
        ),
    )


def numerical_table(records: list[dict[str, Any]]) -> list[str]:
    rows = [r for r in records if r["mode"] == "numerics" and r["method"] == "vc"]
    if not rows:
        return []
    data = []
    for row in sorted(
        rows, key=lambda r: (r.get("input_source", {}).get("case", ""), r["shape_bshd"][1])
    ):
        source = row["input_source"]
        case = (
            (source.get("case") or source.get("type") or source.get("kind") or "captured")
            if isinstance(source, dict)
            else str(source)
        )
        cmp = row["comparisons"]
        assert set(cmp) == {"out", "dq", "dk", "dv"}
        entry = [case.replace("_", r"\_"), row["shape_bshd"][1]]
        for name in ("out", "dq", "dk", "dv"):
            entry.append(f"{100 * cmp[name]['kernel_vs_surrogate_fp64']['rrmse']:.3f}")
        data.append(entry)
    overview = []
    for method in (*CORE, "dense-fa4", "pisa-single", "sagebwd-study"):
        batches = [r for r in records if r["mode"] == "numerics" and r["method"] == method]
        if not batches:
            continue
        cmps = [c for r in batches for c in r["comparisons"].values()]
        impl = max(c["kernel_vs_surrogate_fp64"]["rrmse"] for c in cmps)
        bf = max(c["plain_bf16_vs_surrogate_fp64"]["rrmse"] for c in cmps)
        dense = max(c["kernel_vs_dense_fp64"]["rrmse"] for c in cmps)
        cosine = min(c["kernel_vs_dense_fp64"]["cosine"] for c in cmps)
        equal = sum(c["two_automatic_runs_bitwise_equal"] for c in cmps)
        ratios = [
            c["rrmse_over_bf16_floor"] for c in cmps if c["rrmse_over_bf16_floor"] is not None
        ]
        overview.append(
            [
                LABEL[method],
                f"{impl * 100:.3f}",
                f"{bf * 100:.3f}",
                f"{max(ratios):.2f}",
                f"{dense * 100:.3f}",
                f"{cosine:.4f}",
                f"{equal}/{len(cmps)}",
            ]
        )
    systematic = [r for r in records if r["mode"] == "numerics" and r["method"] in CORE]
    synthetic = [
        v["two_automatic_runs_bitwise_equal"]
        for r in systematic
        if "case" in r["input_source"]
        for v in r["comparisons"].values()
    ]
    captured_repeat = [
        v["two_automatic_runs_bitwise_equal"]
        for r in systematic
        if "metadata" in r["input_source"]
        for v in r["comparisons"].values()
    ]
    repeated = synthetic + captured_repeat
    vc_components = [v for r in rows for v in r["comparisons"].values()]
    max_vc = 100 * max(v["kernel_vs_surrogate_fp64"]["rrmse"] for v in vc_components)
    text = [
        r"\subname{VC kernel agreement}",
        f"We next tested random and peaked 512- and 1,024-token inputs along with one 512-token Qwen activation sample. Each of those {len(rows)} VC configurations contributed four tensors. Across these {len(vc_components)} comparisons, the largest discrepancy against our FP64 rule was {max_vc:.3f}\\%. These measurements are independent of the three-shape VC preflight above.",
        table(["Case", "Tokens", "Output", "$dQ$", "$dK$", "$dV$"], data),
        r"\figcap{Relative RMS error in percent versus the FP64 implementation of the same surrogate.}",
        r"\subname{Rounding and approximation across methods}",
        table(
            [
                "Method",
                r"Rule err.\%",
                r"Floor\%",
                r"Rule/floor",
                r"Dense err.\%",
                "Cosine",
                "Equal",
            ],
            overview,
        ),
        r"\figcap{The rule-error and BF16-floor columns each give a maximum across tensors. To calculate Rule/floor we first divide each tensor's rule error by that same tensor's nonzero BF16 floor, then take the maximum ratio. Dividing the two displayed maxima can give a different answer. Cosine is the minimum against dense FP64.}",
        f"Across all four proposal methods, the synthetic subset contributed {sum(synthetic)}/{len(synthetic)} bitwise-equal repeats and the captured subset contributed {sum(captured_repeat)}/{len(captured_repeat)}. Thus the combined count in the table's Equal column is {sum(repeated)}/{len(repeated)}. The earlier baseline-only preflight used its own set of 48 tensors. "
        + r"\href{https://github.com/Jurgis659/TinyML-project/tree/4c4c35f/benchmarks/results/proposal-study/synthetic/raw}{Synthetic records} and \href{https://github.com/Jurgis659/TinyML-project/tree/296bad7/benchmarks/results/proposal-study/captured/raw}{captured records}.",
    ]
    captured = [
        r
        for r in records
        if r["mode"] == "numerics" and "metadata" in r["input_source"] and r["method"] in CORE
    ]
    if captured:
        meta = captured[0]["input_source"]["metadata"]
        assert len({r["input_source"]["fixture_sha256"] for r in captured}) == 1
        caprows = []
        for r in sorted(captured, key=lambda r: (CORE.index(r["method"]), r["keep_fraction"])):
            cs = r["comparisons"]
            caprows.append(
                [
                    LABEL[r["method"]],
                    f"{100 * r['keep_fraction']:.0f}",
                    f"{100 * cs['out']['kernel_vs_dense_fp64']['rrmse']:.2f}",
                    f"{cs['dq']['kernel_vs_dense_fp64']['cosine']:.5f}",
                    f"{100 * max(z['kernel_vs_surrogate_fp64']['rrmse'] for z in cs.values()):.3f}",
                ]
            )
        text.extend(
            [
                r"\subname{An activation sample from Qwen-Image}",
                f"We sampled {captured[0]['shape_bshd'][1]} of {meta['unmasked_tokens']:,} valid joint tokens from block {meta['layer']} before the first parameter update in the Sparse (FA4) arm. The attention vectors are real post-normalization, post-rotary activations. Subsampling keys changes the softmax denominator. Two heads of width 128 and a shared synthetic upstream gradient therefore probe a shorter attention problem drawn from this layer.",
                table(
                    [
                        "Method",
                        r"Keep (\%)",
                        r"Out/dense err. (\%)",
                        "$dQ$ cosine",
                        r"Max rule err. (\%)",
                    ],
                    caprows,
                ),
                r"\figcap{All arms use the same captured tensors. Sparse fractions are requested fractions. The rule-error maximum covers output, $dQ$, $dK$ and $dV$.}",
            ]
        )
    return text


def timing_plot(work: Path, records: list[dict[str, Any]]) -> list[str]:
    all_rows = [r for r in records if r["mode"] == "timing"]
    if not all_rows:
        return []
    rows = [r for r in all_rows if r["method"] in CORE and r["keep_fraction"] in (1, 0.25)]
    assert all(
        len(s["wall_us"]) == r["repetitions"]
        and abs(statistics.median(s["wall_us"]) - s["median_us"]) < 1e-6
        for r in all_rows
        for s in r["timing"].values()
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8), layout="constrained")
    for m in CORE:
        measured = sorted((r for r in rows if r["method"] == m), key=lambda r: r["shape_bshd"][1])
        if not measured:
            continue
        x = [r["shape_bshd"][1] for r in measured]
        for ax, phase in zip(axes, ("backward", "combined"), strict=True):
            y = [r["timing"][phase]["median_us"] / 1000 for r in measured]
            ax.plot(x, y, "o-", label=LABEL[m], color=COLORS[m], ms=4)
    for ax, title in zip(axes, ("Backward", "Forward + backward"), strict=True):
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
        ax.set_xlabel("Sequence length (tokens)")
        ax.set_ylabel("Median time (ms)")
        ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.22)
    axes[0].legend(fontsize=7.5, frameon=False)
    fig.savefig(work / "timing.pdf")
    plt.close(fig)
    base_rows = [
        r for r in all_rows if r["shape_bshd"][1] == max(e["shape_bshd"][1] for e in all_rows)
    ]
    metrics = []
    ordering = (*CORE, "dense-fa4", "pisa-single", "sagebwd-study")
    for r in sorted(base_rows, key=lambda x: (ordering.index(x["method"]), x["keep_fraction"])):
        phases = r["timing"]
        metrics.append(
            [
                LABEL[r["method"]],
                f"{r['keep_fraction'] * 100:.0f}",
                *[
                    f"{phases[p]['median_us'] / 1000:.3f}"
                    for p in ("forward", "backward", "combined")
                ],
                f"{phases['combined']['pytorch_peak_allocated_bytes'] / 2**20:.1f}",
            ]
        )
    seq = base_rows[0]["shape_bshd"][1]
    heads = base_rows[0]["shape_bshd"][2]
    samples = sum(len(s["wall_us"]) for r in all_rows for s in r["timing"].values())
    return [
        r"\newpage\secname{Kernel time and memory}",
        f"The B200 sweep covered {len(all_rows)} method, sequence-length and density combinations, with {samples:,} synchronized samples over three timing phases. Each phase used {base_rows[0]['warmup']} warmups and {base_rows[0]['repetitions']} measured calls. Inputs had batch size one, {heads} heads and width 128. Dense methods used all keys.",
        r"\includegraphics[width=\linewidth]{timing.pdf}",
        r"\figcap{B200 latency on a log scale. Sparse arms use a 25\% keep fraction where measured. Combined calls include grouping and preprocessing.}",
        table(
            ["Method", r"Keep (\%)", "Fwd (ms)", "Bwd (ms)", "Both (ms)", "Peak (MiB)"], metrics
        ),
        rf"\figcap{{Matched {seq:,}-token B200 measurements. Peak is total PyTorch allocator memory during the combined call and can include previously live tensors. CUDA PiSA includes a reference forward plus a CUDA backward. SageBwd is our independent reconstruction.}}",
    ]


def toy_table(work: Path, records: list[dict[str, Any]]) -> list[str]:
    rows = [r for r in records if r["mode"] == "toy"]
    if not rows:
        return []
    tasks = ("line", "quadratic", "curve", "trig")
    summary = []
    for method in (*CORE, "fp32", "dense-fa4", "pisa-single", "sagebwd-study"):
        chosen = {r["task"]: r for r in rows if r["method"] == method}
        if chosen:
            summary.append(
                [
                    LABEL[method],
                    *[
                        f"{statistics.mean(batch['r2'] for batch in chosen[t]['held_out']):.4f}"
                        if t in chosen
                        else "---"
                        for t in tasks
                    ],
                    f"{statistics.mean(r['full_step_ms_mean'] for r in chosen.values()):.2f}",
                ]
            )
    fig, axes = plt.subplots(
        2, 2, figsize=(7.0, 3.65), layout="constrained", sharex=True, sharey=False
    )
    for ax, task in zip(axes.flat, tasks, strict=True):
        for method in ("fp32", *CORE):
            row = next((e for e in rows if e["task"] == task and e["method"] == method), None)
            if row is None:
                continue
            losses = np.array(row["losses"])
            width = min(10, len(losses))
            curve = np.convolve(losses, np.ones(width) / width, "valid")
            ax.plot(
                np.arange(width, len(losses) + 1),
                curve,
                label=LABEL[method],
                color=COLORS.get(method, "#888888"),
                lw=1.3,
            )
        ax.set_title(task.title(), loc="left", fontsize=10, fontweight="bold")
        ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.22)
    for ax in axes[-1, :]:
        ax.set_xlabel("Optimizer step")
    for ax in axes[:, 0]:
        ax.set_ylabel("Training MSE")
    axes[0, 0].legend(loc="best", fontsize=7.5, frameon=False)
    fig.savefig(work / "toys.pdf")
    plt.close(fig)
    fits = {
        (r["method"], r["task"]): statistics.mean(x["r2"] for x in r["held_out"]) for r in rows
    }
    trial_summary = ""
    if all((m, t) in fits for m in ("fp32", "vc") for t in tasks):
        min_r2 = min(fits["vc", t] for t in tasks)
        max_diff = max(abs(fits["vc", t] - fits["fp32", t]) for t in tasks)
        trial_summary = f"Across these four fresh-point tests, VC reached a minimum held-out $R^2$ of {min_r2:.5f}. Its largest absolute $R^2$ gap from the FP32 control was {max_diff:.5f}. These small scalar learning problems check gradient usability before extending the comparison to a pretrained diffusion model."
    return [
        r"\newpage\secname{Four regression problems}",
        r"The targets were $2x-1$, $x^2+x$, $\sin(3x)+0.5x$, and $\sin(2x)+\cos(3x)$ on $[-2,2]$. Each of 250 steps used 512 freshly drawn points. Warmup used three backward passes without updates.",
        table(["Method", "Line", "Quadratic", "Curve", "Trig", "ms/step"], summary),
        r"\figcap{Held-out $R^2$ by task. The final column averages full-step latency across the measured tasks. Curves below use a ten-step rolling mean of training loss.}",
        trial_summary,
        r"\includegraphics[width=\linewidth]{toys.pdf}",
    ]


def qwen_panels(work: Path, folder: Path) -> list[str]:
    expected = (
        "loss-curves.png",
        "final-samples.png",
        "summary.csv",
        "matched-inputs.json",
        "checkpoint-image-scores.json",
    )
    assert all((folder / f).is_file() for f in expected)
    with (folder / "summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4 and len({r["method"] for r in rows}) == 4
    cfg = read(folder / "matched-inputs.json")
    checkpoints = read(folder / "checkpoint-image-scores.json")
    steps = cfg["checkpoint_steps"]
    sampled = []
    for method in CORE:
        samples = checkpoints[method]
        assert [s["step"] for s in samples] == steps
        sampled.append([LABEL[method], *[f"{s['psnr_db']:.2f}" for s in samples]])
    for name in expected[:2]:
        (work / name).write_bytes((folder / name).read_bytes())
    by_step = read_paired(folder / "loss-per-step.csv", cfg["requested_steps"])
    bins = noise_strata(by_step, cfg["requested_steps"])
    noise_table = []
    for group in bins:
        arms = group["methods"]
        noise_table.append(
            [
                f"{group['lower']:.2f}--{group['upper']:.2f}",
                group["count"],
                f"{arms['fa2']['median_loss']:.3f}",
                f"{arms['pisa-fa4']['median_loss']:.3f}",
                *[
                    f"{arms[m]['median_paired_ratio_to_fa2']:.3f}"
                    for m in ("vc", "sparse-fa4", "pisa-fa4")
                ],
            ]
        )
    label_to_method = {
        "Dense FA2": "fa2",
        "Sparse (FA4)": "sparse-fa4",
        "PiSA (FA4)": "pisa-fa4",
        "VC-Attention": "vc",
    }
    for item in rows:
        arm = label_to_method[item["method"]]
        assert sum(b["methods"][arm]["own_history_excursions"] for b in bins) == int(
            item["loss_excursion_count"]
        )
        assert sum(b["methods"][arm]["steps_above_3x_matched_fa2"] for b in bins) == int(
            item["steps_over_3x_matched_fa2"]
        )
    raw_ratios = {}
    for method in CORE:
        ratios = []
        for step in range(1, cfg["requested_steps"] + 1):
            v, f = by_step[method, step], by_step["fa2", step]
            assert (v["sigma"], v["noise_sha256"]) == (f["sigma"], f["noise_sha256"])
            ratios.append(float(v["loss"]) / float(f["loss"]))
        raw_ratios[
            {
                "fa2": "Dense FA2",
                "sparse-fa4": "Sparse (FA4)",
                "pisa-fa4": "PiSA (FA4)",
                "vc": "VC-Attention",
            }[method]
        ] = statistics.median(ratios)
    assert all(
        abs(raw_ratios[r["method"]] - float(r["median_step_loss_ratio_to_matched_fa2"])) < 1e-12
        for r in rows
    )
    vals = [
        [
            r["method"],
            f"{float(r['mean_final_20_loss']):.5f}",
            f"{float(r['final_image_psnr_db']):.2f}",
            f"{float(r['training_seconds']) / 60:.1f}",
            f"{raw_ratios[r['method']]:.3f}",
            r["steps_over_3x_matched_fa2"],
        ]
        for r in rows
    ]
    return [
        r"\secname{What happened over 1,000 updates}",
        f"We trained {cfg['trainable_parameters']:,} low-rank adapter parameters per arm for {cfg['requested_steps']:,} optimizer steps in the pretrained transformer. Its {cfg['text_tokens']} text tokens and {cfg['image_tokens']:,} image tokens form one joint sequence. The requested 25\\% sparse fraction retains two of nine key chunks. The four recorded trajectories share the same initial adapter hash, conditioning, target latents and sequence of noise/timesteps. We used rank {cfg['lora_rank']} adapters, AdamW at learning rate {cfg['learning_rate']:.4f} with zero weight decay and gradient clipping at {cfg['gradient_clip_norm']:.1f}. The sampled noise fraction was uniform on [0.02, 0.98]. Training used seed {cfg['seed']} and {cfg['sample_steps']}-step decoding used seed {cfg['fixed_sampling_seed']}.",
        table(
            [
                "Method",
                "Last 20 loss",
                "PSNR (dB)",
                "Train (min)",
                "Median ratio",
                r"$>3\times$ FA2",
            ],
            vals,
        ),
        r"\figcap{Median ratio is $\mathrm{median}_{t=1}^{1000}(L_{m,t}/L_{\mathrm{FA2},t})$. The last column counts ratios above three. Both use identical noise and timesteps. The VC row gives 1.033. We recomputed it from the \href{https://github.com/Jurgis659/TinyML-project/blob/f71a3d9/benchmarks/results/proposal-study/qwen/summary/loss-per-step.csv}{per-step CSV} and checked it against the VC-Attention row, \texttt{median\_step\_loss\_ratio\_to\_matched\_fa2}, in the \href{https://github.com/Jurgis659/TinyML-project/blob/f71a3d9/benchmarks/results/proposal-study/qwen/summary/summary.csv}{summary CSV}.}",
        r"\subname{Looking at the same difficult timestep}",
        f"At step 759 the noise fraction was {float(by_step['fa2', 759]['sigma']):.3f}. FA2's loss jumped to {float(by_step['fa2', 759]['loss']):.3f} and VC's to {float(by_step['vc', 759]['loss']):.3f}. Both points look alarming in isolation. FA2 was more than 20 times its own preceding 20-step median, while VC was about 18 times its median. Yet VC and FA2 differed by less than one percent on the identical draw. This is why we retained the noise hash for each step and compared paired losses as well as the images.",
        r"\includegraphics[width=\linewidth]{loss-curves.png}",
        r"\figcap{Identical scheduled noise across arms. Faint traces show individual steps and solid curves show the rolling mean.}",
        r"\subname{Where the excursions occurred}",
        r"Was step 759 unusual because of VC or because of the denoising task at that step? Training feeds the model $(1-\sigma)z_0+\sigma\epsilon$ and asks it to predict $\epsilon-z_0$. We split the recorded $\sigma$ draws into four equal-width ranges across the sampling interval $[0.02,0.98]$. This was a post hoc description of the existing run. The first three ranges exclude the right endpoint. Every method contributes the same steps to a given row.",
        table(
            [r"$\sigma$", "Steps", "FA2 loss", "PiSA loss", "VC/FA2", "Sparse/FA2", "PiSA/FA2"],
            noise_table,
        ),
        r"\figcap{Loss columns are within-bin medians. Ratio columns are medians of per-step ratios on identical draws. All 1,000 steps are included.}",
        r"Each step used a fresh noise vector and noise fraction, shared by all four methods. In the lowest noise range, $0.02\leq\sigma<0.26$, we counted 187 of FA2's 197 large excursions and 185 of VC's 193. An excursion here means a loss above three times that method's median over its previous 20 updates. We excluded the first 20 updates from those counts. On the same low-noise steps the median paired VC/FA2 loss ratio was 1.0045. Thus a jump relative to a method's own recent history could coincide with a close match to the control on that draw. PiSA had zero such excursions, yet its median loss stayed near 1.06 while FA2's median fell from 0.228 in the lowest bin to 0.026 in the highest. PiSA's median paired ratio reached 40.90 in the highest bin, and colored speckles remained across its final portrait. These counts describe one noise schedule and one target. \href{https://github.com/Jurgis659/TinyML-project/blob/proposal/validated-study-and-poster/docs/report/paired_noise.py}{Analysis code}.",
        r"\subname{Fixed-seed Qwen-Image samples}",
        table(["Method", *[str(n) for n in steps]], sampled),
        r"\figcap{Target PSNR in dB at each saved optimizer step. At step zero each attention operator already runs during sampling. PiSA's slow improvement to 11.01 dB and its persistently high matched-step losses indicate poor target reconstruction under this schedule.}",
        r"\noindent\begin{minipage}{\linewidth}\centering\includegraphics[width=\linewidth]{final-samples.png}\par\raggedright\figcap{Final decoded samples and the original target image. A single sampling seed and shared scheduler settings are used across methods. The repository provides the seven-checkpoint contact sheet.}\end{minipage}\par",
    ]


def main() -> None:
    os.environ.setdefault("SOURCE_DATE_EPOCH", "1796083200")  # Study date, stable figure metadata.
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data",
        action="append",
        type=Path,
        default=[],
        help="Audited study output directory; repeat for separate runs",
    )
    p.add_argument(
        "--qwen-summary", type=Path, help="Output from benchmarks/qwen_image/summarize.py"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--final",
        action="store_true",
        help="Build the final copy after review of all four matched Qwen runs",
    )
    args = p.parse_args()
    records = load_sweeps(args.data or [ROOT / "benchmarks/results/proposal-study"])
    default_qwen = ROOT / "benchmarks/results/proposal-study/qwen/summary"
    if args.qwen_summary is None and (default_qwen / "summary.csv").is_file():
        args.qwen_summary = default_qwen
    if args.final and (
        args.qwen_summary is None or not (HERE / "qwen-observations.tex").is_file()
    ):
        p.error(
            "The final copy needs the verified four-method summary and observations on its decoded samples."
        )
    dest = args.output.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        work = Path(t)
        (work / "report.tex").write_bytes((HERE / "report.tex").read_bytes())
        shutil.copyfile(HERE / "neurips_2026.sty", work / "neurips_2026.sty")
        shutil.copyfile(HERE / "contributions.tex", work / "contributions.tex")
        shutil.copyfile(ROOT / "benchmarks/qwen_study_inputs/target.png", work / "qwen-target.png")
        pilot(work)
        qwen_scaling(work)
        kernel_checks(work)
        stage = "PROJECT REPORT" if args.final else "WORKING VERSION"
        emit(work, "stage", r"\newcommand{\reportstage}{" + stage + "}")
        report_abstract = "The proposal's final task is four-way Qwen-Image memorization."
        interpretation = "The high-precision implementation and directional tests establish the local surrogate's behavior on the tested inputs. The coordinate pilot establishes that PiSA and FA4 can train a small regressor."
        timings = {
            r["method"]: r
            for r in records
            if r["mode"] == "timing"
            and r["shape_bshd"][1] == 8192
            and r["method"] in ("fa2", "vc")
        }
        cap = [
            r
            for r in records
            if r["mode"] == "numerics" and r["method"] == "vc" and "metadata" in r["input_source"]
        ]
        if cap and len(timings) == 2:
            c = cap[0]["comparisons"]
            error = 100 * c["out"]["kernel_vs_dense_fp64"]["rrmse"]
            rule = 100 * max(z["kernel_vs_surrogate_fp64"]["rrmse"] for z in c.values())
            vc = timings["vc"]["timing"]["backward"]["median_us"] / 1000
            fa = timings["fa2"]["timing"]["backward"]["median_us"] / 1000
            report_abstract = f"On activations taken from a real Qwen layer, the GPU output and gradients deviated from our FP64 rule by at most {rule:.2f}\\%. The VC output differed from ordinary dense attention by {error:.2f}\\%. At 8,192 tokens and two heads of width 128, VC took {vc:.2f} ms for backward on a B200. FA2 took {fa:.2f} ms."
            interpretation = f"For this version we would use dense FA2 if the goal were to finish the portrait fit quickly. At 8,192 tokens on two heads, our backward alone took {vc / fa:.2f} times the FA2 time. Dense Q/K, value grouping, exact mass restoration and decoded BF16 tensor-core products all remain in our prototype. A profiler or a timing ablation would be needed to assign that whole gap to any one of them. The gradient checks tell us precisely which rule the CUDA code implemented. They say less about what that rule costs or what a diffusion model learns under it."

        if args.qwen_summary:
            with (args.qwen_summary / "summary.csv").open() as stream:
                qwen = {r["method"]: r for r in csv.DictReader(stream)}
            assert set(qwen) == {"Dense FA2", "Sparse (FA4)", "PiSA (FA4)", "VC-Attention"}
            v, f = qwen["VC-Attention"], qwen["Dense FA2"]
            report_abstract = (
                f"After 1,000 matched fine-tuning steps, VC recovered the target at {float(v['final_image_psnr_db']):.2f} dB PSNR. Dense FA2 reached {float(f['final_image_psnr_db']):.2f} dB and finished sooner. "
                + report_abstract
            )
            interpretation += f" For Qwen, compare the final 20 losses first: VC averaged {float(v['final_20_relative_to_fa2']):.3f} times the dense value. Across the whole run its median per-step ratio was {float(v['median_step_loss_ratio_to_matched_fa2']):.3f} on exactly matched draws. All four jobs completed with finite losses and gradients. The synchronized VC training time was {float(v['training_seconds']) / float(f['training_seconds']):.2f} times FA2's on separate B200 hosts. We can learn this one portrait with the proposed backward. We have yet to establish the same result on another prompt, a different seed, or a faster native FP8 implementation."

        emit(work, "abstractresults", report_abstract)
        parts = numerical_table(records)
        if parts:
            parts = [r"\newpage\secname{Numerical results}", *parts]
        parts += timing_plot(work, records) + toy_table(work, records)
        qwen_text = []
        if args.qwen_summary:
            qwen_text = qwen_panels(work, args.qwen_summary)
            visual = HERE / "qwen-observations.tex"
            if visual.is_file():
                qwen_text.append(visual.read_text())
        emit(work, "qwenresults", "\n".join(qwen_text))
        emit(work, "studyresults", "\n".join(parts).replace(r"\newpage", ""))
        if not args.qwen_summary:
            interpretation += " A conclusion about the final memorization task awaits the four matched Qwen-Image loss records and decoded outputs."
        emit(work, "conclusion", interpretation)
        environment = os.environ.copy()
        if (HERE / ".texlocal").is_dir():
            environment["TEXINPUTS"] = (
                str(HERE / ".texlocal") + os.pathsep + environment.get("TEXINPUTS", "")
            )
        pdflatex = shutil.which("pdflatex")
        if pdflatex is None:
            raise RuntimeError("Install TeX Live pdflatex to build the report")
        built = subprocess.run(  # noqa: S603 -- fixed local TeX command, shell escape disabled
            [
                pdflatex,
                "-no-shell-escape",
                "-halt-on-error",
                "-interaction=nonstopmode",
                "report.tex",
            ],
            cwd=work,
            env=environment,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=120,
        )
        if built.returncode:
            raise RuntimeError(built.stdout[-1700:])
        assert "Output written on report.pdf" in built.stdout
        dest.write_bytes((work / "report.pdf").read_bytes())


if __name__ == "__main__":
    main()
