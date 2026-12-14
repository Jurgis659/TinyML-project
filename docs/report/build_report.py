"""Build the report with LaTeX and render its generated figures and tables."""

# Long LaTeX prose stays readable in one string. Assertions audit trusted local measurements.
# ruff: noqa: E501, S101
import argparse
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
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


def value_tiles(work: Path) -> None:
    """One illustrative value channel before and after the tile means are removed."""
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


def qwen_progress(work: Path) -> None:
    """Fixed-seed samples of the FA4 and VC CUDA fine-tunes, one row per method."""
    runs = ROOT / "benchmarks/results/proposal-study/vc-cuda-kernels/qwen-fa4"
    steps = (0, 100, 500, 1000)
    fig, axes = plt.subplots(2, 5, figsize=(6.5, 2.85), layout="constrained")
    for row, method, label in zip(axes, ("fa4", "vc-cuda"), ("FA4", "VC"), strict=True):
        paths = [runs / method / f"sample-{step:05d}.png" for step in steps]
        titles = [f"Step {step:,}" for step in steps]
        for ax, title, path in zip(
            row, [*titles, "Target"], [*paths, runs / method / "target.png"], strict=True
        ):
            with Image.open(path) as image:
                ax.imshow(image)
            if method == "fa4":
                ax.set_title(title, fontsize=9)
            ax.set(xticks=[], yticks=[], frame_on=False)
        row[0].set_ylabel(label, fontsize=9)
    fig.savefig(work / "qwen-progress.pdf", dpi=220)
    plt.close(fig)


def prototype_checks(work: Path) -> None:
    """The Triton prototype's three-shape preflight and its V-Smooth / ExpCast ablation."""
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
        + f". Each shape generated four comparisons (output and three gradients), for {len(metrics)} in total. All {len(metrics)} repeated bitwise and the largest rRMSE against our FP64 rule was {worst:.3f}\\%. "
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


def main() -> None:
    os.environ.setdefault("SOURCE_DATE_EPOCH", "1796083200")  # Study date, stable figure metadata.
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--final", action="store_true", help="Label the copy as the project report")
    args = p.parse_args()
    dest = args.output.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        work = Path(t)
        for source in ("report.tex", "neurips_2026.sty", "contributions.tex"):
            shutil.copyfile(HERE / source, work / source)
        shutil.copyfile(
            ROOT / "docs/poster/vc-backward-diagram.png", work / "vc-backward-diagram.png"
        )
        stage = "PROJECT REPORT" if args.final else "WORKING VERSION"
        emit(work, "stage", r"\newcommand{\reportstage}{" + stage + "}")
        value_tiles(work)
        qwen_progress(work)
        prototype_checks(work)
        environment = os.environ.copy()
        if (HERE / ".texlocal").is_dir():
            environment["TEXINPUTS"] = (
                str(HERE / ".texlocal") + os.pathsep + environment.get("TEXINPUTS", "")
            )
        pdflatex = shutil.which("pdflatex")
        if pdflatex is None:
            raise RuntimeError("Install TeX Live pdflatex to build the report")
        for _ in range(2):  # the second pass resolves the appendix references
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
