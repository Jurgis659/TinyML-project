"""Describe per-method loss on matched noise draws in the one-prompt Qwen experiment."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

METHODS = ("fa2", "sparse-fa4", "pisa-fa4", "vc")
EDGES = (0.02, 0.26, 0.50, 0.74, 0.98)
HISTORY = 20
type Rows = dict[tuple[str, int], dict[str, str]]


def read_paired(path: Path, steps: int) -> Rows:
    rows: Rows = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            key = (row["method"], int(row["step"]))
            if key in rows:
                raise ValueError(f"Duplicate loss row for {key}")
            rows[key] = row
    expected = {(method, step) for method in METHODS for step in range(1, steps + 1)}
    if rows.keys() != expected:
        raise ValueError("Expected one row per backend and optimizer step")
    for (_, step), row in rows.items():
        ref = rows["fa2", step]
        if float(ref["loss"]) <= 0:
            raise ValueError(f"FA2 loss must be positive for the ratio at step {step}")
        if (row["sigma"], row["noise_sha256"]) != (ref["sigma"], ref["noise_sha256"]):
            raise ValueError(f"Unmatched denoising draw at step {step}")
        if not math.isfinite(float(row["loss"])) or float(row["loss"]) < 0:
            raise ValueError(f"Invalid loss at step {step}")
    return rows


def noise_strata(rows: Rows, steps: int) -> list[dict]:
    groups = []
    for lower, upper in zip(EDGES[:-1], EDGES[1:], strict=True):
        selected = []
        for step in range(1, steps + 1):
            sigma = float(rows["fa2", step]["sigma"])
            if lower <= sigma < upper or sigma == EDGES[-1] == upper:
                selected.append(step)
        if not selected:
            raise ValueError(f"Empty noise bin {lower} to {upper}")
        methods = {}
        for method in METHODS:
            losses = [float(rows[method, step]["loss"]) for step in selected]
            ratios = [
                loss / float(rows["fa2", step]["loss"])
                for step, loss in zip(selected, losses, strict=True)
            ]
            excursions = 0
            for step in selected:
                if step <= HISTORY:
                    continue
                history = [float(rows[method, t]["loss"]) for t in range(step - HISTORY, step)]
                excursions += float(rows[method, step]["loss"]) > 3 * statistics.median(history)
            methods[method] = {
                "median_loss": statistics.median(losses),
                "median_paired_ratio_to_fa2": statistics.median(ratios),
                "own_history_excursions": excursions,
                "steps_above_3x_matched_fa2": sum(ratio > 3 for ratio in ratios),
            }
        groups.append({"lower": lower, "upper": upper, "count": len(selected), "methods": methods})
    if sum(row["count"] for row in groups) != steps:
        raise ValueError("Some noise fractions fall outside the training schedule")
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("loss_csv", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = read_paired(args.loss_csv, 1000)
    result = {
        "source_sha256": hashlib.sha256(args.loss_csv.read_bytes()).hexdigest(),
        "scope": "Post hoc description of one prompt and one training seed.",
        "bins": (
            "Four equal-width bins of the specified [0.02, 0.98] noise schedule. "
            "Only the final upper edge is included."
        ),
        "paired_ratio": (
            "Median per-step method loss divided by the matched FA2 loss, "
            "computed after within-step division."
        ),
        "own_history_excursion": (
            "Loss above 3 times the method's previous 20-step median. "
            "The first 20 steps are excluded."
        ),
        "strata": noise_strata(rows, 1000),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
