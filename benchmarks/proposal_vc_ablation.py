"""Isolate V-Smooth and ExpCast-FP8 on the proposal study's exact Q, K and V fixtures."""

import argparse
import json
import math
from functools import partial
from pathlib import Path

import torch
from torch import Tensor

from benchmarks.study_evaluation.evaluate import distances, read_fixture, value_and_grad
from benchmarks.study_evaluation.methods import dense_reference, synthetic
from nunchux.attnbwd.backends.vc_reference import (
    expcast_weight,
    gather_tokens,
    prepare_values,
    value_permutation,
    vc_attention_reference,
)


def component_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    permutation: Tensor,
    *,
    smooth: bool,
    expcast: bool,
    block: int,
) -> Tensor:
    """Materialize tiles in FP64 while reproducing each tile's online-max scaling."""
    if smooth:
        k = gather_tokens(k, permutation)
        residual, means = prepare_values(v, permutation, block)
    else:
        residual, means = v, torch.zeros_like(v)
    scores = torch.matmul(q.transpose(1, 2), k.transpose(1, 2).mT) / math.sqrt(q.shape[-1])
    probabilities = scores.softmax(-1)
    residual_weights = probabilities
    if expcast:
        # Every tile uses its prefix maximum. Rebase its decoded weights into global LSE.
        score_tiles = scores.split(block, dim=-1)
        maxima = (
            torch.stack([tile.detach().amax(-1) for tile in score_tiles], dim=-1).cummax(-1).values
        )
        maxima = maxima.repeat_interleave(block, dim=-1)[..., : scores.shape[-1]]
        shifted = scores - maxima
        exact = shifted.exp()
        coded = expcast_weight(shifted) + (exact - exact.detach())
        residual_weights = coded * (maxima - torch.logsumexp(scores, -1, keepdim=True)).exp()
    output = residual_weights @ residual.transpose(1, 2) + probabilities @ means.transpose(1, 2)
    return output.transpose(1, 2)


def evaluate_case(inputs: list[Tensor]) -> dict:
    permutation = value_permutation(inputs[2])
    truth = value_and_grad(dense_reference, inputs, torch.float64)
    results = {}
    canonical_difference = {}
    for name, smooth, expcast in (
        ("dense", False, False),
        ("v_smooth", True, False),
        ("expcast", False, True),
        ("both", True, True),
    ):
        forward = partial(
            component_attention, permutation=permutation, smooth=smooth, expcast=expcast, block=128
        )
        actual = value_and_grad(forward, inputs, torch.float64)
        results[name] = {key: distances(actual[key], truth[key]) for key in truth}
        if name == "both":
            canonical = value_and_grad(
                lambda q, k, v: vc_attention_reference(q, k, v, permutation), inputs, torch.float64
            )
            for key in truth:
                torch.testing.assert_close(actual[key], canonical[key], atol=2e-8, rtol=1e-10)
                canonical_difference[key] = distances(actual[key], canonical[key])
    return {"vs_dense_fp64": results, "combined_vs_streaming_reference": canonical_difference}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captured", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=22026)
    args = parser.parse_args()
    torch.set_num_threads(1)
    captured, source = read_fixture(args.captured, "cpu", 2, args.seed)
    length, heads = captured[0].shape[1:3]
    batches = {c: synthetic(c, length, heads, "cpu", args.seed) for c in ("random", "peaked")}
    batches["captured"] = captured
    metadata = source["metadata"]
    report = {
        "seed": args.seed,
        "torch": torch.__version__,
        "device": "cpu",
        "accumulation": "float64",
        "inputs": "BF16 input values promoted to FP64",
        "shape_bshd": list(captured[0].shape),
        "block_size": 128,
        "captured_fixture": {
            "sha256": source["fixture_sha256"],
            **{
                k: metadata[k]
                for k in ("model", "model_revision", "layer", "step", "unmasked_tokens")
            },
            "selection": metadata["selected_indices"],
            "upstream": source["upstream"],
        },
        "conditions": {
            "dense": "Original token order, exact weights and unquantized values.",
            "v_smooth": "Grouped E4M3 block residuals and exact weights.",
            "expcast": "Original order, raw values, ExpCast numerator, exact denominator.",
            "both": "ExpCast on grouped E4M3 residuals, exact block-mean mass and denominator.",
        },
        "cases": {name: evaluate_case(tensors) for name, tensors in batches.items()},
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for case, data in report["cases"].items():
        print(
            case,
            {
                name: round(metrics["out"]["rrmse"], 7)
                for name, metrics in data["vs_dense_fp64"].items()
            },
        )


if __name__ == "__main__":
    main()
