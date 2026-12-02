"""Check real Triton VC attention against separate FP64 and BF16 training references."""

import argparse
import json
from pathlib import Path

import torch

from nunchux.attnbwd.backends.vc_reference import value_permutation, vc_attention_reference
from nunchux.attnbwd.backends.vc_triton import vc_attention


def run_and_differentiate(function, operands, upstream, permutation, dtype):
    inputs = [operand.to(dtype).detach().requires_grad_() for operand in operands]
    result = function(*inputs, permutation=permutation)
    grads = torch.autograd.grad(result, inputs, upstream.to(dtype))
    return dict(zip(("output", "dQ", "dK", "dV"), (result.detach(), *grads), strict=True))


def metrics(actual, expected):
    a, b = actual.double().flatten(), expected.double().flatten()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return {
        "rrmse": ((a - b).norm() / b.norm().clamp_min(1e-15)).item(),
        "cosine": torch.nn.functional.cosine_similarity(a, b, dim=0).item(),
        "max_absolute_error": (a - b).abs().max().item(),
    }


def check_case(name, batch, queries, keys, heads, width, sharpness, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def sample(tokens):
        return torch.randn(
            batch, tokens, heads, width, generator=generator, device="cuda", dtype=torch.bfloat16
        )

    q, k, v, upstream = sample(queries) * sharpness, sample(keys), sample(keys), sample(queries)
    permutation = value_permutation(v)
    measured = run_and_differentiate(vc_attention, (q, k, v), upstream, permutation, q.dtype)
    repeated = run_and_differentiate(vc_attention, (q, k, v), upstream, permutation, q.dtype)
    oracle = run_and_differentiate(
        vc_attention_reference, (q, k, v), upstream, permutation, torch.float64
    )
    bf16 = run_and_differentiate(vc_attention_reference, (q, k, v), upstream, permutation, q.dtype)
    rows = {}
    for operation in measured:
        error = metrics(measured[operation], oracle[operation])
        floor = metrics(bf16[operation], oracle[operation])
        threshold = max(3 * floor["rrmse"], 5e-4)
        rows[operation] = {
            "against_fp64_surrogate": error,
            "bf16_reference_against_fp64": floor,
            "rrmse_limit": threshold,
            "rrmse_pass": error["rrmse"] <= threshold,
            "repeat_bitwise_identical": torch.equal(measured[operation], repeated[operation]),
        }
    return {
        "case": name,
        "B_NQ_NK_H_D": [batch, queries, keys, heads, width],
        "query_multiplier": sharpness,
        "seed": seed,
        "metrics": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists(), "Choose a new result path"
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = False
    cases = [
        ("one-key-tile", 1, 128, 128, 2, 64, 1.0),
        ("three-partial-tiles", 2, 133, 317, 2, 128, 1.0),
        ("sharply-peaked", 1, 151, 257, 2, 128, 16.0),
    ]
    result = {
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "cases": [check_case(*case, seed=962 + index) for index, case in enumerate(cases)],
    }
    checks = [data for case in result["cases"] for data in case["metrics"].values()]
    result["pass"] = all(row["rrmse_pass"] and row["repeat_bitwise_identical"] for row in checks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        f"{result['gpu']}: {len(cases)} cases and {len(checks)} output/gradient checks, pass={result['pass']}"
    )
    if not result["pass"]:
        raise RuntimeError(f"See numerical errors and BF16 floors in {args.output}")


if __name__ == "__main__":
    main()
