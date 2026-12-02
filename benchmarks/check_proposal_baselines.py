"""Measure each true CUDA baseline against identical fp64 and BF16 fixed-gate references."""

import argparse
import json
import math
import os
from functools import partial
from pathlib import Path

import torch
from proposal_baselines import (
    METHODS,
    _merge_virtual_chunks,
    baseline_attention,
    baseline_reference,
    select_kept,
)
from torch.nn import functional as F

from nunchux.attnbwd.backends import _pisa_reference as ref
from nunchux.attnbwd.backends.fa4 import KV_BLOCK
from nunchux.attnbwd.backends.pisa import kept_to_block_mask


def error_metrics(value, expected):
    measured = value.detach().double().flatten()
    reference = expected.detach().double().flatten()
    denom = reference.norm()
    assert denom > 0 and measured.norm() > 0
    return {
        "rrmse": ((measured - reference).norm() / denom).item(),
        "cosine": F.cosine_similarity(measured, reference, dim=0).item(),
    }


def forward_backward(fn, qkv, upstream, dtype, kept):
    inputs = [x.detach().to(dtype).requires_grad_() for x in qkv]
    output = fn(*inputs, kept=kept)
    gradients = torch.autograd.grad(output, inputs, upstream.to(dtype))
    return (output.detach(), *gradients)


def reference_merge_check(device="cpu"):
    # Last KV chunk has only 13 real rows. Tile 0 selects it; tile 1 skips it.
    # Both directions exercise the correction for chunk cardinality.
    seq, dtype = 269, torch.bfloat16
    rng = torch.Generator(device).manual_seed(22025)
    q, k, v = [
        torch.randn(1, seq, 1, 128, device=device, generator=rng).to(dtype) for _ in range(3)
    ]
    kept = torch.tensor([[[2], [0]]], dtype=torch.int32, device=device)
    mask = kept_to_block_mask(kept, 1, 1, math.ceil(seq / KV_BLOCK))
    token_mask = ref.kept_token_mask(kept, seq, 1)
    scale = q.shape[-1] ** -0.5
    exact, exact_lse = ref.masked_forward(
        q.float(), k.float(), v.float(), scale, token_mask=token_mask
    )
    out, lse, _ = _merge_virtual_chunks(q, k, v, exact, exact_lse, mask, scale)
    oracle, oracle_lse = ref.pisa_forward(q.float(), k.float(), v.float(), kept, scale)
    torch.testing.assert_close(out.float(), oracle.to(dtype).float(), atol=2e-3, rtol=4e-3)
    torch.testing.assert_close(lse, oracle_lse, atol=2e-6, rtol=2e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument(
        "--deterministic-fa2-only",
        action="store_true",
        help="Qualify the native FA2 deterministic dQ reduction separately",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.deterministic_fa2_only:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
    reference_merge_check()
    if args.reference_only:
        print("CPU merge and partial-chunk checks passed.")
        return
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    rng = torch.Generator(device).manual_seed(22025)
    cases = []
    for seq, contrast in [(128, 1.0), (269, 1.0), (512, 1.0), (777, 3.0)]:
        shape = (1, seq, 2, 128)
        q, k, v, upstream = [
            torch.randn(shape, device=device, generator=rng).bfloat16() for _ in range(4)
        ]
        q, k = q * contrast, k * contrast
        qkv = (q, k, v)
        kept = select_kept(q, k, v, density=0.25)
        for method in ("fa2",) if args.deterministic_fa2_only else METHODS:
            fixed_gate = None if method == "fa2" else kept
            impl = partial(baseline_attention, method)
            oracle = partial(baseline_reference, method)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                actual = forward_backward(impl, qkv, upstream, torch.bfloat16, fixed_gate)
            ops = {op.key for op in prof.key_averages()}
            if method == "fa2":
                assert "aten::_scaled_dot_product_flash_attention" in ops
                assert "aten::_scaled_dot_product_flash_attention_backward" in ops
            expected = forward_backward(oracle, qkv, upstream, torch.float64, fixed_gate)
            control = forward_backward(oracle, qkv, upstream, torch.bfloat16, fixed_gate)
            repeat = forward_backward(impl, qkv, upstream, torch.bfloat16, fixed_gate)
            measured = {}
            for name, value, check, truth, reference_bf16 in zip(
                ("out", "dq", "dk", "dv"), actual, repeat, expected, control, strict=True
            ):
                metrics = error_metrics(value, truth)
                assert metrics["rrmse"] < 0.1 and metrics["cosine"] > 0.99, (
                    method,
                    seq,
                    name,
                    metrics,
                )
                measured[name] = {
                    "implementation": metrics,
                    "bf16_control": error_metrics(reference_bf16, truth),
                    "repeat_bitwise_equal": torch.equal(value, check),
                }
            if args.deterministic_fa2_only:
                assert all(m["repeat_bitwise_equal"] for m in measured.values()), (
                    method,
                    seq,
                    measured,
                )
            record = {
                "method": method,
                "length": seq,
                "q_k_amplitude": contrast,
                "measurements": measured,
            }
            cases.append(record)
            print(json.dumps(record, allow_nan=False), flush=True)
    if args.output:
        results = {
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(),
            "seed": 22025,
            "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cases": cases,
        }
        args.output.write_text(json.dumps(results, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
