"""Compare the independent SageBwd reconstruction, its scalar-equation oracle and dense attention."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from nunchux.attnbwd.backends.sagebwd_oracle import sagebwd_reference_vjp


def metrics(x, expected):
    x, expected = x.double().flatten(), expected.double().flatten()
    return {
        "abs_max": (x - expected).abs().max().item(),
        "relative_l2": ((x - expected).norm() / expected.norm().clamp_min(1e-30)).item(),
        "cosine": F.cosine_similarity(x, expected, dim=0).item(),
    }


def check(case, gpu, dtype):
    lengths = (97, 121) if case in ("tails", "zero") else (128, 128)
    b, h, d = 1, 2, 64
    torch.manual_seed(1024)
    q, k, v, do = [torch.randn(b, n, h, d).to(dtype) for n in (*lengths, lengths[1], lengths[0])]
    if case == "peaked":
        q *= 4
        k *= 4
    if case == "zero":
        q.zero_()
        k.zero_()
        do.zero_()
    exact_out, exact_grads = sagebwd_reference_vjp(q, k, v, do)
    ref = (exact_out, *exact_grads)
    inputs = [a.double().requires_grad_() for a in (q, k, v)]
    dense = F.scaled_dot_product_attention(*(a.transpose(1, 2) for a in inputs)).transpose(1, 2)
    dense_ref = (dense, *torch.autograd.grad(dense, inputs, do.double()))
    assert all(torch.isfinite(x).all() for x in ref)
    assert torch.allclose(
        exact_grads[1].sum(dim=1), torch.zeros_like(exact_grads[1][:, 0]), atol=1e-9
    )
    if case == "zero":
        assert all(not torch.count_nonzero(g) for g in exact_grads)
        assert torch.allclose(exact_out, exact_out[:, :1].expand_as(exact_out))
    cast_ref = [x.to(dtype).double() for x in ref]
    names = ("out", "dQ", "dK", "dV")
    result = {
        "case": case,
        "storage_dtype": str(dtype),
        "shape_q": list(q.shape),
        "shape_k": list(k.shape),
        "quantization_vs_dense_fp64": {
            key: metrics(x, y) for key, x, y in zip(names, cast_ref, dense_ref, strict=True)
        },
    }
    if gpu:
        from nunchux.attnbwd.backends.sagebwd_reconstruction import sagebwd_reconstruction

        def run():
            x = [a.cuda().requires_grad_() for a in (q, k, v)]
            out = sagebwd_reconstruction(*x)
            return tuple(a.detach().cpu() for a in (out, *torch.autograd.grad(out, x, do.cuda())))

        measured = run()
        result["kernel_vs_reference"] = {
            name: metrics(x, y) for name, x, y in zip(names, measured, cast_ref, strict=True)
        }
        # Rounding near an INT8 bin boundary can flip a quantized entry. Judge aggregate discrepancy.
        assert all(m["relative_l2"] < 0.025 for m in result["kernel_vs_reference"].values()), (
            result
        )
        assert all(torch.equal(x, y) for x, y in zip(measured, run(), strict=True)), (
            "Output or gradient changed across repeats"
        )
        result["bitwise_repeat"] = True
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    gpu = args.device == "cuda"
    result = {
        "implementation": "Independent SageBwd Algorithms 1/2 reconstruction",
        "device": torch.cuda.get_device_name() if gpu else "CPU reference only",
        "torch": torch.__version__,
        "cases": [
            check(case, gpu, dtype)
            for dtype in (torch.bfloat16, torch.float16)
            for case in ("normal", "tails", "peaked", "zero")
        ],
    }
    with args.output.open("x") as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Verified {len(result['cases'])} cases on {result['device']}")


if __name__ == "__main__":
    main()
