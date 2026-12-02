import hashlib
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .methods import (
    SAGE,
    SPARSE,
    attention,
    dense_reference,
    fixed_choices,
    synchronize,
    synthetic,
)


def read_fixture(path, device, heads, seed):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    metadata = blob["metadata"]
    assert metadata["model"] == "Qwen/Qwen-Image" and metadata["model_revision"]
    assert metadata["step"] == 0 and metadata["layer"] >= 0
    tensors = [blob[key][:, :, :heads, :].contiguous() for key in ("q", "k", "v")]
    assert len(metadata["selected_indices"]) == tensors[0].shape[1] <= metadata["unmasked_tokens"]
    assert tensors[0].ndim == 4 and tensors[0].shape[-1] == 128
    assert all(t.shape == tensors[0].shape and t.dtype == torch.bfloat16 for t in tensors)
    gen = torch.Generator().manual_seed(seed)
    upstream = torch.randn(tensors[0].shape, generator=gen).to(torch.bfloat16)
    # All three tensors must be real pretrained, post-processing activations. An upstream
    # vector drawn independently tests the Jacobian on those activations.
    source = {
        "fixture_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "metadata": metadata,
        "upstream": "Seeded synthetic vector on captured Q, K and V.",
    }
    return [t.to(device) for t in (*tensors, upstream)], source


def value_and_grad(fn, tensors, dtype):
    q, k, v = [t.detach().to(dtype).requires_grad_() for t in tensors[:3]]
    out = fn(q, k, v)
    grads = torch.autograd.grad(out, (q, k, v), tensors[3].to(out.dtype))
    results = dict(zip(("out", "dq", "dk", "dv"), (out.detach(), *grads), strict=True))
    assert all(t.shape == q.shape and torch.isfinite(t).all() for t in results.values())
    return results


def distances(actual, expected):
    x, ref = actual.double().reshape(-1), expected.double().reshape(-1)
    denom = ref.norm()
    assert denom > 0
    return {
        "rrmse": ((x - ref).norm() / denom).item(),
        "cosine": F.cosine_similarity(x, ref, dim=0).item(),
        "max_abs": (x - ref).abs().max().item(),
    }


def numerical_result(method, density, inputs):
    q, k, v = inputs[:3]
    choices = fixed_choices(method, q, k, v, density)
    fn = attention(method, density, choices=choices)
    if method == SAGE:
        from nunchux.attnbwd.backends.sagebwd_oracle import sagebwd_reference_vjp

        refs = []
        for dtype in (torch.float64, torch.float32):
            out, grads = sagebwd_reference_vjp(*inputs, accumulation_dtype=dtype)
            tensors = (out, *grads)
            if dtype == torch.float32:
                tensors = tuple(x.to(torch.bfloat16) for x in tensors)
            refs.append(dict(zip(("out", "dq", "dk", "dv"), tensors, strict=True)))
        truth, floor = refs
    else:
        ref_fn = attention(method, density, reference=True, choices=choices)
        truth = value_and_grad(ref_fn, inputs, torch.float64)
        # BF16 matmuls mimic a plain tensor-core implementation. Reference
        # normalization and online softmax accumulators retain their stated precision.
        with torch.autocast(device_type=q.device.type, dtype=torch.bfloat16):
            floor = value_and_grad(ref_fn, inputs, torch.bfloat16)
    dense = value_and_grad(dense_reference, inputs, torch.float64)
    got = value_and_grad(fn, inputs, torch.bfloat16)
    repeat = value_and_grad(attention(method, density), inputs, torch.bfloat16)
    repeat_again = value_and_grad(attention(method, density), inputs, torch.bfloat16)
    comparisons = {}
    for name in got:
        fidelity = distances(got[name], truth[name])
        lower_precision = distances(floor[name], truth[name])
        denom = lower_precision["rrmse"]
        comparisons[name] = {
            "kernel_vs_surrogate_fp64": fidelity,
            "plain_bf16_vs_surrogate_fp64": lower_precision,
            "rrmse_over_bf16_floor": fidelity["rrmse"] / denom if denom else None,
            "kernel_vs_dense_fp64": distances(got[name], dense[name]),
            "automatic_choices_match_fixed": torch.equal(repeat[name], got[name]),
            "two_automatic_runs_bitwise_equal": torch.equal(repeat[name], repeat_again[name]),
            "repeat_max_abs": (repeat[name].double() - repeat_again[name].double())
            .abs()
            .max()
            .item(),
        }
    with torch.no_grad():
        logits = (
            q[:, : min(32, q.shape[1])].transpose(1, 2).double()
            @ k.transpose(1, 2).double().transpose(-1, -2)
        ) * q.shape[-1] ** -0.5
        top_probability = logits.softmax(-1).amax(-1).mean().item()
    return {
        "comparisons": comparisons,
        "shape_bshd": list(q.shape),
        "mean_dense_top_probability_first_32_queries": top_probability,
        "floor_definition": (
            "Explicit INT8 surrogate VJP with FP32 accumulation and BF16 boundaries."
            if method == SAGE
            else "BF16 reference tensors and autocast matmuls, with reference normalization/accumulators."
        ),
    }


def measure(call, device, warmup, repetitions):
    for _ in range(warmup):
        call()
    synchronize(device)
    baseline_memory = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    samples = []
    for _ in range(repetitions):
        start = time.perf_counter_ns()
        call()
        synchronize(device)
        samples.append((time.perf_counter_ns() - start) / 1000)
    peak = torch.cuda.max_memory_allocated(device)
    return {
        "wall_us": samples,
        "median_us": statistics.median(samples),
        "pytorch_peak_allocated_bytes": peak,
        "pytorch_extra_peak_bytes": peak - baseline_memory,
    }


def timing_result(method, density, length, args, device):
    assert device.type == "cuda", "Wall-time sweeps require an actual NVIDIA GPU."
    q, k, v, upstream = synthetic("random", length, args.heads, device, args.seed)
    q, k, v = (t.requires_grad_() for t in (q, k, v))
    fn = attention(method, density)

    def forward():
        fn(q, k, v)

    def combined():
        out = fn(q, k, v)
        torch.autograd.grad(out, (q, k, v), upstream)

    # Forward and combined measure selection, sorting, preprocessing and packing
    # performed by each normal call. Backward reuses grad state from its own forward.
    timing = {
        "forward": measure(forward, device, args.warmup, args.repeats),
        "combined": measure(combined, device, args.warmup, args.repeats),
    }
    out = fn(q, k, v)

    def backward():
        torch.autograd.grad(out, (q, k, v), upstream, retain_graph=True)

    timing["backward"] = measure(backward, device, args.warmup, args.repeats)
    return {
        "shape_bshd": list(q.shape),
        "timing": timing,
        "timing_scope": "Synchronized wall time. Forward and combined include preprocessing. "
        "Backward retains a single saved-state graph. Memory is PyTorch allocator only.",
        "warmup": args.warmup,
        "repetitions": args.repeats,
    }


def measurement_cases(args, device):
    for case in args.cases:
        if case == "captured":
            assert args.fixture and args.fixture.is_file(), (
                "Provide an actual pretrained activation fixture."
            )
            tensors, source = read_fixture(args.fixture, device, args.heads, args.seed)
            yield case, tensors[0].shape[1], tensors, source
        else:
            for length in args.lengths:
                yield (
                    case,
                    length,
                    synthetic(case, length, args.heads, device, args.seed),
                    {"case": case},
                )


def densities(method, values):
    return values if method in SPARSE else [1.0]
