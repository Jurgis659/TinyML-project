"""Attention backend selection for the proposal and the later Wispr comparison."""

from functools import partial

import torch

PROPOSAL_METHODS = ("vc", "fa2", "sparse-fa4", "pisa-fa4")
SPARSE = ("sparse-fa4", "pisa-fa4", "pisa-single")
SAGE = "sagebwd-study"
VC_CUDA = "vc-cuda"
VC_CUDA_REUSE = "vc-cuda-reuse"
METHODS = (
    *PROPOSAL_METHODS,
    VC_CUDA,
    VC_CUDA_REUSE,
    "dense-fa4",
    "pisa-single",
    SAGE,
    "fp32",
    "bf16-control",
)


def dense_reference(q, k, v):
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    probabilities = ((q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)).softmax(-1)
    return (probabilities @ v).transpose(1, 2)


def fixed_choices(method, q, k, v, density):
    if method in SPARSE:
        from benchmarks.proposal_baselines import select_kept

        return {"kept": select_kept(q, k, v, density=density)}
    if method == "vc":
        from nunchux.attnbwd.backends.vc_reference import value_permutation

        return {"permutation": value_permutation(v)}
    return {}


def attention(method, density, *, reference=False, choices=None):
    choices = {} if choices is None else choices
    if method in ("fp32", "bf16-control"):
        return dense_reference
    if method == "vc":
        if reference:
            from nunchux.attnbwd.backends.vc_reference import vc_attention_reference as impl
        else:
            from nunchux.attnbwd.backends.vc_triton import vc_attention as impl
        return partial(impl, **choices)
    if method == VC_CUDA:
        # FP8 tensor-core forward and backward; the surrogate is the straight-through graph in fp64.
        # Both sides run the same torch k-means on every call, so they share the value order.
        from nunchux.attnbwd import vc

        return vc.vc_attention_ste if reference else partial(vc.vc_attention, fwd="cuda")
    if method == VC_CUDA_REUSE:
        # The paper's schedule: the grouping of this call site is reused, k-means (CUDA kernels,
        # warm) every fourth call. Its value order is its own, so it has no matched surrogate.
        from nunchux.attnbwd import vc

        assert not reference, "A reused grouping has no matched surrogate."
        return partial(vc.vc_attention, fwd="cuda", grouping=vc.ValueGrouping(kernel=True))
    if method == SAGE:
        from nunchux.attnbwd.backends import sagebwd_reconstruction as sage

        assert not reference, "The SageBwd surrogate uses an explicit VJP oracle."
        return sage.sagebwd_reconstruction
    if method == "dense-fa4":
        if reference:
            return dense_reference
        from flash_attn.cute import flash_attn_func

        def dense_fa4(q, k, v):
            return flash_attn_func(q, k, v, causal=False)[0]

        return dense_fa4
    if method == "pisa-single":
        if reference:
            return attention("pisa-fa4", density, reference=True, choices=choices)
        from benchmarks.proposal_baselines import select_kept
        from examples.regression_fit.run_pisa_cuda import kernel_attention

        run = kernel_attention("pisa_cuda", single_pass=True)

        def pisa_single(q, k, v):
            kept = choices["kept"] if "kept" in choices else select_kept(q, k, v, density=density)
            return run(q, k, v, kept)

        return pisa_single
    assert method in PROPOSAL_METHODS
    from benchmarks.proposal_baselines import baseline_attention, baseline_reference

    impl = baseline_reference if reference else baseline_attention
    return partial(impl, method, density=density, **choices)


def synthetic(case, length, heads, device, seed):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    shape = (1, length, heads, 128)
    values = [torch.randn(shape, generator=gen).to(device, torch.bfloat16) for _ in range(4)]
    if case == "peaked":
        # The matching key is strongly correlated with its query. Check the actual top probability.
        values[1] = (values[0].float() * 1.25).to(torch.bfloat16)
    else:
        assert case == "random"
    return values


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
