# Backends

Every backend is a class with a `Capabilities` record; `explain(q, k, v)` renders the
verdict per backend for one call. This page is the same information in prose.

## Matrix

| name | kinds | arches | head dims | dtypes | causal | block-sparse | GQA | deterministic | extras | requires |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fa4` | fwd, bwd | 90, 100, 103, 120 | 64, 96, 128, 192, 256 | bf16, fp16 | yes | yes (not on 12x, not with causal) | yes | yes (not on 12x) | `block_mask`, `folded` | `flash_attn.cute.interface` |
| `triton` | bwd | any CUDA | 128 | bf16 | no | no | no | yes (no atomics) | `folded`, `p_byte`, `beta`, `rowmax`, `preprocess` | `triton` |
| `sdpa` | fwd, bwd | any CUDA | multiples of 8 up to 256 | bf16, fp16 | yes | no | yes | no | | torch |
| `reference` | fwd, bwd | any device | any | bf16, fp16, fp32, fp64 | yes | no | yes | yes | | torch |
| `pisa` | coupled | 100, 103 | 128 | bf16 | no | own gate | no | no | `density`, `order`, `kept`, `protected_ranges`, `chunk_stats` | nunchux-omni PiSA kernels, `flash_attn.cute.interface` |
| `cuda` | bwd (never auto) | 90, 100, 103, 120 | 128 | bf16 | | | | | | the compiled `nunchux.attnbwd._C` |

Priority for `auto` (backward): `fa4 > triton > sdpa > reference` on sm90/100/103/120,
`sdpa > triton > reference` on other CUDA devices, `reference` on the CPU. Forward:
`fa4 > sdpa > reference`, then `sdpa > reference`, then `reference`.

## `fa4`

`flash_attn.cute.interface.flash_attn_func(..., return_lse=True)` for the forward and
`_flash_attn_bwd(q, k, v, out, dout, lse, softmax_scale, causal, deterministic,
block_sparse_tensors)` for the backward, called directly with the saved tuple so it can
serve a forward from any other backend.

Block sparsity: pass `block_mask`, a bool tensor `[nq, nkv]` or `[B, H, nq, nkv]` over
(256 x 128) blocks, True = attend. Kept blocks go on FA4's "full" list (no per-token
masking inside a kept block) and the transposed pattern is built for the backward. KV
blocks no query tile attends come back with exactly zero dk/dv.

Workaround, flash-attn 4.0.0b25: the SM100 sparse backward corrupts dk/dv when `seq_q`
is not a multiple of 256. Sparse backwards zero-pad q, out and dout (finite-pad lse) to
a multiple of 256 and slice dq; padded rows have dout = 0 and add nothing.

`folded=True` tells the kernel q already carries `scale * log2(e)` (the MXFP8 mode) and
makes it apply `1/log2(e)`.

The first cute-DSL compile per signature is serialised behind a lock (the JIT is not
thread-safe); later calls run without it.

Verified: dense S in {1024, 2091, 4224} at the bf16 floor; band and random block
patterns at the same lengths (the padded path); lse in nats against the reference;
backward from a reference forward.

## `triton`

The MXFP8 core backward: three Triton kernels (preprocess `D = rowsum(dO * O)`, the
dK/dV kernel over KV blocks, the dQ kernel over Q blocks) with the semantics of FA4's
`_flash_attn_bwd(..., softmax_scale=1/log2(e))` on operands that carry
`scale * log2(e)`. Wrapped as `torch.library.custom_op("nunchux_attnbwd::triton_bwd")`
with a fake so `torch.compile` traces it. No atomics: bit-identical run to run.

Plain bf16 mode (`attention(..., bwd_backend="triton")`) folds `q * scale * log2(e)`
into bf16 before the kernel and scales dq back, one extra rounding FA4 does not make;
`dq`/`dk` therefore sit at bf16 output-rounding distance from FA4 on the same inputs
(relative L2 about 3e-3) while `dv` is identical.

MXFP8 extras: `p_byte=True` recomputes the byte-estimated P (`code = clip(round(8 (u -
sc) + 56 + beta))`, `beta = -0.35`) for the `dV = P^T dO` product only, using the saved
`rowmax`; `dS` always uses the exact P. `preprocess="cuda"` uses the extension's
`bwd_preprocess` kernel for D (the default `auto` does when the extension is present).

Limits in v1: head_dim 128, square, non-causal, no GQA.

Verified: plain mode at the floor for S in {1024, 2091, 4224}; against FA4 on identical
inputs; deterministic; MXFP8 mode over `(p_mode, d_from, p_byte)` in {exact, byte, mx}
against autograd of the fake-quantised reference; `dv` bit-identical to FA4 with exact
P; opcheck and a `torch.compile` smoke.

## `sdpa`

`aten._scaled_dot_product_flash_attention` for the forward (lse in nats) and
`aten._scaled_dot_product_flash_attention_backward` for the backward, so it too can
consume a forward from another backend. Any CUDA architecture torch's flash kernel
supports. Verified on sm103: dense and causal, GQA, backward from a reference forward
(relative L2 against autograd about 3e-3).

## `reference`

The fp32 closed form (`P = exp(S - lse)`, `dV = P^T dO`, `dP = dO V^T`, `dS = P (dP -
D)`, `dQ = scale dS K`, `dK = scale dS^T Q`), fp64 for fp64 inputs, causal with
bottom-right alignment, GQA by head expansion and reduction. Materialises `S x S`; the
oracle every other backend is measured against.

## `pisa`

Coupled. See `docs/design.md` section 6. Extras: `density` (gate density, default 0.5),
`order` (1 or 2, default 2), `kept` (int32 `[B*H, Tq, NS]` chunk ids per 256-row query
tile, overrides the gate), `protected_ranges` (token ranges the gate always keeps),
`chunk_stats` (backward only). Needs nunchux-omni's PiSA kernels and FA4; SM100/103;
head_dim 128; square; non-causal.

Verified (from the omni venv, `make test-pisa`): the kernel path is the gradient of its
own forward at the bf16 floor for S in {2091, 4224}, densities {0.2, 0.5}, orders
{1, 2}; density 1.0 reproduces FA4 dense bit for bit in out/dk/dv; the decoupled
backward matches the Function; the fp64 reference passes its closed-form-vs-autograd,
all-kept-equals-dense and gradcheck tests on the CPU.

## `cuda`

The in-repo extension's backend. In v1 it reports "full CUDA attention backward not
built yet" for every call and is never auto-selected; its two kernels
(`ops.bwd_preprocess`, `ops.mxfp8_decode`) are used by the Triton backend and the
MXFP8 mode. `list_backends()` shows whether the extension loaded and, if not, why
(`EXT_ERROR`).

## Environment

| variable | effect |
| --- | --- |
| `NUNCHUX_ATTNBWD_BACKEND` | default backward backend name for the process |
| `NUNCHUX_ATTNBWD_FWD_BACKEND` | default forward backend name |
| `NUNCHUX_ATTNBWD_REQUIRE_EXT=1` | fail at import if the extension is missing |
| `NUNCHUX_ATTNBWD_CUDA=auto\|1\|0` | build the extension (install time) |
| `NUNCHUX_INSTALL_MODE=FAST\|ALL`, `NUNCHUX_BUILD_WHEELS=1`, `NUNCHUX_ATTNBWD_ARCH_SPECIFIC=1` | arch selection (install time) |
| `PYTHON_GIL=0` | keep the GIL off on 3.14t when triton/cutlass load |
