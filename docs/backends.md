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
| `pisa` | coupled | 100, 103 | 128 | bf16 | no | own gate | no | no (`engine="triton"`: yes) | `density`, `order`, `kept`, `protected_ranges`, `chunk_stats`, `engine`, `p_byte` | nunchux-omni PiSA kernels, `flash_attn.cute.interface` |
| `pisa_triton` | bwd (never auto) | any CUDA | 128 | bf16 | no | PiSA keep set | no | yes (no atomics) | `kept`, `order`, `chunk_stats`, `folded`, `p_byte`, `beta`, `rowmax`, `preprocess`, `density`, `protected_ranges` | `triton` |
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
`chunk_stats` (backward only), `engine` and `p_byte` (below). Needs nunchux-omni's PiSA
kernels and FA4; SM100/103; head_dim 128; square; non-causal.

Verified (from the omni venv, `make test-pisa`): the kernel path is the gradient of its
own forward at the bf16 floor for S in {2091, 4224}, densities {0.2, 0.5}, orders
{1, 2}; density 1.0 reproduces FA4 dense bit for bit in out/dk/dv; the decoupled
backward matches the Function; the fp64 reference passes its closed-form-vs-autograd,
all-kept-equals-dense and gradcheck tests on the CPU.

`engine="triton"` (default `"fa4"`) runs the backward through `pisa_triton` below with
the forward's keep set and chunk statistics (`vbar = vc / L`); the forward is unchanged.
`p_byte=True` (that engine only; `engine="fa4"` rejects it at the `attention()` call)
uses the byte-estimated P in the exact half's `dv` product. The byte grid is taken
relative to the merged lse, not the forward's row max, because no PiSA forward exposes
one; `dq` and `dk` are untouched and `dv` moves by a few percent (the Triton backend
warns about the missing `rowmax`).

## `pisa_triton`

The PiSA backward as Triton kernels, reachable by name only (never `auto`), for a
forward that produced the FINAL output and the MERGED lse with a keep set `kept` (int32
`[B*H, Tq, NS]`, chunk ids per 256-row query tile, a stop-gradient). The math is
`backends/_pisa_reference.pisa_backward`: the exact block-sparse half on the kept
128-row chunks plus one virtual token per skipped chunk (logit `scale q.kc_j + log L_j`,
value `vbar_j`) and, for `order=2`, the Taylor term through `h`. Six launches, no
atomics, no `[B, S, H, D]` fp32 temporaries:

1. preprocess `D = rowsum(dO * O)` (the Triton kernel or the extension's, `preprocess=`);
2. keep-set metadata, one launch: per chunk the ascending list of tiles that keep it
   (a match-and-cumsum, no argsort) and a cleaned copy of `kept` with out-of-range and
   repeated ids set to -1;
3. dQ over Q blocks (64 rows): the tile's kept chunks exactly (128-row tiles, a fixed
   trip count of `NS`, the next id prefetched one iteration ahead so the loads pipeline), then
   every other chunk as a virtual token in blocks of 64 chunks; emits
   `gamma_i = sum_j Pt_ij` and the order-2 row term;
4. `dh = (scale / S) (gamma q)^T dO` per head (a torch bmm, order 2 only);
5. the virtual-token dK/dV (`dkc`, `dvbar` per chunk), the dense dK/dV kernel with
   `K := kc, V := vbar`, its Q loop split over programs (512 rows each) with the
   partials summed in a fixed order by the next kernel;
6. dK/dV over 128-row chunks: the exact half over the tiles that keep the chunk, then
   the scatter epilogue `dkc / L + (v - vbar) dh^T`, `dvbar / L + (k - kc) dh`. Programs
   take the (head, chunk) pairs most-tiles-first (a stable sort of the counts), which
   removes the load-imbalance tail of uneven keep sets without changing any program's
   reduction order.

Base-2 softmax as in `triton`; `folded=True` takes `q_hat = q * scale * log2(e)` (the
MXFP8 mode), `p_byte`/`beta`/`rowmax` apply the byte-estimated P to the exact half's
`dv` product. `chunk_stats=(kc, vbar, h)` (as `_pisa_reference.chunk_stats`) skips the
recomputation; without it one Triton launch computes the means in fp32 and `h` from
tf32 dots of the fp32-centred rows (ten times closer to the fp32 reference than the
bf16 eager computation). Wrapped as
`torch.library.custom_op("nunchux_attnbwd::pisa_triton_bwd")` with a fake. With every
chunk kept the virtual half contributes exact zeros and `dv` is bit-identical to
`triton_core_backward` on the same operands.

Tiles: 64 x 128 (Q x KV), 8 warps, 2 stages for the dQ and virtual dK/dV kernels and 3
for the exact dK/dV kernel (`num_stages + 1`, capped at 3; 128 x 128 tiles and a third
stage on dQ exhaust shared memory on sm_103); blocks of 64 chunks in the virtual half
(32 makes the dots ineligible for MMAv5).

Limits in v1: head_dim 128, square, non-causal, no GQA, S must have `ceil(S/256)` tiles
in `kept` (uniform `NS`).

Verified: the gradient of the fp32 reference forward with the same keep set at the
bf16 floor (ratios at most 1.0) for S in {1024, 2091}, orders {1, 2}, `NS` in {2, 6};
density 1.0 `dv` bit-identical to the dense Triton backward; deterministic; padding
and duplicate `kept` entries change nothing; `folded` and `p_byte` against their
torch models; opcheck and a `torch.compile` smoke.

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
