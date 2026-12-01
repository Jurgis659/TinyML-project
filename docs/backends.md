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
| `pisa` | coupled | 100, 103 | 128 | bf16 | no | own gate | no | no (`engine="triton"` / `"cuda"`: yes; `"cuda_single"`: `dk`, `dv` only) | `density`, `order`, `kept`, `protected_ranges`, `chunk_stats`, `engine`, `p_byte` | nunchux-omni PiSA kernels, `flash_attn.cute.interface` |
| `pisa_triton` | bwd (never auto) | any CUDA | 128 | bf16 | no | PiSA keep set | no | yes (no atomics) | `kept`, `order`, `chunk_stats`, `folded`, `p_byte`, `beta`, `rowmax`, `preprocess`, `density`, `protected_ranges` | `triton` |
| `pisa_cuda` | bwd (never auto) | 100, 103 | 128 | bf16 | no | PiSA keep set | no | yes (no atomics); with `single_pass` `dk`, `dv` only | `kept`, `order`, `chunk_stats`, `folded`, `delta`, `v_sum`, `single_pass`, `density`, `protected_ranges` | `_lib/libnunchux_attnbwd_pisa.so` (`make pisa-cuda`) |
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


## `pisa_cuda`

The same backward as `pisa_triton` (same math and rounding points;
`backends/_pisa_reference.pisa_backward` is the definition) written against the Blackwell
tensor core and TMA in `kernels/tcgen05/pisa_bwd.cu`, for sm_100 / sm_103. Reachable by
name only, and as `engine="cuda"` / `engine="cuda_single"` of the coupled `pisa` backend
(arm names `attnbwd:pisa:cuda:...`, `attnbwd:pisa:cuda_single:...`). One host call
launches everything. Two variants.

**Two pass** (the default, `engine="cuda"`): `pisa_triton`'s reduction structure.

1. `bf16(h)` (order 2), and `vbar = bf16(vc / L)` when the caller passes omni's chunk sums
   (`v_sum=True`, what the coupled engines do);
2. dQ, one program per 128 query rows: the tile's kept chunks exactly, every other chunk
   as a virtual token in blocks of 128 chunks; the same program computes the row term
   `rowsum(dO * O)` (unless `delta` is passed), the order-2 row term and its tile's part
   of `dh`;
3. the `dh` reduce (parts summed in tile order, times `scale / S`, to bf16);
4. the virtual-token dK/dV over 512-row query slices (partials summed in slice order by
   the next kernel);
5. dK/dV, one program per chunk: the exact half over the query tiles that keep the chunk,
   then the scatter epilogue.

No atomics, fixed reduction order: two runs are bit-identical, and with every chunk kept
`dv` is bit-identical to `pisa_triton`'s.

**Single pass** (`single_pass=True`, `engine="cuda_single"`): P and dS of a kept block
pair are evaluated once instead of twice. Step 2 keeps only the virtual tokens and writes
the tile's start value of an fp32 `[B*H, S, D]` dQ accumulator; step 5 becomes a program
that, per kept pair, also forms `dq_i = dS^T k` and adds it to the accumulator with TMA
reduce-adds; a last kernel scales and rounds the accumulator to `dq`. Programs that keep
the same query tile add in the order they get there, so:

* `dk` and `dv` are bit-identical to the two-pass kernels (and reproducible);
* `dq` is the same sum in another fp32 order: 1e-5 to 1e-4 relative from the two-pass
  `dq` and between two runs, against a bf16 rounding of 2.5e-3 for the gradient itself.

The training forward is not bit-reproducible either (omni folds `h` with fp32 atomics),
and a dense FA4 backward has the same property in `dq`.

Every tensor-core program has the same shape. It owns 128 rows (its two operand tiles
stay in shared memory) and visits 128-row tile pairs loaded by TMA. Eight warps compute
(`P = exp2(...)`, `G = P (dP - D)`, packed to bf16 as the A operand of the accumulation),
a ninth only issues: one lane the MMAs, one lane the TMA loads. The roles meet through
mbarriers, so the tensor core computes the next item's scores while the threads are
inside the current one. In the single-pass program the packed P goes back to TMEM right
after the softmax, so `dv` runs while the threads compute dS; dS goes to a shared operand
tile (the A operand of `dq` has to be its transpose, which TMEM cannot give); `dq` lands
on the dP columns, and the compute warps take it out between the two phases of the next
item and hand it to the reduce-adds.

Three things about the hardware that the layout follows (all measured here):

* **Shared-memory banks.** A thread stages its TMEM lane's row, 16 bytes at a time. In a
  plain row-major tile the rows are 128 bytes apart, so every lane of a warp hits the
  same four of the 32 banks and a store takes 32 passes instead of four; that also stalls
  the other warps. Every staged tile (bf16 and fp32) therefore uses the 128-byte swizzle
  and is stored through a swizzled tensor map. This made the two-pass kernels 4 to 8%
  faster (14 to 17% with no chunk kept) and took the first single-pass program from 5.8
  to 3.7 us per block pair.
* **Registers.** The assembler allots 168 registers a thread for up to 384 threads and
  128 above. The compute loop needs about 168: forced to 128 it spills and the two-pass
  dK/dV kernel takes 32% longer. So the single pass has no separate reduce warps (FA4
  has four) and `setmaxnreg` cannot help: a program can only move registers between its
  own warps.
* **Reduce-add bandwidth.** Moving a 64 KB dQ tile from shared memory into the
  accumulator takes at least 1.5 us per SM with all 148 SMs busy (6 TB/s), whatever the
  box shape; a plain store takes 1.3 us. FA4 halves this with its 256-row two-CTA tiles
  (one dQ per two block pairs).

The kernels are a torch-free shared library loaded with ctypes (`make pisa-cuda`, or
`scripts/build_pisa_cuda.sh OUT` and `NUNCHUX_ATTNBWD_PISA_CUDA_LIB=OUT`); one build
serves every venv on the host. Not supported: `p_byte` (the byte-estimated P), more than
2048 chunks (S > 262144). A keep row is walked in ascending chunk order whatever order
it was passed in.

### Timing

Measured on an idle B300 (sm_103, 148 SMs) on 2026-12-01, flash-attn 4.0.0b25. Every
column runs on the same bf16 `[B, S, H, 128]` tensors and the same saved forward state
(keep sets from omni's production gate, order 2). GPU time is the sum of the durations
of every kernel a call launches (CUPTI through `torch.profiler`, median of 15); wall is
cuda events around the call (median of 30) and adds host and launch overhead. The GPU
was checked free (no process, 0 MiB) before and after; a second run repeated every GPU
time within 1% and the wall time of the dense and CUDA columns within 2%, while the wall
time of the composite and of the Triton engine moved by up to 20% (host side). SMOKE
grade all the same: the GPUs on this host are shared.

What each column computes:

* dense FA4: the dense attention gradient, FA4's default (`dq` adds race) and
  `deterministic=True` (ordered). Not PiSA's gradient: the reference point for cost.
* FA4 sparse: FA4's block-sparse backward on the same keep set, i.e. the exact half
  alone, without the virtual-chunk compensation. Not a complete PiSA backward.
* the four `pisa` engines: the complete PiSA backward (exact half, virtual tokens,
  order-2 term, scatter).

FA4 is the same arithmetic as these kernels: bf16 operands, fp32 score / dP / gradient
accumulators, P and dS rounded to bf16 for the accumulation matmuls (`ds_dtype =
q_dtype` in `flash_bwd_sm100.py`), bf16 results. With every chunk kept and FA4's own
`out` and `lse`, this backend's `dv` is bit-identical to dense FA4's, `dk` and `dq`
agree to 1e-5 and 1e-4, and all three have the same 2.5e-3 error against fp32 autograd.

GPU time, microseconds:

| B | S | H | density | dense FA4 | dense FA4, ordered | FA4 sparse (exact half only) | `fa4` engine | `triton` | `cuda` | `cuda_single` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 4096 | 8 | 0.25 | 143 | 175 | 86 | 1051 | 260 | 173 | 163 |
| 1 | 4096 | 8 | 0.5 | 142 | 177 | 96 | 1056 | 306 | 210 | 174 |
| 1 | 8192 | 8 | 0.25 | 509 | 576 | 207 | 2002 | 543 | 426 | 361 |
| 1 | 8192 | 8 | 0.5 | 509 | 573 | 310 | 2106 | 891 | 644 | 485 |
| 1 | 4224 | 24 | 0.25 | 440 | 485 | 189 | 2266 | 573 | 397 | 360 |
| 1 | 4224 | 24 | 0.5 | 439 | 488 | 268 | 2347 | 831 | 567 | 460 |
| 2 | 4224 | 24 | 0.5 | 840 | 950 | 533 | 5150 | 1695 | 1033 | 843 |

Wall, microseconds:

| B | S | H | density | dense FA4 | dense FA4, ordered | FA4 sparse (exact half only) | `fa4` engine | `triton` | `cuda` | `cuda_single` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 4096 | 8 | 0.25 | 192 | 235 | 146 | 2127 | 764 | 229 | 225 |
| 1 | 4096 | 8 | 0.5 | 192 | 236 | 158 | 2792 | 870 | 269 | 237 |
| 1 | 8192 | 8 | 0.25 | 554 | 628 | 265 | 3483 | 928 | 485 | 421 |
| 1 | 8192 | 8 | 0.5 | 551 | 628 | 366 | 3612 | 1200 | 699 | 544 |
| 1 | 4224 | 24 | 0.25 | 481 | 535 | 241 | 3825 | 998 | 456 | 421 |
| 1 | 4224 | 24 | 0.5 | 482 | 537 | 320 | 3912 | 1187 | 622 | 517 |
| 2 | 4224 | 24 | 0.5 | 883 | 976 | 552 | 5997 | 2034 | 1086 | 900 |

So, among complete PiSA backwards, `cuda_single` is 1.2 to 1.3 times faster than `cuda`
at density 0.5 and 1.05 to 1.2 at 0.25, 1.5 to 2 times faster than `triton` in GPU time
(2 to 3.7 in wall time) and 4 to 6 times faster than the composite (6 to 12 in wall
time). Against the
dense FA4 backward, in GPU time: at density 0.25 it is 14% slower at S = 4096, H = 8
and 18 to 29% faster at the larger sizes; at density 0.5 it is 23% slower at S = 4096,
H = 8, level at S = 4224, H = 24 (5% slower at B = 1, equal at B = 2) and 5% faster at
S = 8192, H = 8.

### Where the time goes

Per 128 x 128 block pair, SM time with every chunk kept: dense FA4 1.9 to 2.0 us (2.1
to 2.2 us with `FA_DISABLE_2CTA=1`, which gives it this kernel's 128-row tiles); the
single-pass program 2.9 to 3.1 us; the two-pass kernels 2.1 (dQ) plus 2.3 to 2.5 (dK/dV),
4.4 to 4.6 together. The single pass is slower than FA4 per pair by the dQ hand-off: it shares the
compute warps here (see registers above), and FA4's two-CTA tiles halve the reduce-add
traffic.

With no chunk kept the kernels still take 62 us (S = 4096, H = 8), 120 us (S = 8192,
H = 8) and 173 us (S = 4224, H = 24) in the two-pass variant, 71, 128 and 187 us in the
single pass: the virtual tokens, the `dh` scatter and about 10 us of fixed cost per
program, whatever the density. That is 39% of a dense FA4 backward at S = 4224, H = 24
and is what now keeps density 0.5 from beating it there. The dK/dV programs are also
unbalanced on these benchmark tensors (the gate keeps the same chunks in every tile, so
a quarter of the programs carry all the work at density 0.25), which costs a quarter of
that kernel at S = 4096, H = 8.

What that fixed cost is made of (S = 4224, H = 24, no chunk kept, the issuing thread's
time between the program's synchronisation points, microseconds per program):

| | dQ program (virtual tokens only) | dK/dV program with no item |
| --- | --- | --- |
| until the owner tiles have landed | 3.4 | 3.5 |
| order-2 prologue and the virtual item | 4.1 | - |
| part of `dh`: rescale q, matmul, staging | 2.1 | - |
| `dhb` load (issued in the epilogue) and the scatter matmuls | - | 2.2 |
| centring, combining, staging | - | 0.7 |
| until the staged tiles have been read by the TMA | 1.4 | 2.3 |
| total | 11.0 | 8.7 |

So the floor is about three TMA round trips in series per program, in some 1600
programs, more than it is work. Two things that do not help (measured): ending a program
on the read of its staged tiles instead of the completion of the stores (no change, the
read is the wait), and, in the single pass, dropping the fence or the read wait of the
dQ hand-off (no gain; the reduce-adds themselves are 5 to 6% of that kernel, the rest of
the hand-off is the TMEM loads and shared-memory stores). Unconstrained, the single-pass
program wants 190 registers a thread.

Tests: `tests/attnbwd/backends/test_pisa_cuda.py` (the `pisa_triton` suite, plus
agreement with the Triton engine, tiny / unaligned / long sequences and the coupled
`engine="cuda"`); `test_pisa_cuda_single.py` (the single pass: parity with the fp32
reference from no chunk kept to every chunk kept, `dk` / `dv` bit-identical to the
two-pass kernels and `dq` within 1e-3 of them in every case, what is reproducible between
runs, dead chunks and odd keep rows, the folded mode, an explicit row term and chunk
sums, tiny / unaligned / long sequences, sharp regimes, the coupled
`engine="cuda_single"`); and `test_pisa_cuda_fit.py`: small optimisation problems solved
through both variants (`mean(o^2 + o)`, `mean(sin o)`, `mean(cos 2o + o^2/2)` minimised
to their known optima, a pattern-matching problem only `dq` / `dk` can solve, and
function fits of `2x - 1`, `x^2 + x`, `sin(3x) + 0.5x`, `sin(2x) + cos(3x)`), each
against the loss curve of the exact fp32 gradient.
`examples/regression_fit/run_pisa_cuda.py` prints the same as tables.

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
