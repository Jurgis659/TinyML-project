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
4. the virtual-token dK/dV (`dkc`, `dvbar` per chunk). It needs the P and dS of every
   query row against the virtual tokens, which the dQ program of the row's tile has just
   formed. Up to 128 chunks (S <= 16384: one block of virtual tokens) each dQ program
   therefore forms its tile's part itself, `G^T q` and `P^T dO`, two matmuls on tiles it
   already holds; past that a kernel of its own evaluates them again over 512-row query
   slices. Either way a small kernel sums the parts in ascending order;
5. dK/dV, one program per chunk: the exact half over the query tiles that keep the chunk,
   then the scatter epilogue. A small kernel before it sorts the chunks by how many
   query tiles keep them, and the programs are laid out in that order (see "Where the
   time goes"); the order changes no result.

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
| 1 | 4096 | 8 | 0.25 | 144 | 176 | 86 | 1064 | 261 | 135 | 132 |
| 1 | 4096 | 8 | 0.5 | 144 | 176 | 96 | 1075 | 308 | 163 | 135 |
| 1 | 8192 | 8 | 0.25 | 512 | 583 | 208 | 2012 | 544 | 316 | 255 |
| 1 | 8192 | 8 | 0.5 | 513 | 577 | 311 | 2115 | 891 | 532 | 408 |
| 1 | 4224 | 24 | 0.25 | 442 | 487 | 190 | 2280 | 573 | 309 | 282 |
| 1 | 4224 | 24 | 0.5 | 442 | 484 | 268 | 2356 | 834 | 467 | 380 |
| 2 | 4224 | 24 | 0.5 | 848 | 982 | 514 | 5159 | 1695 | 878 | 728 |

Wall, microseconds:

| B | S | H | density | dense FA4 | dense FA4, ordered | FA4 sparse (exact half only) | `fa4` engine | `triton` | `cuda` | `cuda_single` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 4096 | 8 | 0.25 | 193 | 232 | 147 | 2199 | 786 | 197 | 194 |
| 1 | 4096 | 8 | 0.5 | 192 | 231 | 155 | 2247 | 668 | 220 | 196 |
| 1 | 8192 | 8 | 0.25 | 559 | 633 | 262 | 3075 | 947 | 375 | 313 |
| 1 | 8192 | 8 | 0.5 | 559 | 633 | 367 | 3187 | 1310 | 592 | 471 |
| 1 | 4224 | 24 | 0.25 | 485 | 540 | 242 | 3387 | 900 | 369 | 343 |
| 1 | 4224 | 24 | 0.5 | 485 | 537 | 319 | 3457 | 1133 | 526 | 441 |
| 2 | 4224 | 24 | 0.5 | 896 | 991 | 556 | 6111 | 2013 | 934 | 788 |

So, among complete PiSA backwards, `cuda_single` is 1.2 to 1.3 times faster than `cuda`
at density 0.5 and 1.02 to 1.24 at 0.25, 2.0 to 2.3 times faster than `triton` in GPU
time (2.6 to 4 in wall time) and 5.2 to 8.1 times faster than the composite (6.8 to 12
in wall time). Against the dense FA4 backward, in GPU time, it is faster on every row:
at density 0.25 by 8% at S = 4096, H = 8 and by 36 to 50% at the larger sizes; at
density 0.5 by 6% at S = 4096, H = 8, 14% at S = 4224, H = 24 (both batch sizes) and 20%
at S = 8192, H = 8.

### Where the time goes

Per 128 x 128 block pair, SM time with every chunk kept: dense FA4 1.9 to 2.0 us (2.1
to 2.2 us with `FA_DISABLE_2CTA=1`, which gives it this kernel's 128-row tiles); the
single-pass program 2.9 to 3.1 us; the two-pass kernels 2.1 (dQ) plus 2.3 to 2.5 (dK/dV),
4.4 to 4.6 together (these four were measured before the change in the next paragraph,
which took about a tenth off each kernel: with every chunk kept at S = 8192, H = 8 the
single-pass dK/dV kernel went from 734 to 663 us, the two-pass kernels from 538 and 591
to 486 and 527). The single pass is slower than FA4 per pair by the dQ hand-off: it
shares the compute warps here (see registers above), and FA4's two-CTA tiles halve the
reduce-add traffic.

A tenth of every one of these numbers used to be a layout mistake: the thread that issues
the TMA loads sat in the same warp as the thread that issues the MMAs. A warp runs one
instruction stream at a time and an MMA holds its issuing thread about as long as it
runs, so every load of the next item waited behind the MMAs of the current one. With a
warp of its own for the loads (the internal forward kernels in nunchux-kernels keep the
producer and the MMA issuer in separate warps for this reason) the two-pass backward is 7
to 10% faster and the single pass 5 to 10%, bit for bit the same results.

With no chunk kept the kernels still take 60 us (S = 4096, H = 8), 125 us (S = 8192,
H = 8) and 162 us (S = 4224, H = 24) in the two-pass variant, 69, 131 and 176 us in the
single pass: the virtual tokens, the `dh` scatter and 9 to 13 us of fixed cost per
program, whatever the density. That is 37 to 40% of a dense FA4 backward at S = 4224,
H = 24 and is what keeps density 0.5 from beating it there.

The virtual-token dK/dV used to be a kernel of its own at every length (14 to 31 us on
these shapes: its programs load q and dO again and evaluate again the P and dS the dQ
programs had). Forming it inside the dQ programs costs each of them 2.2 us (below) and
the kernel that sums the parts 4 to 9 us, so what it gains depends on the shape: both
variants are 1 to 4% faster at S = 4096 and S = 4224 (9% with no chunk kept at S = 4224,
H = 24), level to 2% slower at S = 8192, H = 8, where the old kernel was one round of
128 programs. The parts are per query tile, four times as many as per slice: with N
chunks, `8 N^2 D` bytes of workspace per head for the two arrays (27 MB at S = 4224,
H = 24, 403 MB at S = 16384, H = 24), next to the `4 N D^2` per head of the `dh` parts
(52 MB and 201 MB). `dk` and `dv`
are the same sums in another fp32 order than before the change (one unit in the last
place in at most 0.03% of the elements); `dq` of the two-pass variant is unchanged bit
for bit, and the two variants still agree bit for bit in `dk` and `dv`.

The dK/dV programs are of very different lengths: a program walks every query tile that
keeps its chunk, and on these benchmark tensors the gate keeps the same chunks in every
tile, so at density 0.25 a quarter of the programs carry all the work. The SMs take the
programs in grid order as they come free; in chunk order a long program that starts late
then decides when the kernel ends while other SMs idle. So a small kernel (K2B, 3 to 6
us; 12 us when every chunk is kept) counts the tiles per chunk from the masks the dQ
programs publish and sorts the chunks, most kept first, and the dK/dV programs take
their chunk from that order. It takes 6 to 32% off the single-pass dK/dV kernel and made
the whole backward up to 22% faster at density 0.25 (S = 8192, H = 8), 6 to 12% at
S = 4096, 1 to 5% at density 0.5 on the larger sizes; with nothing to balance (no chunk
or every chunk kept) it costs its own 3 to 12 us, and at B = 2, S = 4224, H = 24, where
there are ten programs per SM anyway, the single pass came out 2% slower.

Programs that take several chunks, one after the other off a shared counter, do not help
(measured twice on the single pass). With a loop around the chunk body the program goes
past its 168 registers: 1380 bytes of spills, three times slower. With the body written
out four times (192 bytes of spills) and the next chunk's k and v loading under the
current chunk's epilogue, the gradients are the same bits and the kernel is slower: 6 to
9% at densities 0.25 and 0.5 (S = 4224, H = 24), 5% with every chunk kept, 55% with
none. The load it was meant to hide is already hidden: a program's first 2.5 us go to
the kept scan and the scatter vectors, which are global loads, and k and v land under
them. And once every SM runs such a program the scan, the scatter matmuls and the
combining each take about twice as long: 14 to 17 us per chunk without items, against
9.5 for the same binary held to one chunk per program; on 9 or 33 SMs the two are within
1 us of each other. Why is not established. One rule came out of it: `mbarrier.init` on
a barrier that has already completed a phase is undefined, and here that barrier never
completes again; it has to be given up with `mbarrier.inval` first.

What that fixed cost is made of (S = 4224, H = 24, no chunk kept, the issuing thread's
time between the program's synchronisation points, microseconds per program):

| | dQ program (virtual tokens only) | dK/dV program with no item |
| --- | --- | --- |
| until the owner tiles have landed (dK/dV: kept scan and scatter vectors, 2.5) | 3.4 | 3.1 |
| order-2 prologue and the virtual item | 4.1 | - |
| part of `dh`: rescale q, matmul, staging | 2.1 | - |
| its part of the virtual tokens' dkc / dvbar (up to 128 chunks) | 2.2 | - |
| centring k and v | - | 1.8 |
| the scatter matmuls (`dhb` has landed under the centring) | - | 0.9 |
| combining, staging | - | 1.5 |
| until the stores have completed | 1.4 | 1.2 |
| total | 13.1 | 8.7 |

The 2.2 us of the dkc / dvbar part: 0.5 for leaving G and P in shared operand tiles
instead of TMEM (the two matmuls need them transposed), 0.9 for the matmuls, which the
issuing thread starts while the compute threads stage dq, 0.4 for staging the results
and 0.4 for the stores. In the kernel that sums the parts a thread keeps 16 loads of
each array in flight: one after the other it took 20 to 34 us instead of 4 to 9.

So the floor is TMA and global-load round trips in series, plus 3.3 us of compute-thread
work on shared memory in a dK/dV program, in some 1600 programs. Three things that do
not help (measured): ending a program on the read of its staged tiles instead of the
completion of the stores (no change, the read is the wait); issuing the `dhb` load as
soon as a q stage is free instead of at the start of the centring (no change: it already
lands under the centring); and, in the single pass, dropping the fence or the read wait
of the dQ hand-off (no gain; the reduce-adds themselves are 5 to 6% of that kernel, the
rest of the hand-off is the TMEM loads and shared-memory stores). Nor, for the dkc /
dvbar part of the dQ program: issuing its two matmuls straight after the item while the
compute threads meet on a barrier of their own (no gain, 2 to 3% slower in the two-pass
dQ kernel), or one launch for the two kernels that sum parts (5 us slower at S = 4224,
H = 24, 2 to 5 us faster on the H = 8 shapes). Unconstrained, the single-pass
program wants 190 registers a thread.

### What the internal forward kernels do, and what carries over

The forward of this attention lives in nunchux-kernels (`kernels/src/attention/sm100/`:
the MXFP8 exact half `sm100_attention_mxfp8.cuh`, the compensation fold
`sm100_pisa_compensate.cuh`, design notes under `docs/sm100/`). Read against this
backward on 2026-12-01:

| their practice | here |
| --- | --- |
| the MMA issuer and every TMA producer in warps of their own | adopted: 5 to 10% (above) |
| the hardware exponential without the denormal guard (`ex2.approx.ftz`) | adopted: 4 to 6%, same bits (below) |
| P written as a code straight from the score, no exponential (their fp8 forward: one fused convert-and-pack per two values) | measured for bf16 codes: slower than the guard-free exponential (below); not adopted |
| barriers initialised once, phase parities from cumulative counters across items | the rule this file reached the hard way (`mbarrier.init` on a live barrier) |
| a proxy fence also when a tile is read by threads and then refilled by TMA | one was missing in the dQ program (the borrowed stage of the forward output); added |
| persistent CTAs, one per SM, each a contiguous strip of items, the next item staged under the current one | not adopted: the attempt with a shared counter was slower (above); theirs keeps a strip inside one head |
| registers by warp group with `setmaxnreg` (a CTA has 65536; 48 for the issuing group, up to 248 for the softmax group) | not adopted: needs the roles as separate code regions; over-claiming hangs without an error, as it did here |
| each compute warp stores its own 32 rows by TMA, the wait deferred into the next item | not adopted |
| a third warp group for the correction work: built, 20% slower, reverted (the softmax warps are bound by issue slots, and extra warps take slots on every sub-partition) | the reason not to retry separate reduce warps |
| two CTAs per SM: built, 25% slower, reverted | - |
| a static scheduler and CLC work stealing, selectable per call (their FA4 ledger: CLC wins 2 to 5% dense, loses 8% block-sparse) | measured on their exact-half kernel with these keep sets: CLC 1 to 4% slower, level when dense; the programs here stay static |

The softmax phase. `exp2f` compiles to four instructions an element (a compare with -126,
the argument halved and the result squared under it, the exponential): 256 of the 4576
instructions of the single-pass program, for a guard that only serves results below
2^-126. The forward kernels use the bare unit; so does this file now (`exp2_ftz`), and
both variants are 4 to 6% faster with the same bits on every shape compared. Writing P as
a bf16 code straight from the score, the way the fp8 forward writes its byte, was built
two ways and is slower than that: with one multiply-add whose rounding lands on the code
grid, a clamp and a shift, +6% at S = 4224, H = 24 and -2% at S = 8192, H = 8 against
the guarded exponential; with float-to-int and a saturating 16-bit pack, +1 to 2%. The
16-bit pack does not fuse with the conversions the way the 8-bit one does, dS needs P as
a float anyway, and the code replaces the one exponential instruction one for one (4368
and 4448 instructions against 4384). It would also change P by up to 6% an element and
want a forward built on the same codes.

Per item of the single-pass program (issuing thread and one compute thread, every chunk
kept, S = 8192, H = 8): 2.7 us, of which the compute thread spends 0.60 in the softmax
phase, 0.55 forming dS, 0.78 taking dQ out of TMEM and handing it to the reduce-adds and
0.76 waiting; the issuer 1.0 issuing dv, dq and dk, 1.0 issuing the next scores and dP
(the wait for the q tile included) and 0.7 waiting for the threads and the dO tile. At
S = 4224, H = 24, density
0.5 an item takes 3.7 us: the extra microsecond is the wait for the next q tile. Issuing
dk before dq frees the q stage a matmul earlier and is worth 2 us a call; a third q stage
would not fit the shared memory.

The order of the dK/dV programs was checked again after these changes. Sections of 4 or
8 heads with exact counts inside: no change (the sections that gained 9% before the
loader had its own warp gain nothing now). Four weight classes first, sections of 2 to 8
heads inside a class: within 3% of the global heaviest-first order, either way depending
on the shape. Two classes only (kept or not): up to 27% slower. The global order stays.

FA4's backward orders its tiles longest first inside sections of heads whose q, dO and dq
accumulator fit a 50 MB L2 budget. Measured here with every chunk kept: interleaving all
24 heads costs about 10% against sections of 2 to 4 heads (S = 4224 and 8192; nothing at
S = 2048), so the global heaviest-first order of the dK/dV programs pays for its balance
with locality. Heaviest first inside sections was up to 9% faster and up to 7% slower
depending on how the heavy programs of a section fill the 148 SMs; not adopted until an
order exists that keeps both.

Where the error of a gradient comes from (the rounding points emulated in fp64, relative
L2 against the exact gradient, dq / dk / dv):

| | flat scores | sharp scores |
| --- | --- | --- |
| rounding the result to bf16 alone (the floor) | 1.7e-3 / 1.7e-3 / 1.7e-3 | 1.7e-3 / 1.7e-3 / 1.7e-3 |
| as the kernels do it | 2.4e-3 / 2.3e-3 / 2.4e-3 | 7.8e-3 / 4.9e-3 / 2.1e-3 |
| with the exact row term (the forward output in fp32) | 2.4e-3 / 2.3e-3 / 2.4e-3 | 3.1e-3 / 2.4e-3 / 2.1e-3 |
| with P and G as two bf16 operands each (value + residual) | 1.7e-3 / 1.7e-3 / 1.7e-3 | 7.4e-3 / 4.7e-3 / 1.7e-3 |
| both | 1.7e-3 / 1.7e-3 / 1.7e-3 | 1.7e-3 / 1.7e-3 / 1.7e-3 |

So on flat scores the bf16 operands P and G cost exactly as much as the bf16 result, and
on sharp scores the error is the row term `dO . O` taken from the bf16 forward output:
`dP - delta` cancels there. The kernels already take an fp32 `delta`; the forward does not
give its output in fp32. `kind::tf32` matmuls would do what the two-operand split does,
but need fp32 operand tiles, and the tensor core truncates tf32 operands instead of
rounding them (`docs/sm100/tf32_rounding_behavior.md` there).

Tests: `tests/attnbwd/backends/test_pisa_cuda.py` (the `pisa_triton` suite, plus
agreement with the Triton engine, tiny / unaligned / long sequences and the coupled
`engine="cuda"`); `test_pisa_cuda_single.py` (the single pass: parity with the fp32
reference from no chunk kept to every chunk kept, `dk` / `dv` bit-identical to the
two-pass kernels and `dq` within 1e-3 of them in every case, what is reproducible between
runs, dead chunks and odd keep rows, the folded mode, an explicit row term and chunk
sums, tiny / unaligned / long sequences (128 chunks exactly and more, the two ways the
virtual dK/dV is formed), sharp regimes, the coupled
`engine="cuda_single"`); and `test_pisa_cuda_fit.py`: small optimisation problems solved
through both variants (`mean(o^2 + o)`, `mean(sin o)`, `mean(cos 2o + o^2/2)` minimised
to their known optima, a pattern-matching problem only `dq` / `dk` can solve, and
function fits of `2x - 1`, `x^2 + x`, `sin(3x) + 0.5x`, `sin(2x) + cos(3x)`), each
against the loss curve of the exact fp32 gradient.
`examples/regression_fit/run_pisa_cuda.py` prints the same as tables.

## `vc_cuda`

The backward of VC-Attention (arXiv 2609.15810: low-bit dense attention with value smoothing and
the ExpCast probability byte) with every matrix product on the FP8 tensor core. Not a registered
backend yet: `nunchux.attnbwd.vc.vc_attention` is the training wrapper,
`backends/vc_cuda.py` the launcher, `kernels/tcgen05/vc_bwd.cu` the kernels (build with
`scripts/build_vc_cuda.sh`), `backends/_vc_reference.py` the torch reference they are held to.

Not to be confused with `pisa_cuda`: PiSA's "virtual chunks" are a sparse-attention device and
have nothing to do with it.

**What it differentiates.** The straight-through surrogate of the MXFP8 backward notes, "rule B":
the softmax-shaped Jacobian at the byte-estimated probabilities the forward used, the row term
from the forward's own output.

| step | what | precision |
| --- | --- | --- |
| scores | `S2 = K^ Q^T` | E4M3 x E4M3, exact products, fp32 accumulation |
| bytes | `byte = rne(8 (S2 - n) + 8 (7 - A) + 55.65)`, `W = E4M3(byte) 2^(A - 7)` | the forward's rounding grid; no exponential |
| G | `R^ H^T + H^ . (mu - O)`, `H = dO 2^(n - LSE2)` | `dO` quantised once to E4M3; the mean and row terms use the same quantised `H^` |
| dS | `E4M3(W G)` | one power-of-two scale per 32 keys x 32 queries |
| dV, dK, dQ | `W^T H^`, `dS Q^`, `dS^T K^` | block-scaled FP8 products |

`n = ceil(LSE2)` per query, `A` the ceiling of the largest `S2 - n` in a 32 x 32 block. The block
mean of V-Smooth enters `G` only (`dv = W^T dO` does not see it); the permutation is applied
outside.

**How it fits the tensor core.** Block scales run along a product's contraction axis, so the
forward's per-token-per-32-channel scales cannot serve `dK`, `dQ` or `dV`. E4M3 has 15 binades of
normal range, so each operand is re-referenced to one exponent per 128-row tile (per 32 rows for
`dO`), which changes no value within 2^14 of its tile's largest. One tile image then serves as `X`
and, read MN-major, as `X^T`: measured exact on this GPU for both FP8 kinds, also with A from
tensor memory. One program per 128 keys visits every query tile once; `dq` goes to an fp32
accumulator by TMA reduce-add (not bit-reproducible, `dk` and `dv` are).

### Timing

B300, GPU time in microseconds (sum of the kernels a call launches, CUPTI, median of 15), the
same decoded operands for both. FA4 is its dense bf16 backward. "prep" turns the forward's decoded
bf16 operands into the kernel's code tiles (`vc_prep_*`).

| B | S | H | FA4 dense bf16 | VC kernel | VC prep + kernel | with block means |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 4096 | 8 | 143 | 126 | 179 | 206 |
| 1 | 8192 | 8 | 511 | 452 | 541 | 607 |
| 1 | 4224 | 24 | 441 | 380 | 508 | 592 |
| 2 | 4224 | 24 | 847 | 703 | 938 | 1131 |

The kernel is 1.12 to 1.20 times faster than FA4; with the preparation it is 6 to 25% slower.
The preparation is a memory pass over five bf16 tensors; a forward that hands over its E4M3 codes
(or quantises with tile-level exponents) removes most of it. The block-mean term is a batched
matmul in torch between two launches and belongs in a tensor-core kernel.

For reference: the bf16 `pisa_cuda` single-pass kernel run dense takes 217 / 720 / 641 / 1181 on
the same shapes, and an FP8 128 x 128 x 128 product costs 0.144 us here against 0.28 for bf16.

### Where the time goes

Per item (128 keys x 128 queries), from the SM's cycle counter (`-DVC_PROF`), S = 8192, H = 8:
about 3050 cycles, 2.1 us.

| role | busy | waits |
| --- | --- | --- |
| issue scores, dP (stream 0) | 760 | 2260 |
| issue dq, dv, dk (stream 1) | 1500 | 1570 |
| compute: bytes 890, dS 900 | 1790 | 1300 |
| hand-off of dQ | 2360 | 820 |

The tensor core would do the item's 20 product steps in about 1060 cycles. The program runs at a
third of that because an issue is expensive for the issuing thread: the assembler lowers each
`tcgen05.mma` / `tcgen05.cp` of a single-thread issuer to about 15 instructions (an election, a
vote and register moves into the uniform datapath), 60 to 85 cycles apiece. The internal forward
kernel avoids this with hand-written assembly for its issue loop; that is the next step here, with
a leaner dQ hand-off after it.

Measured on the way (all kept): bytes in tensor memory instead of shared memory (frees a load
stage), scale zones time-shared with the dP region, `dq` routed through the score region so the
next scores and dP never wait behind an item's gradient products, two issuing warps (+7%), packed
fp32x2 arithmetic, three load stages (two stall on tile loads, 13%).

### Accuracy

Kernel against its torch reference on the same prepared operands: identical after the bf16 store
in 99.99 to 100% of the elements (the rest are scores or products one fp32 ulp apart at a code
boundary). `tests/attnbwd/backends/test_vc_cuda.py`.

Gradients of one call on the regressor's operands (`examples/regression_fit/run_vc.py`,
`[2, 1024, 2, 128]`), relative L2 / cosine:

| pair | dq | dk | dv |
| --- | --- | --- | --- |
| kernel vs the same rule without the backward's quantisation | 0.028 / 0.9996 | 0.040 / 0.9992 | 0.027 / 0.9996 |
| kernel vs the surrogate's own gradient (rule A, autograd) | 0.030 / 0.9996 | 0.045 / 0.9990 | 0.027 / 0.9996 |
| surrogate vs exact fp32 attention (what the low-bit forward costs) | 0.007 / 1.0000 | 0.034 / 0.9994 | 0.020 / 0.9998 |
| kernel vs exact fp32 attention | 0.030 / 0.9996 | 0.056 / 0.9984 | 0.033 / 0.9994 |

Function fits, 300 Adam steps, held-out R^2 of the worst batch row: on the line, the quadratic,
`sin(x)`, two trigonometric targets and eight seeded random targets (Fourier series, a cubic,
tanh networks, piecewise-linear) the kernel reaches 0.9975 to 0.9999, within 0.0002 of exact fp32
attention, of the surrogate's autograd gradient and of the unquantised rule on every target.

Limits to know:

- A value more than 2^14 below the largest of its tile (operands) or of its 32 x 32 block (bytes,
  dS) loses mantissa bits or flushes to zero. Rows of `dO` that small against their 32-row group
  get an inexact `dq`.
- The forward behind the wrapper is a torch model (`nunchux.attnbwd.vc.forward_model`): ExpCast
  with the internal kernel's byte rule and V-Smooth as the paper describes it. No forward kernel
  with V-Smooth is on this host. The internal MXFP8 kernel sums its row in E4M3 pairs (`QADD4`),
  which moves its output 0.1 to 0.3% from the model; rule B then leaves the rows of dS summing to
  that much instead of zero.
- Square and rectangular, non-causal, D = 128.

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
