# Plan: a Triton backward for PiSA sparse attention

Status: proposal with a working prototype (2026-09-29). Scope: the backward pass only. The
forward stays as it is (omni's gate and compensation kernels, FA4 or the MXFP8 kernel for the
exact half).

One assumption up front. "VC-attention" is read here as the virtual-chunk compensation (the
`kc`, `vc`, `h` chunk statistics that turn every skipped chunk into one virtual token), and
"byte estimate of the softmax" as the ExpCast-style e4m3 estimate of `2^u` that the MXFP8
kernel uses for `P` and that our Triton backward already reproduces in the `dV = P^T dO`
product (`p_byte`). Both are kept. If "VC" means something else, section 4 is the part to
revisit.

Companion files: the kernel contract in `spec-pisa-triton-backward.md`, and the survey notes
in `research/sparse-bwd-open-source.md` (FlexAttention, FA4, NSA, DSA, MoBA, Triton on
Blackwell) and `research/sparse-bwd-local-sources.md` (the installed FlexAttention template,
FA4's cute backward, omni's kernels).

## 1. Where the backward stands today

`PisaBackend.backward` is a composite: FA4's block-sparse backward for the kept blocks, then
the virtual-token and chunk-statistic gradients in eager fp32 torch, then fp32 adds and
transposes back to bf16. Measured on an idle B300 (sm_103), B=1, H=8, D=128, order 2, median
of 10, cuda events:

| S | density | PiSA backward total | FA4 sparse wrapper | of which kernel | eager compensation | dense FA4 bwd | dense Triton bwd |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4096 | 0.25 | 2.18 ms | 0.50 ms | 0.14 ms | 1.06 ms | 0.19 ms | 0.55 ms |
| 4096 | 0.5 | 2.18 ms | 0.52 ms | 0.15 ms | 1.06 ms | 0.19 ms | 0.55 ms |
| 8192 | 0.25 | 2.98 ms | 0.60 ms | 0.25 ms | 1.72 ms | 0.55 ms | 1.68 ms |
| 8192 | 0.5 | 2.84 ms | 0.68 ms | 0.35 ms | 1.72 ms | 0.55 ms | 1.68 ms |

The eager compensation is half the time and does not shrink with density. The FA4 sparse
wrapper spends more on metadata (the argsort-based block lists, 0.15 ms) and on the 256-row
padding copies than on the kernel. The remaining half millisecond is glue: `.float()` copies,
transposes, adds. At density 0.25 and S=4096 the sparse backward is eleven times slower than
the dense FA4 backward it is meant to beat.

The FLOPs point the other way. The exact half is `density` times a dense backward, and the
virtual half is a dense backward over `N = S/128` virtual keys, under one percent of the
dense cost. The goal is a backward whose time tracks those FLOPs.

## 2. What the kernel computes

The oracle is `backends/_pisa_reference.py:pisa_backward`; every formula below is a line of
it. `D_i = dO_i . O_i` with the FINAL output; the exact half is a block-sparse
FlashAttention backward evaluated with the MERGED lse; the virtual half is the same backward
with `K := kc`, `V := vbar`, a `log L_j` bias, and the order-2 Taylor term; the
chunk-statistic gradients `dkc_j`, `dvbar_j`, `dh` scatter back to the chunk's tokens with
`1/L_j` and through `dh`. The spec carries the exact scale bookkeeping for the plain and the
`folded` (MXFP8, `q` carries `scale * log2 e`) modes.

## 3. Kernel design

Six launches, no atomics, no `[B, S, H, D]` fp32 temporaries:

| step | kernel | grid | what it does |
| --- | --- | --- | --- |
| K0 | preprocess (existing) | Q blocks x BH | `delta = rowsum(dO * O)` |
| K4 | transpose_kept | BH | per chunk: the ascending list of tiles that keep it (`qt_cnt`, `qt_idx`) |
| K1 | dq | Q blocks x BH | exact loop over the tile's `NS` kept chunks (fixed trip count), then the virtual loop over all `N` chunks with the kept ones masked; writes `dq`, `gamma`, `c` |
| K2 | dh (torch bmm, fp32) | | `dh = (scale/S) (gamma q)^T dO`, order 2 only |
| K3b | dkcv | chunk blocks x BH | the dense dK/dV kernel on the virtual keys: `dkc`, `dvbar` `[BH, N, D]` fp32 |
| K3 | dkdv | chunks x BH | exact dK/dV over `qt_idx` (runtime trip count, FA4's loop form), then the scatter epilogue adds `dkc/L`, `dvbar/L` and the `dh` terms and stores bf16 |

Why this shape:

* The dQ kernel needs no transposition: `kept[bh, tile, :]` is already the list it walks, and
  NS is uniform, so the trip count is a kernel argument and the loop pipelines like a dense one.
* The dK/dV kernel needs the transposed list. Building it with a sort (what FA4's metadata and
  FlexAttention's `_transpose_ordered` do) costs 0.15 ms here; a `[Tq, NS]` scan per (bh, chunk)
  with an exclusive cumsum takes a few microseconds and is deterministic. The gate could emit
  it for free in the forward (section 5).
* The virtual half is split in two so that neither kernel re-reads Q per chunk. K1 folds
  `dq_comp` and `gamma` into the dQ program that already holds `q` and `dO`. K3b groups 64
  virtual keys per program, so Q is read `N/64` times (once at S=8192) instead of `N` times.
  A design where each chunk program handles its own virtual token would read Q once per
  chunk, the dense kernel's traffic, and lose the point of sparsity at low density.
* The scatter runs in K3's epilogue rather than as a pass over `dk`/`dv`: the program already
  holds `k`, `v` and the fp32 accumulators, so `(v - vbar_j) dh^T` and `(k - kc_j) dh` are two
  128x128x128 dots per chunk and the bf16 rounding happens once, at the store.
* Tiles: 64 query rows x 128 KV rows, 8 warps, 2 stages, the configuration where our dense
  kernel reaches 312 (S=4096) to 410 (S=8192) TFLOPS on this GPU with tcgen05 MMA (the
  compiled PTX shows it). 128x128 tiles exhaust the 227 KB of shared memory in the plain
  `tl.load` formulation; FlexAttention's sm10x table for head dim 128 uses the same 64x128 for
  dK/dV and 128x64 for dQ.
* Modes through two scalars (`qk_scale_log2`, `out_scale`) plus `taylor`: plain bf16 applies
  the scale in fp32 after the dot (no extra rounding of `q`, unlike the dense Triton backend);
  `folded` consumes the decoded MXFP8 operands exactly as FA4 and the dense Triton kernel do.
  `p_byte` reuses `_byte_exp2_tile` in K3's `dV` product; the chunk boundary at 128 keeps the
  32-column ue8m0 groups aligned. The MXFP8 forward exposes no row max, so the bytes are taken
  relative to the lse (the `HAS_M=False` path that already exists).

Every reduction has a fixed order and there are no atomics, so the result is deterministic.
Density 1.0 (every chunk kept) walks the same blocks in the same order as the dense kernel,
so `dv` is bit-identical to it; that is one of the tests.

## 4. The compensation ("VC") and the byte estimate

Nothing in the compensation math changes. The one design decision is where `gamma` comes
from. omni's compensate kernel emits `g_out`, which is the unnormalised mass relative to a
running max that is not emitted, so it is not `gamma`. `gamma_i = 1 - exp(lse_exact_i -
lse_merged_i)` would recover it from the two lse vectors, but K1 sums `Pt` over the virtual
loop anyway and stores it, so the backward needs only the merged lse the forward already
saves. The byte-P option applies to the exact half only; the virtual half always uses the
exact `Pt`, matching the forward's compensate kernel, which never byte-rounds.

## 5. Selecting top-k as cheaply as possible

The backward never selects. It reuses the forward's `kept` (`4 * B*H * Tq * NS` bytes, about
2 KB at S=8192, H=8, density 0.25), which the autograd Function saves. Recomputing the gate in
the backward would cost a chunk reduce, a pooled score and a sort, and any drift between the
two selections would make the backward the gradient of a different function. The backward
saves the keep set and transposes it in K4.

For the forward gate, the current chain is `pooled_scores` (Triton) then `select_kept`
(torch: stable descending sort of `[BH, Tq, N]`, slice, sort again) plus `kept_to_block_mask`
and the FA4 metadata build. A fused Triton gate does all of it in one launch per (bh, tile):
pooled `q`, scores against `kc`, top-NS by a bitonic sort on packed 64-bit keys (score bits
made monotone, chunk id in the low word so ties break by ascending id exactly like the stable
sort), ascending output, and the transposed lists as a second output. The prototype and its
parity test against omni's gate are in section 9. Whether it lands in the forward is a
separate decision; the backward only needs `kept`.

## 6. What the open-source kernels do

The survey notes are in `research/`; the facts that shaped the design:

* FlexAttention's Triton backward (PyTorch 2.14, `flex_backwards.py.jinja`) is one launch
  with two program ranges (dK/dV programs over KV blocks, dQ programs over Q blocks), register
  accumulators, no atomics, a runtime trip count `for i in range(hi)` over an index list, and
  a transposed list built in torch by a stable argsort. Its sparse block (256 x 128 with the
  256-row q tile as two 128-row sub-tiles) is PiSA's geometry. Its Blackwell tile defaults are
  untuned (32x32, below the tcgen05 minimum), so we do not inherit them.
* FA4's cute-DSL sparse backward walks the transposed list with `for it in range(cnt *
  q_subtile)` and `m = idx[it // q_subtile] * q_subtile + it % q_subtile`; dQ goes through an
  fp32 accumulation buffer with TMA reduce-add and a postprocess kernel (non-deterministic
  unless the semaphore machinery is on). Our K3 uses the same loop form; our dQ never leaves
  registers.
* NSA implementations split the same way. XunhaoLai's dK/dV kernel walks a transposed,
  sorted, -1-padded per-block query list (deterministic); fla builds its CSR with atomic
  cursors (order run-dependent). TileLang's DeepSeek-V3.2 sparse-MLA backward accumulates dKV
  with fp32 atomics and runs about six times slower than its forward; the cuDNN DSA backward
  splits fp32 dS into a bf16 hi+lo pair before the MMAs. MoBA reformulates the transposed index
  as varlen sequences and calls FA's varlen backward.
* Triton 3.8 on sm_103 lowers `tl.dot` to tcgen05 automatically when `num_warps` is 4 or 8,
  M % 64 == 0, N % 8 == 0 and K >= 16, with the accumulator in TMEM; any violation falls back
  to MMAv2 silently. The pipeliner does not prefetch a load that sits behind a loaded index
  with fewer than three stages; FlexAttention prefetches the next index by hand. `tl.sort` and
  `tl.topk` return values only (power-of-two lengths), so a top-k with indices packs the score
  and the index into one key.

## 7. Performance: model and measurement

The model: exact half = density x the dense Triton time, virtual half and metadata a few
percent on top, six launches. Measured (section 9), the prototype lands close to it. At
S=8192 the backward takes 0.44x (density 0.25) and 0.65x (0.5) of the dense Triton backward;
at S=4096 the host launch overhead dominates (0.42 ms wall against 0.23 ms under a CUDA
graph). Against today's composite that is 4 to 5x faster at S=8192 and about 3x through the
coupled backend at S=4096.

One caveat. Triton's MMA throughput here is about a third of FA4's, so the Triton sparse
backward only beats a dense FA4 backward (0.19 ms at S=4096, 0.55 ms at S=8192) below
density 0.3 or so, and at S=4096 only under a CUDA graph. There are two ways to close that
gap. The first is a hybrid `engine="fa4+triton"`: FA4's sparse kernel for the exact half
(0.14 ms at S=4096, density 0.25) and the Triton compensation kernels for the rest. It keeps
the FA4 dependency, the 256-row padding workaround and FA4's non-deterministic dq, and costs
one extra bf16 rounding in the add; the pieces exist (the dQ kernel without its exact loop,
the virtual dK/dV kernel, the scatter epilogue). The second is phase-3 work on the Triton
exact half: TMA descriptors (omni's kernels show the in-kernel `make_tensor_descriptor` idiom
on NHD), `tl.range(warp_specialize=True)`, 128-row tiles once the operand staging fits, and
CUDA-graph capture of the whole backward, which the custom op already permits.

## 8. Testing

All backward tests run in this repo's venv without omni. The truth is fp32 autograd of
`_pisa_reference.pisa_forward` on the same `kept`, the floor is the bf16 autograd of the same
function, and the kernel must sit within 3x the floor (the house rule), with cosine and rRMSE
logged. Keep sets come from `random_kept` and from a torch re-implementation of omni's gate
(`tests/_pisa_gate.py`) so the block patterns look like production (popular chunks kept by
every tile, dead chunks kept by none). The checks:

1. parity at the floor for S in {1024, 2091, 4224}, orders 1 and 2, densities 0.25 and 0.5;
2. density 1.0: `dv` bit-identical to `triton_core_backward`; dq/dk within bf16 rounding;
3. determinism (`torch.equal` across runs);
4. a dead chunk gets exactly the scatter term (`pisa_backward(..., return_parts=True)`);
5. padded (-1) and duplicated `kept` entries change nothing;
6. `folded=True` on `q_hat` equals the plain call within bf16 rounding of `q`;
7. `p_byte=True`: `dv` against a torch model with `byte_exp2(s2 - lse2)` on the kept tokens;
8. `opcheck` on the custom op and a `torch.compile` smoke; SMOKE-grade timing logged.

Against the production forward (omni venv, `make test-pisa`): `engine="triton"` and
`engine="fa4"` on the same forward state must agree within the floor, and
`attention(backend="pisa", engine="triton")` must pass the existing parity test. The fused
gate's parity test asserts bitwise equality with `select_kept`.

## 9. Prototype status

Three agents built the pieces against the spec; every number below was re-run on an idle
GPU 6 except where marked.

### Files (uncommitted, on `main`)

| file | what |
| --- | --- |
| `src/nunchux/attnbwd/backends/pisa_triton.py` | the six-launch backward, the custom op `nunchux_attnbwd::pisa_triton_bwd`, the `pisa_triton` backend |
| `src/nunchux/attnbwd/backends/pisa.py` | the `engine` extra (`"fa4"` default, `"triton"` delegates with `vbar = vc / L`) |
| `src/nunchux/attnbwd/registry.py` | `pisa_triton` registered for `bwd`, not in any priority table |
| `src/nunchux/attnbwd/backends/pisa_gate_triton.py` | the fused top-k gate and a second `transpose_kept` |
| `tests/attnbwd/backends/test_pisa_triton.py`, `tests/_pisa_gate.py` | 42 tests plus the torch gate |
| `tests/attnbwd/backends/test_pisa_gate_triton.py` | gate parity, transposition, determinism, timing |
| `docs/backends.md`, `pyproject.toml` | the matrix row, the `pisa_triton` section, ruff ignores |

### Where the kernel departs from the spec

The keep-set metadata launch also writes a cleaned copy of `kept` (out-of-range and repeated
ids set to -1). The virtual dK/dV kernel splits its Q loop over 512-row program slices and the
exact dK/dV kernel sums the partials in a fixed order, because the grid was too small
otherwise. The exact dK/dV programs take (head, chunk) pairs most-tiles-first through a 13 us
stable sort of the counts, which removes the load-imbalance tail without touching any
program's reduction order. That kernel runs with 3 stages, since its tiles are half the size
per iteration. The virtual block is 64 chunks because 32 makes the dots MMAv5-ineligible and
40 percent slower. The chunk-statistics fallback is a Triton launch with fp32 means and tf32
dots, ten times closer to the fp32 reference than the bf16 eager statistics. A two-ahead
index prefetch made both sparse kernels 1.7x slower (the pipeliner gives up), so the prefetch
is one ahead.

### Verification

Ruff is clean; `import nunchux.attnbwd` imports neither triton nor flash_attn; the CPU suite
passed 63 tests; the new GPU tests passed 59 with 6 skipped (omni-only); the existing
selection, API and Triton backend tests passed 35. Floor ratios (kernel max-abs error over
the bf16 floor's, fp32 autograd of the same function as truth) are at most 1.33 across S in
{1024, 2091, 4224}, orders 1 and 2, `random_kept` and gate keep sets at densities 0.25 and
0.5. `dv` is bit-identical to `triton_core_backward` at density 1.0; two runs are
`torch.equal`; padded and duplicated ids change nothing; a dead chunk gets exactly the
scatter term; `folded` and `p_byte` match their torch models; opcheck and a `torch.compile`
smoke pass. In the omni venv, the existing `pisa` backend tests, the gate parity tests and
the coupled test passed 80 of 80.

### Timing

Kernel author's runs on GPU 6, B=1, H=8, order 2, chunk stats given; wall = cuda events,
median of 10; graph = CUDA-graph replay:

| S | density | Triton PiSA wall / graph | dense Triton (64x128 tiles) | today's composite |
| --- | --- | --- | --- | --- |
| 4096 | 0.25 | 0.42 / 0.23 ms | 0.49 ms | 2.18 ms |
| 4096 | 0.5 | 0.53 / 0.33 ms | 0.49 ms | 2.18 ms |
| 8192 | 0.25 | 0.75 / 0.59 ms | 1.71 ms | 2.98 ms |
| 8192 | 0.5 | 1.10 / 0.93 ms | 1.71 ms | 2.84 ms |

Per kernel at S=4096, density 0.25: dq 0.078 ms, exact dK/dV 0.069 ms (the dense kernels:
0.18 and 0.24 ms), virtual dK/dV 0.013 ms, the count sort 0.013 ms, glue about 0.04 ms. The
0.19 ms between wall and graph is host launch overhead (six Triton launches at 13.5 us each
plus about twenty torch ops), which CUDA graphs recover; at S=4096 the wall time is
launch-bound.

### Against the production forward

Omni venv, Triton 3.7.1, GPU 6, my run. With the real gate's keep set and omni's chunk
statistics, `engine="triton"` and `engine="fa4"` differ by a relative L2 of 0.0013 to 0.0030
on dq, dk and dv (bf16 rounding distance), and both engines pass the floor rule against the
fp32 reference of the same function for S in {2091, 4224}, orders 1 and 2, densities 0.25
and 0.5 (every gradient ratio at most 1.0). Coupled backward, B=1, H=8, median of 10:

| S | density | order | `engine="fa4"` | `engine="triton"` |
| --- | --- | --- | --- | --- |
| 4096 | 0.25 | 1 | 1.76 ms | 0.47 ms |
| 4096 | 0.25 | 2 | 2.14 ms | 0.65 ms |
| 4096 | 0.5 | 2 | 2.16 ms | 0.66 ms |
| 8192 | 0.25 | 2 | 2.96 ms | 0.85 ms |
| 8192 | 0.5 | 2 | 3.06 ms | 1.18 ms |

### Fused gate

Keep sets and scores are bitwise equal to omni's `pooled_scores` + `select_kept` in the omni
venv (S from 300 to 33000, densities {0.25, 0.5, 1.0}, two seeds, zero differing rows).
Device time is 8-10 us against omni's 35 us at S=8192, H=8; wall 42-48 us against 155-193 us.
One compile per (S, N, NS); exact up to N=2048 chunks. Cross-version parity (Triton 3.8
against omni's 3.7.1) is unverified because omni is not installed in this venv.

### Verification against the September notes

Checked on 2026-09-29 against the three notes that fix the training rules ("MXFP8 Attention
Backward", 23 Sep; "MXFP8 Backward in Triton" and "Backward Kernel Differences", 24 Sep) and
the VC-Attention fp64 check in `~/backward-kernels/vc_attention_bwd_check.py`:

| rule | where it lives | how it was checked | result |
| --- | --- | --- | --- |
| virtual-chunk compensation: `kc`, `vbar = vc / L`, `log L` bias, `gamma`, order-2 `h` term, `dkc`/`dvbar`/`dh` scatter | K1 virtual loop, K3b, K3 epilogue | every chunk skipped (`kept = -1`), orders 1 and 2, S in {1024, 2091}, against fp32 autograd with the bf16 floor (`test_pisa_triton.py::test_all_virtual_matches_reference`, added 2026-10-08; the 29 Sep run was ad hoc) | every ratio at most 1.0; rel L2 0.0025 to 0.0038 |
| exact half fed the FINAL output and the MERGED lse | `delta = rowsum(dO * out)`, `p = exp2(s2 - lse2)` | engine parity on omni's real forward (section 9) | at the floor |
| rule A: dS from the exact fp32 P; the byte estimate touches only `dV` | K3, `ds = p * (dp - delta)` | `p_byte` on and off on the same inputs | `dq` bit-identical; `dk` bit-identical without a row max, and with one 10 to 110 elements move by at most one bf16 ulp (fp32 scheduling of the compiled variant) |
| the byte estimate: ue8m0 per 32 columns from the block max, `code = clip(rint(8 (u - s) + 56 + beta))`, decode, times `2^s`, times `2^(m - lse2)` | `_byte_exp2_tile` shared with the dense kernel, `beta = -0.35` | `dv` against a torch model built from `mxfp8_reference.byte_exp2` on the kept tokens, with and without a row max | rel L2 0.0023 to 0.0026 (bf16 rounding); byte versus exact P moves `dv` by 2.4 percent |
| folded MXFP8 operands: `q_hat` carries `c log2 e`, `dq_hat = dS K_hat / log2 e`, `dk_hat = dS^T q_hat / log2 e` | `qk_scale_log2`, `out_scale`, `taylor` | `folded=True` on `q_hat` against the plain call | rel L2 below 5e-3 |
| deterministic, no atomics; keep set a stop-gradient; gate untouched | all kernels | two runs `torch.equal`; omni gate parity | holds |

Two limits, both inherited from the forward. First, no PiSA forward exposes the row max the
exact half wrote its bytes at (FA4's sparse forward and the MXFP8 kernel return only `out`
and `lse`), so `p_byte` without `rowmax` takes the grid relative to the merged lse. That is
the same ExpCast estimator, not the forward's bytes: on the same inputs the lse grid and the
row-max grid differ by 3.4 percent in `dv`, as much as byte-versus-exact itself. Reproducing
the forward's bytes needs the per-(row, KV tile) running maxima the 23 Sep note's stage 2
describes, which no kernel saves. Second, the row term is `rowsum(dO * out)` with the
forward's final output; a `delta` argument accepts a row term computed from a reference
output when that choice is wanted.

On the name: the VC-Attention note (21 Sep) describes a different decomposition, exact
attention with the values split into block means plus residuals under a key permutation,
with ExpCast bytes at a per-tile running max. PiSA's compensation is a mean-field
approximation of that block-mean path for the skipped chunks (one virtual token at the mean
key with the mean value, and the order-2 `h` term standing in for the residual path); the
residual path and the key permutation are not part of PiSA and are not implemented here.
Nothing in omni or the kernels wheel implements the VC decomposition either, so this plan
reads "VC-attention" as the compensation.

## 10. Integration and rollout

* `backends/pisa_triton.py` registers `pisa_triton` as a backward-only backend, never in the
  priority tables (like `cuda` and `pisa`), reachable by name for decoupled calls:
  `attention_backward(..., backend="pisa_triton", kept=..., order=...)`.
* `PisaBackend` has an `engine` extra: `"fa4"` (today's path) or `"triton"`. The default
  flips to `"triton"` once the omni-venv parity tests are part of `make test-pisa`; the FA4
  path stays as the cross-check and the hybrid.
* `docs/backends.md` has the row; `docs/design.md` section 6 should describe the two engines.
* Selection rules are unchanged: an explicit `engine` never falls back.

## 11. Phases

1. Correctness: done in this session (section 9). Before merge: review, a decision on which
   `transpose_kept` to keep (the backward module's single-launch scan or the gate module's
   scatter-and-compact, which scales to thousands of chunks), and the commit.
2. Production parity: the omni-venv tests join `make test-pisa`, the default engine flips,
   `bench_backward.py` gains `pisa` rows at densities 0.25 and 0.5.
3. Performance: TMA and warp specialization on K1/K3, 128-row tiles, CUDA-graph capture; the
   hybrid engine if FA4's sparse kernel keeps its lead.
4. MXFP8 + PiSA training: needs a forward that exposes the merged lse on decoded operands (the
   MXFP8 mode's torch model with `kept`), then `folded=True`, `p_byte=True` through the same
   kernels. The kernels already accept both.
5. Optional: the fused Triton gate in the forward, emitting `kept` and the transposed lists.

## 12. Risks and open questions

* The meaning of "VC-attention" (assumed: the virtual-chunk compensation).
* Triton's MMA efficiency against FA4, measured in section 7.
* Load imbalance in K3: a chunk kept by every tile does `Tq` iterations, a dead chunk none.
  The most-tiles-first ordering covers the tail seen so far; profiles at other densities may
  show more.
* `NS == 1` is specialised away by Triton (an int argument equal to 1 becomes a constexpr);
  harmless but a separate compile.
* Rectangular geometry (ring / sequence parallel, `NTQ != NTKV`) is out of scope; the kernels
  take `S_q` and `S_kv` separately only where free.
* The MXFP8 forward exposes neither lse nor row max for training; phase 4 depends on that.
