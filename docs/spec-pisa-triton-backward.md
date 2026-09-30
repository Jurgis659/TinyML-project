# SPEC: Triton PiSA (piecewise-sparse) attention backward — `nunchux.attnbwd.backends.pisa_triton`

Read first: `CLAUDE.md`, `src/nunchux/attnbwd/backends/_pisa_reference.py` (the math oracle,
`pisa_backward` is THE definition), `src/nunchux/attnbwd/backends/triton_kernels.py` (our dense
Triton backward: idioms, base-2 softmax, `_byte_exp2_tile`), `src/nunchux/attnbwd/backends/pisa.py`
(the current composite backend: FA4 sparse + eager fp32 compensation; its `_compensation` is a
second copy of the math), `src/nunchux/attnbwd/backends/base.py`, `registry.py`.

## Geometry and inputs

* q, k, v, out, dout: `[B, S, H, D]` bf16 contiguous, D = 128, square (S_q == S_kv), non-causal.
  `out` is the FINAL PiSA output (exact + compensation, order-2 term included); `lse` is the
  MERGED logsumexp `[B, H, S]` fp32 in nats (natural log).
* KV chunks of 128 rows: `N = ceil(S/128)`, chunk j = rows `[128 j, min(128 (j+1), S))`, real
  length `L_j` (128 except possibly the last). Query tiles of 256 rows: `Tq = ceil(S/256)`,
  query i belongs to tile `i // 256`.
* `kept`: int32 `[B*H, Tq, NS]`, row `b*H + h`, per tile the chunk ids attended EXACTLY, sorted
  ascending. NS is uniform. Entries outside `[0, N)` are ignored (padding with -1 or N is
  legal), consecutive duplicates must count once. Constant (stop-gradient).
* Chunk statistics (bf16 unless noted), same definitions as `_pisa_reference.chunk_stats`:
  `kc [B, H, N, D]` = mean of k over the chunk's real rows; `vbar [B, H, N, D]` = mean of v;
  `h [B*H, D, D]` fp32 = `sum_t (k_t - kc_chunk(t)) v_t^T` (the wrapper may compute them with
  `_pisa_reference.chunk_stats` on the GPU when the caller does not pass them; the coupled
  backend passes omni's `(kc, vc, h)` where `vc` is the V SUM, so `vbar = vc / L`).
* Every skipped chunk is one virtual token with logit `scale q_i . kc_j + log L_j` and value
  `vbar_j`. Order 2 adds `(scale / S) gamma_i (q_i h)` to the output, `gamma_i = sum_j Pt_ij`.

## The math (natural units; `_pisa_reference.pisa_backward`)

```
D_i        = dO_i . O_i                                   (row term, fp32)
exact:  P_ij = exp(scale q_i.k_j - lse_i)  for j in a kept chunk of tile(i), else 0
        dP = dO V^T ; dS = P (dP - D) ; dq_e = scale dS K ; dk_e = scale dS^T Q ; dv_e = P^T dO
virtual: s_ij = scale q_i.kc_j + log L_j   for skipped j, else -inf
        Pt = exp(s - lse) ; gamma_i = sum_j Pt_ij
        dPt_ij = dO_i . vbar_j  [+ c_i, order 2, c_i = (scale/S) dO_i . (q_i h)]
        dz = Pt (dPt - D)
        dq_c = scale dz kc  [+ (scale/S) gamma_i (dO_i h^T), order 2]
        dkc_j = scale sum_i dz_ij q_i ; dvbar_j = sum_i Pt_ij dO_i                ([N, D] each)
        dh   = (scale/S) sum_i gamma_i q_i dO_i^T                                  ([D, D], order 2 only)
scatter: dk_t = dkc_c(t) / L + (v_t - vbar_c(t)) dh^T ;  dv_t = dvbar_c(t) / L + (k_t - kc_c(t)) dh
dq = dq_e + dq_c ; dk = dk_e + dk_scatter ; dv = dv_e + dv_scatter
```

## Kernel decomposition (all deterministic: fixed reduction order, NO atomics)

Base-2 softmax like the dense kernel: `lse2 = lse * log2e`, scores scaled by
`qk_scale_log2` before `exp2`. Two scalar knobs cover plain and MXFP8 (`folded`) modes:

| mode   | q the kernel sees        | `qk_scale_log2` | `out_scale` (dq, dk, dkc) | `taylor` (order-2 coefficient) |
| ------ | ------------------------ | --------------- | ------------------------- | ------------------------------ |
| plain  | q                        | scale*log2e     | scale                     | scale / S                      |
| folded | q_hat = q*scale*log2e    | 1.0             | 1 / log2e                 | 1 / (S * log2e)                |

(`q_unit = scale*log2e` in folded mode; `out_scale = scale/q_unit`, `taylor = scale/(S*q_unit)`.)
The virtual half uses the same q the kernel sees and chunk stats computed from the same k, v
the kernel sees (in folded mode the decoded k_hat, v_hat). `log L_j` enters as `log2(L_j)`.

K0 `preprocess`: `delta[bh, i] = sum_d dO O` fp32 `[B*H, S]` — reuse `triton_preprocess`
(or the CUDA ext through the same `preprocess=` convention as `triton_bwd.py`).

K4 `transpose_kept` (tiny, grid `(B*H,)` or `(B*H, chunk blocks)`): from `kept[bh] [Tq, NS]`
produce `qt_cnt [B*H, N]` int32 and `qt_idx [B*H, N, Tq]` int32: for each chunk j the
ASCENDING list of tiles t with j in kept[bh, t, :]. Deterministic: `match[t] = any_s(kept[t,s]==j)`,
`cnt = sum(match)`, position = exclusive cumsum. Invalid/duplicate entries never match twice.
(Do not use torch argsort — the FA4 metadata build costs 0.15 ms that way.)

K1 `dq` (grid `(cdiv(S, BLOCK_M), B*H)`, BLOCK_M in {64, 128} so a program never straddles a
256-row tile): load q, dO `[BLOCK_M, D]`, lse2, delta; load the tile's kept row (NS ints,
padded to a power of two with -1).
* exact: `for s in range(NS)`: `j = kept_row[s]` (scalar); `valid = 0 <= j < N and j != prev`;
  KV rows `128 j + arange(BLOCK_N)` with `mask_n = (rows < S) & valid` (BLOCK_N = 128, or an
  inner static loop of two 64-row halves); `s2 = dot(q, k^T) * qk_scale_log2`; masked -> -inf;
  `p = exp2(s2 - lse2)`; `dp = dot(dO, v^T)`; `ds = p (dp - delta)`; `acc += dot(ds.bf16, k)`.
  Fixed trip count NS (uniform) so the loop pipelines. An invalid j contributes exactly 0.
* virtual: `for n0 in range(0, N, BLOCK_VN)` (BLOCK_VN = 32 or 64): load `kc, vbar [BLOCK_VN, D]`
  bf16 and `log2L [BLOCK_VN]`; `sbar2 = dot(q, kc^T) * qk_scale_log2 + log2L`; mask chunks
  `>= N` and chunks in the kept row (`is_kept[n] = max_s(offs_n == kept_row[s])`, the idiom of
  omni's compensate kernel) -> -inf; `Pt = exp2(sbar2 - lse2)`; `gamma += rowsum(Pt)`;
  `dPt = dot(dO, vbar^T) (+ c)`; `dz = Pt (dPt - delta)`; `acc += dot(dz.bf16, kc)`.
  Order 2: before the loop `r = dot(q, h_bf16)` `[BLOCK_M, D]`, `c = taylor * rowsum(dO * r)`.
* epilogue: `dq = out_scale * acc (+ taylor * gamma * dot(dO, h_bf16^T))` -> bf16 store;
  store `gamma [B*H, S]` fp32 and `c [B*H, S]` fp32 (c = 0 for order 1) for K2/K3b.

K2 `dh` (torch, fp32, deterministic): `dh[bh] = taylor * (gamma * q)^T @ dO` per head
(`[D, S] @ [S, D]`, a batched bmm, ~2 GFLOP at S = 8192). Zero for order 1. Cast to bf16 for
the K3 epilogue dots (matches the bf16 reference's rounding); keep the fp32 copy too.

K3b `dkcv` — the virtual-token dK/dV (grid `(cdiv(N, BLOCK_VN), B*H)`): the dense dK/dV kernel
with K := kc, V := vbar. Load `kc, vbar [BLOCK_VN, D]`, `log2L`; loop over ALL Q blocks
`m0 in range(0, S, BLOCK_M)`: load that tile's kept row -> `is_kept` -> skipped mask; load q, dO,
lse2, delta, c; `sbar2^T = dot(kc, q^T) * qk_scale_log2 + log2L[:, None]`; mask; `Pt^T`;
`dPt^T = dot(vbar, dO^T) + c[None, :]`; `dz^T = Pt^T (dPt^T - delta[None, :])`;
`dkc += dot(dz^T.bf16, q)`; `dvbar += dot(Pt^T.bf16, dO)`. Store `dkc * out_scale` and `dvbar`
as fp32 `[B*H, N, D]`. (Two passes over Q at S = 8192 with BLOCK_VN = 32: negligible.)

K3 `dkdv` — the exact half plus the scatter epilogue (grid `(N * (128 // BLOCK_N), B*H)`,
BLOCK_N in {64, 128}; a program owns rows `128 j + sub*BLOCK_N ...` of chunk j): load k, v;
`cnt = qt_cnt[bh, j]`; `for it in range(cnt * SUBS)` with `SUBS = 256 // BLOCK_M`:
`t = qt_idx[bh, j, it // SUBS]`, `m0 = 256 t + (it % SUBS) BLOCK_M`; load q, dO, lse2, delta
(rows >= S masked); `s2 = dot(q, k^T) * qk_scale_log2` (same orientation as the dense kernel so
density 1.0 reproduces `_bwd_dkdv` bit for bit); `p = exp2(s2 - lse2)`;
`p_v = p` or, with `P_BYTE`, `_byte_exp2_tile(...)` exactly as in the dense kernel (with the
forward's `rowmax` when given, else relative to lse2); `dv += dot(p_v^T.bf16, dO)`;
`dp = dot(dO, v^T)`; `ds = p (dp - delta)`; `dk += dot(ds^T.bf16, q)`.
Epilogue (chunk j's scatter): `dk = out_scale * dk + dkc_j / L_j + dot((v - vbar_j).bf16, dh_bf16^T)`;
`dv = dv + dvbar_j / L_j + dot((k - kc_j).bf16, dh_bf16)`; bf16 stores, rows >= S masked.
A chunk no tile keeps (cnt = 0) still gets its scatter term.

Launch order: K0, K4, K1, K2, K3b, K3 (K4 is independent). Six launches, no fp32 temporaries
of size `[B, S, H, D]`, no transposes, no `.float()` glue.

## Python surface

```python
def pisa_triton_backward(q, k, v, out, dout, lse, kept, *, scale, order=2,
                         chunk_stats=None,      # (kc [B,H,N,D], vbar [B,H,N,D], h [B*H,D,D] fp32); computed if None
                         folded=False, p_byte=False, beta=-0.35, rowmax=None,
                         delta=None, preprocess="auto",
                         block_m=64, block_n=128, block_vn=32, num_warps=8, num_stages=2,
                         ) -> tuple[Tensor, Tensor, Tensor]   # dq, dk, dv bf16 [B,S,H,D]
```
* Validate: D == 128, square, dtypes, `kept.shape[:2] == (B*H, Tq)`, int32.
* Wrapped as `torch.library.custom_op("nunchux_attnbwd::pisa_triton_bwd", mutates_args=())`
  with a `register_fake` (like `triton_bwd`), so `torch.compile` traces it and `opcheck` passes.
* A `BackwardBackend` subclass `PisaTritonBackend` (`name = "pisa_triton"`, arches None,
  head_dims {128}, dtypes {bf16}, causal False, sparse False, deterministic True, gqa False,
  square_only True, extras {"kept", "order", "chunk_stats", "folded", "p_byte", "beta",
  "rowmax", "preprocess", "density", "protected_ranges"}, requires ("triton",)) registered in
  `registry.py` as `register_backend("pisa_triton", ..., kinds=("bwd",))`, NEVER in the
  priority tables (reachable by name only, like `cuda` and `pisa`). `backward()` raises
  `ValueError` without `kept`, accepts and ignores `density`/`protected_ranges`.
* `PisaBackend` (`backends/pisa.py`) gains an `engine` extra: `"fa4"` = today's composite path,
  `"triton"` = delegate to `PisaTritonBackend.backward` with `chunk_stats=(kc, vc / L, h)`.
  Default stays `"fa4"` until the Triton path passes the parity tests; the autograd Function
  passes `engine` through. Do not change omni-dependent behaviour otherwise.
* Package rule: importing `nunchux.attnbwd` must not import triton; the module is imported
  lazily by the registry constructor. Copyright header, NumPy docstrings, ruff clean (add a
  per-file-ignores line in `pyproject.toml` for the kernel module mirroring `triton_kernels.py`).

## Verification contract (what the tests assert)

1. Parity at the floor: kernel vs fp32 autograd of `_pisa_reference.pisa_forward` with the SAME
   kept set, `floor_check` limits (2, 3, 3, 3) with the bf16 eager `pisa_forward` autograd as the
   floor, for S in {1024, 2091, 4224}, order {1, 2}, keep sets from `random_kept` (NS in
   {2, 6}) and from a torch re-implementation of omni's gate (pooled scores -> stable top-k).
2. Density 1.0 (every chunk kept, no virtual tokens): `dv` bit-identical to the dense Triton
   backward `triton_core_backward` on the folded operands; dq/dk within bf16 rounding.
3. Determinism: two runs `torch.equal` on all three outputs.
4. Dead chunk (kept by no tile): its dk/dv equal the reference's `dk_scatter`/`dv_scatter`
   part alone (use `pisa_backward(..., return_parts=True)`).
5. Invalid/duplicate `kept` entries change nothing (pad with -1 / repeat an id).
6. `folded=True` on `q_hat = bf16(q * scale * log2e)` matches the plain call within bf16
   rounding of q (relative L2 < 5e-3).
7. `p_byte=True`: dv matches a torch model that uses `mxfp8_reference.byte_exp2(s2 - lse2)` on
   the kept tokens for the `P^T dO` product (dq, dk unchanged).
8. `opcheck` on the custom op, a `torch.compile` smoke, and SMOKE-grade timing logged against
   the dense Triton backward times density (no assertion).
