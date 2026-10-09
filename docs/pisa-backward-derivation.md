# The PiSA backward: derivation, term map, and what the audit measures

Status: derivation checked by hand against `backends/_pisa_reference.py`, `backends/pisa.py`
and `backends/pisa_triton.py` on 2026-10-09. The regime numbers in section 9 are filled in
by the tests named in section 10 once they have run on an sm100 GPU.

## 1. Scope, notation, geometry

One head of one batch element; `q_i, k_j, v_j` are rows of length `D`, `S` is the sequence
length, `scale` the softmax scale. Keys are grouped into chunks of `CHUNK = 128` consecutive
tokens, `c(j)` is the chunk of token `j`, `L_c` its number of real rows (the last chunk may be
short). Queries are grouped into tiles of `TILE = 256` rows; every query of a tile shares one
keep set, the list of chunks it attends exactly. The keep set is chosen by the gate from
pooled scores and is a stop-gradient. All logs are natural unless stated; the kernels work in
base 2 with `log2(e)` folded into the scale.

Chunk statistics, per head:

    kc_c   = (1/L_c) sum_{j in c} k_j                       the chunk mean key
    vbar_c = (1/L_c) sum_{j in c} v_j                       the chunk mean value (omni stores the sum vc_c = L_c vbar_c)
    h      = sum_j (k_j - kc_{c(j)}) v_j^T                  one D x D matrix per head, summed over every chunk

Using `v_j` or `v_j - vbar_{c(j)}` inside `h` gives the same matrix because
`sum_{j in c} (k_j - kc_c) = 0`.

## 2. The forward as one augmented softmax

For query `i` with kept set `K_i` (tokens of kept chunks) and skipped set `C_i` (chunks not kept):

    s_ij    = scale q_i . k_j                     j in K_i          real logits
    sbar_ic = scale q_i . kc_c + log L_c          c in C_i          virtual logits
    lse_i   = log( sum_{j in K_i} exp s_ij + sum_{c in C_i} exp sbar_ic )
    P_ij    = exp(s_ij - lse_i)                   Pt_ic = exp(sbar_ic - lse_i)
    gamma_i = sum_{c in C_i} Pt_ic                the probability mass on virtual tokens
    O_i     = sum_j P_ij v_j + sum_c Pt_ic vbar_c + T_i
    T_i     = (scale / S) gamma_i h^T q_i         the order-2 term (order 1 drops it)

The `log L_c` bias makes a virtual token stand for `L_c` tokens: `exp(sbar_ic) = L_c exp(scale
q_i . kc_c)`. The order-2 term is the first-order Taylor correction of the skipped mass,
`sum_{j in c} exp(scale q_i . k_j) v_j ~ exp(scale q_i . kc_c) [L_c vbar_c + scale (h_c)^T q_i]`,
with the per-chunk `h_c` replaced by the global `h / S`-weighted form the kernels use.
Since `gamma_i = sum_c Pt_ic`, the term can be read as every virtual token carrying the
query-dependent value `vbar_c + (scale / S) h^T q_i`, which is the view that makes the
gradient below a plain softmax gradient.

## 3. The gradient

Let `dO_i` be the upstream gradient. Write `u_a` for the value of logit `a` (real: `v_j`;
virtual: `vbar_c`) and `D'_i = sum_a P_ia (dO_i . u_a) = dO_i . (O_i - T_i)`.

Softmax-weighted sum. For a logit `z_ia` with `O_i^(0) = sum_a P_ia u_a`,
`dL/dz_ia = P_ia (dO_i . u_a - D'_i)`.

The gamma path. `T_i` depends on the logits only through `gamma_i`, with
`dL/dgamma_i = t_i := (scale / S) dO_i . (h^T q_i)` and

    dgamma_i / dz_ia = Pt_ia (1 - gamma_i)     a virtual
                     = -P_ia gamma_i           a real

Adding the two contributions:

    real:     dS_ij  = P_ij (dO_i . v_j - D'_i) - t_i gamma_i P_ij
                     = P_ij (dO_i . v_j - D_i)
    virtual:  dz_ic  = Pt_ic (dO_i . vbar_c - D'_i) + t_i Pt_ic (1 - gamma_i)
                     = Pt_ic (dO_i . vbar_c + t_i - D_i)

with `D_i = D'_i + t_i gamma_i = dO_i . O_i`, the row term of the FINAL output including the
order-2 term. This is why the exact half can be a stock block-sparse flash backward fed the
final `out` and the merged `lse`: with those two inputs its `D` and `P` are already the
augmented softmax's. The virtual side carries the extra `+ t_i` in `dPt`.

Logit derivatives:

    dq_i    = scale ( sum_j dS_ij k_j + sum_c dz_ic kc_c ) + (scale / S) gamma_i h dO_i
    dk_j   += scale sum_i dS_ij q_i
    dkc_c   = scale sum_i dz_ic q_i
    dv_j   += sum_i P_ij dO_i
    dvbar_c = sum_i Pt_ic dO_i
    dh      = (scale / S) sum_i gamma_i q_i dO_i^T          (D x D)

The last `dq` term is the direct derivative of `T_i` with respect to `q_i` at fixed `gamma`.

## 4. Chunk-statistic scatters and the h path

`kc_c` and `vbar_c` are means, so every token of the chunk receives `1/L_c` of their gradient:

    dk_j += dkc_{c(j)} / L_{c(j)}         dv_j += dvbar_{c(j)} / L_{c(j)}

`h = sum_j (k_j - kc_{c(j)}) v_j^T`:

    dv_j += (k_j - kc_c)^T dh                              (row form: (k_j - kc_c) @ dh)
    dk_j += dh v_j - (1/L_c) sum_{j' in c} dh v_j' = dh (v_j - vbar_c)    (row form: (v_j - vbar_c) @ dh^T)

The `-vbar_c` is the `-kc` centring differentiated through the mean. These scatters reach
every token of every chunk, kept or skipped, because `h` and `kc_c` are built from all of
them; a chunk no tile keeps still gets its scatter (the "dead chunk" test).

## 5. Term-by-term map

| term | reference (`_pisa_reference.pisa_backward`) | composite (`pisa.py`) | Triton (`pisa_triton.py`) |
| --- | --- | --- | --- |
| `D_i = dO_i . O_i` (final O) | `Dvec` | FA4 backward computes it from `out` | K0 preprocess `delta` from `out` |
| `P_ij`, `dS_ij`, `dq_exact`, `dk_exact`, `dv_exact` | lines after `Dvec`, masked to kept tokens, merged `LSE` | FA4 block-sparse backward (`block_mask=keep`) | K1 `_pisa_bwd_dq` exact loop; K3 `_pisa_bwd_dkdv` over `qt_idx` |
| `Pt_ic`, `gamma_i` | `Pt`, `gamma` | `_compensation`: `pt`, `gamma` | K1 virtual loop (`pt`, `gamma` stored fp32) |
| `t_i` into `dPt` | `(scale/RT) (dO * (q h)).sum` | `c` | K1 `c = taylor * rowsum(dO * r)`, stored fp32 |
| `dz_ic` | `dz = Pt (dPt - Dvec)` | `dz` | K1 `dz`; K3b `_pisa_bwd_dkcv` recomputes it with `c` |
| `dq_comp`, direct `T` term | `dz @ kc`, `gamma (dO @ h^T)` | same | K1 epilogue `acc * out_scale + taylor * gamma * dot(dO, hb^T)` |
| `dkc_c`, `dvbar_c` | `dz^T @ q`, `Pt^T @ dO` | same | K3b partials over 512-row slices, summed in a fixed order in K3 |
| `dh` | `(scale/RT) einsum(gamma, q, dO)` | same | K2 `bmm(bf16(gamma q)^T, dO)`, `taylor` applied in K3 |
| scatters `dkc/L`, `dvbar/L`, `(v - vbar) dh^T`, `(k - kc) dh` | `dk_scatter`, `dv_scatter` | `dk_s`, `dv_s` | K3 epilogue |

Scale modes (`_launch`): plain mode applies `scale` after the dot in fp32 (`qk_scale_log2 =
scale log2e`, `out_scale = scale`, `taylor = scale / S`); folded mode receives `q_hat = q scale
log2e` and returns `dq_hat` (`qk_scale_log2 = 1`, `out_scale = 1 / log2e`, `taylor = scale /
(S scale log2e)`), which leaves `dk` and `dv` in real units: `c = taylor dO . (q_hat h) =
(scale/S) dO . (q h)` and `dkc = dz^T q_hat / log2e = scale dz^T q`. The merged lse is
converted once, `lse2 = lse log2e`, and the length bias enters as `log2 L_c`.

## 6. What the reference does not differentiate

Nothing besides the keep set. `log L_c` and `S` are constants. The reference backward is the
exact gradient of `pisa_forward` (fp64 `gradcheck`, and the closed form against autograd to
1e-10, in `tests/attnbwd/reference/test_pisa_reference.py`). The composite and the Triton
pipeline implement the same terms; the only differences are rounding points, listed next.

## 7. Rounding points and their expected effect

Triton path (bf16 unless noted): `kc`, `vbar = bf16(fp32(vc) / L)`, `hb = bf16(h)` used in
both `q @ h` and `dO @ h^T`, `ds` and `dz` before their dots, `pt`, `p_v` (the dv operand,
exact or byte-estimated), `bf16(gamma q)` in K2, `bf16(taylor dh)`, `bf16(v - vbar)`,
`bf16(k - kc)` in the K3 epilogue, and the final stores. Kept fp32: `gamma`, `c`, `delta`,
`lse2`, the `dkc`/`dvbar` partials, every accumulator.

Each rounding is a `2^-9` relative perturbation of one term, except two that enter an
exponent: the virtual logit `sbar_ic = scale q_i . kc_c` moves by `scale q_i . delta kc_c`,
and the Taylor term moves with `delta h`. With `|q| |kc| scale` of order 20 (typical block)
a bf16 `kc` shifts `sbar` by about 0.05 nats, a 5% change of `Pt`; with order 1300 (block 0
of Qwen-Image-2512, QK-norm weights up to 66) the shift is tens of nats and `Pt` is
meaningless. The composite path carries the same `kc` rounding because omni's forward stores
`kc` in bf16, so the conditioning is a property of the forward, not of either backward.

A second effect of rounding `dS` to bf16 before `dS @ k` (both engines do it; FA4 and every
flash backward does) is that the row sums `sum_j dS_ij = 0` no longer hold exactly, and the
residual multiplies the mean key: `dq_i` gains `scale (sum_j dS_ij) kc`. This is harmless when
keys are centred and small, and grows with `|kc| / spread(k)`; `test_ds_rowsum_identity`
measures it per regime.

## 8. Where omni's forward departs from the reference

* `prob` (the virtual `Pt` relative to the running max) is rounded to bf16 before `@ vc`.
* `vc` is a bf16 sum; `vbar` is implicit (`len` in the normaliser), so the backward's
  `vbar = bf16(fp32(vc)/L)` is rounded twice.
* `h` is accumulated in fp32 by atomics (non-deterministic order) from bf16-centred rows;
  the order-2 term uses `bf16(h)`; the backward uses the forward's `h` (coupled path) and
  rounds it the same way.
* The virtual logit carries no `+ log L` bias; the length multiplies the mass in the
  denominator instead, which is the same function.
* No clamping anywhere; the online max keeps every exponent at most 0, so large logits are
  finite as long as the exact half's `lse` is.
* No row max of the real scores is exported, so `p_byte` (the byte-estimated `P` of the
  MXFP8 exact half) can only be built relative to the merged `lse`, not on the forward's
  grid; and the PiSA forward used in training has an FA4 bf16 exact half with exact `P`, so a
  byte-estimated `P` in `dV` is not the gradient of that forward.

## 9. Regimes (filled by the tests)

The synthetic regimes (`tests/_inputs.py::REGIMES`) multiply the flat case's within-chunk
logit spread (std 0.25 at D = 128) by 1, 6, 48 and 144 (spreads 0.25, 1.5, 12, 36) through a
per-channel gain on q and k (`make_qkv_sharp`, gains about 1, 4.9, 13.9, 24). Beyond a spread
of a few tens the softmax is one-hot in fp32 and the compensation carries no mass, so the
genuinely ill-conditioned regime of Qwen-Image-2512's block 0 (spread about 1300) is covered
by the captured fixtures, not by synthetic inputs.

| regime | within-chunk logit spread | reference vs Triton (floor ratios dq/dk/dv) | Triton vs composite rRMSE | `kc` rounding sensitivity | `dS` row-sum leak | note |
| --- | --- | --- | --- | --- | --- | --- |
| flat (x1) | 0.25 | | | | | parity suite regime |
| typical (x6) | 1.5 | | | | | most Qwen blocks (measured spread 1 to 3) |
| sharp (x48) | 12 | | | | | |
| extreme (x144) | 36 | | | | | one-hot softmax |
| real block 20 | | | | | | fixture |
| real block 52 / 58 | about 130 to 180 | | | | | fixture |
| real block 0 | about 1300 | | | | | fixture, dense in the training policy |

## 10. Verification map

| claim | test |
| --- | --- |
| reference backward is the gradient of the reference forward | `tests/attnbwd/reference/test_pisa_reference.py` (gradcheck, closed form vs autograd) |
| Triton equals the reference at the bf16 floor on flat inputs | `test_pisa_triton.py::test_parity_with_reference`, `::test_all_virtual_matches_reference`, `::test_dead_chunk_gets_scatter_only` |
| both engines equal the reference and each other on one omni forward state | `test_pisa.py::test_engine_triton_matches_fa4_same_state`, `::test_engine_triton_matches_fa4_autograd` |
| behaviour per regime | `test_pisa_triton.py::test_sharp_regime_vs_reference`, `test_pisa.py::test_sharp_regime_engines` |
| conditioning of the virtual logit under bf16 `kc` | `test_pisa.py::test_kc_rounding_sensitivity` |
| `dS` row-sum leak | `test_pisa.py::test_ds_rowsum_identity` |
| the backward is the derivative of the production forward (flat) | `test_pisa.py::test_directional_derivative_production_forward` |
| real activations of Qwen-Image-2512 | `test_pisa_fixtures.py` (Triton vs composite, vs reference, determinism, `p_byte` dv) |
| `p_byte` reachable and `dq`/`dk` unaffected | `test_pisa_triton.py::test_p_byte_through_backend`, `test_pisa.py::test_p_byte_rejected_on_fa4` |
| allocator survives checkpoint recompute | `test_pisa.py::test_checkpoint_recompute_has_allocator` |

## 11. Open items

* Two `transpose_kept` implementations (`pisa_triton._kept_meta`, `pisa_gate_triton`).
* Byte-consistent `dV` needs the MXFP8 forward to export its lazy row max.
* The spec document places `taylor` in K2; the code applies it in K3 (same result).
