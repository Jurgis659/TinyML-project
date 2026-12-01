# Random and sharply peaked attention

This sweep tested the four proposal implementations on a single NVIDIA B200. It contains 24 independent case/configuration measurements and 96 tensor comparisons. Each method received identical BF16 Q, K, V and upstream gradients for a given case, with batch size 1, two heads, dimension 128 and seed 22026. Sequence lengths were 512 and 1,024. Sparse methods retained 25% or 50% of key chunks. The peaked case correlates each key with its matching query. The mean maximum dense probability over the first 32 queries was 0.9978 at length 512 and 0.9955 at length 1,024, versus 0.0262 and 0.0154 for independent random inputs.

| Method | Random: worst surrogate rRMSE | Peaked: worst surrogate rRMSE | Peaked: largest error / BF16 floor | Peaked: tensors above their BF16 floor |
| --- | ---: | ---: | ---: | ---: |
| Dense FA2 | 0.00239 | 0.23038 | 12.09 | 4 / 8 |
| VC prototype | 0.00166 | 0.00176 | 0.97 | 0 / 8 |
| Sparse (FA4) | 0.00239 | 0.37898 | 19.61 | 6 / 16 |
| PiSA (FA4) | 0.00267 | 0.30109 | 16.94 | 11 / 16 |

Worst-case ratios span outputs and dQ/dK/dV at both lengths and, for sparse methods, both keep rates. The numerator is the kernel's relative RMS error against its own FP64 surrogate. The denominator is the same-math BF16 reference's relative RMS error against that surrogate. All 48 random-input comparisons were below their own floors. On peaked inputs the largest floor violations were in dQ at 512 tokens. For dense FA2 dQ in this case, rRMSE was 0.230 versus a BF16 reference rRMSE of 0.0191, and the maximum absolute error was 0.0294.

VC repeated bitwise in every measured case. Across all methods, 89 of 96 tensors repeated bitwise. All seven exceptions were dQ. Dense FA2 differed at both lengths on both input types. Sparse (FA4) differed at 1,024 tokens and 50% keep on both input types. PiSA (FA4) differed at 1,024 tokens and 50% keep on random inputs. Therefore the results support deterministic VC backward in these repetitions but do not support a blanket determinism claim for the comparison implementations.

The surrogate comparison checks implementation fidelity. The separate [per-tensor table](metrics.csv) also reports agreement with ordinary dense FP64 attention. VC's largest dense-reference rRMSE was 0.03997 on random inputs and 0.03246 on peaked inputs. Revisiting sparse predictions on a different keep set can give much larger dense-reference errors. See [raw records](raw) for exact settings, distances and maximum absolute repeat differences.
