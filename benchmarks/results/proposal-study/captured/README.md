# Pretrained activation gradient check

All six configurations ran on a single NVIDIA B200 with PyTorch 2.14.0+cu130. Inputs came from Qwen/Qwen-Image revision `75e0b4be04f60ec59a75f475837eced720f823b6`. The Sparse (FA4) experiment captured transformer block 30 before the first optimizer update. We selected 512 positions out of 1,056 unpadded joint text–image tokens, and evaluated two heads of width 128 after query/key normalization and rotary embeddings. The upstream gradient was the same synthetic vector for every method. Every JSON links its results to the same captured fixture SHA-256 (`84ad106b9e64b371e18c51629fc3e7978dda3d9436f2bf135a74dc73fac2634c`). This measures a vector–Jacobian product on a sample of one layer’s joint activations.

| Method | Kept | Worst rRMSE vs its FP64 surrogate | Largest error / same-math BF16 floor | Output rRMSE vs dense FP64 | dQ cosine vs dense FP64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense FA2 | 100% | 0.00404 | 0.239 | 0.00176 | 0.99999 |
| VC prototype | 100% | 0.00170 | 0.112 | 0.03200 | 0.99944 |
| Sparse (FA4) | 25% | 0.00501 | 0.360 | 1.68227 | 0.45029 |
| PiSA (FA4) | 25% | 0.00589 | 0.439 | 1.41389 | 0.50608 |
| Sparse (FA4) | 50% | 0.00416 | 0.234 | 0.41558 | 0.91963 |
| PiSA (FA4) | 50% | 0.00489 | 0.275 | 0.24688 | 0.94597 |

The worst-case columns span outputs and all three gradients. Every measured kernel was below its same-math BF16 reference error for all four tensors. VC’s gradient errors against dense FP64 were 0.03365 for dQ, 0.02936 for dK and 0.00785 for dV. At 25% keep, both sparse baselines deviated substantially from dense attention on this fixture, even though their implementations were close to their respective fixed-keep surrogate.

Two automatic runs gave identical outputs and all three gradients for VC, Sparse (FA4) and PiSA (FA4). Dense FA2's dQ did not repeat bitwise, with a maximum absolute difference of 1.0. Its dQ rRMSE against FP64 was 0.00404. The complete data include automatic-vs-fixed gate checks, per-tensor cosines, rRMSE and floor ratios. See [metrics.csv](metrics.csv) and the [raw measurements](raw).
