# VC component ablation

Each cell reports output rRMSE / cosine similarity against dense FP64 attention. All conditions receive the same BF16 inputs promoted to FP64. The Qwen case uses heads 0 and 1 from pretrained transformer block 30 before the first update, with 512 selected unpadded joint text/image tokens. The random and sharply peaked cases use the same shapes and seed 22026. For the peaked case, each key is a scaled copy of its query.

| Input | Dense FP64 | V-Smooth only | ExpCast only | Combined |
| --- | --- | --- | --- | --- |
| random | 0.00000 / 1.000000 | 0.02724 / 0.999629 | 0.02982 / 0.999588 | 0.03994 / 0.999219 |
| peaked | 0.00000 / 1.000000 | 0.02612 / 0.999659 | 0.00010 / 1.000000 | 0.02612 / 0.999659 |
| captured | 0.00000 / 1.000000 | 0.02843 / 0.999596 | 0.01486 / 0.999920 | 0.03196 / 0.999494 |

V-Smooth only uses the value-guided permutation, per-channel E4M3 residuals and exact probabilities. ExpCast only uses the original token order, no residual quantization and the same exact normalizer as the combined prototype. The combined variant applies ExpCast to residuals and restores group means with exact row masses. These are output effects of the named configurations, including their different token order. The data do not isolate sorting's benefit over ungrouped E4M3 value quantization.

The concentrated probability mass in the peaked case made ExpCast's output error small. On the captured Qwen tensors V-Smooth alone produced more error than ExpCast alone, and the combined error exceeded either component's individual error. This is evidence about this single capture and does not measure training convergence.

The dense-materialized combined implementation reproduced the canonical streaming reference for both outputs and the three surrogate gradients. The largest relative discrepancy was below 2e-13. [Measurements and fixture provenance](metrics.json) include per-tensor gradients, cosine and maximum absolute error. All measurements here used CPU FP64 arithmetic and provide no kernel latency estimate.

From the repository root:

```sh
PYTHONPATH=src:. python benchmarks/proposal_vc_ablation.py --captured /path/to/qkv.pt --output /tmp/vc-ablation.json
```
