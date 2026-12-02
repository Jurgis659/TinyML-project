# VC-Attention training prototype

The prototype implements the value-smoothing decomposition and direct E4M3 probability encoding from equations 6 and 7 of [VC-Attention](https://arxiv.org/abs/2609.15810). It targets non-causal attention with BF16 queries and keys. The value residuals and the probabilities used in the residual product are quantized to E4M3. This training prototype omits the inference paper's low-bit QK path, tensor-core FP8 instruction tuning, and fused RoPE preprocessing.

## Forward

The reference groups value tokens separately for each head. The same permutation reorders keys and values. Each consecutive block of up to 128 sorted values has mean $\mu_j$. Subtract that mean, quantize the residuals with one scale per value channel across all blocks, and decode them to get $R_j$.

During online softmax, let $m_j$ be the running maximum through block $j$. For a score $s$ in that block, define $u=(s-m_j)\log_2(e)$. The residual product uses $C=\mathrm{decode}_{E4M3}(\mathrm{clip}(\mathrm{round}(8u+119.65),0,120))/256$. The block-mean product and normalizer use the exact exponential. Both contributions are rescaled when the running maximum changes.

Let $L$ be the final natural log-sum-exp of the row, $P=\exp(s-L)$, and $B=C\exp(m_j-L)$. The normalized output is

$$O=\sum_j \left(B_j R_j + (P_j\mathbf{1})\mu_j^\top\right).$$

## Backward

The gradient calculation holds the permutation, quantizer scales, and running maxima fixed. Residual quantization uses the identity straight-through derivative. ExpCast uses the derivative of the unrounded exponential. For upstream gradient $G$,

$$dS_j=P_j\odot\left(G(R_j+\mathbf{1}\mu_j^\top)^\top-\mathrm{rowsum}(G\odot O)\right).$$

The query and key gradients follow from the scaled QK product. The sorted value gradient starts at $dR_j=B_j^\top G$. Each value in the block also receives its share of the difference between the exact mean path and the quantized residual path.

$$dV_j=dR_j+\mathbf{1}\,\mathrm{mean}_{\mathrm{keys}}\left((P_j-B_j)^\top G\right).$$

For a short final tile the mean uses its actual length. The GPU implementation scatters $dK$ and $dV$ back to the original token order. Each program owns its output rows, so the computation needs no atomic gradient updates. The forward saves the running maximum for each row and key tile. That allows backward to reproduce the actual encoded weights even when a later tile raises the maximum.

## Verification

```sh
PYTHONPATH=src:tests python -m pytest -q tests/attnbwd/test_vc_reference.py
PYTHONPATH=src:tests python benchmarks/proposal_vc_preflight.py --output /tmp/vc-preflight.json
```

The GPU check runs the actual tiled forward and backward against separate PyTorch references at FP64 and BF16. It reports relative RMS error, cosine similarity, maximum absolute error, and bitwise repeatability for the output and all three gradients. It covers a single block, unequal sequence lengths with truncated tiles and multiple heads, and a peaked score distribution. Its pass threshold for each tensor is three times its observed BF16 reference error or $5\times10^{-4}$, whichever is larger. Captured Qwen-Image activations, timing, memory, and end-to-end model quality are separate experiments.

On one NVIDIA B200, all twelve tensor checks passed and the repeated runs were bitwise identical. Across the twelve output and gradient comparisons, relative RMS error versus the FP64 VC surrogate ranged from 0.001612 to 0.001686. This checks implementation error for the chosen surrogate. Agreement with ordinary dense attention and downstream training quality need their own measurements. [B200 preflight measurements](evidence/vc-training-preflight-b200.json)
