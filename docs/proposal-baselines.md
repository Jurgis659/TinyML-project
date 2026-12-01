# Attention baselines for the VC-Attention proposal

`benchmarks/proposal_baselines.py` accepts unpadded, non-causal joint self-attention in BF16 with shape [batch, tokens, heads, 128]. Callers with padding should gather the valid tokens of each example before attention and restore their original positions afterward. A partial final key chunk contributes only its real tokens.

- **Dense FA2.** The adapter calls the explicit NVIDIA ATen FlashAttention operation. In PyTorch 2.14.0, its CUDA [forward](https://github.com/pytorch/pytorch/blob/v2.14.0/aten/src/ATen/native/transformers/cuda/attention.cu#L577) and [backward](https://github.com/pytorch/pytorch/blob/v2.14.0/aten/src/ATen/native/transformers/cuda/attention_backward.cu#L196) call Dao's bundled FlashAttention kernels. The [pinned upstream source](https://github.com/Dao-AILab/flash-attention/blob/14c377950125c70b7a9dabf9c561fca53715ac7d/flash_attn/__init__.py) identifies version 2.8.4. Runtime profiling checks that both specific ATen operations executed.
- **Sparse (FA4).** FA4 computes the kept blocks exactly in forward and backward. Query tiles have 256 rows and key chunks have 128 tokens. The final partial query tile has zero upstream gradient on padded rows in backward.
- **PiSA (FA4).** The kept set is identical to Sparse (FA4) for identical inputs and keep density. The exact contribution comes from the public FA4 block-sparse kernel. Each skipped chunk contributes its actual length, average key and value, and the order-2 covariance correction. The composite backward passes the merged output and normalizer to FA4, then adds the analytical virtual-token and chunk-statistic gradients. Gate selection is held fixed during differentiation.

The composite uses eager FP32 chunk statistics and compensation. Timings should be interpreted as those of this implementation. When measuring a full call, include the gate and chunk statistics in the timed region.

```sh
PYTHONPATH=src:benchmarks python benchmarks/check_proposal_baselines.py --output baseline-preflight.json
```

The preflight reports output/gradient rRMSE and cosine against a fixed-gate FP64 oracle, the BF16 reference error, and bitwise repeatability. It includes a partial chunk and sharply peaked logits. Use `--reference-only` to check virtual-chunk aggregation on CPU.

[Recorded B200 preflight](../benchmarks/results/proposal-baselines/b200-preflight.json) used PyTorch 2.14.0+cu130. Across four sequence lengths and all four measured tensors per method, the maximum rRMSE was 0.00484 for FA2 and 0.00556 for each FA4-based baseline. Minimum cosine across all methods was 0.9999845. Sparse FA4 and PiSA FA4 reproduced all 16 tensors bitwise. FA2 reproduced 13 of 16, with small run-to-run differences in query gradients.
