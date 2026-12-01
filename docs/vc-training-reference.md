# VC-Attention training reference

This noncausal prototype applies the V-Smooth grouping and ExpCast probability encoding from [Li et al., §§3.2–3.3, Eqs. 4, 6 and 7](https://arxiv.org/html/2609.15810v1#S3.SS2). The design retains dense Q/K score products for training stability. It measures the contributions of the smoothed, quantized value path and the probability encoder. The inference paper also optimizes Q/K preprocessing, operand formats, and grouping reuse over diffusion timesteps. Those optimizations are outside this prototype.

## Forward

1. Group values independently per batch and head. Deterministic Lloyd iterations start from evenly spaced tokens, retain the previous center for empty clusters and sort labels stably. The default uses three updates and at most 32 clusters. Apply the same permutation to K and V. Queries keep their original order.
2. Partition this order into physical 128-key tiles. For each tile compute its channel means, subtract them, and E4M3-round the residual at one per-head/per-channel scale across keys. Each nonzero channel's absolute residual maximum maps to 448. A partial final tile uses its actual length.
3. Compute each tile's scores. Let $m_j$ be the largest score in this query row seen through tile $j$. For each score $s$ write the byte $c = \mathrm{clip}(\mathrm{roundEven}(8\log_2(e)(s-m_j)+119.65),0,120)$. Interpret the byte as E4M3FN and divide by 256 to obtain the weight for the residual value product.
4. Accumulate the block mean restoration and denominator using the exact row mass from Eq. 6. Both numerator and denominator carry earlier tiles into the new maximum with $e^{m_{j-1}-m_j}$. The training reference and its GPU counterpart retain these exact exponentials.

## Backward rule

The permutation, online maxima and residual scales are fixed for each backward pass. E4M3 residual quantization uses an identity straight-through derivative. The probability code uses the derivative of $e^{s-m_j}$, including where the forward code rounded to zero.

For each query row, $a=\mathrm{softmax}(s)$ contains the exact weights. For each element $i$ in tile $j$, the residual weight is $b_i=\mathrm{decode}(c_i)e^{m_j-\mathrm{LSE}}/256$, where $\mathrm{LSE}$ is the log-sum-exp over the whole row. Let $g$ be the output gradient, $\mu_i$ the channel means of the tile containing element $i$, $R_{q,i}$ its decoded residual and $O$ the output. The score derivative is

$$
d s_i = a_i\left[g^\top(\mu_i+R_{q,i}) - g^\top O\right].
$$

The Q/K adjoints follow from the scaled score product. Stacking rows of $a$, $b$ and $g$ as matrices $A$, $B$ and $G$, respectively, gives the value adjoint in permuted order,

$$
dV = B^\top G + \mathrm{blockmean}\left((A-B)^\top G\right).
$$

The mean is broadcast over each key tile. Scatter K and V gradients into their original token order. The block-mean term carries the derivative of mean restoration.

## Numerical validation

Run `pytest tests/attnbwd/test_vc_reference.py` with the repository source on the Python path. Tests compare the streaming PyTorch implementation with a dense FP64 adjoint constructed using the native FP8 byte format. Central differences are evaluated on a **continuous local surrogate** that freezes the discrete quantization offsets at the evaluation point. This tests the stated STE. Central differences of the discrete forward alone would instead measure its plateaus. Test cases include sharply peaked rows, partial tiles, constant and zero values, subnormal ExpCast codes and invalid permutations.

FP64 inputs accumulate in FP64. BF16 inputs are converted to FP32 for the reference calculations, and the result and input gradients return in BF16. When measuring the BF16 error floor, compare BF16 input values promoted to FP64 against the exact same values fed to the BF16 reference. A separate comparison with dense high-precision attention measures approximation error rather than an implementation defect.
