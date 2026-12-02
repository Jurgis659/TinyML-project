# How to present the project (poster, 3 December 2026)

Notes for the team. The forward kernel's speed comes from Xin's internal implementation,
measured on one NVIDIA B300
([`vc-internal-forward`](../benchmarks/results/proposal-study/vc-internal-forward/README.md));
that kernel is not in this repository. Every other number is ours, from one NVIDIA B200 on
2 December 2026, branch `perf/vc-forward-fp8`
([`vc-cuda-kernels`](../benchmarks/results/proposal-study/vc-cuda-kernels/README.md),
[`vc-cuda-latency`](../benchmarks/results/proposal-study/vc-cuda-latency/README.md)).

## The three things to say

1. **We implemented the backward pass for VC-Attention.** The paper only has the 8-bit
   forward for inference. We built the backward as a CUDA kernel, so a model can train with
   8-bit attention end to end.
2. **The kernels are faster than FA4. This is the result to lead with.** Kernel against
   kernel, the VC forward is 1.35 to 1.81x faster than FA4 and the VC backward is 1.27 to
   1.45x faster than FA4's backward.
3. **Training with it works.** A Qwen-Image LoRA fine-tune reaches the same loss as FA2, and
   toy fits match FA2, FA4 and FP32. We did not optimize the full training step: the code
   around the kernels (quantization, grouping, PyTorch glue) makes the fine-tune 4% slower
   than FA2, and a whole forward plus backward 30% slower than FA4. That is engineering left
   to do, not a limit of the method.

## Kernel speed against FA4

The attention kernel alone, operands already quantized, as the VC paper measures it, against
FA4's whole call on the same GPU.

Forward kernel (Xin's internal implementation, one B300, batch 1, 24 heads, GPU time):

| Tokens | FA4 forward | VC forward kernel | Speedup |
| ---: | ---: | ---: | ---: |
| 1,024 | 15 us | 11 us | 1.35x |
| 2,048 | 45 us | 29 us | 1.54x |
| 4,224 | 127 us | 77 us | 1.65x |
| 8,192 | 466 us | 257 us | 1.81x |

The paper reports 1.59x over FA4 for its forward kernel on a B200.

Backward kernel (this repository, one B200, mean wall-clock of the kernel launched directly;
smaller shapes are left out because call overhead dominates them):

| Batch, tokens, heads | FA4 backward | VC backward kernel | Speedup |
| --- | ---: | ---: | ---: |
| 1, 8,192, 2 | 0.207 ms | 0.143 ms | 1.45x |
| 1, 4,096, 8 | 0.218 ms | 0.150 ms | 1.45x |
| 1, 8,192, 8 | 0.631 ms | 0.497 ms | 1.27x |
| 1, 4,224, 24 | 0.543 ms | 0.419 ms | 1.30x |
| 2, 4,224, 24 | 1.036 ms | 0.758 ms | 1.37x |

## Results of every experiment

Baselines are dense FA2 and dense FA4 with no sparsity. Apart from the first row, everything
is measured on our B200 with the kernels in this repository; whole-call speed is GPU kernel
time at the largest shape (batch 2, 4,224 tokens, 24 heads, width 128).

| Experiment | FA2 | FA4 | VC | In one line |
| --- | ---: | ---: | ---: | --- |
| Forward kernel only (Xin, B300, 4,224 tokens, 24 heads) | not run | 127 us | 77 us | 1.65x faster than FA4 (1.35 to 1.81x over four lengths) |
| Backward kernel only (wall-clock; 1, 4,224, 24) | 1.761 ms | 0.543 ms | 0.419 ms | 1.30x faster than FA4 (1.27 to 1.45x over five shapes) |
| Whole forward (with quantization and k-means) | 1.132 ms | 0.397 ms | 0.726 ms | 1.6x faster than FA2, 1.8x slower than FA4 |
| Whole backward (with preparation and gradient mapping) | 3.083 ms | 0.948 ms | 1.085 ms | 2.8x faster than FA2, 14% slower than FA4 |
| Forward + backward | 4.215 ms | 1.390 ms | 1.807 ms | 2.3x faster than FA2, 30% slower than FA4 |
| Gradient error vs exact attention, random inputs | 0.0024 | 0.0024 | 0.073 | VC is 8-bit, so about 7% off |
| Gradient error vs exact attention, Qwen activations | 0.0040 | 0.0041 | 0.092 | same, and the direction agrees (cosine 0.997) |
| Toy function fits, held-out R² (five functions) | 0.9945 to 0.9997 | same | same | within 0.0003 of FA2, FA4 and FP32 |
| Qwen-Image fine-tune, mean loss of last 20 steps | 0.0915 | not run | 0.0921 | same loss |
| Qwen-Image fine-tune, 1,000 steps | 783 s | not run | 816 s | 4% slower than FA2 |
| Multi-GPU scaling, 8 B200s (older Triton prototype) | 6.56x | not run | 6.82x | scales like FA2; not rerun with the CUDA kernels |

### Whole backward call, all shapes

| Batch, tokens, heads | FA2 | FA4 | VC | VC vs FA2 | VC vs FA4 |
| --- | ---: | ---: | ---: | --- | --- |
| 1, 8,192, 2 | 0.537 ms | 0.132 ms | 0.164 ms | 3.3x faster | 24% slower |
| 1, 8,192, 8 | 2.119 ms | 0.560 ms | 0.596 ms | 3.6x faster | 6% slower |
| 1, 4,224, 24 | 1.678 ms | 0.473 ms | 0.564 ms | 3.0x faster | 19% slower |
| 2, 4,224, 24 | 3.083 ms | 0.948 ms | 1.085 ms | 2.8x faster | 14% slower |

## Things to be careful about

- **Kernel time against whole-call time.** The speedups over FA4 are for the kernels alone.
  A whole VC call also quantizes its operands and maps the gradients back, and with that it
  is slower than FA4: 1.8x in the forward and 14% in the backward. Always say which one a
  number is. For training say "same loss, step time not optimized", not "faster training".
- **The forward kernel number is from a different GPU and a different kernel.** It is Xin's
  internal kernel on a B300; the whole-forward and training numbers use the forward kernel
  in this repository on a B200, which is 1.2 to 1.3x faster than FA4 at 24 heads. Compare
  each number against the FA4 measured beside it, never across the two GPUs.
- **Accuracy.** VC's gradients are not exact: 5 to 9% relative error against exact attention,
  by design of the 8-bit math. The claim is that training still converges to the same loss,
  which the toy fits and the Qwen-Image fine-tune show. Do not claim VC is more accurate than
  FA2; the old Triton prototype looked that way only because its backward ran in BF16.
- **Final image PSNR is noisy.** One image, one seed. In this run FA2 ended at 20.6 dB and VC
  at 24.8 dB; in a run earlier the same day FA2 ended at 24.0 dB and VC at 25.1 dB. Show the
  loss curves and the sample images, and do not claim VC gives better images.
- **FA4 is missing from the Qwen-Image fine-tune**: the training script has no FA4 path. The
  FA4 comparison comes from the latency benchmarks and the toy fits.
- **Sparse and PiSA baselines** skip part of the attention computation, so we leave them out
  of the speed comparison.
- **Old numbers.** Results under `benchmarks/results/proposal-study` outside
  `vc-cuda-kernels/` are the Triton prototype. Use the new directory for the poster, except
  for the multi-GPU scaling experiment.

## Why the whole step is behind FA4, and what comes next

The kernels win; the code around them loses the time. At the largest shape the forward spends
0.31 ms in the attention kernel, 0.33 ms in quantization on every call and 0.33 ms in k-means
every fourth call. The backward kernel takes 0.76 ms of wall-clock there, and preparing its
operands and mapping the gradients back bring the whole call past FA4's. Next steps: bring the internal forward kernel together
with the fused quantization kernels here, cut quantization (it should cost far less than
attention), and remove the launch overhead of the wrapper.

## Where things are

- Code: `kernels/tcgen05/vc_bwd.cu` (all kernels), `src/nunchux/attnbwd/vc.py` (the autograd
  function and `ValueGrouping`), `src/nunchux/attnbwd/backends/vc_cuda.py` (bindings).
- Tests: `tests/attnbwd/backends/test_vc_cuda.py`, 63 passing on the B200.
- Rerun: `python -m benchmarks.study_evaluation.run {numerics,timing,toy}`,
  `benchmarks/vc_step_latency.py`, `benchmarks/qwen_image/train.py --method {fa2,vc-cuda}`.
  Build the kernels with `scripts/build_vc_cuda.sh` and point `NUNCHUX_ATTNBWD_VC_CUDA_LIB`
  at the library.
