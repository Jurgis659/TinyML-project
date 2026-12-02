# How to present the project (poster, 3 December 2026)

Notes for the team. Every number is from one NVIDIA B200 on 2 December 2026, branch
`perf/vc-forward-fp8`. Tables, raw files and commands are in
[`benchmarks/results/proposal-study/vc-cuda-kernels`](../benchmarks/results/proposal-study/vc-cuda-kernels/README.md).

## The three things to say

1. **We implemented the backward pass for VC-Attention.** The paper only has the 8-bit
   forward for inference. We built the backward as a CUDA kernel, so a model can train with
   8-bit attention end to end.
2. **The kernels are faster than FA4. This is the result to lead with.** Kernel against
   kernel, the VC forward is 1.2 to 2.3x faster than FA4 with the kernel in this repository
   and 1.35 to 1.81x with the internal one, and the VC backward kernel is 1.27 to 1.45x
   faster than FA4's backward on our B200 (1.15 to 1.20x in Xin's measurement on a B300).
3. **Training with it works.** Qwen-Image LoRA fine-tunes reach the same loss and image
   quality as FA2 and FA4. We did not optimize the full training step: the code around the
   kernels (quantization, grouping, PyTorch glue) makes a whole step 4% slower than FA2 and
   18 to 30% slower than FA4. That is engineering left to do, not a limit of the method.

## Kernel speed against FA4

GPU time of the attention kernel alone, operands already quantized, as the VC paper measures
it. FA4 is its whole call.

Forward kernel in this repository, one B200:

| Batch, tokens, heads | FA4 | VC kernel | Speedup |
| --- | ---: | ---: | ---: |
| 1, 8,192, 2 | 0.121 ms | 0.053 ms | 2.28x |
| 1, 8,192, 8 | 0.243 ms | 0.199 ms | 1.22x |
| 1, 4,224, 24 | 0.200 ms | 0.169 ms | 1.18x |
| 2, 4,224, 24 | 0.397 ms | 0.310 ms | 1.28x |

Backward kernel in this repository, one B200, mean wall-clock of the kernel launched directly
against FA4's backward call ([`vc-cuda-latency`](../benchmarks/results/proposal-study/vc-cuda-latency/README.md);
smaller shapes are left out because call overhead dominates them):

| Batch, tokens, heads | FA4 backward | VC backward kernel | Speedup |
| --- | ---: | ---: | ---: |
| 1, 8,192, 2 | 0.207 ms | 0.143 ms | 1.45x |
| 1, 4,096, 8 | 0.218 ms | 0.150 ms | 1.45x |
| 1, 8,192, 8 | 0.631 ms | 0.497 ms | 1.27x |
| 1, 4,224, 24 | 0.543 ms | 0.419 ms | 1.30x |
| 2, 4,224, 24 | 1.036 ms | 0.758 ms | 1.37x |

Internal forward kernel and the backward kernel, one B300, batch 1, 24 heads (Xin's
measurements, [`vc-internal-forward`](../benchmarks/results/proposal-study/vc-internal-forward/README.md);
the internal forward is not in this repository):

| Tokens | FA4 forward | VC forward kernel | Speedup | FA4 backward | VC backward kernel | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 15 us | 11 us | 1.35x | 54 us | 46 us | 1.18x |
| 2,048 | 45 us | 29 us | 1.54x | 131 us | 109 us | 1.20x |
| 4,224 | 127 us | 77 us | 1.65x | 442 us | 380 us | 1.16x |
| 8,192 | 466 us | 257 us | 1.81x | 1,428 us | 1,239 us | 1.15x |

The paper reports 1.59x over FA4 for its forward kernel on a B200.

## Results of every experiment

Whole calls, on the kernels in this repository. Baselines are dense FA2 and dense FA4 with no sparsity. Speed is GPU kernel time at the
largest shape (batch 2, 4,224 tokens, 24 heads, width 128) unless a row says otherwise.

| Experiment | FA2 | FA4 | VC | In one line |
| --- | ---: | ---: | ---: | --- |
| Forward kernel only | 1.132 ms | 0.397 ms | 0.310 ms | 1.28x faster than FA4 (1.2 to 2.3x over four shapes) |
| Whole forward (with quantization and k-means) | 1.132 ms | 0.397 ms | 0.726 ms | 1.6x faster than FA2, 1.8x slower than FA4 |
| Backward only | 3.083 ms | 0.948 ms | 1.085 ms | 2.8x faster than FA2, 14% slower than FA4 |
| Forward + backward | 4.215 ms | 1.390 ms | 1.807 ms | 2.3x faster than FA2, 30% slower than FA4 |
| Gradient error vs exact attention, random inputs | 0.0024 | 0.0024 | 0.073 | VC is 8-bit, so about 7% off |
| Gradient error vs exact attention, Qwen activations | 0.0040 | 0.0041 | 0.092 | same, and the direction agrees (cosine 0.997) |
| Toy function fits, held-out R² (five functions) | 0.9945 to 0.9997 | same | same | within 0.0003 of FA2, FA4 and FP32 |
| Qwen-Image fine-tune, mean loss of last 20 steps | 0.0915 | not run | 0.0921 | same loss |
| Qwen-Image fine-tune, 1,000 steps | 783 s | not run | 816 s | 4% slower than FA2 |
| Qwen-Image-2512 fine-tune, internal forward, B300 (Xin) | not run | 0.556 s/step, loss 0.00428 | 0.654 s/step, loss 0.00453 | same loss and PSNR (32.0 against 31.7 dB), 18% slower than FA4 |
| Multi-GPU scaling, 8 B200s (older Triton prototype) | 6.56x | not run | 6.82x | scales like FA2; not rerun with the CUDA kernels |

### Backward pass only, all shapes

| Batch, tokens, heads | FA2 | FA4 | VC | VC vs FA2 | VC vs FA4 |
| --- | ---: | ---: | ---: | --- | --- |
| 1, 8,192, 2 | 0.537 ms | 0.132 ms | 0.164 ms | 3.3x faster | 24% slower |
| 1, 8,192, 8 | 2.119 ms | 0.560 ms | 0.596 ms | 3.6x faster | 6% slower |
| 1, 4,224, 24 | 1.678 ms | 0.473 ms | 0.564 ms | 3.0x faster | 19% slower |
| 2, 4,224, 24 | 3.083 ms | 0.948 ms | 1.085 ms | 2.8x faster | 14% slower |

## Things to be careful about

- **Kernel time against whole-call time.** The speedups over FA4 are for the kernels alone.
  A whole VC call also quantizes its operands and runs glue code, and with that it is slower
  than FA4: 1.8x in the forward and 14% in the backward here, more with the internal forward,
  whose PyTorch glue costs eleven times its kernel. Always say which one a number is. For
  training say "same loss, step time not optimized", not "faster training".
- **Accuracy.** VC's gradients are not exact: 5 to 9% relative error against exact attention,
  by design of the 8-bit math. The claim is that training still converges to the same loss,
  which the toy fits and the Qwen-Image fine-tune show. Do not claim VC is more accurate than
  FA2; the old Triton prototype looked that way only because its backward ran in BF16.
- **Final image PSNR is noisy.** One image, one seed. In this run FA2 ended at 20.6 dB and VC
  at 24.8 dB; in a run earlier the same day FA2 ended at 24.0 dB and VC at 25.1 dB. Show the
  loss curves and the sample images, and do not claim VC gives better images.
- **FA4 is missing from our Qwen-Image fine-tune**: the training script has no FA4 path. The
  full-training comparison with FA4 is Xin's run, on a different model version, LoRA rank,
  resolution and GPU, so do not mix its numbers with ours in one table.
- **B200 and B300 numbers are not comparable in absolute time.** Compare each against the FA4
  measured on the same GPU.
- **Sparse and PiSA baselines** skip part of the attention computation, so we leave them out
  of the speed comparison.
- **Old numbers.** Results under `benchmarks/results/proposal-study` outside
  `vc-cuda-kernels/` are the Triton prototype. Use the new directory for the poster, except
  for the multi-GPU scaling experiment.

## Why the whole step is behind FA4, and what comes next

The kernels win; the code around them loses the time. With the kernels in this repository,
at the largest shape the forward spends 0.31 ms in the attention kernel, 0.33 ms in
quantization on every call and 0.33 ms in k-means every fourth call. With the internal
forward at 4,224 tokens, the attention kernel takes 77 us and PyTorch glue 860 us. Next steps:
join the internal forward kernel with the fused quantization kernels here, cut quantization
(it should cost far less than attention), and remove the launch overhead of the wrapper.

## Where things are

- Code: `kernels/tcgen05/vc_bwd.cu` (all kernels), `src/nunchux/attnbwd/vc.py` (the autograd
  function and `ValueGrouping`), `src/nunchux/attnbwd/backends/vc_cuda.py` (bindings).
- Tests: `tests/attnbwd/backends/test_vc_cuda.py`, 63 passing on the B200.
- Rerun: `python -m benchmarks.study_evaluation.run {numerics,timing,toy}`,
  `benchmarks/vc_step_latency.py`, `benchmarks/qwen_image/train.py --method {fa2,vc-cuda}`.
  Build the kernels with `scripts/build_vc_cuda.sh` and point `NUNCHUX_ATTNBWD_VC_CUDA_LIB`
  at the library.
