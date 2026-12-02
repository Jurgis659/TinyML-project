# How to present the project (poster, 3 December 2026)

Notes for the team. Every number is from one NVIDIA B200 on 2 December 2026, branch
`perf/vc-forward-fp8`. Tables, raw files and commands are in
[`benchmarks/results/proposal-study/vc-cuda-kernels`](../benchmarks/results/proposal-study/vc-cuda-kernels/README.md).

## The three things to say

1. **We implemented the backward pass for VC-Attention.** The paper only has the 8-bit
   forward for inference. We built the backward as a CUDA kernel, plus the forward kernel,
   the quantization and the k-means grouping, so a model can train with 8-bit attention end
   to end.
2. **Training with it works and costs about the same as FA2.** A 1,000-step Qwen-Image LoRA
   fine-tune reaches the same loss and takes 816 s against FA2's 783 s (4% longer).
3. **It is not competitive with FA4 yet.** The forward kernel alone beats FA4, but the whole
   training step is about 30% slower. That is the work left, and we know where the time goes.

## Results of every experiment

Baselines are dense FA2 and dense FA4 with no sparsity. Speed is GPU kernel time at the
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
| Multi-GPU scaling, 8 B200s (older Triton prototype) | 6.56x | not run | 6.82x | scales like FA2; not rerun with the CUDA kernels |

### Backward pass only, all shapes

| Batch, tokens, heads | FA2 | FA4 | VC | VC vs FA2 | VC vs FA4 |
| --- | ---: | ---: | ---: | --- | --- |
| 1, 8,192, 2 | 0.537 ms | 0.132 ms | 0.164 ms | 3.3x faster | 24% slower |
| 1, 8,192, 8 | 2.119 ms | 0.560 ms | 0.596 ms | 3.6x faster | 6% slower |
| 1, 4,224, 24 | 1.678 ms | 0.473 ms | 0.564 ms | 3.0x faster | 19% slower |
| 2, 4,224, 24 | 3.083 ms | 0.948 ms | 1.085 ms | 2.8x faster | 14% slower |

## Things to be careful about

- **Kernel time against end-to-end time.** In GPU kernel time VC is 2 to 3x faster than FA2.
  In the real fine-tune it is 4% slower than FA2, because the PyTorch wrapper around the VC
  kernels launches many small kernels and attention is only part of a training step. Say
  "comparable to FA2 in training", not "faster than FA2".
- **Accuracy.** VC's gradients are not exact: 5 to 9% relative error against exact attention,
  by design of the 8-bit math. The claim is that training still converges to the same loss,
  which the toy fits and the Qwen-Image fine-tune show. Do not claim VC is more accurate than
  FA2; the old Triton prototype looked that way only because its backward ran in BF16.
- **Final image PSNR is noisy.** One image, one seed. In this run FA2 ended at 20.6 dB and VC
  at 24.8 dB; in a run earlier the same day FA2 ended at 24.0 dB and VC at 25.1 dB. Show the
  loss curves and the sample images, and do not claim VC gives better images.
- **FA4 is missing from the Qwen-Image fine-tune**: the training script has no FA4 path. The
  FA4 comparison comes from the latency benchmark and the toy fits.
- **Sparse and PiSA baselines** skip part of the attention computation, so we leave them out
  of the speed comparison.
- **Old numbers.** Results under `benchmarks/results/proposal-study` outside
  `vc-cuda-kernels/` are the Triton prototype. Use the new directory for the poster, except
  for the multi-GPU scaling experiment.

## Why VC is behind FA4, and what comes next

At the largest shape the VC forward spends 0.31 ms in the attention kernel, 0.33 ms in
quantization on every call, and 0.33 ms in k-means every fourth call. The backward kernel has
had no optimization pass, while the forward kernel went from slower than FA4 to 1.28x faster
in one. Next steps: optimize the backward kernel, cut quantization (it should cost far less
than attention), and remove the wrapper's launch overhead.

## Where things are

- Code: `kernels/tcgen05/vc_bwd.cu` (all kernels), `src/nunchux/attnbwd/vc.py` (the autograd
  function and `ValueGrouping`), `src/nunchux/attnbwd/backends/vc_cuda.py` (bindings).
- Tests: `tests/attnbwd/backends/test_vc_cuda.py`, 63 passing on the B200.
- Rerun: `python -m benchmarks.study_evaluation.run {numerics,timing,toy}`,
  `benchmarks/vc_step_latency.py`, `benchmarks/qwen_image/train.py --method {fa2,vc-cuda}`.
  Build the kernels with `scripts/build_vc_cuda.sh` and point `NUNCHUX_ATTNBWD_VC_CUDA_LIB`
  at the library.
