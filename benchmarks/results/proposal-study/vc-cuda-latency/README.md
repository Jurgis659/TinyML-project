# VC CUDA backward latency on B200

Backward-pass latency of the VC-Attention CUDA kernel (`kernels/tcgen05/vc_bwd.cu`, commit `4d3be4a`) against dense FA2, dense FA4 and the VC Triton prototype. Each value is the mean of 10 synchronized wall-clock calls after 5 warmup calls, in milliseconds. Inputs were BF16 with width 128 on one NVIDIA B200 (RunPod), driver 595.112.07, PyTorch 2.14.0+cu130. Measured on 2 December 2026 with `benchmarks/vc_kernel_latency.py`; raw statistics are in `vc_latency.json`.

| Batch, tokens, heads | FA2 | FA4 | VC Triton | VC CUDA kernel only | Prep + kernel | Prep + kernel, block means | Full backward via wrapper |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1, 512, 2 | 0.090 | 0.108 | 0.134 | 0.035 | 0.076 | 0.102 | 0.515 |
| 1, 1,024, 2 | 0.124 | 0.103 | 0.181 | 0.041 | 0.084 | 0.112 | 0.510 |
| 1, 2,048, 2 | 0.189 | 0.111 | 0.289 | 0.055 | 0.099 | 0.130 | 0.524 |
| 1, 4,096, 2 | 0.324 | 0.143 | 0.709 | 0.085 | 0.129 | 0.159 | 0.533 |
| 1, 8,192, 2 | 0.588 | 0.207 | 2.622 | 0.143 | 0.190 | 0.219 | 0.517 |
| 1, 4,096, 8 | 0.601 | 0.218 | 2.657 | 0.150 | 0.217 | 0.249 | 0.534 |
| 1, 8,192, 8 | 2.195 | 0.631 | 9.138 | 0.497 | 0.592 | 0.665 | 1.038 |
| 1, 4,224, 24 | 1.761 | 0.543 | 7.474 | 0.419 | 0.546 | 0.637 | 1.121 |
| 2, 4,224, 24 | 3.164 | 1.036 | 14.543 | 0.758 | 1.005 | 1.250 | 2.041 |

FA2, FA4, the VC Triton prototype and "Full backward via wrapper" are timed as one autograd backward call, so those four are like for like. "Kernel only" and "Prep + kernel" call the launcher directly and skip the autograd call overhead, which flatters them at small shapes.

On the five larger shapes the kernel alone is 1.27 to 1.45 times faster than FA4. With its preparation and block means it is 5 to 21% slower than FA4, and through the training wrapper it is 1.6 to 2.5 times slower. The wrapper never drops below about 0.5 ms.

Limits: one pod, one session, wall-clock rather than GPU-only time. The forward behind the wrapper is a PyTorch model, so only the backward is compared. The kernel's 27 tests passed on the same pod.
