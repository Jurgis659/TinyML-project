# VC-Attention CUDA kernels: study rerun on one B200

Every experiment of the proposal study that the CUDA path changes, rerun on 2 December 2026 on one NVIDIA B200 (RunPod), PyTorch 2.14.0+cu130, from the branch `perf/vc-forward-fp8`. `VC CUDA` is `nunchux.attnbwd.vc.vc_attention(fwd="cuda", bwd="cuda")`: fused quantization kernels, the FP8 forward kernel and the FP8 backward kernel of `kernels/tcgen05/vc_bwd.cu`. Baselines are dense FA2 and dense FA4 with no sparsity, measured in the same session.

Two VC rows appear where speed matters. `VC CUDA` runs k-means in PyTorch on every call, so it shares its value order with the FP64 surrogate. `VC CUDA, grouping reused` is the paper's schedule: the grouping is kept per call site and k-means (CUDA kernels, warm start) runs every fourth call.

Measurements with the internal forward kernel, which is not in this repository, are in `../vc-internal-forward`. How to present all of it: `docs/presentation-notes.md`.

Not rerun: the multi-GPU FSDP scaling experiment (`../qwen-fsdp`), which needs 2 to 8 B200s on one host.

## Latency (`latency/vc_step_latency.json`)

`benchmarks/vc_step_latency.py`, mean of 20 calls after 8 warmups, width 128, BF16. GPU time is the profiler's kernel events; wall-clock is synchronized. Milliseconds, GPU / wall.

**Forward**

| Batch, tokens, heads | FA2 | FA4 | VC (grouping reused) | VC, k-means every call (PyTorch) |
| --- | ---: | ---: | ---: | ---: |
| 1, 8,192, 2 | 0.235 / 0.238 | 0.121 / 0.125 | 0.113 / 0.158 | 1.600 / 3.054 |
| 1, 8,192, 8 | 0.801 / 0.804 | 0.243 / 0.247 | 0.386 / 0.390 | 2.899 / 2.943 |
| 1, 4,224, 24 | 0.623 / 0.626 | 0.200 / 0.205 | 0.394 / 0.402 | 2.676 / 2.938 |
| 2, 4,224, 24 | 1.132 / 1.138 | 0.397 / 0.404 | 0.726 / 0.733 | 4.059 / 4.074 |

**Backward**

| Batch, tokens, heads | FA2 | FA4 | VC (grouping reused) |
| --- | ---: | ---: | ---: |
| 1, 8,192, 2 | 0.537 / 1.052 | 0.132 / 0.661 | 0.164 / 2.164 |
| 1, 8,192, 8 | 2.119 / 2.145 | 0.560 / 0.611 | 0.596 / 2.195 |
| 1, 4,224, 24 | 1.678 / 1.704 | 0.473 / 1.340 | 0.564 / 2.269 |
| 2, 4,224, 24 | 3.083 / 3.113 | 0.948 / 1.264 | 1.085 / 2.374 |

**Forward + backward**

| Batch, tokens, heads | FA2 | FA4 | VC (grouping reused) |
| --- | ---: | ---: | ---: |
| 1, 8,192, 2 | 0.773 / 1.291 | 0.270 / 1.941 | 0.279 / 3.133 |
| 1, 8,192, 8 | 2.920 / 2.930 | 0.837 / 1.817 | 0.985 / 3.241 |
| 1, 4,224, 24 | 2.300 / 2.313 | 0.694 / 1.782 | 0.958 / 3.285 |
| 2, 4,224, 24 | 4.215 / 4.225 | 1.390 / 1.983 | 1.807 / 3.139 |

**VC forward stages**

| Batch, tokens, heads | Attention kernel | Quantization | k-means kernels, warm (2 iterations) | k-means kernels, cold (6) | k-means, PyTorch (6) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1, 8,192, 2 | 0.053 / 0.055 | 0.036 / 0.083 | 0.091 / 0.094 | 0.316 / 0.323 | 1.511 / 2.650 |
| 1, 8,192, 8 | 0.199 / 0.202 | 0.139 / 0.140 | 0.170 / 0.173 | 0.562 / 0.569 | 2.560 / 2.596 |
| 1, 4,224, 24 | 0.169 / 0.170 | 0.174 / 0.178 | 0.193 / 0.197 | 0.655 / 0.666 | 2.330 / 2.573 |
| 2, 4,224, 24 | 0.310 / 0.312 | 0.331 / 0.335 | 0.330 / 0.334 | 1.072 / 1.086 | 3.415 / 3.433 |

At the largest shape, in GPU time: the forward kernel alone is 1.28x faster than FA4's forward; the whole VC forward takes 1.83x FA4's time, the backward 1.15x, and forward plus backward 1.30x. Wall-clock is further behind because the VC wrapper launches many small kernels from Python.

## Accuracy (`synthetic/`, `captured/`)

`python -m benchmarks.study_evaluation.run numerics`. Worst relative error (rRMSE) over the cases of a row. "Own surrogate" is each method's FP64 reference (for VC, the straight-through graph of the low-bit forward); "exact" is dense FP64 attention. Captured inputs are Qwen-Image block 30 activations, 512 tokens.

| Inputs | Method | Output vs own surrogate | Worst gradient vs own surrogate | Output vs exact | dQ vs exact | dK vs exact | dV vs exact | dQ cosine vs exact |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| peaked | Dense FA2 | 0.0014 | 0.2304 | 0.0014 | 0.2304 | 0.2065 | 0.0017 | 0.97519 |
| peaked | Dense FA4 | 0.0014 | 0.2291 | 0.0014 | 0.2291 | 0.2053 | 0.0017 | 0.97539 |
| peaked | VC CUDA | 0.0017 | 0.3203 | 0.0264 | 0.3293 | 0.2962 | 0.0266 | 0.95046 |
| random | Dense FA2 | 0.0022 | 0.0024 | 0.0022 | 0.0024 | 0.0024 | 0.0024 | 1.00000 |
| random | Dense FA4 | 0.0023 | 0.0024 | 0.0023 | 0.0024 | 0.0024 | 0.0024 | 1.00000 |
| random | VC CUDA | 0.0017 | 0.0493 | 0.0582 | 0.0734 | 0.0727 | 0.0566 | 0.99730 |
| captured | Dense FA2 | 0.0018 | 0.0040 | 0.0018 | 0.0040 | 0.0027 | 0.0024 | 0.99999 |
| captured | Dense FA4 | 0.0018 | 0.0041 | 0.0018 | 0.0041 | 0.0026 | 0.0024 | 0.99999 |
| captured | VC CUDA | 0.0017 | 0.0476 | 0.0465 | 0.0759 | 0.0923 | 0.0400 | 0.99717 |

The VC forward kernel reproduces its surrogate's output to the BF16 floor (0.0017). The VC gradients differ from the surrogate by about 5% on random and captured inputs and up to 32% on peaked inputs: the FP8 backward quantises the probabilities and the incoming gradient again. These numbers are the same to the fourth digit as with the FP64 forward model and the PyTorch quantization that the kernels replace, so the kernels added no error of their own.

## Study timing (`timing/`)

`run timing`, median synchronized wall-clock of 15 calls after 3 warmups, batch 1, 2 heads, in microseconds. At these small shapes the time is mostly Python and launch overhead, not kernel time.

| Tokens | Phase | Dense FA2 | Dense FA4 | VC CUDA | VC CUDA, grouping reused |
| ---: | --- | ---: | ---: | ---: | ---: |
| 512 | backward | 1,014 | 1,440 | 2,242 | 2,222 |
| 512 | combined | 1,399 | 1,981 | 8,615 | 2,988 |
| 512 | forward | 135 | 102 | 2,199 | 389 |
| 1,024 | backward | 1,134 | 1,321 | 2,351 | 2,313 |
| 1,024 | combined | 1,510 | 2,003 | 8,752 | 3,036 |
| 1,024 | forward | 151 | 290 | 2,658 | 349 |
| 2,048 | backward | 1,061 | 1,371 | 2,349 | 2,246 |
| 2,048 | combined | 1,272 | 2,024 | 8,660 | 3,022 |
| 2,048 | forward | 167 | 280 | 4,328 | 377 |

## Toy function fits (`toy/`)

`run toy`, 250 steps, 512 tokens. Held-out R² (1.0 is a perfect fit) and mean wall-clock per training step.

| Function | Full precision | Dense FA2 | Dense FA4 | VC CUDA | VC CUDA, grouping reused |
| --- | ---: | ---: | ---: | ---: | ---: |
| `y = sin(3x) + 0.5x` | 0.99445 | 0.99453 | 0.99454 | 0.99475 | 0.99458 |
| `y = 2x - 1` | 0.99968 | 0.99968 | 0.99968 | 0.99966 | 0.99963 |
| `y = x^2 + x` | 0.99776 | 0.99777 | 0.99774 | 0.99743 | 0.99762 |
| `y = sin(x)` | 0.99857 | 0.99857 | 0.99857 | 0.99880 | 0.99873 |
| `y = sin(2x) + cos(3x)` | 0.99752 | 0.99753 | 0.99752 | 0.99738 | 0.99745 |
| Mean ms per step | 6.16 | 5.42 | 6.11 | 12.54 | 6.90 |

## Qwen-Image single-prompt LoRA fine-tune (`qwen/`)

`benchmarks/qwen_image/train.py`, 1,000 steps, rank-16 LoRA, one image, the two runs one after the other alone on the GPU. VC runs its FP8 forward and backward in all 60 attention layers, with one reused grouping per layer.

| Measure | FA2 | VC CUDA |
| --- | ---: | ---: |
| Sample PSNR at step 0 (dB) | 8.54 | 8.47 |
| Sample PSNR at step 100 (dB) | 10.04 | 9.87 |
| Sample PSNR at step 500 (dB) | 15.64 | 12.97 |
| Sample PSNR at step 1,000 (dB) | 20.63 | 24.83 |
| Mean loss, last 20 steps | 0.0915 | 0.0921 |
| Final step loss | 0.0227 | 0.0232 |
| Training time (s) | 783 | 816 |
| Peak GPU memory (GiB) | 39.75 | 41.10 |

VC trains to the same loss as FA2 and takes 4% longer. The step-1,000 PSNR is one image and one seed and moves by several dB between runs: the same FA2 configuration gave 24.0 dB in an earlier run on this day and VC 25.1 dB. That earlier run, with PyTorch quantization and k-means on every call and a shared GPU, took 808 s for FA2 and 1,346 s for VC. Model checkpoints (`resume.pt`) and the captured activations (`qkv.pt`) are not stored here; `train.log` is the console log of both runs.
