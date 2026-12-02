# VC with the internal forward kernel: overfit study on one B300

Results exported by Xin Qi Liu on 2 December 2026 from the internal implementation of the VC
forward pass, which is not in this repository. Only measurements are stored here.

Qwen-Image-2512 LoRA (rank 64) overfit on one prompt for 1,000 steps at 1,024 px, one NVIDIA
B300 per arm. Arms: FA4 (dense BF16), VC (MXFP8 ExpCast forward and FP8 backward), PiSA-public
(density 0.5) and block-sparse FA4 (density 0.5). The target is a dense teacher sample, 50 steps
at CFG 4.

- `report.md`: the exported report (summary, gradient trajectory, per-kernel latency).
- `tables/`: `summary.csv`, `gradients_every10steps.csv`, `latency_whole_call.csv`,
  `vc_stage_breakdown.csv`.
- `graphs/`: 01 to 06 training curves, 07 and 08 whole-call latency, 09 kernels only (VC against
  FA4), 10 the VC call split into kernels and PyTorch glue.

Not stored here: the sample images (20 MB) and the exported HTML page. `report.md` links to
overlay plots that were not part of the export.

## Kernels alone against FA4

GPU time (CUPTI, median), batch 1, 24 heads. Kernel rows are from `vc_stage_breakdown.csv`,
FA4 from `latency_whole_call.csv`.

| Tokens | FA4 forward | VC forward kernel | Speedup | FA4 backward | VC backward kernel | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 15 us | 11 us | 1.35x | 54 us | 46 us | 1.18x |
| 2,048 | 45 us | 29 us | 1.54x | 131 us | 109 us | 1.20x |
| 4,224 | 127 us | 77 us | 1.65x | 442 us | 380 us | 1.16x |
| 8,192 | 466 us | 257 us | 1.81x | 1,428 us | 1,239 us | 1.15x |

## Whole call against FA4

The whole VC call adds quantization and PyTorch glue around the kernels. This path was not
optimized.

| Tokens | FA4 forward | VC forward | FA4 backward | VC backward |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 15 us | 264 us | 54 us | 208 us |
| 2,048 | 45 us | 439 us | 131 us | 319 us |
| 4,224 | 127 us | 977 us | 442 us | 705 us |
| 8,192 | 466 us | 1,826 us | 1,428 us | 1,799 us |

At 4,224 tokens the forward spends 77 us in the attention kernel, 37 us in the quantize and
pack kernel, and 860 us in PyTorch (decoding the packed codes, 698 us; packing code tiles,
162 us). The backward spends 380 us in the kernel and 284 us in PyTorch un-rotation.

## Training

| Arm | Loss, last 50 steps | PSNR, 4-step sample | PSNR, 8-step sample | SSIM, 4-step | Seconds per step | Peak memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FA4 | 0.00428 | 31.7 dB | 30.2 dB | 0.962 | 0.556 | 79.2 GB |
| VC | 0.00453 | 32.0 dB | 30.7 dB | 0.960 | 0.654 | 77.7 GB |
| PiSA-public | 0.00522 | 32.5 dB | 31.0 dB | 0.955 | 0.641 | 79.3 GB |
| Block-sparse | 0.00426 | 33.0 dB | 31.7 dB | 0.961 | 0.659 | 79.2 GB |

VC trains to the same loss and image quality as FA4, with no NaN step and no clipped step, and
takes 18% longer per step because of the unoptimized whole call.
