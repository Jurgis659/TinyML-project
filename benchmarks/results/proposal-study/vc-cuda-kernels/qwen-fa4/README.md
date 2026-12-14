# Qwen-Image single-prompt fine-tune: dense FA4 against VC CUDA

`benchmarks/qwen_image/train.py --method {fa4,vc-cuda}`, 1,000 steps, rank-16 LoRA, one image,
on one NVIDIA B200 (driver 595.112.13, PyTorch 2.14.0+cu130) on 14 December 2026 (UTC), commit
`18e7ce5`. The two runs ran one after the other alone on the GPU and share the adapter
initialization, target latents and every noise draw (all 1,000 `noise_sha256` values match).

| Measure | FA4 | VC CUDA |
| --- | ---: | ---: |
| Mean loss, last 20 steps | 0.0907 | 0.0927 |
| Mean loss, all 1,000 steps | 0.1170 | 0.1186 |
| Final step loss | 0.0222 | 0.0239 |
| Sample PSNR at step 0 (dB) | 8.56 | 8.47 |
| Sample PSNR at step 100 (dB) | 9.80 | 9.49 |
| Sample PSNR at step 500 (dB) | 17.10 | 14.98 |
| Sample PSNR at step 1,000 (dB) | 19.99 | 24.38 |
| Training time (s) | 461 | 542 |
| Peak GPU memory (GiB) | 39.75 | 41.10 |

On matched steps the median VC/FA4 loss ratio is 1.015; no step has a VC loss above three times
FA4's (largest ratio 2.45). The VC run reproduces the one of 2 December in `../qwen/vc-cuda`
(median matched-step loss ratio 1.0004). Model checkpoints (`resume.pt`) and the captured
activations (`qkv.pt`) are not stored here; `train.log` is the console log of both runs.
