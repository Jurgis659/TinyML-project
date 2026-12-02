# Four-way single-prompt Qwen-Image fine-tuning

This study fine-tunes the public pretrained [Qwen-Image](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6) diffusion transformer through each of the four methods in the [team proposal](../../docs/proposal/team-overleaf-export.pdf). It uses one 512-square image and one text prompt. In each of the model's 60 multimodal transformer blocks the selected method operates on concatenated text and image Q/K/V after the original projections, normalization and RoPE. The text encoder and VAE use their native frozen components.

Optimization uses rank-16 LoRA on the image-stream query, key, value and output projections of every block. These FP32 matrices are the only trainable weights. The base model and attention tensors are BF16, with FP32 loss and AdamW. This is parameter-efficient fine-tuning of the actual pretrained model. No coordinates-only network or miniature substitute supplies the reported experiment outputs.

## Inputs and execution

Install the pinned proposal runtime and prepare a verified local Qwen-Image snapshot using `benchmarks/modal_proposal.py`. Set `PYTHONPATH` to include the repository's `src` and `benchmarks` directories. Within the remote runtime, the following arguments assume the checked-in target and prompt, verified model cache, and results volume.

```sh
python benchmarks/qwen_image/train.py --prepare-only --method fa2 \
    --model /models/Qwen-Image --target benchmarks/qwen_study_inputs/target.png \
    --prompt-file benchmarks/qwen_study_inputs/prompt.txt \
    --conditioning-cache /results/qwen-prepare/condition.pt --output /results/qwen-prepare

python benchmarks/qwen_image/train.py --method fa2 --steps 1000 --checkpoints 0 100 500 1000 \
    --model /models/Qwen-Image --target benchmarks/qwen_study_inputs/target.png \
    --prompt-file benchmarks/qwen_study_inputs/prompt.txt \
    --conditioning-cache /results/qwen-prepare/condition.pt --output /results/qwen-fa2/training
```

Run `sparse-fa4`, `pisa-fa4`, and `vc` with the same arguments and separate output directories. An integration pilot uses `--steps 1 --checkpoints 1 --sample-steps 2`. Its image and loss cannot establish overfitting. Completed checkpoints retain the adapter and optimizer state in `resume.pt`; reuse the same settings and directory with `--resume` after interruption.

The clean target is encoded with the frozen VAE posterior mode and normalized using Qwen's latent mean and standard deviation. In step (t), the clean latent is interpolated with a seeded normal sample at a uniform noise fraction between 0.02 and 0.98. The flow-matching target is noise minus the clean latent. Each method shares every noise realization and fraction. Pixel comparisons use images generated from the same prompt embedding and fixed sampling seed with 25 flow-matching Euler steps and guidance scale 1.

## Measurements

`loss.jsonl` records per-step loss, gradient norm, noise hash, and synchronized cumulative training time (checkpoint sampling excluded; step one includes the bounded activation capture). `results.json` records model and data identities, backend, adapter initialization hash, final-20-step mean loss, fixed-seed sample PSNR/MAE and peak GPU memory. `qkv.pt` holds a bounded subset of real BF16 activations from block 30 before the first optimizer update for the separate numerical study. It captures four heads and at most 512 evenly spaced valid positions, with absolute indices and the text-first ordering.

With the four complete downloaded run directories, `python benchmarks/qwen_image/summarize.py <fa2-dir> <sparse-dir> <pisa-dir> <vc-dir> --output <report-dir>` checks matching run settings, all per-step noise hashes and timesteps, loss-log summaries, and byte hashes and pixel-derived errors of all checkpoint images before writing loss-versus-step, loss-versus-time, an image comparison panel, and a numerical summary. The report flags any step whose loss exceeds three times the median of its preceding 20 steps, with indices in `loss-excursions.json`. This diagnostic excludes the first 20 steps and needs comparison with FA2 under the same noise fraction. The summary also counts steps with loss above three times FA2 on the exact same noise and timestep, and reports the median matched-step loss ratio. A high-loss denoising timestep alone does not establish numerical instability. Jobs use the same B200 GPU type on separately allocated hosts. Always inspect the fixed-seed images for artifacts. The scope is memorization of this prompt/target, not general image-generation quality.

## Local integration check

`python benchmarks/qwen_image/test_integration.py` checks the native Diffusers joint-attention boundary, exactly unpadded valid outputs and gradients, projection routing, gradient checkpointing and a LoRA update on a tiny randomly initialized CPU test model. Production training remains CUDA-only and requires the pinned pretrained snapshot.
