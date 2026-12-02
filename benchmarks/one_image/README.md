# One-image reconstruction

This experiment fits one 32 × 32 grayscale portrait using only pixel coordinates as input. Fixed Fourier features produce the attention queries. The model learns the keys, values, and grayscale readout from 768 training pixels. The other 256 pixel values are withheld throughout optimization. Their error measures interpolation within this image. There is no separate test image.

The image is the [official U.S. Navy portrait of Grace Hopper by James S. Davis](https://commons.wikimedia.org/wiki/File:Grace_hopper.jpg), distributed as Matplotlib’s `sample_data/grace_hopper.jpg`. The source SHA-256 is `a8ca6d734765703b09728ab47fe59f473d93ae3967fc24c7c0288c3c7adb7130`. We center-cropped the 512 × 600 image to a square, converted it to grayscale, and resized it to 32 × 32 using Lanczos. The script verifies the supplied target file before training.

## Reproduce the single-GPU comparison

Run the following from the repository root in the project's CUDA environment. The recorded run used PyTorch 2.14.0 with CUDA 13.0, FA4 4.0.0b25, and PiSA commit `613e89a`. Pillow is required to load the image.

```sh
bash scripts/build_pisa_cuda.sh
export PYTHONPATH="$PWD/src:$PWD/tests"
python benchmarks/one_image/pisa_image.py
for backend in fa4 pisa-single
do
    python benchmarks/one_image/fit.py --device cuda --backend "$backend" \
        --dtype bfloat16 --head-width 128 --sequence-length 512 --steps 1000 \
        --warmup 3 --seed 22026 --output "/tmp/one-image-$backend"
done
```

Choose fresh output directories for a repeat. Each run saves the initial and final reconstructions, training and held-out PSNR and MSE, hardware and software versions, and mean full-step wall time. Timing includes the forward pass, backward pass and optimizer update. PiSA uses its order-2 reference forward and single-pass CUDA backward with 25% of chunks kept.

## Recorded results

| Method | Training PSNR (dB) | Held-out PSNR (dB) | Full step (ms) |
| --- | ---: | ---: | ---: |
| [Dense FA4](b200-matched/measured-fa4/results.json) | 40.16 | 18.64 | 5.28 |
| [PiSA](b200-matched/measured-pisa/results.json) | 24.87 | 19.93 | 12.88 |

Both measurements used the same B200, image, pixel split, initialization and 1,000-step schedule. The held-out comparison describes one image and one seed. The [poster](../../docs/poster/group22.pdf) also includes separate B300 backward-only measurements.

## One-node scaling

Use the same environment and PiSA build as above. Each optimizer step uses eight global microbatches of 512 pixel queries at every GPU count. Ranks divide those microbatches evenly. This gives scaling its own one-GPU baseline. The single-GPU poster experiment used one microbatch per step.

```sh
for workers in 1 2 4 8
do
    torchrun --standalone --nproc-per-node="$workers" benchmarks/one_image/scaling.py \
        --backend pisa-single --output "/tmp/pisa-scaling-$workers.json"
done
```

Repeat with `--backend fa4` and separate output paths. Compute speedup as one-rank wall time divided by the wall time at the chosen rank count for the same backend. The [complete eight-B200 host results](scaling-runs/eight-b200-host/README.md) report 1, 2, 4 and 8 ranks for both methods. At eight ranks, dense FA4 took 3.00 ms per full step (2.25× its one-rank speed) and PiSA took 5.85 ms (4.38×).

### Run the sweep on Modal

Select the authorized workspace in your Modal CLI before launching. From a clean checkout with the Modal SDK installed, run the following from the repository root. Each invocation starts a billable remote job.

```sh
python benchmarks/one_image/modal_scaling.py --methods fa4 --output /tmp/modal-fa4
python benchmarks/one_image/modal_scaling.py --methods fa4 pisa-single --output /tmp/modal-comparison
```

The first command uploads the independent FA4 experiment files. The second also builds the PiSA library from an explicit allowlist in Git commit `613e89a0423065335070ddf2260136567f2556e3`. Use that option only in a workspace authorized to receive the team code. The pinned commit must be present in local Git history. A previously verified archive may also be supplied with `--pisa-archive`.

The default sweep reserves one eight-B200 container and measures 1, 2, 4 and 8 ranks in sequence. Allow up to 1,800 seconds for the GPU function, or set `--timeout-seconds` between 60 and 1,800. For a short one-GPU hardware check use `--allocated 1 --workers 1 --steps 2 --timeout-seconds 300`. Supply a new local output directory for each attempt. The local `run.json` records the run ID and Modal volume name. Per-configuration results and logs are committed to the volume as each command finishes, and successful results are copied locally.

## Relation to the team proposal

The [team's Overleaf proposal](../../docs/proposal/team-overleaf-export.pdf) names VC-Attention backward as the prototype and dense FA2, Sparse (FA4), and PiSA (FA4) as the three baselines. Its final study calls for four matched single-prompt Qwen-Image fine-tuning runs. This directory contains a separate coordinate-reconstruction experiment with dense FA4 and the team's single-pass PiSA CUDA kernel. Its output does not establish the proposed VC-Attention or Qwen-Image results.

The PDF is a November 30 export of the team's Overleaf project. Its header says Group 28. Its bytes have not been compared with the file sent through the course submission form.
