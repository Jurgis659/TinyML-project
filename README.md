# Training with VC-Attention on Blackwell

MIT 6.5940 · Group 22 · Fall 2026

Can value smoothing and FP8 softmax-probability casting work during training? We implemented a non-causal VC-Attention forward and surrogate backward in Triton. We compare the prototype with dense FlashAttention-2, block-sparse FlashAttention-4, and compensated PiSA (FA4). The matched study tests numerical error, wall time, peak memory, four scalar-function fits and four pretrained Qwen-Image single-prompt LoRA fine-tunes. An independent SageBwd reconstruction and two additional attention engines extend the kernel and toy comparisons.

The measured prototype had a maximum relative RMS error of 0.176% against its specified FP64 surrogate across the synthetic and captured Qwen activation checks. At 8,192 tokens the B200 backward took 3.523 ms for VC and 1.132 ms for dense FA2. The current prototype passed its gradient checks and was slower than the dense baseline at that length. [Measurements](https://github.com/Jurgis659/TinyML-project/tree/proposal/validated-study-and-poster/benchmarks/results/proposal-study) · [Prototype and gradient rule](docs/vc-training-prototype.md) · [Poster](https://github.com/Jurgis659/TinyML-project/blob/proposal/validated-study-and-poster/docs/poster/group22.pdf) · [Team proposal](docs/proposal/team-overleaf-export.pdf)

In the 1,000-update Qwen-Image run, VC reached **23.28 dB** target PSNR versus **25.38 dB** for dense FA2, **15.81 dB** for Sparse (FA4) and **11.01 dB** for PiSA (FA4). VC’s mean loss over the last 20 updates was **0.0955**, versus **0.0890** for FA2. This measures memorization of one prompt and target under a shared noise schedule. [Final samples](https://github.com/Jurgis659/TinyML-project/blob/proposal/validated-study-and-poster/benchmarks/results/proposal-study/qwen/summary/final-samples.png) · [Loss and timing table](https://github.com/Jurgis659/TinyML-project/blob/proposal/validated-study-and-poster/benchmarks/results/proposal-study/qwen/summary/summary.csv)

## Reproduce the results

The [results branch](https://github.com/Jurgis659/TinyML-project/tree/proposal/validated-study-and-poster) bundles the raw measurements, poster, report and demo with the implementation. Use that checkout to regenerate figures from disk. [Implementation PR](https://github.com/Jurgis659/TinyML-project/pull/1) · [Results PR](https://github.com/Jurgis659/TinyML-project/pull/2)

From the repository root, with Python 3 and [uv](https://docs.astral.sh/uv/getting-started/installation/) available, regenerate the tables and figures from the bundled measurements on a CPU:

```sh
python3 scripts/reproduce_study.py figures
```

To run the full single-GPU study locally, use:

```sh
python3 scripts/reproduce_study.py full
```

The full run expects Linux x86-64, one NVIDIA B200, a CUDA 13-compatible driver, and the CUDA 13.2 development toolkit with `nvcc` and driver link libraries visible. The measured Qwen runs used 180 GB of GPU memory capacity and 128 GiB of host memory capacity. Allow about 100 GB of disk for the 57.7 GB public model snapshot, its download cache, the isolated Python environment, and outputs. The first run needs network access to download pinned packages and model weights. For later runs use the same `--model-dir` to reuse the verified snapshot. The script runs on the local host and does not create cloud resources.

Each command writes to a fresh timestamped directory under `build/` and prints its path. Choose a different fresh destination with `--output`, or preview every step using `--dry-run`. The full pipeline builds the single-pass PiSA library, runs the backend checks and measured sweeps, prepares a single shared target latent and prompt embedding, fine-tunes the four attention methods from the same pretrained weights, evaluates captured activations and exports loss curves, image grids and benchmark plots. Each method uses 1,000 updates, the same seed and ordered noise/timestep draws, and fixed-seed samples at steps 0, 1, 100, 250, 500, 750 and 1,000. These experiments use low-rank adapters in the image-stream attention projections.

On an eight-B200 node, append `--include-scaling` to run the 1/2/4/8-GPU comparisons with fixed global work. This includes 5 warmups and 15 timed optimizer updates of the [pretrained Qwen model](benchmarks/qwen_image/FSDP.md) with dense FA2 and VC, plus the separate [coordinate-fit experiment](benchmarks/one_image/README.md#one-node-scaling) with dense FA4 and single-pass PiSA. [Cloud reproduction](docs/proposal-runtime.md) and [experimental settings](benchmarks/study_evaluation/README.md) provide the detailed commands.

## Attention backend library

Attention backward-pass backends for training on Blackwell (sm100 B200, sm103 B300,
sm120 RTX PRO 6000 / RTX 5090) and Hopper (sm90). One call, any backend:

```python
from nunchux.attnbwd import attention, attention_backward, use_backend, explain

out = attention(q, k, v)                                   # auto: best backend for this GPU
out = attention(q, k, v, backend="fa4", bwd_backend="triton")   # pick forward and backward separately
with use_backend(bwd="triton"):
    out = attention(q, k, v)
dq, dk, dv = attention_backward(q, k, v, out, dout, lse, backend="fa4")
print(explain(q, k, v))                                    # which backend, and why the others were skipped
```

`NUNCHUX_ATTNBWD_BACKEND=<name>` overrides the default for a whole process. An explicit
choice never falls back silently; `auto` walks a per-architecture priority list
(`fa4 > triton > sdpa > reference` on sm90/100/103/120) and skips a backend only for a
declared reason, which `explain()` shows.

The training modes on top of the same backends:

```python
from nunchux.attnbwd import mxfp8_attention, pisa_attention

out = mxfp8_attention(q, k, v)                             # decoded MXFP8 operands, any backward
out = mxfp8_attention(q, k, v, p_byte=True, bwd_backend="triton")   # byte-estimated P in dV
out = pisa_attention(q, k, v, density=0.5, order=2)        # composite PiSA backward (needs nunchux-omni)
```

Backends: `fa4` (FlashAttention-4 cute DSL, dense and block-sparse), `triton` (the
MXFP8 core backward, deterministic), `sdpa` (torch), `reference` (fp32 closed form, any
device), `pisa` (composite piecewise-sparse), `cuda` (the in-repo extension; ships the
backward preprocess and MXFP8 decode kernels in v1).

## Install

```bash
make setup            # own uv venv, editable install with the CUDA extension for local GPUs
make setup-nocuda     # same without nvcc; Triton/FA4/SDPA/reference still work
make test-cpu && make test
make test-pisa        # PiSA tests, run from the nunchux-omni venv
make demo             # the selection matrix and every backend's distance to the reference
```

Python >= 3.14 (free-threaded build supported; the Makefile exports `PYTHON_GIL=0`
because triton and cutlass-dsl re-enable the GIL otherwise), torch >= 2.13 with CUDA 13,
nvcc 13 for the extension.

See `docs/design.md` for the design and `docs/backends.md` for the backend matrix.
