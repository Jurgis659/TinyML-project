# Pretrained Qwen-Image strong-scaling throughput

This add-on times optimizer updates in the real 60-block pretrained transformer on the same prompt and encoded target as the four-way quality study. It reuses the study's rank-16 FP32 LoRA initialization and attention dispatch. Frozen BF16 backbone weights use blockwise full-shard FSDP. Each rank keeps a replica of the FP32 adapters and averages their gradients across ranks before clipping and the AdamW update. The global batch is eight independent noise/timestep examples of the same image at every GPU count. On one GPU the same eight examples run sequentially. The timed run covers fifteen optimizer steps after five training warmups. Its purpose is measuring throughput. The project's separate 1,000-step image runs measure memorization quality.

The timer includes drawing the seeded noise, transfer, forward, backward, gradient communication, clipping, and optimizer updates. It excludes model load, initial sharding and warmup. All ranks enter a barrier before timing and synchronize their GPU at the end. Elapsed time uses the slowest rank. Each result includes the complete step-loss series, parameter counts, input and adapter hashes, actual world size, peak GPU memory, and measured examples per second.

Run this once on a single eight-B200 host with the pinned CUDA Python environment and previously prepared conditioning. Allocate all eight GPUs before executing. List only the counts supported by your host.

```sh
export PYTHONPATH="$PWD:$PWD/src:$PWD/benchmarks:$PWD/tests"
for ranks in 1 2 4 8
do
  for method in fa2 vc
  do
    torchrun --standalone --nproc-per-node="$ranks" benchmarks/qwen_image/fsdp_scaling.py \
        --method "$method" --model /models/Qwen-Image --condition /results/qwen-prepare-01/conditioning.pt \
        --output "/tmp/qwen-fsdp-$method-$ranks.json"
  done
done
```

The private Modal launcher uses the existing weights and results volumes and accepts a bounded timeout. Invoking it rents the selected GPU count until the function ends. Use a fresh run ID and destination for each allocation.

```sh
MODAL_PROFILE=jurgis659 uv run --isolated --no-project --python 3.13 --with modal==1.7.0 \
  python benchmarks/modal_qwen_fsdp.py --allocated 8 --ranks 1 2 4 8 \
  --run-id qwen-fsdp-8gpu-01 --output /tmp/qwen-fsdp-8gpu-01
```

For a local distributed integration check, launch `test_fsdp_scaling.py` under one and two CPU ranks in the compatible Diffusers environment and provide a different output filename to each run. The miniature model uses the native joint-attention processor and dense SDPA as a CPU stand-in. Compare its adapter initialization hash and loss traces. Only outputs from the actual B200 worker can claim real pretrained-model throughput.
