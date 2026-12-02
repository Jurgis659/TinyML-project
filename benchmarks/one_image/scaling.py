"""Run with torchrun on one node, using eight 512-query microbatches per optimizer step."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
from fit import TARGET_SHA256, ImageField, coordinates, errors, synchronize
from PIL import Image
from torch import distributed as dist
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel, ShardingStrategy
from torch.nn import functional as F

SEQUENCE_LENGTH = 512
GLOBAL_MICROBATCHES = 8
HEAD_WIDTH = 128


class LocalMicrobatches(nn.Module):
    def __init__(self, backend, dtype):
        super().__init__()
        self.field = ImageField(SEQUENCE_LENGTH, HEAD_WIDTH, backend, dtype)

    def forward(self, blocks):
        # Keep every gate's 512-query grouping identical at all worker counts.
        return torch.stack([self.field(features) for features in blocks.unbind()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("sdpa", "fa4", "pisa-single"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--seed", type=int, default=22026)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    assert world == int(os.environ["LOCAL_WORLD_SIZE"]) and world in (1, 2, 4, 8)
    assert args.steps > 0 and args.warmup >= 0
    device = torch.device("cpu" if args.device == "cpu" else f"cuda:{rank}")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        assert "B200" in torch.cuda.get_device_name(device)
    else:
        assert args.backend == "sdpa", "CPU smoke supports only SDPA"
    torch.set_num_threads(1)
    dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        assert not args.output.exists(), f"Choose a new output: {args.output}"
        torch.manual_seed(args.seed)
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        target = Path(__file__).with_name("target.png")
        assert hashlib.sha256(target.read_bytes()).hexdigest() == TARGET_SHA256
        with Image.open(target) as image:
            values = torch.tensor(list(image.tobytes()), device=device, dtype=torch.float32) / 255
        features = coordinates().to(device)
        generator = torch.Generator().manual_seed(args.seed + 1)
        split = torch.randperm(len(values), generator=generator)
        train, held = split[:768].to(device), split[768:].to(device)
        schedule = torch.randint(
            len(train), (args.steps, GLOBAL_MICROBATCHES, SEQUENCE_LENGTH), generator=generator
        )
        local_indices = train[schedule.chunk(world, dim=1)[rank].to(device)]
        model = FullyShardedDataParallel(
            LocalMicrobatches(args.backend, dtype).to(device),
            device_id=device,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0)

        def backward(indices):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(features[indices])
            F.mse_loss(prediction.float(), values[indices]).backward()

        for _ in range(args.warmup):
            backward(local_indices[0])
        synchronize(device)
        dist.barrier()
        started = time.perf_counter()
        for indices in local_indices.unbind():
            backward(indices)
            optimizer.step()
        synchronize(device)
        elapsed = torch.tensor(time.perf_counter() - started, device=device, dtype=torch.float64)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        with torch.no_grad():
            prediction = model(features.reshape(2, SEQUENCE_LENGTH, -1)).flatten()
        if rank == 0:
            seconds = elapsed.item()
            result = {
                "backend": args.backend,
                "workers": world,
                "hardware": torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else "CPU smoke",
                "torch": torch.__version__,
                "seed": args.seed,
                "steps": args.steps,
                "warmup": args.warmup,
                "global_microbatches": GLOBAL_MICROBATCHES,
                "queries_per_microbatch": SEQUENCE_LENGTH,
                "local_microbatches": GLOBAL_MICROBATCHES // world,
                "head_width": HEAD_WIDTH,
                "attention_dtype": str(dtype),
                "elapsed_seconds_max_rank": seconds,
                "milliseconds_per_step": seconds * 1000 / args.steps,
                "pixel_queries_per_second": args.steps
                * GLOBAL_MICROBATCHES
                * SEQUENCE_LENGTH
                / seconds,
                "final_train": errors(prediction, values, train),
                "final_held_out": errors(prediction, values, held),
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(result, indent=2, allow_nan=False)
            with args.output.open("x") as f:
                f.write(payload + "\n")
            print(json.dumps(result), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
