"""Measure a fixed number of Qwen-Image training updates using one to eight ranks on a single B200 node."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from attention import QwenDispatch, route_qwen_attention
from diffusers import QwenImageTransformer2DModel
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP  # noqa: N817
from torch.distributed.fsdp import ShardingStrategy
from torch.nn.functional import mse_loss
from train import DTYPE, LAYERS, MODEL, REVISION, init_lora, tensor_sha

GLOBAL_MICROBATCHES = 8
SEED = 22026


def shard_backbone(model, adapters, device):
    # FSDP1 requires each flattened group to have one dtype. Keep the small FP32
    # adapters outside the frozen BF16 groups and reduce their gradients once per step.
    for index, block in enumerate(model.transformer_blocks):
        ignored = [parameter for parameter in block.parameters() if parameter.requires_grad]
        model.transformer_blocks[index] = FSDP(
            block,
            device_id=device,
            ignored_states=ignored,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
        )
    return FSDP(
        model,
        device_id=device,
        ignored_states=adapters,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
    )


def average_adapter_gradients(adapters, workers):
    flattened = torch.cat([p.grad.view(-1) for p in adapters])
    dist.all_reduce(flattened)
    flattened.div_(workers)
    for param, values in zip(
        adapters, flattened.split([p.numel() for p in adapters]), strict=True
    ):
        param.grad.copy_(values.reshape_as(param))


def noisy_condition(clean, sample):
    rng = torch.Generator(device="cpu").manual_seed(SEED + 10000 + sample)
    sigma = 0.02 + 0.96 * torch.rand((), generator=rng).item()
    noise = torch.randn(clean.shape, generator=rng).to(clean.device)
    inputs = ((1 - sigma) * clean + sigma * noise).to(DTYPE)
    return inputs, torch.tensor([sigma], device=clean.device, dtype=DTYPE), noise - clean


def measure(model, clean, embedding, shapes, device, method, adapter_rank, warmup, steps, output):
    rank, workers = dist.get_rank(), dist.get_world_size()
    layers = len(model.transformer_blocks)
    model.train()
    model.enable_gradient_checkpointing()
    adapters, init_hash = init_lora(model, adapter_rank, SEED)
    base_count = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    adapter_count = sum(p.numel() for p in adapters)
    dispatch = QwenDispatch(method, 0.25, output.parent / "unused.pt", REVISION, layers)
    local_microbatches = GLOBAL_MICROBATCHES // workers
    sample_slots = range(rank, GLOBAL_MICROBATCHES, workers)
    assert len(sample_slots) == local_microbatches

    with route_qwen_attention(model, dispatch):
        fsdp = shard_backbone(model, adapters, device)
        local_base_count = sum(p.numel() for p in fsdp.parameters() if not p.requires_grad)
        assert (
            base_count <= workers * local_base_count <= base_count + (workers - 1) * (layers + 1)
        )
        optimizer = torch.optim.AdamW(adapters, lr=1e-4, weight_decay=0)
        losses = []
        for step in range(warmup + steps):
            if step == warmup:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                dist.barrier()
                started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            local_loss = torch.zeros((), device=device)
            for slot in sample_slots:
                noisy, sigma, target = noisy_condition(
                    clean, step * GLOBAL_MICROBATCHES + slot + 1
                )
                before = dispatch.calls
                prediction = fsdp(
                    hidden_states=noisy,
                    timestep=sigma,
                    encoder_hidden_states=embedding,
                    encoder_hidden_states_mask=None,
                    img_shapes=shapes,
                    guidance=None,
                    return_dict=False,
                )[0]
                assert dispatch.calls - before == layers
                loss = mse_loss(prediction.float(), target) / local_microbatches
                loss.backward()
                local_loss += loss.detach()
            average_adapter_gradients(adapters, workers)
            torch.nn.utils.clip_grad_norm_(adapters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(local_loss)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = torch.tensor(time.perf_counter() - started, device=device, dtype=torch.float64)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        global_losses = torch.stack(losses)
        dist.all_reduce(global_losses)
        global_losses /= workers
        assert torch.isfinite(global_losses).all()
        peak_bytes = torch.tensor(
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0, device=device
        )
        dist.all_reduce(peak_bytes, op=dist.ReduceOp.MAX)
    final_adapter_hash = hashlib.sha256()
    for p in adapters:
        final_adapter_hash.update(bytes.fromhex(tensor_sha(p.detach())))
    hashes = [None] * workers
    dist.all_gather_object(hashes, final_adapter_hash.hexdigest())
    assert len(set(hashes)) == 1, "All ranks must end with identical replicated adapters"
    result = {
        "method": method,
        "world_size": workers,
        "global_microbatches": GLOBAL_MICROBATCHES,
        "samples_per_rank_per_step": local_microbatches,
        "timed_steps": steps,
        "warmup_optimizer_steps": warmup,
        "seconds_max_rank": elapsed.item(),
        "milliseconds_per_step": elapsed.item() * 1000 / steps,
        "examples_per_second": GLOBAL_MICROBATCHES * steps / elapsed.item(),
        "peak_cuda_bytes_max_rank": peak_bytes.item(),
        "loss_curve": global_losses.cpu().tolist(),
        "adapter_init_sha256": init_hash,
        "clean_latent_sha256": tensor_sha(clean),
        "embedding_sha256": tensor_sha(embedding),
        "seed": SEED,
        "image_tokens": clean.shape[1],
        "text_tokens": embedding.shape[1],
        "base_parameters": base_count,
        "local_sharded_base_parameters": local_base_count,
        "adapter_parameters": adapter_count,
        "final_adapter_sha256": hashes[0],
        "lora_rank": adapter_rank,
        "layers": layers,
        "model_revision": REVISION if device.type == "cuda" else "tiny-local-random",
        "sharding": "Blockwise full-shard frozen parameters, replicated FP32 LoRA with one gradient reduction per update",
        "hardware": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "CPU integration check",
        "torch": str(torch.__version__),
    }
    if rank == 0:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x") as stream:
            stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("fa2", "vc"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--condition", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=15)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    workers = int(os.environ["WORLD_SIZE"])
    assert workers == int(os.environ["LOCAL_WORLD_SIZE"]) and workers in (1, 2, 4, 8)
    assert 0 < args.steps <= 30 and 0 < args.warmup <= 5
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    assert "B200" in torch.cuda.get_device_name(device)
    dist.init_process_group("nccl")
    try:
        assert not args.output.exists()
        manifest = json.loads((args.model / "verified-snapshot.json").read_text())
        assert (manifest["repo"], manifest["revision"]) == (MODEL, REVISION)
        saved = torch.load(args.condition, map_location="cpu", weights_only=True)
        assert saved["identity"]["model"] == MODEL and saved["identity"]["revision"] == REVISION
        # Load directly into the local GPU to avoid replicating 40 GB of CPU model per rank.
        model = QwenImageTransformer2DModel.from_pretrained(
            args.model,
            subfolder="transformer",
            torch_dtype=DTYPE,
            device_map={"": rank},
            local_files_only=True,
        )
        assert len(model.transformer_blocks) == LAYERS and model.config.attention_head_dim == 128
        clean = saved["clean"].to(device, torch.float32)
        embedding = saved["embedding"].to(device, DTYPE)
        shapes = [[(1, saved["height"] // 16, saved["width"] // 16)]]
        measure(
            model,
            clean,
            embedding,
            shapes,
            device,
            args.method,
            16,
            args.warmup,
            args.steps,
            args.output,
        )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
