import argparse
import hashlib
import json
import math
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

IMAGE_SIDE = 32
HEADS = 2
DEFAULT_HEAD_WIDTH = 64
DEFAULT_SEQUENCE_LENGTH = 128
TARGET_SHA256 = "63eec348fc50f84e4a2cf9b583451b09d0c6418cf619b0a9533b95b8461a58a5"


class ImageField(nn.Module):
    def __init__(self, memory_tokens, head_width, backend, attention_dtype):
        super().__init__()
        self.head_width = head_width
        self.attention_dtype = attention_dtype
        self.fa4 = None
        self.pisa = None
        if backend == "fa4":
            from flash_attn.cute import flash_attn_func

            self.fa4 = flash_attn_func
        if backend == "pisa-single":
            from pisa_image import pisa_attention

            self.pisa = pisa_attention
        self.query = nn.Linear(18, HEADS * self.head_width)
        self.keys = nn.Parameter(torch.randn(1, HEADS, memory_tokens, self.head_width) * 0.5)
        self.values = nn.Parameter(torch.randn(1, HEADS, memory_tokens, self.head_width) * 0.5)
        self.readout = nn.Linear(HEADS * self.head_width, 1)

    def forward(self, features):
        queries = (
            self.query(features).reshape(1, -1, HEADS, self.head_width).to(self.attention_dtype)
        )
        keys = self.keys.transpose(1, 2).to(self.attention_dtype)
        values = self.values.transpose(1, 2).to(self.attention_dtype)
        if self.attention_dtype == torch.bfloat16:
            # Both BF16 methods start with identical contiguous [batch, sequence, heads, width] inputs.
            keys, values = keys.contiguous(), values.contiguous()
        if self.pisa is not None:
            attended = self.pisa(queries, keys, values)
        elif self.fa4 is None:
            attended = F.scaled_dot_product_attention(
                queries.transpose(1, 2),
                keys.transpose(1, 2),
                values.transpose(1, 2),
                dropout_p=0.0,
            ).transpose(1, 2)
        else:
            attended, _ = self.fa4(queries, keys, values, causal=False)
        return (
            self.readout(attended.float().reshape(-1, HEADS * self.head_width)).sigmoid().flatten()
        )


def coordinates():
    axis = (torch.arange(IMAGE_SIDE) + 0.5) / IMAGE_SIDE
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    xy = torch.stack([x.flatten(), y.flatten()], dim=1)
    angles = 2 * math.pi * xy[:, :, None] * torch.tensor([1, 2, 4, 8])
    return torch.cat((xy, angles.sin().flatten(1), angles.cos().flatten(1)), dim=1)


def errors(prediction, target, indices):
    mse = F.mse_loss(prediction[indices].float(), target[indices].float()).item()
    return {"mse": mse, "psnr_db": -10 * math.log10(mse)}


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def save_prediction(prediction, path):
    pixels = prediction.detach().float().cpu().mul(255).round().to(torch.uint8).tolist()
    Image.frombytes("L", (IMAGE_SIDE, IMAGE_SIDE), bytes(pixels)).save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=Path, default=Path(__file__).with_name("target.png"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), required=True)
    parser.add_argument("--backend", choices=("sdpa", "fa4", "pisa-single"), default="sdpa")
    parser.add_argument(
        "--warmup",
        type=int,
        default=0,
        help="Untimed forward/backward passes without optimizer updates",
    )
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--head-width", type=int, default=DEFAULT_HEAD_WIDTH)
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=DEFAULT_SEQUENCE_LENGTH,
        help="Number of pixel queries and learned key/value tokens in each training step",
    )
    parser.add_argument("--seed", type=int, default=22026)
    args = parser.parse_args()
    assert (
        args.steps > 0
        and args.sequence_length > 0
        and hashlib.sha256(args.target.read_bytes()).hexdigest() == TARGET_SHA256
    )
    assert args.warmup >= 0
    if args.backend in ("fa4", "pisa-single"):
        assert args.device == "cuda" and args.dtype == "bfloat16", (
            "Kernel comparison requires CUDA BF16"
        )
    if args.backend == "pisa-single":
        assert args.head_width == 128 and args.sequence_length == 512, (
            "PiSA image study uses 512 tokens, D=128"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    assert not (args.output / "results.json").exists(), "Choose an unused output directory"
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    image = Image.open(args.target)
    assert image.size == (IMAGE_SIDE, IMAGE_SIDE) and image.mode == "L"
    values = torch.tensor(list(image.tobytes()), dtype=torch.float32, device=device) / 255
    features = coordinates().to(device)
    generator = torch.Generator(device="cpu").manual_seed(args.seed + 1)
    split = torch.randperm(len(values), generator=generator)
    train_indices = split[:768].to(device)
    held_indices = split[768:].to(device)
    batches = torch.randint(
        len(train_indices), (args.steps, args.sequence_length), generator=generator
    ).to(device)
    model = ImageField(args.sequence_length, args.head_width, args.backend, dtype).to(device)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.0)
    # Match the square 512-token inference geometry for the three-way BF16 study.
    evaluation_chunks = (
        features.split(args.sequence_length) if dtype == torch.bfloat16 else (features,)
    )
    with torch.no_grad():
        initial = torch.cat([model(chunk) for chunk in evaluation_chunks])
    before = {
        "train": errors(initial, values, train_indices),
        "held_out": errors(initial, values, held_indices),
    }
    for _ in range(args.warmup):
        indices = train_indices[batches[0]]
        optimizer.zero_grad(set_to_none=True)
        F.mse_loss(model(features[indices]), values[indices]).backward()
    synchronize(device)
    started = time.perf_counter()
    for sample in batches.unbind():
        indices = train_indices[sample]
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(features[indices]).float(), values[indices])
        loss.backward()
        optimizer.step()
    synchronize(device)
    elapsed = time.perf_counter() - started
    with torch.no_grad():
        final = torch.cat([model(chunk) for chunk in evaluation_chunks])
    after = {
        "train": errors(final, values, train_indices),
        "held_out": errors(final, values, held_indices),
    }
    assert all(math.isfinite(v) for group in after.values() for v in group.values())
    save_prediction(initial, args.output / "initial.png")
    save_prediction(final, args.output / "reconstruction.png")
    hardware = platform.machine()
    if device.type == "cuda":
        hardware = torch.cuda.get_device_name(device)
    elif platform.system() == "Darwin":
        hardware = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    method = {
        "sdpa": "torch.nn.functional.scaled_dot_product_attention",
        "fa4": "flash_attn.cute.flash_attn_func",
        "pisa-single": "PiSA order-2 reference forward + single-pass CUDA backward, 25% keep",
    }[args.backend]
    backend_version = (
        version("flash-attn-4")
        if args.backend == "fa4"
        else torch.__version__
        if args.backend == "sdpa"
        else "team source"
    )
    result = {
        "task": "Coordinate-only reconstruction of one grayscale image by attention to learned memory tokens",
        "method": method,
        "backend": args.backend,
        "backend_version": backend_version,
        "warmup_fwd_bwd_without_updates": args.warmup,
        "master_parameters_dtype": "float32",
        "loss_dtype": "float32",
        "target": "James S. Davis / U.S. Navy, Grace Hopper portrait via Matplotlib sample data",
        "target_file_sha256": TARGET_SHA256,
        "image_side": IMAGE_SIDE,
        "train_pixels": len(train_indices),
        "held_out_pixels": len(held_indices),
        "steps": args.steps,
        "seed": args.seed,
        "batch_pixels": args.sequence_length,
        "heads": HEADS,
        "head_width": args.head_width,
        "learned_memory_tokens": args.sequence_length,
        "trainable_params": sum(p.numel() for p in model.parameters()),
        "device": device.type,
        "hardware": hardware,
        "dtype": args.dtype,
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "optimizer": "AdamW lr=0.005, weight_decay=0",
        "initial": before,
        "final": after,
        "training_wall_seconds": elapsed,
        "mean_step_wall_ms": 1000 * elapsed / args.steps,
    }
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
