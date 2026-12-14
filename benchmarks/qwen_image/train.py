"""Fine-tune pretrained Qwen-Image on one prompt and target with a selected joint-attention implementation."""

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from attention import QwenDispatch, route_qwen_attention
from diffusers import QwenImagePipeline
from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
from PIL import Image

MODEL = "Qwen/Qwen-Image"
REVISION = "75e0b4be04f60ec59a75f475837eced720f823b6"
LAYERS = 60
DTYPE = torch.bfloat16


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor_sha(tensor):
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def atomic_json(path, contents):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def conditioning(model_path, prompt, target, out):
    identity = {
        "model": MODEL,
        "revision": REVISION,
        "prompt": prompt,
        "target_sha256": file_sha(target),
    }
    if out.exists():
        saved = torch.load(out, map_location="cpu", weights_only=True)
        assert saved["identity"] == identity
        return saved
    pipe = QwenImagePipeline.from_pretrained(
        model_path, transformer=None, local_files_only=True, torch_dtype=DTYPE
    ).to("cuda")
    with Image.open(target) as raw:
        image = raw.convert("RGB")
    width, height = image.size
    assert width % 16 == height % 16 == 0
    with torch.no_grad():
        embedding, mask = pipe.encode_prompt(prompt=prompt, device="cuda")
        if mask is not None:
            embedding = embedding[:, mask[0].bool()]
        pixels = pipe.image_processor.preprocess(image, height=height, width=width).to(
            "cuda", DTYPE
        )
        latent = pipe.vae.encode(pixels.unsqueeze(2)).latent_dist.mode().float()
        mean = torch.tensor(pipe.vae.config.latents_mean, device="cuda").view(1, -1, 1, 1, 1)
        std = torch.tensor(pipe.vae.config.latents_std, device="cuda").view(1, -1, 1, 1, 1)
        latent = (latent - mean) / std
        assert latent.shape[2] == 1
        packed = pipe._pack_latents(
            latent[:, :, 0], 1, latent.shape[1], latent.shape[3], latent.shape[4]
        )
    saved = {
        "identity": identity,
        "embedding": embedding.cpu(),
        "clean": packed.cpu(),
        "width": width,
        "height": height,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    torch.save(saved, tmp)
    tmp.replace(out)
    return saved


def init_lora(model, rank, seed):
    # The four jobs use identical base weights and adapter initialization. Only the image-stream
    # attention projections train. PEFT promotes the low-rank trainable matrices to FP32.
    model.requires_grad_(False)
    torch.manual_seed(seed)
    model.add_adapter(
        LoraConfig(
            r=rank,
            lora_alpha=rank,
            lora_dropout=0,
            bias="none",
            init_lora_weights="gaussian",
            target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        )
    )
    trainable = []
    digest = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        if p.requires_grad:
            assert "lora_" in name, f"Unexpected trainable parameter {name}"
            p.data = p.data.float()
            trainable.append(p)
            digest.update(name.encode())
            digest.update(bytes.fromhex(tensor_sha(p)))
    assert len(trainable) == len(model.transformer_blocks) * 4 * 2
    return trainable, digest.hexdigest()


def sample(pipe, embedding, target, step, out, sampling_steps, seed):
    transformer = pipe.transformer
    transformer.eval()
    try:
        with torch.no_grad():
            image = (
                pipe(
                    prompt_embeds=embedding,
                    true_cfg_scale=1,
                    width=target.width,
                    height=target.height,
                    num_inference_steps=sampling_steps,
                    generator=torch.Generator(device="cpu").manual_seed(seed),
                )
                .images[0]
                .convert("RGB")
            )
        image.save(out / f"sample-{step:05}.png")
        a, b = (np.asarray(x, dtype=np.float64) / 255 for x in (image, target))
        mse = float(np.square(a - b).mean())
        return {
            "step": step,
            "mse": mse,
            "psnr_db": -10 * math.log10(max(mse, 1e-20)),
            "mae": float(np.abs(a - b).mean()),
            "sample_sha256": file_sha(out / f"sample-{step:05}.png"),
        }
    finally:
        transformer.train()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, required=True, help="Local unmodified HF pipeline snapshot"
    )
    parser.add_argument(
        "--method",
        choices=("vc", "vc-cuda", "fa2", "fa4", "sparse-fa4", "pisa-fa4"),
        required=True,
    )
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--conditioning-cache",
        type=Path,
        help="A prepared condition.pt, identical for all methods",
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--checkpoints", type=int, nargs="+", default=[0, 100, 500, 1000])
    parser.add_argument("--sample-steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=22026)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--density", type=float, default=0.25)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    assert args.steps > 0 and args.sample_steps > 0 and args.rank > 0 and 0 < args.density <= 1
    assert set(args.checkpoints) <= set(range(args.steps + 1)) and args.steps in args.checkpoints
    prompt = args.prompt_file.read_text().strip()
    assert prompt and args.model.is_dir()
    manifest = json.loads((args.model / "verified-snapshot.json").read_text())
    assert manifest["repo"] == MODEL and manifest["revision"] == REVISION
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    cache = args.conditioning_cache or out / "condition.pt"
    if args.conditioning_cache and not args.prepare_only:
        assert cache.is_file(), (
            "Run --prepare-only once before using the shared conditioning cache."
        )
    saved = conditioning(args.model, prompt, args.target, cache)
    assert saved["identity"]["revision"] == REVISION
    if args.prepare_only:
        print(f"Prepared one prompt and VAE-encoded target in {cache}", flush=True)
        return
    gc.collect()
    torch.cuda.empty_cache()
    pipe = QwenImagePipeline.from_pretrained(
        args.model, text_encoder=None, tokenizer=None, local_files_only=True, torch_dtype=DTYPE
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    tr = pipe.transformer
    assert len(tr.transformer_blocks) == LAYERS and tr.config.attention_head_dim == 128
    assert tr.config.num_attention_heads == 24 and not tr.config.guidance_embeds
    pipe.vae.requires_grad_(False).eval()
    tr.enable_gradient_checkpointing()
    tr.train()
    trainable, init_hash = init_lora(tr, args.rank, args.seed)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0)
    out_target = Image.open(args.target).convert("RGB")
    embedding = saved["embedding"].to("cuda", DTYPE)
    clean = saved["clean"].to("cuda", torch.float32)
    shapes = [[(1, saved["height"] // 16, saved["width"] // 16)]]
    assert clean.shape == (1, shapes[0][0][1] * shapes[0][0][2], 64)
    dispatch = QwenDispatch(args.method, args.density, out / "qkv.pt", REVISION, LAYERS)
    params = {
        "model": MODEL,
        "revision": REVISION,
        "method": args.method,
        "seed": args.seed,
        "target_sha256": file_sha(args.target),
        "prompt": prompt,
        "trainable_parameters": sum(p.numel() for p in trainable),
        "training": "image-stream q/k/v/out LoRA, FP32 weights and loss, BF16 frozen model",
        "lora_rank": args.rank,
        "learning_rate": args.lr,
        "sparse_density": args.density,
        "init_sha256": init_hash,
        "base_parameters": sum(p.numel() for p in tr.parameters())
        - sum(p.numel() for p in trainable),
        "clean_sha256": tensor_sha(saved["clean"]),
        "conditioning_sha256": tensor_sha(saved["embedding"]),
        "text_tokens": embedding.shape[1],
        "image_tokens": clean.shape[1],
        "target_size": out_target.size,
        "requested_steps": args.steps,
        "checkpoint_steps": sorted(set(args.checkpoints)),
        "sample_steps": args.sample_steps,
        "fixed_sampling_seed": args.seed + 2,
        "optimizer": "AdamW weight_decay=0",
        "gradient_clip_norm": 1.0,
        "noise_schedule": "CPU generator seed = seed + 10000 + optimizer step; sigma uniform between 0.02 and 0.98",
        "torch": str(torch.__version__),
        "hardware": torch.cuda.get_device_name(0),
    }
    start = 0
    samples, rows = [], []
    resume_path = out / "resume.pt"
    if args.resume:
        record = torch.load(resume_path, map_location="cpu", weights_only=True)
        assert record["params"] == params
        set_peft_model_state_dict(tr, record["adapters"])
        opt.load_state_dict(record["optimizer"])
        start, samples, rows = record["step"], record["samples"], record["rows"]
    else:
        assert not (out / "config.json").exists(), f"Run directory already in use: {out}"
    atomic_json(out / "config.json", params)
    (out / "target.png").write_bytes(args.target.read_bytes())
    elapsed = rows[-1]["elapsed_training_seconds"] if rows else 0.0
    with route_qwen_attention(tr, dispatch):
        if start == 0 and 0 in args.checkpoints:
            samples.append(
                sample(pipe, embedding, out_target, 0, out, args.sample_steps, args.seed + 2)
            )
        with (out / "loss.jsonl").open("w") as curve:
            for previous in rows:
                curve.write(json.dumps(previous) + "\n")
            for step in range(start + 1, args.steps + 1):
                g = torch.Generator(device="cpu").manual_seed(args.seed + 10000 + step)
                sigma = float(0.02 + 0.96 * torch.rand((), generator=g))
                noise_cpu = torch.randn(clean.shape, generator=g, dtype=torch.float32)
                noise = noise_cpu.to("cuda")
                noisy = (1 - sigma) * clean + sigma * noise
                velocity = noise - clean
                if step == 1:
                    dispatch.calls = 0
                    dispatch.fixture_sigma = sigma
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                began = time.perf_counter()
                before = dispatch.calls
                pred = tr(
                    hidden_states=noisy.to(DTYPE),
                    timestep=torch.tensor([sigma], device="cuda", dtype=DTYPE),
                    encoder_hidden_states=embedding,
                    encoder_hidden_states_mask=None,
                    img_shapes=shapes,
                    guidance=None,
                    return_dict=False,
                )[0]
                assert dispatch.calls - before == LAYERS, (
                    "A transformer layer bypassed the selected backend"
                )
                loss = torch.nn.functional.mse_loss(pred.float(), velocity)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
                assert math.isfinite(loss.item()) and all(p.grad is not None for p in trainable)
                opt.step()
                torch.cuda.synchronize()
                elapsed += time.perf_counter() - began
                row = {
                    "step": step,
                    "elapsed_training_seconds": elapsed,
                    "sigma": sigma,
                    "loss": loss.item(),
                    "grad_norm": grad_norm.item(),
                    "backend_calls_forward": LAYERS,
                }
                row["noise_sha256"] = tensor_sha(noise_cpu)
                rows.append(row)
                curve.write(json.dumps(row, allow_nan=False) + "\n")
                curve.flush()
                if step in args.checkpoints:
                    samples.append(
                        sample(
                            pipe,
                            embedding,
                            out_target,
                            step,
                            out,
                            args.sample_steps,
                            args.seed + 2,
                        )
                    )
                    state = {
                        "params": params,
                        "step": step,
                        "samples": samples,
                        "rows": rows,
                        "adapters": {
                            k: v.detach().cpu() for k, v in get_peft_model_state_dict(tr).items()
                        },
                        "optimizer": opt.state_dict(),
                    }
                    torch.save(state, resume_path.with_suffix(".tmp"))
                    resume_path.with_suffix(".tmp").replace(resume_path)
                    atomic_json(out / "samples.json", samples)
                    print(
                        f"{args.method}: step {step}/{args.steps}, loss {loss.item():.6g}, target PSNR {samples[-1]['psnr_db']:.2f} dB",
                        flush=True,
                    )
    atomic_json(
        out / "results.json",
        {
            "config": params,
            "completed_steps": len(rows),
            "samples": samples,
            "training_seconds": elapsed,
            "final_loss": rows[-1]["loss"],
            "average_last_20_loss": float(np.mean([x["loss"] for x in rows[-20:]])),
            "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
        },
    )


if __name__ == "__main__":
    main()
