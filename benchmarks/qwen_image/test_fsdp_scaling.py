"""Run via torchrun with one or two CPU ranks to check Qwen FSDP and replicated optimizer updates."""

import os
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
from diffusers import QwenImageTransformer2DModel
from fsdp_scaling import measure
from test_integration import dense_oracle


def main():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    assert int(os.environ["WORLD_SIZE"]) in (1, 2)
    model = QwenImageTransformer2DModel(
        num_layers=2,
        attention_head_dim=128,
        num_attention_heads=2,
        in_channels=64,
        out_channels=16,
        joint_attention_dim=128,
        axes_dims_rope=[16, 56, 56],
    ).to(torch.bfloat16)
    clean = torch.randn(1, 4, 64)
    embedding = torch.randn(1, 3, 128).to(torch.bfloat16)
    dist.init_process_group("gloo")
    try:
        with patch("attention.apply_method", dense_oracle):
            measure(
                model,
                clean,
                embedding,
                [[(1, 2, 2)]],
                torch.device("cpu"),
                "cpu-sdpa-smoke",
                2,
                warmup=1,
                steps=2,
                output=Path(sys.argv[1]),
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
