TORCH_WHEEL = "https://download-r2.pytorch.org/whl/cu130/torch-2.14.0%2Bcu130-cp312-cp312-manylinux_2_28_x86_64.whl"

TV_WHEEL = "https://download-r2.pytorch.org/whl/cu130/torchvision-0.29.0%2Bcu130-cp312-cp312-manylinux_2_28_x86_64.whl"
QWEN_PACKAGES = (
    "diffusers==0.43.0",
    "transformers==5.24.1",
    "accelerate==1.16.0",
    "peft==0.22.0",
    "safetensors==0.8.0",
    "huggingface-hub==2.5.0",
    "ftfy==6.3.1",
    f"torchvision @ {TV_WHEEL}",
)
FA4_PACKAGES = ("flash-attn-4[cu13]==4.0.0b25", "quack-kernels==0.6.4", "pillow==13.0.0")
FA4_OVERRIDES = ("nvidia-cutlass-dsl[cu13]==4.7.0", "quack-kernels==0.6.4")


def cuda_fa4_image():
    import modal

    return (
        modal.Image.from_registry("nvidia/cuda:13.2.0-devel-ubuntu24.04", add_python="3.12")
        .run_commands(
            "printf '%s\\n' "
            + " ".join(f"'{pin}'" for pin in FA4_OVERRIDES)
            + " > /tmp/fa4-overrides.txt"
        )
        .uv_pip_install(
            f"torch @ {TORCH_WHEEL}",
            *FA4_PACKAGES,
            extra_options="--only-binary=:all: --overrides /tmp/fa4-overrides.txt",
        )
    )
