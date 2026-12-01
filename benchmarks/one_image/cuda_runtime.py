import modal


TORCH_WHEEL = "https://download-r2.pytorch.org/whl/cu130/torch-2.14.0%2Bcu130-cp312-cp312-manylinux_2_28_x86_64.whl"


def cuda_fa4_image():
    return (
        modal.Image.from_registry("nvidia/cuda:13.2.0-devel-ubuntu24.04", add_python="3.12")
        .run_commands(
            "printf '%s\\n' 'nvidia-cutlass-dsl[cu13]==4.7.0' 'quack-kernels==0.6.4' > /tmp/fa4-overrides.txt"
        )
        .uv_pip_install(
            f"torch @ {TORCH_WHEEL}",
            "flash-attn-4[cu13]==4.0.0b25",
            "quack-kernels==0.6.4",
            "pillow==13.0.0",
            extra_options="--only-binary=:all: --overrides /tmp/fa4-overrides.txt",
        )
    )
