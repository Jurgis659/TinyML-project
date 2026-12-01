#!/usr/bin/env bash
# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
#
# Build the tcgen05 PiSA backward (kernels/tcgen05/pisa_bwd.cu) as a torch-free shared
# library that nunchux.attnbwd.backends.pisa_cuda loads with ctypes:
#
#   scripts/build_pisa_cuda.sh [OUT]      # default OUT: src/nunchux/attnbwd/_lib/libnunchux_attnbwd_pisa.so
#
# The sm_100 family target covers B200 (sm_100) and B300 (sm_103); nvcc >= 12.9. The CUDA
# runtime is linked shared, so the library uses the libcudart torch already loaded, and the
# driver library supplies cuTensorMapEncodeTiled. One build serves every venv on the host
# (import the package with PYTHONPATH=src, or point NUNCHUX_ATTNBWD_PISA_CUDA_LIB at OUT).
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
nvcc="${NVCC:-$(command -v nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)}"
out="${1:-$root/src/nunchux/attnbwd/_lib/libnunchux_attnbwd_pisa.so}"

if ! "$nvcc" --version >/dev/null 2>&1; then
  echo "build_pisa_cuda: nvcc not found (set NVCC=/path/to/nvcc)" >&2
  exit 2
fi
mkdir -p "$(dirname "$out")"
"$nvcc" --gpu-architecture=compute_100f --gpu-code=sm_100f \
  -O3 -std=c++20 --expt-relaxed-constexpr -cudart shared \
  -shared -Xcompiler -fPIC \
  -I "$root/kernels/include" \
  "$root/kernels/tcgen05/pisa_bwd.cu" -lcuda -o "$out"
echo "build_pisa_cuda: wrote $out"
