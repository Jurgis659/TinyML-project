/**
 * Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
 * Confidential and Proprietary.
 *
 * MXFP8 block decode: e4m3 codes with one ue8m0 scale per 32 codes back to
 * bf16 or fp32.
 */
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace nunchux::attnbwd {

/**
 * @brief ``out[r, c] = e4m3(codes[r, c]) * 2^(scales[r, c / 32] - 127)``.
 *
 * ``codes`` is ``[rows, cols]`` contiguous float8_e4m3fn bytes (bias 7, no inf,
 * 0x7F / 0xFF are NaN) with ``cols % 32 == 0``; ``scales`` is ``[rows, cols / 32]``
 * contiguous ue8m0 bytes (0 -> 2^-127, 255 -> NaN). The decode is bit-exact
 * with ``codes.view(torch.float8_e4m3fn).float() * 2^(scales - 127)`` followed
 * by a round-to-nearest-even cast to the output dtype.
 *
 * @param out       Output, ``rows * cols`` elements of ``out_dtype``.
 * @param out_dtype 0 = bf16, 2 = fp32.
 * @param codes     e4m3 codes.
 * @param scales    ue8m0 block scales.
 * @param rows,cols Shape of ``codes``.
 * @param stream    CUDA stream to launch on.
 * @throws std::invalid_argument for an unknown ``out_dtype`` or ``cols % 32 != 0``.
 * @throws std::runtime_error when the launch fails or the device arch is unsupported.
 */
void mxfp8_decode(void *out,
                  int out_dtype,
                  const uint8_t *codes,
                  const uint8_t *scales,
                  int64_t rows,
                  int64_t cols,
                  cudaStream_t stream);

} // namespace nunchux::attnbwd
