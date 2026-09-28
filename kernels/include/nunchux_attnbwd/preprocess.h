/**
 * Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
 * Confidential and Proprietary.
 *
 * Attention backward preprocess: the per-row dot product of the output and its
 * gradient that every FlashAttention-style backward needs before the main loop.
 */
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace nunchux::attnbwd {

/**
 * @brief ``delta[(b * H + h) * S + s] = sum_d dout[b, s, h, d] * o[b, s, h, d]`` in fp32.
 *
 * ``o`` and ``dout`` are ``[B, S, H, D]`` with the same strides (in elements)
 * and a contiguous last dimension; ``delta`` is a contiguous ``[B, H, S]`` fp32
 * buffer. The products and the sum are fp32 whatever the input dtype.
 *
 * @param delta    Output, ``B * H * S`` floats.
 * @param o        Attention output.
 * @param dout     Gradient of the attention output.
 * @param dtype    Element type of ``o`` and ``dout``: 0 = bf16, 1 = fp16, 2 = fp32.
 * @param B,S,H,D  Batch, sequence, heads, head dim.
 * @param stride_b,stride_s,stride_h  Strides of ``o`` / ``dout`` in elements.
 * @param stream   CUDA stream to launch on.
 * @throws std::invalid_argument for an unknown ``dtype``.
 * @throws std::runtime_error when the launch fails or the device arch is unsupported.
 */
void bwd_preprocess(float *delta,
                    const void *o,
                    const void *dout,
                    int dtype,
                    int64_t B,
                    int64_t S,
                    int64_t H,
                    int64_t D,
                    int64_t stride_b,
                    int64_t stride_s,
                    int64_t stride_h,
                    cudaStream_t stream);

} // namespace nunchux::attnbwd
