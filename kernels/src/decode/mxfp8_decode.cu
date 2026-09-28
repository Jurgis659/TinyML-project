/**
 * Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
 * Confidential and Proprietary.
 *
 * MXFP8 block decode kernel: out[r, c] = e4m3(codes[r, c]) * 2^(scales[r, c / 32] - 127).
 *
 * One thread per four codes. The e4m3 and ue8m0 decoders build the fp32 bit
 * patterns directly, so the result is bit-exact with torch's
 * ``codes.view(float8_e4m3fn).float() * 2^(scales - 127)`` without relying on
 * transcendental intrinsics. The multiply by a power of two is exact in fp32;
 * the cast to bf16 rounds to nearest even, as torch does.
 */
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "arch.cuh"
#include "nunchux_attnbwd/common.h"
#include "nunchux_attnbwd/decode.h"

namespace nunchux::attnbwd {
namespace {

constexpr int kCodesPerThread = 4;
constexpr int kBlockSize      = 256;
constexpr int64_t kMaxBlocks  = int64_t(1) << 22;

/**
 * @brief float8_e4m3fn byte -> fp32 (bias 7, subnormals ``mant * 2^-9``, 0x7F / 0xFF NaN).
 */
__device__ __forceinline__ float e4m3_to_float(uint32_t b) {
    const uint32_t sign = (b & 0x80u) << 24;
    const uint32_t exp  = (b >> 3) & 0xFu;
    const uint32_t mant = b & 0x7u;
    if (exp == 0) {
        return __uint_as_float(sign | __float_as_uint(float(mant) * 0.001953125f));
    }
    if (exp == 15 && mant == 7) {
        return __uint_as_float(sign | 0x7FC00000u);
    }
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}

/** @brief ue8m0 byte -> fp32 ``2^(e - 127)``: 0 is the fp32 subnormal 2^-127, 255 is NaN. */
__device__ __forceinline__ float ue8m0_to_float(uint32_t e) {
    if (e == 0) {
        return __uint_as_float(0x00400000u);
    }
    if (e == 255) {
        return __uint_as_float(0x7FC00000u);
    }
    return __uint_as_float(e << 23);
}

template<typename Out, bool VEC>
__device__ __forceinline__ void store4(Out *dst, const float (&v)[4]);

template<>
__device__ __forceinline__ void store4<float, true>(float *dst, const float (&v)[4]) {
    *reinterpret_cast<float4 *>(dst) = make_float4(v[0], v[1], v[2], v[3]);
}
template<>
__device__ __forceinline__ void store4<float, false>(float *dst, const float (&v)[4]) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        dst[k] = v[k];
    }
}
template<>
__device__ __forceinline__ void store4<__nv_bfloat16, true>(__nv_bfloat16 *dst, const float (&v)[4]) {
    __nv_bfloat162 lo = __floats2bfloat162_rn(v[0], v[1]);
    __nv_bfloat162 hi = __floats2bfloat162_rn(v[2], v[3]);
    uint2 packed;
    packed.x                        = *reinterpret_cast<uint32_t *>(&lo);
    packed.y                        = *reinterpret_cast<uint32_t *>(&hi);
    *reinterpret_cast<uint2 *>(dst) = packed;
}
template<>
__device__ __forceinline__ void store4<__nv_bfloat16, false>(__nv_bfloat16 *dst, const float (&v)[4]) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        dst[k] = __float2bfloat16_rn(v[k]);
    }
}

/** @brief One thread per four codes; ``VEC`` selects 4-byte loads and vector stores. */
template<int ARCH, typename Out, bool VEC>
__global__ void __launch_bounds__(kBlockSize) mxfp8_decode_kernel(Out *__restrict__ out,
                                                                  const uint8_t *__restrict__ codes,
                                                                  const uint8_t *__restrict__ scales,
                                                                  int64_t quads,
                                                                  int64_t cols) {
    static_assert(Config<ARCH>::arch == ARCH, "arch scaffold");
    const int64_t quads_per_row  = cols / kCodesPerThread;
    const int64_t scales_per_row = cols / 32;

    for (int64_t q = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; q < quads; q += int64_t(gridDim.x) * blockDim.x) {
        const int64_t row = q / quads_per_row;
        const int64_t c0  = (q - row * quads_per_row) * kCodesPerThread;
        const int64_t idx = row * cols + c0;
        const float scale = ue8m0_to_float(scales[row * scales_per_row + c0 / 32]);

        uint32_t b[4];
        if constexpr (VEC) {
            const uint32_t word = *reinterpret_cast<const uint32_t *>(codes + idx);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                b[k] = (word >> (8 * k)) & 0xFFu;
            }
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                b[k] = codes[idx + k];
            }
        }

        float v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            v[k] = e4m3_to_float(b[k]) * scale;
        }
        store4<Out, VEC>(out + idx, v);
    }
}

template<typename Out>
void launch(void *out, const uint8_t *codes, const uint8_t *scales, int64_t rows, int64_t cols, cudaStream_t stream) {
    const int64_t quads = rows * cols / kCodesPerThread;
    if (quads == 0) {
        return;
    }
    // Row starts are multiples of 32 codes, so base alignment decides the vector path.
    const bool vec = isAligned(codes, 4) && isAligned(out, 16);
    auto *tout     = static_cast<Out *>(out);
    const dim3 grid(unsigned(std::min<int64_t>(ceilDiv<int64_t>(quads, kBlockSize), kMaxBlocks)));
    const dim3 block(kBlockSize);

    dispatch_arch([&]<int ARCH>() {
        if (vec) {
            mxfp8_decode_kernel<ARCH, Out, true><<<grid, block, 0, stream>>>(tout, codes, scales, quads, cols);
        } else {
            mxfp8_decode_kernel<ARCH, Out, false><<<grid, block, 0, stream>>>(tout, codes, scales, quads, cols);
        }
    });
    checkCUDA(cudaGetLastError(), "mxfp8_decode kernel launch");
}

} // namespace

void mxfp8_decode(void *out,
                  int out_dtype,
                  const uint8_t *codes,
                  const uint8_t *scales,
                  int64_t rows,
                  int64_t cols,
                  cudaStream_t stream) {
    if (cols % 32 != 0) {
        throw std::invalid_argument("nunchux-attnbwd: mxfp8_decode needs cols % 32 == 0");
    }
    switch (out_dtype) {
    case 0:
        launch<__nv_bfloat16>(out, codes, scales, rows, cols, stream);
        return;
    case 2:
        launch<float>(out, codes, scales, rows, cols, stream);
        return;
    default:
        throw std::invalid_argument("nunchux-attnbwd: mxfp8_decode out_dtype must be 0 (bf16) or 2 (fp32)");
    }
}

} // namespace nunchux::attnbwd
