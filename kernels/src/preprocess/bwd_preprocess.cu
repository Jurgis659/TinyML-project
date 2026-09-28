/**
 * Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
 * Confidential and Proprietary.
 *
 * Backward preprocess kernel: delta[b, h, s] = sum_d dout[b, s, h, d] * o[b, s, h, d].
 *
 * One warp per (b, s, h) row. Each lane reads a 16-byte vector of both operands
 * per step when the row is 16-byte aligned (D a multiple of 8 for 16-bit types,
 * 4 for fp32), otherwise one element per step. The products accumulate in fp32
 * per lane and a shuffle reduction sums the warp.
 */
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "arch.cuh"
#include "nunchux_attnbwd/common.h"
#include "nunchux_attnbwd/preprocess.h"

namespace nunchux::attnbwd {
namespace {

constexpr int kWarpSize      = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kThreadsPerBlk = kWarpSize * kWarpsPerBlock;
constexpr int64_t kMaxBlocks = int64_t(1) << 22;

template<typename T>
__device__ __forceinline__ float to_float(T v);
template<>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}
template<>
__device__ __forceinline__ float to_float<__half>(__half v) {
    return __half2float(v);
}
template<>
__device__ __forceinline__ float to_float<float>(float v) {
    return v;
}

/** @brief Elements per 16-byte vector load. */
template<typename T>
struct Vec {
    static constexpr int width = 16 / int(sizeof(T));
};

/**
 * @brief One warp per row; ``VEC`` selects 16-byte vector loads.
 *
 * Rows are numbered ``(b * S + s) * H + h`` so neighbouring warps read
 * neighbouring memory when the input is contiguous; the output index follows
 * the ``[B, H, S]`` layout the backward kernels consume.
 */
template<int ARCH, typename T, bool VEC>
__global__ void __launch_bounds__(kThreadsPerBlk) bwd_preprocess_kernel(float *__restrict__ delta,
                                                                        const T *__restrict__ o,
                                                                        const T *__restrict__ dout,
                                                                        int64_t rows,
                                                                        int64_t S,
                                                                        int64_t H,
                                                                        int64_t D,
                                                                        int64_t stride_b,
                                                                        int64_t stride_s,
                                                                        int64_t stride_h) {
    static_assert(Config<ARCH>::arch == ARCH, "arch scaffold");
    constexpr int W = VEC ? Vec<T>::width : 1;

    const int lane = int(threadIdx.x) % kWarpSize;
    const int warp = int(threadIdx.x) / kWarpSize;

    for (int64_t row = int64_t(blockIdx.x) * kWarpsPerBlock + warp; row < rows;
         row += int64_t(gridDim.x) * kWarpsPerBlock) {
        const int64_t h   = row % H;
        const int64_t s   = (row / H) % S;
        const int64_t b   = row / (H * S);
        const int64_t off = b * stride_b + s * stride_s + h * stride_h;
        const T *po       = o + off;
        const T *pd       = dout + off;

        float acc = 0.0f;
        if constexpr (VEC) {
            for (int64_t i = int64_t(lane) * W; i < D; i += int64_t(kWarpSize) * W) {
                const uint4 vo = *reinterpret_cast<const uint4 *>(po + i);
                const uint4 vd = *reinterpret_cast<const uint4 *>(pd + i);
                const T *eo    = reinterpret_cast<const T *>(&vo);
                const T *ed    = reinterpret_cast<const T *>(&vd);
#pragma unroll
                for (int k = 0; k < W; ++k) {
                    acc = fmaf(to_float<T>(eo[k]), to_float<T>(ed[k]), acc);
                }
            }
        } else {
            for (int64_t i = lane; i < D; i += kWarpSize) {
                acc = fmaf(to_float<T>(po[i]), to_float<T>(pd[i]), acc);
            }
        }

#pragma unroll
        for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, offset);
        }
        if (lane == 0) {
            delta[(b * H + h) * S + s] = acc;
        }
    }
}

template<typename T>
void launch(float *delta,
            const void *o,
            const void *dout,
            int64_t B,
            int64_t S,
            int64_t H,
            int64_t D,
            int64_t stride_b,
            int64_t stride_s,
            int64_t stride_h,
            cudaStream_t stream) {
    const int64_t rows = B * S * H;
    if (rows == 0 || D == 0) {
        return;
    }
    constexpr int W    = Vec<T>::width;
    const auto aligned = [](int64_t stride) { return (stride * int64_t(sizeof(T))) % 16 == 0; };
    const bool vec = D % W == 0 && isAligned(o, 16) && isAligned(dout, 16) && aligned(stride_b) && aligned(stride_s) &&
                     aligned(stride_h);

    const auto *to = static_cast<const T *>(o);
    const auto *td = static_cast<const T *>(dout);
    const dim3 grid(unsigned(std::min<int64_t>(ceilDiv<int64_t>(rows, kWarpsPerBlock), kMaxBlocks)));
    const dim3 block(kThreadsPerBlk);

    dispatch_arch([&]<int ARCH>() {
        if (vec) {
            bwd_preprocess_kernel<ARCH, T, true>
                <<<grid, block, 0, stream>>>(delta, to, td, rows, S, H, D, stride_b, stride_s, stride_h);
        } else {
            bwd_preprocess_kernel<ARCH, T, false>
                <<<grid, block, 0, stream>>>(delta, to, td, rows, S, H, D, stride_b, stride_s, stride_h);
        }
    });
    checkCUDA(cudaGetLastError(), "bwd_preprocess kernel launch");
}

} // namespace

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
                    cudaStream_t stream) {
    switch (dtype) {
    case 0:
        launch<__nv_bfloat16>(delta, o, dout, B, S, H, D, stride_b, stride_s, stride_h, stream);
        return;
    case 1:
        launch<__half>(delta, o, dout, B, S, H, D, stride_b, stride_s, stride_h, stream);
        return;
    case 2:
        launch<float>(delta, o, dout, B, S, H, D, stride_b, stride_s, stride_h, stream);
        return;
    default:
        throw std::invalid_argument("nunchux-attnbwd: bwd_preprocess dtype must be 0 (bf16), 1 (fp16) or 2 (fp32)");
    }
}

} // namespace nunchux::attnbwd
