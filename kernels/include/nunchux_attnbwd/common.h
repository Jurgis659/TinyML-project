/**
 * Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
 * Confidential and Proprietary.
 *
 * Shared host helpers of the torch-free kernel library: CUDA error checking,
 * the cached compute capability of the current device, small integer utilities.
 * Modelled on nunchux-kernels' kernels/include/nunchux/common.h.
 */
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>

namespace nunchux::attnbwd {

/**
 * @brief Throw ``std::runtime_error`` when a CUDA runtime call failed.
 *
 * The sticky error state is cleared first so one failure does not poison the
 * next call's report.
 *
 * @param err  Return value of the runtime call.
 * @param what What was attempted, for the message.
 */
inline void checkCUDA(cudaError_t err, const char *what) {
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string("nunchux-attnbwd: ") + what + " failed: " + cudaGetErrorString(err));
    }
}

/**
 * @brief Compute capability of the current device as ``major * 100 + minor * 10``.
 *
 * 9.0 -> 900, 10.0 -> 1000, 10.3 -> 1030, 12.0 -> 1200, so it compares directly
 * against ``__CUDA_ARCH__`` values and ``Config<ARCH>::arch``. The device
 * properties query is slow, so the result is cached per device in a thread-local
 * map; the current device itself is re-read on every call because the caller
 * (a CUDAGuard in the binding) may have changed it.
 */
inline int currentDeviceArch() {
    static thread_local std::map<int, int> cache;
    int device = -1;
    checkCUDA(cudaGetDevice(&device), "cudaGetDevice");
    if (const auto it = cache.find(device); it != cache.end()) {
        return it->second;
    }
    cudaDeviceProp prop{};
    checkCUDA(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
    const int arch = prop.major * 100 + prop.minor * 10;
    cache.emplace(device, arch);
    return arch;
}

/** @brief Ceiling division for non-negative integers. */
template<typename T>
constexpr T ceilDiv(T a, T b) {
    return (a + b - 1) / b;
}

/** @brief ``true`` when ``p`` is a multiple of ``bytes``. */
inline bool isAligned(const void *p, std::size_t bytes) {
    return reinterpret_cast<std::uintptr_t>(p) % bytes == 0;
}

} // namespace nunchux::attnbwd
