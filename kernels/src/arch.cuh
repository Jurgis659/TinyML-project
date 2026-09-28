/**
 * Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
 * Confidential and Proprietary.
 *
 * Per-architecture dispatch scaffold. Every kernel is ``template<int ARCH, ...>
 * __global__`` and instantiated for the four supported archs; the host picks the
 * instantiation for the current device with ``dispatch_arch``. The v1 kernels
 * are arch-generic, so today the four instantiations are identical; the
 * template is where an arch-specific (tcgen05, wgmma) variant slots in later
 * without touching the host side.
 */
#pragma once

#include <stdexcept>
#include <string>
#include <utility>

#include "nunchux_attnbwd/common.h"

namespace nunchux::attnbwd {

/** @brief Compile-time knobs of one architecture (``arch`` is ``__CUDA_ARCH__``-style). */
template<int ARCH>
struct Config {
    static constexpr int arch = ARCH;
};

using Sm90  = Config<900>;
using Sm100 = Config<1000>;
using Sm103 = Config<1030>;
using Sm120 = Config<1200>;

/**
 * @brief Call ``f.template operator()<ARCH>()`` for the current device's arch.
 *
 * @throws std::runtime_error for a device outside sm_90 / sm_100 / sm_103 / sm_120.
 */
template<class F>
void dispatch_arch(F &&f) {
    const int arch = currentDeviceArch();
    switch (arch) {
    case Sm90::arch:
        std::forward<F>(f).template operator()<Sm90::arch>();
        return;
    case Sm100::arch:
        std::forward<F>(f).template operator()<Sm100::arch>();
        return;
    case Sm103::arch:
        std::forward<F>(f).template operator()<Sm103::arch>();
        return;
    case Sm120::arch:
        std::forward<F>(f).template operator()<Sm120::arch>();
        return;
    default:
        throw std::runtime_error("nunchux-attnbwd: unsupported device arch " + std::to_string(arch / 10) +
                                 " (built for 90/100/103/120)");
    }
}

} // namespace nunchux::attnbwd
