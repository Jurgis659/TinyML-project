/**
 * Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
 * Confidential and Proprietary.
 *
 * PyTorch bindings of the nunchux-attnbwd CUDA extension: the only translation
 * unit that includes torch headers. Custom ops register in the
 * ``nunchux_attnbwd`` namespace (never ``nunchux``); their fake implementations
 * live in ``_fakes.py``. The pybind11 surface carries build metadata only.
 * Structure follows nunchux-kernels' src/nunchux/kernels/csrc/bindings.cpp.
 */
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/library.h>

#include <cstdint>
#include <string>
#include <vector>

#include "nunchux_attnbwd/common.h"
#include "nunchux_attnbwd/decode.h"
#include "nunchux_attnbwd/preprocess.h"

#ifndef NUNCHUX_ATTNBWD_TORCH_VERSION
#define NUNCHUX_ATTNBWD_TORCH_VERSION "unknown"
#endif
#ifndef NUNCHUX_ATTNBWD_CUDA_ARCHS
#define NUNCHUX_ATTNBWD_CUDA_ARCHS ""
#endif
#ifndef NUNCHUX_ATTNBWD_NVCC
#define NUNCHUX_ATTNBWD_NVCC "unknown"
#endif

namespace {

/** @brief The kernel library's dtype code for a supported input scalar type. */
int preprocess_dtype_code(at::ScalarType t) {
    switch (t) {
    case at::kBFloat16:
        return 0;
    case at::kHalf:
        return 1;
    case at::kFloat:
        return 2;
    default:
        TORCH_CHECK(false, "nunchux_attnbwd::bwd_preprocess: dtype must be bfloat16, float16 or float32, got ", t);
    }
}

/**
 * @brief ``delta[b, h, s] = sum_d dout[b, s, h, d] * o[b, s, h, d]`` in fp32.
 *
 * ``o`` and ``dout`` are ``[B, S, H, D]`` on the same CUDA device with the same
 * dtype. The kernel reads both through one stride set with a contiguous last
 * dim, so a transposed view is fine as long as both tensors share it; any
 * other pairing is copied to contiguous first.
 */
at::Tensor bwd_preprocess_cuda(const at::Tensor &o_in, const at::Tensor &dout_in) {
    TORCH_CHECK(o_in.is_cuda(), "nunchux_attnbwd::bwd_preprocess: o must be a CUDA tensor");
    TORCH_CHECK(dout_in.is_cuda() && dout_in.device() == o_in.device(),
                "nunchux_attnbwd::bwd_preprocess: dout must be on o's device");
    TORCH_CHECK(o_in.dim() == 4, "nunchux_attnbwd::bwd_preprocess: o must be [B, S, H, D], got ", o_in.sizes());
    TORCH_CHECK(o_in.sizes() == dout_in.sizes(),
                "nunchux_attnbwd::bwd_preprocess: o and dout must have the same shape, got ",
                o_in.sizes(),
                " vs ",
                dout_in.sizes());
    TORCH_CHECK(o_in.scalar_type() == dout_in.scalar_type(),
                "nunchux_attnbwd::bwd_preprocess: o and dout must have the same dtype, got ",
                o_in.scalar_type(),
                " vs ",
                dout_in.scalar_type());
    const int dtype = preprocess_dtype_code(o_in.scalar_type());

    at::Tensor o    = o_in;
    at::Tensor dout = dout_in;
    if (o.stride(3) != 1 || o.strides() != dout.strides()) {
        o    = o.contiguous();
        dout = dout.contiguous();
    }
    const int64_t B = o.size(0);
    const int64_t S = o.size(1);
    const int64_t H = o.size(2);
    const int64_t D = o.size(3);

    const c10::cuda::CUDAGuard guard(o.device());
    at::Tensor delta = at::empty({B, H, S}, o.options().dtype(at::kFloat));
    if (delta.numel() == 0) {
        return delta;
    }
    if (D == 0) {
        return delta.zero_();
    }
    nunchux::attnbwd::bwd_preprocess(delta.data_ptr<float>(),
                                     o.const_data_ptr(),
                                     dout.const_data_ptr(),
                                     dtype,
                                     B,
                                     S,
                                     H,
                                     D,
                                     o.stride(0),
                                     o.stride(1),
                                     o.stride(2),
                                     c10::cuda::getCurrentCUDAStream().stream());
    return delta;
}

/**
 * @brief Decode MXFP8 ``codes`` (uint8 ``[..., N]``, ``N % 32 == 0``) with ue8m0
 * ``scales`` (uint8, ``numel == codes.numel() / 32``) into ``out_dtype``.
 *
 * ``out_dtype`` is the ``c10::ScalarType`` integer (bfloat16 = 15, float32 = 6);
 * the schema carries a plain ``int`` because ``ScalarType`` arguments do not
 * round-trip through every export path.
 */
at::Tensor mxfp8_decode_cuda(const at::Tensor &codes_in, const at::Tensor &scales_in, int64_t out_dtype) {
    TORCH_CHECK(codes_in.is_cuda(), "nunchux_attnbwd::mxfp8_decode: codes must be a CUDA tensor");
    TORCH_CHECK(scales_in.is_cuda() && scales_in.device() == codes_in.device(),
                "nunchux_attnbwd::mxfp8_decode: scales must be on codes' device");
    TORCH_CHECK(codes_in.scalar_type() == at::kByte && scales_in.scalar_type() == at::kByte,
                "nunchux_attnbwd::mxfp8_decode: codes and scales must be uint8, got ",
                codes_in.scalar_type(),
                " and ",
                scales_in.scalar_type());
    TORCH_CHECK(codes_in.dim() >= 1, "nunchux_attnbwd::mxfp8_decode: codes must have at least one dim");
    const int64_t cols = codes_in.size(-1);
    TORCH_CHECK(
        cols % 32 == 0, "nunchux_attnbwd::mxfp8_decode: last dim of codes must be a multiple of 32, got ", cols);
    TORCH_CHECK(scales_in.numel() == codes_in.numel() / 32,
                "nunchux_attnbwd::mxfp8_decode: scales must hold codes.numel() / 32 = ",
                codes_in.numel() / 32,
                " entries, got ",
                scales_in.numel());
    constexpr auto kBF16 = static_cast<int64_t>(at::kBFloat16);
    constexpr auto kF32  = static_cast<int64_t>(at::kFloat);
    TORCH_CHECK(out_dtype == kBF16 || out_dtype == kF32,
                "nunchux_attnbwd::mxfp8_decode: out_dtype must be bfloat16 (",
                kBF16,
                ") or float32 (",
                kF32,
                "), got ",
                out_dtype);
    const auto st = static_cast<at::ScalarType>(out_dtype);

    const at::Tensor codes  = codes_in.contiguous();
    const at::Tensor scales = scales_in.contiguous();
    const c10::cuda::CUDAGuard guard(codes.device());
    at::Tensor out = at::empty(codes.sizes(), codes.options().dtype(st));
    if (out.numel() == 0) {
        return out;
    }
    const int64_t rows = codes.numel() / cols;
    nunchux::attnbwd::mxfp8_decode(out.data_ptr(),
                                   st == at::kBFloat16 ? 0 : 2,
                                   codes.const_data_ptr<uint8_t>(),
                                   scales.const_data_ptr<uint8_t>(),
                                   rows,
                                   cols,
                                   c10::cuda::getCurrentCUDAStream().stream());
    return out;
}

/** @brief The build's CMAKE_CUDA_ARCHITECTURES entries without their -real / -virtual suffixes. */
std::vector<std::string> compiled_archs() {
    std::vector<std::string> out;
    const std::string all = NUNCHUX_ATTNBWD_CUDA_ARCHS;
    std::size_t start     = 0;
    while (start <= all.size()) {
        std::size_t end = all.find(',', start);
        if (end == std::string::npos) {
            end = all.size();
        }
        std::string item = all.substr(start, end - start);
        for (const char *suffix : {"-real", "-virtual"}) {
            const std::string s = suffix;
            if (item.size() > s.size() && item.compare(item.size() - s.size(), s.size(), s) == 0) {
                item.erase(item.size() - s.size());
            }
        }
        if (!item.empty()) {
            out.push_back(item);
        }
        start = end + 1;
    }
    return out;
}

} // namespace

TORCH_LIBRARY_FRAGMENT(nunchux_attnbwd, m) {
    m.def("bwd_preprocess(Tensor o, Tensor dout) -> Tensor");
    m.def("mxfp8_decode(Tensor codes, Tensor scales, int out_dtype) -> Tensor");
}

TORCH_LIBRARY_IMPL(nunchux_attnbwd, CUDA, m) {
    m.impl("bwd_preprocess", &bwd_preprocess_cuda);
    m.impl("mxfp8_decode", &mxfp8_decode_cuda);
}

PYBIND11_MODULE(_C, m, pybind11::mod_gil_not_used()) {
    m.doc() = "nunchux-attnbwd CUDA extension; the ops live under torch.ops.nunchux_attnbwd";

    m.def(
        "cuda_sm",
        [] { return nunchux::attnbwd::currentDeviceArch(); },
        "Compute capability of the current CUDA device as major * 100 + minor * 10 (1030 for B300).");

    m.def(
        "build_info",
        [] {
            pybind11::dict d;
            d["torch"]      = NUNCHUX_ATTNBWD_TORCH_VERSION;
            d["cuda_archs"] = NUNCHUX_ATTNBWD_CUDA_ARCHS;
            d["nvcc"]       = NUNCHUX_ATTNBWD_NVCC;
#if defined(_GLIBCXX_USE_CXX11_ABI) && _GLIBCXX_USE_CXX11_ABI
            d["cxx11_abi"] = true;
#else
            d["cxx11_abi"] = false;
#endif
            return d;
        },
        "What the extension was built against: torch version, CUDA arch list, nvcc version, C++11 ABI flag.");

    m.def("compiled_archs", &compiled_archs, "CUDA architectures in the binary, e.g. ['90', '100', '103', '120'].");

    m.def(
        "scalar_type_ints",
        [] {
            pybind11::dict d;
            d["bfloat16"] = static_cast<int64_t>(at::kBFloat16);
            d["float32"]  = static_cast<int64_t>(at::kFloat);
            d["float16"]  = static_cast<int64_t>(at::kHalf);
            return d;
        },
        "c10::ScalarType integer values the ops accept in their `int out_dtype` slots.");
}
