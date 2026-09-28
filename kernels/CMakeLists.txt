# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
#
# libnunchux_attnbwd_kernels.a: the torch-free CUDA kernel library. Nothing under
# kernels/ may include a PyTorch or Python header; the binding module in
# src/nunchux/attnbwd/csrc is the only place those are allowed.
#
# Dependencies: the CUDA runtime only.
# ============================================================================

find_package(CUDAToolkit REQUIRED)

file(GLOB_RECURSE NUNCHUX_ATTNBWD_KERNEL_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu"
)
if(NOT NUNCHUX_ATTNBWD_KERNEL_SOURCES)
    message(FATAL_ERROR "nunchux-attnbwd: no kernel sources found under kernels/src/")
endif()
list(LENGTH NUNCHUX_ATTNBWD_KERNEL_SOURCES _n_kernel_sources)
message(STATUS "nunchux-attnbwd: ${_n_kernel_sources} kernel source file(s)")

add_library(nunchux_attnbwd_kernels STATIC ${NUNCHUX_ATTNBWD_KERNEL_SOURCES})

target_include_directories(nunchux_attnbwd_kernels
    PUBLIC  "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

# The archive is linked into a Python module, so every object must be PIC.
set_target_properties(nunchux_attnbwd_kernels PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RUNTIME_LIBRARY Shared
)

nunchux_attnbwd_cuda_options(nunchux_attnbwd_kernels)

target_link_libraries(nunchux_attnbwd_kernels PUBLIC CUDA::cudart)
