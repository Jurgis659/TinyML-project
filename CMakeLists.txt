# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
#
# nunchux-attnbwd build entry. The CUDA extension is OPTIONAL:
#   NUNCHUX_ATTNBWD_CUDA = auto  build it when a CUDA compiler is found (default)
#                        = 1     require it (configure fails without nvcc)
#                        = 0     skip it (pure-Python wheel)
# Without the extension the Triton, FA4, SDPA and reference backends still work.
cmake_minimum_required(VERSION 3.28)
project(nunchux_attnbwd VERSION 0.1.0 LANGUAGES CXX)

set(NUNCHUX_ATTNBWD_CUDA "auto" CACHE STRING "auto | 1 | 0 : build the CUDA extension")
string(TOLOWER "${NUNCHUX_ATTNBWD_CUDA}" _attnbwd_cuda)

set(_attnbwd_have_cuda FALSE)
if(NOT _attnbwd_cuda STREQUAL "0" AND NOT _attnbwd_cuda STREQUAL "off" AND NOT _attnbwd_cuda STREQUAL "false")
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        find_package(CUDAToolkit QUIET)
        if(CUDAToolkit_FOUND)
            set(_attnbwd_have_cuda TRUE)
        endif()
    endif()
endif()

if(NOT _attnbwd_have_cuda)
    if(_attnbwd_cuda STREQUAL "1" OR _attnbwd_cuda STREQUAL "on" OR _attnbwd_cuda STREQUAL "true")
        message(FATAL_ERROR
            "nunchux-attnbwd: NUNCHUX_ATTNBWD_CUDA=1 but no CUDA toolchain was found "
            "(set CUDACXX=/path/to/nvcc, or use NUNCHUX_ATTNBWD_CUDA=0 for a pure-Python install).")
    endif()
    message(STATUS "nunchux-attnbwd: CUDA extension NOT built "
                   "(NUNCHUX_ATTNBWD_CUDA=${NUNCHUX_ATTNBWD_CUDA}, nvcc='${CMAKE_CUDA_COMPILER}'); "
                   "pure-Python install.")
    return()
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CudaArchitecture)
include(CompilerOptions)
configure_cuda_architectures()
message(STATUS "nunchux-attnbwd: building CUDA extension for ${CMAKE_CUDA_ARCHITECTURES} with nvcc ${CMAKE_CUDA_COMPILER_VERSION}")

add_subdirectory(kernels)
add_subdirectory(src/nunchux/attnbwd/csrc)
