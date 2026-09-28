# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
#
# CUDA architecture selection for nunchux-attnbwd. Derived from the FAST/ALL
# detection pattern of nunchux-kernels (cmake/CudaArchitecture.cmake).
#
#   NUNCHUX_INSTALL_MODE (env)       FAST: archs of the local GPUs via nvidia-smi (default)
#                                    ALL:  every supported arch
#   NUNCHUX_ATTNBWD_ARCH_SPECIFIC    1 (env) or ON (CMake option): the arch-specific
#                                    sm_XXa targets, for future tcgen05 / wgmma kernels
#   NUNCHUX_BUILD_WHEELS (env)       1: SASS only (`-real`), no PTX in the binary
#
# Supported: 9.0 (H100 / H200), 10.0 (B200), 10.3 (B300), 12.0 (RTX PRO 6000 / 5090).
# The v1 kernels are arch-generic, so the default targets are the plain sm_90 ...
# sm_120: SASS for every arch in the list plus PTX for the newest one, so a device
# newer than the list can still JIT it. With NUNCHUX_ATTNBWD_ARCH_SPECIFIC the
# `a` variants replace them and carry their nvcc floors (sm_90a >= 12.0,
# sm_100a / sm_120a >= 12.8, sm_103a >= 12.9).
#
# Usage:
#   include(CudaArchitecture)
#   configure_cuda_architectures()
#
# Output (parent scope): CMAKE_CUDA_ARCHITECTURES
# ============================================================================

set(NUNCHUX_ATTNBWD_ALL_ARCHS "9.0;10.0;10.3;12.0")

option(NUNCHUX_ATTNBWD_ARCH_SPECIFIC "Build the arch-specific sm_XXa targets" OFF)

# ----------------------------------------------------------------------------
# _attnbwd_detect_local_archs(<out_list> <out_ok>)
# Compute capabilities of the local GPUs in dot notation, via nvidia-smi.
# ----------------------------------------------------------------------------
function(_attnbwd_detect_local_archs out_list out_ok)
    execute_process(
        COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
        OUTPUT_VARIABLE caps
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE rc
        ERROR_QUIET
    )
    if(rc EQUAL 0 AND caps)
        string(REPLACE "\n" ";" caps "${caps}")
        list(TRANSFORM caps STRIP)
        list(REMOVE_DUPLICATES caps)
        set(${out_list} "${caps}" PARENT_SCOPE)
        set(${out_ok} TRUE PARENT_SCOPE)
        message(STATUS "nunchux-attnbwd: detected local GPU architectures ${caps}")
    else()
        set(${out_list} "" PARENT_SCOPE)
        set(${out_ok} FALSE PARENT_SCOPE)
        message(WARNING "nunchux-attnbwd: nvidia-smi detection failed or found no GPU")
    endif()
endfunction()

# ----------------------------------------------------------------------------
# _attnbwd_convert_archs(<dot_list> <specific> <out_list>)
# Dot notation -> CMake form ("10.3" -> "103" or "103a"), dropping archs the
# kernels do not target or the installed nvcc cannot emit. Sorted ascending.
# ----------------------------------------------------------------------------
function(_attnbwd_convert_archs dot_list specific out_list)
    set(result "")
    foreach(cap IN LISTS dot_list)
        string(REPLACE "." "" arch "${cap}")
        if(arch STREQUAL "90")
            set(min_plain "11.8")
            set(min_a "12.0")
        elseif(arch STREQUAL "100" OR arch STREQUAL "120")
            set(min_plain "12.8")
            set(min_a "12.8")
        elseif(arch STREQUAL "103")
            set(min_plain "12.9")
            set(min_a "12.9")
        else()
            message(STATUS "nunchux-attnbwd: skipping arch ${cap}: only 9.0 / 10.0 / 10.3 / 12.0 are supported")
            continue()
        endif()
        if(specific)
            set(min_cuda "${min_a}")
            set(suffix "a")
        else()
            set(min_cuda "${min_plain}")
            set(suffix "")
        endif()
        if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS "${min_cuda}")
            message(STATUS "nunchux-attnbwd: skipping arch sm_${arch}${suffix}: needs CUDA >= ${min_cuda} "
                           "(have ${CMAKE_CUDA_COMPILER_VERSION})")
            continue()
        endif()
        list(APPEND result "${arch}${suffix}")
    endforeach()
    list(REMOVE_DUPLICATES result)
    list(SORT result COMPARE NATURAL)
    set(${out_list} "${result}" PARENT_SCOPE)
endfunction()

# ----------------------------------------------------------------------------
# configure_cuda_architectures()
# ----------------------------------------------------------------------------
function(configure_cuda_architectures)
    set(mode "$ENV{NUNCHUX_INSTALL_MODE}")
    if(NOT mode)
        set(mode "FAST")
    endif()
    string(TOUPPER "${mode}" mode)

    set(specific ${NUNCHUX_ATTNBWD_ARCH_SPECIFIC})
    if("$ENV{NUNCHUX_ATTNBWD_ARCH_SPECIFIC}" STREQUAL "1")
        set(specific ON)
    endif()

    if(mode STREQUAL "FAST")
        _attnbwd_detect_local_archs(detected ok)
        if(ok)
            set(selected "${detected}")
            message(STATUS "nunchux-attnbwd: FAST mode, building for ${selected}")
        else()
            set(selected "${NUNCHUX_ATTNBWD_ALL_ARCHS}")
            message(WARNING "nunchux-attnbwd: GPU detection failed, falling back to ALL (${selected})")
        endif()
    elseif(mode STREQUAL "ALL")
        set(selected "${NUNCHUX_ATTNBWD_ALL_ARCHS}")
        message(STATUS "nunchux-attnbwd: ALL mode, building for ${selected}")
    else()
        message(FATAL_ERROR "nunchux-attnbwd: NUNCHUX_INSTALL_MODE must be FAST or ALL, got '${mode}'")
    endif()

    _attnbwd_convert_archs("${selected}" "${specific}" archs)

    # An empty list would make CMake fall back to its default arch and produce a
    # binary that installs cleanly and runs nothing. Stop here instead.
    if(NOT archs)
        message(FATAL_ERROR
            "nunchux-attnbwd: no supported CUDA architecture survived filtering. Requested '${selected}' "
            "with nvcc ${CMAKE_CUDA_COMPILER_VERSION}; supported are sm_90 / sm_100 / sm_103 / sm_120 "
            "(see the 'skipping arch' notes above).")
    endif()

    # SASS for every arch; PTX only for the newest (the list is sorted ascending),
    # and none at all in wheel builds.
    set(wheels FALSE)
    if("$ENV{NUNCHUX_BUILD_WHEELS}" STREQUAL "1")
        set(wheels TRUE)
    endif()
    list(LENGTH archs n)
    math(EXPR last "${n} - 1")
    set(final "")
    set(i 0)
    foreach(arch IN LISTS archs)
        if(wheels OR NOT i EQUAL last)
            list(APPEND final "${arch}-real")
        else()
            list(APPEND final "${arch}")
        endif()
        math(EXPR i "${i} + 1")
    endforeach()
    if(wheels)
        message(STATUS "nunchux-attnbwd: wheel build, SASS only (no PTX)")
    endif()

    set(CMAKE_CUDA_ARCHITECTURES "${final}" PARENT_SCOPE)
    message(STATUS "CMAKE_CUDA_ARCHITECTURES: ${final}")
endfunction()
