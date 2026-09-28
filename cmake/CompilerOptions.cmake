# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
#
# Compiler flags for nunchux-attnbwd, one function per language so the torch-free
# kernel library and the PyTorch binding module get the same treatment. Derived
# from nunchux-kernels (cmake/CompilerOptions.cmake).
#
#   nunchux_attnbwd_cxx_options(<target>)   host C++ (the binding module)
#   nunchux_attnbwd_cuda_options(<target>)  CUDA (the kernel library)
#
# The language standards (C++20 / CUDA C++20) are set by the root CMakeLists.
# ============================================================================

function(nunchux_attnbwd_cxx_options target)
    target_compile_options(${target} PRIVATE
        # Only PyInit_* leaves the module; everything else stays local to the .so.
        $<$<COMPILE_LANGUAGE:CXX>:-fvisibility=hidden>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-O3>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Debug>>:-g>
    )
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        target_compile_definitions(${target} PRIVATE DEBUG=1)
    else()
        target_compile_definitions(${target} PRIVATE NDEBUG)
    endif()
endfunction()

function(nunchux_attnbwd_cuda_options target)
    target_compile_options(${target} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda>
        $<$<COMPILE_LANGUAGE:CUDA>:--ptxas-options=--allow-expensive-optimizations=true>
        # bf16 / fp16 conversion operators and intrinsics.
        $<$<COMPILE_LANGUAGE:CUDA>:-U__CUDA_NO_HALF_OPERATORS__>
        $<$<COMPILE_LANGUAGE:CUDA>:-U__CUDA_NO_HALF_CONVERSIONS__>
        $<$<COMPILE_LANGUAGE:CUDA>:-U__CUDA_NO_HALF2_OPERATORS__>
        $<$<COMPILE_LANGUAGE:CUDA>:-U__CUDA_NO_HALF2_CONVERSIONS__>
        $<$<COMPILE_LANGUAGE:CUDA>:-U__CUDA_NO_BFLOAT16_OPERATORS__>
        $<$<COMPILE_LANGUAGE:CUDA>:-U__CUDA_NO_BFLOAT16_CONVERSIONS__>
        $<$<COMPILE_LANGUAGE:CUDA>:-U__CUDA_NO_BFLOAT162_OPERATORS__>
        $<$<COMPILE_LANGUAGE:CUDA>:-U__CUDA_NO_BFLOAT162_CONVERSIONS__>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-O3>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-G>
    )
    if("$ENV{NUNCHUX_BUILD_WHEELS}" STREQUAL "1")
        # Wheels: hide the host-side kernel launchers as well; no line info.
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fvisibility=hidden>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fvisibility-inlines-hidden>
        )
    else()
        # Development builds: source line info for nsight-compute / cuda-gdb.
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info>
        )
    endif()
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        target_compile_definitions(${target} PRIVATE DEBUG=1)
    else()
        target_compile_definitions(${target} PRIVATE NDEBUG)
    endif()
endfunction()
