# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
#
# nunchux.attnbwd._C: the PyTorch binding module. Wraps the torch-free kernel
# library with TORCH_LIBRARY registrations and a small pybind11 surface.
# Structure follows nunchux-kernels' src/nunchux/kernels/CMakeLists.txt.
# ============================================================================

message(STATUS "nunchux-attnbwd: configuring the PyTorch binding module")

# Snapshot the arch list now: TorchConfig (Caffe2/public/cuda.cmake) resets
# CMAKE_CUDA_ARCHITECTURES to OFF in this scope, and the module reports the
# list it was built with.
set(_attnbwd_cuda_archs "${CMAKE_CUDA_ARCHITECTURES}")

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)

# pybind11: the CMake package from the venv, or wherever `python -m pybind11` says.
find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
        OUTPUT_VARIABLE _pybind11_cmakedir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _pybind11_rc
        ERROR_QUIET
    )
    if(_pybind11_rc EQUAL 0 AND _pybind11_cmakedir)
        list(APPEND CMAKE_PREFIX_PATH "${_pybind11_cmakedir}")
    endif()
    find_package(pybind11 CONFIG REQUIRED)
endif()

# Torch: the one the build's Python sees, so the module links the venv's CUDA variant.
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_VARIABLE _torch_prefix
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _torch_rc
)
if(NOT _torch_rc EQUAL 0)
    message(FATAL_ERROR "nunchux-attnbwd: torch is not importable from ${Python_EXECUTABLE}; "
                        "install with --no-build-isolation in a venv that has torch>=2.13")
endif()
list(APPEND CMAKE_PREFIX_PATH "${_torch_prefix}")
find_package(Torch REQUIRED)
if(NOT Torch_VERSION)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -c "import torch; print(torch.__version__)"
        OUTPUT_VARIABLE Torch_VERSION
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
endif()
message(STATUS "nunchux-attnbwd: torch ${Torch_VERSION} at ${_torch_prefix}")

execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import os, torch; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))"
    OUTPUT_VARIABLE TORCH_LIB_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)

# The C++ ABI must match torch's or every at::Tensor crossing the boundary is garbage.
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))"
    OUTPUT_VARIABLE _torch_cxx11_abi
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(NOT _torch_cxx11_abi MATCHES "^[01]$")
    message(FATAL_ERROR "nunchux-attnbwd: could not read torch._C._GLIBCXX_USE_CXX11_ABI (got '${_torch_cxx11_abi}')")
endif()

# The CUDA runtime torch loads (a pip nvidia-*-cu13 wheel, usually), so the
# module's own libcudart dependency resolves to the same file whatever the
# import order. Falls back to the toolkit's lib dir.
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c
        "import os, re, torch; m = open('/proc/self/maps').read(); p = sorted(set(re.findall(r'(/\\S+/libcudart\\.so[^ ]*)', m))); print(os.path.dirname(p[0]) if p else '')"
    OUTPUT_VARIABLE TORCH_CUDART_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)
if(NOT TORCH_CUDART_DIR)
    set(TORCH_CUDART_DIR "${CUDAToolkit_LIBRARY_DIR}")
endif()
message(STATUS "nunchux-attnbwd: torch lib dir ${TORCH_LIB_DIR}; cudart dir ${TORCH_CUDART_DIR}")

include(FindTorchPython)

# ----------------------------------------------------------------------------
# The module
# ----------------------------------------------------------------------------
python_add_library(_C MODULE "${CMAKE_CURRENT_SOURCE_DIR}/bindings.cpp" WITH_SOABI)

target_link_libraries(_C PRIVATE
    nunchux_attnbwd_kernels
    ${TORCH_LIBRARIES}
    torch_python
    pybind11::headers
)

# CMake would split a ';' list into several definitions, so the arch list is
# carried comma-separated (compiled_archs() splits it again).
string(REPLACE ";" "," _archs_csv "${_attnbwd_cuda_archs}")
target_compile_definitions(_C PRIVATE
    NUNCHUX_ATTNBWD_TORCH_VERSION="${Torch_VERSION}"
    NUNCHUX_ATTNBWD_CUDA_ARCHS="${_archs_csv}"
    NUNCHUX_ATTNBWD_NVCC="${CMAKE_CUDA_COMPILER_VERSION}"
    _GLIBCXX_USE_CXX11_ABI=${_torch_cxx11_abi}
)

nunchux_attnbwd_cxx_options(_C)

set_target_properties(_C PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    # The module must use the same libcudart torch loaded, never a static copy.
    CUDA_RUNTIME_LIBRARY Shared
    INSTALL_RPATH "${TORCH_LIB_DIR};${TORCH_CUDART_DIR}"
    BUILD_RPATH "${TORCH_LIB_DIR};${TORCH_CUDART_DIR}"
)

# Lands at nunchux/attnbwd/_C.cpython-<tag>.so in the wheel / editable install.
install(TARGETS _C LIBRARY DESTINATION nunchux/attnbwd)

message(STATUS "nunchux-attnbwd: binding module configured")
