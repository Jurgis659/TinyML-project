# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.

# ============================================================================
# FindTorchPython Module
# ============================================================================
# Finds the torch_python library required for PyTorch Python bindings.
# This module uses CMake's native find_library instead of execute_process
# for better performance and proper caching.
#
# Prerequisites:
#   - Python_EXECUTABLE must be defined (from find_package(Python))
#   - Torch must be found (from find_package(Torch))
#
# Output Variables:
#   TORCH_PYTHON_LIBRARY - Path to libtorch_python.so/torch_python.dll
#   TORCH_PYTHON_FOUND   - TRUE if library was found
#
# Usage:
#   find_package(Python REQUIRED)
#   find_package(Torch REQUIRED)
#   include(FindTorchPython)
# ============================================================================

if(NOT Python_EXECUTABLE)
    message(FATAL_ERROR "FindTorchPython requires Python_EXECUTABLE to be set. "
                        "Call find_package(Python) first.")
endif()

if(NOT TORCH_FOUND)
    message(FATAL_ERROR "FindTorchPython requires PyTorch to be found. "
                        "Call find_package(Torch) first.")
endif()

# ============================================================================
# Determine PyTorch installation directory
# ============================================================================
# Get PyTorch installation prefix for library search paths
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import torch; import os; print(os.path.dirname(torch.__file__))"
    OUTPUT_VARIABLE TORCH_PYTHON_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE TORCH_DIR_RESULT
    ERROR_QUIET
)

if(NOT TORCH_DIR_RESULT EQUAL 0)
    message(WARNING "Failed to determine PyTorch installation directory")
    set(TORCH_PYTHON_DIR "")
endif()

# ============================================================================
# Search for torch_python library using find_library
# ============================================================================
# Try multiple possible library names and search paths
find_library(TORCH_PYTHON_LIBRARY
    NAMES
        torch_python        # Primary name (Linux/macOS)
        libtorch_python     # Alternative name
        torch_python.so     # Explicit .so extension
        libtorch_python.so
        torch_python.dll    # Windows
    PATHS
        "${TORCH_PYTHON_DIR}/lib"        # Main PyTorch lib directory
        "${TORCH_INSTALL_PREFIX}/lib"    # From Torch CMake config
        "${Python_SITELIB}/torch/lib"    # Python site-packages
        "${Python_SITEARCH}/torch/lib"   # Platform-specific site-packages
    NO_DEFAULT_PATH
)

# ============================================================================
# Fallback: Query via Python if find_library failed
# ============================================================================
# This ensures compatibility with non-standard PyTorch installations
if(NOT TORCH_PYTHON_LIBRARY)
    message(STATUS "find_library failed, querying torch_python path via Python...")

    execute_process(
        COMMAND "${Python_EXECUTABLE}" -c
            "import torch; import os; print(os.path.join(os.path.dirname(torch.__file__), 'lib', 'libtorch_python.so'))"
        OUTPUT_VARIABLE TORCH_PYTHON_FALLBACK
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE TORCH_PYTHON_RESULT
        ERROR_QUIET
    )

    if(TORCH_PYTHON_RESULT EQUAL 0 AND EXISTS "${TORCH_PYTHON_FALLBACK}")
        set(TORCH_PYTHON_LIBRARY "${TORCH_PYTHON_FALLBACK}")
        message(STATUS "Found torch_python via Python query: ${TORCH_PYTHON_LIBRARY}")
    else()
        message(WARNING "Failed to locate torch_python library via Python fallback")
    endif()
endif()

# ============================================================================
# Verify and report results
# ============================================================================
if(TORCH_PYTHON_LIBRARY)
    # Verify that the file actually exists
    if(EXISTS "${TORCH_PYTHON_LIBRARY}")
        set(TORCH_PYTHON_FOUND TRUE)
        message(STATUS "Found torch_python library: ${TORCH_PYTHON_LIBRARY}")

        # Mark as advanced variable (hide from CMake GUI by default)
        mark_as_advanced(TORCH_PYTHON_LIBRARY)
    else()
        message(WARNING "torch_python library path exists in cache but file not found: ${TORCH_PYTHON_LIBRARY}")
        unset(TORCH_PYTHON_LIBRARY CACHE)
        set(TORCH_PYTHON_FOUND FALSE)
    endif()
else()
    set(TORCH_PYTHON_FOUND FALSE)
    message(FATAL_ERROR
        "Could not find torch_python library. "
        "This library is required for PyTorch Python bindings. "
        "Please ensure PyTorch is properly installed:\n"
        "  pip install torch>=2.13.0"
    )
endif()

# ============================================================================
# Create imported target (optional, for advanced usage)
# ============================================================================
if(TORCH_PYTHON_FOUND AND NOT TARGET torch_python)
    add_library(torch_python SHARED IMPORTED)
    set_target_properties(torch_python PROPERTIES
        IMPORTED_LOCATION "${TORCH_PYTHON_LIBRARY}"
    )
endif()
