# nunchux-attnbwd: convenience wrapper over uv + scikit-build-core.
# Every Python invocation runs with PYTHON_GIL=0: triton and cutlass-dsl re-enable
# the GIL on 3.14t otherwise.
export PYTHON_GIL := 0

NVCC ?= $(shell command -v nvcc 2>/dev/null || ls /usr/local/cuda/bin/nvcc 2>/dev/null)
NVCC_MINOR := $(shell $(NVCC) --version 2>/dev/null | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1\2/p')
TORCH_VARIANT ?= $(if $(filter 132,$(NVCC_MINOR)),cu132,cu130)
INSTALL_MODE ?= FAST
EXTRAS := --extra $(TORCH_VARIANT) --extra triton --extra fa4 --extra dev --extra build
GPU ?= 0
# PiSA tests need nunchux-omni's kernels, which are not a dependency here; run them
# from that repo's venv with this package on the path (make test-pisa).
OMNI_PY ?= $(HOME)/nunchux-omni/.venv/bin/python

.PHONY: setup setup-nocuda rebuild rebuild-nocuda pisa-cuda test test-cpu test-gpu test-pisa \
        test-pisa-cuda lint format dist dist-cpu check-wheel bench demo clean

setup:            ## venv + editable install with the CUDA extension (local archs)
	uv sync $(EXTRAS) --no-install-project
	CUDACXX=$(NVCC) NUNCHUX_INSTALL_MODE=$(INSTALL_MODE) uv pip install -e . --no-build-isolation --no-deps
	uv run pre-commit install || true

setup-nocuda:     ## venv + editable install WITHOUT the CUDA extension
	uv sync $(EXTRAS) --no-install-project
	NUNCHUX_ATTNBWD_CUDA=0 uv pip install -e . --no-build-isolation --no-deps

rebuild:          ## reinstall editable with the CUDA extension
	CUDACXX=$(NVCC) NUNCHUX_INSTALL_MODE=$(INSTALL_MODE) uv pip install -e . --no-build-isolation --no-deps --force-reinstall

rebuild-nocuda:   ## reinstall editable without the CUDA extension
	NUNCHUX_ATTNBWD_CUDA=0 uv pip install -e . --no-build-isolation --no-deps --force-reinstall

pisa-cuda:        ## build the tcgen05 PiSA backward library (sm_100 / sm_103; needs nvcc >= 12.9)
	NVCC=$(NVCC) scripts/build_pisa_cuda.sh

test:             ## all tests on GPU $(GPU)
	CUDA_VISIBLE_DEVICES=$(GPU) uv run --no-sync pytest

test-cpu:         ## CPU-only tests
	CUDA_VISIBLE_DEVICES= uv run --no-sync pytest -m "not gpu"

test-gpu:         ## GPU tests only; requires the extension to be present
	CUDA_VISIBLE_DEVICES=$(GPU) NUNCHUX_ATTNBWD_REQUIRE_EXT=1 uv run --no-sync pytest -m gpu

test-pisa:        ## PiSA backend tests from the nunchux-omni venv (OMNI_PY)
	CUDA_VISIBLE_DEVICES=$(GPU) PYTHONPATH=src $(OMNI_PY) -m pytest tests/attnbwd/backends/test_pisa.py

test-pisa-cuda:   ## tcgen05 PiSA backward tests from the nunchux-omni venv (adds the coupled engine tests)
	CUDA_VISIBLE_DEVICES=$(GPU) PYTHONPATH=src $(OMNI_PY) -m pytest \
	    tests/attnbwd/backends/test_pisa_cuda.py tests/attnbwd/backends/test_pisa_cuda_single.py \
	    tests/attnbwd/backends/test_pisa_cuda_fit.py

lint:
	uv run --no-sync ruff check .
	uv run --no-sync ruff format --check .
	uv run --no-sync clang-format --dry-run --Werror $$(git ls-files 'kernels/**/*.cu' 'kernels/**/*.cuh' 'kernels/**/*.h' 'src/**/*.cpp' 'src/**/*.h')

format:
	uv run --no-sync ruff check --fix .
	uv run --no-sync ruff format .
	uv run --no-sync clang-format -i $$(git ls-files 'kernels/**/*.cu' 'kernels/**/*.cuh' 'kernels/**/*.h' 'src/**/*.cpp' 'src/**/*.h')

dist:             ## wheel for ALL archs, SASS only
	rm -rf dist
	CUDACXX=$(NVCC) NUNCHUX_INSTALL_MODE=ALL NUNCHUX_BUILD_WHEELS=1 uv build --wheel --no-build-isolation
	uv run --no-sync python scripts/check_wheel.py dist/*.whl

dist-cpu:         ## pure-Python wheel
	rm -rf dist
	NUNCHUX_ATTNBWD_CUDA=0 uv build --wheel --no-build-isolation
	uv run --no-sync python scripts/check_wheel.py --allow-no-ext dist/*.whl

check-wheel:
	uv run --no-sync python scripts/check_wheel.py dist/*.whl

bench:
	CUDA_VISIBLE_DEVICES=$(GPU) uv run --no-sync python benchmarks/bench_backward.py

demo:
	CUDA_VISIBLE_DEVICES=$(GPU) uv run --no-sync python examples/demo_select.py

clean:
	rm -rf build dist .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
