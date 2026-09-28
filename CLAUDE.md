# nunchux-attnbwd: agent and contributor guide

Attention backward-pass backends for training (`nunchux.attnbwd`). Sibling of
`nunchux-kernels`; shares the `nunchux` PEP 420 namespace and its house rules.

## Where things live

| Path | What |
| --- | --- |
| `src/nunchux/attnbwd/` | The Python package: `api.py` (public calls), `spec.py`, `registry.py`, `select.py` (backend selection and the `explain` matrix), `backends/` (one module per backend; `reference.py` is the oracle, `_pisa_reference.py` PiSA's fp64 oracle, `pisa.py` the coupled PiSA backend), `mxfp8.py` + `mxfp8_reference.py` (the MXFP8 training mode), `ops.py` + `_fakes.py` + `_ext.py` (the optional CUDA extension). |
| `src/nunchux/attnbwd/csrc/` | PyTorch bindings for the extension (`TORCH_LIBRARY_FRAGMENT(nunchux_attnbwd, ...)`). The only place torch headers are allowed. |
| `kernels/` | Torch-free CUDA kernel library (`libnunchux_attnbwd_kernels.a`). No PyTorch or Python headers. |
| `cmake/` | Arch selection (`CudaArchitecture.cmake`, FAST/ALL), compiler flags, torch discovery. |
| `tests/` | pytest, mirrors `src/` (`tests/attnbwd/...`). CPU tests run everywhere; GPU tests carry the `gpu` marker. |
| `benchmarks/`, `examples/`, `docs/` | Bench harness (SMOKE-grade on shared GPUs), the selection demo, design notes. |

## Environment

- Own `.venv`, managed by `uv`. `make setup` (with the CUDA extension for the local
  GPUs) or `make setup-nocuda`. Always run Python through `uv run` or the Makefile.
- `PYTHON_GIL=0` for every run: triton and cutlass-dsl re-enable the GIL on 3.14t.
  The Makefile exports it.
- `NUNCHUX_ATTNBWD_CUDA=auto|1|0` decides whether the extension is built;
  `NUNCHUX_INSTALL_MODE=FAST|ALL` which archs. The editable install does not rebuild
  on import: `make rebuild` after touching `.cu`/`.cpp`.
- PiSA needs nunchux-omni's kernels, which are not a dependency: `make test-pisa` runs
  those tests from `~/nunchux-omni/.venv` (`OMNI_PY=...` to point elsewhere).

## Rules

- No `src/nunchux/__init__.py`, ever (namespace shared with nunchux-kernels).
- Custom ops live in the `nunchux_attnbwd::` namespace, never `nunchux::`.
- Importing the package must not import flash_attn, triton or the extension; backends
  load lazily and report unavailability as a reason, not an exception.
- An explicit backend choice never falls back silently. `auto` is the only path that
  walks the priority list.
- Numeric tests follow the noise-floor rule: kernel error against the fp32 reference
  at most 2x (forward) / 3x (gradients) the error of a bf16 implementation of the same
  math. Report cosine and rRMSE alongside. Timing on shared GPUs is SMOKE-grade.
- Python: PEP 8, full type annotations (3.14 syntax), NumPy-style docstrings, ruff
  (99 columns). C++/CUDA: C++20, `.clang-format`, Doxygen comments, `nunchux::attnbwd`
  namespace, explicit error checks, device taken from the tensors.
- Commits: `type(scope): subject`. No AI attribution trailers anywhere (house rule).
- Copyright header on every substantive source file:
  `# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.` / `# Confidential and Proprietary.`

## Common commands

`make setup`, `make rebuild`, `make test`, `make test-cpu`, `make test-pisa`, `make lint`,
`make format`, `make dist`, `make demo`, `make bench`.
