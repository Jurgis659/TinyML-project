# nunchux-attnbwd

Attention backward-pass backends for training on Blackwell (sm100 B200, sm103 B300,
sm120 RTX PRO 6000 / RTX 5090) and Hopper (sm90). One call, any backend:

```python
from nunchux.attnbwd import attention, attention_backward, use_backend, explain

out = attention(q, k, v)                                   # auto: best backend for this GPU
out = attention(q, k, v, backend="fa4", bwd_backend="triton")   # pick forward and backward separately
with use_backend(bwd="triton"):
    out = attention(q, k, v)
dq, dk, dv = attention_backward(q, k, v, out, dout, lse, backend="fa4")
print(explain(q, k, v))                                    # which backend, and why the others were skipped
```

`NUNCHUX_ATTNBWD_BACKEND=<name>` overrides the default for a whole process. An explicit
choice never falls back silently; `auto` walks a per-architecture priority list
(`fa4 > triton > sdpa > reference` on sm90/100/103/120) and skips a backend only for a
declared reason, which `explain()` shows.

The training modes on top of the same backends:

```python
from nunchux.attnbwd import mxfp8_attention, pisa_attention

out = mxfp8_attention(q, k, v)                             # decoded MXFP8 operands, any backward
out = mxfp8_attention(q, k, v, p_byte=True, bwd_backend="triton")   # byte-estimated P in dV
out = pisa_attention(q, k, v, density=0.5, order=2)        # composite PiSA backward (needs nunchux-omni)
```

Backends: `fa4` (FlashAttention-4 cute DSL, dense and block-sparse), `triton` (the
MXFP8 core backward, deterministic), `sdpa` (torch), `reference` (fp32 closed form, any
device), `pisa` (composite piecewise-sparse), `cuda` (the in-repo extension; ships the
backward preprocess and MXFP8 decode kernels in v1).

## Install

```bash
make setup            # own uv venv, editable install with the CUDA extension for local GPUs
make setup-nocuda     # same without nvcc; Triton/FA4/SDPA/reference still work
make test-cpu && make test
make test-pisa        # PiSA tests, run from the nunchux-omni venv
make demo             # the selection matrix and every backend's distance to the reference
```

Python >= 3.14 (free-threaded build supported; the Makefile exports `PYTHON_GIL=0`
because triton and cutlass-dsl re-enable the GIL otherwise), torch >= 2.13 with CUDA 13,
nvcc 13 for the extension.

See `docs/design.md` for the design and `docs/backends.md` for the backend matrix.
