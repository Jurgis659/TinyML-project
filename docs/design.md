# Design: `nunchux.attnbwd`

Attention backward-pass backends for training, with the backend chosen per call and,
by default, per GPU architecture. This note explains the contract every backend
implements, how selection works, how the MXFP8 and PiSA training modes sit on top, how
the optional CUDA extension is built, and how to extend any of it.

## 1. Scope

Training needs backward passes for attention kernels the inference stack ships
forward-only (MXFP8 attention, PiSA piecewise-sparse attention, FA4 block-sparse). This
package collects the verified pieces behind one API:

| Piece | Backend | Status in v1 |
| --- | --- | --- |
| FlashAttention-4 dense and block-sparse forward + backward | `fa4` | production kernels, 256-row padding workaround for the flash-attn 4.0.0b25 sparse dk/dv bug |
| MXFP8 core backward (Triton, deterministic, byte-estimated P for dV optional) | `triton` | verified against autograd and FA4 |
| torch flash SDPA forward + decoupled backward | `sdpa` | any CUDA arch |
| fp32 closed form, any device | `reference` | the oracle |
| PiSA composite training backward | `pisa` | coupled; needs nunchux-omni's kernels |
| In-repo CUDA extension | `cuda` | scaffold + two real kernels (backward preprocess `rowsum(dO*O)`, MXFP8 decode); the full CUDA attention backward is a later milestone and this backend is never auto-selected |

## 2. The contract

Every backend speaks the same tensor contract, so forward and backward can be paired
freely:

* inputs `q [B, S, H, D]`, `k`, `v [B, S_kv, H_kv, D]` (NHD layout), bf16 or fp16
  (fp32/fp64 where a backend allows; the reference does);
* a forward returns `(out [B, S, H, D], lse [B, H, S])` with `lse` in fp32 and in
  natural-log units, `log sum_j exp(scale * q_i . k_j)`;
* a backward receives `(q, k, v, out, dout, lse)` and returns `(dq, dk, dv)` in the
  input dtype;
* the softmax scale defaults to `1/sqrt(D)`; `causal` is bottom-right aligned.

`attention()` is one `torch.autograd.Function` that saves `(q, k, v, out, lse)` and
resolves the backward backend when the backward runs. Because FA4, the aten flash SDPA
kernels and the reference all emit `lse` in nats, a reference forward can be paired
with the FA4 backward, or an FA4 forward with the Triton backward, without conversion
(the Triton kernel converts to base 2 internally).

Backends whose forward and backward cannot be separated derive from `CoupledBackend`
and supply their own autograd Function (`pisa`: the keep set picked in the forward is
hidden state). `attention(backend="pisa", bwd_backend=...)` is an error rather than a
silent override.

## 3. Modules

```
src/nunchux/attnbwd/
  api.py          attention, attention_backward, use_backend, set_default_backend,
                  list_backends, explain
  spec.py         AttnSpec: the shape/dtype/device/mode of one call (no tensors; sm injectable)
  registry.py     name -> lazy constructor for "fwd" and "bwd"; entry-point plugins
  select.py       PRIORITY tables per architecture, resolve(), the rendered matrix
  backends/
    base.py       Capabilities, Backend.not_supported_reasons, Forward/Backward/CoupledBackend
    reference.py  fp32 closed form (fp64 for fp64 inputs), causal, GQA
    fa4.py        flash_attn.cute dense + block-sparse, padding workaround
    sdpa.py       aten._scaled_dot_product_flash_attention(+_backward)
    triton_kernels.py / triton_bwd.py   the MXFP8 core backward as a custom op
    cuda.py       the extension-backed backend (registered, never auto-selected in v1)
    pisa.py       PiSA coupled backend; _pisa_reference.py its fp64 oracle
  mxfp8.py        the MXFP8 training mode; mxfp8_reference.py the fake-quant reference
  ops.py, _fakes.py, _ext.py   the optional extension: ops, fake kernels, the loader
```

`import nunchux.attnbwd` imports none of flash_attn, triton or the extension's
dependencies; every backend module is imported the first time its name is resolved.

## 4. Selection

### Capabilities and reasons

A backend declares what it supports as data (`Capabilities`: architectures, head
dims, dtypes, required modules, whether it needs the extension, causal, sparse,
deterministic, GQA, square only, sequence multiple, coupled, understood extras). The
generic `not_supported_reasons(spec)` turns those into a list of every reason the
backend cannot serve the call; subclasses append kernel-specific ones (FA4 refuses
sparse and deterministic on SM 12.x). `unavailable_reason()` probes required modules
with `find_spec` (never importing them) and the extension flag.

### Priority per architecture

```python
PRIORITY["bwd"] = {
    100: ("fa4", "triton", "sdpa", "reference"),   # B200
    103: ("fa4", "triton", "sdpa", "reference"),   # B300
    120: ("fa4", "triton", "sdpa", "reference"),   # RTX PRO 6000 / 5090 (FA4 refuses sparse there)
    90:  ("fa4", "triton", "sdpa", "reference"),   # Hopper
    "cuda": ("sdpa", "triton", "reference"),       # any other CUDA device
    "cpu": ("reference",),
}
```

Lookup order: exact SM, then the SM family (`103 -> 100`), then `"cuda"`, then
`"cpu"`. `auto` takes the first candidate that is installed and reports no reason
against the spec. `cuda` and `pisa` are registered but absent from the tables, so they
are only reachable by name.

### Resolution order for a name

argument > `use_backend()` (innermost) > `set_default_backend()` >
`NUNCHUX_ATTNBWD_BACKEND` / `NUNCHUX_ATTNBWD_FWD_BACKEND` > `"auto"`.

An explicit name never falls back. If it is unavailable or unsupported the call raises
`BackendSelectionError` whose message is the full matrix, the same text `explain()`
prints:

```
bwd backends for sm103 B=1 S=2091x2091 H=2 D=128 torch.bfloat16
-> fa4        ok
   triton     ok
   sdpa       ok
   reference  ok
   cuda       unsupported: full CUDA attention backward not built yet ...
   pisa       ok
```

`explain(q, k, v, sm=120)` renders the matrix for another architecture from anywhere,
which is how the selection tests run on the CPU.

## 5. The MXFP8 training mode

MXFP8 is a mode, not a backend. `mxfp8_attention()`:

1. `prepare`: Hadamard-64 rotation of q and k, the softmax scale times `log2(e)`
   folded into q, fake quantisation to e4m3 with ue8m0 block scales (per 32 along D for
   q and k, along S for v), and decoding back to bf16 values (every decoded value is
   exactly representable);
2. runs the forward on the decoded operands with a base-2 softmax (exact P, MX-quantised
   P, or the byte-estimated P the production kernel uses), saving `out`, `lse` and the
   row maxima;
3. in the backward, resolves any backward backend with the `folded` extra (so the
   kernel applies `1/log2(e)` instead of the scale) on the decoded operands, then maps
   the core gradients back through the fold, the quantisation (straight-through) and
   the rotation.

The backward treats the softmax as a regular softmax: the Jacobian is evaluated at the
exact P, never at the byte map's derivative. The one optional deviation is `p_byte=True`
for the Triton backend, which recomputes the byte-estimated P for the `dV = P^T dO`
product only, mirroring the forward's arithmetic. FA4 and Triton serve bf16 and MXFP8
without special cases because both consume "q already carries scale * log2(e)".

## 6. PiSA

`pisa` is a `CoupledBackend`. Forward: nunchux-omni's gate picks the kept KV chunks per
256-row query tile, FA4's block-sparse kernel computes the exact half, and omni's
compensation kernel merges the virtual tokens (chunk means, order-2 Taylor term) into
`out` and a merged `lse`. Backward: FA4's block-sparse backward on the kept blocks, fed
the final `out` and the merged `lse`, plus the compensation and chunk-statistic
gradients in eager fp32. The keep set is a stop-gradient. The pieces are exposed under
the contract too: `PisaBackend.forward` returns `(out, lse)` and
`attention_backward(..., backend="pisa", kept=..., order=...)` serves a decoupled call.

## 7. The CUDA extension

Two layers, as in nunchux-kernels:

* `kernels/`: a torch-free static library (`libnunchux_attnbwd_kernels.a`). `common.h`
  has the error check and the cached `currentDeviceArch()`; `arch.cuh` the
  `Config<ARCH>` table (900/1000/1030/1200) and host dispatch; one directory per kernel.
* `src/nunchux/attnbwd/csrc/`: the only place torch headers are allowed.
  `bindings.cpp` registers `TORCH_LIBRARY_FRAGMENT(nunchux_attnbwd, m)` with
  `bwd_preprocess(Tensor o, Tensor dout) -> Tensor` and
  `mxfp8_decode(Tensor codes, Tensor scales, int out_dtype) -> Tensor`, a CUDA impl for
  each, and a `PYBIND11_MODULE(_C)` with `cuda_sm()`, `build_info()` and
  `compiled_archs()`, declared free-threading safe.

The namespace is `nunchux_attnbwd::`, never `nunchux::`: a duplicate schema aborts every
import when both wheels are installed.

Build knobs: `NUNCHUX_ATTNBWD_CUDA=auto|1|0` (auto builds when nvcc is found and
otherwise installs pure Python; `1` fails without nvcc), `NUNCHUX_INSTALL_MODE=FAST|ALL`
(FAST = the archs `nvidia-smi` reports; ALL = 90, 100, 103, 120), `NUNCHUX_BUILD_WHEELS=1`
(SASS only, `-real`), `NUNCHUX_ATTNBWD_ARCH_SPECIFIC=1` (`90a;100a;103a;120a` for future
tcgen05 kernels; `sm_100a` cubins do not run on `sm_103`, so 103 is always its own
target). `_ext.py` loads `_C` if present, registers the fake kernels so `torch.compile`
traces both ops, warns on a torch version mismatch and honours
`NUNCHUX_ATTNBWD_REQUIRE_EXT=1` (fail instead of falling back to pure Python).
`HAS_CUDA_EXT` and `EXT_ERROR` tell the caller what happened. The editable install does
not rebuild on import (`make rebuild` after touching C++/CUDA).

The Triton backend uses `ops.bwd_preprocess` for `D = rowsum(dO * O)` when the extension
is present and its own Triton kernel otherwise (`preprocess="auto"|"triton"|"cuda"`).

## 8. Testing

* Tests mirror `src/` under `tests/attnbwd/`. CPU tests run everywhere; GPU tests carry
  the `gpu` marker plus `fa4` / `triton` / `cuda_ext` / `pisa`, and skip with a reason
  when the dependency is absent.
* Numerics follow the noise-floor rule from the FlashAttention tests: the kernel's
  max-abs error against the fp32 reference of the *same function* must be at most 2x
  (forward) / 3x (gradients) the error of a genuinely bf16 implementation of that
  function. Cosine and rRMSE are logged alongside.
* Selection logic is tested on the CPU with a fake registry and an injected `sm`.
* Custom ops are checked with `torch.library.opcheck` and a `torch.compile` smoke.
* PiSA tests need nunchux-omni's kernels, which are not a dependency of this package:
  `make test-pisa` runs them from that repo's venv with this package on the path.

## 9. Extending

**A backend in Python.** Subclass `ForwardBackend` and/or `BackwardBackend`, declare
`capabilities`, implement `forward` / `backward` under the contract, and register a
lazy constructor: `register_backend("mine", lambda: MyBackend(), kinds=("bwd",))`. Put
it in a priority table if `auto` should reach it. A third-party package can register
through the entry-point group `nunchux.attnbwd.backends` (each entry point resolves to a
callable that registers its backends). Add a test at the noise floor.

**A CUDA kernel.** Add `kernels/src/<name>/<name>.cu` and its header under
`kernels/include/nunchux_attnbwd/`, list it in `kernels/CMakeLists.txt`, register the
schema and CUDA impl in `csrc/bindings.cpp`, add the fake in `_fakes.py`, a typed
wrapper in `ops.py`, and a test in `tests/attnbwd/test_cuda_ext.py` (values, `opcheck`,
`torch.compile`). `make rebuild`.

## 10. Known limits

* flash-attn 4.0.0b25: the SM100 block-sparse backward corrupts dk/dv unless
  `seq_q % 256 == 0`; `fa4` pads q, out, dout and lse to a multiple of 256 and slices dq.
* FA4 refuses block sparsity and deterministic mode on SM 12.x (its own asserts).
* The Triton backend is head_dim 128, square, non-causal, no GQA in v1; causal and GQA
  route to `fa4`, `sdpa` or `reference`.
* `reference` materialises the S x S score matrix; use it as an oracle, not for
  training.
* On Python 3.14t importing triton or cutlass-dsl re-enables the GIL unless
  `PYTHON_GIL=0` is set; the Makefile exports it.
* `torch-c-dlpack-ext` (a flash-attn-4 dependency) ships no cp314t wheel; `[tool.uv]
  extra-build-dependencies` supplies torch to its sdist build.
