# Regression-fit check of the backward backends

A tiny attention model (Fourier features of a scalar `x`, linear `q`/`k`/`v`
projections, one attention call over 1024 sample points, linear head) fitted to a line
(`y = 2x - 1`) and to a curve (`y = sin(3x) + 0.5x`). Attention is the only path from
`x` to `y`, so every parameter gradient passes through the backend under test. Points are
redrawn every step from a seeded generator; the fit is measured on a held-out set.

Shapes: B=2, S=1024, H=2, D=128, bf16 operands (plus S=777 for the unaligned gradient
check). Every run starts from the same saved initial parameters (`problem.pt`).

```bash
SP=/path/to/results
PYTHON_GIL=0 uv run --no-sync python -c "import sys; sys.path.insert(0, 'examples/regression_fit'); \
    from common import Config, save_problem; save_problem('$SP/problem.pt', Config())"
# dense backends (fa4, triton, sdpa, reference, cuda) and the MXFP8 mode
CUDA_VISIBLE_DEVICES=6 PYTHON_GIL=0 uv run --no-sync python examples/regression_fit/run_dense.py \
    --problem $SP/problem.pt --out $SP
# PiSA: the coupled backend (both engines) needs nunchux-omni's venv ...
CUDA_VISIBLE_DEVICES=7 PYTHON_GIL=0 PYTHONPATH=src ~/nunchux-omni/.venv/bin/python \
    examples/regression_fit/run_pisa.py --part omni --problem $SP/problem.pt --out $SP
# ... the standalone pisa_triton backward runs from the project venv
CUDA_VISIBLE_DEVICES=7 PYTHON_GIL=0 uv run --no-sync python examples/regression_fit/run_pisa.py \
    --part triton --problem $SP/problem.pt --out $SP
```

Each script writes a JSON report (`dense.json`, `pisa_omni.json`, `pisa_triton.json`)
and prints markdown tables.

## Results, 2026-09-30, B300 (sm103), torch 2.14 / triton 3.8 / flash-attn 4.0.0b25

Gradient checks compare each backend with the fp32 closed form on identical bf16
operands and upstream gradient, with a bf16 implementation of the same math as the noise
floor (house rule: at most 2x the floor's error for `out`, 3x for `dq`/`dk`/`dv`).

* Every (forward, backward) pair of {fa4, sdpa, reference} x {fa4, triton, sdpa,
  reference}, plus `auto` (resolves to fa4/fa4), passes at S=1024 and S=777. Max-abs
  floor ratios are 1.00 or below; rRMSE ratios are at most 2.4 (triton `dq`, which
  carries one extra bf16 rounding of the folded q).
* `cuda` refuses every call with its declared reason (backward not implemented yet).
* `triton`, `reference`, `fa4` with `deterministic=True` and all three PiSA paths are
  bit-identical run to run; default `fa4` and `sdpa` differ in `dq` by one ulp (atomics).
* MXFP8 mode with the FA4 and Triton core backwards passes against its own reference;
  `dv` is bit-identical between the two with exact P.
* PiSA at density 1.0 reproduces FA4 dense bit for bit in `out`/`dk`/`dv` (fa4 engine).
  At density 0.5 the kernels match the fp32 reference of the PiSA function with the
  same keep set (cos >= 0.999997); their distance to dense attention (`dk` cos 0.896 at
  order 2) is the approximation itself, identical for the fp32 truth and the kernels.

Training (600 Adam steps, lr 2e-3): every dense pair recovers the line at slope 2.006,
intercept -0.995, R^2 0.99994, and fits the curve at R^2 0.99989; loss curves stay within
2.7% (max relative gap) of the fp32 run. PiSA at density 0.5 fits the line at slope 2.025,
intercept -0.981, R^2 0.99965, with the loss curve up to 7.7x above the dense one mid-run.

Caveat: the MSE gradients here are small (`dout` max 3e-4), so max-abs errors of kernel
and floor are both one bf16 ulp and the max-abs floor ratio saturates at exactly 1.00.
The rRMSE and cosine columns carry the information. Timings are SMOKE grade.

## Small optimisation problems for `pisa_cuda`

`run_pisa_cuda.py` solves a set of small problems through the tcgen05 PiSA backward (its
two-pass and its single-pass variant) and through the Triton kernels and the fp32
autograd gradient of the same function, from the same start: direct minimisation of `mean(o^2 + o)`, `mean(sin o)` and
`mean(cos 2o + o^2/2)` over the attention operands (known optima -1/4, -1, -0.0202), a
pattern-matching problem that only `dq` / `dk` can solve, and fits of `2x - 1`,
`x^2 + x`, `sin(3x) + 0.5x`, `sin(2x) + cos(3x)`, `sin(x)` and eight targets whose
coefficients come from seeded generators (three Fourier series of five terms, a cubic, two
tanh networks of 16 units, two piecewise-linear functions) with the regressor above.

```bash
make pisa-cuda
CUDA_VISIBLE_DEVICES=0 PYTHON_GIL=0 PYTHONPATH=src ~/nunchux-omni/.venv/bin/python \
    examples/regression_fit/run_pisa_cuda.py
```

Result of 2026-12-01 on a B300, the same for both variants: the three minimisations end
at -0.24999, -0.99999 and -0.0202; the pattern problem goes from 2.013 to 0.655 (exact
gradient: 0.654). After 300 steps the five named fits reach held-out R^2 of 0.999 or
better and the random targets 0.996 to 0.9994, in every case the R^2 of the
exact-gradient run to four decimals (the lowest, a tanh network: 0.99615 against
0.99614), with loss curves within 10% of that run; after 600 steps every fit is at 0.998
or better and the curves stay within 17% (the Triton kernels: the same).
`tests/attnbwd/backends/test_pisa_cuda_fit.py` asserts the minimisations and, for the
four original targets, `sin(x)` and one target of each random family, the fits, for both
variants.
