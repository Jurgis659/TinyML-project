# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Small optimisation problems through the tcgen05 PiSA backward (``pisa_cuda``, two-pass and
single-pass): the problems of ``examples/regression_fit/run_pisa_cuda.py`` as assertions.

Direct minimisation of ``mean(f(out))`` over the attention operands for ``f(u) = u^2 + u``,
``sin(u)`` and ``cos(2u) + u^2 / 2`` must reach the known optimum; a pattern-matching problem
that only ``dq`` / ``dk`` can solve must make the same progress as the exact gradient; and the
attention regressor must fit ``y = 2x - 1``, ``y = x^2 + x``, ``y = sin(3x) + 0.5x`` and
``y = sin(2x) + cos(3x)``. In every case the loss curve has to stay on the curve obtained with
the fp32 autograd gradient of the same function."""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path

import pytest

from nunchux.attnbwd.backends import pisa_cuda
from tests.conftest import HAS_CUDA, requires_sm

_LIB_ERROR = pisa_cuda.library_error() if HAS_CUDA else "no CUDA device"
pytestmark = [
    pytest.mark.gpu,
    requires_sm(100, 110),
    pytest.mark.skipif(
        _LIB_ERROR is not None, reason=f"needs the tcgen05 PiSA library: {_LIB_ERROR}"
    ),
]
log = logging.getLogger("attnbwd.tests")
EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "regression_fit" / "run_pisa_cuda.py"


@pytest.fixture(scope="module")
def problems():
    """The example module (it puts its own directory on ``sys.path`` for ``common``)."""
    spec = importlib.util.spec_from_file_location("run_pisa_cuda_example", EXAMPLE)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _max_gap(a: list[float], b: list[float]) -> float:
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


VARIANTS = ["pisa_cuda", "pisa_cuda_single"]


def _kernel(problems, variant: str):
    backend, extras = problems.KERNELS[variant]
    return problems.kernel_attention(backend, **extras)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("name", ["x^2 + x", "sin", "cos + quadratic"])
def test_minimise_reaches_the_optimum(problems, name, variant):
    """Adam over ``(q, k, v)`` on ``mean(f(out))``: the known minimum, on the truth's path."""
    formula, f, optimum = problems.OBJECTIVES[name]
    truth = problems.minimise(problems.truth_attention, f)
    cuda = problems.minimise(_kernel(problems, variant), f)
    log.info(
        "minimise %s (%s): first %.5f, last %.5f (truth %.5f, optimum %.5f), max gap %.2e",
        formula,
        variant,
        cuda[0],
        cuda[-1],
        truth[-1],
        optimum,
        _max_gap(cuda, truth),
    )
    assert cuda[-1] < cuda[0], "the loss did not go down"
    assert abs(cuda[-1] - optimum) < 1e-3, f"last loss {cuda[-1]:.5f}, optimum {optimum:.5f}"
    assert _max_gap(cuda, truth) < 5e-3, f"left the truth's curve by {_max_gap(cuda, truth):.3e}"


@pytest.mark.parametrize("variant", VARIANTS)
def test_pattern_matching_moves_through_dq_and_dk(problems, variant):
    """``v`` fixed, only ``(q, k)`` trained: the loss falls by more than half and follows the
    exact-gradient run, so ``dq`` and ``dk`` are descent directions of the right size."""
    truth = problems.match_pattern(problems.truth_attention)
    cuda = problems.match_pattern(_kernel(problems, variant))
    gap = _max_gap(cuda, truth)
    log.info(
        "pattern (%s): first %.4f, last %.4f (truth %.4f), max gap to truth %.2e",
        variant,
        cuda[0],
        cuda[-1],
        truth[-1],
        gap,
    )
    assert cuda[-1] < 0.5 * cuda[0], f"loss {cuda[0]:.4f} -> {cuda[-1]:.4f}"
    assert gap < 0.01 * cuda[0], f"left the truth's curve by {gap:.3e}"


@pytest.mark.slow
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize(
    "task", ["line", "quadratic", "curve", "trig", "sin", "fourier1", "tanh0", "pwl1"]
)
def test_regressor_fits(problems, task, variant):
    """300 Adam steps of the attention regressor (PiSA at density 0.5, the gate re-selecting
    every step) on the named targets and on one seeded random target of each family (Fourier
    series, tanh network, piecewise-linear): held-out R^2 above 0.995 and a loss curve close
    to the exact-gradient run."""
    gate = problems.load_gate()
    truth = problems.fit(problems.truth_attention, task, gate)
    cuda = problems.fit(_kernel(problems, variant), task, gate)
    dist = problems.trajectory_distance(cuda["losses"], truth["losses"])
    r2 = [row["r2"] for row in cuda["eval"]]
    log.info(
        "fit %s (%s, %s): loss %.4f -> %.2e, held-out R^2 %s, max rel gap to truth %.2e",
        task,
        problems.ALL_TASKS[task],
        variant,
        cuda["losses"][0],
        cuda["losses"][-1],
        " / ".join(f"{x:.5f}" for x in r2),
        dist["max_rel"],
    )
    assert cuda["losses"][-1] < 5e-3 * cuda["losses"][0], "the fit did not converge"
    assert min(r2) > 0.995, f"held-out R^2 {r2}"
    assert dist["max_rel"] < 0.25, f"loss curve leaves the truth's by {dist['max_rel']:.3f}"
