"""PiSA backward on captured production tensors (Qwen-Image-2512 blocks 0, 20, 52, 58):
the Triton engine against the composite, both against the fp32 closed form at the bf16
floor, determinism, and ``p_byte`` on real keep sets and chunk statistics.

Fixtures
--------
``$NUNCHUX_PISA_FIXTURES/block{b}.safetensors`` for ``b`` in {0, 20, 52, 58}, written by
``~/nunchux-distill-lab/scripts/capture_pisa_fixtures.py`` from one training step with
exactly these keys (the package layout):

* ``q``, ``k``, ``v``, ``dout``, ``out`` ``[B, S, H, D]`` bf16 (``out`` is the FINAL PiSA
  output of the production forward);
* ``kept`` ``[B*H, Tq, NS]`` int32, the gate's keep set;
* ``kc``, ``vc`` ``[B, H, N, D]`` bf16, omni's chunk K-mean and V-SUM; ``h`` ``[B*H, D, D]``
  fp32;
* ``lse`` ``[B, H, S]`` fp32, the MERGED logsumexp in nats;
* the call's metadata as a JSON string in the safetensors header metadata under ``meta``
  (or a sibling ``block{b}.json``) with ``scale``, ``density``, ``order`` and ``S``.

Every test skips when the variable is unset, the file is missing or ``safetensors`` is
not installed (the ``fixtures`` extra; on 3.14t use the cp314t build nunchux-omni pins,
PyPI has only abi3 wheels). Block 0 is the near-hard-attention block where PiSA is
known to break: its engine parity is ``xfail(strict=False)`` and its reference ratios
are logged only. With the chunk statistics given, neither engine needs nunchux-omni,
so these run from the repo venv.
"""

from __future__ import annotations

import functools
import json
import logging
import math
import os
from pathlib import Path

import pytest
import torch

from nunchux.attnbwd.backends import _pisa_reference as ref
from nunchux.attnbwd.backends.pisa import PisaBackend
from nunchux.attnbwd.spec import AttnSpec
from tests._helpers import floor_check, maxabs, rel_l2
from tests.conftest import requires_fa4, requires_sm, requires_triton

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.fa4,
    pytest.mark.triton,
    requires_fa4,
    requires_triton,
    requires_sm(100, 110),
]
log = logging.getLogger("attnbwd.tests")
ENV = "NUNCHUX_PISA_FIXTURES"
BLOCKS = (0, 20, 52, 58)
LABELS = ("dq", "dk", "dv")
KEYS = frozenset({"q", "k", "v", "dout", "kept", "kc", "vc", "h", "out", "lse"})
BLOCK0 = pytest.mark.xfail(strict=False, reason="block 0: near-hard attention, PiSA breaks")


def _params(xfail: tuple[int, ...] = ()) -> list:
    """The block ids as parameters, the listed ones marked ``xfail(strict=False)``."""
    return [pytest.param(b, marks=[BLOCK0] if b in xfail else []) for b in BLOCKS]


def _path(block: int) -> Path:
    root = os.environ.get(ENV)
    if not root:
        pytest.skip(f"{ENV} is unset")
    path = Path(root) / f"block{block}.safetensors"
    if not path.is_file():
        pytest.skip(f"{path} is missing")
    return path


@functools.cache
def _load(block: int) -> tuple[dict[str, torch.Tensor], dict]:
    """``(tensors on cuda, meta)`` of one block, loaded once per session."""
    pytest.importorskip("safetensors")
    from safetensors import safe_open  # noqa: PLC0415

    path = _path(block)
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cuda") as f:
        for key in f.keys():  # safe_open is not a mapping
            tensors[key] = f.get_tensor(key)
        header = f.metadata() or {}
    missing = KEYS - tensors.keys()
    assert not missing, f"{path}: missing keys {sorted(missing)}"
    if "meta" in header:
        meta = json.loads(header["meta"])
    else:
        sibling = path.with_suffix(".json")
        if not sibling.is_file():
            pytest.skip(f"{path}: no 'meta' header entry and no {sibling.name}")
        meta = json.loads(sibling.read_text())
    assert {"scale", "density", "order", "S"} <= meta.keys(), meta
    assert tensors["q"].shape[1] == meta["S"], (tuple(tensors["q"].shape), meta["S"])
    log.info(
        "fixture block %d: q %s kept %s N=%d scale=%.5f density=%.2f order=%d",
        block,
        tuple(tensors["q"].shape),
        tuple(tensors["kept"].shape),
        tensors["kc"].shape[2],
        meta["scale"],
        meta["density"],
        meta["order"],
    )
    return tensors, meta


def _backward(block: int, engine: str, **kw) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The coupled backend's decoupled backward on the captured state."""
    t, meta = _load(block)
    spec = AttnSpec.from_tensors(
        t["q"],
        t["k"],
        t["v"],
        scale=float(meta["scale"]),
        extras={"kept": t["kept"], "order": int(meta["order"])},
    )
    return PisaBackend().backward(
        spec,
        t["q"],
        t["k"],
        t["v"],
        t["out"],
        t["dout"],
        t["lse"],
        kept=t["kept"],
        order=int(meta["order"]),
        chunk_stats=(t["kc"], t["vc"], t["h"]),
        engine=engine,
        **kw,
    )


def _reference(block: int, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    """``ref.pisa_backward`` in ``dtype`` one head at a time (bounds the ``[S, S]``
    temporaries), as fp32 ``(dq, dk, dv)``."""
    t, meta = _load(block)
    b, _s, heads, _d = t["q"].shape
    kept = t["kept"].view(b, heads, t["kept"].shape[1], t["kept"].shape[2])
    parts: dict[str, list[torch.Tensor]] = {lbl: [] for lbl in LABELS}
    with torch.no_grad():
        for h in range(heads):
            sl = slice(h, h + 1)
            args = tuple(t[n][:, :, sl].to(dtype) for n in ("q", "k", "v", "dout"))
            grads = ref.pisa_backward(
                *args,
                kept[:, h].contiguous(),
                float(meta["scale"]),
                int(meta["order"]),
                t["out"][:, :, sl].to(dtype),
                t["lse"][:, sl].contiguous(),
            )
            for lbl, g in zip(LABELS, grads, strict=True):
                parts[lbl].append(g.float())
    return tuple(torch.cat(parts[lbl], 2) for lbl in LABELS)


@pytest.mark.parametrize("block", _params(xfail=(0,)))
def test_triton_vs_composite(block, log_metrics):
    """Both engines on the captured state: rRMSE below 2e-2 per tensor (5e-2 for block 0)."""
    tri = _backward(block, "triton")
    fa4 = _backward(block, "fa4")
    tol = 5e-2 if block == 0 else 2e-2
    for lbl, a, b in zip(LABELS, tri, fa4, strict=True):
        m = log_metrics(f"block {block} triton vs composite {lbl}", a, b)
        assert math.isfinite(m["rrmse"]), lbl
        assert m["rrmse"] < tol, f"block {block} {lbl}: rrmse {m['rrmse']:.3e} (tol {tol})"


@pytest.mark.parametrize("engine", ["fa4", "triton"])
@pytest.mark.parametrize("block", _params(xfail=(52, 58)))
def test_vs_reference(block, engine, log_metrics):
    """Each engine against the fp32 closed form on the captured state, the bf16 closed form
    as the floor: ratios at most 3 (block 20 asserted; 52/58 xfail non-strict; block 0
    logged only)."""
    grads = tuple(g.float() for g in _backward(block, engine))
    truth = _reference(block, torch.float32)
    floor = _reference(block, torch.bfloat16)
    limits = (math.inf,) * 3 if block == 0 else (3.0, 3.0, 3.0)
    rows = floor_check(grads, truth, floor, limits=limits, labels=LABELS)
    for lbl, err, fl, ratio in rows:
        log_metrics(
            f"block {block} {engine} {lbl} kernel={err:.3e} floor={fl:.3e} ratio={ratio:.2f}",
            grads[LABELS.index(lbl)],
            truth[LABELS.index(lbl)],
        )


@pytest.mark.parametrize("block", _params())
def test_deterministic(block):
    """Triton: bit-identical run to run; composite: dk/dv bit-identical, dq within FA4's
    atomic accumulation order."""
    a, b = _backward(block, "triton"), _backward(block, "triton")
    for lbl, x, y in zip(LABELS, a, b, strict=True):
        assert torch.equal(x, y), f"block {block} triton {lbl} differs run to run"
    a, b = _backward(block, "fa4"), _backward(block, "fa4")
    assert rel_l2(a[0], b[0]) < 1e-3, f"block {block} composite dq: {rel_l2(a[0], b[0]):.3e}"
    assert torch.equal(a[1], b[1]), f"block {block} composite dk differs by {maxabs(a[1], b[1])}"
    assert torch.equal(a[2], b[2]), f"block {block} composite dv differs by {maxabs(a[2], b[2])}"


@pytest.mark.parametrize("block", _params())
def test_p_byte_dv(block, log_metrics):
    """``p_byte`` on the Triton engine touches ``dv`` alone: ``dq``/``dk`` bit-identical with
    it on and off, ``dv`` within 5e-2 (asserted for 20/52/58, logged for 0)."""
    off = _backward(block, "triton")
    with pytest.warns(UserWarning, match="rowmax"):
        on = _backward(block, "triton", p_byte=True)
    assert torch.equal(on[0], off[0]), "dq must not depend on p_byte"
    assert torch.equal(on[1], off[1]), "dk must not depend on p_byte"
    m = log_metrics(f"block {block} p_byte dv on vs off", on[2], off[2])
    if block != 0:
        assert m["rrmse"] < 5e-2, f"block {block}: dv rrmse {m['rrmse']:.3e}"
