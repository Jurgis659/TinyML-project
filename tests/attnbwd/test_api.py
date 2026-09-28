"""End-to-end API on a GPU: auto selection, every explicit backend at the floor, mixed
forward/backward pairs, the context manager and the environment override."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

from nunchux.attnbwd import (
    BackendSelectionError,
    attention,
    explain,
    get_cuda_sm,
    list_backends,
    use_backend,
)
from nunchux.attnbwd.backends.reference import reference_forward
from tests._helpers import bf16_reference, floor_check, grads_of
from tests._inputs import make_qkv
from tests.conftest import HAS_FA4, HAS_TRITON, requires_cuda

pytestmark = [pytest.mark.gpu, requires_cuda]


def _available(name: str, kind: str = "bwd") -> bool:
    return any(b.name == name and b.available for b in list_backends(kind))


def test_auto_picks_the_arch_kernel():
    q, k, v, _ = make_qkv(1, 1024, 2, 128, device="cuda")
    text = explain(q, k, v)
    sm = get_cuda_sm()
    expected = (
        "fa4"
        if (HAS_FA4 and sm is not None and sm >= 90)
        else ("triton" if HAS_TRITON else "sdpa")
    )
    assert f"-> {expected}" in text, text


@pytest.mark.parametrize("bwd", ["fa4", "triton", "sdpa", "reference"])
def test_every_backend_at_the_floor(bwd):
    if not _available(bwd):
        pytest.skip(f"{bwd} unavailable")
    q, k, v, dout = make_qkv(1, 1024, 2, 128, device="cuda")
    truth = grads_of(
        lambda a, b, c: reference_forward(a.float(), b.float(), c.float(), scale=128**-0.5)[0],
        q,
        k,
        v,
        dout,
    )
    floor = grads_of(lambda a, b, c: bf16_reference(a, b, c), q, k, v, dout)
    kernel = grads_of(
        lambda a, b, c: attention(a, b, c, backend="reference", bwd_backend=bwd), q, k, v, dout
    )
    floor_check(kernel, truth, floor)


def test_mixed_pair_and_context():
    if not (_available("sdpa") and _available("triton")):
        pytest.skip("needs sdpa and triton")
    q, k, v, dout = make_qkv(1, 1024, 2, 128, device="cuda")
    truth = grads_of(
        lambda a, b, c: reference_forward(a.float(), b.float(), c.float(), scale=128**-0.5)[0],
        q,
        k,
        v,
        dout,
    )
    floor = grads_of(lambda a, b, c: bf16_reference(a, b, c), q, k, v, dout)
    with use_backend(fwd="sdpa", bwd="triton"):
        kernel = grads_of(lambda a, b, c: attention(a, b, c), q, k, v, dout)
    floor_check(kernel, truth, floor)


def test_explicit_unsupported_raises():
    q, k, v, _ = make_qkv(1, 1024, 2, 64, device="cuda")  # head_dim 64: triton refuses
    if not _available("triton"):
        pytest.skip("triton unavailable")
    with pytest.raises(BackendSelectionError, match="head_dim 64"):
        attention(q, k, v, backend="reference", bwd_backend="triton")


def test_env_override_selects_backend():
    code = (
        "import torch, nunchux.attnbwd as a; "
        "q=torch.randn(1,256,2,128,device='cuda',dtype=torch.bfloat16);"
        "print([l for l in a.explain(q,q,q).splitlines() if l.startswith('->')][0])"
    )
    env = dict(os.environ, PYTHON_GIL="0", NUNCHUX_ATTNBWD_BACKEND="reference")
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True
    )
    assert out.stdout.strip().startswith("-> reference"), out.stdout


def test_list_backends_reports_availability():
    infos = {b.name: b for b in list_backends("bwd")}
    assert infos["reference"].available
    assert infos["cuda"].arches in (None, (90, 100, 103, 120))
    assert isinstance(infos["fa4"].available, bool)
    assert torch.cuda.is_available()
