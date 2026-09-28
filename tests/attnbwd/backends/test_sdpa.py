"""SDPA backend (aten flash ops): decoupled forward and backward at the bf16 floor."""

from __future__ import annotations

import pytest
import torch

from nunchux.attnbwd import attention, attention_backward
from nunchux.attnbwd.backends.reference import reference_forward
from tests._helpers import bf16_reference, floor_check, grads_of, maxabs
from tests._inputs import make_qkv
from tests.conftest import requires_cuda

pytestmark = [pytest.mark.gpu, requires_cuda]


def _truth_and_floor(q, k, v, dout, causal):
    truth = grads_of(
        lambda a, b, c: reference_forward(
            a.float(), b.float(), c.float(), scale=q.shape[-1] ** -0.5, causal=causal
        )[0],
        q,
        k,
        v,
        dout,
    )
    floor = grads_of(lambda a, b, c: bf16_reference(a, b, c, causal=causal), q, k, v, dout)
    return truth, floor


@pytest.mark.parametrize("seq", [1024, 2091])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("gqa", [False, True])
def test_sdpa_pair(seq, causal, gqa):
    q, k, v, dout = make_qkv(1, seq, 4, 128, device="cuda", heads_kv=2 if gqa else None)
    truth, floor = _truth_and_floor(q, k, v, dout, causal)
    kernel = grads_of(
        lambda a, b, c: attention(a, b, c, backend="sdpa", causal=causal), q, k, v, dout
    )
    floor_check(kernel, truth, floor)


def test_sdpa_backward_from_reference_forward():
    q, k, v, dout = make_qkv(1, 1024, 2, 128, device="cuda")
    out, lse = reference_forward(q, k, v, scale=128**-0.5)
    dq, dk, dv = attention_backward(q, k, v, out, dout, lse, backend="sdpa")
    truth, floor = _truth_and_floor(q, k, v, dout, False)
    floor_check((out.float(), dq, dk, dv), truth, floor)


def test_lse_contract():
    from nunchux.attnbwd.registry import get_backend
    from nunchux.attnbwd.spec import AttnSpec

    q, k, v, _ = make_qkv(1, 512, 2, 64, device="cuda")
    spec = AttnSpec.from_tensors(q, k, v)
    _, lse = get_backend("sdpa", "fwd").forward(spec, q, k, v)
    _, lse_ref = reference_forward(q, k, v, scale=spec.effective_scale)
    assert lse.shape == (1, 2, 512) and lse.dtype == torch.float32
    assert maxabs(lse, lse_ref) < 1e-3
