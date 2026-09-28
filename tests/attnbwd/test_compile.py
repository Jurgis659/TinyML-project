"""torch.library.opcheck on the Triton custom op and a torch.compile smoke through the API."""

from __future__ import annotations

import pytest
import torch

from nunchux.attnbwd import attention
from nunchux.attnbwd.backends.reference import reference_forward
from tests._helpers import rel_l2
from tests._inputs import make_qkv
from tests.conftest import requires_triton

pytestmark = [pytest.mark.gpu, pytest.mark.triton, requires_triton]


def test_opcheck_triton_bwd():
    from nunchux.attnbwd.backends.triton_bwd import triton_bwd
    from nunchux.attnbwd.utils import LOG2E

    q, k, v, dout = make_qkv(1, 256, 2, 128, device="cuda")
    out, lse = reference_forward(q, k, v, scale=128**-0.5)
    q_hat = (q.float() * (128**-0.5) * LOG2E).to(torch.bfloat16)
    torch.library.opcheck(
        triton_bwd,
        (q_hat, k, v, out, dout, lse, None, False, -0.35, "triton"),
        test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_dynamic"),
    )


def test_compile_smoke():
    q, k, v, dout = make_qkv(1, 512, 2, 128, device="cuda")

    def fn(a, b, c):
        return attention(a, b, c, backend="reference", bwd_backend="triton")

    eager = fn(q.clone().requires_grad_(True), k, v)
    compiled = torch.compile(fn, fullgraph=False)
    qc = q.clone().requires_grad_(True)
    out = compiled(qc, k, v)
    assert rel_l2(out, eager) < 1e-2
    (out * dout).sum().backward()
    assert qc.grad is not None and torch.isfinite(qc.grad).all()
