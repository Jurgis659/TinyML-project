"""FA4 backend: dense and block-sparse backward against an fp32 masked reference, at the
bf16 noise floor. Sparse cases at seq lengths that are not multiples of 256 exercise the
padding workaround for the flash-attn 4.0.0b25 dk/dv bug."""

from __future__ import annotations

import math

import pytest
import torch

from nunchux.attnbwd import attention, attention_backward
from nunchux.attnbwd.backends.fa4 import KV_BLOCK, Q_BLOCK
from tests._helpers import floor_check, grads_of, maxabs
from tests._inputs import make_qkv
from tests.conftest import requires_fa4

pytestmark = [pytest.mark.gpu, pytest.mark.fa4, requires_fa4]


def band_blocks(nq: int, nkv: int, window: int) -> torch.Tensor:
    qpos = torch.arange(nq).view(-1, 1) * Q_BLOCK + Q_BLOCK // 2
    kpos = torch.arange(nkv).view(1, -1) * KV_BLOCK + KV_BLOCK // 2
    keep = (qpos - kpos).abs() <= window
    keep[:, 0] = True
    return keep


def random_blocks(B: int, H: int, nq: int, nkv: int, ns: int, seed: int = 11) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    scores = torch.rand(B, H, nq, nkv, generator=g)
    scores[0, 0, :, nkv - 2] = -1.0  # a KV block nobody attends in (b=0, h=0)
    keep = torch.zeros(B, H, nq, nkv, dtype=torch.bool)
    keep.scatter_(-1, scores.topk(ns, dim=-1).indices, True)
    return keep


def token_mask(keep: torch.Tensor, seq: int) -> torch.Tensor:
    tok = keep.repeat_interleave(Q_BLOCK, dim=2).repeat_interleave(KV_BLOCK, dim=3)
    return tok[:, :, :seq, :seq].contiguous()


def masked_attention(q, k, v, tok, dtype, scale_on_k: bool):
    """Manual attention with a token mask; fp32 truth or bf16 floor (scale on K)."""
    scale = 1.0 / math.sqrt(q.shape[-1])
    qh, kh, vh = (t.to(dtype).transpose(1, 2) for t in (q, k, v))
    s = qh @ (kh * scale).transpose(-1, -2) if scale_on_k else (qh * scale) @ kh.transpose(-1, -2)
    if tok is not None:
        s = s.masked_fill(~tok, float("-inf"))
    p = torch.softmax(s.float(), dim=-1)
    return (p.to(dtype) @ vh).transpose(1, 2)


def run_case(seq: int, keep: torch.Tensor | None, B: int = 1, H: int = 2, D: int = 128):
    q, k, v, dout = make_qkv(B, seq, H, D, device="cuda")
    tok = token_mask(keep, seq).cuda() if keep is not None else None
    truth = grads_of(
        lambda a, b, c: masked_attention(a, b, c, tok, torch.float32, False), q, k, v, dout
    )
    floor = grads_of(
        lambda a, b, c: masked_attention(a, b, c, tok, torch.bfloat16, True), q, k, v, dout
    )
    kw = {"block_mask": keep} if keep is not None else {}
    kernel = grads_of(lambda a, b, c: attention(a, b, c, backend="fa4", **kw), q, k, v, dout)
    return floor_check(kernel, truth, floor), kernel, truth, keep


@pytest.mark.parametrize("seq", [1024, 2091, 4224])
def test_dense(seq, log_metrics):
    rows, kernel, truth, _ = run_case(seq, None)
    for lbl, _err, _fl, ratio in rows:
        log_metrics(
            f"fa4 dense S={seq} {lbl} ratio={ratio:.2f}",
            kernel[["out", "dq", "dk", "dv"].index(lbl)],
            truth[["out", "dq", "dk", "dv"].index(lbl)],
        )


@pytest.mark.parametrize("seq", [1024, 2091, 4224])
@pytest.mark.parametrize("pattern", ["band", "random"])
def test_block_sparse(seq, pattern):
    B, H = 1, 2
    nq, nkv = math.ceil(seq / Q_BLOCK), math.ceil(seq / KV_BLOCK)
    if pattern == "band":
        keep = band_blocks(nq, nkv, 1024).view(1, 1, nq, nkv).expand(B, H, nq, nkv).contiguous()
    else:
        keep = random_blocks(B, H, nq, nkv, min(6, nkv))
    rows, kernel, truth, keep = run_case(seq, keep, B, H)
    assert all(r[3] <= 3.0 for r in rows[1:]), rows
    # zero-write gate: KV blocks no query tile attends must come back exactly zero
    dead = (~keep.any(dim=2)).nonzero()
    for b, h, j in dead.tolist():
        lo, hi = j * KV_BLOCK, min((j + 1) * KV_BLOCK, seq)
        assert float(kernel[2][b, lo:hi, h].abs().max()) == 0.0
        assert float(kernel[3][b, lo:hi, h].abs().max()) == 0.0


def test_lse_is_natural_log():
    from nunchux.attnbwd.backends.reference import reference_forward
    from nunchux.attnbwd.registry import get_backend
    from nunchux.attnbwd.spec import AttnSpec

    q, k, v, _ = make_qkv(1, 1024, 2, 128, device="cuda")
    spec = AttnSpec.from_tensors(q, k, v)
    _, lse = get_backend("fa4", "fwd").forward(spec, q, k, v)
    _, lse_ref = reference_forward(q, k, v, scale=spec.effective_scale)
    assert lse.shape == (1, 2, 1024) and lse.dtype == torch.float32
    assert maxabs(lse, lse_ref) < 1e-3


def test_backward_from_another_forward():
    """FA4's backward consumes an (out, lse) produced by the reference forward."""
    from nunchux.attnbwd.backends.reference import reference_forward

    q, k, v, dout = make_qkv(1, 1024, 2, 128, device="cuda")
    out, lse = reference_forward(q, k, v, scale=1 / math.sqrt(128))
    dq, dk, dv = attention_backward(q, k, v, out, dout, lse, backend="fa4")
    truth = grads_of(
        lambda a, b, c: masked_attention(a, b, c, None, torch.float32, False), q, k, v, dout
    )
    floor = grads_of(
        lambda a, b, c: masked_attention(a, b, c, None, torch.bfloat16, True), q, k, v, dout
    )
    floor_check((out.float(), dq, dk, dv), truth, floor)
