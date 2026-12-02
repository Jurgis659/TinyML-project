"""Unfused PyTorch oracle for our dense SageBwd reconstruction, intended for small test inputs."""

import math

import torch
from torch import Tensor


def _encode_tile(x: Tensor, rowwise: bool = False) -> Tensor:
    maximum = x.abs().amax(dim=-1, keepdim=True) if rowwise else x.abs().amax()
    scale = torch.where(maximum == 0, 1.0, maximum / 127.0)
    # Dense reference multiplies dequantized values. INT8 is still explicitly rounded and stored.
    return (x / scale).round().clamp(-127, 127).to(torch.int8).to(x.dtype) * scale


def _encode_rows(x: Tensor, tile: int) -> Tensor:
    return torch.cat([_encode_tile(block) for block in x.split(tile)], dim=0)


@torch.no_grad()
def sagebwd_reference_vjp(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    grad_out: Tensor,
    *,
    accumulation_dtype: torch.dtype = torch.float64,
    tile: int = 64,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return unrounded output and surrogate gradients in accumulation precision (BSHD)."""
    assert query.ndim == 4 and key.shape == value.shape and query.shape == grad_out.shape
    assert query.shape[0] == key.shape[0] and query.shape[2:] == key.shape[2:] and tile > 0
    b, nq, h, d = query.shape
    nk = key.shape[1]
    output, dq, dk, dv = (
        torch.empty_like(x, dtype=accumulation_dtype) for x in (query, query, key, value)
    )
    alpha = 1 / math.sqrt(d)
    for batch in range(b):
        for head in range(h):
            q, k, v, do = [
                x[batch, :, head].to(accumulation_dtype) for x in (query, key, value, grad_out)
            ]
            qr = _encode_rows(q, tile)
            kr = _encode_rows(k - k.mean(dim=0, keepdim=True), tile)
            vr = _encode_rows(v, tile)
            dor = _encode_rows(do, tile)
            probs = torch.softmax((qr @ kr.T) * alpha, dim=-1)
            forward_probs = torch.cat(
                [_encode_tile(p, rowwise=True) for p in probs.split(tile, dim=-1)], dim=-1
            )
            o = forward_probs @ vr
            output[batch, :, head] = o
            delta = (o.to(query.dtype).to(accumulation_dtype) * do).sum(dim=-1, keepdim=True)
            dp = (
                do.to(torch.float16).to(accumulation_dtype)
                @ v.to(torch.float16).to(accumulation_dtype).T
            )
            ds = (probs * (dp - delta)) * alpha
            quant_ds = torch.empty_like(ds)
            quant_p = torch.empty_like(probs)
            for row in range(0, nq, tile):
                for col in range(0, nk, tile):
                    ij = (slice(row, row + tile), slice(col, col + tile))
                    quant_ds[ij] = _encode_tile(ds[ij])
                    quant_p[ij] = _encode_tile(probs[ij])
            dq[batch, :, head] = quant_ds @ kr
            local_dk = quant_ds.T @ qr
            dk[batch, :, head] = local_dk - local_dk.mean(dim=0, keepdim=True)
            dv[batch, :, head] = quant_p.T @ dor
    return output, (dq, dk, dv)
