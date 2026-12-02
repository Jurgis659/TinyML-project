"""Proposal baselines on non-causal, unpadded BSHD inputs with head dimension 128."""

import math

import torch

from nunchux.attnbwd.backends import _pisa_reference as ref
from nunchux.attnbwd.backends.fa4 import KV_BLOCK, Q_BLOCK, FA4Backend, pad_rows
from nunchux.attnbwd.backends.pisa import PisaBackend, kept_to_block_mask
from nunchux.attnbwd.backends.pisa_gate_torch import gate_kept
from nunchux.attnbwd.spec import AttnSpec

METHODS = ("fa2", "sparse-fa4", "pisa-fa4")


def select_kept(q, k, v, density=0.25):
    return gate_kept(q, k, v, q.shape[-1] ** -0.5, density)


def _merge_virtual_chunks(q, k, v, exact, exact_lse, block_mask, scale):
    batch, seq, heads, width = q.shape
    query = q.transpose(1, 2).float()
    key_mean, value_mean, covariance, lengths = ref.chunk_stats(k.float(), v.float())
    rows = torch.arange(seq, device=q.device)
    virtual_logits = (query @ key_mean.transpose(-1, -2)) * scale + lengths.float().log()
    virtual_logits = virtual_logits.masked_fill(block_mask[:, :, rows // Q_BLOCK, :], -torch.inf)
    merged_lse = torch.logaddexp(exact_lse.float(), virtual_logits.logsumexp(-1))
    exact_mass = (exact_lse - merged_lse).exp().unsqueeze(-1)
    virtual_mass = (virtual_logits - merged_lse.unsqueeze(-1)).exp()
    output = exact_mass * exact.transpose(1, 2).float() + virtual_mass @ value_mean
    output += (scale / seq) * virtual_mass.sum(-1, keepdim=True) * (query @ covariance)
    # The team's FA4 composite backward receives sums of V, and its aggregate
    # covariance in BHDD layout. It divides the sums by the real chunk lengths.
    stats = (
        key_mean,
        value_mean * lengths.view(1, 1, -1, 1),
        covariance.reshape(batch * heads, width, width),
    )
    return output.transpose(1, 2).to(q.dtype).contiguous(), merged_lse, stats


class _SparseOrPiecewise(torch.autograd.Function):
    @staticmethod
    def forward(ctx, method, q, k, v, kept):
        batch, seq, heads, _ = q.shape
        spec = AttnSpec.from_tensors(q, k, v, sparse=True)
        mask = kept_to_block_mask(kept, batch, heads, math.ceil(seq / KV_BLOCK))
        # b25 sparse dK/dV requires padded Q tiles. K/V retain the real key
        # length so the last partial chunk never gets extra softmax mass.
        padded_q = pad_rows(q, math.ceil(seq / Q_BLOCK) * Q_BLOCK)
        exact, exact_lse = FA4Backend().forward(spec, padded_q, k, v, block_mask=mask)
        output, lse = exact[:, :seq].contiguous(), exact_lse[..., :seq].contiguous()
        stats = ()
        if method == "pisa-fa4":
            output, lse, stats = _merge_virtual_chunks(
                q, k, v, output, lse, mask, spec.effective_scale
            )
        ctx.method, ctx.spec = method, spec
        ctx.save_for_backward(q, k, v, output, lse, kept, *stats)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        q, k, v, output, lse, kept, *stats = ctx.saved_tensors
        if ctx.method == "pisa-fa4":
            gradients = PisaBackend().backward(
                ctx.spec,
                q,
                k,
                v,
                output,
                grad_output,
                lse,
                kept=kept,
                order=2,
                chunk_stats=tuple(stats),
                engine="fa4",
            )
        else:
            mask = kept_to_block_mask(
                kept, q.shape[0], q.shape[2], math.ceil(q.shape[1] / KV_BLOCK)
            )
            gradients = FA4Backend().backward(
                ctx.spec, q, k, v, output, grad_output, lse, block_mask=mask
            )
        return None, *gradients, None


def baseline_attention(method, q, k, v, *, density=0.25, kept=None):
    assert method in METHODS and q.shape == k.shape == v.shape
    assert q.ndim == 4 and q.shape[-1] == 128 and q.shape[1] > 0
    assert (
        q.device == k.device == v.device
        and q.is_cuda
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
    )
    q, k, v = (x.contiguous() for x in (q, k, v))
    if method == "fa2":
        assert kept is None, "Dense FA2 does not accept a sparse gate"
        # PyTorch 2.14.0 CUDA vendors Dao's FA 2.8.4 at commit 14c377950.
        # Calling its specific ATen op bypasses the SDPA dispatcher entirely.
        output = torch.ops.aten._scaled_dot_product_flash_attention.default(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), 0.0, False, False
        )[0]
        return output.transpose(1, 2)
    if kept is None:
        kept = select_kept(q, k, v, density)
    return _SparseOrPiecewise.apply(method, q, k, v, kept)


def baseline_reference(method, q, k, v, *, density=0.25, kept=None):
    assert method in METHODS and q.shape == k.shape == v.shape and q.ndim == 4
    scale = q.shape[-1] ** -0.5
    if method == "fa2":
        return ref.dense_forward(q, k, v, scale)[0]
    if kept is None:
        kept = select_kept(q, k, v, density)
    if method == "sparse-fa4":
        mask = ref.kept_token_mask(kept, q.shape[1], q.shape[2])
        return ref.masked_forward(q, k, v, scale, token_mask=mask)[0]
    return ref.pisa_forward(q, k, v, kept, scale, order=2)[0]
