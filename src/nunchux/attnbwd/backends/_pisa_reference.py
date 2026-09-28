# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Pure-PyTorch reference for PiSA piecewise-sparse attention: forward and backward.

Intended as a CPU gradient oracle for the production Triton kernels. No CUDA-specific
path. The GPU harness depends on these numerics: do not change them without
re-verifying the kernels.

Layout and constants
--------------------
* q, k, v, dO, O, dq, dk, dv are all NHD: ``[B, S, H, D]``. Queries and keys share the
  sequence length S (square attention, T = S). Heads are independent.
* KV is cut into chunks of ``chunk`` (default 128) tokens: ``N = ceil(S / chunk)``. The
  last chunk may be partial with real length ``S - (N-1)*chunk``. Chunk statistics are
  taken over real rows only; padding tokens never enter any softmax.
* Queries are grouped into tiles of ``tile`` (default 256) rows: ``Tq = ceil(S / tile)``;
  query i belongs to tile ``i // tile``.
* ``kept`` is an integer tensor ``[B*H, Tq, NS]`` (row index ``b*H + h``) listing, per
  query tile, the chunk ids attended exactly. Every other chunk is compensated through
  one virtual token (logit ``scale * q.kc_j + log L_j``, value ``vbar_j``). Entries
  outside ``[0, N)`` are ignored (allows padding with -1 or N); duplicates are harmless.
* ``kept`` is a constant (stop-gradient): selection receives no gradient.
* order 1: plain augmented softmax. order 2: adds the Taylor correction
  ``(scale / S) * gamma_i * (q_i @ h)`` with ``gamma_i = sum_j Ptilde_ij`` and
  ``h = sum_t (k_t - kc_chunk(t)) v_t^T``.
* Compute happens in the input dtype, except the softmax (logits, LSE, probabilities),
  which is done in fp32 when the input is bf16/fp16. LSE is returned in that softmax
  dtype.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

CHUNK = 128
"""Default KV chunk length (tokens per compensated virtual token)."""

TILE = 256
"""Default query tile length (rows sharing one keep set)."""

_LOW_PRECISION = (torch.bfloat16, torch.float16)


def _softmax_dtype(dt: torch.dtype) -> torch.dtype:
    """fp32 for bf16/fp16 inputs, else the input dtype."""
    return torch.float32 if dt in _LOW_PRECISION else dt


def chunk_lens(S: int, chunk: int = CHUNK, device: torch.device | None = None) -> Tensor:
    """Real row count of each of the ``ceil(S/chunk)`` chunks.

    Parameters
    ----------
    S : int
        Sequence length.
    chunk : int, default CHUNK
        Chunk length.
    device : torch.device or None
        Device of the result.

    Returns
    -------
    Tensor
        int64 ``[N]``; every entry is ``chunk`` except the last, which is
        ``S - (N-1)*chunk``.
    """
    N = math.ceil(S / chunk)
    lens = torch.full((N,), chunk, dtype=torch.int64, device=device)
    lens[-1] = S - (N - 1) * chunk
    return lens


def _to_chunks(x_bhsd: Tensor, chunk: int) -> Tensor:
    """``[B,H,S,D] -> [B,H,N,chunk,D]`` zero-padded along S."""
    B, H, S, D = x_bhsd.shape
    N = math.ceil(S / chunk)
    return torch.nn.functional.pad(x_bhsd, (0, 0, 0, N * chunk - S)).reshape(B, H, N, chunk, D)


def chunk_stats(k: Tensor, v: Tensor, chunk: int = CHUNK) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Per-chunk statistics over real rows only.

    Parameters
    ----------
    k, v : Tensor
        ``[B, S, H, D]``.
    chunk : int, default CHUNK
        Chunk length.

    Returns
    -------
    kc : Tensor
        ``[B, H, N, D]`` mean of k over the chunk's real rows.
    vbar : Tensor
        ``[B, H, N, D]`` mean of v over the chunk's real rows (``vc_j / L_j``).
    h : Tensor
        ``[B, H, D, D]``, ``sum_j sum_{t in j} (k_t - kc_j) v_t^T``.
    lens : Tensor
        ``[N]`` int64 real chunk lengths.
    """
    B, S, H, D = k.shape
    kp = _to_chunks(k.transpose(1, 2), chunk)
    vp = _to_chunks(v.transpose(1, 2), chunk)
    lens = chunk_lens(S, chunk, k.device)
    inv_len = (1.0 / lens.to(k.dtype))[:, None]
    kc = kp.sum(3) * inv_len
    vbar = vp.sum(3) * inv_len
    # padded rows have v = 0 so (k_pad - kc) contributes nothing to h
    h = torch.einsum("bhnld,bhnle->bhde", kp - kc[:, :, :, None, :], vp)
    return kc, vbar, h, lens


def kept_to_skipped(kept: Tensor, S: int, H: int, chunk: int = CHUNK, tile: int = TILE) -> Tensor:
    """Expand the per-tile keep set to a per-query skip mask.

    Parameters
    ----------
    kept : Tensor
        int ``[B*H, Tq, NS]`` chunk ids attended exactly, row ``b*H + h``.
    S : int
        Sequence length.
    H : int
        Number of heads.
    chunk, tile : int
        Chunk and query-tile lengths.

    Returns
    -------
    Tensor
        bool ``[B, H, S, N]``, True where chunk j is compensated for query i.

    Raises
    ------
    ValueError
        If ``kept`` does not have ``ceil(S / tile)`` tiles.
    """
    BH, Tq, NS = kept.shape
    B = BH // H
    N = math.ceil(S / chunk)
    if Tq != math.ceil(S / tile):
        raise ValueError(f"kept has {Tq} tiles but S={S}, tile={tile} needs {math.ceil(S / tile)}")
    idx = kept.long()
    valid = (idx >= 0) & (idx < N)
    onehot = torch.nn.functional.one_hot(idx.clamp(0, N - 1), N).bool() & valid[..., None]
    kept_blk = onehot.any(2).view(B, H, Tq, N)  # onehot is [BH,Tq,NS,N]
    qtile = torch.arange(S, device=kept.device) // tile
    return ~kept_blk[:, :, qtile, :]


def kept_token_mask(kept: Tensor, S: int, H: int, chunk: int = CHUNK, tile: int = TILE) -> Tensor:
    """Per-token attend mask from the per-tile keep set.

    Parameters
    ----------
    kept : Tensor
        int ``[B*H, Tq, NS]`` chunk ids attended exactly, row ``b*H + h``.
    S : int
        Sequence length.
    H : int
        Number of heads.
    chunk, tile : int
        Chunk and query-tile lengths.

    Returns
    -------
    Tensor
        bool ``[B, H, S, S]``, True where key token t is attended exactly by query i.
    """
    skipped = kept_to_skipped(kept, S, H, chunk, tile)
    return (~skipped).repeat_interleave(chunk, dim=-1)[..., :S]


def _masks(kept: Tensor, S: int, H: int, chunk: int, tile: int) -> tuple[Tensor, Tensor]:
    """``(skipped [B,H,S,N], kept_tok [B,H,S,S])`` from the keep set."""
    skipped = kept_to_skipped(kept, S, H, chunk, tile)
    kept_tok = (~skipped).repeat_interleave(chunk, dim=-1)[..., :S]
    return skipped, kept_tok


def pisa_forward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    kept: Tensor,
    scale: float,
    order: int = 2,
    chunk: int = CHUNK,
    tile: int = TILE,
) -> tuple[Tensor, Tensor]:
    """Differentiable PiSA forward.

    Parameters
    ----------
    q, k, v : Tensor
        ``[B, S, H, D]``.
    kept : Tensor
        int ``[B*H, Tq, NS]`` (constant, no gradient).
    scale : float
        Softmax scale.
    order : int, default 2
        1 for the augmented softmax alone, 2 to add the Taylor correction.
    chunk, tile : int
        Chunk and query-tile lengths.

    Returns
    -------
    O : Tensor
        ``[B, S, H, D]`` in the input dtype.
    LSE : Tensor
        ``[B, H, S]`` natural-log logsumexp over the augmented (exact tokens +
        virtual tokens) softmax, in the softmax dtype.
    """
    B, S, H, D = q.shape
    dt, sdt = q.dtype, _softmax_dtype(q.dtype)
    qb, kb, vb = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    kc, vbar, h, lens = chunk_stats(k, v, chunk)
    skipped, kept_tok = _masks(kept, S, H, chunk, tile)

    s_real = (torch.einsum("bhid,bhjd->bhij", qb, kb) * scale).to(sdt)
    s_real = s_real.masked_fill(~kept_tok, float("-inf"))
    s_bar = (torch.einsum("bhid,bhjd->bhij", qb, kc) * scale).to(sdt) + torch.log(lens.to(sdt))
    s_bar = s_bar.masked_fill(~skipped, float("-inf"))
    lse = torch.logsumexp(torch.cat([s_real, s_bar], dim=-1), dim=-1)  # [B,H,S]
    P = torch.exp(s_real - lse[..., None])
    Pt = torch.exp(s_bar - lse[..., None])
    O = P.to(dt) @ vb + Pt.to(dt) @ vbar
    if order >= 2:
        gamma = Pt.sum(-1).to(dt)  # [B,H,S]
        O = O + (scale / S) * gamma[..., None] * (qb @ h)
    return O.transpose(1, 2), lse


def pisa_backward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    dO: Tensor,
    kept: Tensor,
    scale: float,
    order: int,
    O: Tensor,
    LSE: Tensor,
    chunk: int = CHUNK,
    tile: int = TILE,
    return_parts: bool = False,
) -> tuple[Tensor, Tensor, Tensor] | tuple[Tensor, Tensor, Tensor, dict[str, Tensor]]:
    """Closed-form PiSA backward (mirrors the kernel's decomposition).

    Parameters
    ----------
    q, k, v, dO, O : Tensor
        ``[B, S, H, D]``; ``O`` is the FINAL forward output, including the order-2
        term.
    kept : Tensor
        int ``[B*H, Tq, NS]`` (constant, no gradient).
    scale : float
        Softmax scale.
    order : int
        1 or 2, as passed to :func:`pisa_forward`.
    LSE : Tensor
        ``[B, H, S]`` merged logsumexp from :func:`pisa_forward`.
    chunk, tile : int
        Chunk and query-tile lengths.
    return_parts : bool, default False
        Also return the intermediate decomposition.

    Returns
    -------
    dq, dk, dv : Tensor
        ``[B, S, H, D]``.
    parts : dict[str, Tensor]
        Only with ``return_parts=True``: ``dq_exact``, ``dq_comp``, ``dk_exact``,
        ``dk_scatter``, ``dv_exact``, ``dv_scatter`` (all ``[B,S,H,D]``), ``dh``
        ``[B,H,D,D]``, ``gamma`` ``[B,H,S]``, ``dkc`` / ``dvbar`` ``[B,H,N,D]``.
    """
    B, S, H, D = q.shape
    dt, sdt = q.dtype, _softmax_dtype(q.dtype)
    RT = S
    qb, kb, vb = (
        q.detach().transpose(1, 2),
        k.detach().transpose(1, 2),
        v.detach().transpose(1, 2),
    )
    dOb, Ob = dO.detach().transpose(1, 2), O.detach().transpose(1, 2)
    LSEb = LSE.detach().to(sdt)[..., None]
    with torch.no_grad():
        kc, vbar, h, lens = chunk_stats(k.detach(), v.detach(), chunk)
        skipped, kept_tok = _masks(kept, S, H, chunk, tile)
        Dvec = (dOb * Ob).sum(-1, keepdim=True)  # [B,H,S,1]

        # exact half: block-sparse flash-attention backward with the merged LSE and
        # final O
        s_real = (torch.einsum("bhid,bhjd->bhij", qb, kb) * scale).to(sdt)
        P = torch.exp(s_real.masked_fill(~kept_tok, float("-inf")) - LSEb).to(dt)
        dP = dOb @ vb.transpose(-1, -2)
        dS = P * (dP - Dvec)
        dq_exact = scale * (dS @ kb)
        dk_exact = scale * (dS.transpose(-1, -2) @ qb)
        dv_exact = P.transpose(-1, -2) @ dOb

        # virtual tokens (compensation)
        s_bar = (torch.einsum("bhid,bhjd->bhij", qb, kc) * scale).to(sdt) + torch.log(lens.to(sdt))
        Pt = torch.exp(s_bar.masked_fill(~skipped, float("-inf")) - LSEb).to(dt)  # [B,H,S,N]
        gamma = Pt.sum(-1)  # [B,H,S]
        dPt = dOb @ vbar.transpose(-1, -2)
        if order >= 2:
            r = qb @ h  # [B,H,S,D]  (h^T q_i as a row)
            dPt = dPt + (scale / RT) * (dOb * r).sum(-1, keepdim=True)
        dz = Pt * (dPt - Dvec)
        dq_comp = scale * (dz @ kc)
        dkc = scale * (dz.transpose(-1, -2) @ qb)  # [B,H,N,D]
        dvbar = Pt.transpose(-1, -2) @ dOb  # [B,H,N,D]
        dh = torch.zeros(B, H, D, D, dtype=dt, device=q.device)
        if order >= 2:
            dq_comp = dq_comp + (scale / RT) * gamma[..., None] * (dOb @ h.transpose(-1, -2))
            dh = (scale / RT) * torch.einsum("bhi,bhid,bhie->bhde", gamma, qb, dOb)

        # scatter chunk-stat gradients back to tokens
        chunk_of = torch.arange(S, device=q.device) // chunk
        inv_L = (1.0 / lens.to(dt))[chunk_of][:, None]  # [S,1]
        dk_scatter = dkc[:, :, chunk_of] * inv_L + (vb - vbar[:, :, chunk_of]) @ dh.transpose(
            -1, -2
        )
        dv_scatter = dvbar[:, :, chunk_of] * inv_L + (kb - kc[:, :, chunk_of]) @ dh

        dq = (dq_exact + dq_comp).transpose(1, 2)
        dk = (dk_exact + dk_scatter).transpose(1, 2)
        dv = (dv_exact + dv_scatter).transpose(1, 2)
    if not return_parts:
        return dq, dk, dv
    parts = {
        "dq_exact": dq_exact.transpose(1, 2),
        "dq_comp": dq_comp.transpose(1, 2),
        "dk_exact": dk_exact.transpose(1, 2),
        "dk_scatter": dk_scatter.transpose(1, 2),
        "dv_exact": dv_exact.transpose(1, 2),
        "dv_scatter": dv_scatter.transpose(1, 2),
        "dh": dh,
        "gamma": gamma,
        "dkc": dkc,
        "dvbar": dvbar,
    }
    return dq, dk, dv, parts


def masked_forward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    scale: float,
    token_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Plain (optionally token-masked) softmax attention, same layout as :func:`pisa_forward`.

    Parameters
    ----------
    q, k, v : Tensor
        ``[B, S, H, D]``.
    scale : float
        Softmax scale.
    token_mask : Tensor or None
        bool ``[B, H, T, S]``, True = attend (``None`` = dense).

    Returns
    -------
    O : Tensor
        ``[B, S, H, D]``.
    LSE : Tensor
        ``[B, H, S]``.
    """
    dt, sdt = q.dtype, _softmax_dtype(q.dtype)
    qb, kb, vb = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    s = (torch.einsum("bhid,bhjd->bhij", qb, kb) * scale).to(sdt)
    if token_mask is not None:
        s = s.masked_fill(~token_mask, float("-inf"))
    lse = torch.logsumexp(s, dim=-1)
    P = torch.exp(s - lse[..., None]).to(dt)
    return (P @ vb).transpose(1, 2), lse


def dense_forward(q: Tensor, k: Tensor, v: Tensor, scale: float) -> tuple[Tensor, Tensor]:
    """Dense softmax attention on ``[B, S, H, D]`` inputs.

    Parameters
    ----------
    q, k, v : Tensor
        ``[B, S, H, D]``.
    scale : float
        Softmax scale.

    Returns
    -------
    tuple[Tensor, Tensor]
        ``(O [B,S,H,D], LSE [B,H,S])``.
    """
    return masked_forward(q, k, v, scale, None)


def random_kept(
    B: int,
    H: int,
    S: int,
    NS: int,
    chunk: int = CHUNK,
    tile: int = TILE,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Random sorted keep set, independent per (b, h, tile). Test helper.

    Parameters
    ----------
    B, H, S : int
        Batch, heads and sequence length.
    NS : int
        Chunks kept per query tile.
    chunk, tile : int
        Chunk and query-tile lengths.
    generator : torch.Generator or None
        RNG for the scores (drawn in the default dtype).

    Returns
    -------
    Tensor
        int32 ``[B*H, Tq, NS]`` of sorted chunk ids.
    """
    N, Tq = math.ceil(S / chunk), math.ceil(S / tile)
    scores = torch.rand(B * H, Tq, N, generator=generator)
    return scores.topk(NS, dim=-1).indices.sort(dim=-1).values.to(torch.int32)


__all__ = [
    "CHUNK",
    "TILE",
    "chunk_lens",
    "chunk_stats",
    "dense_forward",
    "kept_to_skipped",
    "kept_token_mask",
    "masked_forward",
    "pisa_backward",
    "pisa_forward",
    "random_kept",
]
