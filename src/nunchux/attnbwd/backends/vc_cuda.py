# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""VC-Attention backward on the Blackwell tensor core, every product in FP8.

VC-Attention (arXiv 2609.15810) is low-bit dense attention: FP8 operands, the value residual
after a per-block mean (V-Smooth), and the probability byte written straight from the score
(ExpCast). This module is the backward of that forward as the MXFP8 backward notes define it:
the straight-through surrogate, the softmax-shaped Jacobian at the byte-estimated
probabilities the forward used, the row term from the forward's own output ("rule B").

Two steps:

``prepare_cuda``
    From the forward's decoded operands (``Q^``, ``K^``, the value residual ``R^`` and the
    block means, all exact in bf16), its output and LSE, and ``dO``: the E4M3 code tiles and
    exponents the kernel reads. ``Q^``, ``K^`` and ``R^`` are only re-referenced (one exponent
    per 128-row tile instead of one per token per 32 channels, which changes no value within
    2^14 of its tile's largest); ``dO`` is quantised once, to E4M3 with one exponent per 32
    rows. CUDA kernels; ``prepare`` is the same in torch (fp64), the definition they are held to.
``vc_cuda_backward``
    ``prepare_cuda`` and the launch of ``kernels/tcgen05/vc_bwd.cu``.

:mod:`nunchux.attnbwd.backends._vc_reference` computes the same numbers in torch, rounding at
the same points; the tests hold the kernel to it.
"""

from __future__ import annotations

import ctypes
import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import torch
from torch import Tensor

__all__ = [
    "LIB_ENV",
    "Operands",
    "Prepared",
    "e4m3_decode",
    "e4m3_encode",
    "forward_cuda",
    "kmeans_order",
    "library_error",
    "library_path",
    "pow2",
    "load_library",
    "prepare",
    "prepare_cuda",
    "prepare_gradient",
    "prepare_operands",
    "quantize_operands",
    "vc_cuda_backward",
]

LIB_ENV = "NUNCHUX_ATTNBWD_VC_CUDA_LIB"
"""Environment variable that overrides the path of the shared library."""

D = 128
ROWS = 128
GROUP = 32
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
NEG_BIG = -1.0e30
_DEFAULT_LIB = Path(__file__).resolve().parents[1] / "_lib" / "libnunchux_attnbwd_vc.so"
_ERR_LEN = 512


# ------------------------------------------------------------------ E4M3


def pow2(e: Tensor, dtype: torch.dtype = torch.float64) -> Tensor:
    """``2^e`` exactly for integer ``e`` (``torch.pow`` on the GPU is an ulp off for some)."""
    return torch.ldexp(torch.ones_like(e, dtype=dtype), e.long())


def e4m3_encode(x: Tensor) -> Tensor:
    """Finite fp32 / fp64 values to E4M3 codes: round to nearest even, saturating at 448.

    Same result as the hardware ``cvt.rn.satfinite.e4m3x2.f32``: 15 binades of normal codes
    (``(1 + m / 8) 2^(e - 7)``, ``e`` in 1..15), subnormals ``m 2^-9`` below ``2^-6``.
    """
    ax = x.abs().double()
    mant, exp = torch.frexp(ax)  # ax = mant * 2^exp, mant in [0.5, 1)
    e = (exp - 1).clamp(-6, 8)
    m = torch.round((torch.ldexp(ax, -e) - 1.0) * 8.0)  # 0..8; 8 carries; ties to even
    normal = (e + 7) * 8 + m.long()
    sub = torch.round(ax * 512.0).long()  # 0..8; 8 is the first normal code
    code = torch.where(ax < 2.0**-6, sub, normal).clamp(max=126)
    return (code + 128 * torch.signbit(x).long()).to(torch.uint8)


def _decode_table(device: torch.device, dtype: torch.dtype) -> Tensor:
    b = torch.arange(256, device=device)
    e, m = (b >> 3) & 15, (b & 7).to(dtype)
    val = torch.where(e == 0, m * 2.0**-9, torch.ldexp(1 + m / 8, e - 7))
    return torch.where(b >= 128, -val, val)


def e4m3_decode(code: Tensor, dtype: torch.dtype = torch.float32) -> Tensor:
    """E4M3 codes to their values (the NaN codes 0x7f / 0xff never occur here)."""
    return _decode_table(code.device, dtype)[code.long()]


def _floor_log2(amax: Tensor) -> Tensor:
    """``floor(log2(amax))`` exactly; 0 where ``amax`` is 0."""
    _, exp = torch.frexp(amax.double())
    return torch.where(amax > 0, exp - 1, torch.zeros_like(exp))


# ------------------------------------------------------------------ prepare


@dataclass
class Prepared:
    """What ``vc_bwd.cu`` reads (``NunchuxVcBwdArgs``); ``BH = B * H``, tiles of 128 rows."""

    kq: Tensor  # uint8 [BH, NK * 128, 128]
    rq: Tensor  # uint8 [BH, NK * 128, 128]
    qq: Tensor  # uint8 [BH, NQ * 128, 128]
    hq: Tensor  # uint8 [BH, NQ * 128, 128]
    # uint8 [BH, NB, NQ, 1056]: per (block, query tile) fp32 cb8[128], fp32 cold[128], int8 aux[32]
    rec: Tensor
    ek: Tensor  # int8 [BH, NK]
    er: Tensor  # int8 [BH, NK]
    shape: tuple[int, int, int, int]  # B, H, Sq, Sk
    nb: int

    @property
    def cb8(self) -> Tensor:
        """fp32 ``[BH, NQ * 128]``: ``8 * (-n_i)``, ``n_i = ceil(LSE2_i)``; ``-1e30`` if padded."""
        bh, _, nq, _ = self.rec.shape
        return self.rec[:, 0, :, :512].contiguous().view(torch.float32).reshape(bh, nq * ROWS)

    @property
    def cold(self) -> Tensor:
        """fp32 ``[BH, NB, NQ * 128]``: the additive term of G, times ``2^-(eh + eg - 1)``."""
        bh, nb, nq, _ = self.rec.shape
        return self.rec[..., 512:1024].contiguous().view(torch.float32).reshape(bh, nb, nq * ROWS)

    @property
    def aux(self) -> Tensor:
        """int8 ``[BH, NB, NQ, 16]``: ``eq, eh[4], eg, 0 ...`` of a (block, query tile)."""
        return self.rec[..., 1024:1040].contiguous().view(torch.int8)

    @property
    def nq(self) -> int:  # noqa: D102
        return self.qq.shape[1] // ROWS

    @property
    def nk(self) -> int:  # noqa: D102
        return self.kq.shape[1] // ROWS


@dataclass
class Operands:
    """Code tiles of the forward's operands: what the kernel reads that ``dO`` does not touch."""

    kq: Tensor  # uint8 [BH, NK * 128, 128]
    rq: Tensor  # uint8 [BH, NK * 128, 128]
    qq: Tensor  # uint8 [BH, NQ * 128, 128]
    ek: Tensor  # int8 [BH, NK]
    er: Tensor  # int8 [BH, NK]
    eq: Tensor  # int8 [BH, NQ]
    rnorm: Tensor  # fp32 [BH, NK] largest row norm of R^ in the chunk
    shape: tuple[int, int, int, int]  # B, H, Sq, Sk


def _bh(x: Tensor) -> Tensor:
    """``[B, S, H, D]`` -> fp32 ``[B * H, S, D]``."""
    b, s, h, d = x.shape
    return x.permute(0, 2, 1, 3).reshape(b * h, s, d).float()


def _pad_rows(x: Tensor, rows: int) -> Tensor:
    if x.shape[1] == rows:
        return x
    return torch.nn.functional.pad(x, (0, 0, 0, rows - x.shape[1]))


def _tile_codes(x: Tensor, group: int) -> tuple[Tensor, Tensor]:
    """Codes of ``x [BH, R, D]`` with one exponent per ``group`` rows: ``x = code * 2^e``.

    The exponent puts the group's largest magnitude in ``[2^7, 2^8)``, below the E4M3
    saturation at 448; every value within 2^14 of it keeps its three mantissa bits.
    """
    bh, r, d = x.shape
    g = x.reshape(bh, r // group, group * d)
    e = (_floor_log2(g.abs().amax(-1)) - 7).clamp(-100, 100)
    scaled = torch.ldexp(g.double(), -e.unsqueeze(-1))
    return e4m3_encode(scaled).reshape(bh, r, d), e


def prepare(
    qh: Tensor,
    kh: Tensor,
    rh: Tensor,
    out: Tensor,
    dout: Tensor,
    lse: Tensor,
    mu: Tensor | None = None,
) -> Prepared:
    """Operands of the kernel from the forward's decoded operands, output and LSE, and ``dO``.

    Parameters
    ----------
    qh, kh : Tensor
        ``[B, Sq, H, 128]`` / ``[B, Sk, H, 128]`` decoded ``Q^`` (carrying ``scale * log2 e``,
        rotated) and ``K^`` (rotated; permuted if the forward permuted).
    rh : Tensor
        ``[B, Sk, H, 128]`` decoded value operand of the FP8 product: the residual after the
        block mean under V-Smooth, ``V^`` otherwise.
    out, dout : Tensor
        ``[B, Sq, H, 128]`` forward output and the incoming gradient.
    lse : Tensor
        ``[B, H, Sq]`` fp32, natural log: the LSE the forward returned (of its byte sum).
    mu : Tensor or None
        ``[B, NK, H, 128]`` value block means (one per 128 permuted rows), or ``None``.
    """
    B, Sq, H, _ = qh.shape
    Sk = kh.shape[1]
    nq, nk = math.ceil(Sq / ROWS), math.ceil(Sk / ROWS)
    dev = qh.device

    kq, ek = _tile_codes(_pad_rows(_bh(kh), nk * ROWS), ROWS)
    rf = _pad_rows(_bh(rh), nk * ROWS)
    rq, er = _tile_codes(rf, ROWS)
    qq, eq = _tile_codes(_pad_rows(_bh(qh), nq * ROWS), ROWS)

    # H = dO * 2^(n - LSE2), n = ceil(LSE2): the fraction of the normaliser the bytes cannot carry
    lse2 = lse.reshape(B * H, Sq).double() * LOG2E
    n = torch.ceil(lse2)
    hrow = _bh(dout).double() * torch.exp2(n - lse2).unsqueeze(-1)
    hq, eh = _tile_codes(_pad_rows(hrow.float(), nq * ROWS), GROUP)  # eh [BH, NQ * 4]
    hn = e4m3_decode(hq, torch.float64)  # H^ / 2^eh

    # cold = H^ . (mu_b - O), in units of 2^eh: the value block mean and the row term
    o = _pad_rows(_bh(out), nq * ROWS).double()
    dterm = (hn * o).sum(-1)  # [BH, NQ * 128]
    if mu is None:
        nb = 1
        coldn = -dterm.unsqueeze(1)
    else:
        nb = nk
        muf = mu.permute(0, 2, 1, 3).reshape(B * H, nk, D).double()
        coldn = torch.einsum("xbd,xid->xbi", muf, hn) - dterm.unsqueeze(1)
    # eg: a bound of |G| per (block, query tile): row norms (Cauchy-Schwarz) plus the term above
    hmax = hn.norm(dim=-1).reshape(B * H, nq, ROWS).amax(-1)  # [BH, NQ]
    rnorm = rf.double().norm(dim=-1).reshape(B * H, nk, ROWS).amax(-1)  # [BH, NK]
    rmax = rnorm if nb == nk and mu is not None else rnorm.amax(-1, keepdim=True)
    cmax = coldn.abs().reshape(B * H, nb, nq, ROWS).amax(-1)
    bound = rmax.unsqueeze(-1) * hmax.unsqueeze(1) + cmax  # [BH, NB, NQ]
    mant, exp = torch.frexp(bound)
    eg = torch.where(bound > 0, exp - (mant == 0.5).long(), torch.zeros_like(exp)).clamp(-100, 100)
    cold = coldn * pow2(1 - eg).repeat_interleave(ROWS, dim=2)

    cb8 = torch.full((B * H, nq * ROWS), NEG_BIG, device=dev, dtype=torch.float32)
    cb8[:, :Sq] = (-8.0 * n).float()
    aux = torch.zeros(B * H, nb, nq, 16, device=dev, dtype=torch.int8)
    aux[..., 0] = eq.to(torch.int8).unsqueeze(1)
    aux[..., 1:5] = eh.reshape(B * H, 1, nq, 4).to(torch.int8)
    aux[..., 5] = eg.to(torch.int8)
    cold = cold.float().contiguous()
    rec = torch.cat(
        [
            cb8.reshape(B * H, 1, nq, ROWS).expand(-1, nb, -1, -1).contiguous().view(torch.uint8),
            cold.reshape(B * H, nb, nq, ROWS).view(torch.uint8),
            aux.view(torch.uint8),
            torch.zeros(B * H, nb, nq, 16, device=dev, dtype=torch.uint8),
        ],
        dim=-1,
    ).contiguous()
    return Prepared(
        kq=kq.contiguous(),
        rq=rq.contiguous(),
        qq=qq.contiguous(),
        hq=hq.contiguous(),
        rec=rec,
        ek=ek.to(torch.int8).contiguous(),
        er=er.to(torch.int8).contiguous(),
        shape=(B, H, Sq, Sk),
        nb=nb,
    )


# ------------------------------------------------------------------ launch


class _PrepArgs(ctypes.Structure):
    """``NunchuxVcPrepArgs`` of ``kernels/include/nunchux_attnbwd/vc_bwd.h``."""

    _fields_: ClassVar = [
        *[
            (name, ctypes.c_void_p)
            for name in (
                "qh",
                "kh",
                "rh",
                "out",
                "dout",
                "lse",
                "kq",
                "rq",
                "qq",
                "hq",
                "ek",
                "er",
                "eq",
                "rnorm",
                "dterm",
                "cb8",
                "haux",
                "hn",
                "mterm",
                "rec",
            )
        ],
        *[(name, ctypes.c_int32) for name in ("B", "H", "Sq", "Sk", "NB")],
        ("stream", ctypes.c_void_p),
    ]


class _Args(ctypes.Structure):
    """``NunchuxVcBwdArgs`` of ``kernels/include/nunchux_attnbwd/vc_bwd.h``."""

    _fields_: ClassVar = [
        *[
            (name, ctypes.c_void_p)
            for name in (
                "kq",
                "rq",
                "qq",
                "hq",
                "rec",
                "ek",
                "er",
                "dq",
                "dk",
                "dv",
                "workspace",
            )
        ],
        ("workspace_bytes", ctypes.c_uint64),
        *[(name, ctypes.c_int32) for name in ("B", "H", "Sq", "Sk", "NB")],
        ("out_scale", ctypes.c_float),
        ("stream", ctypes.c_void_p),
    ]


class _FwdArgs(ctypes.Structure):
    """``NunchuxVcFwdArgs`` of ``kernels/include/nunchux_attnbwd/vc_bwd.h``."""

    _fields_: ClassVar = [
        *[
            (name, ctypes.c_void_p)
            for name in ("qq", "kq", "rq", "eq", "ek", "er", "mu", "rec", "out", "lse")
        ],
        *[(name, ctypes.c_int32) for name in ("B", "H", "Sq", "Sk")],
        ("stream", ctypes.c_void_p),
    ]


class _ModelArgs(ctypes.Structure):
    """``NunchuxVcModelArgs`` of ``kernels/include/nunchux_attnbwd/vc_bwd.h``."""

    _fields_: ClassVar = [
        *[
            (name, ctypes.c_void_p)
            for name in ("q", "k", "v", "pi", "mu", "kq", "rq", "qq", "ek", "er", "eq", "rnorm")
        ],
        ("fold", ctypes.c_float),
        *[(name, ctypes.c_int32) for name in ("hb", "B", "H", "Sq", "Sk")],
        ("stream", ctypes.c_void_p),
    ]


class _KmeansArgs(ctypes.Structure):
    """``NunchuxVcKmeansArgs`` of ``kernels/include/nunchux_attnbwd/vc_bwd.h``."""

    _fields_: ClassVar = [
        *[
            (name, ctypes.c_void_p)
            for name in ("v", "cent", "label", "rank", "hist", "start", "pi")
        ],
        *[(name, ctypes.c_int32) for name in ("B", "H", "S", "K", "iters")],
        ("stream", ctypes.c_void_p),
    ]


_LIB: ctypes.CDLL | None = None
_LIB_ERROR: str | None = None
_LOCK = threading.Lock()


def library_path() -> Path:
    """Where the shared library is looked for (``$NUNCHUX_ATTNBWD_VC_CUDA_LIB`` or ``_lib``)."""
    override = os.environ.get(LIB_ENV)
    return Path(override) if override else _DEFAULT_LIB


def load_library() -> ctypes.CDLL:
    """The loaded kernel library; ``ImportError`` with the reason when it cannot be loaded."""
    global _LIB, _LIB_ERROR  # noqa: PLW0603
    with _LOCK:
        if _LIB is not None:
            return _LIB
        path = library_path()
        if not path.is_file():
            _LIB_ERROR = f"{path} not found (build it with scripts/build_vc_cuda.sh)"
            raise ImportError(f"vc_cuda: {_LIB_ERROR}")
        try:
            lib = ctypes.CDLL(str(path))
            lib.nunchux_attnbwd_vc_cuda_workspace_bytes.argtypes = [ctypes.c_int32] * 3
            lib.nunchux_attnbwd_vc_cuda_workspace_bytes.restype = ctypes.c_uint64
            lib.nunchux_attnbwd_vc_cuda_bwd.argtypes = [
                ctypes.POINTER(_Args),
                ctypes.c_char_p,
                ctypes.c_int,
            ]
            lib.nunchux_attnbwd_vc_cuda_bwd.restype = ctypes.c_int
            lib.nunchux_attnbwd_vc_cuda_fwd.argtypes = [
                ctypes.POINTER(_FwdArgs),
                ctypes.c_char_p,
                ctypes.c_int,
            ]
            lib.nunchux_attnbwd_vc_cuda_fwd.restype = ctypes.c_int
            lib.nunchux_attnbwd_vc_cuda_prep_model.argtypes = [
                ctypes.POINTER(_ModelArgs),
                ctypes.c_char_p,
                ctypes.c_int,
            ]
            lib.nunchux_attnbwd_vc_cuda_prep_model.restype = ctypes.c_int
            lib.nunchux_attnbwd_vc_cuda_kmeans.argtypes = [
                ctypes.POINTER(_KmeansArgs),
                ctypes.c_char_p,
                ctypes.c_int,
            ]
            lib.nunchux_attnbwd_vc_cuda_kmeans.restype = ctypes.c_int
            for fn in (
                lib.nunchux_attnbwd_vc_cuda_prep_operands,
                lib.nunchux_attnbwd_vc_cuda_prep_gradient,
                lib.nunchux_attnbwd_vc_cuda_prep_records,
            ):
                fn.argtypes = [ctypes.POINTER(_PrepArgs), ctypes.c_char_p, ctypes.c_int]
                fn.restype = ctypes.c_int
        except (OSError, AttributeError) as err:
            _LIB_ERROR = f"{path} failed to load: {err}"
            raise ImportError(f"vc_cuda: {_LIB_ERROR}") from err
        _LIB, _LIB_ERROR = lib, None
        return lib


def library_error() -> str | None:
    """Why the library is unavailable, or ``None`` when it loads."""
    try:
        load_library()
    except ImportError:
        return _LIB_ERROR
    return None


def _call(fn: ctypes._CFuncPtr, args: ctypes.Structure) -> None:
    err = ctypes.create_string_buffer(_ERR_LEN)
    if fn(ctypes.byref(args), err, _ERR_LEN):
        raise RuntimeError(err.value.decode(errors="replace"))


def prepare_operands(qh: Tensor, kh: Tensor, rh: Tensor) -> Operands:
    """Code tiles of ``Q^``, ``K^`` and ``R^``: the half of :func:`prepare` without ``dO``.

    It depends only on the forward, so a forward forms it once and every backward of that
    forward reuses it. Arguments as in :func:`prepare`.
    """
    lib = load_library()
    src = _bf16(qh, kh, rh)
    ops = _empty_operands(qh, kh)
    args = _PrepArgs()
    args.qh, args.kh, args.rh = (t.data_ptr() for t in src)
    _bind(args, ops, qh.device)
    _call(lib.nunchux_attnbwd_vc_cuda_prep_operands, args)
    return ops


def quantize_operands(
    q: Tensor, k: Tensor, v: Tensor, pi: Tensor | None, *, scale: float, hb: int, smooth: bool
) -> tuple[Operands, Tensor | None]:
    """Code tiles and value block means straight from the model's ``q, k, v``, in three kernels.

    The numbers of :func:`nunchux.attnbwd.vc._operands` followed by :func:`prepare_operands`,
    without their intermediate tensors. A fp32 sum in another order can move a code by one.

    Parameters
    ----------
    q, k, v : Tensor
        ``[B, S, H, 128]`` bf16, in the model's order.
    pi : Tensor or None
        ``[B, H, Sk]`` int64, the value-guided order of K and V.
    scale : float
        Softmax scale, folded into ``Q^`` with ``log2(e)``.
    hb : int
        Hadamard block of the q / k rotation (0: none).
    smooth : bool
        Subtract the mean of every 128-row block of the ordered values.

    Returns
    -------
    tuple[Operands, Tensor | None]
        The code tiles and ``mu [B, NK, H, 128]`` bf16 (``None`` without ``smooth``).
    """
    lib = load_library()
    src = _bf16(q, k, v)
    ops = _empty_operands(q, k)
    B, H, _, Sk = ops.shape
    mu = (
        torch.empty(B, math.ceil(Sk / ROWS), H, D, device=q.device, dtype=torch.bfloat16)
        if smooth
        else None
    )
    if pi is not None and (pi.shape != (B, H, Sk) or pi.dtype != torch.int64):
        raise ValueError("vc_cuda: pi must be int64 [B, H, Sk]")
    order = None if pi is None else pi.contiguous()
    args = _ModelArgs()
    args.q, args.k, args.v = (t.data_ptr() for t in src)
    args.pi = None if order is None else order.data_ptr()
    args.mu = None if mu is None else mu.data_ptr()
    args.fold, args.hb = scale * LOG2E, hb
    _bind(args, ops, q.device)
    _call(lib.nunchux_attnbwd_vc_cuda_prep_model, args)
    return ops, mu


def kmeans_order(v: Tensor, cent: Tensor, iters: int) -> Tensor:
    """``pi [B, H, S]``: the value rows of every head sorted by k-means label, on the GPU.

    Parameters
    ----------
    v : Tensor
        ``[B, S, H, 128]`` bf16.
    cent : Tensor
        ``[B * H, K, 128]`` fp32 contiguous: the centroids to start from, updated in place.
    iters : int
        Lloyd iterations.
    """
    lib = load_library()
    (src,) = _bf16(v)
    B, S, H, _ = v.shape
    K = cent.shape[1]
    if cent.shape != (B * H, K, D) or cent.dtype != torch.float32 or not cent.is_contiguous():
        raise ValueError("vc_cuda: cent must be contiguous fp32 [B * H, K, 128]")

    def ints(*shape: int) -> Tensor:
        return torch.empty(shape, device=v.device, dtype=torch.int32)

    work = {
        "label": ints(B * H, S),
        "rank": ints(B * H, S),
        "hist": ints(B * H, math.ceil(S / ROWS), K),
        "start": ints(B * H, K + 1),
        "pi": torch.empty(B, H, S, device=v.device, dtype=torch.int64),
    }
    args = _KmeansArgs()
    args.v, args.cent = src.data_ptr(), cent.data_ptr()
    for name, tensor in work.items():
        setattr(args, name, tensor.data_ptr())
    args.B, args.H, args.S, args.K, args.iters = B, H, S, K, iters
    args.stream = torch.cuda.current_stream(v.device).cuda_stream
    _call(lib.nunchux_attnbwd_vc_cuda_kmeans, args)
    return work["pi"]


def _bf16(*tensors: Tensor) -> list[Tensor]:
    if any(t.dtype != torch.bfloat16 for t in tensors):
        raise ValueError("vc_cuda needs bf16 operands")
    return [t.contiguous() for t in tensors]


def _empty_operands(q: Tensor, k: Tensor) -> Operands:
    B, Sq, H, _ = q.shape
    Sk = k.shape[1]
    nq, nk = math.ceil(Sq / ROWS), math.ceil(Sk / ROWS)
    dev = q.device
    return Operands(
        kq=torch.empty(B * H, nk * ROWS, D, device=dev, dtype=torch.uint8),
        rq=torch.empty(B * H, nk * ROWS, D, device=dev, dtype=torch.uint8),
        qq=torch.empty(B * H, nq * ROWS, D, device=dev, dtype=torch.uint8),
        ek=torch.empty(B * H, nk, device=dev, dtype=torch.int8),
        er=torch.empty(B * H, nk, device=dev, dtype=torch.int8),
        eq=torch.empty(B * H, nq, device=dev, dtype=torch.int8),
        rnorm=torch.empty(B * H, nk, device=dev, dtype=torch.float32),
        shape=(B, H, Sq, Sk),
    )


def _bind(args: ctypes.Structure, ops: Operands, device: torch.device) -> None:
    """Point ``args`` at the tiles of ``ops``, its shape and the current stream."""
    for name in ("kq", "rq", "qq", "ek", "er", "eq", "rnorm"):
        setattr(args, name, getattr(ops, name).data_ptr())
    args.B, args.H, args.Sq, args.Sk = ops.shape
    args.stream = torch.cuda.current_stream(device).cuda_stream


def forward_cuda(ops: Operands, mu: Tensor | None) -> tuple[Tensor, Tensor]:
    """The VC forward on the FP8 tensor core: ``(out [B, Sq, H, 128] bf16, lse [B, H, Sq])``.

    The numbers of :func:`nunchux.attnbwd.vc.forward_model` from the code tiles the backward
    reads too: scores and ``W R^`` are E4M3 products, the bytes carry their ExpCast scale as
    the block scale of the second one.

    Parameters
    ----------
    ops : Operands
        The code tiles of ``Q^``, ``K^`` and ``R^`` (:func:`prepare_operands`).
    mu : Tensor or None
        ``[B, NK, H, 128]`` bf16 value block means, or ``None``.
    """
    lib = load_library()
    B, H, Sq, Sk = ops.shape
    dev = ops.kq.device
    nk = math.ceil(Sk / ROWS)
    if mu is not None and (mu.dtype != torch.bfloat16 or mu.shape != (B, nk, H, D)):
        raise ValueError(f"vc_cuda needs bf16 [B, NK, H, 128] block means, got {tuple(mu.shape)}")
    mu = None if mu is None else mu.contiguous()
    out = torch.empty(B, Sq, H, D, device=dev, dtype=torch.bfloat16)
    lse = torch.empty(B, H, Sq, device=dev, dtype=torch.float32)
    rec = torch.empty(B * H, nk, GROUP * D + 16, device=dev, dtype=torch.uint8)
    args = _FwdArgs()
    for name in ("qq", "kq", "rq", "eq", "ek", "er"):
        setattr(args, name, getattr(ops, name).data_ptr())
    args.mu = None if mu is None else mu.data_ptr()
    args.rec, args.out, args.lse = rec.data_ptr(), out.data_ptr(), lse.data_ptr()
    args.B, args.H, args.Sq, args.Sk = B, H, Sq, Sk
    args.stream = torch.cuda.current_stream(dev).cuda_stream
    _call(lib.nunchux_attnbwd_vc_cuda_fwd, args)
    return out, lse


def prepare_gradient(
    ops: Operands, out: Tensor, dout: Tensor, lse: Tensor, mu: Tensor | None = None
) -> Prepared:
    """The per-backward half of :func:`prepare`: ``H^`` and the visiting records from ``dO``.

    Under value smoothing the mean term ``mu_b . H^_i`` is one batched matmul between the
    two launches.
    """
    lib = load_library()
    B, H, Sq, Sk = ops.shape
    nq, nk = math.ceil(Sq / ROWS), math.ceil(Sk / ROWS)
    nb = 1 if mu is None else nk
    dev = out.device
    out, dout = out.contiguous(), dout.contiguous()
    if out.dtype != torch.bfloat16 or dout.dtype != torch.bfloat16:
        raise ValueError("vc_cuda needs bf16 operands")
    lse = lse.reshape(B, H, Sq).float().contiguous()
    f32 = lambda *shape: torch.empty(*shape, device=dev, dtype=torch.float32)  # noqa: E731
    hq = torch.empty(B * H, nq * ROWS, D, device=dev, dtype=torch.uint8)
    dterm, cb8, haux = f32(B * H, nq * ROWS), f32(B * H, nq * ROWS), f32(B * H, nq, 8)
    hn = f32(B * H, nq * ROWS, D) if mu is not None else None
    rec = torch.empty(B * H, nb, nq, 1056, device=dev, dtype=torch.uint8)
    args = _PrepArgs()
    args.out, args.dout, args.lse = out.data_ptr(), dout.data_ptr(), lse.data_ptr()
    args.hq, args.dterm, args.cb8, args.haux = (t.data_ptr() for t in (hq, dterm, cb8, haux))
    args.hn = hn.data_ptr() if hn is not None else None
    args.rnorm, args.eq, args.rec = ops.rnorm.data_ptr(), ops.eq.data_ptr(), rec.data_ptr()
    args.B, args.H, args.Sq, args.Sk, args.NB = B, H, Sq, Sk, nb
    args.stream = torch.cuda.current_stream(dev).cuda_stream
    _call(lib.nunchux_attnbwd_vc_cuda_prep_gradient, args)
    if mu is not None:
        muf = mu.permute(0, 2, 1, 3).reshape(B * H, nk, D).float()
        mterm = torch.bmm(muf, hn[:, :Sq].transpose(1, 2)).contiguous()
        args.mterm = mterm.data_ptr()
    _call(lib.nunchux_attnbwd_vc_cuda_prep_records, args)
    return Prepared(
        kq=ops.kq,
        rq=ops.rq,
        qq=ops.qq,
        hq=hq,
        rec=rec,
        ek=ops.ek,
        er=ops.er,
        shape=ops.shape,
        nb=nb,
    )


def prepare_cuda(
    qh: Tensor,
    kh: Tensor,
    rh: Tensor,
    out: Tensor,
    dout: Tensor,
    lse: Tensor,
    mu: Tensor | None = None,
) -> Prepared:
    """:func:`prepare` on the GPU (fp32), by the kernels of ``vc_bwd.cu``: same arguments, result.

    :func:`prepare_operands` then :func:`prepare_gradient`. The two agree with :func:`prepare`
    element for element except where fp32 rounding of ``2^(n - LSE2)`` moves a value of ``dO``
    across a code boundary.
    """
    return prepare_gradient(prepare_operands(qh, kh, rh), out, dout, lse, mu)


def launch(prep: Prepared, dtype: torch.dtype = torch.bfloat16) -> tuple[Tensor, Tensor, Tensor]:
    """Run the kernel on prepared operands: ``(dq, dk, dv)`` bf16 ``[B, S, H, 128]``.

    ``dq`` and ``dk`` are with respect to the decoded ``Q^`` and ``K^`` (multiply ``dq`` by
    the folded scale and rotate both back for the model's q and k); ``dv`` is with respect to
    the values the forward multiplied, in the forward's (permuted) order.
    """
    lib = load_library()
    B, H, Sq, Sk = prep.shape
    dev = prep.kq.device
    dq = torch.empty(B, Sq, H, D, device=dev, dtype=dtype)
    dk = torch.empty(B, Sk, H, D, device=dev, dtype=dtype)
    dv = torch.empty(B, Sk, H, D, device=dev, dtype=dtype)
    nbytes = int(lib.nunchux_attnbwd_vc_cuda_workspace_bytes(B, H, Sq))
    workspace = torch.empty(nbytes, dtype=torch.uint8, device=dev)
    args = _Args()
    for name in ("kq", "rq", "qq", "hq", "rec", "ek", "er"):
        setattr(args, name, getattr(prep, name).data_ptr())
    args.dq, args.dk, args.dv = dq.data_ptr(), dk.data_ptr(), dv.data_ptr()
    args.workspace, args.workspace_bytes = workspace.data_ptr(), nbytes
    args.B, args.H, args.Sq, args.Sk, args.NB = B, H, Sq, Sk, prep.nb
    args.out_scale = LN2
    args.stream = torch.cuda.current_stream(dev).cuda_stream
    err = ctypes.create_string_buffer(_ERR_LEN)
    if lib.nunchux_attnbwd_vc_cuda_bwd(ctypes.byref(args), err, _ERR_LEN):
        raise RuntimeError(err.value.decode(errors="replace"))
    return dq, dk, dv


def vc_cuda_backward(
    qh: Tensor,
    kh: Tensor,
    rh: Tensor,
    out: Tensor,
    dout: Tensor,
    lse: Tensor,
    mu: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """``prepare_cuda`` then ``launch``; see both for the arguments and what the results mean."""
    if qh.dim() != 4 or qh.shape[-1] != D:
        raise ValueError(f"vc_cuda needs [B, S, H, 128] operands, got {tuple(qh.shape)}")
    if not qh.is_cuda:
        raise ValueError("vc_cuda needs CUDA operands")
    return launch(prepare_cuda(qh, kh, rh, out, dout, lse, mu))
