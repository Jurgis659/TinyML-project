# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""PiSA (piecewise-sparse, virtual-chunk compensated) backward on the Blackwell tensor core.

The native counterpart of :mod:`.pisa_triton`: the same math (``_pisa_reference.pisa_backward``),
the same rounding points and the same deterministic reduction structure, written against
tcgen05 and TMA in ``kernels/tcgen05/pisa_bwd.cu``. One host call launches the whole
backward (the row term, dq, the dh reduce, the virtual-token dK/dV and the exact dK/dV with
its scatter), so the host cost is one ctypes call instead of six Triton launches and their
torch glue.

Two variants. The default evaluates P and dS of every kept block pair twice (once for dq,
once for dk / dv) and is bit-reproducible. ``single_pass=True`` evaluates them once: the
dk / dv programs also form each pair's part of dq and add it to an fp32 accumulator with
TMA reduce-adds. It is faster wherever the exact half dominates, ``dk`` and ``dv`` are
bit-identical to the default, and ``dq`` differs between runs by a relative 1e-5 to 1e-4
(the adds of different programs race), far below its bf16 rounding.

The kernels live in a torch-free shared library loaded with ctypes, built by
``scripts/build_pisa_cuda.sh`` into ``nunchux/attnbwd/_lib`` (or wherever
``NUNCHUX_ATTNBWD_PISA_CUDA_LIB`` points). It links no torch symbol, so one build serves
every torch version that shares its CUDA runtime major.

Differences from ``pisa_triton``: sm_100 / sm_103 only; no ``p_byte`` (the byte-estimated P of
the MXFP8 mode); the keep row of a tile is walked in ascending chunk order whatever order it
was passed in. ``folded`` and an explicit ``delta`` are supported.
"""

from __future__ import annotations

import ctypes
import math
import os
import threading
from pathlib import Path
from typing import Any, ClassVar

import torch

from nunchux.attnbwd.backends._pisa_reference import CHUNK, TILE
from nunchux.attnbwd.backends._pisa_reference import chunk_stats as _reference_chunk_stats
from nunchux.attnbwd.backends.base import BackwardBackend, Capabilities
from nunchux.attnbwd.spec import AttnSpec
from nunchux.attnbwd.utils import LOG2E

__all__ = [
    "LIB_ENV",
    "PisaCudaBackend",
    "library_error",
    "library_path",
    "load_library",
    "pisa_cuda_backward",
]

LIB_ENV = "NUNCHUX_ATTNBWD_PISA_CUDA_LIB"
"""Environment variable that overrides the path of the shared library."""

MAX_CHUNKS = 2048
"""Longest sequence the kernels take, in 128-row chunks (``S <= 262144``)."""

_DEFAULT_LIB = Path(__file__).resolve().parents[1] / "_lib" / "libnunchux_attnbwd_pisa.so"
_ERR_LEN = 512


class _Args(ctypes.Structure):
    """``NunchuxPisaBwdArgs`` of ``kernels/include/nunchux_attnbwd/pisa_bwd.h``."""

    _fields_: ClassVar = [
        *[
            (name, ctypes.c_void_p)
            for name in (
                "q",
                "k",
                "v",
                "out",
                "dout",
                "lse",
                "kept",
                "kc",
                "vbar",
                "h",
                "delta",
                "dq",
                "dk",
                "dv",
                "workspace",
            )
        ],
        ("workspace_bytes", ctypes.c_uint64),
        *[(name, ctypes.c_int32) for name in ("B", "S", "H", "D", "NS", "order")],
        *[(name, ctypes.c_float) for name in ("qk_scale_log2", "out_scale", "taylor")],
        ("device", ctypes.c_int32),
        ("stream", ctypes.c_void_p),
        ("vbar_is_sum", ctypes.c_int32),
        ("single_pass", ctypes.c_int32),
    ]


_LIB: ctypes.CDLL | None = None
_LIB_ERROR: str | None = None
_LOCK = threading.Lock()


def library_path() -> Path:
    """Where the shared library is looked for (``$NUNCHUX_ATTNBWD_PISA_CUDA_LIB`` or ``_lib``)."""
    override = os.environ.get(LIB_ENV)
    return Path(override) if override else _DEFAULT_LIB


def load_library() -> ctypes.CDLL:
    """The loaded kernel library; ``ImportError`` with the reason when it cannot be loaded.

    ``torch`` is imported before this module, so the library's ``libcudart`` dependency
    resolves to the runtime torch already loaded.
    """
    global _LIB, _LIB_ERROR  # noqa: PLW0603
    with _LOCK:
        if _LIB is not None:
            return _LIB
        path = library_path()
        if not path.is_file():
            _LIB_ERROR = f"{path} not found (build it with scripts/build_pisa_cuda.sh)"
            raise ImportError(f"pisa_cuda: {_LIB_ERROR}")
        try:
            lib = ctypes.CDLL(str(path))
            lib.nunchux_attnbwd_pisa_cuda_workspace_bytes.argtypes = [ctypes.c_int32] * 5
            lib.nunchux_attnbwd_pisa_cuda_workspace_bytes.restype = ctypes.c_uint64
            lib.nunchux_attnbwd_pisa_cuda_bwd.argtypes = [
                ctypes.POINTER(_Args),
                ctypes.c_char_p,
                ctypes.c_int,
            ]
            lib.nunchux_attnbwd_pisa_cuda_bwd.restype = ctypes.c_int
        except (OSError, AttributeError) as err:
            _LIB_ERROR = f"{path} failed to load: {err}"
            raise ImportError(f"pisa_cuda: {_LIB_ERROR}") from err
        _LIB, _LIB_ERROR = lib, None
        return lib


def library_error() -> str | None:
    """Why the library is unavailable, or ``None`` when it loads."""
    try:
        load_library()
    except ImportError:
        return _LIB_ERROR
    return None


def _stats_from_kv(
    k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(kc, vbar, h)`` in fp32 from the operands the kernel sees (the reference definitions)."""
    with torch.no_grad():
        kc, vbar, h, _lens = _reference_chunk_stats(k.float(), v.float())
    return kc, vbar, h


def _aligned(t: torch.Tensor) -> torch.Tensor:
    """``t`` contiguous at a 16-byte aligned address (a copy only when it is not already)."""
    t = t.contiguous()
    return t if t.data_ptr() % 16 == 0 else t.clone()


def pisa_cuda_backward(  # noqa: PLR0913
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    kept: torch.Tensor,
    *,
    scale: float,
    order: int = 2,
    chunk_stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    folded: bool = False,
    delta: torch.Tensor | None = None,
    v_sum: bool = False,
    single_pass: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """PiSA backward on ``[B, S, H, D]`` bf16 tensors with a per-tile keep set.

    Parameters
    ----------
    q, k, v, out, dout : Tensor
        ``[B, S, H, D]`` bf16 on an sm_100 / sm_103 device, D = 128, square, non-causal.
        ``out`` is the FINAL PiSA output (order-2 term included). In ``folded`` mode ``q``
        is ``q_hat = q * scale * log2(e)`` and ``k``, ``v`` the decoded operands.
    lse : Tensor
        ``[B, H, S]`` fp32, the MERGED logsumexp in nats.
    kept : Tensor
        int32 ``[B*H, Tq, NS]``: per 256-row query tile the chunk ids attended exactly.
        Ids outside ``[0, N)`` are ignored, duplicates count once, order does not matter.
    scale : float
        Softmax scale.
    order : int, default 2
        1 for the augmented softmax alone, 2 with the Taylor correction.
    chunk_stats : tuple of Tensor or None
        ``(kc [B,H,N,D], vbar [B,H,N,D], h [B*H,D,D])`` as ``_pisa_reference.chunk_stats``
        defines them (``vbar`` is the MEAN of v); computed in fp32 from ``k``, ``v`` when
        ``None``.
    folded : bool, default False
        ``q`` already carries ``scale * log2(e)`` (the MXFP8 mode).
    delta : Tensor or None
        Precomputed ``[B*H, S]`` fp32 row term ``dO . O``; the dq kernel computes it otherwise.
    v_sum : bool, default False
        The second chunk statistic is the chunk SUM of v in bf16 (omni's ``vc``), not the
        mean; the launch forms ``bf16(fp32(vc) / L)`` itself, which is what the caller
        would otherwise compute in torch.
    single_pass : bool, default False
        One pass over the kept block pairs instead of two (see the module docstring):
        faster, ``dq`` is no longer bit-reproducible between runs.

    Returns
    -------
    tuple[Tensor, Tensor, Tensor]
        ``(dq, dk, dv)`` bf16 ``[B, S, H, D]``. The launch is asynchronous on the current
        stream, like any torch CUDA op.
    """
    lib = load_library()
    if q.dim() != 4:
        raise ValueError(f"pisa_cuda needs [B, S, H, D] tensors, got {tuple(q.shape)}")
    B, S, H, D = q.shape
    if D != 128:
        raise ValueError(f"pisa_cuda supports head_dim 128 only, got {D}")
    if q.dtype != torch.bfloat16 or not q.is_cuda:
        raise ValueError(f"pisa_cuda needs bf16 CUDA operands, got {q.dtype} on {q.device}")
    for name, t in (("k", k), ("v", v), ("out", out), ("dout", dout)):
        if t.shape != q.shape or t.dtype != q.dtype or t.device != q.device:
            raise ValueError(f"{name} must match q in shape, dtype and device")
    n_chunks, n_tiles = math.ceil(S / CHUNK), math.ceil(S / TILE)
    if n_chunks > MAX_CHUNKS:
        raise ValueError(f"pisa_cuda takes at most {MAX_CHUNKS} chunks, got {n_chunks} (S={S})")
    if kept.dim() != 3 or kept.shape[:2] != (B * H, n_tiles):
        raise ValueError(f"kept must be [B*H={B * H}, Tq={n_tiles}, NS]; got {tuple(kept.shape)}")
    if lse.shape != (B, H, S):
        raise ValueError(f"lse must be [B, H, S]; got {tuple(lse.shape)}")
    if v_sum and chunk_stats is None:
        raise ValueError("v_sum describes chunk_stats: pass them")
    kc, vbar, hmat = _stats_from_kv(k, v) if chunk_stats is None else chunk_stats
    if kc.shape != (B, H, n_chunks, D) or vbar.shape != kc.shape:
        raise ValueError(f"kc and vbar must be [B, H, N={n_chunks}, D]; got {tuple(kc.shape)}")
    order2 = order >= 2
    if order2 and hmat.numel() != B * H * D * D:
        raise ValueError(f"h must hold [B*H, D, D] values; got {tuple(hmat.shape)}")

    dev = q.device
    q, k, v, out, dout = (_aligned(t) for t in (q, k, v, out, dout))
    kept = _aligned(kept.to(device=dev, dtype=torch.int32))
    lse2 = _aligned(lse.reshape(B * H, S).float())
    kc2 = _aligned(kc.reshape(B * H, n_chunks, D).to(torch.bfloat16))
    vb2 = _aligned(vbar.reshape(B * H, n_chunks, D).to(torch.bfloat16))
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    nbytes = int(
        lib.nunchux_attnbwd_pisa_cuda_workspace_bytes(B, S, H, int(order), int(bool(single_pass)))
    )
    workspace = torch.empty(nbytes, dtype=torch.uint8, device=dev)

    q_unit = scale * LOG2E if folded else 1.0
    args = _Args()
    args.q, args.k, args.v = q.data_ptr(), k.data_ptr(), v.data_ptr()
    args.out, args.dout = out.data_ptr(), dout.data_ptr()
    args.lse, args.kc, args.vbar = lse2.data_ptr(), kc2.data_ptr(), vb2.data_ptr()
    args.kept = kept.data_ptr() if kept.numel() else None
    if order2:
        h2 = _aligned(hmat.reshape(B * H, D, D).float())
        args.h = h2.data_ptr()
    if delta is not None:
        delta = _aligned(delta.reshape(B * H, S).float())
        args.delta = delta.data_ptr()
    args.dq, args.dk, args.dv = dq.data_ptr(), dk.data_ptr(), dv.data_ptr()
    args.workspace, args.workspace_bytes = workspace.data_ptr(), nbytes
    args.B, args.S, args.H, args.D = B, S, H, D
    args.NS, args.order = kept.shape[2], int(order)
    args.qk_scale_log2 = 1.0 if folded else scale * LOG2E
    args.out_scale = scale / q_unit
    args.taylor = scale / (S * q_unit)
    args.vbar_is_sum = int(bool(v_sum))
    args.single_pass = int(bool(single_pass))
    args.device = dev.index if dev.index is not None else torch.cuda.current_device()
    args.stream = torch.cuda.current_stream(dev).cuda_stream
    err = ctypes.create_string_buffer(_ERR_LEN)
    # the temporaries above stay valid for the kernels: anything that reuses their memory is
    # queued on the same stream behind this launch
    if lib.nunchux_attnbwd_pisa_cuda_bwd(ctypes.byref(args), err, _ERR_LEN):
        raise RuntimeError(err.value.decode(errors="replace"))
    return dq, dk, dv


class PisaCudaBackend(BackwardBackend):
    """tcgen05 PiSA backward (D = 128, square, non-causal; sm_100 / sm_103).

    Deterministic by default; with the ``single_pass`` extra ``dq`` is not bit-reproducible.
    """

    name: ClassVar[str] = "pisa_cuda"
    description: ClassVar[str] = "PiSA backward on tcgen05: exact kept chunks + virtual tokens"
    capabilities: ClassVar[Capabilities] = Capabilities(
        arches=frozenset({100, 103}),
        head_dims=frozenset({128}),
        dtypes=frozenset({torch.bfloat16}),
        causal=False,
        sparse=False,
        deterministic=True,
        gqa=False,
        square_only=True,
        extras=frozenset(
            {
                "kept",
                "order",
                "chunk_stats",
                "folded",
                "delta",
                "v_sum",
                "single_pass",
                "density",
                "protected_ranges",
            }
        ),
    )

    @classmethod
    def unavailable_reason(cls) -> str | None:
        """The generic probes, then whether the kernel library loads."""
        return super().unavailable_reason() or library_error()

    def backward(
        self,
        spec: AttnSpec,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        dout: torch.Tensor,
        lse: torch.Tensor,
        *,
        kept: torch.Tensor | None = None,
        order: int = 2,
        chunk_stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        folded: bool = False,
        delta: torch.Tensor | None = None,
        v_sum: bool = False,
        single_pass: bool = False,
        **_gate_kw: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(dq, dk, dv)`` from the forward's ``(out, lse)`` and its keep set.

        ``density`` and ``protected_ranges`` are accepted and ignored (the keep set is
        already decided); ``kept`` is required. ``v_sum`` marks ``chunk_stats[1]`` as the
        chunk sum of v (omni's ``vc``); ``single_pass`` picks the one-pass kernels.
        """
        if kept is None:
            raise ValueError("the pisa_cuda backward needs the keep set: pass kept=...")
        return pisa_cuda_backward(
            q,
            k,
            v,
            out,
            dout,
            lse,
            kept,
            scale=spec.effective_scale,
            order=order,
            chunk_stats=chunk_stats,
            folded=folded,
            delta=delta,
            v_sum=v_sum,
            single_pass=single_pass,
        )
