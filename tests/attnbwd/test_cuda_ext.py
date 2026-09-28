"""The compiled extension: build metadata, bwd_preprocess, mxfp8_decode, opcheck, torch.compile.

Skipped as a whole without a CUDA device or without ``nunchux.attnbwd._C``.
"""

from __future__ import annotations

import pytest
import torch

from tests.conftest import requires_cuda, requires_ext

pytestmark = [pytest.mark.gpu, pytest.mark.cuda_ext, requires_cuda, requires_ext()]

PREPROCESS_SHAPES = [(2, 128, 4, 64), (1, 2091, 3, 128), (2, 4224, 4, 128)]


def _ops():
    from nunchux.attnbwd import ops

    return ops


def _ext():
    from nunchux.attnbwd import _ext

    return _ext.get_ext()


def _preprocess_ref(o: torch.Tensor, dout: torch.Tensor) -> torch.Tensor:
    return (o.float() * dout.float()).sum(-1).permute(0, 2, 1)


def _pow2(scales: torch.Tensor) -> torch.Tensor:
    """``2^(scales - 127)`` as exact fp32 bit patterns (ue8m0: 0 -> 2^-127, 255 -> NaN)."""
    e = scales.to(torch.int32)
    bits = torch.where(e == 0, 0x00400000, torch.where(e == 255, 0x7FC00000, e << 23))
    return bits.view(torch.float32)


def _decode_ref(codes, scales, out_dtype, axis):
    """Pure-torch decode: ``codes.view(float8_e4m3fn).float() * 2^(scales - 127)``."""
    cm = codes.movedim(axis, -1)
    sm = scales.movedim(axis, -1)
    x = cm.contiguous().view(torch.float8_e4m3fn).float()
    factor = _pow2(sm).repeat_interleave(32, dim=-1)
    return (x * factor).to(out_dtype).movedim(-1, axis)


def _tol(dtype: torch.dtype) -> float:
    return 1e-5 if dtype == torch.float32 else 1e-4


# ----------------------------------------------------------------------------- metadata
def test_build_info_and_cuda_sm():
    ext = _ext()
    ops = _ops()
    info = ext.build_info()
    assert {"torch", "cuda_archs", "nvcc", "cxx11_abi"} <= set(info)
    assert info["torch"].split("+")[0] == torch.__version__.split("+")[0]
    assert info["cxx11_abi"] == bool(torch._C._GLIBCXX_USE_CXX11_ABI)
    assert info["cuda_archs"] and info["cuda_archs"] != "OFF"
    major, minor = torch.cuda.get_device_capability()
    assert ext.cuda_sm() == major * 100 + minor * 10 == ops.cuda_sm()


def test_compiled_archs_contains_running_arch():
    archs = _ops().compiled_archs()
    assert archs and all(isinstance(a, str) for a in archs)
    major, minor = torch.cuda.get_device_capability()
    assert str(major * 10 + minor) in {a.rstrip("a") for a in archs}, archs


def test_dtype_table_matches_extension():
    ops = _ops()
    assert ops._dtype_to_int(torch.bfloat16) == 15
    assert ops._dtype_to_int(torch.float32) == 6
    with pytest.raises(TypeError):
        ops._dtype_to_int(torch.float16)


# ----------------------------------------------------------------------------- preprocess
@pytest.mark.parametrize("shape", PREPROCESS_SHAPES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_bwd_preprocess(shape, dtype):
    g = torch.Generator(device="cuda").manual_seed(0)
    o = torch.randn(shape, device="cuda", generator=g).to(dtype)
    dout = torch.randn(shape, device="cuda", generator=g).to(dtype)
    got = _ops().bwd_preprocess(o, dout)
    B, S, H, _ = shape
    assert got.shape == (B, H, S) and got.dtype == torch.float32
    torch.testing.assert_close(got, _preprocess_ref(o, dout), atol=_tol(dtype), rtol=_tol(dtype))


def test_bwd_preprocess_fp16():
    o = torch.randn(2, 96, 2, 64, device="cuda").half()
    dout = torch.randn(2, 96, 2, 64, device="cuda").half()
    torch.testing.assert_close(
        _ops().bwd_preprocess(o, dout), _preprocess_ref(o, dout), atol=1e-4, rtol=1e-4
    )


def test_bwd_preprocess_noncontiguous_inputs():
    """Transposed views (shared strides), mismatched strides, and a strided last dim."""
    ops = _ops()
    B, S, H, D = 2, 64, 4, 64
    o_bhsd = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
    d_bhsd = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
    o, dout = o_bhsd.transpose(1, 2), d_bhsd.transpose(1, 2)
    assert not o.is_contiguous() and o.stride(3) == 1
    torch.testing.assert_close(
        ops.bwd_preprocess(o, dout), _preprocess_ref(o, dout), atol=1e-4, rtol=1e-4
    )

    # Different layouts for o and dout.
    torch.testing.assert_close(
        ops.bwd_preprocess(o, dout.contiguous()), _preprocess_ref(o, dout), atol=1e-4, rtol=1e-4
    )

    # Last dim strided: the binding copies to contiguous.
    o2, d2 = o_bhsd.transpose(1, 2)[..., ::2], d_bhsd.transpose(1, 2)[..., ::2]
    assert o2.stride(3) == 2
    torch.testing.assert_close(
        ops.bwd_preprocess(o2, d2), _preprocess_ref(o2, d2), atol=1e-4, rtol=1e-4
    )


def test_bwd_preprocess_rejects_bad_inputs():
    ops = _ops()
    o = torch.randn(2, 8, 2, 16, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="same shape"):
        ops.bwd_preprocess(o, o[:, :4])
    with pytest.raises(RuntimeError, match="same dtype"):
        ops.bwd_preprocess(o, o.float())
    with pytest.raises(RuntimeError, match=r"\[B, S, H, D\]"):
        ops.bwd_preprocess(o[0], o[0])
    with pytest.raises(RuntimeError, match="dtype must be"):
        ops.bwd_preprocess(o.double(), o.double())


# ----------------------------------------------------------------------------- mxfp8
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("axis", [-1, 1])
def test_mxfp8_decode_bit_exact(out_dtype, axis):
    ops = _ops()
    g = torch.Generator(device="cuda").manual_seed(1)
    # Wide dynamic range across blocks so the scale bytes cover many exponents.
    x = torch.randn(2, 64, 4, 128, device="cuda", generator=g)
    x = x * torch.exp2(torch.randint(-20, 20, (2, 64, 4, 1), device="cuda", generator=g).float())
    codes, scales = ops.mxfp8_encode(x, axis=axis)
    assert codes.dtype == torch.uint8 and scales.dtype == torch.uint8
    expected_scales = list(x.shape)
    expected_scales[axis] //= 32
    assert codes.shape == x.shape and list(scales.shape) == expected_scales

    got = ops.mxfp8_decode(codes, scales, out_dtype=out_dtype, axis=axis)
    ref = _decode_ref(codes, scales, out_dtype, axis)
    assert got.shape == x.shape and got.dtype == out_dtype
    assert torch.equal(got, ref)
    # The round trip is a faithful e4m3 quantisation of x (sanity on the encoder).
    assert torch.nn.functional.cosine_similarity(got.float().flatten(), x.flatten(), dim=0) > 0.999


def test_mxfp8_decode_all_codes_and_scales():
    """Every e4m3 byte except the NaNs, against every finite ue8m0 scale byte (1..254)."""
    ops = _ops()
    finite = [b for b in range(256) if b not in (0x7F, 0xFF)]
    codes = torch.tensor(
        finite * 8, dtype=torch.uint8, device="cuda"
    )  # 254 * 8 = 2032 = 63.5 * 32
    codes = codes[: (codes.numel() // 32) * 32].reshape(1, -1)
    n_blocks = codes.shape[-1] // 32
    scales = torch.arange(1, 1 + n_blocks, dtype=torch.uint8, device="cuda").reshape(1, -1) + 96
    for out_dtype in (torch.float32, torch.bfloat16):
        got = ops.mxfp8_decode(codes, scales, out_dtype=out_dtype)
        assert torch.equal(got, _decode_ref(codes, scales, out_dtype, -1))


def test_mxfp8_decode_rejects_bad_inputs():
    ops = _ops()
    codes = torch.zeros(4, 64, dtype=torch.uint8, device="cuda")
    scales = torch.zeros(4, 2, dtype=torch.uint8, device="cuda")
    with pytest.raises(RuntimeError, match="multiple of 32"):
        torch.ops.nunchux_attnbwd.mxfp8_decode(codes[:, :48], scales, 6)
    with pytest.raises(RuntimeError, match="numel"):
        torch.ops.nunchux_attnbwd.mxfp8_decode(codes, scales[:, :1], 6)
    with pytest.raises(RuntimeError, match="out_dtype"):
        torch.ops.nunchux_attnbwd.mxfp8_decode(codes, scales, 5)
    with pytest.raises(TypeError):
        ops.mxfp8_decode(codes, scales, out_dtype=torch.float16)


# ----------------------------------------------------------------------------- torch plumbing
def _small_inputs():
    g = torch.Generator(device="cuda").manual_seed(2)
    o = torch.randn(2, 32, 2, 64, device="cuda", generator=g, dtype=torch.bfloat16)
    dout = torch.randn(2, 32, 2, 64, device="cuda", generator=g, dtype=torch.bfloat16)
    codes, scales = _ops().mxfp8_encode(torch.randn(4, 128, device="cuda", generator=g))
    return o, dout, codes, scales


def test_opcheck():
    o, dout, codes, scales = _small_inputs()
    torch.library.opcheck(torch.ops.nunchux_attnbwd.bwd_preprocess, (o, dout))
    torch.library.opcheck(torch.ops.nunchux_attnbwd.mxfp8_decode, (codes, scales, 15))
    torch.library.opcheck(torch.ops.nunchux_attnbwd.mxfp8_decode, (codes, scales, 6))


def test_torch_compile_fullgraph():
    pytest.importorskip("triton")
    o, dout, codes, scales = _small_inputs()

    def fn(o, dout, codes, scales):
        delta = torch.ops.nunchux_attnbwd.bwd_preprocess(o, dout)
        y = torch.ops.nunchux_attnbwd.mxfp8_decode(codes, scales, 15)
        return delta * 2.0, y + 1.0

    eager = fn(o, dout, codes, scales)
    try:
        compiled = torch.compile(fn, fullgraph=True)(o, dout, codes, scales)
    except RuntimeError as err:  # dynamo does not support every interpreter build
        if "Python" in str(err) and "not supported" in str(err):
            pytest.skip(f"torch.compile unavailable here: {err}")
        raise
    assert torch.equal(compiled[0], eager[0])
    assert torch.equal(compiled[1], eager[1])
