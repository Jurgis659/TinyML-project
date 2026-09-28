"""The package imports without any optional dependency and stays cheap to import."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest


def test_import_and_flags():
    import nunchux.attnbwd as a

    assert isinstance(a.HAS_CUDA_EXT, bool)
    assert a.HAS_CUDA_EXT or isinstance(a.EXT_ERROR, str)
    assert callable(a.attention) and callable(a.attention_backward)
    names = [b.name for b in a.list_backends("bwd")]
    assert {"reference", "sdpa", "fa4", "triton", "cuda", "pisa"} <= set(names)


def test_import_does_not_load_kernel_packages():
    code = (
        "import sys, nunchux.attnbwd; "
        "print(sorted(m for m in ('flash_attn', 'triton', 'nunchux.attnbwd._C') "
        "if m in sys.modules))"
    )
    env = dict(os.environ, PYTHON_GIL="0")
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True
    )
    loaded = out.stdout.strip()
    assert loaded in ("[]", "['nunchux.attnbwd._C']"), loaded


def test_require_ext_env_is_honoured():
    from nunchux.attnbwd import _ext

    if _ext.HAS_CUDA_EXT:
        pytest.skip("extension present; the failure branch is not reachable here")
    env = dict(os.environ, PYTHON_GIL="0", NUNCHUX_ATTNBWD_REQUIRE_EXT="1")
    proc = subprocess.run(
        [sys.executable, "-c", "import nunchux.attnbwd"], capture_output=True, text=True, env=env
    )
    assert proc.returncode != 0 and "NUNCHUX_ATTNBWD_REQUIRE_EXT" in proc.stderr
