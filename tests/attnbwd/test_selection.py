"""Selection logic on the CPU: priority per arch, the reason matrix, explicit names,
env override, context manager, defaults and plugins. Uses fake backends so no kernel
package is imported."""

from __future__ import annotations

import contextlib
from typing import Any, ClassVar

import pytest
import torch

from nunchux.attnbwd import api, registry, select
from nunchux.attnbwd.backends.base import BackwardBackend, Capabilities, ForwardBackend
from nunchux.attnbwd.select import AUTO, BackendSelectionError, candidates, matrix, resolve
from nunchux.attnbwd.spec import AttnSpec


def spec_for(sm: int | None, *, D: int = 128, causal: bool = False, S: int = 1024) -> AttnSpec:
    return AttnSpec(
        batch=1,
        seq_q=S,
        seq_kv=S,
        heads=2,
        heads_kv=2,
        head_dim=D,
        dtype=torch.bfloat16,
        device_type="cuda" if sm is not None else "cpu",
        sm=sm,
        causal=causal,
    )


class _Fake(ForwardBackend, BackwardBackend):
    calls: ClassVar[list[str]] = []

    def forward(self, spec, q, k, v, **kw):  # type: ignore[override]
        self.calls.append(f"{self.name}:fwd")
        return q, torch.zeros(q.shape[0], q.shape[2], q.shape[1])

    def backward(self, spec, q, k, v, out, dout, lse, **kw):  # type: ignore[override]
        self.calls.append(f"{self.name}:bwd")
        return dout, dout, dout


def _make(name: str, **cap: Any) -> type[_Fake]:
    return type(name.title(), (_Fake,), {"name": name, "capabilities": Capabilities(**cap)})


@pytest.fixture
def fake_registry(monkeypatch):
    """Replace the registry with three fakes: blackwell-only, any-cuda, any-device."""
    ctors: dict[str, dict[str, Any]] = {"fwd": {}, "bwd": {}}
    monkeypatch.setattr(registry, "_CTORS", ctors)
    monkeypatch.setattr(registry, "_INSTANCES", {})
    monkeypatch.setattr(registry, "_PLUGINS_LOADED", True)
    fast = _make("fast", arches=frozenset({100, 103}), head_dims=frozenset({128}), causal=False)
    mid = _make("mid", arches=None, deterministic=True)
    slow = _make(
        "slow",
        arches=None,
        device_types=frozenset({"cuda", "cpu"}),
        dtypes=frozenset({torch.bfloat16, torch.float32}),
    )
    for cls in (fast, mid, slow):
        registry.register_backend(cls.name, cls, kinds=("fwd", "bwd"))
    monkeypatch.setitem(
        select.PRIORITY,
        "bwd",
        {
            103: ("fast", "mid", "slow"),
            100: ("fast", "mid", "slow"),
            "cuda": ("mid", "slow"),
            "cpu": ("slow",),
        },
    )
    monkeypatch.setitem(
        select.PRIORITY,
        "fwd",
        {103: ("fast", "slow"), 100: ("fast", "slow"), "cuda": ("slow",), "cpu": ("slow",)},
    )
    _Fake.calls.clear()
    return {"fast": fast, "mid": mid, "slow": slow}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv(api.ENV_BWD, raising=False)
    monkeypatch.delenv(api.ENV_FWD, raising=False)
    monkeypatch.setattr(api, "_DEFAULTS", {"fwd": None, "bwd": None})


def test_auto_prefers_arch_kernel(fake_registry):
    assert resolve(AUTO, spec_for(103), "bwd").name == "fast"
    assert resolve(AUTO, spec_for(100), "bwd").name == "fast"


def test_auto_skips_unsupported_and_reports_reasons(fake_registry):
    # head_dim 64 rules out `fast`; the matrix says why
    assert resolve(AUTO, spec_for(103, D=64), "bwd").name == "mid"
    rows = {r.name: r for r in matrix(spec_for(103, D=64), "bwd")}
    assert rows["fast"].available and "head_dim 64" in rows["fast"].reasons[0]
    assert rows["mid"].supported
    # causal rules out `fast` too
    assert resolve(AUTO, spec_for(103, causal=True), "bwd").name == "mid"


def test_unknown_arch_falls_to_generic_then_cpu(fake_registry):
    assert candidates("bwd", spec_for(89)) == ("mid", "slow")
    assert resolve(AUTO, spec_for(89), "bwd").name == "mid"
    assert candidates("bwd", spec_for(None)) == ("slow",)
    assert resolve(AUTO, spec_for(None), "bwd").name == "slow"


def test_explicit_name_never_falls_back(fake_registry):
    with pytest.raises(BackendSelectionError, match="head_dim 64"):
        resolve("fast", spec_for(103, D=64), "bwd")
    with pytest.raises(BackendSelectionError, match="not registered"):
        resolve("nope", spec_for(103), "bwd")


def test_unavailable_backend_is_a_reason_not_an_exception(fake_registry, monkeypatch):
    fake_registry["fast"].capabilities = Capabilities(
        arches=frozenset({103}), requires=("no_such_module_xyz",)
    )
    rows = {r.name: r for r in matrix(spec_for(103), "bwd")}
    assert not rows["fast"].available and "not installed" in rows["fast"].reasons[0]
    assert resolve(AUTO, spec_for(103), "bwd").name == "mid"


def test_resolution_order_env_default_context(fake_registry, monkeypatch):
    assert api.effective_name(None, "bwd") == AUTO
    monkeypatch.setenv(api.ENV_BWD, "slow")
    assert api.effective_name(None, "bwd") == "slow"
    api.set_default_backend(bwd="mid")
    assert api.effective_name(None, "bwd") == "mid"  # default beats env
    with api.use_backend(bwd="fast"):
        assert api.effective_name(None, "bwd") == "fast"  # context beats default
        with api.use_backend(fwd="slow"):
            assert api.effective_name(None, "bwd") == "fast"  # nesting keeps the outer bwd
            assert api.effective_name(None, "fwd") == "slow"
        assert api.effective_name("slow", "bwd") == "slow"  # argument beats everything
    assert api.effective_name(None, "bwd") == "mid"
    api.set_default_backend(bwd=AUTO)
    assert api.effective_name(None, "bwd") == "slow"  # env again


def test_attention_routes_forward_and_backward(fake_registry):
    q = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)
    k, v = q.clone(), q.clone()
    q.requires_grad_(True)
    spec = spec_for(None)  # CPU tensors -> only `slow` serves the CPU
    out = api.attention(q, k, v)
    out.sum().backward()
    assert _Fake.calls == ["slow:fwd", "slow:bwd"]
    _Fake.calls.clear()
    with api.use_backend(fwd="slow", bwd="slow"):
        api.attention(q, k, v).sum().backward()
    assert _Fake.calls == ["slow:fwd", "slow:bwd"]
    with pytest.raises(BackendSelectionError):
        api.attention(q, k, v, bwd_backend="fast")  # fast cannot run on CPU
    assert spec.device_type == "cpu"


def test_explain_marks_choice(fake_registry):
    q = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)
    text = api.explain(q, q, q, sm=103)
    assert text.splitlines()[1].startswith("-> fast")
    text = api.explain(q, q, q, sm=103, backend="mid")
    assert "-> mid" in text and "-> fast" not in text


def test_plugin_entry_point(fake_registry, monkeypatch):
    plugin = _make("plugin", arches=None)

    class EP:
        name = "plugin"

        def load(self):
            return lambda: registry.register_backend("plugin", plugin, kinds=("bwd",))

    monkeypatch.setattr(registry, "_PLUGINS_LOADED", False)
    monkeypatch.setattr(registry, "entry_points", lambda group: [EP()])
    assert "plugin" in registry.backend_names("bwd")
    assert resolve("plugin", spec_for(103), "bwd").name == "plugin"


def test_list_backends_uses_fakes(fake_registry):
    names = [b.name for b in api.list_backends("bwd")]
    assert names == ["fast", "mid", "slow"]
    with contextlib.suppress(Exception):
        api.list_backends("fwd")
