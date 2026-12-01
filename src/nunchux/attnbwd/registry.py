# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Backend registry: name -> lazy constructor, for forward and backward separately.

Registration stores a callable, never a class, so importing this module imports no
kernel package. Third-party packages add backends through the
``nunchux.attnbwd.backends`` entry-point group: each entry point resolves to a
callable that, when called, registers its backends.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable
from importlib.metadata import entry_points
from typing import Literal

from nunchux.attnbwd.backends.base import Backend

Kind = Literal["fwd", "bwd"]

__all__ = ["Kind", "backend_names", "get_backend", "load_plugins", "register_backend"]

_CTORS: dict[Kind, dict[str, Callable[[], Backend]]] = {"fwd": {}, "bwd": {}}
_INSTANCES: dict[tuple[Kind, str], Backend] = {}
_LOCK = threading.Lock()
_PLUGINS_LOADED = False


def register_backend(
    name: str,
    ctor: Callable[[], Backend],
    *,
    kinds: Iterable[Kind] = ("bwd",),
    replace: bool = False,
) -> None:
    """Register ``ctor`` under ``name`` for the given kinds.

    ``ctor`` is called at most once per kind and its result cached. Re-registering an
    existing name raises unless ``replace=True``.
    """
    with _LOCK:
        for kind in kinds:
            table = _CTORS[kind]
            if name in table and not replace:
                raise ValueError(f"backend {name!r} already registered for {kind}")
            table[name] = ctor
            _INSTANCES.pop((kind, name), None)


def backend_names(kind: Kind) -> list[str]:
    """Registered names for ``kind`` in registration order."""
    load_plugins()
    return list(_CTORS[kind])


def get_backend(name: str, kind: Kind) -> Backend:
    """Construct (once) and return the backend ``name`` for ``kind``.

    Raises ``KeyError`` for an unknown name. Construction errors (a missing optional
    dependency inside the constructor) propagate as ``ImportError``/``OSError`` so the
    selector can turn them into a reason.
    """
    load_plugins()
    key = (kind, name)
    inst = _INSTANCES.get(key)
    if inst is not None:
        return inst
    try:
        ctor = _CTORS[kind][name]
    except KeyError:
        raise KeyError(
            f"unknown {kind} backend {name!r}; registered: {sorted(_CTORS[kind])}"
        ) from None
    inst = ctor()
    with _LOCK:
        return _INSTANCES.setdefault(key, inst)


def load_plugins() -> None:
    """Load ``nunchux.attnbwd.backends`` entry points once (errors are reported, not raised)."""
    global _PLUGINS_LOADED  # noqa: PLW0603
    if _PLUGINS_LOADED:
        return
    with _LOCK:
        if _PLUGINS_LOADED:
            return
        _PLUGINS_LOADED = True
    for ep in entry_points(group="nunchux.attnbwd.backends"):
        try:
            ep.load()()
        except Exception as err:  # noqa: BLE001 - a broken plugin must not break the package
            import warnings  # noqa: PLC0415

            warnings.warn(
                f"nunchux.attnbwd plugin {ep.name!r} failed to load: {err!r}", stacklevel=2
            )


# ------------------------------------------------------------- built-ins
# Each constructor imports its module only when first asked for.


def _reference() -> Backend:
    from nunchux.attnbwd.backends.reference import ReferenceBackend  # noqa: PLC0415

    return ReferenceBackend()


def _sdpa() -> Backend:
    from nunchux.attnbwd.backends.sdpa import SdpaBackend  # noqa: PLC0415

    return SdpaBackend()


def _fa4() -> Backend:
    from nunchux.attnbwd.backends.fa4 import FA4Backend  # noqa: PLC0415

    return FA4Backend()


def _triton() -> Backend:
    from nunchux.attnbwd.backends.triton_bwd import TritonBackend  # noqa: PLC0415

    return TritonBackend()


def _cuda() -> Backend:
    from nunchux.attnbwd.backends.cuda import CudaBackend  # noqa: PLC0415

    return CudaBackend()


def _pisa() -> Backend:
    from nunchux.attnbwd.backends.pisa import PisaBackend  # noqa: PLC0415

    return PisaBackend()


def _pisa_triton() -> Backend:
    from nunchux.attnbwd.backends.pisa_triton import PisaTritonBackend  # noqa: PLC0415

    return PisaTritonBackend()


def _pisa_cuda() -> Backend:
    from nunchux.attnbwd.backends.pisa_cuda import PisaCudaBackend  # noqa: PLC0415

    return PisaCudaBackend()


register_backend("reference", _reference, kinds=("fwd", "bwd"))
register_backend("sdpa", _sdpa, kinds=("fwd", "bwd"))
register_backend("fa4", _fa4, kinds=("fwd", "bwd"))
register_backend("triton", _triton, kinds=("bwd",))
register_backend("cuda", _cuda, kinds=("bwd",))
register_backend("pisa", _pisa, kinds=("fwd", "bwd"))
register_backend("pisa_triton", _pisa_triton, kinds=("bwd",))
register_backend("pisa_cuda", _pisa_cuda, kinds=("bwd",))
