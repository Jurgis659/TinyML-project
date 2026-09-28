# Copyright (c) 2026 Nunchux AI, Inc. All Rights Reserved.
# Confidential and Proprietary.
"""Verify ``nunchux-attnbwd`` wheel invariants before publishing.

Adapted from nunchux-kernels' scripts/check_wheel.py. A wheel must ship the
``nunchux.attnbwd`` package, must not claim the shared ``nunchux`` namespace
root, must not leak C++/CUDA source or build artifacts, and (unless
``--allow-no-ext``) must carry the compiled ``_C`` extension.

Examples
--------
::

    python scripts/check_wheel.py dist/*.whl
    python scripts/check_wheel.py --allow-no-ext dist/*.whl
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

#: Archive paths that must be present.
REQUIRED: tuple[str, ...] = ("nunchux/attnbwd/__init__.py",)

#: Archive paths that must never ship. ``nunchux`` is a PEP 420 namespace shared
#: with nunchux-kernels; a top-level ``__init__.py`` would shadow the sibling.
FORBIDDEN: tuple[str, ...] = ("nunchux/__init__.py",)

#: Suffixes that signal a C++/CUDA source leak.
SOURCE_SUFFIXES: tuple[str, ...] = (".cu", ".cuh", ".cpp", ".cc", ".cxx", ".h", ".hpp")

#: Build artifacts that do not belong next to the module.
ARTIFACT_SUFFIXES: tuple[str, ...] = (".a", ".lib", ".o", ".obj")


def check_wheel(path: Path, *, allow_no_ext: bool = False) -> list[str]:
    """Return the invariant violations of one wheel (empty when it is valid).

    Parameters
    ----------
    path : pathlib.Path
        The ``.whl`` file.
    allow_no_ext : bool
        Accept a pure-Python wheel without ``nunchux/attnbwd/_C*.so``.
    """
    errors: list[str] = []
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
    name_set = set(names)

    leaked = sorted(n for n in names if "/csrc/" in n or n.endswith(SOURCE_SUFFIXES))
    if leaked:
        errors.append(f"C++/CUDA source leaked into wheel: {leaked}")

    artifacts = sorted(n for n in names if n.endswith(ARTIFACT_SUFFIXES))
    if artifacts:
        errors.append(f"build artifacts leaked into wheel: {artifacts}")

    ext = [n for n in names if n.startswith("nunchux/attnbwd/_C") and n.endswith(".so")]
    if not ext and not allow_no_ext:
        errors.append("no compiled extension nunchux/attnbwd/_C*.so in wheel (use --allow-no-ext)")

    for req in REQUIRED:
        if req not in name_set:
            errors.append(f"missing required file: {req}")
    for forbid in FORBIDDEN:
        if forbid in name_set:
            errors.append(f"forbidden file present (claims the nunchux namespace root): {forbid}")
    return errors


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns the process exit code (0 = every wheel valid)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "wheels", nargs="*", type=Path, help="wheels to check (default: dist/*.whl)"
    )
    parser.add_argument(
        "--allow-no-ext", action="store_true", help="accept a pure-Python wheel without _C*.so"
    )
    args = parser.parse_args(argv)

    wheels = args.wheels or sorted(Path("dist").glob("*.whl"))
    if not wheels:
        print("ERROR: no wheels found (pass paths or build into dist/)", file=sys.stderr)
        return 2

    failed = False
    for wheel in wheels:
        if not wheel.is_file():
            print(f"FAIL {wheel}: not a file", file=sys.stderr)
            failed = True
            continue
        errors = check_wheel(wheel, allow_no_ext=args.allow_no_ext)
        if errors:
            failed = True
            print(f"FAIL {wheel.name}:", file=sys.stderr)
            for err in errors:
                print(f"    - {err}", file=sys.stderr)
        else:
            print(f"OK   {wheel.name}")

    if failed:
        print("\nWheel invariant check FAILED.", file=sys.stderr)
        return 1
    print(f"\nAll {len(wheels)} wheel(s) passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
