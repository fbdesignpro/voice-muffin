# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_CALLBACK_SOURCE = Path("src/voice_muffin/platform/windows/_hooks_callbacks.c")
_CALLBACK_HEADER = Path("src/voice_muffin/platform/windows/_hooks_callbacks.h")


def _build_callback_object() -> tuple[tempfile.TemporaryDirectory[str], Path]:
    build_root = Path("build")
    build_root.mkdir(exist_ok=True)
    temporary = tempfile.TemporaryDirectory(
        prefix="m10-callback-isolation-",
        dir=build_root,
    )
    temporary_root = Path(temporary.name)
    build_temp = temporary_root / "temp"
    build_lib = temporary_root / "lib"
    try:
        subprocess.run(
            [
                sys.executable,
                "setup.py",
                "build_ext",
                "--force",
                "--build-temp",
                str(build_temp),
                "--build-lib",
                str(build_lib),
            ],
            check=True,
        )
        objects = sorted(build_temp.rglob("_hooks_callbacks.obj"))
        if len(objects) != 1:
            raise AssertionError(
                "expected one compiled callback object below "
                f"{build_temp}, found {objects}"
            )
        return temporary, objects[0]
    except BaseException:
        temporary.cleanup()
        raise


def _find_dumpbin() -> Path:
    on_path = shutil.which("dumpbin")
    if on_path is not None:
        return Path(on_path)

    program_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    matches = sorted(
        program_files.glob("Microsoft Visual Studio/*/*/VC/Tools/MSVC/*/bin/Hostx64/x64/dumpbin.exe")
    )
    if not matches:
        raise AssertionError("dumpbin.exe was not found")
    return matches[-1]


def main() -> None:
    source = _CALLBACK_SOURCE.read_text(encoding="utf-8")
    header = _CALLBACK_HEADER.read_text(encoding="utf-8")
    assert "Python.h" not in source
    assert "Python.h" not in header
    assert "PyObject" not in source
    assert "PyObject" not in header

    if sys.platform != "win32":
        print("M10 callback sources have no CPython dependency; object check is Windows-only")
        return

    temporary, callback_object = _build_callback_object()
    try:
        result = subprocess.run(
            [str(_find_dumpbin()), "/symbols", str(callback_object)],
            check=True,
            capture_output=True,
            text=True,
            errors="replace",
        )
        forbidden = re.compile(r"(?:__imp_)?Py[A-Z_]|PyObject|[Pp]ython3")
        matches = sorted(set(forbidden.findall(result.stdout)))
        assert not matches, f"callback object depends on CPython symbols: {matches}"
    finally:
        temporary.cleanup()
    print("M10 callback translation unit has no CPython symbol dependency")


if __name__ == "__main__":
    main()
