# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Windows-only driver, reader and native loader boundary."""

from __future__ import annotations

import ctypes as c
import importlib
import json
import os
import re
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from muffin_whisper.protocol import CRT, Record

_HANDLES: list[Any] = []


def devices() -> Record:
    if sys.platform != "win32":
        raise OSError("Windows only")
    # Driver API discovery works before any external runtime is present.
    try:
        driver = c.WinDLL("nvcuda.dll", winmode=0x800)
    except OSError as exc:
        return {"status": "missing_driver", "detail": str(exc)}
    count, version = c.c_int(), c.c_int()
    code = driver.cuInit(0)
    if code == 100:
        return {"status": "no_device"}
    code = code or driver.cuDriverGetVersion(c.byref(version)) or driver.cuDeviceGetCount(c.byref(count))
    if code:
        return {"status": "initialization_error", "detail": f"CUDA error {code}"}
    adapters = []
    for index in range(count.value):
        dev, major, minor = c.c_int(), c.c_int(), c.c_int()
        name = c.create_string_buffer(256)
        code = (driver.cuDeviceGet(c.byref(dev), index)
                or driver.cuDeviceGetName(name, len(name), dev)
                or driver.cuDeviceComputeCapability(c.byref(major), c.byref(minor), dev))
        if code:
            return {"status": "initialization_error", "detail": f"CUDA device error {code}"}
        adapters.append({"index": index, "name": name.value.decode(), "capability": [major.value, minor.value],
                             "eligible": version.value >= 12000 and major.value >= 7})
    status = "eligible" if any(d["eligible"] for d in adapters) else (
        "incompatible" if adapters else "no_device")
    return {"status": status, "driver": version.value, "devices": adapters}


def _plain(path: Path) -> Path:
    if path.is_symlink() or path.is_junction() or path.resolve(strict=True) != path:
        raise ValueError(f"redirected path {path}")
    return path


def retain(selection: Record, locks: ExitStack, *, managed: bool) -> Path:
    """Take a shared OS reader and verify the parent's concrete generation."""
    if sys.platform != "win32":
        raise OSError("Windows only")
    import msvcrt

    path = _plain(Path(selection["path"]))
    generation = selection["generation"]
    if not re.fullmatch("[0-9a-f]{64}", selection["identity"]):
        raise ValueError("invalid identity")
    if not managed and not generation:
        return path
    if (not re.fullmatch("[0-9a-f]{32}", generation) or path.name != generation
            or path.parent.name != "versions"):
        raise ValueError("invalid generation")
    root = path.parent.parent
    state = root / "state" / generation
    stream = locks.enter_context(_plain(state / "reader.lock").open("rb"))
    kernel = c.WinDLL("kernel32", use_last_error=True)
    handle = c.c_void_p(msvcrt.get_osfhandle(stream.fileno()))
    # Synchronous LockFileEx takes an initially zero OVERLAPPED.
    if not kernel.LockFileEx(handle, 1, 0, 1, 0, c.byref(c.create_string_buffer(32))):
        raise c.WinError(c.get_last_error())
    marker = {"generation": generation, "identity": selection["identity"]}
    if json.loads(_plain(root / "active.json").read_bytes()) != marker:
        raise ValueError("selection changed")
    files = {}
    for item in path.rglob("*"):
        if _plain(item).is_file():
            info = item.stat()
            if info.st_nlink != 1:
                raise ValueError("linked runtime file")
            files[item.relative_to(path).as_posix()] = [
                info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]
    if json.loads(_plain(state / "verified.json").read_bytes()) != dict(**marker, files=files):
        raise ValueError("generation metadata changed")
    return path


def module_path(name: str) -> Path | None:
    if sys.platform != "win32":
        raise OSError("Windows only")
    kernel = c.WinDLL("kernel32", use_last_error=True)
    kernel.GetModuleHandleW.restype = c.c_void_p
    handle = kernel.GetModuleHandleW(name)
    if not handle:
        return None
    buf = c.create_unicode_buffer(32768)
    if not kernel.GetModuleFileNameW(c.c_void_p(handle), buf, len(buf)):
        raise c.WinError(c.get_last_error())
    return Path(buf.value).resolve()


def native(runtime: Path) -> dict[str, Path]:
    return {**{name: runtime / "ctranslate2" / name for name in (
                "ctranslate2.dll", "_ext.cp312-win_amd64.pyd", "libiomp5md.dll")},
            **{name: runtime / "nvidia/cublas/bin" / name for name in (
                "cublasLt64_12.dll", "cublas64_12.dll")}}


def origins(runtime: Path, private: Path | None) -> Record:
    """Prove where native and Python modules loaded from. A source checkout (private None)
    proves only the downloaded runtime; the venv supplies the CRT, Python and other packages."""
    found = {}
    bundled = {n: private / n for n in (*CRT, "python312.dll")} if private else {}
    for name, expected in (native(runtime) | bundled).items():
        actual = module_path(name)
        if actual != expected:
            raise RuntimeError(f"{name}: expected {expected}, loaded {actual}")
        found[name] = str(actual)
    for name, module in tuple(sys.modules.items()):
        if name.split(".")[0] not in {"ctranslate2", "faster_whisper", "numpy", "yaml"}:
            continue
        if not getattr(module, "__file__", None):
            continue
        path = Path(str(module.__file__)).resolve()
        owner = runtime / "ctranslate2" if name.startswith("ctranslate2") else private
        if owner and not path.is_relative_to(owner):
            raise RuntimeError(f"unexpected Python module {name}: {path}")
        if "." not in name:
            found[name] = str(path)
    return found


def activate(runtime: Path, private: Path | None) -> Any:
    """Preload cuBLAS by verified path before importing stock CTranslate2."""
    for folder in ("_rocm_sdk_core", "_rocm_sdk_libraries_custom"):
        if os.path.lexists(runtime / folder / "bin"):
            raise ValueError(f"unexpected ROCm directory: {folder}")
    if "ctranslate2" in sys.modules or any(module_path(name) for name in native(runtime)):
        raise RuntimeError("conflicting runtime already loaded")
    if sys.platform != "win32":
        raise OSError("Windows only")
    kernel = c.WinDLL("kernel32", use_last_error=True)
    if not kernel.SetDllDirectoryW("") or not kernel.SetDefaultDllDirectories(0xC00):
        raise c.WinError(c.get_last_error())
    if private:
        _HANDLES.append(os.add_dll_directory(str(private)))
        for name in CRT:
            _HANDLES.append(c.WinDLL(str(private / name), winmode=0x900))
    for name in ("cublasLt64_12.dll", "cublas64_12.dll"):
        # LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32.
        _HANDLES.append(c.WinDLL(str(native(runtime)[name]), winmode=0x900))
    sys.dont_write_bytecode = True
    if private:
        sys.path.append(str(runtime))
    else:
        # The venv has its own CTranslate2; the downloaded runtime must win.
        sys.path.insert(0, str(runtime))
    for mod in ("yaml", "numpy", "ctranslate2.converters.marian", "ctranslate2.converters.opus_mt"):
        importlib.import_module(mod)
    module = importlib.import_module("faster_whisper")
    origins(runtime, private)
    return module
