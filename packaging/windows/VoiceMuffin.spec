# -*- mode: python ; coding: utf-8 -*-
# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from pathlib import Path
import sys
import os

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)
from voice_muffin.release_integrity import MSVC_DLLS, excluded_windows_payload, msvc_redist_file


repo_root = Path(SPECPATH).resolve().parents[1]
source_root = repo_root / "src"
entry_point = source_root / "voice_muffin/platform/windows/portable_entry.py"
python_root = Path(sys.base_prefix)
tcl_root = python_root / "tcl"
python_dlls = python_root / "DLLs"
msvc_redist = Path(os.environ["VM_MSVC_REDIST_DIR"])

datas = [(str(source_root / "voice_muffin/probe.pcm"), "voice_muffin")]
datas += collect_data_files("customtkinter")
datas += collect_data_files("faster_whisper")
datas += collect_data_files("_sounddevice_data", include_py_files=True)
datas += collect_data_files("phonemizer")
datas += collect_data_files("language_tags")
datas += copy_metadata("phonemizer")
datas += copy_metadata("rapidfuzz")
# The build host's Tcl probe can be blocked even though the complete standard
# library is present. Collect the reviewed CPython layout without probing it.
datas += [
    (str(tcl_root / "tcl8.6"), "_tcl_data"),
    (str(tcl_root / "tk8.6"), "_tk_data"),
    (str(tcl_root / "tcl8"), "tcl8"),
]

binaries = []
binaries += collect_dynamic_libs("ctranslate2")
binaries += collect_dynamic_libs("vosk")
binaries += collect_dynamic_libs("_sounddevice_data")
# Analyze the explicit ctypes library too: its MSVC dependencies must be copied
# even on builders where another dependency no longer happens to bring them in.
binaries += [(str(repo_root / "build/phonetics/espeak-ng/libespeak-ng.dll"), "espeak-native")]
binaries += [
    (str(python_dlls / "_tkinter.pyd"), "."),
    (str(python_dlls / "tcl86t.dll"), "."),
    (str(python_dlls / "tk86t.dll"), "."),
]
binaries += [(str(msvc_redist_file(msvc_redist, name)), str(Path(location).parent))
             for name, location in MSVC_DLLS.items()]

hiddenimports = [
    "PIL._tkinter_finder",
    "comtypes",
    "comtypes.client",
    "comtypes.gen.Accessibility",
    "comtypes.gen.UIAutomationClient",
    "comtypes.gen.stdole",
    "faster_whisper",
    "velopack",
    "numpy",
    "pystray._win32",
    "sounddevice",
    "tkinter",
    # Imported only when a model choice is saved to settings.toml (M138).
    "tomlkit",
    "voice_muffin.core.model_download",
    "voice_muffin.platform.windows._hooks_native",
]

# Both libraries select implementations dynamically at runtime.
hiddenimports += collect_submodules("phonemizer")
hiddenimports += collect_submodules("rapidfuzz")

a = Analysis(
    [str(entry_point)],
    pathex=[str(source_root), str(repo_root / "packaging/windows/vendor")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[str(repo_root / "packaging/windows/hooks")],
    hooksconfig={},
    runtime_hooks=[
        str(repo_root / "packaging/windows/runtime_hooks/portable_runtime.py")
    ],
    # Voice Muffin feeds PCM arrays; the staged faster-whisper patch leaves
    # the media imports lazy so the unused FFmpeg stack is not distributed.
    # Voice Muffin endpointing also makes Whisper's optional ONNX VAD unnecessary.
    # Developer tools reach the graph only through optional plugin modules
    # (pydantic.mypy, fsspec.conftest) and huggingface_hub's upload paths.
    excludes=["av", "onnxruntime", "mypy", "pydantic.mypy", "pydantic.v1.mypy", "librt",
              "ast_serialize", "_pytest", "pytest", "py", "hf_xet", "setuptools",
              "pkg_resources", "_distutils_hack"],
    noarchive=False,
    optimize=0,
)
# Avoid arbitrary host DLLs and unneeded GPU/ASIO components. Replace the
# unrenamed CRT and OpenMP libraries with the verified official Redist inputs.
a.binaries = [item for item in a.binaries
              if not excluded_windows_payload(Path(item[0]).name)
              and Path(item[0]).name.casefold() not in MSVC_DLLS
              # Dependency analysis also copies _ext's import to the top level, as the staged
              # package is outside site-packages; ctranslate2/__init__ loads its own copy first.
              and item[0] != "ctranslate2.dll"]
a.binaries += [(str(Path(location)), str(msvc_redist_file(msvc_redist, name)), "BINARY")
               for name, location in MSVC_DLLS.items()]
a.datas = [item for item in a.datas if not excluded_windows_payload(Path(item[0]).name)]
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="VoiceMuffin",
    icon=str(repo_root / "packaging/windows/VoiceMuffin.ico"),
    version=os.environ["VM_VERSION_RESOURCE"],
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    contents_directory="_internal",
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="VoiceMuffin",
)
