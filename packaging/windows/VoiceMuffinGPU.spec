# -*- mode: python ; coding: utf-8 -*-
# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

import os
from pathlib import Path

from voice_muffin.release_integrity import MSVC_DLLS, excluded_windows_payload, msvc_redist_file
from muffin_whisper.protocol import CRT

root = Path(SPECPATH).resolve().parents[1]
redist = Path(os.environ["VM_MSVC_REDIST_DIR"])
# CTranslate2 is intentionally absent from the graph. Include the imports used
# by its external Python package, including the converters imported at startup.
imports = [
    "faster_whisper", "numpy", "yaml", "importlib.resources", "abc", "argparse",
    "asyncio", "collections", "copy", "ctypes", "enum", "gc", "glob", "itertools",
    "json", "logging", "math", "queue", "re", "shutil", "struct", "threading", "typing",
]
a = Analysis(
    [str(root / "src/muffin_whisper/__main__.py")],
    pathex=[str(root / "src"), os.environ["VM_WHISPER_VENDOR"]],
    datas=[(os.environ["VM_DECODER_VERSION"], ".")],
    hiddenimports=imports,
    excludes=["voice_muffin", "ctranslate2", "nvidia", "av", "onnxruntime", "tkinter",
              "phonemizer", "sounddevice", "vosk", "mypy", "pydantic.mypy", "pydantic.v1.mypy",
              "librt", "ast_serialize", "_pytest", "pytest", "py", "hf_xet", "setuptools",
              "pkg_resources", "_distutils_hack"],
)
a.binaries = [entry for entry in a.binaries
              if Path(entry[0]).name.lower() not in MSVC_DLLS
              and not excluded_windows_payload(Path(entry[0]).name)]
a.binaries += [(name, str(msvc_redist_file(redist, name)), "BINARY") for name in CRT]
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="VoiceMuffinGPU",
          version=os.environ.get("VM_GPU_VERSION_RESOURCE"),
          console=True, upx=False, icon=str(root / "packaging/windows/VoiceMuffin.ico"))
coll = COLLECT(exe, a.binaries, a.datas, upx=False, name="decoder")
