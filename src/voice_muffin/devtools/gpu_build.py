# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Freeze and inventory the separate Windows Whisper program."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from muffin_whisper.protocol import CRT
from voice_muffin.release_integrity import hash_file, msvc_redist_file


def freeze(
    root: Path, work: Path, vendor: Path, redist: Path, version: str,
    *, version_resource: Path | None = None,
) -> Path:
    from .build_release import analysis_inputs
    from .gpu_rehearsal import report

    work.mkdir(parents=True, exist_ok=True)
    version_file = work / "decoder-version.txt"
    version_file.write_text(version, encoding="utf-8")
    environment = dict(os.environ, VM_MSVC_REDIST_DIR=str(redist),
                       VM_DECODER_VERSION=str(version_file), VM_WHISPER_VENDOR=str(vendor),
                       PYTHONPATH=os.pathsep.join((str(root / "src"), str(vendor))),
                       PYTHONHASHSEED="0")
    # The standalone decoder proof has no Windows release version.
    if version_resource is not None:
        environment["VM_GPU_VERSION_RESOURCE"] = str(version_resource)
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--workpath",
                    str(work / "analysis"), "--distpath", str(work / "dist"),
                    str(root / "packaging/windows/VoiceMuffinGPU.spec")],
                   check=True, cwd=root, env=environment)
    toc = work / "analysis/VoiceMuffinGPU/Analysis-00.toc"
    inputs = analysis_inputs(toc) + analysis_inputs(toc.with_name("COLLECT-00.toc"))
    report(work / "inputs.json", [(n, str(p), k) for n, p, k in inputs])
    for name, source, kind in inputs:
        if name.startswith(("voice_muffin", "ctranslate2")) or "ctranslate2" in source.parts:
            raise ValueError(f"forbidden decoder input: {source}")
        if name.startswith("muffin_whisper") and not source.resolve().is_relative_to(root / "src"):
            raise ValueError(f"decoder source outside snapshot: {source}")
        if kind == "PYMODULE" and name.startswith("faster_whisper") and not (
                source.resolve().is_relative_to(vendor)):
            raise ValueError(f"unpatched faster-whisper: {source}")
    modules = {name for name, _, _ in inputs}
    for required in ("yaml", "numpy", "faster_whisper", "muffin_whisper.engine"):
        if required not in modules:
            raise ValueError(f"missing decoder dependency {required}")
    decoder = work / "dist/decoder"
    for dll in CRT:
        if hash_file(decoder / "_internal" / dll) != hash_file(msvc_redist_file(redist, dll)):
            raise ValueError(f"unreviewed decoder runtime {dll}")
    return decoder
