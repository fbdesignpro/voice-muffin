# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Private end-to-end proof. No recognition shortcuts or developer-site DLLs."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from muffin_whisper.client import clean_environment, discover
from muffin_whisper.probe import EXPECTED, SHA256, SIZE, words
from muffin_whisper.protocol import CRT
from voice_muffin.core.model_catalog import BASE, GPU_RUNTIME, SMALL, File
from voice_muffin.core.model_download import Downloads
from voice_muffin.core.model_integrity import check_file, check_tree

from . import build_release
from .gpu_build import freeze
from .gpu_rehearsal import inspect_wheel, report

_SYSTEM = frozenset(["advapi32", "bcrypt", "bcryptprimitives", "crypt32", "gdi32", "imagehlp", "iphlpapi", "kernel32", "ntdll", "ole32", "oleaut32", "propsys", "psapi", "rpcrt4", "user32", "version", "wintrust", "ws2_32"])


def dependencies(decoder: Path, runtime: Path) -> list[dict[str, str]]:
    """Walk every local PE, including dynamically loaded roots and delay imports."""
    import pefile

    providers = {}
    for root in (decoder, runtime):
        for path in root.rglob("*"):
            if path.suffix.lower() in (".pyd", ".exe", ".dll"):
                name = path.name.lower()
                if name in providers:
                    raise ValueError(f"ambiguous provider: {path}")
                providers[name] = path
    rows = []
    system = Path(os.environ["SystemRoot"]) / "System32"
    for path in providers.values():
        with pefile.PE(str(path), fast_load=True) as pe:
            if pe.FILE_HEADER.Machine != 0x8664:
                raise ValueError(f"expected AMD64: {path}")
            pe.parse_data_directories(directories=[1, 13])
            for kind in ("DIRECTORY_ENTRY_IMPORT", "DIRECTORY_ENTRY_DELAY_IMPORT"):
                for entry in getattr(pe, kind, []):
                    name = entry.dll.decode("ascii").lower()
                    if name.startswith(("api-ms-win-", "ext-ms-win-")):
                        origin = "Windows API set"
                    elif name.removesuffix(".dll") in _SYSTEM:
                        origin = str((system / name).resolve(strict=True))
                    elif name in providers:
                        origin = str(providers[name])
                    else:
                        raise ValueError(f"{path} unresolved {name}")
                    rows.append({"importer": str(path), "kind": kind, "dependency": name, "provider": origin})
    for dll in CRT:
        if providers.get(dll) != decoder / "_internal" / dll:
            raise ValueError(f"missing private {dll}")
    return rows


def _measure(index: int, command: list[str], cwd: Path) -> dict[str, Any]:
    """WDDM can hide per-process counters. Report total sampled use and the idle baseline."""
    query = ["nvidia-smi", "-i", str(index), "--query-gpu=driver_version,memory.used",
             "--format=csv,noheader,nounits"]
    driver, baseline = subprocess.check_output(query, timeout=10, text=True).strip().split(", ")
    with subprocess.Popen([*query, "-lms", "50"], stdout=subprocess.PIPE, text=True) as monitor:
        try:
            run = subprocess.run(command, env=clean_environment(), cwd=cwd, stdout=subprocess.PIPE,
                                 timeout=150, check=True)
        finally:
            monitor.terminate()
            samples, _ = monitor.communicate(timeout=5)
    values = [int(line.split(", ")[1]) for line in samples.splitlines() if ", " in line]
    if not values:
        raise RuntimeError("Missing GPU memory samples")
    evidence: dict[str, Any] = json.loads(run.stdout)
    evidence.update(driver_version=driver, baseline_mib=int(baseline), peak_device_mib=max(values),
                    samples=len(values), client=command[0], executable=command[1],
                    returned_words=[words(r["text"]) for r in evidence["replies"]])
    return evidence


def prove(work: Path, audit: Path, base: Path, small: Path) -> None:
    root = Path(__file__).resolve().parents[3]
    work.mkdir(parents=True, exist_ok=False)
    data: dict[str, Any] = {}
    path = work / "report.json"
    readbacks = json.loads((audit / "report.json").read_bytes())
    download = Downloads(work / "profile", root, GPU_RUNTIME)
    download.store.stage.mkdir(parents=True)
    for index, archive in enumerate(GPU_RUNTIME.archives):
        name = archive.file.name
        reads = [inspect_wheel(audit / folder / name, archive) for folder in ("first", "second")]
        if reads[0] != reads[1] or reads != readbacks[name]:
            raise ValueError(f"audit mismatch: {name}")
        shutil.copyfile(audit / "first" / name, download.store.stage / f"{index}.part")
    sample = root / "src/voice_muffin/probe.pcm"
    check_file(sample, File("probe.pcm", SIZE, SHA256))
    data["sample"] = {"sha256": SHA256, "size": SIZE, "words": EXPECTED}
    build_release.stage_whisper_for_microphone(work)
    version = "private"
    decoder = freeze(root, work, work / build_release._WHISPER_VENDOR,
                     build_release.find_msvc_redist_dir(), version)
    subprocess.run([sys.executable, "-m", "PyInstaller", "--workpath", str(work / "analysis"),
                    "--distpath", str(work / "dist"), "--specpath", str(work),
                    "--paths", str(root / "src"), "--name", "PrivateClient",
                    str(root / "packaging/windows/gpu_client.py")], check=True)
    exe = decoder / "VoiceMuffinGPU.exe"
    client = work / "dist/PrivateClient/PrivateClient.exe"
    with ExitStack() as stack:
        result = download.fetch()
        if not result.lease:
            raise RuntimeError(result)
        lease = stack.enter_context(result.lease)
        data["dependencies"] = dependencies(decoder, lease.path)
        data["negative_checks"] = {}
        for dll in CRT:
            source = decoder / "_internal" / dll
            withheld = source.rename(work / dll)
            try:
                dependencies(decoder, lease.path)
            except ValueError as exc:
                if dll not in str(exc):
                    raise
                data["negative_checks"][dll] = str(exc)
            else:
                raise RuntimeError(f"accepted missing {dll}")
            finally:
                withheld.rename(source)
        print("gpu_dependencies native_members=5 unresolved=0 result=passed", flush=True)
        data["gpu"] = discover(exe)
        report(path, data)
        index = next(d["index"] for d in data["gpu"]["devices"] if d["eligible"])
        for asset, model, name in ((BASE, base, "base.en"), (SMALL, small, "small.en")):
            check_tree(model, asset.files, source=True)
            selection = work / f"{name}.json"
            report(selection, {"runtime": {"path": str(lease.path), "identity": GPU_RUNTIME.identity,
                                                "generation": lease.generation},
                                   "model": {"path": str(model), "identity": asset.identity, "generation": ""},
                                   "model_id": name, "index": index})
            data[name] = _measure(index, [str(client), str(exe), version, str(selection), str(sample)],
                                  client.parent)
            report(path, data)
            replies = data[name]["replies"]
            if len(replies) != 2 or not all(words(r["text"]) == words(EXPECTED) and
                    r["pid"] == data[name]["load"]["pid"] for r in replies):
                raise ValueError(f"speech mismatch {replies}")
            print(f"gpu_proof model_id={name} device=cuda compute_type=float16 "
                  "words=match requests=2 result=passed", flush=True)
        for _ in range(2):
            if download.store.inspect().result != "selected":
                raise ValueError("decoder changed the runtime")
