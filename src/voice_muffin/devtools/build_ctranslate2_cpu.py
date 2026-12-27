# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build the reviewed CPU-only CTranslate2 wheel used by Windows releases.

The PyPI wheel statically links Intel oneMKL and the NVIDIA CUDA runtime and
ships Intel's OpenMP DLL. Releases instead use this build from the pinned
source archives in ``packaging/windows/third-party-sources.json``: oneDNN as the
only GEMM backend, MSVC OpenMP (``vcomp140.dll``) and no GPU code. The
developer venv keeps the PyPI wheel for CUDA work; ``build_release`` stages
this wheel into the frozen application only.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Any

from voice_muffin.devtools.prepare_release_sources import CACHE, CATALOG, prepare, source_records
from voice_muffin.release_integrity import hash_file

COMPONENT = "ctranslate2-cpu"
OUTPUT = Path("build/release/ctranslate2-cpu")
WHEEL_NAME = "ctranslate2-4.8.1-cp312-cp312-win_amd64.whl"
SOURCE_DATE_EPOCH = "315532800"  # 1980-01-01, the earliest zip timestamp
CTRANSLATE2_ARCHIVE = "CTranslate2-4.8.1.tar.gz"
SUBMODULE_ARCHIVES = {
    "spdlog": "spdlog-76fb40d95455f249bd70824ecfcae7a8f0930fa3.tar.gz",
    "cpu_features": "cpu_features-8a494eb1e158ec2050e5f699a504fbc9b896a43b.tar.gz",
}
ONEDNN_ARCHIVE = "oneDNN-3.1.1.tar.gz"
PYBIND11_ARCHIVE = "pybind11-2.11.1.tar.gz"
# Upstream's v4.8.1 Windows recipe, minus the Intel and CUDA inputs. CMake 4
# needs the policy floor for the older bundled CMake files, as upstream passes.
ONEDNN_OPTIONS = (
    "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DONEDNN_LIBRARY_TYPE=STATIC",
    "-DONEDNN_BUILD_EXAMPLES=OFF",
    "-DONEDNN_BUILD_TESTS=OFF",
    "-DONEDNN_ENABLE_WORKLOAD=INFERENCE",
    "-DONEDNN_ENABLE_PRIMITIVE=CONVOLUTION;REORDER",
    "-DONEDNN_BUILD_GRAPH=OFF",
    "-DONEDNN_CPU_RUNTIME=OMP",
)
CTRANSLATE2_OPTIONS = (
    "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DBUILD_CLI=OFF",
    "-DWITH_MKL=OFF",
    "-DWITH_DNNL=ON",
    "-DWITH_CUDA=OFF",
    "-DWITH_CUDNN=OFF",
    "-DOPENMP_RUNTIME=COMP",
)
ALLOWED_IMPORTS = {"kernel32.dll", "msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll", "vcomp140.dll"}
# Any of these in the library would mean an Intel or NVIDIA input slipped in.
FORBIDDEN_MARKERS = (b"oneMKL", b"MKL_VERBOSE", b"libiomp5", b"nvcuda.dll", b"cublas64", b".nv_fatbin")


def _archives(repo: Path) -> dict[str, Path]:
    names = {record["filename"] for record in source_records(repo / CATALOG)
             if record.get("native_component") == COMPONENT}
    required = {CTRANSLATE2_ARCHIVE, ONEDNN_ARCHIVE, PYBIND11_ARCHIVE, *SUBMODULE_ARCHIVES.values()}
    if names != required:
        raise ValueError(f"catalog {COMPONENT} archives differ: {sorted(names ^ required)}")
    return {name: repo / CACHE / name for name in names}


def _extract(archive: Path, destination: Path) -> Path:
    """Extract a single-root source archive and return its root folder."""
    destination.mkdir(parents=True)
    with tarfile.open(archive) as source:
        source.extractall(destination, filter="data")
    roots = list(destination.iterdir())
    if len(roots) != 1 or not roots[0].is_dir():
        raise ValueError(f"unexpected archive layout: {archive.name}")
    return roots[0]


def _visual_studio() -> Path:
    vswhere = Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")) / (
        "Microsoft Visual Studio/Installer/vswhere.exe")
    result = subprocess.run(
        [str(vswhere), "-latest", "-products", "*", "-requires",
         "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
        check=True, capture_output=True, text=True)
    if not result.stdout.strip():
        raise RuntimeError("Install the Visual Studio x64 C++ build tools")
    return Path(result.stdout.strip())


def msvc_environment(installation: Path) -> dict[str, str]:
    """Return the environment of an x64 Developer Command Prompt."""
    vcvars = installation / "VC/Auxiliary/Build/vcvars64.bat"
    # shell=True wraps the command as cmd /c "...", which keeps the quoted path intact.
    result = subprocess.run(f'"{vcvars}" >nul && set', shell=True, check=True,
                            capture_output=True, text=True)
    environment = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    if "VCToolsVersion" not in environment:
        raise RuntimeError("vcvars64.bat did not initialize the MSVC environment")
    # Hash-based PE timestamps make rebuilds from the same inputs comparable.
    environment.update(CFLAGS="/Brepro", CXXFLAGS="/Brepro", LDFLAGS="/Brepro")
    return environment


def _run(command: list[str], *, cwd: Path, env: dict[str, str], log: Any) -> None:
    # CreateProcess searches the parent's PATH, so resolve tools in the MSVC one.
    search = next((value for key, value in env.items() if key.casefold() == "path"), None)
    executable = shutil.which(command[0], path=search)
    if executable is None:
        raise RuntimeError(f"{command[0]} is not on the Developer Command Prompt PATH")
    log.write(f"\n$ {subprocess.list2cmdline(command)}\n")
    log.flush()
    subprocess.run([executable, *command[1:]], cwd=cwd, env=env, check=True,
                   stdout=log, stderr=subprocess.STDOUT)


def _cmake_project(source: Path, build: Path, install: Path, options: tuple[str, ...], *,
                   env: dict[str, str], log: Any, prefix: Path | None = None) -> None:
    configure = ["cmake", "-S", str(source), "-B", str(build), "-G", "Ninja",
                 f"-DCMAKE_INSTALL_PREFIX={install}", *options]
    if prefix is not None:
        configure.append(f"-DCMAKE_PREFIX_PATH={prefix}")
    _run(configure, cwd=source, env=env, log=log)
    _run(["cmake", "--build", str(build), "--parallel"], cwd=source, env=env, log=log)
    _run(["cmake", "--install", str(build)], cwd=source, env=env, log=log)


def _pe_imports(data: bytes) -> set[str]:
    import pefile

    pe = pefile.PE(data=data, fast_load=True)
    pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"]])
    return {entry.dll.decode().casefold() for entry in getattr(pe, "DIRECTORY_ENTRY_IMPORT", ())}


def verify_wheel(wheel: Path) -> dict[str, str]:
    """Check the wheel holds only CPU-only, Intel- and NVIDIA-free native code."""
    with zipfile.ZipFile(wheel) as archive:
        members = {name: archive.read(name) for name in archive.namelist() if not name.endswith("/")}
    natives = {name for name in members if name.casefold().endswith((".dll", ".pyd"))}
    expected = {"ctranslate2/ctranslate2.dll", "ctranslate2/_ext.cp312-win_amd64.pyd"}
    if natives != expected:
        raise ValueError(f"unexpected native files in the CPU wheel: {sorted(natives ^ expected)}")
    for name in natives:
        imports = {item for item in _pe_imports(members[name])
                   if not item.startswith("api-ms-win-crt-")}
        allowed = ALLOWED_IMPORTS | ({"ctranslate2.dll", "python312.dll"} if name.endswith(".pyd") else set())
        if not imports <= allowed:
            raise ValueError(f"{name} imports unreviewed DLLs: {sorted(imports - allowed)}")
        found = [marker.decode() for marker in FORBIDDEN_MARKERS if marker in members[name]]
        if found:
            raise ValueError(f"{name} contains Intel or NVIDIA markers: {found}")
    import hashlib

    return {name: hashlib.sha256(data).hexdigest() for name, data in sorted(members.items())}


def _smoke_test(wheel: Path, work: Path, vcomp: Path) -> str:
    """Import the built package in a child process and list CPU compute types."""
    smoke = work / "smoke"
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(smoke)
    shutil.copy2(vcomp, smoke / "ctranslate2" / vcomp.name)
    environment = {**os.environ, "PYTHONPATH": str(smoke)}
    probe = (
        "import ctranslate2, pathlib, sys; "
        "assert pathlib.Path(ctranslate2.__file__).resolve().is_relative_to(pathlib.Path(sys.argv[1]).resolve()); "
        "print(ctranslate2.__version__, sorted(ctranslate2.get_supported_compute_types('cpu')))"
    )
    result = subprocess.run([sys.executable, "-c", probe, str(smoke)],
                            env=environment, check=True, capture_output=True, text=True)
    return result.stdout.strip()


def build(repo: Path) -> Path:
    prepare(repo)
    archives = _archives(repo)
    output = repo / OUTPUT
    work = output / "work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    installation = _visual_studio()
    env = msvc_environment(installation)
    from voice_muffin.devtools.build_release import select_msvc_redist_dir
    from voice_muffin.release_integrity import msvc_redist_file

    vcomp = msvc_redist_file(select_msvc_redist_dir(installation), "vcomp140.dll")
    if not vcomp.is_file():
        raise RuntimeError(f"MSVC OpenMP redistributable is missing: {vcomp}")

    ctranslate2 = _extract(archives[CTRANSLATE2_ARCHIVE], work / "src/ctranslate2")
    for name, archive_name in SUBMODULE_ARCHIVES.items():
        # GitHub tag archives leave submodule folders empty; fill them from pins.
        target = ctranslate2 / "third_party" / name
        shutil.rmtree(target)
        shutil.move(_extract(archives[archive_name], work / f"src/{name}"), target)
    onednn = _extract(archives[ONEDNN_ARCHIVE], work / "src/onednn")
    pybind11 = _extract(archives[PYBIND11_ARCHIVE], work / "src/pybind11")

    log_path = output / "ctranslate2-cpu-build.log"
    with log_path.open("w", encoding="utf-8") as log:
        _cmake_project(onednn, work / "onednn-build", work / "onednn-install", ONEDNN_OPTIONS,
                       env=env, log=log)
        _cmake_project(ctranslate2, work / "ct2-build", work / "ct2-install", CTRANSLATE2_OPTIONS,
                       env=env, log=log, prefix=work / "onednn-install")
        python_dir = ctranslate2 / "python"
        shutil.copy2(work / "ct2-install/bin/ctranslate2.dll", python_dir / "ctranslate2")
        shutil.copy2(ctranslate2 / "README.md", python_dir / "README.md")
        # pybind11 is header-only here: its source tree provides get_include().
        # setuptools ignores CFLAGS/LDFLAGS under MSVC, so cl and link read /Brepro from
        # _CL_/_LINK_; SOURCE_DATE_EPOCH fixes the wheel's zip entry times.
        wheel_env = {**env, "CTRANSLATE2_ROOT": str(work / "ct2-install"), "PYTHONPATH": str(pybind11),
                     "DISTUTILS_USE_SDK": "1", "MSSdk": "1", "_CL_": "/Brepro", "_LINK_": "/Brepro",
                     "SOURCE_DATE_EPOCH": SOURCE_DATE_EPOCH}
        _run([sys.executable, "-m", "pip", "wheel", str(python_dir), "--no-deps",
              "--no-build-isolation", "-w", str(work / "dist")], cwd=python_dir, env=wheel_env, log=log)
    built = work / "dist" / WHEEL_NAME
    members = verify_wheel(built)
    smoke = _smoke_test(built, work, vcomp)
    final = output / WHEEL_NAME
    shutil.copy2(built, final)
    receipt: dict[str, Any] = {
        "schema": "voice-muffin.ctranslate2-cpu-build.v1",
        "wheel": {"filename": WHEEL_NAME, "sha256": hash_file(final), "members": members},
        "sources": {name: hash_file(path) for name, path in sorted(archives.items())},
        "onednn_options": list(ONEDNN_OPTIONS),
        "ctranslate2_options": list(CTRANSLATE2_OPTIONS),
        "toolchain": {
            "visual_studio": env.get("VisualStudioVersion"),
            "vc_tools": env.get("VCToolsVersion"),
            "python": platform.python_version(),
            "setuptools": _version("setuptools"),
            "wheel": _version("wheel"),
        },
        "openmp_runtime": {"file": vcomp.name, "sha256": hash_file(vcomp), "redist_dir": str(vcomp.parent)},
        "smoke_test": smoke,
    }
    (output / "ctranslate2-cpu-build.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return final


def _version(name: str) -> str:
    import importlib.metadata

    return importlib.metadata.version(name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    wheel = build(args.repo_root.resolve())
    print(f"CPU-only CTranslate2 wheel: {wheel}")
    print(f"SHA-256: {hash_file(wheel)}  (pin as ctranslate2_cpu_wheel in {CATALOG.as_posix()})")


if __name__ == "__main__":
    main()
