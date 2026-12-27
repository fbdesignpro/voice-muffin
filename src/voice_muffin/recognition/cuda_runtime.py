# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Locate the pip-installed NVIDIA runtime libraries that CTranslate2 loads at run time.

Source checkouts only. CTranslate2 4.8.1 preloads its own small cuDNN shim on
Windows. The PCM inference path requires the separate CUDA 12 cuBLAS binaries.
Frozen copies instead use a dedicated process and verified absolute paths.
"""

from __future__ import annotations

import importlib
import os
import site
import sys
import sysconfig
from dataclasses import dataclass
from pathlib import Path

# Keep optional developer installations visible for diagnostics.
REQUIRED_NVIDIA_COMPONENTS: tuple[str, ...] = ("cublas",)
NVIDIA_RUNTIME_COMPONENTS = (*REQUIRED_NVIDIA_COMPONENTS, "cudnn", "cuda_nvrtc")
# Windows wheels ship DLLs under ``bin``; Linux wheels ship ``.so`` files under ``lib``.
_LIBRARY_SUBDIR = "bin" if sys.platform == "win32" else "lib"


@dataclass(frozen=True)
class CudaRuntimeStatus:
    """What the process can see of the NVIDIA runtime, for diagnostics and errors."""

    component_dirs: tuple[tuple[str, Path], ...]
    missing_components: tuple[str, ...]
    registered_on_path: bool

    @property
    def complete(self) -> bool:
        return not self.missing_components


def _site_packages_roots() -> tuple[Path, ...]:
    roots: list[Path] = []
    candidates = [sysconfig.get_paths().get("purelib"), *site.getsitepackages()]
    user_site = site.getusersitepackages() if site.ENABLE_USER_SITE else None
    if user_site:
        candidates.append(user_site)
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if path not in roots:
            roots.append(path)
    return tuple(roots)


def nvidia_runtime_directories(
    site_packages: tuple[Path, ...] | None = None,
) -> dict[str, Path]:
    """Map each installed NVIDIA runtime component to its library directory."""

    roots = site_packages if site_packages is not None else _site_packages_roots()
    found: dict[str, Path] = {}
    for root in roots:
        for component in NVIDIA_RUNTIME_COMPONENTS:
            if component in found:
                continue
            directory = root / "nvidia" / component / _LIBRARY_SUBDIR
            if directory.is_dir():
                found[component] = directory
    return found


def prepare_cuda_runtime(
    site_packages: tuple[Path, ...] | None = None,
) -> CudaRuntimeStatus:
    """Prepend the NVIDIA library folders to PATH once so CTranslate2 can find them.

    Only Windows honours a PATH change made after start-up for ``LoadLibrary``
    lookups; on Linux the dynamic loader reads ``LD_LIBRARY_PATH`` at process
    start, so this reports the directories but cannot register them.
    """

    directories = nvidia_runtime_directories(site_packages)
    missing = tuple(
        component for component in REQUIRED_NVIDIA_COMPONENTS if component not in directories
    )
    ordered = tuple(
        (name, directories[name]) for name in NVIDIA_RUNTIME_COMPONENTS if name in directories
    )
    registered = False
    if sys.platform == "win32" and ordered:
        # ``os.add_dll_directory`` is not enough: CTranslate2 calls LoadLibrary
        # with the bare DLL name, which searches PATH but not added directories.
        current = os.environ.get("PATH", "")
        present = {entry for entry in current.split(os.pathsep) if entry}
        additions = [str(path) for _name, path in ordered if str(path) not in present]
        if additions:
            os.environ["PATH"] = os.pathsep.join([*additions, current] if current else additions)
        registered = True
    return CudaRuntimeStatus(ordered, missing, registered)


@dataclass(frozen=True)
class CudaAvailability:
    """Whether Whisper could decode on an NVIDIA GPU here, with a one-line reason."""

    available: bool
    detail: str


def _cuda_device_count() -> int:
    # CTranslate2 links the CUDA runtime statically, so counting devices needs
    # neither cuBLAS nor cuDNN and loads no model.
    ctranslate2 = importlib.import_module("ctranslate2")
    return int(ctranslate2.get_cuda_device_count())


def probe_cuda_acceleration(site_packages: tuple[Path, ...] | None = None) -> CudaAvailability:
    """Check for a GPU and the runtime wheels without loading a model; may take a moment."""

    try:
        count = _cuda_device_count()
    except ImportError:
        return CudaAvailability(False, "Whisper's CTranslate2 runtime is not installed.")
    except Exception as exc:  # noqa: BLE001 - a broken driver must not stop the GUI
        return CudaAvailability(False, f"CUDA could not be queried: {exc}")
    if count < 1:
        return CudaAvailability(False, "No NVIDIA GPU found.")
    directories = nvidia_runtime_directories(site_packages)
    if any(component not in directories for component in REQUIRED_NVIDIA_COMPONENTS):
        return CudaAvailability(False, "The CUDA runtime wheels are not installed.")
    return CudaAvailability(True, "An NVIDIA GPU is available.")


def cuda_setup_hint() -> str:
    """One-line remediation appended to GPU load failures."""

    return (
        "GPU decoding needs the CUDA 12 runtime wheels; install them with "
        "`python -m pip install -e .[whisper-cuda]` and diagnose with "
        "`python -m voice_muffin.devtools.whisper_cuda_check` "
        "(see docs/whisper-gpu-cuda-setup.md)."
    )


__all__ = [
    "NVIDIA_RUNTIME_COMPONENTS",
    "REQUIRED_NVIDIA_COMPONENTS",
    "CudaAvailability",
    "CudaRuntimeStatus",
    "cuda_setup_hint",
    "nvidia_runtime_directories",
    "prepare_cuda_runtime",
    "probe_cuda_acceleration",
]
