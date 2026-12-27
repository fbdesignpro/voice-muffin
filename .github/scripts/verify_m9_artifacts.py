# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import argparse
import importlib
import importlib.util
import tarfile
import zipfile
from email.parser import BytesParser
from pathlib import Path

from voice_muffin.core.config import ContextConfig
from voice_muffin.platform.windows.executor import WindowsBackend

_NATIVE_MODULE = "voice_muffin.platform.windows._hooks_native"
_NATIVE_WHEEL_PREFIX = "voice_muffin/platform/windows/_hooks_native."
_SDIST_REQUIRED = (
    ".vsconfig",
    "MANIFEST.in",
    "config/directives/en-US.yaml",
    "pyproject.toml",
    "setup.py",
    "src/voice_muffin/py.typed",
    "src/voice_muffin/platform/windows/_hooks_callbacks.c",
    "src/voice_muffin/platform/windows/_hooks_callbacks.h",
    "src/voice_muffin/platform/windows/_hooks_native.c",
    "src/voice_muffin/platform/windows/_hooks_native.pyi",
)
_WHEEL_REQUIRED = (
    "voice_muffin/py.typed",
    "voice_muffin/platform/windows/_hooks_native.pyi",
)
_WHEEL_DATA_REQUIRED = ("config/directives/en-US.yaml",)
_PROJECT_LICENSE = Path(__file__).resolve().parents[2] / "LICENSE"


def _one_artifact(dist_dir: Path, pattern: str) -> Path:
    matches = sorted(dist_dir.glob(pattern))
    if len(matches) != 1:
        raise AssertionError(
            f"expected exactly one {pattern!r} artifact in {dist_dir}, found {matches}"
        )
    return matches[0]


def _contains_sdist_path(names: set[str], required: str) -> bool:
    return any(name == required or name.endswith(f"/{required}") for name in names)


def _verify_runtime(*, expect_native: bool) -> None:
    backend = WindowsBackend(context_config=ContextConfig())
    assert backend.info().can_validate_active_window
    assert backend.info().supports_invalidation_hooks

    native_spec = importlib.util.find_spec(_NATIVE_MODULE)
    if expect_native:
        assert native_spec is not None, "the native-required job silently fell back to Python"
        native = importlib.import_module(_NATIVE_MODULE)
        handle = native.create_pump(1)
        native.stop(handle)
        assert native.wait_ready(handle, 0) == native.READY_STOPPED
    else:
        assert native_spec is None, "the pure-Python job unexpectedly contains the native module"


def _verify_model_files(names: set[str]) -> None:
    for module in ("model_catalog", "model_download", "model_store"):
        assert _contains_sdist_path(names, f"voice_muffin/core/{module}.py")
    unexpected = {name for name in names if name.endswith(
        (".whl", ".pyc", "model.bin", "model_fixture.py", "model_tls_check.py"))
        or "/.cache/" in name or "/.managed/" in name}
    assert not unexpected, f"model preparation files in artifact: {unexpected}"


def _verify_sdist(dist_dir: Path) -> None:
    sdist = _one_artifact(dist_dir, "*.tar.gz")
    with tarfile.open(sdist, mode="r:gz") as archive:
        names = {name.replace("\\", "/") for name in archive.getnames()}
        root, = {name.split("/", 1)[0] for name in names}
        license_file = archive.extractfile(f"{root}/LICENSE")
        assert license_file is not None
        with license_file:
            assert license_file.read() == _PROJECT_LICENSE.read_bytes()

    _verify_model_files(names)
    missing = [path for path in _SDIST_REQUIRED if not _contains_sdist_path(names, path)]
    assert not missing, f"{sdist.name} is missing required files: {missing}"


def _verify_wheel(dist_dir: Path, *, expect_native: bool) -> None:
    wheel = _one_artifact(dist_dir, "*.whl")
    with zipfile.ZipFile(wheel) as archive:
        names = {name.replace("\\", "/") for name in archive.namelist()}
        metadata_file, = [name for name in names if name.endswith(".dist-info/METADATA")]
        metadata = BytesParser().parsebytes(archive.read(metadata_file))
        # The chosen SPDX grant must survive setuptools metadata generation.
        assert metadata["License-Expression"] == "GPL-3.0-or-later"
        assert "LICENSE" in metadata.get_all("License-File", [])
        license_path = metadata_file.removesuffix("METADATA") + "licenses/LICENSE"
        assert archive.read(license_path) == _PROJECT_LICENSE.read_bytes()

    _verify_model_files(names)
    missing = [path for path in _WHEEL_REQUIRED if path not in names]
    assert not missing, f"{wheel.name} is missing required files: {missing}"
    missing_data = [
        path for path in _WHEEL_DATA_REQUIRED if not _contains_sdist_path(names, path)
    ]
    assert not missing_data, f"{wheel.name} is missing required data files: {missing_data}"

    native_binaries = {
        name
        for name in names
        if name.startswith(_NATIVE_WHEEL_PREFIX) and name.endswith((".pyd", ".so"))
    }
    if expect_native:
        assert native_binaries, f"{wheel.name} silently omitted the native extension"
    else:
        assert not native_binaries, f"{wheel.name} unexpectedly contains {native_binaries}"
        assert wheel.name.endswith("-py3-none-any.whl"), (
            f"pure-Python wheel has an unexpected platform tag: {wheel.name}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Phase 2B M10 runtime and artifacts")
    parser.add_argument("--dist-dir", type=Path, default=Path("dist"))
    parser.add_argument("--expect-native", action="store_true")
    args = parser.parse_args()

    _verify_runtime(expect_native=args.expect_native)
    _verify_sdist(args.dist_dir)
    _verify_wheel(args.dist_dir, expect_native=args.expect_native)

    build_kind = "native Windows" if args.expect_native else "pure Python"
    print(f"M10 {build_kind} runtime and artifacts verified")


if __name__ == "__main__":
    main()
