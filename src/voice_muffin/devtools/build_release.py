# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import chdir, contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from typing import Any

from voice_muffin.core import model_catalog
from voice_muffin.core.model_integrity import check_tree, plain
from voice_muffin.devtools.release_artifacts import (
    FEED,
    RECEIPT,
    Github,
    artifact_names,
    current_feed,
    file_record,
    normalized_repo,
    package_metadata,
    package_name,
    read_json,
    require_vpk,
    run_vpk,
    validate_assets,
    write_json,
)
from voice_muffin.devtools.release_disclosure import PUBLIC_GUIDES, check_bundle
from voice_muffin.gui.assets import REFERENCE_SHEET_ASSETS
from voice_muffin.gui.fonts import GUI_FONT_ASSETS
from voice_muffin.release_identity import (
    AUTHOR,
    CHANNEL,
    COPYRIGHT,
    PACK_ID,
    UPDATE_URL,
    VELOPACK_VERSION,
)
from voice_muffin.release_integrity import (
    MSVC_DLLS,
    decoder_record,
    hash_tree,
    msvc_redist_file,
    verify_build_manifest,
)
from voice_muffin.release_integrity import hash_file as _file_sha256

_PYINSTALLER_VERSION = "6.22.2"
_HOOKS_CONTRIB_VERSION = "2026.6"
_FASTER_WHISPER_VERSION = "1.2.1"
_WHISPER_VENDOR = Path("packaging/windows/vendor")
# The reviewed CPU-only CTranslate2 package is staged beside faster-whisper so
# PYTHONPATH selects it ahead of the developer venv's CUDA-capable PyPI wheel.
_CTRANSLATE2_VENDOR = _WHISPER_VENDOR / "ctranslate2"
_CTRANSLATE2_OWNER = "CTranslate2 4.8.1 CPU-only source build (reviewed wheel)"
_PORTABLE_QUALITY_MODEL = "whisper-base"
_PORTABLE_WHISPER_DEVICE = "cpu"
_PORTABLE_WHISPER_COMPUTE_TYPE = "int8"
_VOSK_MODEL = Path("models/vosk/vosk-model-small-en-us-0.15")
_WHISPER_MODEL = Path("models/whisper/base.en")
_TOML_TABLE = re.compile(r"^\s*\[([^]]+)]\s*(?:#.*)?(?:\r?\n)?$")
_WHISPER_RUNTIME_SETTING = re.compile(
    r"^(?P<prefix>\s*(?P<key>device|compute_type)\s*=\s*)"
    r"(?P<quote>['\"])(?P<value>[^'\"]*)(?P=quote)"
    r"(?P<suffix>\s*(?:#.*)?)(?P<newline>\r?\n)?$"
)
_QUALITY_MODEL_SETTING = re.compile(
    r"^(?P<prefix>\s*quality_model\s*=\s*)"
    r"(?P<value>\"(?:[^\"\\]|\\.)*\"|'[^']*')"
    r"(?P<suffix>\s*(?:#.*)?)(?P<newline>\r\n|\n|\r)?$"
)
_CONFIG_FILES = tuple(
    Path(path)
    for path in (
        "config/default.toml",
        "config/show-badge.png",
        "config/applications/applications.yaml",
        "config/commands/apps.google_sheets.yaml",
        "config/commands/core.editing.yaml",
        "config/commands/core.grid_show.yaml",
        "config/commands/core.meta.yaml",
        "config/commands/core.navigation.yaml",
        "config/commands/core.selection.yaml",
        "config/commands/core.text.yaml",
        "config/commands/core.windows.yaml",
        # Optional development packs are not public release inputs pending review.
        "config/directives/en-US.yaml",
        "config/insertion/context-rules.yaml",
        "config/recognition/casing.en-US.yaml",
        "config/transcription/base.en-US.yaml",
        "config/transcription/homophones.en-US.yaml",
        "config/transcription/numbers.en-US.yaml",
        "config/transcription/phone-distances.en-US.yaml",
        "config/transcription/punctuation/brackets.en-US.yaml",
        "config/transcription/punctuation/quotes.en-US.yaml",
        "config/transcription/punctuation/sentence.en-US.yaml",
        "config/transcription/punctuation/spacing.en-US.yaml",
        "config/transcription/punctuation/symbols.en-US.yaml",
        "config/transcription/replacements/abbreviations.en-US.yaml",
        "config/transcription/replacements/programming.en-US.yaml",
        "config/transcription/sound-alikes.en-US.txt",
        "config/transcription/stopwords.en-US.txt",
        "config/transcription/word-frequencies.en-US.txt",
    )
)
_FONT_FILES = (
    Path("fonts/ProggyTiny.ttf"),
    Path("fonts/ProggyTiny-LICENSE.txt"),
    Path("fonts/NotoSansVM-Regular.ttf"),
    Path("fonts/NotoSans-LICENSE.txt"),
    Path("fonts/NotoSans-SOURCE.txt"),
    *GUI_FONT_ASSETS,
)
_EXTERNAL_FILES = (*_CONFIG_FILES, *_FONT_FILES, *REFERENCE_SHEET_ASSETS, Path("LICENSE"))
_FORBIDDEN_RELATIVE_PATHS = tuple(
    Path(path)
    for path in (
        "config/commands/optional",
        "config/commands/port_manifest.yaml",
        "config/whisper.toml",
        "config/whisper-small.toml",
        "config/benchmark-recording.toml",
        "config/show-badge.png~",
        "models/vosk/vosk-model-en-us-0.22",
        "models/whisper/small.en",
    )
)
_IGNORED_MODEL_NAMES = {".cache", "__pycache__"}
# The package root holds the only version literal; pyproject.toml reads it.
_VERSION_FILE = Path("src/voice_muffin/__init__.py")
_VERSION_ASSIGNMENT = re.compile(
    r"^(?P<prefix>__version__\s*=\s*)(?P<quote>['\"])(?P<value>[^'\"]*)(?P=quote)"
    r"(?P<suffix>[^\r\n]*)(?P<newline>\r?\n)?$"
)
_RELEASE_VERSION = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class BuildIdentity:
    version: str
    commit: str
    short_commit: str
    dirty: bool
    built_at: datetime
    tag: str | None = None

    @property
    def stable(self) -> bool:
        return not self.dirty and self.tag == f"v{self.version}"

    @property
    def pack_version(self) -> str:
        if self.stable:
            return self.version
        stamp = self.built_at.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
        return f"{self.version}-dev.{stamp}"


def pe_version(version: str) -> tuple[int, int, int, int]:
    parts = tuple(int(part) for part in version.split("."))
    if len(parts) != 3 or any(not 0 <= part <= 65535 for part in parts):
        raise ValueError("Windows version components must fit unsigned 16-bit words")
    return parts[0], parts[1], parts[2], 0


def safe_remove(path: Path, *, allowed_root: Path) -> None:
    """Remove one exact child without permitting cleanup to escape its build root."""

    resolved_root = allowed_root.resolve()
    resolved_path = path.resolve()
    if resolved_path == resolved_root or not resolved_path.is_relative_to(resolved_root):
        raise ValueError(f"refusing to remove {resolved_path}; allowed root is {resolved_root}")
    if not path.exists() and not path.is_symlink():
        return
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def _git(repo_root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _version_line(text: str) -> tuple[list[str], int, re.Match[str]]:
    lines = text.splitlines(keepends=True)
    matches = [
        (index, match)
        for index, line in enumerate(lines)
        if (match := _VERSION_ASSIGNMENT.match(line)) is not None
    ]
    if len(matches) != 1:
        raise ValueError(
            f"{_VERSION_FILE.as_posix()} must contain exactly one __version__ assignment"
        )
    index, match = matches[0]
    return lines, index, match


def read_source_version(text: str) -> str:
    """Parse the package __version__ literal and require MAJOR.MINOR.PATCH."""

    _lines, _index, match = _version_line(text)
    version = match.group("value")
    if _RELEASE_VERSION.match(version) is None:
        raise ValueError(
            f"{_VERSION_FILE.as_posix()} __version__ must be MAJOR.MINOR.PATCH, got {version!r}"
        )
    return version


def _worktree_dirty(repo_root: Path) -> bool:
    return bool(_git(repo_root, "status", "--porcelain", "--untracked-files=normal"))


def read_build_identity(
    repo_root: Path,
    *,
    built_at: datetime | None = None,
) -> BuildIdentity:
    version_text = (repo_root / _VERSION_FILE).read_bytes().decode("utf-8")
    version = read_source_version(version_text)
    commit = _git(repo_root, "rev-parse", "HEAD")
    short_commit = _git(repo_root, "rev-parse", "--short=8", "HEAD")
    pe_version(version)
    dirty = _worktree_dirty(repo_root)
    tags = _git(repo_root, "tag", "--points-at", "HEAD").splitlines()
    tag = f"v{version}" if f"v{version}" in tags else (tags[0] if len(tags) == 1 else None)
    return BuildIdentity(
        version=version,
        commit=commit,
        short_commit=short_commit,
        dirty=dirty,
        built_at=built_at or datetime.now(UTC),
        tag=tag,
    )


def _require_path(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"missing {description}: {path}")


def _distribution_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            "portable build tooling is not installed; run "
            '.\\.venv\\Scripts\\python.exe -m pip install -e ".[whisper,release]"'
        ) from exc


@contextmanager
def isolated_profile() -> Iterator[Path]:
    from voice_muffin.core.user_data import release_data_lock

    with tempfile.TemporaryDirectory(prefix="vm-build-profile-") as temp:
        previous = os.environ.get("LOCALAPPDATA")
        os.environ["LOCALAPPDATA"] = temp
        try:
            yield Path(temp)
        finally:
            release_data_lock()
            if previous is None:
                os.environ.pop("LOCALAPPDATA", None)
            else:
                os.environ["LOCALAPPDATA"] = previous


def _validate_portable_source_config(repo_root: Path) -> None:
    from voice_muffin.core.config import load_config

    with isolated_profile() as profile, chdir(repo_root):
        config = load_config(repo_root / "config/default.toml",
                             punctuation_data_dir=Path(profile) / "punctuation",
                             command_data_dir=Path(profile) / "commands")
    actual = (
        config.models.vosk_small_path,
        config.models.whisper_base_path,
    )
    expected = (
        _VOSK_MODEL.as_posix(),
        _WHISPER_MODEL.as_posix(),
    )
    if actual != expected:
        raise ValueError(
            f"config/default.toml portable model paths differ: {actual!r}"
        )


def _validate_packaged_config(bundle_root: Path) -> None:
    from voice_muffin.core.config import load_settings

    with isolated_profile() as profile, chdir(bundle_root):
        settings = load_settings(bundle_root / "config/default.toml",
                             punctuation_data_dir=Path(profile) / "punctuation",
                             command_data_dir=Path(profile) / "commands")
    config = settings.config
    if settings.acceleration.enabled or settings.acceleration.accepted_offer is not None:
        raise ValueError("packaged config contains acceleration consent")
    actual = (
        config.models.quality_model,
        config.models.selected_definition.provider_id,
        config.models.selected_path,
        config.models.vosk_small_path,
        config.whisper.device,
        config.whisper.compute_type,
    )
    expected = (
        _PORTABLE_QUALITY_MODEL,
        "whisper",
        _WHISPER_MODEL.as_posix(),
        _VOSK_MODEL.as_posix(),
        _PORTABLE_WHISPER_DEVICE,
        _PORTABLE_WHISPER_COMPUTE_TYPE,
    )
    if actual != expected:
        raise ValueError(f"packaged config settings differ: {actual!r}")


def _validate_uia_codegen() -> None:
    """Generate and validate the exact comtypes UIA modules before freezing them."""

    from voice_muffin.platform.windows.uia import ComtypesLoader

    result = ComtypesLoader().preload()
    if not result.available:
        raise RuntimeError(result.diagnostic or "comtypes UIA preload failed")


def preflight(repo_root: Path) -> None:
    """Reject unsupported builders and incomplete local inputs before freezing."""

    if sys.platform != "win32" or os.name != "nt":
        raise RuntimeError("the portable builder supports Windows only")
    if platform.machine().upper() not in {"AMD64", "X86_64"} or struct.calcsize("P") != 8:
        raise RuntimeError("the portable builder requires 64-bit x86 Windows")
    if sys.version_info[:3] != (3, 12, 9):
        raise RuntimeError("the release builder requires Python 3.12.9")

    expected_python = (repo_root / ".venv" / "Scripts" / "python.exe").resolve()
    if Path(sys.executable).resolve() != expected_python:
        raise RuntimeError(f"run the builder with the repository venv: {expected_python}")
    if _distribution_version("velopack") != VELOPACK_VERSION:
        raise RuntimeError(f"velopack {VELOPACK_VERSION} is required")
    if _distribution_version("pyinstaller") != _PYINSTALLER_VERSION:
        raise RuntimeError(f"PyInstaller {_PYINSTALLER_VERSION} is required")
    if _distribution_version("pyinstaller-hooks-contrib") != _HOOKS_CONTRIB_VERSION:
        raise RuntimeError(f"pyinstaller-hooks-contrib {_HOOKS_CONTRIB_VERSION} is required")
    _validate_uia_codegen()

    from voice_muffin.devtools.prepare_phonetics import verify_stage

    verify_stage(repo_root / "build/phonetics/espeak-ng")
    if _distribution_version("phonemizer") != "3.3.0":
        raise RuntimeError("Phonemizer 3.3.0 is required to match the bundled source archive")
    _distribution_version("rapidfuzz")
    if _distribution_version("ctranslate2") != "4.8.1":
        raise RuntimeError("Review the CTranslate2 notices and CPU runtime before changing 4.8.1")
    reviewed_ctranslate2_wheel(repo_root, repo_root)
    if _distribution_version("faster-whisper") != _FASTER_WHISPER_VERSION:
        raise RuntimeError("Review the microphone-only packaging patch before changing faster-whisper")
    for name, version in (("tokenizers", "0.23.1"), ("vosk", "0.3.45"),
                          ("sounddevice", "0.5.5")):
        if _distribution_version(name) != version:
            raise RuntimeError(f"Review the pinned {name} license before changing {version}")
    from voice_muffin.devtools.prepare_release_sources import prepare

    prepare(repo_root, offline=True)

    python_root = Path(sys.base_prefix)
    for path, description in (
        (python_root / "DLLs/_tkinter.pyd", "CPython _tkinter extension"),
        (python_root / "DLLs/tcl86t.dll", "Tcl runtime"),
        (python_root / "DLLs/tk86t.dll", "Tk runtime"),
        (python_root / "tcl/tcl8.6/init.tcl", "Tcl standard library"),
        (python_root / "tcl/tk8.6/tk.tcl", "Tk standard library"),
    ):
        _require_path(path, description)

    for relative_path in _EXTERNAL_FILES:
        _require_path(repo_root / relative_path, f"allowlisted runtime file {relative_path}")
    _validate_portable_source_config(repo_root)

    model_catalog.validate_catalog(tuple(model_catalog.CATALOG.values()))
    for asset in model_catalog.BUNDLED:
        check_tree(repo_root / asset.destination, asset.files, source=True)


def copy_models(source: Path, destination: Path) -> None:
    for asset in model_catalog.BUNDLED:
        root = source / asset.destination
        check_tree(root, asset.files, source=True)
        target = plain(destination / asset.destination)
        target.mkdir(parents=True)
        for file in asset.files:
            path = plain(target / file.name)
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / file.name, path)
        check_tree(target, asset.files)


def _ignore_model_entries(_directory: str, names: list[str]) -> set[str]:
    # Local caches and bytecode are never distribution inputs.
    return {name for name in names if name in _IGNORED_MODEL_NAMES}


def replace_quality_model_setting(source: str, model_id: str) -> str:
    """Set the staged release copy's one [models] quality_model, keeping its text.

    Strict on purpose: the copied default must contain exactly one assignment.
    The GUI's sparse personal settings use the style-preserving writer instead.
    """

    from voice_muffin.core.quality_models import normalize_quality_model_id

    selected = normalize_quality_model_id(model_id)
    lines = source.splitlines(keepends=True)
    section: str | None = None
    matches: list[int] = []
    for index, line in enumerate(lines):
        table_match = _TOML_TABLE.match(line)
        if table_match is not None:
            section = table_match.group(1).strip()
            continue
        if section != "models":
            continue
        key_match = _QUALITY_MODEL_SETTING.match(line)
        if key_match is None:
            continue
        matches.append(index)
        quote = key_match.group("value")[0]
        lines[index] = (
            f'{key_match.group("prefix")}{quote}{selected}{quote}'
            f'{key_match.group("suffix")}{key_match.group("newline") or ""}'
        )
    if len(matches) != 1:
        raise ValueError(
            "configuration must contain exactly one [models] quality_model assignment"
        )
    return "".join(lines)


def _replace_portable_whisper_settings(source: str) -> str:
    """Force the copied portable profile onto its CPU-only recognition path."""

    replacements = {
        "device": _PORTABLE_WHISPER_DEVICE,
        "compute_type": _PORTABLE_WHISPER_COMPUTE_TYPE,
    }
    lines = source.splitlines(keepends=True)
    section: str | None = None
    matched: set[str] = set()
    for index, line in enumerate(lines):
        table_match = _TOML_TABLE.match(line)
        if table_match is not None:
            section = table_match.group(1).strip()
            continue
        if section != "whisper":
            continue
        setting_match = _WHISPER_RUNTIME_SETTING.match(line)
        if setting_match is None:
            continue
        key = setting_match.group("key")
        if key in matched:
            raise ValueError(f"configuration contains duplicate [whisper] {key} assignments")
        matched.add(key)
        quote = setting_match.group("quote")
        lines[index] = (
            f"{setting_match.group('prefix')}{quote}{replacements[key]}{quote}"
            f"{setting_match.group('suffix')}{setting_match.group('newline') or ''}"
        )
    missing = replacements.keys() - matched
    if missing:
        raise ValueError(
            "configuration must contain one active [whisper] assignment for "
            + ", ".join(sorted(missing))
        )
    return "".join(lines)


def copy_external_data(repo_root: Path, bundle_root: Path) -> None:
    """Copy the reviewed runtime files, offline reference sheet and selected model trees."""

    for relative_path in _EXTERNAL_FILES:
        source = repo_root / relative_path
        destination = bundle_root / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    packaged_config = bundle_root / "config" / "default.toml"
    source_bytes = packaged_config.read_bytes()
    if source_bytes.startswith(b"\xef\xbb\xbf"):
        raise ValueError("configuration TOML must be UTF-8 without a BOM")
    # The portable allowlist ships Whisper Base on CPU regardless of the
    # developer's current source-profile model or accelerator preferences.
    packaged_text = replace_quality_model_setting(
        source_bytes.decode("utf-8"),
        _PORTABLE_QUALITY_MODEL,
    )
    packaged_config.write_bytes(
        _replace_portable_whisper_settings(packaged_text).encode("utf-8")
    )
    _validate_packaged_config(bundle_root)

    copy_models(repo_root, bundle_root)


def write_build_info(bundle_root: Path, identity: BuildIdentity, native: dict[str, Any],
                     *, small_fixture: bool = False) -> None:
    build_info: dict[str, Any] = {
        "decoder": decoder_record(bundle_root, identity.pack_version),
        "small_fixture": small_fixture,
        "candidate": identity.stable and not small_fixture,
        "schema": "voice-muffin.release-build.v1",
        "pack_id": PACK_ID,
        "pack_version": identity.pack_version,
        "update_url": UPDATE_URL,
        "version": identity.version,
        "source": {
            "commit": identity.commit,
            "dirty": identity.dirty,
            "tag": identity.tag,
        },
        "built_at_utc": identity.built_at.astimezone(UTC).isoformat(),
        "target": {
            "operating_system": "windows",
            "architecture": "x64",
            "recognition_device": "cpu",
            "quality_model_id": _PORTABLE_QUALITY_MODEL,
            "whisper_compute_type": "int8",
        },
        "builder": {
            "python": platform.python_version(),
            "velopack": _distribution_version("velopack"),
            "vpk": VELOPACK_VERSION,
            "pyinstaller": _distribution_version("pyinstaller"),
            "pyinstaller_hooks_contrib": _distribution_version(
                "pyinstaller-hooks-contrib"
            ),
        },
        "default_config": "config/default.toml",
        "phonetics": {
            "phonemizer": _distribution_version("phonemizer"),
            "rapidfuzz": _distribution_version("rapidfuzz"),
            "joblib": _distribution_version("joblib"),
            "native": hash_tree(bundle_root / "phonetics/espeak-ng"),
            "runtime_dlls": {
                name: _file_sha256(bundle_root / "_internal" / location)
                for name, location in MSVC_DLLS.items()
            },
            "collected_dll_sha256": _file_sha256(
                bundle_root / "_internal/espeak-native/libespeak-ng.dll"
            ),
        },
        "native_extension": native,
        "config_sha256": _file_sha256(bundle_root / "config/default.toml"),
        "models": {
            "immediate_vosk": {
                "relative_path": _VOSK_MODEL.as_posix(),
                **hash_tree(bundle_root / _VOSK_MODEL),
            },
            "quality_whisper": {
                "relative_path": _WHISPER_MODEL.as_posix(),
                **hash_tree(bundle_root / _WHISPER_MODEL),
            },
        },
    }
    (bundle_root / "BUILD-INFO.json").write_text(
        json.dumps(build_info, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def assert_bundle_allowlist(bundle_root: Path) -> None:
    present = [
        path.as_posix()
        for path in _FORBIDDEN_RELATIVE_PATHS
        if (bundle_root / path).exists()
    ]
    ignored_model_entries = [
        path.relative_to(bundle_root).as_posix()
        for model in (_VOSK_MODEL, _WHISPER_MODEL)
        for path in (bundle_root / model).rglob("*")
        if path.name in _IGNORED_MODEL_NAMES
    ]
    actual_config = {path.relative_to(bundle_root) for path in (bundle_root / "config").rglob("*")
                     if path.is_file()}
    if actual_config != set(_CONFIG_FILES):
        raise RuntimeError(f"unexpected config inventory: {actual_config.symmetric_difference(_CONFIG_FILES)}")
    if present or ignored_model_entries:
        raise RuntimeError(
            f"portable allowlist violation: excluded={present}, caches={ignored_model_entries}"
        )


def select_msvc_redist_dir(installation: Path) -> Path:
    """Select the newest complete official x64 MSVC CRT redist directory, not PATH DLLs."""
    candidates = []
    for version in (installation / "VC/Redist/MSVC").iterdir():
        if not re.fullmatch(r"\d+(?:\.\d+)+", version.name):
            continue
        for crt in (version / "x64").glob("Microsoft.VC*.CRT"):
            if all(msvc_redist_file(crt, name).is_file() for name in MSVC_DLLS):
                candidates.append((tuple(map(int, version.name.split("."))), crt))
    if not candidates:
        raise RuntimeError("Install the Visual Studio x64 C++ Redistributable component")
    return max(candidates)[1].resolve()


def find_msvc_redist_dir() -> Path:
    vswhere = Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")) / (
        "Microsoft Visual Studio/Installer/vswhere.exe"
    )
    result = subprocess.run(
        [str(vswhere), "-latest", "-products", "*", "-requires",
         "Microsoft.VisualStudio.Component.VC.Redist.14.Latest", "-property", "installationPath"],
        check=True, capture_output=True, text=True,
    )
    if not result.stdout.strip():
        raise RuntimeError("Visual Studio C++ redistributable component is unavailable")
    return select_msvc_redist_dir(Path(result.stdout.strip()))


def lazy_whisper_media_imports(source: str) -> str:
    """Keep upstream PCM inference intact while deferring optional file decoding."""
    replacements = (
        ("\nimport av\n", "\n"),
        ("    resampler = av.audio.resampler.AudioResampler(",
         ("    try:\n        import av\n    except ImportError as exc:\n"
          "        raise RuntimeError('Media-file decoding is not included in the Voice Muffin "
          "Windows application build') from exc\n\n"
          "    resampler = av.audio.resampler.AudioResampler(")),
        ("    iterator = iter(frames)\n", "    import av\n\n    iterator = iter(frames)\n"),
        ("    fifo = av.audio.fifo.AudioFifo()", "    import av\n\n    fifo = av.audio.fifo.AudioFifo()"),
    )
    for before, after in replacements:
        if source.count(before) != 1:
            raise ValueError("unexpected faster-whisper audio.py; review the packaging patch")
        source = source.replace(before, after, 1)
    return source


def stage_whisper_for_microphone(snapshot: Path) -> None:
    """Copy and patch a pinned upstream package only in the release snapshot."""
    distribution = importlib.metadata.distribution("faster-whisper")
    source = Path(str(distribution.locate_file("faster_whisper")))
    audio = source / "audio.py"
    if (distribution.version != _FASTER_WHISPER_VERSION
            or _file_sha256(audio) != "60a1d8638f718cbf6d245aed3e5a5aa61c1f822a0b0fe9b48a7c928d47c23909"):
        raise ValueError("unreviewed faster-whisper audio source")
    vendor = snapshot / _WHISPER_VENDOR
    package = vendor / "faster_whisper"
    # Production decode_options has vad_filter=False; endpointing is performed
    # by Voice Muffin before Whisper, so the optional second model is not shipped.
    shutil.copytree(source, package, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.onnx"))
    (package / "audio.py").write_text(lazy_whisper_media_imports(audio.read_text(encoding="utf-8")),
                                     encoding="utf-8", newline="\n")
    license_path = next(p for p in distribution.files or () if p.name == "LICENSE")
    shutil.copy2(Path(str(distribution.locate_file(license_path))), vendor / "faster-whisper-LICENSE.txt")
    (vendor / "NOTICE.txt").write_text(
        "faster-whisper 1.2.1 (MIT), https://github.com/SYSTRAN/faster-whisper\n"
        "Voice Muffin release patch: defer PyAV imports in audio.py. The Windows GUI "
        "receives PCM arrays and excludes the unused media-file decoder and Whisper VAD model. The source "
        "installation uses the unmodified upstream package.\n",
        encoding="utf-8", newline="\n",
    )


def reviewed_ctranslate2_wheel(repo_root: Path, snapshot: Path) -> tuple[Path, dict[str, Any]]:
    """Return the locally built CPU-only CTranslate2 wheel after checking its catalog pin."""
    from voice_muffin.devtools.build_ctranslate2_cpu import OUTPUT, verify_wheel
    from voice_muffin.devtools.prepare_release_sources import CATALOG

    pin: dict[str, Any] = read_json(snapshot / CATALOG)["ctranslate2_cpu_wheel"]
    wheel = repo_root / OUTPUT / pin["filename"]
    if not wheel.is_file() or _file_sha256(wheel) != pin["sha256"]:
        raise RuntimeError("Missing or unreviewed CPU-only CTranslate2 wheel; run "
                           "python -m voice_muffin.devtools.build_ctranslate2_cpu and review its pin")
    members = verify_wheel(wheel)
    if any(members.get(name) != sha for name, sha in pin["native_binary_hashes"].items()):
        raise ValueError("CPU-only CTranslate2 wheel members differ from the catalog pin")
    return wheel, pin


def stage_ctranslate2_cpu(repo_root: Path, snapshot: Path) -> None:
    """Stage the pinned CPU-only CTranslate2 package where PYTHONPATH selects it first."""
    # The developer venv keeps the PyPI wheel; only this staged copy may be frozen.
    wheel, _pin = reviewed_ctranslate2_wheel(repo_root, snapshot)
    vendor = snapshot / _WHISPER_VENDOR
    with zipfile.ZipFile(wheel) as archive:
        for member in archive.infolist():
            parts = Path(member.filename).parts
            if parts[0] not in {"ctranslate2", "ctranslate2-4.8.1.dist-info"} or ".." in parts:
                raise ValueError(f"unexpected CTranslate2 wheel member: {member.filename}")
            archive.extract(member, vendor)


def _run_pyinstaller(repo_root: Path, work_dir: Path, identity: BuildIdentity,
                     redist: Path) -> Path:
    pyinstaller_work = work_dir / "pyinstaller-work"
    pyinstaller_dist = work_dir / "pyinstaller-dist"
    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--workpath",
        str(pyinstaller_work),
        "--distpath",
        str(pyinstaller_dist),
        str(repo_root / "packaging/windows/VoiceMuffin.spec"),
    ]
    print("Freezing Voice Muffin with the pinned PyInstaller toolchain...", flush=True)
    environment = os.environ.copy()
    environment["PYTHONHASHSEED"] = "0"
    environment["PYTHONPATH"] = os.pathsep.join((str(repo_root / "src"), str(repo_root / _WHISPER_VENDOR)))
    environment["VM_PACK_VERSION"] = identity.pack_version
    environment["VM_VERSION_RESOURCE"] = str(work_dir / "version-info.txt")
    environment["VM_MSVC_REDIST_DIR"] = str(redist)
    write_version_resource(work_dir / "version-info.txt", identity)
    subprocess.run(command, cwd=repo_root, env=environment, check=True)
    assert_snapshot_analysis(pyinstaller_work / "VoiceMuffin/Analysis-00.toc", repo_root)
    frozen_root = pyinstaller_dist / "VoiceMuffin"
    _require_path(frozen_root / "VoiceMuffin.exe", "frozen VoiceMuffin.exe")
    return frozen_root


def analysis_inputs(toc: Path) -> list[tuple[str, Path, str]]:
    import ast

    result: list[tuple[str, Path, str]] = []

    def inspect(value: Any) -> None:
        if isinstance(value, (tuple, list)):
            if (len(value) == 3 and all(isinstance(x, str) for x in value)
                    and value[2] in {"PYMODULE", "PYSOURCE", "EXTENSION", "BINARY", "DATA"}):
                result.append((value[0], Path(value[1]), value[2]))
            else:
                for item in value:
                    inspect(item)

    inspect(ast.literal_eval(toc.read_text(encoding="utf-8")))
    return result


def assert_snapshot_analysis(toc: Path, snapshot: Path) -> None:
    # The editable checkout remains importable in the venv. Reject any project
    # code or extension selected from outside the private snapshot.
    for name, source, kind in analysis_inputs(toc):
        if (kind in {"PYMODULE", "PYSOURCE", "EXTENSION"}
                and (name.startswith("voice_muffin") or "voice_muffin" in source.parts)
                and not source.resolve().is_relative_to(snapshot.resolve() / "src")):
            raise ValueError(f"PyInstaller collected checkout input: {source}")
        if (kind == "PYMODULE" and (name == "faster_whisper" or name.startswith("faster_whisper."))
                and not source.resolve().is_relative_to(snapshot.resolve() / _WHISPER_VENDOR)):
            raise ValueError(f"PyInstaller collected unpatched faster-whisper input: {source}")
    # The venv's PyPI CTranslate2 embeds Intel MKL and CUDA; every frozen
    # ctranslate2 file must come from the staged CPU-only build.
    collected = analysis_inputs(toc) + analysis_inputs(toc.with_name("COLLECT-00.toc"))
    for name, source, _kind in collected:
        # TOC names are Windows paths; parse them as such on any host.
        filename = PureWindowsPath(name).name.casefold()
        if filename.startswith("libiomp"):
            raise ValueError(f"PyInstaller collected Intel OpenMP: {source}")
        if filename in MSVC_DLLS:
            continue  # Official redist files, hash-checked by the component audit.
        if ((name == "ctranslate2" or name.startswith(("ctranslate2.", "ctranslate2/", "ctranslate2\\")))
                and not source.resolve().is_relative_to(snapshot.resolve() / _CTRANSLATE2_VENDOR)):
            raise ValueError(f"PyInstaller collected the PyPI CTranslate2 build: {source}")


def collected_inputs(work: Path) -> list[tuple[str, Path, str]]:
    toc = work / "pyinstaller-work/VoiceMuffin/Analysis-00.toc"
    # COLLECT, not Analysis, records the final binary/data selection after spec exclusions.
    inputs = [item for item in analysis_inputs(toc) if item[2] in {"PYMODULE", "PYSOURCE"}]
    return inputs + analysis_inputs(toc.with_name("COLLECT-00.toc"))


def shipped_distributions(
    inputs: Sequence[tuple[str, Path, str]],
) -> tuple[dict[str, importlib.metadata.Distribution], dict[str, str]]:
    """Map installed distributions to frozen inputs; return them and each input's owner."""
    source_keys = {os.path.normcase(str(path.resolve())) for _, path, _ in inputs if path.is_file()}
    owners: dict[str, str] = {}
    shipped: dict[str, importlib.metadata.Distribution] = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name", "unknown")
        for record in distribution.files or ():
            source = os.path.normcase(str(Path(str(distribution.locate_file(record))).resolve()))
            if source in source_keys:
                owners[source] = name
                shipped[name] = distribution
        # Both vendored packages are frozen from the snapshot, never from the venv.
        # faster-whisper's upstream license still applies to the patched copy; the
        # venv's PyPI CTranslate2 is not shipped and has its own authored notice.
        if name == "faster-whisper":
            shipped[name] = distribution
    shipped.pop("ctranslate2", None)
    return shipped, owners


def component_audit(work: Path, snapshot: Path, current: Path, redist: Path) -> None:
    """Retain origins, exact distribution versions and unresolved license review items."""
    import tomllib

    inputs = collected_inputs(work)
    modules = {name for name, _, _ in inputs}
    required = {"ssl", "urllib.request", "voice_muffin.core.model_catalog",
                "voice_muffin.core.model_download"}
    if not required <= modules:
        raise ValueError(f"missing download modules: {required - modules}")
    _require_path(current / "THIRD-PARTY-NOTICES/OpenSSL/NOTICE.txt", "OpenSSL notice")
    project = tomllib.loads((snapshot / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    shipped, owners = shipped_distributions(inputs)
    distributions: dict[str, Any] = {}
    notices = current / "THIRD-PARTY-NOTICES"
    for name, distribution in shipped.items():
        distributions[name] = {
            "version": distribution.version,
            "license": distribution.metadata.get("License-Expression") or distribution.metadata.get("License"),
            "notices": [p.relative_to(current).as_posix() for p in (notices / name).rglob("*") if p.is_file()],
        }
        if name == "voice-muffin":
            distributions[name]["license"] = project["license"]
            distributions[name]["notices"] = ["LICENSE"]
    distributions["ctranslate2"] = {
        "version": "4.8.1", "license": "MIT", "build": _CTRANSLATE2_OWNER,
        "notices": [p.relative_to(current).as_posix() for p in (notices / "ctranslate2").rglob("*")
                    if p.is_file()],
    }
    origins = {}
    for name, path, kind in inputs:
        if not path.is_file():
            continue
        # Analysis can contain entries later deliberately excluded from COLLECT.
        if kind in {"BINARY", "DATA", "EXTENSION"} and not (current / "_internal" / name).exists():
            continue
        key = os.path.normcase(str(path.resolve()))
        if any(path.resolve().is_relative_to(msvc_redist_file(redist, dll).parent) for dll in MSVC_DLLS):
            owner = "Microsoft Visual C++ official x64 redistributable"
        elif name.startswith("comtypes.gen") and path.parent.name == "gen" and path.parent.parent.name == "comtypes":
            owner = "comtypes generated Windows type-library bindings"
        elif name == "base_library.zip" and path.resolve().is_relative_to(work.resolve()):
            owner = "PyInstaller generated CPython base library"
        elif path.resolve().is_relative_to(snapshot.resolve() / _CTRANSLATE2_VENDOR):
            owner = _CTRANSLATE2_OWNER
        elif path.resolve().is_relative_to(snapshot.resolve() / _WHISPER_VENDOR):
            owner = "faster-whisper 1.2.1 (staged microphone-only patch)"
        elif key in owners:
            owner = owners[key]
        elif path.resolve().is_relative_to(snapshot.resolve()):
            owner = "eSpeak staged input" if "phonetics" in path.parts else "Voice Muffin"
        elif path.resolve().is_relative_to(Path(sys.base_prefix).resolve()):
            owner = "CPython 3.12.9 / Tcl-Tk / bundled native runtimes"
        else:
            owner = "unresolved native or generated input"
        origins[name] = {"kind": kind, "origin": str(path), "component": owner}
    for name, location in MSVC_DLLS.items():
        installed = current / "_internal" / location
        if _file_sha256(installed) != _file_sha256(msvc_redist_file(redist, name)):
            raise ValueError(f"MSVC DLL does not match official redistributable: {name}")
    unresolved = {name: entry for name, entry in origins.items()
                  if entry["component"] == "unresolved native or generated input"}
    notice_gaps = sorted(name for name, entry in distributions.items() if not entry["notices"])
    write_json(work / "component-audit.json", {
        "public_release_approved": False,
        "project_license": f"{project['license']} (LICENSE)",
        "collected_inputs": origins, "python_distributions": distributions,
        "models": read_json(notices / "model-provenance.json"),
        "velopack": {"version": VELOPACK_VERSION, "notice": "THIRD-PARTY-NOTICES/velopack/LICENSE"},
        "ctranslate2": {"version": "4.8.1", "notice": "THIRD-PARTY-NOTICES/ctranslate2/NOTICE.txt",
                        "build": _CTRANSLATE2_OWNER,
                        "wheel": read_json(snapshot / "packaging/windows/third-party-sources.json")[
                            "ctranslate2_cpu_wheel"],
                        "excluded": "Intel oneMKL, Intel OpenMP, NVIDIA CUDA runtime and cuDNN"},
        "fonts": [p.relative_to(current).as_posix() for p in (current / "fonts").glob("*.txt")],
        "phonetics": "phonetics/espeak-ng/NOTICE.txt and bundled source archives",
        "source": "sources/voice-muffin.zip (explicit runtime/config/docs allowlist)",
        "third_party_sources": read_json(current / "sources/third-party/manifest.json"),
        "disclosure": "optional command packs and internal port manifest excluded",
        "msvc_redist": {"directory": str(redist), "files": {
            name: file_record(msvc_redist_file(redist, name)) for name in MSVC_DLLS}},
        "unresolved": unresolved,
        "notice_gaps": notice_gaps,
        # Technical review closed 2026-12-12 (R1-R4); publication itself waits for the owner.
        "legal_review_pending": [],
    })
    if unresolved or notice_gaps:
        raise ValueError("unreviewed distribution inputs or missing notices; inspect component-audit.json")


def _run_bundle_verifier(bundle_root: Path, work_dir: Path, label: str) -> Path:
    report_path = work_dir / f"{label}-verification.json"
    verification_cwd = work_dir / "verification cwd with spaces"
    verification_cwd.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [str(bundle_root / "VoiceMuffin.exe"), "--verify-bundle", str(report_path)],
        cwd=verification_cwd,
        check=False,
        timeout=900,
    )
    if not report_path.exists():
        raise RuntimeError(
            f"bundle verifier exited {result.returncode} without writing {report_path}"
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    from voice_muffin.platform.windows.portable_entry import VERIFICATION_CHECKS

    if (result.returncode != 0 or report.get("success") is not True
            or Path(report.get("bundle_root", "")).resolve() != bundle_root.resolve()
            or {c["name"] for c in report["checks"] if c["status"] == "passed"}
            != VERIFICATION_CHECKS or len(report["checks"]) != len(VERIFICATION_CHECKS)):
        failed = [
            check.get("name")
            for check in report.get("checks", [])
            if check.get("status") != "passed"
        ]
        raise RuntimeError(
            f"bundle verifier failed with exit code {result.returncode}; failed checks: {failed}"
        )
    return report_path


def copy_phonetics_data(repo_root: Path, bundle_root: Path) -> None:
    """Ship native files with source and notices, including the current working-tree source."""
    from voice_muffin.devtools.prepare_phonetics import verify_stage

    stage = repo_root / "build/phonetics/espeak-ng"
    verify_stage(stage)
    shutil.copytree(stage, bundle_root / "phonetics/espeak-ng")
    sources = bundle_root / "sources"
    sources.mkdir(exist_ok=True)
    # Ignore rules exclude local recordings, models and compiled extensions;
    # new authored files must be included for dirty builds to ship matching source.
    paths = [p.relative_to(repo_root).as_posix() for p in repo_root.rglob("*") if p.is_file() and p.suffix not in {".pyd", ".pyc", ".dll"}]
    allowed_roots = {"src", "packaging", "fonts"}
    allowed_files = {*PUBLIC_GUIDES, "pyproject.toml", "setup.py", "README.md", "LICENSE", ".gitignore", ".vsconfig", "MANIFEST.in",
                     "build-release.ps1", "build-release.bat",
                     "docs/phonetic-selection.md", "docs/windows-signing.md", "tools/setup_signing.py"}
    allowed = []
    for name in sorted(set(paths)):
        path = Path(name)
        # The port audit depends on private command packs excluded from public sources.
        if name == "src/voice_muffin/devtools/audit_port.py":
            continue
        # The staged CTranslate2 wheel's binaries come with their own pinned source archives.
        if path.is_relative_to(_CTRANSLATE2_VENDOR) or path.is_relative_to(_CTRANSLATE2_VENDOR.with_name(
                "ctranslate2-4.8.1.dist-info")):
            continue
        if (path.parts[0] in allowed_roots or name in allowed_files
                or path in _CONFIG_FILES) and (repo_root / path).is_file():
            allowed.append(path)
    source_archive = sources / "voice-muffin.zip"
    with zipfile.ZipFile(source_archive, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in allowed:
            archive.write(repo_root / path, path.as_posix())
    with zipfile.ZipFile(source_archive) as archive:
        if set(archive.namelist()) != {path.as_posix() for path in allowed}:
            raise ValueError("corresponding-source archive differs from its allowlist")
        for path in allowed:
            if archive.read(path.as_posix()) != (repo_root / path).read_bytes():
                raise ValueError(f"corresponding-source archive input differs: {path}")
    notices = bundle_root / "THIRD-PARTY-NOTICES"
    notices.mkdir(exist_ok=True)
    shutil.copytree(repo_root / "packaging/windows/notices", notices, dirs_exist_ok=True)


def copy_distribution_notices(bundle_root: Path, shipped: Mapping[str, importlib.metadata.Distribution]) -> None:
    """Copy license files and versions of the Python distributions actually frozen."""
    notices = bundle_root / "THIRD-PARTY-NOTICES"
    distributions: dict[str, str] = {"ctranslate2": f"4.8.1 ({_CTRANSLATE2_OWNER})"}
    for name, distribution in shipped.items():
        distributions[name] = distribution.version
        for entry in distribution.files or ():
            # Wheels can place notices inside the package (ONNX Runtime) or
            # spell licence differently (tqdm). Retain both forms and authors.
            if any(token in entry.name.casefold() for token in (
                "license", "licence", "copying", "notice", "copyright", "authors",
            )):
                source = Path(str(distribution.locate_file(entry)))
                if entry.is_absolute() or ".." in entry.parts or not source.is_file():
                    continue
                destination = notices / name / Path(entry)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
    (bundle_root / "sources/python-distributions.json").write_text(
        json.dumps(distributions, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )


def copy_platform_notices(bundle: Path, redist: Path) -> None:
    notices = bundle / "THIRD-PARTY-NOTICES"
    python_root = Path(sys.base_prefix)
    for name, source in (
        ("CPython-3.12.9/LICENSE.txt", python_root / "LICENSE.txt"),
        ("Tcl-Tk/license.terms", python_root / "tcl/tk8.6/license.terms"),
    ):
        destination = notices / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    # NOTICE.txt is authored in packaging/windows/notices; the provenance is per build.
    destination = notices / "Microsoft-VC-runtime"
    destination.mkdir(exist_ok=True)
    write_json(destination / "provenance.json", {
        "origin": "Visual Studio installed VC/Redist/MSVC/x64 CRT and OpenMP files",
        "toolset": redist.parent.parent.name,
        "directories": sorted({msvc_redist_file(redist, name).parent.name for name in MSVC_DLLS}),
        "files": {name: file_record(msvc_redist_file(redist, name)) for name in MSVC_DLLS},
        "redistribution_terms": "https://aka.ms/vs/18/redistribution",
        "deployment": "https://learn.microsoft.com/en-us/cpp/windows/redistributing-visual-cpp-files",
    })





def snapshot_sources(repo_root: Path, destination: Path, identity: BuildIdentity) -> None:
    destination.mkdir()
    if identity.stable:
        archive = destination.parent / "tagged-source.zip"
        subprocess.run(["git", "archive", "--format=zip", "-o", str(archive), identity.commit],
                       cwd=repo_root, check=True)
        with zipfile.ZipFile(archive) as source:
            source.extractall(destination)
    else:
        paths = _git(repo_root, "ls-files", "-z", "--cached", "--others", "--exclude-standard").split("\0")
        for name in sorted(set(paths)):
            path = repo_root / name
            if not path.is_file() or path.suffix in {".pyd", ".pyc"}:
                continue
            if path.is_symlink():
                raise ValueError(f"refusing redirected source input: {path}")
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    copy_models(repo_root, destination)
    relative = Path("build/phonetics/espeak-ng")
    shutil.copytree(repo_root / relative, destination / relative, ignore=_ignore_model_entries)


def compile_native(snapshot: Path, work: Path) -> dict[str, Any]:
    native_root = snapshot / "src/voice_muffin/platform/windows"
    extension = native_root / "_hooks_native.cp312-win_amd64.pyd"
    if extension.exists():
        extension.unlink()
    inputs = {p.name: _file_sha256(p) for p in native_root.glob("_hooks*")
              if p.suffix in {".c", ".h"}}
    subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace", "--force",
                    "--build-temp", str(work / "native-temp"),
                    "--build-lib", str(work / "native-lib")], cwd=snapshot, check=True)
    return {"inputs": inputs, "sha256": _file_sha256(extension)}


def write_version_resource(
    path: Path, identity: BuildIdentity, *, executable: str = "VoiceMuffin.exe",
) -> None:
    fixed = pe_version(identity.version)
    path.write_text(
        "VSVersionInfo(ffi=FixedFileInfo("
        f"filevers={fixed}, prodvers={fixed}, mask=0x3f, flags=0x0, OS=0x40004, "
        "fileType=0x1, subtype=0x0, date=(0, 0)), kids=[StringFileInfo(["
        "StringTable('040904B0', [StringStruct('CompanyName', 'Voice Muffin'), "
        f"StringStruct('LegalCopyright', {COPYRIGHT!r}), "
        "StringStruct('FileDescription', 'Voice Muffin'), "
        f"StringStruct('FileVersion', {identity.pack_version!r}), "
        f"StringStruct('ProductVersion', {identity.pack_version!r}), "
        "StringStruct('ProductName', 'Voice Muffin'), "
        f"StringStruct('OriginalFilename', {executable!r})])]), "
        "VarFileInfo([VarStruct('Translation', [1033, 1200])])])",
        encoding="utf-8",
    )


def verify_payload(root: Path, native: dict[str, Any], *, small_fixture: bool = False) -> None:
    verify_build_manifest(root, native=native, small_fixture=small_fixture)


def signing_options(repo_root: Path, *, required: bool = False) -> tuple[list[str], str | None]:
    import tomllib

    path = repo_root / ".signing/signing.toml"
    if not path.exists():
        if required:
            raise ValueError("official releases require .signing/signing.toml")
        return [], None
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    keys = set(config) - {"expected_signer"}
    if keys not in ({"azure_trusted_sign_file"}, {"sign_params"}):
        raise ValueError("signing.toml must specify exactly one signing method")
    key = keys.pop()
    value = config[key]
    signer = config.get("expected_signer")
    if (not isinstance(value, str) or not value.strip()
            or not isinstance(signer, str) or not signer.strip()):
        raise ValueError("signing.toml requires a signing value and expected_signer")
    if key == "azure_trusted_sign_file":
        metadata = (path.parent / value).resolve(strict=True)
        if not metadata.is_file():
            raise ValueError("expected an Azure signing metadata file")
        value = str(metadata)
    # Preserve every third-party binary and the freshly compiled native hook.
    return ["--azureTrustedSignFile" if key == "azure_trusted_sign_file" else "--signParams",
            value, "--signExclude", r"(?i)(?:^|[\\/])(?!VoiceMuffin\.exe$|Update\.exe$|Squirrel\.exe$|Voice Muffin(?:_ExecutionStub)?\.exe$)[^\\/]+\.(?:dll|pyd|exe)$"], signer


def verify_signatures(paths: Sequence[Path], expected: str | None) -> dict[str, Any]:
    if expected is None:
        return {"status": "UNSIGNED"}
    result = {}
    for path in paths:
        env = os.environ.copy()
        env["VM_SIGNATURE_PATH"] = str(path)
        # PowerShell and Python can use different Windows code pages for the publisher name.
        process = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command",
             ("[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false);"
             "$s=Get-AuthenticodeSignature -LiteralPath $env:VM_SIGNATURE_PATH;"
             "@{status=$s.Status.ToString();timestamped=[bool]$s.TimeStamperCertificate;"
             "subject=$s.SignerCertificate.Subject;"
             "thumbprint=$s.SignerCertificate.Thumbprint}|ConvertTo-Json -Compress")],
            env=env, capture_output=True, encoding="utf-8", check=True,
        )
        evidence = json.loads(process.stdout)
        if evidence["status"] != "Valid" or not evidence["thumbprint"] or expected not in (
                evidence["subject"], evidence["thumbprint"]):
            raise ValueError(f"invalid or unexpected Authenticode signer: {path.name}")
        # Check timestamps live because Azure's short-lived signing certificates rotate.
        if evidence.pop("timestamped", False) is not True:
            raise ValueError(f"missing Authenticode timestamp: {path.name}")
        result[path.name] = evidence
    return {"status": "SIGNED", "files": result}


def sign_decoder(vpk: Path, executable: Path, args: list[str], signer: str) -> None:
    """Sign before hashing. Velopack excludes this file to preserve the manifest."""
    from voice_muffin.devtools.release_artifacts import vpk_environment

    version = VELOPACK_VERSION
    vendor = vpk.parent / f".store/vpk/{version}/vpk/{version}/vendor/signing"
    tool = (vendor / "signtool.exe").resolve(strict=True)
    if args[0] == "--azureTrustedSignFile":
        params = subprocess.list2cmdline([
            "/v", "/fd", "SHA256", "/tr", "http://timestamp.acs.microsoft.com", "/td", "SHA256",
            "/dlib", str(vendor / "Azure.CodeSigning.Dlib.dll"), "/dmdf", args[1]])
    else:
        params = args[1]
    # Preserve Windows quoting in the same private SignTool argument string vpk uses.
    command = f'"{tool}" sign {params} "{executable}"'
    if subprocess.run(command, executable=str(tool), env=vpk_environment(github=False),
                      capture_output=True, check=False).returncode:
        raise RuntimeError("decoder Authenticode signing failed")
    verify_signatures([executable], signer)


def _package_payload(path: Path) -> dict[str, str]:
    hashes = {}
    with zipfile.ZipFile(path) as package:
        for item in package.infolist():
            if item.is_dir() or not item.filename.startswith("lib/app/"):
                continue
            name = item.filename.removeprefix("lib/app/")
            if name in hashes:
                raise ValueError(f"duplicate application file {name}")
            with package.open(item) as stream:
                hasher = hashlib.sha256()
                while chunk := stream.read(1024 * 1024):
                    hasher.update(chunk)
                hashes[name] = hasher.hexdigest()
    return hashes


def verify_delta(vpk: Path, base: Path, stage: Path, version: str, work: Path) -> None:
    """Compare every reconstructed application file with the audited full package."""
    output = work / package_name(version)
    run_vpk(vpk, "delta", "patch", "--base", str(base), "--patch",
            str(stage / package_name(version, "delta")), "--output", str(output))

    expected = _package_payload(stage / package_name(version))
    if not expected or _package_payload(output) != expected:
        raise ValueError("reconstructed delta payload differs from full package")


def _verify_embedded_package(setup: Path, full: Path) -> None:
    # Velopack embeds the full package verbatim inside the signed installer.
    import mmap

    with (full.open("rb") as package, setup.open("rb") as installer,
          mmap.mmap(installer.fileno(), 0, access=mmap.ACCESS_READ) as image):
        start = image.find(package.read(65536))
        package.seek(0)
        if start < 0:
            raise ValueError("Setup does not embed the full package")
        while chunk := package.read(1024 * 1024):
            if image[start:start + len(chunk)] != chunk:
                raise ValueError("Setup embedded package differs")
            start += len(chunk)


# The portable ZIP relocates and renames the Velopack launcher and updater.
SIGNED_PAYLOAD = {
    "Voice Muffin.exe": "Voice Muffin_ExecutionStub.exe",
    "Update.exe": "Squirrel.exe",
    "current/VoiceMuffin.exe": "VoiceMuffin.exe",
    "current/decoder/VoiceMuffinGPU.exe": "decoder/VoiceMuffinGPU.exe",
}


def verify_release_signatures(directory: Path, receipt: dict[str, Any], expected: str) -> None:
    """Bind the recorded publisher to the actual installer, portable files and update package."""
    signing = receipt.get("signing")
    if not isinstance(signing, dict) or signing.get("status") != "SIGNED":
        raise ValueError("release requires a SIGNED receipt")
    setup = directory / f"{PACK_ID}-win-Setup.exe"
    portable = directory / f"{PACK_ID}-win-Portable.zip"
    full = directory / package_name(receipt["pack_version"])
    _verify_embedded_package(setup, full)
    with (tempfile.TemporaryDirectory() as folder, zipfile.ZipFile(portable) as archive,
          zipfile.ZipFile(full) as package):
        paths = [setup]
        for name, source in SIGNED_PAYLOAD.items():
            member = "lib/app/" + source
            if archive.namelist().count(name) != 1 or package.namelist().count(member) != 1:
                raise ValueError(f"missing or duplicate signed payload: {name}")
            path = Path(archive.extract(name, folder))
            if hashlib.sha256(package.read(member)).hexdigest() != _file_sha256(path):
                raise ValueError(f"signed portable/full payload mismatch: {name}")
            paths.append(path)
        if verify_signatures(paths, expected) != signing:
            raise ValueError("Authenticode evidence differs from the release receipt")


def verify_distributed(stage: Path, bundle: Path, work: Path, version: str,
                       native: dict[str, Any], signer: str | None, *,
                       small_fixture: bool = False) -> tuple[Path, dict[str, Any]]:
    full = stage / package_name(version)
    package_metadata(full, version)
    portable = stage / f"{PACK_ID}-win-Portable.zip"
    setup = stage / f"{PACK_ID}-win-Setup.exe"
    extraction = work / "distributed portable with spaces"
    with zipfile.ZipFile(portable) as archive:
        archive.extractall(extraction)
    if not (extraction / ".portable").is_file():
        raise ValueError("portable marker missing")
    current = extraction / "current"
    expected = _package_payload(full)
    # Velopack moves its updater and execution stub to the portable root.
    for name, sha in expected.items():
        path = current / name
        if name == "Squirrel.exe":
            path = extraction / "Update.exe"
        elif name.endswith("_ExecutionStub.exe"):
            path = extraction / "Voice Muffin.exe"
        if not path.is_file() or _file_sha256(path) != sha:
            raise ValueError(f"portable/full payload mismatch: {name}")
    if (current / "BUILD-INFO.json").read_bytes() != (bundle / "BUILD-INFO.json").read_bytes():
        raise ValueError("packaged BUILD-INFO differs")
    _verify_embedded_package(setup, full)
    expected_current = {n for n in expected if n != "Squirrel.exe" and not n.endswith("_ExecutionStub.exe")}
    actual_current = {p.relative_to(current).as_posix() for p in current.rglob("*") if p.is_file()}
    if expected_current != actual_current:
        raise ValueError("portable contains missing or extra application files")
    for path in bundle.rglob("*"):
        distributed = current / path.relative_to(bundle)
        if (path.is_file() and (signer is None or path.name != "VoiceMuffin.exe")
                and (not distributed.is_file() or _file_sha256(path) != _file_sha256(distributed))):
            raise ValueError(f"distributed application input differs: {path.relative_to(bundle)}")
    verify_payload(current, native, small_fixture=small_fixture)
    assert_bundle_allowlist(current)
    report = _run_bundle_verifier(current, work, "distributed")
    signatures = verify_signatures([setup, *(extraction / name for name in SIGNED_PAYLOAD)], signer)
    return report, signatures


def configure_snapshot(snapshot: Path, *, small_fixture: bool) -> None:
    # Only the isolated snapshot can opt into the fixed loopback origins.
    path = snapshot / "src/voice_muffin/core/model_catalog.py"
    source = path.read_bytes()
    if source != Path(model_catalog.__file__).read_bytes() or source.count(b"SMALL_FIXTURE = False") != 1:
        raise ValueError("snapshot model catalog differs from reviewed input")
    if small_fixture:
        path.write_bytes(source.replace(b"SMALL_FIXTURE = False", b"SMALL_FIXTURE = True"))


def fixture_kit(snapshot: Path, work: Path, assets: Path, completed: Path) -> dict[str, Any]:
    from voice_muffin.devtools.model_mirror import release_files

    command = [
        sys.executable, "-m", "PyInstaller", "--onefile", "--name", "VoiceMuffinFixture",
        "--specpath", str(work), "--workpath", str(work / "helper-work"), "--distpath",
        str(completed), "--paths", str(snapshot / "src"), str(snapshot / "tools/testing/model_fixture.py"),
    ]
    subprocess.run(command, cwd=snapshot, check=True)
    target = completed / "assets"
    target.mkdir()
    for file in release_files():
        shutil.copy2(assets / file.name, target / file.name)
    check_tree(target, release_files())
    return file_record(completed / "VoiceMuffinFixture.exe")


def build_release(repo_root: Path, repo_url: str = UPDATE_URL, *, unsigned: bool = False,
                  small_fixture: bool = False, fixture_assets: Path | None = None) -> Path:
    repo_root = repo_root.resolve()
    repo_url = normalized_repo(repo_url)
    identity = read_build_identity(repo_root)
    if small_fixture != (fixture_assets is not None):
        raise ValueError("SmallFixture and FixtureAssets must be supplied together")
    if fixture_assets is not None:
        from voice_muffin.devtools.model_mirror import release_files

        check_tree(fixture_assets, release_files())
    final = repo_root / ("dist/small-fixture" if small_fixture else "dist/release") / identity.pack_version
    if final.exists():
        raise FileExistsError(f"release already exists: {final / RECEIPT}")
    # Refuse before contacting a release host or building binaries. Fixtures never qualify.
    candidate = identity.stable and not small_fixture
    if unsigned and candidate:
        raise ValueError("official releases cannot use --unsigned")
    sign_args, signer = ([], None) if unsigned else signing_options(repo_root, required=candidate)
    with chdir(repo_root):
        preflight(repo_root)
    vpk = require_vpk(repo_root)
    work_root = repo_root / ("build/small-fixture" if small_fixture else "build/release")
    work_root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f"{identity.pack_version}-", dir=work_root))
    print(f"Release {identity.pack_version}; work directory: {work}", flush=True)
    stage = work / "pack"
    stage.mkdir()
    github = Github(repo_url)
    base = github.published_base(identity.version) if candidate else None
    if base:
        github.stage_base(base, stage, vpk)
    snapshot = work / "snapshot"
    snapshot_sources(repo_root, snapshot, identity)
    configure_snapshot(snapshot, small_fixture=small_fixture)
    _validate_portable_source_config(snapshot)
    stage_whisper_for_microphone(snapshot)
    stage_ctranslate2_cpu(repo_root, snapshot)
    native = compile_native(snapshot, work)
    redist = find_msvc_redist_dir()
    frozen = _run_pyinstaller(snapshot, work, identity, redist)
    bundle = work / "assembled bundle with spaces"
    frozen.rename(bundle)
    from voice_muffin.devtools.gpu_build import freeze

    gpu_resource = work / "gpu-version-info.txt"
    write_version_resource(gpu_resource, identity, executable="VoiceMuffinGPU.exe")
    decoder = freeze(snapshot, work / "gpu", snapshot / _WHISPER_VENDOR, redist,
                     identity.pack_version, version_resource=gpu_resource)
    decoder.rename(bundle / "decoder")
    gpu_inputs = analysis_inputs(work / "gpu/analysis/VoiceMuffinGPU/Analysis-00.toc")
    gpu_packages = shipped_distributions(gpu_inputs)[0]
    write_json(work / "gpu/packages.json", {name: dist.version for name, dist in gpu_packages.items()})
    copy_external_data(snapshot, bundle)
    copy_phonetics_data(snapshot, bundle)
    copy_distribution_notices(bundle, shipped_distributions(collected_inputs(work))[0] | gpu_packages)
    copy_platform_notices(bundle, redist)
    from voice_muffin.devtools.prepare_release_sources import copy_release_sources

    copy_release_sources(repo_root, snapshot, bundle)
    write_json(bundle / "THIRD-PARTY-NOTICES/model-provenance.json",
               {asset.id: asdict(asset) for asset in model_catalog.BUNDLED})
    shutil.copy2(snapshot / "packaging/windows/README-PORTABLE.md", bundle)
    shutil.copy2(snapshot / "packaging/windows/VoiceMuffin.ico", bundle)
    # Even the decoder's first signing request must wait for the disclosure checks.
    notes = snapshot / f"packaging/windows/release-notes/{identity.version}.md"
    if not identity.stable:
        notes = work / "dev-notes.md"
        notes.write_text(f"Local development build {identity.pack_version}\n", encoding="utf-8")
    _require_path(notes, "versioned release notes")
    assert_bundle_allowlist(bundle)
    check_bundle(repo_root, bundle, notes, set(_CONFIG_FILES))
    if signer:
        sign_decoder(vpk, bundle / "decoder/VoiceMuffinGPU.exe", sign_args, signer)
    write_build_info(bundle, identity, native, small_fixture=small_fixture)
    verify_payload(bundle, native, small_fixture=small_fixture)
    assembled_report = _run_bundle_verifier(bundle, work, "assembled")
    run_vpk(vpk, "pack", "--packId", PACK_ID, "--packTitle", "Voice Muffin",
            "--packAuthors", AUTHOR, "--packVersion", identity.pack_version,
            "--packDir", str(bundle), "--mainExe", "VoiceMuffin.exe", "--runtime", "win-x64",
            "--channel", CHANNEL, "--icon", str(bundle / "VoiceMuffin.ico"),
            "--outputDir", str(stage), "--releaseNotes", str(notes), *sign_args)
    final_report, signatures = verify_distributed(stage, bundle, work,
                                                  identity.pack_version, native, signer,
                                                  small_fixture=small_fixture)
    if base:
        verify_delta(vpk, stage / base["filename"], stage, identity.pack_version, work)
    names = artifact_names(identity.pack_version, base is not None)
    completed = work / "completed"
    completed.mkdir()
    for name in names:
        shutil.copy2(stage / name, completed / name)
    feed = current_feed(read_json(stage / FEED), identity.pack_version, completed, base is not None)
    full_entry = next(e for e in feed["Assets"] if e["Type"] == "Full")
    if full_entry["NotesMarkdown"].strip() != notes.read_text(encoding="utf-8").strip():
        raise ValueError("packaged release notes differ from selected notes")
    write_json(completed / FEED, feed)
    validate_assets(completed, names)
    # Receipt is written last; all files are immutable inputs to the publisher.
    # Retain per-file inventory for public component/redistribution review.
    distributed_root = work / "distributed portable with spaces"
    write_json(work / "payload-inventory.json", {
        p.relative_to(distributed_root).as_posix(): file_record(p)
        for p in sorted(distributed_root.rglob("*")) if p.is_file()
    })
    component_audit(work, snapshot, distributed_root / "current", redist)
    receipt: dict[str, Any] = {"decoder": decoder_record(bundle, identity.pack_version),
               "schema": "voice-muffin.release-receipt.v1", "commit": identity.commit,
               "tag": identity.tag, "pack_id": PACK_ID, "pack_version": identity.pack_version,
               "channel": CHANNEL, "repo_url": repo_url, "published_base": base,
               "native": native, "signing": signatures,
               "artifacts": {name: file_record(completed / name) for name in sorted(names)}}
    receipt.update(small_fixture=small_fixture, candidate=candidate)
    if fixture_assets is not None:
        receipt["fixture_helper"] = fixture_kit(snapshot, work, fixture_assets, completed)
    write_json(completed / RECEIPT, receipt)
    if identity.stable and read_build_identity(repo_root, built_at=identity.built_at) != identity:
        raise RuntimeError("checkout changed during release build")
    final.parent.mkdir(parents=True, exist_ok=True)
    # On Windows rename fails rather than replacing an existing version directory.
    try:
        completed.rename(final)
    except OSError:
        if final.exists():
            raise FileExistsError(f"release already exists: {final / RECEIPT}") from None
        raise
    for item in (identity.pack_version, signatures["status"], assembled_report,
                 final_report, final / RECEIPT):
        print(item, flush=True)
    return final / RECEIPT


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the Windows x64 release")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--repo-url", default=UPDATE_URL)
    parser.add_argument("--unsigned", action="store_true", help="Skip signing for development or fixtures")
    parser.add_argument("--small-fixture", action="store_true")
    parser.add_argument("--fixture-assets", type=Path)
    args = parser.parse_args(argv)
    build_release(args.repo_root, args.repo_url, unsigned=args.unsigned, small_fixture=args.small_fixture,
                  fixture_assets=args.fixture_assets)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
