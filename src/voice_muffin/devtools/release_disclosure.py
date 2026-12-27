# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Local disclosure checks for the public Git tree and the Windows release payload."""

from __future__ import annotations

import io
import re
import tomllib
import zipfile
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import IO

# Publisher certificates, third-party attribution and developer paths are intentionally public.
_PRIVATE_DIRS = {".azure", ".signing", "private", "private_tools"}
_PRIVATE_FILES = {
    "artifact-signing.json", "signing.toml", "signing.md", "release-build.json",
    "export_public_snapshot.py", "disclosure.toml", "audit_port.py", "port_manifest.yaml",
}
# Keep the README's user guides in the source ZIP without sweeping in planning documents.
PUBLIC_GUIDES = {
    "BUILDING.md", "RELEASING.md", "start-gui.bat", "requirements-docs.txt", "zensical.toml",
    "manual/index.md", "manual/start.md", "manual/commands.md", "manual/dictation.md",
    "manual/editing.md", "manual/mouse.md", "manual/windows.md", "manual/customize.md",
    "manual/privacy.md", "manual/settings.md", "manual/troubleshooting.md",
    "manual/reference-sheet.html", "manual/assets/reference-sheet.png", "output/pdf/Voice-Muffin-Reference-Sheet.pdf",
    "manual/assets/muffin.png", "manual/assets/manual.css", "manual/assets/topics.svg",
    "manual/assets/voice-examples.svg",
}
_SOURCE_FILES = {
    *PUBLIC_GUIDES,
    "pyproject.toml", "setup.py", "README.md", "LICENSE", ".gitignore", ".vsconfig",
    "MANIFEST.in", "build-release.ps1", "build-release.bat", "docs/phonetic-selection.md",
    "docs/windows-signing.md", "tools/setup_signing.py",
}


def allowed_source(path: Path, config: set[Path]) -> bool:
    """Keep the project source ZIP narrower than the contributor checkout."""
    name = path.as_posix()
    if name in _SOURCE_FILES or path in config:
        return True
    if path.is_relative_to("src/voice_muffin") or path.is_relative_to("src/muffin_whisper"):
        return (path.name != "audit_port.py"
                and path.suffix in {".py", ".pyi", ".c", ".h", ".typed", ".pcm"})
    if path.is_relative_to("fonts"):
        return path.suffix in {".ttf", ".txt"}
    # Include the modified Whisper sources and licence, never the staged CPU wheel.
    if path.is_relative_to("packaging/windows/vendor"):
        return (path.is_relative_to("packaging/windows/vendor/faster_whisper")
                or name in {"packaging/windows/vendor/NOTICE.txt",
                            "packaging/windows/vendor/faster-whisper-LICENSE.txt"})
    return (path.is_relative_to("packaging/windows/notices")
            or name in {"packaging/windows/README-PORTABLE.md", "packaging/windows/VoiceMuffin.ico",
                        "packaging/windows/VoiceMuffin.spec", "packaging/windows/VoiceMuffinGPU.spec",
                        "packaging/windows/gpu_client.py", "packaging/windows/third-party-sources.json"}
            or (path.is_relative_to("packaging/windows/release-notes") and path.suffix == ".md")
            or (path.suffix == ".py" and (path.is_relative_to("packaging/windows/hooks")
                                         or path.is_relative_to("packaging/windows/runtime_hooks"))))


def _markers(repo: Path) -> tuple[bytes, ...]:
    # A separate release checkout can use an ignored copy without exporting private data.
    markers: set[bytes] = set()
    for policy in (repo / "private/disclosure.toml", repo / ".signing/disclosure.toml"):
        if not policy.is_file():
            continue
        with policy.open("rb") as stream:
            values = tomllib.load(stream).get("identifiers")
        if not isinstance(values, list) or not values or not all(
                isinstance(v, str) and v.strip() for v in values):
            raise ValueError(f"invalid disclosure identifiers in {policy}")
        markers.update(value.lower().encode(encoding) for value in values
                       for encoding in ("utf-8", "utf-16le"))
    return tuple(markers)


def _check_path(name: str, *, bundle: bool) -> None:
    path = PurePosixPath(name.replace("\\", "/").casefold())
    if (path.is_absolute() or ".." in path.parts or not path.parts
            or path.parts[0] in {"build", "dist"} or _PRIVATE_DIRS.intersection(path.parts)
            or path.name in _PRIVATE_FILES or path.name.startswith(("signing.toml.", "artifact-signing.json."))
            or path.suffix in {".pfx", ".p12", ".key"}
            or path.is_relative_to("config/commands/optional")
            or (bundle and (path.is_relative_to("tools/testing") or
                            path.name in {"model_fixture.py", "model_tls_check.py", "voicemuffinfixture.exe"}))):
        raise ValueError(f"private release path: {name}")


# Also catch renamed local files without banning generic instructions mentioning a filename.
_SIGNING_DATA = re.compile(
    rb'(?im)^[ \t]*(?:azure_trusted_sign_file|sign_params)[ \t]*=[ \t]*["\x27]'
    rb'|["\x27]CodeSigningAccountName["\x27]\s*:\s*"[^"]+"'
    rb'|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'
)


def _scan(name: str, stream: IO[bytes], markers: tuple[bytes, ...], *, bundle: bool) -> None:
    _check_path(name, bundle=bundle)
    if any(marker in name.lower().encode() for marker in markers):
        raise ValueError("private identifier in a release filename")
    # Read large model files in chunks and retain enough overlap for split identifiers.
    overlap = max(512, max(map(len, markers), default=0))
    tail = b""
    while chunk := stream.read(1024 * 1024):
        data = tail + chunk.lower()
        if any(marker in data for marker in markers):
            raise ValueError(f"private identifier in {name}")
        if (any(token in data for token in (b"azure_trusted_sign_file", b"sign_params",
                                            b"codesigningaccountname", b"private key-----"))
                and _SIGNING_DATA.search(data)):
            raise ValueError(f"signing material in {name}")
        tail = data[-overlap:]


def check_snapshot(repo: Path, files: Mapping[str, bytes]) -> None:
    markers = _markers(repo)
    for name, data in files.items():
        _scan(name, io.BytesIO(data), markers, bundle=False)


def check_bundle(repo: Path, bundle: Path, notes: Path, config: set[Path]) -> None:
    """Inspect the assembled files and decompress our corresponding source before signing."""
    markers = _markers(repo)
    with notes.open("rb") as stream:
        _scan(notes.name, stream, markers, bundle=True)
    for path in bundle.rglob("*"):
        if path.is_file():
            with path.open("rb") as stream:
                _scan(path.relative_to(bundle).as_posix(), stream, markers, bundle=True)
    with zipfile.ZipFile(bundle / "sources/voice-muffin.zip") as archive:
        seen = set()
        for entry in archive.infolist():
            name = entry.filename
            if (name.casefold() in seen or "\\" in name or not allowed_source(Path(name), config)):
                raise ValueError(f"unexpected project source entry: {name}")
            seen.add(name.casefold())
            with archive.open(entry) as source:
                _scan(name, source, markers, bundle=True)
