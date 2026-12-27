# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from voice_muffin.release_identity import is_pack_version


def packaged_build_date() -> str | None:
    """Read the fixed build timestamp for the optional packaged HOME footer."""

    # Source launches must not inherit a date from leftover portable metadata.
    if not getattr(sys, "frozen", False):
        return None
    try:
        # The manifest is beside the executable, outside PyInstaller's _internal.
        path = Path(sys.executable).resolve().parent / "BUILD-INFO.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("schema") != "voice-muffin.release-build.v1":
            return None
        timestamp = payload.get("built_at_utc")
        if not isinstance(timestamp, str):
            return None
        built_at = datetime.fromisoformat(timestamp)
        # An unzoned value cannot identify a build time independently of this PC.
        if built_at.tzinfo is None:
            return None
        return built_at.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    except (OSError, ValueError, OverflowError):
        # Optional build metadata must never prevent the application from opening.
        return None


def display_version() -> str:
    """Return the packed SemVer, or identify an unpackaged source launch."""
    from voice_muffin import __version__

    if not getattr(sys, "frozen", False):
        return f"{__version__} (source run)"
    try:
        manifest = json.loads((Path(sys.executable).resolve().parent / "BUILD-INFO.json")
                              .read_text(encoding="utf-8"))
        if isinstance(manifest, dict) and manifest.get("schema") == "voice-muffin.release-build.v1":
            version = manifest.get("pack_version")
            if isinstance(version, str) and is_pack_version(version):
                return version
    except (ValueError, OSError):
        pass
    return "Packaged version unavailable"
