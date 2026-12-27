# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""One per-user state folder shared by every component that persists locally."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

# The folder name is part of the installed footprint: changing it orphans every
# existing preference, statistics, timing, and lexicon file.
USER_DATA_FOLDER_NAME = "Voice Muffin"
_FALLBACK_BASE_NAME = ".voice-muffin"
# The optional personal overlay of the shipped configuration (M138).
USER_SETTINGS_FILE_NAME = "settings.toml"
# Reserved for verified downloads (M141A) and runtime sets (M142). Nothing in
# M138 searches `runtimes` or adds it to an import or DLL path.
USER_MODELS_FOLDER_NAME = "models"
USER_RUNTIMES_FOLDER_NAME = "runtimes"


def data_root_for(
    environ: Mapping[str, str] | None = None,
    *,
    home: Path | None = None,
) -> Path:
    """Return the per-user state folder for an environment, without touching disk.

    Windows keeps roaming-free machine state under LOCALAPPDATA. Other
    platforms, and Windows sessions without the variable, fall back to a dot
    folder in the home directory; both keep the same trailing folder name so a
    profile copied between them resolves to the same layout.
    """

    selected = os.environ if environ is None else environ
    local_app_data = selected.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / USER_DATA_FOLDER_NAME
    return (Path.home() if home is None else home) / _FALLBACK_BASE_NAME / USER_DATA_FOLDER_NAME


def data_root_path() -> Path:
    """Return the per-user state folder that survives application upgrades."""

    return data_root_for()


def user_data_dir() -> Path:
    from voice_muffin.core.data_lock import ensure_shared

    root = data_root_path()
    ensure_shared(root)
    return root


def user_settings_path() -> Path:
    """The personal settings overlay; the file is created only by its first save."""

    return user_data_dir() / USER_SETTINGS_FILE_NAME


def user_models_dir() -> Path:
    """Personal model trees, searched before the application's own copies."""

    return user_data_dir() / USER_MODELS_FOLDER_NAME


def user_runtimes_dir() -> Path:
    """Reserved for versioned runtime sets; returned as a path, never created here."""

    return user_data_dir() / USER_RUNTIMES_FOLDER_NAME


def release_data_lock() -> None:
    from voice_muffin.core.data_lock import release_all

    release_all()


@contextmanager
def temporary_data_root(prefix: str) -> Iterator[Path]:
    """Point LOCALAPPDATA at a fresh folder for the block, then release its lock and restore.

    Bundle verification runs inside one so that not even the shared data lock
    resolves or creates anything beside the real personal profile (M138 L6).
    """

    from voice_muffin.core.data_lock import release

    with tempfile.TemporaryDirectory(prefix=prefix) as temp:
        previous = os.environ.get("LOCALAPPDATA")
        os.environ["LOCALAPPDATA"] = temp
        try:
            yield Path(temp)
        finally:
            # Only the temporary folder's lock: a lock the caller already held
            # on its own profile stays in place.
            release(data_root_path())
            if previous is None:
                os.environ.pop("LOCALAPPDATA", None)
            else:
                os.environ["LOCALAPPDATA"] = previous


__all__ = [
    "USER_DATA_FOLDER_NAME",
    "USER_MODELS_FOLDER_NAME",
    "USER_RUNTIMES_FOLDER_NAME",
    "USER_SETTINGS_FILE_NAME",
    "data_root_for",
    "data_root_path",
    "release_data_lock",
    "temporary_data_root",
    "user_data_dir",
    "user_models_dir",
    "user_runtimes_dir",
    "user_settings_path",
]
