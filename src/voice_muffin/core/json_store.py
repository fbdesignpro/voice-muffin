# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Strict, atomic JSON documents for every per-user store the program writes."""

from __future__ import annotations

import json
from collections.abc import Mapping
from hashlib import sha256
from itertools import count
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Literal, TypeAlias, cast

from voice_muffin.core.file_replace import replace_file

BACKUP_SUFFIX = ".bak"


# Why a file could not be used, in the terms a person can act on: another program
# holds it, it is not a document at all, its sections are another version's, it is
# for another language, something inside it is wrong, or it is fine by itself but
# does not fit with the built-in entries.
StoreFailureCause: TypeAlias = Literal[
    "unreadable", "damaged", "format", "locale", "content", "conflict"
]
STORE_FAILURE_CAUSES: frozenset[str] = frozenset(
    {"unreadable", "damaged", "format", "locale", "content", "conflict"}
)


class StoreDamagedError(ValueError):
    """The bytes are not a JSON document."""


class StoreFormatError(ValueError):
    """A document whose sections this version does not know or cannot find."""


class StoreLocaleError(ValueError):
    """A valid document for a language the session does not use."""


class StoreConflictError(ValueError):
    """A valid document that cannot be combined with the built-in entries."""


def failure_cause(exc: Exception) -> StoreFailureCause:
    if isinstance(exc, OSError):
        return "unreadable"
    if isinstance(exc, (StoreDamagedError, UnicodeDecodeError)):
        return "damaged"
    if isinstance(exc, StoreFormatError):
        return "format"
    if isinstance(exc, StoreConflictError):
        return "conflict"
    return "locale" if isinstance(exc, StoreLocaleError) else "content"


class AuthoringConflictError(RuntimeError):
    """An authored edit was based on content that is no longer current."""


class StoreChangedOnDiskError(AuthoringConflictError):
    """Another program rewrote a store file after this process last read it."""

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(
            f"{path} changed on disk since it was loaded; reload it before saving"
        )


class StoreUnusableError(AuthoringConflictError):
    """A save over a file that failed to load, whose contents nothing here knows."""

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(
            f"{path} could not be loaded, so nothing is saved over it; "
            "repair it and reload, or start over"
        )


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Refuse a document where one key silently overrides an earlier one."""

    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def read_json_document(path: Path, *, noun: str = "store") -> Mapping[str, object]:
    """Parse one store file strictly; OSError means unreadable, ValueError invalid."""

    # utf-8-sig, not utf-8: a store this module writes never has a BOM, but a
    # hand edit saved by a Windows editor may, and a BOM is not valid JSON.
    text = path.read_text(encoding="utf-8-sig")
    try:
        raw = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise StoreDamagedError(f"invalid JSON: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise StoreDamagedError(f"{noun} must be a JSON object")
    return cast(Mapping[str, object], raw)


def write_json_document(path: Path, data: Mapping[str, object]) -> None:
    """Replace a store atomically, in UTF-8 without a byte-order mark."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        # A unique sibling avoids partial files and concurrent-instance temp
        # collisions; close it before replacing the destination on Windows.
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(data, temporary, ensure_ascii=False, indent=2, sort_keys=True)
            temporary.write("\n")
        # Not `Path.replace`: a scanner that opens the store right after one
        # save must not make the next save fail on Windows.
        replace_file(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                # Cleanup must not hide the original write failure from the UI.
                pass


def write_backup(path: Path) -> Path | None:
    """Copy a file aside before its contents are replaced.

    An earlier backup is never overwritten: it may be the only copy of what the
    user still wants back.
    """

    if not path.is_file():
        return None
    content = path.read_bytes()
    for number in count(1):
        suffix = BACKUP_SUFFIX if number == 1 else f"{BACKUP_SUFFIX}{number}"
        backup_path = path.with_name(path.name + suffix)
        if not backup_path.exists():
            backup_path.write_bytes(content)
            return backup_path
        if backup_path.read_bytes() == content:
            return backup_path
    raise AssertionError("unreachable")


def disk_revision(path: Path) -> str | None:
    """Identify a file's exact bytes; None while it does not exist.

    Content rather than a timestamp: a category-only edit by another program
    must be noticed even when it lands within one file-system clock tick.
    """

    try:
        return sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


__all__ = [
    "BACKUP_SUFFIX",
    "STORE_FAILURE_CAUSES",
    "AuthoringConflictError",
    "StoreChangedOnDiskError",
    "StoreConflictError",
    "StoreDamagedError",
    "StoreFailureCause",
    "StoreFormatError",
    "StoreLocaleError",
    "StoreUnusableError",
    "disk_revision",
    "failure_cause",
    "read_json_document",
    "write_backup",
    "write_json_document",
]
