# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Reading and merging the personal settings overlay onto the shipped configuration.

The overlay uses the configuration's own schema. Tables merge key by key;
every other value, arrays included, replaces the base value whole. Nothing is
coerced, appended or dropped here: validation of the merged mapping is the
configuration loader's job.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

UTF8_BOM = b"\xef\xbb\xbf"


class _Unset:
    """A base key the overlay adds; TOML has no null, so None stands for it in JSON."""

    def __repr__(self) -> str:
        return "<unset>"


UNSET: Any = _Unset()


@dataclass(frozen=True, slots=True)
class SettingsOverride:
    """One overlay leaf: a scalar or a whole array, with the base value it replaces."""

    path: tuple[str, ...]
    base: object
    value: object

    @property
    def key(self) -> str:
        return dotted_key(self.path)


def decode_toml(data: bytes, origin: Path | str) -> dict[str, Any]:
    """Strict UTF-8 without a byte-order mark, parsed by tomllib (duplicates rejected)."""

    if data.startswith(UTF8_BOM):
        raise ValueError(f"{origin} must be UTF-8 without a byte-order mark")
    text = data.decode("utf-8")
    return tomllib.loads(text)


def read_overlay_bytes(path: Path) -> bytes | None:
    """The overlay's bytes, or None when it does not exist.

    Only a missing target counts as absent: a directory, a broken link or any
    other read failure is an error the caller reports.
    """

    try:
        return path.read_bytes()
    except FileNotFoundError:
        if os.path.lexists(path):
            raise FileNotFoundError(f"settings file is a broken link: {path}") from None
        return None


def merge_mappings(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    """A fresh mapping: tables merge recursively, everything else replaces."""

    merged: dict[str, Any] = {key: _copy(value) for key, value in base.items()}
    for key, value in overlay.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = merge_mappings(current, value)
        else:
            # A shape mismatch is passed on for validation to report.
            merged[key] = _copy(value)
    return merged


def overlay_overrides(
    base: Mapping[str, Any], overlay: Mapping[str, Any]
) -> tuple[SettingsOverride, ...]:
    """Every supplied leaf in dotted-key order, including values equal to the base."""

    records: list[SettingsOverride] = []

    def walk(prefix: tuple[str, ...], node: Mapping[str, Any], base_node: object) -> None:
        for key, value in node.items():
            path = (*prefix, key)
            base_value = base_node.get(key, UNSET) if isinstance(base_node, Mapping) else UNSET
            if isinstance(value, dict):
                walk(path, value, base_value)
            else:
                records.append(SettingsOverride(path, base_value, value))

    walk((), overlay, base)
    return tuple(sorted(records, key=lambda record: record.path))


def dotted_key(path: tuple[str, ...]) -> str:
    return ".".join(part if _bare(part) else _quoted(part) for part in path)


def _bare(part: str) -> bool:
    return bool(part) and all(char.isascii() and (char.isalnum() or char in "-_") for char in part)


def _quoted(part: str) -> str:
    import json

    return json.dumps(part, ensure_ascii=False)


def _copy(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy(item) for item in value]
    return value


__all__ = [
    "UNSET",
    "UTF8_BOM",
    "SettingsOverride",
    "decode_toml",
    "dotted_key",
    "merge_mappings",
    "overlay_overrides",
    "read_overlay_bytes",
]
