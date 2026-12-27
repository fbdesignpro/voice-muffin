# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Style-preserving edits of the sparse personal settings document (M138 L5).

Independent of model loading so later milestones can persist other choices
(M142's acceleration consent) through the same operation. Each edit is
checked semantically: the edited document must parse with tomllib to exactly
the original mapping plus the one intended change, or the edit is refused and
the original bytes stay untouched. The document is never regenerated.
"""

from __future__ import annotations

import copy
import tomllib
from typing import Any

from voice_muffin.core.settings_overlay import UTF8_BOM

SettingValue = str | int | float | bool


class UnsupportedSettingsEdit(ValueError):
    """The document cannot take this edit while keeping everything else as written."""


def set_setting(document: bytes | None, path: tuple[str, ...], value: SettingValue) -> bytes:
    """Return the document with one key set, adding its table or key when missing.

    `document` None means no file yet: the result is just that table and key.
    Comments, unrelated keys, ordering and CRLF line endings are kept.
    """

    if not path:
        raise ValueError("a setting path needs at least one key")
    if document is not None and document.startswith(UTF8_BOM):
        raise UnsupportedSettingsEdit("settings file must be UTF-8 without a byte-order mark")
    text = "" if document is None else document.decode("utf-8")
    original = tomllib.loads(text)
    expected = copy.deepcopy(original)
    _assign(expected, path, value)

    import tomlkit  # Lazily: only a save needs the editor.

    try:
        edited = tomlkit.parse(text)
        container: Any = edited
        for part in path[:-1]:
            if part not in container:
                container[part] = tomlkit.table()
            container = container[part]
        container[path[-1]] = value
        result = tomlkit.dumps(edited)
    except Exception as exc:  # Any editor failure refuses the edit.
        raise UnsupportedSettingsEdit(
            f"cannot set {'.'.join(path)} in the settings file: {type(exc).__name__}: {exc}"
        ) from exc
    if "\r\n" in text and "\n" not in text.replace("\r\n", ""):
        # The editor writes new lines as LF; keep a consistently CRLF file CRLF.
        result = result.replace("\r\n", "\n").replace("\n", "\r\n")
    try:
        parsed = tomllib.loads(result)
    except tomllib.TOMLDecodeError as exc:
        raise UnsupportedSettingsEdit(f"the edited settings would not parse: {exc}") from exc
    if parsed != expected:
        raise UnsupportedSettingsEdit(
            f"setting {'.'.join(path)} would change more than that one value"
        )
    return result.encode("utf-8")


def _assign(mapping: dict[str, Any], path: tuple[str, ...], value: SettingValue) -> None:
    node = mapping
    for part in path[:-1]:
        child = node.setdefault(part, {})
        if not isinstance(child, dict):
            raise UnsupportedSettingsEdit(f"{part} in the settings file is not a table")
        node = child
    node[path[-1]] = value


__all__ = ["SettingValue", "UnsupportedSettingsEdit", "set_setting"]
