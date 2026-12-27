# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""What an application entry is: how it is recognized, what it changes, and its note.

An entry is recognized by its program (the executable's name, as `code` or
`chrome`) and/or by text in the window title. Its behaviors are a closed set,
so data can turn a behavior on for an application but never invent one.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, TypeAlias, cast

from voice_muffin.context.app_rules import normalize_application_id
from voice_muffin.context.model import WindowInfo

TypingMode: TypeAlias = Literal["default", "smart", "exact"]
TYPING_MODES: tuple[TypingMode, ...] = ("default", "smart", "exact")

# Reviewed bounds: matching runs for every capture, so an entry stays small.
APPLICATION_MAX_COUNT = 256
APPLICATION_MAX_ID_CHARS = 64
APPLICATION_MAX_LABEL_CHARS = 80
APPLICATION_MAX_PROGRAMS = 32
APPLICATION_MAX_TITLE_TEXTS = 16
APPLICATION_MAX_TITLE_TEXT_CHARS = 128
APPLICATION_MAX_NOTE_CHARS = 2_000

_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def window_program(window: WindowInfo) -> str | None:
    """The window's program as entries name it, or None when the window has none."""

    try:
        return normalize_application_id(window.app_id or window.app_name)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class ApplicationMatch:
    """Which windows an entry is about; every given part must match."""

    programs: tuple[str, ...] = ()
    # Compared without case; kept exactly as written, since a leading space can matter.
    title_contains: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.programs, tuple) or not all(
            isinstance(value, str) for value in self.programs
        ):
            raise TypeError("application programs must be a tuple of strings")
        if not isinstance(self.title_contains, tuple) or not all(
            isinstance(value, str) for value in self.title_contains
        ):
            raise TypeError("application title texts must be a tuple of strings")
        programs = tuple(dict.fromkeys(normalize_application_id(v) for v in self.programs))
        object.__setattr__(self, "programs", programs)
        if len(programs) > APPLICATION_MAX_PROGRAMS:
            raise ValueError(f"an application lists more than {APPLICATION_MAX_PROGRAMS} programs")
        if len(self.title_contains) > APPLICATION_MAX_TITLE_TEXTS:
            raise ValueError(
                f"an application lists more than {APPLICATION_MAX_TITLE_TEXTS} title texts"
            )
        for text in self.title_contains:
            if not text.strip():
                raise ValueError("a window title text must not be empty")
            if len(text) > APPLICATION_MAX_TITLE_TEXT_CHARS:
                raise ValueError(
                    "a window title text is longer than "
                    f"{APPLICATION_MAX_TITLE_TEXT_CHARS} characters"
                )
        if len({text.casefold() for text in self.title_contains}) != len(self.title_contains):
            raise ValueError("a window title text is listed twice")
        if not programs and not self.title_contains:
            raise ValueError("an application needs a program name or a window title text")

    @property
    def rank(self) -> int:
        """How specific the match is: 0 program and title, 1 title only, 2 program only."""

        if self.programs and self.title_contains:
            return 0
        return 1 if self.title_contains else 2

    def matches(self, window: WindowInfo) -> bool:
        if self.programs and window_program(window) not in self.programs:
            return False
        if self.title_contains:
            title = window.title.casefold()
            return any(text.casefold() in title for text in self.title_contains)
        return True


@dataclass(frozen=True)
class ApplicationBehaviors:
    """What an entry changes. `default` typing defers to other entries and the setting."""

    typing: TypingMode = "default"
    # A selected grid cell that reports itself read-only takes typing as a fresh entry.
    cell_entry: bool = False
    # Built in only: the Google Docs accessibility check, whose heuristics fit Docs alone.
    docs_accessibility: bool = False

    def __post_init__(self) -> None:
        if self.typing not in TYPING_MODES:
            raise ValueError("application typing must be default, smart, or exact")
        for name in ("cell_entry", "docs_accessibility"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"application {name} must be a boolean")


@dataclass(frozen=True)
class ApplicationDefinition:
    id: str
    label: str
    match: ApplicationMatch
    behaviors: ApplicationBehaviors = ApplicationBehaviors()
    # The user's or the author's own words, shown as written.
    note: str = ""

    def __post_init__(self) -> None:
        if (
            not isinstance(self.id, str)
            or not _ID_RE.fullmatch(self.id)
            or len(self.id) > APPLICATION_MAX_ID_CHARS
        ):
            raise ValueError(f"invalid application id: {self.id!r}")
        if not isinstance(self.label, str):
            raise TypeError("application label must be a string")
        label = self.label.strip()
        if not label:
            raise ValueError(f"application {self.id!r} needs a name")
        if len(label) > APPLICATION_MAX_LABEL_CHARS:
            raise ValueError(
                f"application name is longer than {APPLICATION_MAX_LABEL_CHARS} characters"
            )
        object.__setattr__(self, "label", label)
        if not isinstance(self.note, str):
            raise TypeError("application note must be a string")
        if len(self.note) > APPLICATION_MAX_NOTE_CHARS:
            raise ValueError(
                f"application note is longer than {APPLICATION_MAX_NOTE_CHARS} characters"
            )
        object.__setattr__(self, "note", self.note.strip())
        if not isinstance(self.match, ApplicationMatch):
            raise TypeError("application match must be an ApplicationMatch")
        if not isinstance(self.behaviors, ApplicationBehaviors):
            raise TypeError("application behaviors must be ApplicationBehaviors")


# -- data form -------------------------------------------------------------------

_ENTRY_KEYS = frozenset({"label", "match", "behaviors", "note"})
_MATCH_KEYS = frozenset({"programs", "title_contains"})
_BUILTIN_BEHAVIOR_KEYS = frozenset({"typing", "cell_entry", "docs_accessibility"})
_USER_BEHAVIOR_KEYS = frozenset({"typing", "cell_entry"})


def application_from_data(
    entry_id: str, raw: object, *, builtin: bool, context: str
) -> ApplicationDefinition:
    """One entry from its authored form; a user entry cannot turn the Docs check on."""

    where = f"{context} application {entry_id!r}"
    entry = _mapping(raw, where)
    _exact_keys(entry, _ENTRY_KEYS, where)
    match = _mapping(entry["match"], f"{where} match")
    _exact_keys(match, _MATCH_KEYS, f"{where} match")
    behaviors = _mapping(entry["behaviors"], f"{where} behaviors")
    _exact_keys(
        behaviors, _BUILTIN_BEHAVIOR_KEYS if builtin else _USER_BEHAVIOR_KEYS,
        f"{where} behaviors",
    )
    try:
        return ApplicationDefinition(
            id=entry_id,
            label=cast(str, entry["label"]),
            match=ApplicationMatch(
                programs=_strings(match["programs"], f"{where} programs"),
                title_contains=_strings(match["title_contains"], f"{where} title_contains"),
            ),
            behaviors=ApplicationBehaviors(
                typing=cast(TypingMode, behaviors["typing"]),
                cell_entry=cast(bool, behaviors["cell_entry"]),
                docs_accessibility=cast(bool, behaviors.get("docs_accessibility", False)),
            ),
            note=cast(str, entry["note"]),
        )
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"{where}: {exc}") from exc


def application_to_data(entry: ApplicationDefinition, *, builtin: bool) -> dict[str, object]:
    behaviors: dict[str, object] = {
        "typing": entry.behaviors.typing,
        "cell_entry": entry.behaviors.cell_entry,
    }
    if builtin:
        behaviors["docs_accessibility"] = entry.behaviors.docs_accessibility
    return {
        "label": entry.label,
        "match": {
            "programs": list(entry.match.programs),
            "title_contains": list(entry.match.title_contains),
        },
        "behaviors": behaviors,
        "note": entry.note,
    }


def _mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise TypeError(f"{context} must be a mapping with text keys")
    return cast(Mapping[str, object], value)


def _exact_keys(value: Mapping[str, object], keys: frozenset[str], context: str) -> None:
    missing, unknown = sorted(keys - set(value)), sorted(set(value) - keys)
    if missing:
        raise ValueError(f"{context} is missing key(s): {', '.join(missing)}")
    if unknown:
        raise ValueError(f"{context} has unknown key(s): {', '.join(unknown)}")


def _strings(value: object, context: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise TypeError(f"{context} must be a list of strings")
    return tuple(value)


__all__ = [
    "APPLICATION_MAX_COUNT",
    "APPLICATION_MAX_ID_CHARS",
    "APPLICATION_MAX_LABEL_CHARS",
    "APPLICATION_MAX_NOTE_CHARS",
    "APPLICATION_MAX_PROGRAMS",
    "APPLICATION_MAX_TITLE_TEXTS",
    "APPLICATION_MAX_TITLE_TEXT_CHARS",
    "TYPING_MODES",
    "ApplicationBehaviors",
    "ApplicationDefinition",
    "ApplicationMatch",
    "TypingMode",
    "application_from_data",
    "application_to_data",
    "window_program",
]
