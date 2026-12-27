# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Application-aware context adjudication: the detectors and how verdicts combine.

After the platform layer captures a snapshot, :func:`adjudicate_snapshot` runs
the given rules against the foreground window and adjusts effective context
fields for known provider quirks, attaching structured :class:`ContextHint`
values for downstream consumers and the UI.

Which windows a detector runs for is data: the application entries compile
their behaviors into rules (`voice_muffin.applications.rules`). The Google
Docs detector still keys on English accessibility-shell labels and keeps its
own English ``" - Google Docs"`` title guard, because its heuristics are only
valid on Docs pages. Positive body text, explicit screen-reader-off evidence,
a degraded accessibility shell, and an unverified possibly-empty document have
distinct hint ids.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Literal, TypeAlias, cast

from voice_muffin.context.model import ContextHint, TextEntryMode, WindowInfo
from voice_muffin.platform.base import CaptureGroup, PlatformContextSnapshot

# Google Docs degraded accessibility-shell adjudication.
DOCS_DEGRADED_RULE_ID = "google_docs_degraded_a11y"
DOCS_A11Y_OK_HINT_ID = "docs_a11y_ok"
DOCS_DEGRADED_HINT_ID = "docs_braille_off_or_empty"
DOCS_SCREEN_READER_OFF_HINT_ID = "docs_screen_reader_off"
DOCS_A11Y_UNVERIFIED_EMPTY_HINT_ID = "docs_a11y_unverified_empty"

# Keyboard-editable grid-cell adjudication (Google Sheets and the like).
GRID_CELL_ENTRY_RULE_ID = "grid_cell_entry"
GRIDCELL_KEYBOARD_EDITABLE_HINT_ID = "gridcell_keyboard_editable"
GRIDCELL_FRESH_ENTRY_HINT_ID = "gridcell_fresh_entry"

_DOCS_TITLE_MARKER = " - google docs"
_DOCS_SHELL_PREFIX = "document content"
_DOCS_SHELL_MAX_CHARS = 200
_GRIDCELL_ROLE = "data_item (50029)"
_OBJECT_REPLACEMENT_CHAR = "￼"
_SCREEN_READER_DISABLED_MARKER = "screen reader support disabled"

SelectionPredicateValue: TypeAlias = Literal["collapsed", "noncollapsed"]
PredicateContextSource: TypeAlias = Literal["endpoint", "execution_observation"]
PredicateKey: TypeAlias = Literal[
    "app",
    "document_language",
    "document_uri_present",
    "focus_role",
    "focus_editable",
    "selection",
    "syntax_language",
    "surrounding_available",
    "profile_id",
    "locale",
]

PREDICATE_KEYS: frozenset[str] = frozenset(
    {
        "app",
        "document_language",
        "document_uri_present",
        "focus_role",
        "focus_editable",
        "selection",
        "syntax_language",
        "surrounding_available",
        "profile_id",
        "locale",
    }
)
_PREDICATE_STRING_KEYS = frozenset(
    {
        "app",
        "document_language",
        "focus_role",
        "syntax_language",
        "profile_id",
        "locale",
    }
)
_PREDICATE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._+ #()/:-]*$")
_PROFILE_ID_RE = re.compile(r"^[a-z][a-z0-9_-]*$")
_LOCALE_RE = re.compile(r"^[a-z]{2,3}(?:-[a-z0-9]{2,8})+$")
_MAX_PREDICATE_VALUE_CHARS = 128


@dataclass(frozen=True)
class ContextPredicate:
    """The complete, bounded M17 configuration predicate schema."""

    app: str | None = None
    document_language: str | None = None
    document_uri_present: bool | None = None
    focus_role: str | None = None
    focus_editable: bool | None = None
    selection: SelectionPredicateValue | None = None
    syntax_language: str | None = None
    surrounding_available: bool | None = None
    profile_id: str | None = None
    locale: str | None = None

    def __post_init__(self) -> None:
        for key in _PREDICATE_STRING_KEYS:
            value = getattr(self, key)
            if value is not None:
                object.__setattr__(
                    self,
                    key,
                    normalize_predicate_value(cast(PredicateKey, key), value),
                )
        for key in (
            "document_uri_present",
            "focus_editable",
            "surrounding_available",
        ):
            value = getattr(self, key)
            if value is not None and type(value) is not bool:
                raise TypeError(f"context predicate {key} must be a boolean")
        if self.selection not in {None, "collapsed", "noncollapsed"}:
            raise ValueError(
                "context predicate selection must be collapsed or noncollapsed"
            )

    @property
    def configured_keys(self) -> frozenset[PredicateKey]:
        return cast(
            frozenset[PredicateKey],
            frozenset(
                key
                for key in PREDICATE_KEYS
                if getattr(self, key) is not None
            ),
        )


@dataclass(frozen=True)
class PredicateContextView:
    """Categorical facts from one explicitly declared target source."""

    source: PredicateContextSource
    app: str | None = None
    document_language: str | None = None
    document_uri_present: bool | None = None
    focus_role: str | None = None
    focus_editable: bool | None = None
    selection: SelectionPredicateValue | None = None
    syntax_language: str | None = None
    surrounding_available: bool | None = None
    profile_id: str | None = None
    locale: str | None = None
    unavailable_fields: frozenset[PredicateKey] = frozenset()

    def __post_init__(self) -> None:
        if self.source not in {"endpoint", "execution_observation"}:
            raise ValueError(f"unsupported predicate context source: {self.source!r}")
        if not isinstance(self.unavailable_fields, frozenset):
            raise TypeError("predicate unavailable_fields must be a frozenset")
        unknown = set(self.unavailable_fields) - PREDICATE_KEYS
        if unknown:
            raise ValueError(
                "predicate view contains unknown unavailable fields: "
                + ", ".join(sorted(unknown))
            )
        for key in _PREDICATE_STRING_KEYS:
            value = getattr(self, key)
            if value is not None:
                object.__setattr__(
                    self,
                    key,
                    normalize_predicate_value(cast(PredicateKey, key), value),
                )
        for key in (
            "document_uri_present",
            "focus_editable",
            "surrounding_available",
        ):
            value = getattr(self, key)
            if value is not None and type(value) is not bool:
                raise TypeError(f"predicate view {key} must be a boolean")
        if self.selection not in {None, "collapsed", "noncollapsed"}:
            raise ValueError(
                "predicate view selection must be collapsed or noncollapsed"
            )


@dataclass(frozen=True)
class ContextPredicateEvaluation:
    """A privacy-safe categorical predicate result."""

    matches: bool
    unavailable_keys: tuple[PredicateKey, ...] = ()
    mismatched_keys: tuple[PredicateKey, ...] = ()

    def __post_init__(self) -> None:
        if type(self.matches) is not bool:
            raise TypeError("predicate evaluation matches must be a boolean")
        if set(self.unavailable_keys) & set(self.mismatched_keys):
            raise ValueError("predicate keys cannot be unavailable and mismatched")
        if self.matches and (self.unavailable_keys or self.mismatched_keys):
            raise ValueError("a matching predicate cannot report failed keys")


def normalize_application_id(value: str) -> str:
    """Normalize a generic executable/application id without app-specific cases."""

    if not isinstance(value, str):
        raise TypeError("application identifier must be a string")
    normalized = value.strip().replace("\\", "/").rsplit("/", 1)[-1].casefold()
    normalized = normalized.removesuffix(".exe")
    return _validate_predicate_string("app", normalized)


def normalize_predicate_value(key: PredicateKey, value: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"context predicate {key} must be a string")
    if key == "app":
        return normalize_application_id(value)
    normalized = value.strip().casefold()
    if not normalized:
        raise ValueError(f"context predicate {key} must not be empty")
    if len(normalized) > _MAX_PREDICATE_VALUE_CHARS:
        raise ValueError(
            f"context predicate {key} exceeds "
            f"{_MAX_PREDICATE_VALUE_CHARS} characters"
        )
    if key == "profile_id":
        if not _PROFILE_ID_RE.fullmatch(normalized):
            raise ValueError(f"invalid context predicate profile_id: {value!r}")
        return normalized
    if key == "locale":
        if not _LOCALE_RE.fullmatch(normalized):
            raise ValueError(f"invalid context predicate locale: {value!r}")
        return normalized
    return _validate_predicate_string(key, normalized)


def evaluate_context_predicate(
    predicate: ContextPredicate,
    view: PredicateContextView,
) -> ContextPredicateEvaluation:
    """Evaluate only the named source; unavailable facts are typed nonmatches."""

    if not isinstance(predicate, ContextPredicate):
        raise TypeError("predicate must be a ContextPredicate")
    if not isinstance(view, PredicateContextView):
        raise TypeError("predicate view must be a PredicateContextView")
    unavailable: list[PredicateKey] = []
    mismatched: list[PredicateKey] = []
    for key in sorted(predicate.configured_keys):
        actual = getattr(view, key)
        if key in view.unavailable_fields or actual is None:
            unavailable.append(key)
        elif actual != getattr(predicate, key):
            mismatched.append(key)
    return ContextPredicateEvaluation(
        not unavailable and not mismatched,
        tuple(unavailable),
        tuple(mismatched),
    )


def _validate_predicate_string(key: str, value: str) -> str:
    if not value:
        raise ValueError(f"context predicate {key} must not be empty")
    if len(value) > _MAX_PREDICATE_VALUE_CHARS:
        raise ValueError(
            f"context predicate {key} exceeds "
            f"{_MAX_PREDICATE_VALUE_CHARS} characters"
        )
    if not _PREDICATE_ID_RE.fullmatch(value):
        raise ValueError(
            f"context predicate {key} is not a bounded normalized identifier"
        )
    return value


@dataclass(frozen=True)
class ContextAdjudication:
    """One rule's verdict about the effective meaning of a captured snapshot."""

    unavailable_fields: tuple[str, ...] = ()
    approximate_fields: tuple[str, ...] = ()
    blank_document: bool = False
    blank_surrounding_text: bool = False
    focus_editable_override: Literal[True] | None = None
    focus_text_entry_mode_override: TextEntryMode | None = None
    hints: tuple[ContextHint, ...] = ()


AppRuleMatcher: TypeAlias = Callable[
    [WindowInfo, PlatformContextSnapshot], "ContextAdjudication | None"
]


@dataclass(frozen=True)
class AppContextRule:
    rule_id: str
    matcher: AppRuleMatcher


# The rules in force now; read at each capture, so an edit applies to the next one.
AppRuleSource: TypeAlias = Callable[[], Sequence[AppContextRule]]


def _is_docs_accessibility_shell(text: str) -> bool:
    if len(text) >= _DOCS_SHELL_MAX_CHARS:
        return False
    folded = text.strip().casefold()
    if not folded.startswith(_DOCS_SHELL_PREFIX):
        return False
    return _OBJECT_REPLACEMENT_CHAR in text or "banner hidden" in folded


def _is_docs_editor_focus(snapshot: PlatformContextSnapshot) -> bool:
    focus = snapshot.focus
    if focus is None or focus.role is None:
        return False
    role = focus.role.casefold()
    return role.startswith(("document", "group"))


def _is_docs_screen_reader_off(snapshot: PlatformContextSnapshot) -> bool:
    """Match the explicit status exposed by Docs when screen-reader support is off."""

    document = snapshot.document
    if (
        document is None
        or document.full_text is None
        or document.full_text.strip().casefold() != _DOCS_SHELL_PREFIX
    ):
        return False

    focus = snapshot.focus
    if focus is None or focus.role is None or not focus.role.casefold().startswith("edit"):
        return False
    focus_labels = (focus.name, focus.value_preview)
    if not any(
        label is not None and label.strip().casefold() == _DOCS_SHELL_PREFIX
        for label in focus_labels
    ):
        return False

    surrounding = snapshot.surrounding_text
    if surrounding is None:
        return False
    return any(
        _SCREEN_READER_DISABLED_MARKER in text.casefold()
        for text in (surrounding.before, surrounding.selected, surrounding.after)
    )


def _degraded_docs_verdict(hint: ContextHint) -> ContextAdjudication:
    return ContextAdjudication(
        unavailable_fields=("document", "surrounding_text"),
        approximate_fields=("selection.text",),
        blank_document=True,
        blank_surrounding_text=True,
        hints=(hint,),
    )


def _text_attempted(snapshot: PlatformContextSnapshot) -> bool:
    """Whether this capture asked for text at all; a slow-window sample does not."""

    return (
        CaptureGroup.TEXT in snapshot.obtained_groups
        or "text" in snapshot.quality.unavailable_fields
    )


def detect_google_docs_accessibility(
    window: WindowInfo,
    snapshot: PlatformContextSnapshot,
) -> ContextAdjudication | None:
    """Whether Docs exposes its body text; the hints say what is missing."""

    # Kept although data also matches the title: these heuristics read Docs'
    # own accessibility labels, so an edited match may narrow them, never widen.
    if _DOCS_TITLE_MARKER not in window.title.casefold():
        return None
    # Without a text capture an empty result would read as an empty document.
    if not _text_attempted(snapshot):
        return None

    if _is_docs_screen_reader_off(snapshot):
        return _degraded_docs_verdict(
            ContextHint(
                id=DOCS_SCREEN_READER_OFF_HINT_ID,
                severity="warning",
                rule_id=DOCS_DEGRADED_RULE_ID,
                app_name=window.app_name,
            )
        )

    document = snapshot.document

    # Screen-reader support on, braille off: the capture reads the hidden
    # accessibility shell instead of the document body.
    if document is not None and document.full_text is not None:
        if _is_docs_accessibility_shell(document.full_text):
            return _degraded_docs_verdict(
                ContextHint(
                    id=DOCS_DEGRADED_HINT_ID,
                    severity="warning",
                    rule_id=DOCS_DEGRADED_RULE_ID,
                    app_name=window.app_name,
                )
            )
        if document.full_text.strip():
            return ContextAdjudication(
                hints=(
                    ContextHint(
                        id=DOCS_A11Y_OK_HINT_ID,
                        severity="info",
                        rule_id=DOCS_DEGRADED_RULE_ID,
                        app_name=window.app_name,
                    ),
                )
            )

    # Ambiguous empty state: the focused editor surface exposes no text
    # pattern. Missing-pattern diagnostics describe that same stable absence;
    # other errors (timeouts/aborts) are transient, not an app mode.
    if any(
        not error.partition(":")[0].endswith("_pattern_unsupported")
        for error in snapshot.quality.errors
    ):
        return None
    if not _is_docs_editor_focus(snapshot):
        return None
    return ContextAdjudication(
        hints=(
            ContextHint(
                id=DOCS_A11Y_UNVERIFIED_EMPTY_HINT_ID,
                severity="info",
                rule_id=DOCS_DEGRADED_RULE_ID,
                app_name=window.app_name,
            ),
        )
    )


def detect_grid_cell_entry(
    window: WindowInfo,
    snapshot: PlatformContextSnapshot,
) -> ContextAdjudication | None:
    """A selected grid cell that reports itself read-only takes typing as a fresh entry."""

    focus = snapshot.focus
    if (
        snapshot.platform.backend != "windows"
        or focus is None
        or focus.role != _GRIDCELL_ROLE
        or focus.is_editable is not False
        or focus.owner_window != snapshot.windows.active_window
        or snapshot.foreground_consistent is not True
    ):
        return None

    # Which windows this runs for is the application entry's match. A spoofed
    # matching title may trigger both a write attempt and fresh-entry
    # formatting, consistent with attempts-write-by-default.
    return ContextAdjudication(
        focus_editable_override=True,
        focus_text_entry_mode_override="replace_entire_target",
        hints=(
            ContextHint(
                id=GRIDCELL_KEYBOARD_EDITABLE_HINT_ID,
                severity="info",
                rule_id=GRID_CELL_ENTRY_RULE_ID,
                app_name=window.app_name,
            ),
            ContextHint(
                id=GRIDCELL_FRESH_ENTRY_HINT_ID,
                severity="info",
                rule_id=GRID_CELL_ENTRY_RULE_ID,
                app_name=window.app_name,
            ),
        ),
    )


def adjudicate_snapshot(
    platform: PlatformContextSnapshot,
    rules: Sequence[AppContextRule],
) -> PlatformContextSnapshot:
    """Apply per-application rules; return the input unchanged when none fire."""

    window = platform.windows.active_info()
    if window is None:
        return platform

    verdicts = [
        verdict
        for rule in rules
        if (verdict := rule.matcher(window, platform)) is not None
    ]
    if not verdicts:
        return platform

    quality = platform.quality
    unavailable = _unique(
        (
            *quality.unavailable_fields,
            *(name for verdict in verdicts for name in verdict.unavailable_fields),
        )
    )
    approximate = _unique(
        (
            *quality.approximate_fields,
            *(name for verdict in verdicts for name in verdict.approximate_fields),
        )
    )
    hints = tuple(
        dict.fromkeys(
            (*quality.hints, *(hint for verdict in verdicts for hint in verdict.hints))
        )
    )
    adjudicated = replace(
        platform,
        quality=replace(
            quality,
            unavailable_fields=unavailable,
            approximate_fields=approximate,
            hints=hints,
        ),
    )
    if any(verdict.blank_document for verdict in verdicts):
        adjudicated = replace(adjudicated, document=None)
    if any(verdict.blank_surrounding_text for verdict in verdicts):
        adjudicated = replace(adjudicated, surrounding_text=None)
    promote_editable = any(
        verdict.focus_editable_override is True for verdict in verdicts
    )
    text_entry_mode = next(
        (
            verdict.focus_text_entry_mode_override
            for verdict in verdicts
            if verdict.focus_text_entry_mode_override is not None
        ),
        None,
    )
    if (
        promote_editable or text_entry_mode is not None
    ) and adjudicated.focus is not None:
        adjudicated = replace(
            adjudicated,
            focus=replace(
                adjudicated.focus,
                is_editable=(
                    True if promote_editable else adjudicated.focus.is_editable
                ),
                text_entry_mode=(
                    text_entry_mode
                    if text_entry_mode is not None
                    else adjudicated.focus.text_entry_mode
                ),
            ),
        )
    return adjudicated


def _unique(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


__all__ = [
    "DOCS_A11Y_OK_HINT_ID",
    "DOCS_A11Y_UNVERIFIED_EMPTY_HINT_ID",
    "DOCS_DEGRADED_HINT_ID",
    "DOCS_DEGRADED_RULE_ID",
    "DOCS_SCREEN_READER_OFF_HINT_ID",
    "GRIDCELL_FRESH_ENTRY_HINT_ID",
    "GRIDCELL_KEYBOARD_EDITABLE_HINT_ID",
    "GRID_CELL_ENTRY_RULE_ID",
    "PREDICATE_KEYS",
    "AppContextRule",
    "AppRuleMatcher",
    "AppRuleSource",
    "ContextAdjudication",
    "ContextPredicate",
    "ContextPredicateEvaluation",
    "PredicateContextSource",
    "PredicateContextView",
    "PredicateKey",
    "SelectionPredicateValue",
    "adjudicate_snapshot",
    "detect_google_docs_accessibility",
    "detect_grid_cell_entry",
    "evaluate_context_predicate",
    "normalize_application_id",
    "normalize_predicate_value",
]
