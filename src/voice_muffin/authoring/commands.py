# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Authoring operations on the user's commands: what the Commands window may do.

Runs on the authoring worker against a CommandStore the host builds fresh for
each configuration (commands are configuration-scoped, so the runtime never
holds this file open). An edit names the record it started from; when the
stored record changed since, the save is refused rather than merged.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias

from voice_muffin.authoring.applications import WordCheck, WordChecker
from voice_muffin.commands.forms import declaration_definition
from voice_muffin.commands.loader import CommandDeclaration, DeclarationKind, PackDiagnostic
from voice_muffin.commands.matcher import CommandMatcher
from voice_muffin.commands.model import (
    CommandSpec,
    SetGridModeStep,
    SetMicStateStep,
    SetShowModeStep,
)
from voice_muffin.commands.pattern import PatternValidationError, literal_phrases
from voice_muffin.commands.reserved import RESERVED_SPELL_COMMAND_IDS
from voice_muffin.commands.store import CommandAuthoring, CommandStore
from voice_muffin.core.categories import Category, generate_stable_id
from voice_muffin.core.config import AppConfig
from voice_muffin.core.json_store import AuthoringConflictError, StoreFailureCause
from voice_muffin.platform.open_windows import OpenWindows, list_open_windows
from voice_muffin.recognition.overlay_controls import (
    microphone_control_phrases,
    mode_control_phrases,
)
from voice_muffin.recognition.overlay_navigation import (
    is_overlay_navigation_id,
    overlay_navigation_specs,
)

CommandLayer: TypeAlias = Literal["builtin", "user"]
_CHANGED = "It was changed elsewhere since you opened it. Reload it, then make your change again."
# Enough readings to show an overlap; a long alternative list is not listed in full.
_MAX_OVERLAP_READINGS = 12


@dataclass(frozen=True)
class CommandRecord:
    """One row of the Commands window: a built-in as the user has it, or their own."""

    id: str
    kind: DeclarationKind
    layer: CommandLayer
    category: str
    # What recognition uses (the override when customized); for a disabled
    # built-in, what enabling it brings back.
    definition: Mapping[str, object]
    # The pack file it comes from, or the user's document.
    source: str
    customized: bool = False
    disabled: bool = False
    # Catalog errors and warnings that involve this entry.
    problems: tuple[PackDiagnostic, ...] = ()

    @property
    def label(self) -> str:
        spoken = self.definition.get("spoken")
        return str(spoken[0]) if isinstance(spoken, list) and spoken else self.id

    @property
    def fixed(self) -> bool:
        """Spelling commands: their words are built into the resolver."""

        return self.id in RESERVED_SPELL_COMMAND_IDS


@dataclass(frozen=True)
class CommandsSnapshot:
    """The immutable view one manager refresh works from."""

    authoring: CommandAuthoring
    records: tuple[CommandRecord, ...]

    @property
    def usable(self) -> bool:
        return self.authoring.usable

    @property
    def error(self) -> str:
        return self.authoring.error

    @property
    def cause(self) -> StoreFailureCause | None:
        return self.authoring.cause

    @property
    def path(self) -> Path:
        return self.authoring.path

    @property
    def digest(self) -> str:
        return self.authoring.digest

    @property
    def categories(self) -> tuple[Category, ...]:
        return self.authoring.categories

    @property
    def builtin_categories(self) -> tuple[Category, ...]:
        return self.authoring.builtin_categories

    @property
    def stale_ids(self) -> tuple[str, ...]:
        return self.authoring.stale_ids

    @property
    def diagnostics(self) -> tuple[PackDiagnostic, ...]:
        return self.authoring.catalog.diagnostics

    def record(self, entry_id: str) -> CommandRecord | None:
        return next((value for value in self.records if value.id == entry_id), None)

    def builtin_default(self, entry_id: str) -> CommandDeclaration | None:
        return self.authoring.builtin(entry_id)

    def voice_warnings(self) -> tuple[str, ...]:
        """Ways back the user can no longer say, after disabling or editing commands."""

        if self.authoring.catalog.has_errors:
            return ()
        specs = self.authoring.catalog.specs
        warnings: list[str] = []
        if not any(
            spec.listens_when in {"asleep", "always"}
            and any(isinstance(step, SetMicStateStep) and step.state == "awake"
                    for step in spec.steps)
            for spec in specs
        ):
            warnings.append(
                "No command wakes the microphone by voice. Use the main window or the hotkey."
            )
        controls = _modal_specs(specs)
        if not any(
            isinstance(spec.steps[0], SetGridModeStep) and spec.steps[0].mode in {"off", "toggle"}
            for spec in controls
        ):
            warnings.append("No command turns Grid off from inside Grid.")
        if not any(
            isinstance(spec.steps[0], SetShowModeStep) and spec.steps[0].mode == "off"
            for spec in controls
        ):
            warnings.append("No command turns Show off from inside Show.")
        return tuple(warnings)


class CommandAuthoringService:
    """Validated operations on `commands.json` for the window and the developer tool."""

    def __init__(
        self,
        config: AppConfig,
        store: CommandStore,
        word_checker: WordChecker = lambda _words: None,
        open_windows: Callable[[], OpenWindows] = list_open_windows,
        known_programs: Callable[[], tuple[str, ...]] = lambda: (),
    ) -> None:
        self.config = config
        self.store = store
        self._word_checker = word_checker
        self._open_windows = open_windows
        self._known_programs = known_programs
        self._lock = threading.Lock()
        self._matcher: tuple[str, CommandMatcher] | None = None

    # -- reading ---------------------------------------------------------------

    def snapshot(self) -> CommandsSnapshot:
        authoring = self.store.authoring()
        user = authoring.user
        diagnostics = authoring.catalog.diagnostics
        moved = user.builtin_categories()
        records: list[CommandRecord] = []
        for builtin in authoring.builtins:
            override = user.overrides.get(builtin.id)
            records.append(
                CommandRecord(
                    id=builtin.id,
                    kind=builtin.kind,
                    layer="builtin",
                    category=moved.get(builtin.id, builtin.category),
                    definition=(
                        dict(override) if override is not None
                        else declaration_definition(builtin)
                    ),
                    source=builtin.source.name,
                    customized=override is not None,
                    disabled=builtin.id in user.disabled,
                    problems=_involving(diagnostics, builtin.id),
                )
            )
        for entry in user.entries:
            records.append(
                CommandRecord(
                    id=entry.id,
                    kind=entry.kind,
                    layer="user",
                    category=user.layout.category_of(entry.id),
                    definition=dict(entry.definition),
                    source=authoring.path.name,
                    problems=_involving(diagnostics, entry.id),
                )
            )
        return CommandsSnapshot(authoring, tuple(records))

    def saved_digest(self) -> str:
        """The identity of what is saved now; differs from the running one until applied."""

        return self.store.authoring().digest

    def reload(self) -> None:
        self.store.reload()

    # -- entries -----------------------------------------------------------------

    def new_command_id(self, spoken: str) -> str:
        return self.store.new_user_id(spoken)

    def save_command(
        self,
        kind: DeclarationKind,
        definition: Mapping[str, object],
        category: str,
        *,
        base: CommandRecord | None,
    ) -> str:
        """Save one entry; `base` is the record the edit started from (None: a new one)."""

        if base is None:
            spoken = definition.get("spoken")
            first = str(spoken[0]) if isinstance(spoken, list) and spoken else kind
            entry_id = self.new_command_id(first)
            self.store.save_user(entry_id, kind, definition, category=category)
            return entry_id
        self._unchanged(base)
        if base.layer == "builtin":
            self.store.save_override(base.id, definition, category=category)
        else:
            self.store.save_user(base.id, base.kind, definition, category=category)
        return base.id

    def delete_command(self, entry_id: str, *, base: CommandRecord) -> None:
        self._unchanged(base)
        self.store.delete_user(entry_id)

    def set_builtin_disabled(self, entry_id: str, disabled: bool) -> None:
        self.store.set_builtin_disabled(entry_id, disabled)

    def restore_builtin(self, entry_id: str) -> None:
        self.store.restore_builtin(entry_id)

    def remove_stale(self, entry_id: str) -> None:
        self.store.remove_stale(entry_id)

    def start_over(self) -> Path | None:
        return self.store.start_over()

    # -- categories ----------------------------------------------------------------

    def new_category_id(self, label: str) -> str:
        taken = {value.id for value in self.store.authoring().categories}
        return generate_stable_id(label, taken)

    def create_category(self, category_id: str, label: str) -> None:
        self.store.create_category(category_id, label)

    def rename_category(self, category_id: str, label: str) -> None:
        self.store.rename_category(category_id, label)

    def delete_category(self, category_id: str, *, move_to: str | None = None) -> None:
        self.store.delete_category(category_id, move_to=move_to)

    def move_entry(self, entry_id: str, category_id: str) -> None:
        self.store.move_entry(entry_id, category_id)

    # -- notes ---------------------------------------------------------------------

    def notes(self, entry_id: str) -> tuple[str, ...]:
        """What the editor shows beside a saved entry: modal lanes, words, overlaps."""

        snapshot = self.snapshot()
        record = snapshot.record(entry_id)
        if record is None:
            return ()
        catalog = snapshot.authoring.catalog
        specs = tuple(
            spec for spec in catalog.compiled.specs
            if catalog.compiled.declared_ids.get(spec.id) == entry_id
        )
        notes: list[str] = []
        if record.fixed:
            notes.append(
                "Its words are built into spelling, so only Disable and its category "
                "can be changed."
            )
        if record.disabled:
            notes.append("Disabled: saying it is typed as ordinary dictation.")
        notes.extend(_modal_notes(record, specs))
        check = self.check_words(record)
        if check.message and check.unknown:
            notes.append(check.message)
        notes.extend(self._overlaps(record, specs, catalog.compiled.specs, catalog.compiled.declared_ids))
        return tuple(notes)

    def check_words(self, record: CommandRecord) -> WordCheck:
        words = tuple(
            dict.fromkeys(
                word
                for spec in self._specs_of(record)
                for pattern in spec.spoken_patterns
                for word in _pattern_words(pattern)
            )
        )
        missing = self._word_checker(words)
        return WordCheck(False) if missing is None else WordCheck(True, missing)

    def known_programs(self) -> tuple[str, ...]:
        """Program names a condition may use: Applications entries and open windows."""

        programs = list(self._known_programs())
        try:
            programs.extend(window.app_name for window in self._open_windows().windows)
        except (OSError, RuntimeError):
            pass
        return tuple(sorted({value for value in programs if value}))

    def open_windows(self) -> OpenWindows:
        return self._open_windows()

    # -- internals -------------------------------------------------------------------

    def _specs_of(self, record: CommandRecord) -> tuple[CommandSpec, ...]:
        catalog = self.store.authoring().catalog
        return tuple(
            spec for spec in catalog.compiled.specs
            if catalog.compiled.declared_ids.get(spec.id) == record.id
        )

    def _overlaps(
        self,
        record: CommandRecord,
        own: tuple[CommandSpec, ...],
        everything: tuple[CommandSpec, ...],
        declared_ids: Mapping[str, str],
    ) -> list[str]:
        if not own:
            return []
        matcher = self._matcher_for(everything)
        notes: list[str] = []
        readings = [
            phrase
            for pattern in own[0].spoken_patterns
            for phrase in _readings(pattern, own[0])
        ][:_MAX_OVERLAP_READINGS]
        for phrase in readings:
            owners = list(dict.fromkeys(
                declared_ids.get(match.command_id, match.command_id)
                for match in matcher.match(phrase)
            ))
            others = [value for value in owners if value != record.id]
            if not others:
                continue
            if owners and owners[0] == record.id:
                notes.append(
                    f"Saying {phrase!r} also matches {', '.join(others)}; this command wins."
                )
            else:
                notes.append(f"Saying {phrase!r} runs {owners[0]} instead of this command.")
        return notes

    def _matcher_for(self, specs: tuple[CommandSpec, ...]) -> CommandMatcher:
        digest = self.store.authoring().digest
        with self._lock:
            if self._matcher is None or self._matcher[0] != digest:
                self._matcher = (digest, CommandMatcher(specs))
            return self._matcher[1]

    def _unchanged(self, base: CommandRecord) -> None:
        current = self.snapshot().record(base.id)
        if current is None or (current.definition, current.category, current.disabled) != (
            base.definition, base.category, base.disabled
        ):
            raise AuthoringConflictError(_CHANGED)


def _involving(
    diagnostics: tuple[PackDiagnostic, ...], entry_id: str
) -> tuple[PackDiagnostic, ...]:
    return tuple(value for value in diagnostics if entry_id in value.ids)


def _modal_specs(specs: tuple[CommandSpec, ...]) -> tuple[CommandSpec, ...]:
    phrases = mode_control_phrases(specs)
    return tuple(
        spec for spec in specs
        if len(spec.steps) == 1
        and isinstance(spec.steps[0], SetGridModeStep | SetShowModeStep)
        and any(phrase in phrases for phrase in _all_readings(spec))
    )


def _modal_notes(record: CommandRecord, specs: tuple[CommandSpec, ...]) -> list[str]:
    if not specs:
        return []
    notes: list[str] = []
    steps = specs[0].steps
    mode = len(steps) == 1 and isinstance(steps[0], SetGridModeStep | SetShowModeStep)
    microphone = len(steps) == 1 and isinstance(steps[0], SetMicStateStep)
    if mode or microphone:
        lanes = "inside Grid and Show" if mode else "inside Grid, Show and the correction list"
        phrases = (mode_control_phrases if mode else microphone_control_phrases)(specs)
        if phrases:
            notes.append(f"Also works {lanes}.")
        else:
            notes.append(
                f"Does not work {lanes}: an application condition or several versions "
                "keep it out."
            )
    if is_overlay_navigation_id(record.id):
        sticky = overlay_navigation_specs(specs, "grid_sticky")
        notes.append(
            "Also works while Grid or Show stays on."
            if sticky
            else "No longer works while Grid or Show stays on: it must be a single key or "
            "scroll action with only number parameters."
        )
    return notes


def _readings(pattern: str, spec: CommandSpec) -> tuple[str, ...]:
    try:
        return literal_phrases(pattern, spec.slots)
    except PatternValidationError:
        return ()


def _all_readings(spec: CommandSpec) -> tuple[str, ...]:
    return tuple(phrase for pattern in spec.spoken_patterns for phrase in _readings(pattern, spec))


def _pattern_words(pattern: str) -> tuple[str, ...]:
    words: list[str] = []
    for token in pattern.replace("(", " ").replace(")", " ").replace("[", " ").replace(
        "]", " "
    ).replace("|", " ").split():
        if not token.startswith("<"):
            words.append(token.casefold())
    return tuple(words)


__all__ = [
    "CommandAuthoringService",
    "CommandLayer",
    "CommandRecord",
    "CommandsSnapshot",
]
