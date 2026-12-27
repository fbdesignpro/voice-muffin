# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Headless owner of the Commands manager's state and intent sequencing.

The draft, guard, operation and apply handling is `DraftManagerPresenter`;
this adds the notes fetched per entry, choosing a built-in action with the
settings it needs, opening an entry on its own kind's tab, moving entries
between categories, and the ways out of problems.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import cast

from voice_muffin.authoring.service import AuthoringService
from voice_muffin.commands.forms import ActionDraft, SlotDraft, builtin_action_fields

from ..manager.core import (
    DraftManagerPresenter,
    DraftTabState,
    ManagerStateBase,
    Submit,
    WorkerAction,
    _Operation,
)
from ..manager.model import RecordRef
from ..manager.problem_model import Problem, ProblemAction
from .problems import COMMANDS_APPLY, find_problems, locked_tabs
from .tabs import (
    TAB_NAMES,
    TAB_OF,
    CommandsData,
    CommandsTab,
    TabName,
    build_tabs,
    read_commands_data,
    record_entry_kind,
)


@dataclass
class CommandsState(ManagerStateBase):
    active: TabName = "macros"


class CommandsPresenter(DraftManagerPresenter[CommandsData]):
    """State machine behind the Commands manager window."""

    tab_names: tuple[str, ...] = TAB_NAMES
    state: CommandsState
    tab_states: dict[str, DraftTabState]
    tabs: dict[str, CommandsTab]
    apply_subject = COMMANDS_APPLY

    def __init__(
        self,
        submit: Submit,
        *,
        changed: Callable[[], None] = lambda: None,
        dismissed: set[str] | None = None,
        active_digest: Callable[[], str | None] = lambda: None,
        request_apply: Callable[[], bool] = lambda: False,
    ) -> None:
        super().__init__(
            submit,
            changed=changed,
            dismissed=dismissed,
            active_digest=active_digest,
            request_apply=request_apply,
        )
        self.state = CommandsState()
        self.tabs = build_tabs()
        self.tab_states = {name: DraftTabState() for name in TAB_NAMES}
        # Notes depend on the whole saved catalog, so they are kept per digest.
        self._notes: dict[tuple[str, str], tuple[str, ...]] = {}
        self._notes_pending: tuple[str, str] | None = None
        for tab in self.tabs.values():
            tab.notes_for = self._cached_notes

    # -- the generic presenter's hooks -------------------------------------------

    def _reader(self, reload_files: bool) -> WorkerAction:
        def read(service: AuthoringService) -> object:
            if reload_files:
                service.commands_service().reload()
            return read_commands_data(service)

        return read

    def _locked_tabs(self, data: CommandsData) -> frozenset[str]:
        return locked_tabs(data)

    def _find_problems(self, data: CommandsData, dismissed: frozenset[str]) -> tuple[Problem, ...]:
        return find_problems(
            data, apply=self.state.apply, apply_error=self.state.apply_error, dismissed=dismissed
        )

    def _problem_action(self, problem: Problem, action: ProblemAction) -> None:
        if action.id == "apply":
            self.apply()
        elif action.id == "start_over":
            self._fix(
                self.state.active,
                lambda service: service.commands_service().start_over(),
                self._started_over,
            )
        elif action.id == "remove_stale":
            entry_id = action.argument
            self._fix(
                self.state.active,
                lambda service: service.commands_service().remove_stale(entry_id),
                lambda _value: "Removed.",
            )
        elif action.id == "open_entry":
            self.open_entry(action.argument)

    def _saved_digest(self) -> str | None:
        return None if self.data is None else self.data.snapshot.digest

    def _after_loaded(self) -> None:
        self._request_notes()

    def _open(self, ref: RecordRef) -> None:
        super()._open(ref)
        self._request_notes()

    def _waits_for_apply(self, name: str) -> bool:
        # Every tab's entries wait for Apply, not only the apply subject's tab.
        return True

    def _failed(self, operation: _Operation, error: Exception) -> None:
        if operation.kind == "notes":
            # Notes are advice: without them the editor still works.
            self._notes_pending = None
            return
        super()._failed(operation, error)

    # -- entries ---------------------------------------------------------------------

    def open_entry(self, entry_id: str) -> None:
        """Select one entry by id, as a problem's Open it does."""

        if self.data is None or self.data.record(entry_id) is None:
            return
        record = self.data.record(entry_id)
        assert record is not None
        name = TAB_OF[record_entry_kind(record)]
        ref = self.tabs[name].ref(record.layer, record.id)

        def go() -> None:
            # The entry is on its own kind's tab, which may not be the open one.
            self.state.active = name
            self._open(ref)

        self._leave_draft("opening it", go)
        self._changed()

    def set_builtin_action(self, verb: str, values: Mapping[str, object] | None = None) -> None:
        """Choose a built-in action, or change its options, with the settings it needs."""

        draft = self.current.draft
        if draft is None or draft.read_only or self.current.saving or self.locked:
            return
        updates = builtin_action_fields(
            verb, values, cast(tuple[SlotDraft, ...], draft.fields.get("slots") or ())
        )
        current = cast(tuple[ActionDraft, ...], draft.fields.get("actions") or ())
        if "listens_when" not in updates and (not current or current[0].verb != verb):
            # Another action starts out heard while listening, not asleep.
            updates["listens_when"] = "awake"
        changed = {name: value for name, value in updates.items() if draft.fields.get(name) != value}
        if not changed:
            return
        for name, value in changed.items():
            draft = draft.with_field(name, value)
        self.current.draft = draft
        self._changed()

    def move_entry(self, ref: RecordRef, category_id: str) -> None:
        """List one entry in another category; what it does never changes."""

        if self._refused():
            return

        def run(service: AuthoringService) -> object:
            service.commands_service().move_entry(ref.id, category_id)
            return None

        def done(_value: object) -> None:
            self.state.status = "Moved."
            self.refresh()

        self._run(
            self.state.active, run, "move", done, None,
            lambda: self.move_entry(ref, category_id),
        )

    def known_programs(self) -> tuple[str, ...]:
        return () if self.data is None else self.data.known_programs

    # -- notes -----------------------------------------------------------------------

    def _cached_notes(self, entry_id: str) -> tuple[str, ...]:
        if self.data is None:
            return ()
        return self._notes.get((entry_id, self.data.snapshot.digest), ())

    def _request_notes(self) -> None:
        draft = self.current.draft
        if draft is None or draft.ref is None or self.data is None:
            return
        key = (draft.ref.id, self.data.snapshot.digest)
        if key in self._notes or key == self._notes_pending:
            return
        self._notes_pending = key
        entry_id = draft.ref.id

        def fetched(value: object) -> None:
            if self._notes_pending == key:
                self._notes_pending = None
            self._notes[key] = cast(tuple[str, ...], value)

        self._start(
            lambda service: service.commands_service().notes(entry_id),
            "notes",
            fetched,
            serial=None,
        )


__all__ = ["CommandsPresenter", "CommandsState"]
