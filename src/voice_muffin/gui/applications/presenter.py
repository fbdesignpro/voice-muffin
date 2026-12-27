# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Headless owner of the Applications manager's state and intent sequencing.

The draft, guard and operation handling is `DraftManagerPresenter`; this adds
the window picker that starts a switch name, and the ways out of problems.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

from voice_muffin.applications.store import ApplicationFile
from voice_muffin.authoring.service import AuthoringService
from voice_muffin.platform.open_windows import OpenWindow, OpenWindows

from ..manager.core import (
    DraftManagerPresenter,
    DraftTabState,
    ManagerStateBase,
    Submit,
    WorkerAction,
)
from ..manager.problem_model import Problem, ProblemAction
from .problems import find_problems, locked_tabs
from .tabs import (
    TAB_NAMES,
    ApplicationsData,
    SwitchNamesTab,
    TabName,
    build_tabs,
    read_applications_data,
)


@dataclass
class ApplicationsState(ManagerStateBase):
    active: TabName = "settings"
    # The open windows offered for a new switch name; set while the view asks.
    choosing_window: tuple[OpenWindow, ...] = ()


class ApplicationsPresenter(DraftManagerPresenter[ApplicationsData]):
    """State machine behind the Applications manager window."""

    tab_names: tuple[str, ...] = TAB_NAMES
    state: ApplicationsState
    tab_states: dict[str, DraftTabState]

    def __init__(
        self,
        submit: Submit,
        *,
        changed: Callable[[], None] = lambda: None,
        dismissed: set[str] | None = None,
    ) -> None:
        super().__init__(submit, changed=changed, dismissed=dismissed)
        self.state = ApplicationsState()
        self.tabs = build_tabs()
        self.tab_states = {name: DraftTabState() for name in TAB_NAMES}

    # -- the generic presenter's hooks -------------------------------------------

    def _reader(self, reload_files: bool) -> WorkerAction:
        def read(service: AuthoringService) -> object:
            if reload_files:
                service.applications_service().reload()
            return read_applications_data(service)

        return read

    def _locked_tabs(self, data: ApplicationsData) -> frozenset[str]:
        return locked_tabs(data)

    def _find_problems(
        self, data: ApplicationsData, dismissed: frozenset[str]
    ) -> tuple[Problem, ...]:
        return find_problems(data, dismissed)

    def _problem_action(self, problem: Problem, action: ProblemAction) -> None:
        tab = problem.tab
        if action.id == "start_over":
            which = cast(ApplicationFile, tab)
            self._fix(
                tab,
                lambda service: service.applications_service().start_over(which),
                self._started_over,
            )
        elif action.id == "remove_stale":
            entry_id = action.argument
            self._fix(
                tab,
                lambda service: service.applications_service().remove_stale(entry_id),
                lambda _value: "Removed.",
            )

    # -- a new switch name starts from an open window ------------------------------

    def add(self) -> None:
        if self.state.active != "switch_names":
            super().add()
            return
        if self.data is None or self._refused():
            return
        self._leave_draft("adding an override", self._list_windows)

    def _list_windows(self) -> None:
        def listed(value: object) -> None:
            found = cast(OpenWindows, value)
            if found.unavailable:
                self.state.status = found.unavailable
            elif not found.windows:
                self.state.status = "No other program has an open window to name."
            else:
                self.state.choosing_window = found.windows

        self.state.status = "Listing the open windows…"
        self._run(
            "switch_names",
            lambda service: service.applications_service().open_windows(),
            "windows", listed, None, self._list_windows,
        )

    def window_choices(self, search: str = "") -> tuple[tuple[str, tuple[str, str, str]], ...]:
        """`(index, (application, program file, window title))` for the window selector."""

        needle = search.casefold().strip()
        return tuple(
            (str(index), cells)
            for index, window in enumerate(self.state.choosing_window)
            for cells in ((window.app_name, window.executable, window.title),)
            if not needle or any(needle in cell.casefold() for cell in cells)
        )

    def pick_window(self, choice: str) -> None:
        """Start a new switch name for the chosen window; nothing is saved yet."""

        windows, self.state.choosing_window = self.state.choosing_window, ()
        try:
            window = windows[int(choice)]
        except (IndexError, ValueError):
            self._changed()
            return
        tab = cast(SwitchNamesTab, self.tabs["switch_names"])
        state = self.tab_states["switch_names"]
        state.draft = tab.from_window(window, self._next_serial())
        state.items.selection = None
        self._reset_draft_state(state)
        self.state.active = "switch_names"
        self.state.status = "Type the name you will say after “switch to”, then save."
        self._changed()

    def cancel_window_choice(self) -> None:
        self.state.choosing_window = ()
        self.state.status = ""
        self._changed()


__all__ = ["ApplicationsPresenter", "ApplicationsState"]
