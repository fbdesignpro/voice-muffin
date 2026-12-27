# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""What the Applications manager's problem list shows.

Pure: one read of the store in, plain sentences and offered actions out. A
file that did not load closes its tab to edits; a kept change to a built-in
entry this version no longer has only deserves attention.
"""

from __future__ import annotations

from collections.abc import Mapping

from ..manager.problem_model import Problem, load_problem, sort_problems, stale_problem
from .tabs import ApplicationsData, TabName

_TITLES: Mapping[TabName, str] = {
    "settings": "Your application settings could not be loaded",
    "switch_names": "Your “switch to” overrides could not be loaded",
}
_EFFECTS: Mapping[TabName, str] = {
    "settings": (
        "Your own applications are not used, and built-in ones you changed or "
        "disabled are back to their default."
    ),
    "switch_names": (
        "“switch to” finds windows by their titles only, and no new name can be remembered."
    ),
}
_EMPTY: Mapping[TabName, str] = {
    "settings": "no applications of your own, and every built-in one at its default",
    "switch_names": "no “switch to” overrides",
}


def locked_tabs(data: ApplicationsData) -> frozenset[str]:
    """Tabs whose file nothing may be written to until it is repaired."""

    snapshot = data.snapshot
    return frozenset(
        name
        for name, state in (
            ("settings", snapshot.settings_file),
            ("switch_names", snapshot.switch_names_file),
        )
        if not state.usable
    )


def find_problems(data: ApplicationsData, dismissed: frozenset[str]) -> tuple[Problem, ...]:
    snapshot = data.snapshot
    found: list[Problem] = []
    tab: TabName
    for tab, state in (
        ("settings", snapshot.settings_file),
        ("switch_names", snapshot.switch_names_file),
    ):
        if state.cause is not None:
            found.append(
                load_problem(
                    tab, str(state.path), state.cause, state.error,
                    title=_TITLES[tab], effect=_EFFECTS[tab], empty=_EMPTY[tab],
                )
            )
    found.extend(
        stale_problem("settings", entry_id, str(snapshot.settings_file.path))
        for entry_id in snapshot.stale_ids
    )
    return sort_problems(found, dismissed)


__all__ = ["find_problems", "locked_tabs"]
