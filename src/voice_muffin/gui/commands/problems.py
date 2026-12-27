# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""What the Commands manager's problem list shows.

Pure: one read in, plain sentences and offered actions out. A document that
did not load closes the tab to edits; a command the catalog rejects stops
Voice Muffin from loading the commands, so it is an error with a way to the
entry; anything else only deserves attention.
"""

from __future__ import annotations

from voice_muffin.commands.loader import PackDiagnostic

from ..manager.problem_model import (
    DISMISS,
    OPEN_FILE,
    ApplySubject,
    Problem,
    ProblemAction,
    apply_problems,
    load_problem,
    sort_problems,
    stale_problem,
)
from .tabs import TAB_NAMES, TAB_OF, CommandsData, record_entry_kind

# Problems of the whole document live on the first tab; a command's own
# problem lives on the tab that lists it.
_DOCUMENT_TAB = "macros"

COMMANDS_APPLY = ApplySubject(
    tab=_DOCUMENT_TAB,
    failed_title="Command changes could not be applied",
    failed_effect="They are saved. Voice Muffin keeps the commands it used before.",
    footer="Commands: saved, not active yet. Apply changes to use them.",
)
# Problems of a built-in pack file rather than of one command in it.
_PACK_CODES = frozenset({"io", "yaml", "schema", "category"})


def locked_tabs(data: CommandsData) -> frozenset[str]:
    """Tabs whose file nothing may be written to until it is repaired."""

    return frozenset() if data.snapshot.usable else frozenset(TAB_NAMES)


def find_problems(
    data: CommandsData,
    *,
    apply: str = "none",
    apply_error: str = "",
    dismissed: frozenset[str] = frozenset(),
) -> tuple[Problem, ...]:
    """Every problem, errors first; a dismissed one stays hidden while it is the same."""

    snapshot = data.snapshot
    path = str(snapshot.path)
    found: list[Problem] = []
    if snapshot.cause is not None:
        found.append(
            load_problem(
                _DOCUMENT_TAB, path, snapshot.cause, snapshot.error,
                title="Your commands could not be loaded",
                effect="Voice Muffin cannot load its commands until this is fixed.",
                empty="no commands of your own, and every built-in command at its default",
            )
        )
    found.extend(
        stale_problem(_DOCUMENT_TAB, entry_id, path) for entry_id in snapshot.stale_ids
    )
    found.extend(
        _catalog_problem(data, value)
        for value in snapshot.diagnostics
        if value.severity == "error" and value.code != "user_document"
    )
    found.extend(
        Problem(f"voice:{index}", "attention", "builtin_actions", warning, "", (DISMISS,))
        for index, warning in enumerate(snapshot.voice_warnings())
    )
    found.extend(apply_problems(apply, apply_error, COMMANDS_APPLY))
    return sort_problems(_unique(found), dismissed)


def _catalog_problem(data: CommandsData, diagnostic: PackDiagnostic) -> Problem:
    entry_id = diagnostic.ids[0] if diagnostic.ids else ""
    record = data.record(entry_id)
    if diagnostic.code in _PACK_CODES and diagnostic.file != data.snapshot.path:
        # A built-in file itself is broken: only opening it can help.
        return Problem(
            f"pack:{diagnostic.file}:{diagnostic.message}",
            "error",
            _DOCUMENT_TAB,
            f"The built-in commands in {diagnostic.file.name} could not be loaded",
            "Voice Muffin cannot load its commands until this file is fixed.",
            (OPEN_FILE,),
            detail=diagnostic.message,
            path=str(diagnostic.file),
        )
    name = record.label if record is not None else entry_id or diagnostic.file.name
    others = [_label(data, value) for value in diagnostic.ids[1:]]
    title = f"“{name}” cannot be used"
    if others:
        title += f": it conflicts with “{others[0]}”"
    actions: tuple[ProblemAction, ...] = ()
    if record is not None:
        actions = (ProblemAction("open_entry", "Open it", argument=record.id),)
    return Problem(
        f"catalog:{diagnostic.code}:{','.join(diagnostic.ids)}:{diagnostic.field}",
        "error",
        _DOCUMENT_TAB if record is None else TAB_OF[record_entry_kind(record)],
        title,
        "Voice Muffin cannot load its commands until this is fixed: edit, disable or "
        "delete one of them.",
        actions,
        detail=diagnostic.message,
    )


def _label(data: CommandsData, entry_id: str) -> str:
    record = data.record(entry_id)
    return entry_id if record is None else record.label


def _unique(found: list[Problem]) -> list[Problem]:
    seen: set[str] = set()
    result: list[Problem] = []
    for problem in found:
        if problem.id not in seen:
            seen.add(problem.id)
            result.append(problem)
    return result


__all__ = ["COMMANDS_APPLY", "find_problems", "locked_tabs"]
