# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""What a manager's problem list is made of, independent of what the manager edits.

An error stops something from working and closes its tab to edits; anything
else only deserves attention.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias

from voice_muffin.core.json_store import StoreFailureCause

from ..authoring_host import AuthoringSourceError, AuthoringUnavailableError

Severity: TypeAlias = Literal["error", "attention"]
ProblemActionId: TypeAlias = Literal[
    "open_file", "open_folder", "reload", "start_over", "remove_stale", "apply",
    "retry_save", "retry_phones", "show_unavailable", "dismiss", "open_entry",
]


@dataclass(frozen=True)
class ProblemAction:
    id: ProblemActionId
    label: str
    # Shown for confirmation before the action runs; empty runs at once.
    confirm: str = ""
    # What the action is about, where the problem alone does not say it.
    argument: str = ""


@dataclass(frozen=True)
class Problem:
    # Stable while it is the same problem, so a dismissal is about this one only.
    id: str
    severity: Severity
    tab: str
    title: str
    effect: str
    actions: tuple[ProblemAction, ...] = ()
    # The exact error, shown on request.
    detail: str = ""
    path: str = ""


@dataclass(frozen=True)
class ApplySubject:
    """How a manager names its configuration-scoped edits that wait for Apply."""

    tab: str
    failed_title: str
    failed_effect: str
    # The footer line while saved edits wait for Apply.
    footer: str


def apply_problems(apply: str, apply_error: str, subject: ApplySubject) -> list[Problem]:
    """The problem entry that offers Apply again after an apply failed.

    Saved edits waiting for Apply are no problem: the user just made them, and
    the footer says so beside its Apply button.
    """

    action = ProblemAction("apply", "Apply changes")
    if apply == "error":
        return [
            Problem(
                "apply", "attention", subject.tab,
                subject.failed_title, subject.failed_effect, (action,),
                detail=apply_error,
            )
        ]
    return []


@dataclass(frozen=True)
class LoadFailure:
    """Why the manager has nothing at all to show; it fills the window."""

    title: str
    effect: str = ""
    detail: str = ""
    path: str = ""
    # Which of the two the path is; neither when there is nothing to open.
    opens: Literal["", "file", "folder"] = ""
    # It ends by itself, so the view asks again instead of offering a button.
    waiting: bool = False


OPEN_FILE = ProblemAction("open_file", "Open file")
OPEN_FOLDER = ProblemAction("open_folder", "Open folder")
RELOAD = ProblemAction("reload", "Reload")
DISMISS = ProblemAction("dismiss", "Dismiss")

CAUSES: Mapping[StoreFailureCause, str] = {
    "damaged": "{file} is damaged or empty.",
    "format": "{file} was written by another version of Voice Muffin.",
    "content": "Something in {file} is not valid, so none of it is used.",
    "conflict": "{file} no longer fits with the built-in entries, so none of it is used.",
    "locale": "{file} is for another language.",
    "unreadable": "{file} cannot be opened. Another program may be using it.",
}


def load_problem(
    tab: str,
    path: str,
    cause: StoreFailureCause,
    message: str,
    *,
    title: str,
    effect: str,
    empty: str,
) -> Problem:
    """One file of the user's that did not load; `empty` is what starting over leaves."""

    name = Path(path).name
    start_over = ProblemAction(
        "start_over",
        "Start over",
        confirm=(
            f"Start over with {empty}?\n\n"
            f"{name} is kept beside it as a backup, but nothing in it is used any more."
        ),
    )
    if cause == "unreadable":
        # Nothing is known to be wrong with the file: never offer to empty it.
        actions: tuple[ProblemAction, ...] = (RELOAD,)
    elif cause == "locale":
        actions = (OPEN_FOLDER, RELOAD, start_over)
    else:
        actions = (OPEN_FILE, RELOAD, start_over)
    return Problem(
        id=f"load:{tab}",
        severity="error",
        tab=tab,
        title=title,
        effect=(
            f"{CAUSES[cause].format(file=name)} {effect} "
            "Nothing can be saved on its tab until this is solved."
        ),
        actions=actions,
        detail=message,
        path=path,
    )


def stale_problem(tab: str, entry_id: str, path: str) -> Problem:
    """A change to a built-in entry this version no longer has: kept, unused, removable."""

    return Problem(
        id=f"stale:{tab}:{entry_id}",
        severity="attention",
        tab=tab,
        title=f"Your change to the built-in {entry_id!r} is not used",
        effect=(
            "This version of Voice Muffin has no such entry. The change is kept "
            "in case it returns."
        ),
        actions=(
            ProblemAction(
                "remove_stale",
                "Remove that change",
                confirm=f"Remove your change to the built-in {entry_id!r}?",
                argument=entry_id,
            ),
            OPEN_FILE,
            RELOAD,
        ),
        path=path,
    )


def sort_problems(found: list[Problem], dismissed: frozenset[str]) -> tuple[Problem, ...]:
    """Errors first; a dismissed problem stays hidden while it is the same."""

    return tuple(
        sorted(
            (value for value in found if value.id not in dismissed),
            key=lambda value: value.severity != "error",
        )
    )


def describe_load_failure(error: Exception) -> LoadFailure:
    if isinstance(error, AuthoringUnavailableError):
        return LoadFailure(str(error), waiting=True)
    if isinstance(error, AuthoringSourceError):
        if error.builtin:
            return LoadFailure(
                "A built-in file is missing or damaged",
                "Voice Muffin cannot load without it. Reinstalling restores it.",
                str(error), str(error.path), "folder",
            )
        return LoadFailure(
            "The configuration file could not be loaded",
            "Voice Muffin cannot load until it is corrected.",
            str(error), str(error.path), "file",
        )
    return LoadFailure("The manager could not be loaded", detail=str(error) or repr(error))


ProblemHandler: TypeAlias = Callable[[Problem, ProblemAction], None]

__all__ = [
    "CAUSES",
    "DISMISS",
    "OPEN_FILE",
    "OPEN_FOLDER",
    "RELOAD",
    "LoadFailure",
    "Problem",
    "ProblemAction",
    "ProblemActionId",
    "ProblemHandler",
    "Severity",
    "describe_load_failure",
    "load_problem",
    "sort_problems",
    "stale_problem",
]
