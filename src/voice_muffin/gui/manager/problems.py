# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""What the manager's problem list shows: what is wrong, what it affects, and the ways out.

Pure: one read of the stores in, plain sentences and offered actions out. An
error stops something from working and closes its tab to edits; anything else
only deserves attention.
"""

from __future__ import annotations

from collections.abc import Mapping

from voice_muffin.authoring.records import LEARNED_UNAVAILABLE, learned_category
from voice_muffin.core.json_store import StoreFailureCause

from .problem_model import (
    DISMISS,
    OPEN_FOLDER,
    RELOAD,
    ApplySubject,
    LoadFailure,
    Problem,
    ProblemAction,
    ProblemHandler,
    Severity,
    apply_problems,
    describe_load_failure,
    load_problem,
    sort_problems,
    stale_problem,
)
from .tabs import ManagerData, TabName

PUNCTUATION_APPLY = ApplySubject(
    tab="punctuation",
    failed_title="Punctuation changes could not be applied",
    failed_effect="They are saved. Dictation keeps what it used before.",
    footer="Punctuation: saved, not active yet. Apply changes to use it in dictation.",
)

_TITLES: Mapping[TabName, str] = {
    "vocabulary": "Your custom words could not be loaded",
    "replacements": "Your literal replacements could not be loaded",
    "punctuation": "Your punctuation could not be loaded",
    "corrections": "Your learned corrections could not be loaded",
}
_EFFECTS: Mapping[TabName, str] = {
    "vocabulary": "Your custom words, and what was learned for them, are not used.",
    "replacements": (
        "Your literals are not used, and built-in ones you changed or disabled "
        "are back to their default."
    ),
    "corrections": "Learned suggestions are off, and nothing new is learned.",
}
_EMPTY: Mapping[TabName, str] = {
    "vocabulary": "no custom words",
    "replacements": "no literals of your own, and every built-in one at its default",
    "punctuation": "no punctuation of your own, and every built-in one at its default",
    "corrections": "nothing learned",
}


def locked_tabs(data: ManagerData) -> frozenset[TabName]:
    """Tabs whose file nothing may be written to; see `AuthoringService.start_over`."""

    tabs: set[TabName] = {error.store for error in data.lexicon.snapshot.load_errors}
    if data.punctuation.cause is not None:
        tabs.add("punctuation")
    if data.corrections_status.status in {"invalid", "migration_blocked"}:
        tabs.add("corrections")
    return frozenset(tabs)


def find_problems(
    data: ManagerData,
    *,
    runtime_loaded: bool,
    apply: str = "none",
    apply_error: str = "",
    phones_failure: str = "",
    dismissed: frozenset[str] = frozenset(),
) -> tuple[Problem, ...]:
    """Every problem, errors first; a dismissed one stays hidden while it is the same."""

    found = [
        *_load_problems(data, runtime_loaded),
        *_stale_problems(data),
        *apply_problems(apply, apply_error, PUNCTUATION_APPLY),
        *_learned_problems(data),
        *_phone_problems(data, phones_failure),
    ]
    return sort_problems(found, dismissed)


def _load_problems(data: ManagerData, runtime_loaded: bool) -> list[Problem]:
    found = [
        _load_problem(
            error.store, error.path, error.cause, error.message, _EFFECTS[error.store]
        )
        for error in data.lexicon.snapshot.load_errors
    ]
    if data.punctuation.cause is not None:
        found.append(
            _load_problem(
                "punctuation",
                str(data.punctuation.path),
                data.punctuation.cause,
                data.punctuation.error,
                # A running session keeps what it loaded; a start needs the file.
                "Dictation keeps the punctuation it started with, but Voice Muffin "
                "cannot load again until this is fixed."
                if runtime_loaded
                else "Voice Muffin cannot load until this is fixed. Then close this "
                "window and press Retry.",
            )
        )
    return found


def _load_problem(
    tab: TabName, path: str, cause: StoreFailureCause, message: str, effect: str
) -> Problem:
    return load_problem(
        tab, path, cause, message, title=_TITLES[tab], effect=effect, empty=_EMPTY[tab]
    )


def _stale_problems(data: ManagerData) -> list[Problem]:
    groups: tuple[tuple[TabName, tuple[str, ...], str], ...] = (
        ("replacements", data.lexicon.stale_builtins.ids, data.replacements_path),
        ("punctuation", data.punctuation.user.stale_ids, str(data.punctuation.path)),
    )
    return [stale_problem(tab, entry_id, path) for tab, ids, path in groups for entry_id in ids]


def _learned_problems(data: ManagerData) -> list[Problem]:
    status, report = data.corrections_status, data.corrections_report
    found: list[Problem] = []

    def add(
        problem_id: str, title: str, effect: str, *actions: ProblemAction,
        detail: str = "", path: str = status.path,
    ) -> None:
        found.append(
            Problem(problem_id, "attention", "corrections", title, effect, actions, detail, path)
        )

    fields = ", ".join(report.reset_fields)
    if status.status == "migration_blocked":
        if data.learning_enabled:
            add(
                "reset_blocked",
                "Learned counts could not be reset",
                f"A settings change ({fields}) needs them reset. Until then they are "
                "not used, and nothing new is learned.",
                RELOAD, OPEN_FOLDER, detail=report.detail,
            )
        else:
            # Reloading cannot help: the reset is only written while learning is on.
            add(
                "reset_blocked",
                "Learned counts are not used",
                f"A settings change ({fields}) needs them reset, which only happens "
                "while learning is turned on.",
                OPEN_FOLDER, detail=report.detail,
            )
    elif report.reset_fields:
        add(
            f"reset:{report.backup_path}",
            "Learned counts were reset",
            f"A settings change ({fields}) changed how they are counted. Your "
            "corrections are still there, and the old counts are in the backup.",
            ProblemAction("open_folder", "Open backup folder"), DISMISS,
            path=report.backup_path or status.path,
        )
    if status.dirty and status.last_error:
        add(
            "unsaved",
            "Learned corrections are not saved",
            "They work now, and are lost if Voice Muffin closes before a save succeeds.",
            ProblemAction("retry_save", "Retry save"), detail=status.last_error,
        )
    if status.over_capacity:
        add(
            "over_capacity",
            "There are more learned corrections than the limit",
            f"{status.entries} are stored and the limit is {data.learned_limit}. The next "
            "one learned removes the weakest; disabled and boosted ones are kept.",
            DISMISS,
        )
    if data.lexicon.snapshot.load_error("vocabulary") is None:
        # With the whole vocabulary unreadable, its own problem already says this.
        lost = sum(
            1 for value in data.corrections
            if learned_category(value, data.lexicon) is LEARNED_UNAVAILABLE
        )
        if lost:
            add(
                f"unavailable:{lost}",
                "1 learned correction has lost its word" if lost == 1
                else f"{lost} learned corrections have lost their word",
                "They are kept but not used. Adding the word again brings them back.",
                ProblemAction("show_unavailable", "Show them"), DISMISS,
            )
    return found


def _phone_problems(data: ManagerData, failure: str) -> list[Problem]:
    missing = sum(
        1 for entry in data.lexicon.snapshot.vocabulary
        if any(value.is_spelling_backed and not value.phones for value in entry.pronunciations)
    )
    if not missing:
        return []
    return [
        Problem(
            "phones", "attention", "vocabulary",
            "1 custom word has no phones yet" if missing == 1
            else f"{missing} custom words have no phones yet",
            "Without them a word is recognized only when it is heard exactly as spelled.",
            (ProblemAction("retry_phones", "Retry"),),
            detail=failure,
        )
    ]


__all__ = [
    "LoadFailure",
    "Problem",
    "ProblemAction",
    "ProblemHandler",
    "Severity",
    "describe_load_failure",
    "find_problems",
    "locked_tabs",
]
