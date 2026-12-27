# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Headless owner of the Vocabulary Manager's state and intent sequencing.

The generic draft, guard and operation handling is `DraftManagerPresenter`;
this adds what only vocabulary has: promotion, sounds-like, pronunciations,
the punctuation apply, and the store-specific ways out of problems.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Literal, cast

from voice_muffin.authoring.records import ReplacementRecord, VocabularyRecord
from voice_muffin.authoring.service import AuthoringService
from voice_muffin.lexicon.learning import LearnedCorrection
from voice_muffin.lexicon.model import Pronunciation, PronunciationSource

from .core import (
    ApplyState,
    DraftManagerPresenter,
    DraftTabState,
    GuardChoice,
    ManagerStateBase,
    Submit,
    WorkerAction,
    _Operation,
    error_text,
)
from .model import Draft, RecordRef, SaveOutcome
from .problems import PUNCTUATION_APPLY, Problem, ProblemAction, find_problems, locked_tabs
from .tabs import (
    TAB_NAMES,
    CorrectionsTab,
    ManagerData,
    ManagerTab,
    PunctuationTab,
    ReplacementsTab,
    TabName,
    VocabularyTab,
    build_tabs,
    read_manager_data,
    shown_pronunciations,
)


@dataclass
class TabState(DraftTabState):
    """One tab's list, draft, and test result."""

    test_lines: tuple[str, ...] = ()
    # A learned correction this draft promotes when it is saved.
    promoting: str = ""
    # A promotion saved its replacement but could not disable its source.
    retry_disable: str = ""


@dataclass
class ManagerState(ManagerStateBase):
    active: TabName = "vocabulary"
    # Set when an Add-as-sounds-like needs the user to choose a word.
    choosing_word: str = ""
    # Why the last attempt to generate missing phones failed.
    phones_failure: str = ""


class ManagerPresenter(DraftManagerPresenter[ManagerData]):
    """State machine behind the Vocabulary Manager window."""

    tab_names: tuple[str, ...] = TAB_NAMES
    state: ManagerState
    tab_states: dict[str, TabState]
    tabs: dict[str, ManagerTab]
    _saving_kinds = DraftManagerPresenter._saving_kinds | {"reset_history", "retry_disable"}
    _draft_failure_kinds = frozenset({"save", "regenerate"})
    _stale_kinds = frozenset({"test", "regenerate", "promote"})
    _failure_verbs: Mapping[str, str] = MappingProxyType({
        **DraftManagerPresenter._failure_verbs,
        "regenerate": "Phones were not regenerated",
    })

    apply_subject = PUNCTUATION_APPLY

    def __init__(
        self,
        submit: Submit,
        *,
        changed: Callable[[], None] = lambda: None,
        active_punctuation_digest: Callable[[], str | None] = lambda: None,
        request_apply: Callable[[], bool] = lambda: False,
        dismissed: set[str] | None = None,
    ) -> None:
        super().__init__(
            submit,
            changed=changed,
            dismissed=dismissed,
            active_digest=active_punctuation_digest,
            request_apply=request_apply,
        )
        self.state = ManagerState()
        self.tabs = build_tabs()
        self.tab_states = {name: TabState() for name in TAB_NAMES}

    @property
    def tab(self) -> ManagerTab:
        return self.tabs[self.state.active]

    @property
    def current(self) -> TabState:
        return self.tab_states[self.state.active]

    # -- the generic presenter's hooks -------------------------------------------

    def _reader(self, reload_files: bool) -> WorkerAction:
        def read(service: AuthoringService) -> object:
            if reload_files:
                service.store.reload()
                service.punctuation.reload()
            return read_manager_data(service)

        return read

    def _locked_tabs(self, data: ManagerData) -> frozenset[str]:
        return frozenset(locked_tabs(data))

    def _find_problems(self, data: ManagerData, dismissed: frozenset[str]) -> tuple[Problem, ...]:
        return find_problems(
            data,
            runtime_loaded=self._active_digest() is not None,
            apply=self.state.apply,
            apply_error=self.state.apply_error,
            phones_failure=self.state.phones_failure,
            dismissed=dismissed,
        )

    def _problem_action(self, problem: Problem, action: ProblemAction) -> None:
        tab = cast(TabName, problem.tab)
        if action.id == "apply":
            self.apply()
        elif action.id == "show_unavailable":
            self._leave_draft("showing them", self._show_unavailable)
        elif action.id == "start_over":
            self._fix(tab, lambda service: service.start_over(tab), self._started_over)
        elif action.id == "remove_stale" and (tab == "replacements" or tab == "punctuation"):
            store: Literal["replacements", "punctuation"] = tab
            self._fix(
                tab,
                lambda service: service.remove_stale(store, action.argument),
                lambda _value: "Removed.",
            )
        elif action.id == "retry_save":
            self._fix(tab, lambda service: service.save_learned(), lambda _value: "Saved.")
        elif action.id == "retry_phones":
            self._fix(tab, lambda service: service.refresh_phones(), self._phones_refreshed)

    def _saved_digest(self) -> str | None:
        return None if self.data is None else self.data.saved_punctuation_digest

    def _special_action(self, action: str, draft: Draft) -> bool:
        if action == "sounds_like":
            self._leave_draft("adding a pronunciation", lambda: self._choose_word(draft))
            return True
        if action == "promote":
            self._leave_draft("promoting", lambda: self._promote(draft))
            return True
        return False

    def _save_action(self, state: DraftTabState, draft: Draft) -> WorkerAction:
        tab = self.tab
        promoting = cast(TabState, state).promoting
        if promoting and isinstance(tab, ReplacementsTab):
            return tab.promote(draft, promoting)
        return tab.save(draft)

    def _saved(self, state: DraftTabState) -> None:
        cast(TabState, state).promoting = ""

    def _finish(self, name: str, outcome: SaveOutcome, *, reopen: bool) -> None:
        self.tab_states[name].retry_disable = outcome.retry_disable
        super()._finish(name, outcome, reopen=reopen)

    def _actions_hidden(self, state: DraftTabState) -> bool:
        return bool(cast(TabState, state).promoting)

    def _edited(self, name: str) -> None:
        if name in {"written", "pronunciations"} and self.state.status == "Generating phones…":
            # An edit can obsolete a pending preview before its result arrives.
            self.state.status = ""

    def _reset_draft_state(self, state: DraftTabState) -> None:
        super()._reset_draft_state(state)
        vocabulary = cast(TabState, state)
        vocabulary.test_lines = ()
        vocabulary.promoting = ""

    def _failed(self, operation: _Operation, error: Exception) -> None:
        if operation.kind == "test":
            self.tab_states[operation.tab].test_lines = (f"Cannot test: {error_text(error)}",)
            return
        super()._failed(operation, error)

    def _phones_refreshed(self, failure: object) -> str:
        self.state.phones_failure = str(failure)
        return f"Phones are not available: {failure}" if failure else "Phones generated."

    def _show_unavailable(self) -> None:
        self.state.active = "corrections"
        self.current.items.search = ""
        self.current.items.filter = "unavailable"
        self._clear_messages()

    # -- promotion and sounds-like ----------------------------------------------------

    def _promote(self, draft: Draft) -> None:
        correction = cast(LearnedCorrection, draft.base)
        replacements = self.tabs["replacements"]
        assert isinstance(replacements, ReplacementsTab)
        target = self.tab_states["replacements"]
        if self._refused("replacements"):
            return
        if target.draft is not None and target.draft.dirty:
            self.state.status = (
                "Save or discard the unsaved change on the Literal replacements tab first."
            )
            return

        def prepared(value: object) -> None:
            target.draft = replacements.prefilled(
                cast(ReplacementRecord, value), self._next_serial()
            )
            target.items.selection = None
            self._reset_draft_state(target)
            target.promoting = correction.key
            self.state.active = "replacements"
            self.state.status = (
                f"Promoting {correction.heard!r}. Review it, then Save; "
                "the learned correction is disabled after the save."
            )

        assert self.data is not None
        self._run(
            "corrections", self.tabs["corrections"].run("promote", self.data, draft),
            "promote", prepared, draft.serial, lambda: self._promote(draft),
        )

    def retry_disable(self) -> None:
        """Retry only the second half of a promotion whose replacement is already saved."""

        state = self.tab_states["replacements"]
        tab = self.tabs["replacements"]
        key = state.retry_disable
        ref = state.items.selection
        if not key or ref is None or not isinstance(tab, ReplacementsTab):
            return

        def done(value: object) -> None:
            state.saving = False
            state.retry_disable = ""
            self._finish("replacements", cast(SaveOutcome, value), reopen=True)

        state.saving = True
        self._run(
            "replacements", tab.retry_disable(ref, key), "retry_disable", done, None,
            self.retry_disable,
        )

    def _choose_word(self, draft: Draft) -> None:
        correction = cast(LearnedCorrection, draft.base)
        assert self.data is not None
        linked = correction.vocabulary_id
        if linked is not None and self.data.lexicon.snapshot.vocabulary_entry(linked) is not None:
            self.add_sounds_like(correction.key, linked)
            return
        # The view opens a searchable list of words and answers `add_sounds_like`.
        self.state.choosing_word = correction.key
        self._changed()

    def word_choices(self, search: str = "") -> tuple[tuple[str, str], ...]:
        """`(vocabulary id, written form)` for the sounds-like selector."""

        if self.data is None:
            return ()
        needle = search.casefold().strip()
        return tuple(
            (entry.id, entry.written)
            for entry in sorted(
                self.data.lexicon.snapshot.vocabulary, key=lambda value: value.written.casefold()
            )
            if not needle
            or any(needle in value.casefold() for value in (entry.written, *entry.spellings))
        )

    def cancel_word_choice(self) -> None:
        self.state.choosing_word = ""
        self._changed()

    def add_sounds_like(self, key: str, vocabulary_id: str) -> None:
        """Open the word with the heard spelling added, for review before Save."""

        self.state.choosing_word = ""
        target = self.tab_states["vocabulary"]
        if self._refused("vocabulary"):
            return
        if target.draft is not None and target.draft.dirty:
            self.state.status = (
                "Save or discard the unsaved change on the Custom vocabulary tab first."
            )
            self._changed()
            return

        def prepared(value: object) -> None:
            base, draft = cast(tuple[VocabularyRecord, VocabularyRecord], value)
            tab = self.tabs["vocabulary"]
            assert self.data is not None
            opened = tab.open(self.data, tab.ref("user", base.id), self._next_serial())
            if opened is None:
                self.state.status = "That word no longer exists."
                return
            target.draft = replace(
                opened,
                base=base,
                fields={**opened.fields, "pronunciations": draft.entry.pronunciations},
            )
            target.items.selection = opened.ref
            self._reset_draft_state(target)
            self.state.active = "vocabulary"
            self._generate_pronunciation(
                draft.entry.pronunciations[-1],
                note="The learned correction is unchanged.",
            )

        self._run(
            "corrections",
            lambda service: service.sounds_like_draft(key, vocabulary_id),
            "sounds_like", prepared, None, lambda: self.add_sounds_like(key, vocabulary_id),
        )

    # -- pronunciations ------------------------------------------------------------------

    def add_pronunciation(self, source: PronunciationSource, text: str) -> None:
        rows = self._edit_pronunciations(lambda rows: (*rows, _pronunciation(source, text)))
        if rows is not None and rows[-1].is_spelling_backed:
            self._generate_pronunciation(rows[-1])

    def edit_pronunciation(self, index: int, text: str) -> None:
        def change(rows: tuple[Pronunciation, ...]) -> tuple[Pronunciation, ...]:
            row = rows[index]
            if row.source == "auto":
                raise ValueError("The automatic pronunciation follows the written form.")
            return (*rows[:index], _pronunciation(row.source, text), *rows[index + 1 :])

        rows = self._edit_pronunciations(change)
        if rows is not None and rows[index].is_spelling_backed:
            self._generate_pronunciation(rows[index])

    def remove_pronunciation(self, index: int) -> None:
        def change(rows: tuple[Pronunciation, ...]) -> tuple[Pronunciation, ...]:
            if rows[index].source == "auto":
                raise ValueError("The automatic pronunciation cannot be removed.")
            return (*rows[:index], *rows[index + 1 :])

        self._edit_pronunciations(change)

    def _edit_pronunciations(
        self, change: Callable[[tuple[Pronunciation, ...]], tuple[Pronunciation, ...]]
    ) -> tuple[Pronunciation, ...] | None:
        draft = self.current.draft
        if (draft is None or self.state.active != "vocabulary"
                or draft.read_only or self.current.saving or self.locked):
            return None
        try:
            rows = change(shown_pronunciations(draft.fields))
        except (IndexError, TypeError, ValueError) as exc:
            self.current.draft = draft.failed(str(exc), ("pronunciations",))
            self._changed()
            return None
        self.edit("pronunciations", rows)
        return rows

    def regenerate(self, index: int) -> None:
        draft = self.current.draft
        if draft is None or not isinstance(self.tab, VocabularyTab):
            return
        try:
            target = shown_pronunciations(draft.fields)[index]
            if not target.is_spelling_backed:
                raise ValueError("Manual phones are authored; they are never regenerated.")
        except (IndexError, ValueError) as exc:
            self.current.draft = draft.failed(str(exc), ("pronunciations",))
            self._changed()
            return
        self._generate_pronunciation(target)

    def _generate_pronunciation(self, target: Pronunciation, *, note: str = "") -> None:
        """Resolve one row off the Tk thread without saving or overwriting later edits."""

        state, draft, tab = self.current, self.current.draft, self.tab
        if (draft is None or not isinstance(tab, VocabularyTab)
                or draft.read_only or state.saving or self.locked):
            return
        serial = draft.serial

        def valid() -> bool:
            current = state.draft
            # Save independently fills missing phones. Late previews must not
            # change a saving, discarded, renamed, or switched-away draft.
            return (
                not self.state.closed and self.state.active == "vocabulary"
                and not state.saving and not self.locked
                and current is not None and current.serial == serial
                and target in shown_pronunciations(current.fields)
            )

        def done(value: object) -> None:
            generated, failure = cast(tuple[Pronunciation, str], value)
            current = state.draft
            assert current is not None
            if failure:
                self.state.warning = f"Phones are not available: {failure}"
                self.state.status = "Phones were not generated."
                return
            rows = tuple(
                generated if row == target else row
                for row in shown_pronunciations(current.fields)
            )
            if rows != shown_pronunciations(current.fields):
                state.draft = current.with_field("pronunciations", rows)
            self.state.status = (
                "Phones generated. Save changes to keep them." if self.dirty
                else "Phones are up to date."
            )
            if note:
                self.state.status += f" {note}"

        def retry() -> None:
            if valid():
                self._generate_pronunciation(target, note=note)

        self.state.status = "Generating phones…"
        self.state.warning = ""
        self._run(
            "vocabulary", tab.regenerate(target), "regenerate", done, serial, retry,
            valid=valid,
        )

    # -- test ------------------------------------------------------------------------------

    # The window shows no test area for now: its raw matcher output confused
    # users. The preview stays here for the form it will come back in.
    def test(self, text: str) -> None:
        """Preview typed text with the draft in place; nothing is saved or learned."""

        state = self.current
        if not self.tab.can_test or not text.strip():
            return
        name = self.state.active
        serial = None if state.draft is None else state.draft.serial

        def done(value: object) -> None:
            self.tab_states[name].test_lines = cast(tuple[str, ...], value)

        state.test_lines = ("Testing…",)
        self._run(name, self.tab.test(state.draft, text), "test", done, serial, None)

    # -- categories ---------------------------------------------------------------

    def move_entry(self, ref: RecordRef, category_id: str) -> None:
        """Move one stored entry without opening it or changing anything else about it."""

        name = cast(TabName, self.state.active)
        if self._refused():
            return
        if name == "corrections":
            self.state.status = "This entry's category cannot be changed here."
            self._changed()
            return

        def run(service: AuthoringService) -> object:
            if name == "punctuation":
                service.move_punctuation(ref.id, category_id)
            elif name == "vocabulary":
                service.store.move_entry("vocabulary", ref.id, category_id)
            elif ref.layer == "shipped":
                service.store.move_builtin_replacement(ref.id, category_id)
            else:
                service.store.move_entry("replacements", ref.id, category_id)
            return None

        def done(_value: object) -> None:
            self.state.status = "Moved."
            self.refresh()

        self._run(name, run, "move", done, None, lambda: self.move_entry(ref, category_id))


def _pronunciation(source: PronunciationSource, text: str) -> Pronunciation:
    """A row as authored: a spelling without phones, or manual phones without a spelling."""

    if source == "manual_phones":
        return Pronunciation(source, phones=tuple(text.split()))
    return Pronunciation(source, text.strip())


# Re-exported so a view needs only this module.
__all__ = [
    "ApplyState",
    "CorrectionsTab",
    "GuardChoice",
    "ManagerPresenter",
    "ManagerState",
    "PunctuationTab",
    "ReplacementsTab",
    "Submit",
    "TabState",
    "VocabularyTab",
]
