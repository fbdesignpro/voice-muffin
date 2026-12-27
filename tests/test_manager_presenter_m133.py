# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Vocabulary Manager state, ownership handoff, and window wiring (V133-6)."""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from tkinter import TclError, font
from types import SimpleNamespace
from typing import Any, cast

import pytest

from tests.m133_helpers import (
    ManagerHarness,
    config_at,
    homophone,
    learn,
    linked,
    service_at,
)
from voice_muffin.authoring.service import AuthoringService
from voice_muffin.core.categories import Category
from voice_muffin.gui.authoring_host import (
    AuthoringHost,
    AuthoringResult,
    AuthoringUnavailableError,
    AuthoringWorker,
)
from voice_muffin.gui.manager.model import RecordRef
from voice_muffin.gui.manager.presenter import ManagerPresenter
from voice_muffin.gui.manager.tabs import boost_label, output_label
from voice_muffin.gui.preferences import (
    GuiPreferences,
    load_gui_preferences,
    save_gui_preferences,
)
from voice_muffin.lexicon.learning import CorrectionCounts
from voice_muffin.lexicon.model import Pronunciation, UserReplacementEntry, VocabularyEntry
from voice_muffin.lexicon.store import LexiconStore
from voice_muffin.runtime.bootstrap import EnvironmentOptions, RuntimeEnvironment
from voice_muffin.transcription.punctuation import SpokenPunctuationEntry

WORD = RecordRef("vocabulary", "user", "v_word")


def harness(tmp_path: Path, **kwargs: Any) -> ManagerHarness:
    service = service_at(tmp_path, **kwargs)
    service.store.create_category("vocabulary", "names", "Names")
    service.store.save_vocabulary_entry(
        VocabularyEntry("v_word", "Word", pronunciations=(
            Pronunciation("auto", "Word", tuple("word"), "letters:1"),
        )),
        category="names",
    )
    service.store.save_vocabulary_entry(VocabularyEntry("v_other", "Other", auto_replace=False))
    return ManagerHarness(service)


def labels(h: ManagerHarness) -> dict[str, list[str]]:
    return {
        group.category.label: [row.label for row in group.rows]
        for group in h.presenter.current.items.groups()
    }


# -- list: categories, search, filter, selection -------------------------------------


def test_entries_are_listed_under_their_categories_including_empty_ones(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.service.store.create_category("vocabulary", "empty", "Empty")
    h.presenter.published()
    h.run()
    assert labels(h) == {"General": ["Other"], "Empty": [], "Names": ["Word"]}


@pytest.mark.parametrize("search", ["word", "V_WORD", "wo"])
def test_search_looks_at_text_aliases_and_ids_and_hides_empty_groups(
    tmp_path: Path, search: str
) -> None:
    h = harness(tmp_path)
    h.presenter.set_search(search)
    assert labels(h) == {"Names": ["Word"]}


def test_search_and_filter_never_change_the_stores(tmp_path: Path) -> None:
    h = harness(tmp_path)
    generation = h.service.store.snapshot().generation
    revision = h.service.store.authoring().publication_revision
    h.presenter.set_filter("offer")
    assert labels(h) == {"General": ["Other"]}
    h.presenter.set_search("nothing matches")
    h.presenter.toggle_category("names", False)
    assert h.pending.empty()
    assert h.service.store.snapshot().generation == generation
    assert h.service.store.authoring().publication_revision == revision


def test_a_match_is_shown_even_inside_a_collapsed_category(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.presenter.toggle_category("names", False)
    assert not next(g for g in h.presenter.current.items.groups() if g.rows
                    and g.rows[0].label == "Word").expanded
    h.presenter.set_search("word")
    assert h.presenter.current.items.groups()[0].expanded


def test_selection_and_expansion_survive_a_rename_and_a_refresh(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.presenter.toggle_category("general", False)
    h.presenter.select(WORD)
    h.service.store.save_vocabulary_entry(VocabularyEntry("v_word", "Aardvark"))
    h.presenter.published()
    h.run()
    # Selected by stable identity, not by label or list position.
    assert h.presenter.current.items.selection == WORD
    assert h.fields["written"] == "Aardvark"
    assert not h.presenter.current.items.groups()[0].expanded


def test_a_new_entry_starts_in_the_selected_category_or_in_general(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.presenter.add()
    assert h.fields["category"] == "general"
    h.presenter.select_category("names")
    h.presenter.add()
    assert h.fields["category"] == "names"


# -- drafts -------------------------------------------------------------------------------


def test_cancel_discards_the_draft_and_writes_nothing(tmp_path: Path) -> None:
    h = harness(tmp_path)
    written = h.service.store.vocabulary_path.read_bytes()
    h.presenter.select(WORD)
    h.presenter.edit("written", "Changed")
    assert h.presenter.dirty
    h.presenter.cancel()
    assert not h.presenter.dirty
    assert h.fields["written"] == "Word"
    assert h.pending.empty()
    assert h.service.store.vocabulary_path.read_bytes() == written


def test_save_announces_success_only_after_the_worker_reports_it(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.presenter.select(WORD)
    h.presenter.edit("boost", 2.0)
    h.presenter.save()
    assert h.presenter.state.status == "Saving…"
    result = h.perform()
    assert h.presenter.state.status == "Saving…"
    h.presenter.on_result(result)
    h.run()
    assert h.presenter.state.status == "Saved."
    assert not h.presenter.dirty
    entry = h.service.store.snapshot().vocabulary_entry("v_word")
    assert entry is not None and entry.boost == 2.0


def test_saving_an_unchanged_record_publishes_nothing(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.presenter.select(WORD)
    h.presenter.save()
    assert h.pending.empty()
    assert h.presenter.state.status == "No changes to save."


def test_a_new_word_gets_its_automatic_row_as_it_is_typed_and_an_id_on_save(
    tmp_path: Path,
) -> None:
    from voice_muffin.gui.manager.tabs import shown_pronunciations

    h = harness(tmp_path)
    h.presenter.add()
    assert shown_pronunciations(h.fields) == ()
    h.presenter.edit("written", "Kubernetes")
    assert shown_pronunciations(h.fields) == (Pronunciation("auto", "Kubernetes"),)
    h.presenter.add_pronunciation("sounds_like", "cooper netties")
    h.presenter.save()
    h.run()
    assert h.presenter.current.items.selection == RecordRef(
        "vocabulary", "user", "v_kubernetes"
    )
    entry = h.service.store.snapshot().vocabulary_entry("v_kubernetes")
    assert entry is not None
    assert [(v.source, bool(v.phones)) for v in entry.pronunciations] == [
        ("auto", True), ("sounds_like", True),
    ]


def test_an_invalid_draft_is_kept_with_the_offending_field_named(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.presenter.select(WORD)
    h.presenter.edit("written", " padded ")
    h.presenter.save()
    h.run()
    draft = h.presenter.current.draft
    assert draft is not None
    assert draft.fields["written"] == " padded "
    assert draft.error_fields == ("written",)
    assert h.presenter.state.status.startswith("Not saved")
    entry = h.service.store.snapshot().vocabulary_entry("v_word")
    assert entry is not None and entry.written == "Word"


def test_a_failed_write_keeps_the_draft_and_retry_saves_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = harness(tmp_path)
    h.presenter.select(WORD)
    h.presenter.edit("boost", 1.0)
    with monkeypatch.context() as patch:
        patch.setattr(
            "voice_muffin.lexicon.store.write_json_document",
            lambda *_a: (_ for _ in ()).throw(OSError("disk full")),
        )
        h.presenter.save()
        h.run()
    assert "disk full" in h.presenter.state.status
    assert h.presenter.dirty and h.presenter.state.can_retry
    h.presenter.retry()
    h.run()
    assert h.presenter.state.status == "Saved."
    assert not h.presenter.state.can_retry


def test_a_file_changed_on_disk_offers_reload_and_the_draft_survives_it(
    tmp_path: Path,
) -> None:
    h = harness(tmp_path)
    h.presenter.select(WORD)
    h.presenter.edit("boost", 1.0)
    other = service_at(tmp_path).store
    other.move_entry("vocabulary", "v_word", "general")
    h.presenter.save()
    h.run()
    assert h.presenter.state.needs_reload
    h.presenter.reload_files()
    h.run()
    assert h.presenter.dirty
    h.presenter.save()
    h.run()
    authoring = h.service.store.authoring()
    entry = authoring.snapshot.vocabulary_entry("v_word")
    # The other program's move and this edit both survive.
    assert entry is not None and entry.boost == 1.0
    assert authoring.vocabulary_layout.category_of("v_word") == "general"


def test_an_automatic_publication_never_overwrites_a_draft(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.presenter.select(WORD)
    h.presenter.edit("written", "Mine")
    learn(h.service, linked("wurd", "v_word", "Word"))
    h.service.store.move_entry("vocabulary", "v_word", "general")
    h.presenter.published()
    h.run()
    assert h.fields["written"] == "Mine"
    assert h.fields["category"] == "names"
    h.presenter.save()
    h.run()
    authoring = h.service.store.authoring()
    assert authoring.vocabulary_layout.category_of("v_word") == "general"
    entry = authoring.snapshot.vocabulary_entry("v_word")
    assert entry is not None and entry.written == "Mine"


def test_a_conflicting_edit_elsewhere_is_shown_on_its_field(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.presenter.select(WORD)
    h.presenter.edit("boost", 1.0)
    h.service.store.save_vocabulary_entry(VocabularyEntry("v_word", "Word", boost=-2.0))
    h.presenter.save()
    h.run()
    draft = h.presenter.current.draft
    assert draft is not None
    assert draft.error_fields == ("boost",)
    assert draft.fields["boost"] == 1.0


def test_a_draft_whose_record_was_removed_says_so_before_saving(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.presenter.select(WORD)
    h.presenter.edit("boost", 1.0)
    h.service.store.remove_vocabulary_entry("v_word")
    h.presenter.published()
    h.run()
    assert "removed elsewhere" in h.presenter.editor().notes[0]
    assert h.fields["boost"] == 1.0
    h.presenter.save()
    h.run()
    assert "removed elsewhere" in h.presenter.state.status


# -- Save / Discard / Stay -------------------------------------------------------------------


def _select_other(h: ManagerHarness) -> None:
    h.presenter.select(RecordRef("vocabulary", "user", "v_other"))


def _switch_tab(h: ManagerHarness) -> None:
    h.presenter.select_tab("replacements")


def _close(h: ManagerHarness) -> None:
    h.presenter.request_close()


def _select_category(h: ManagerHarness) -> None:
    h.presenter.select_category("names")


LEAVING = pytest.mark.parametrize("leave", [_select_other, _switch_tab, _close, _select_category])


def _left(h: ManagerHarness) -> bool:
    state = h.presenter.state
    return (
        state.closed or state.active != "vocabulary"
        or h.presenter.current.items.selection != WORD
    )


@LEAVING
def test_leaving_an_unsaved_draft_asks_and_stay_keeps_everything(
    tmp_path: Path, leave: Any
) -> None:
    h = harness(tmp_path)
    h.presenter.select(WORD)
    h.presenter.edit("boost", 1.0)
    leave(h)
    assert h.presenter.state.guard
    assert not _left(h)
    h.presenter.resolve_guard("stay")
    assert not _left(h)
    assert h.presenter.dirty


@LEAVING
def test_discard_leaves_without_writing(tmp_path: Path, leave: Any) -> None:
    h = harness(tmp_path)
    written = h.service.store.vocabulary_path.read_bytes()
    h.presenter.select(WORD)
    h.presenter.edit("boost", 1.0)
    leave(h)
    h.presenter.resolve_guard("discard")
    assert _left(h)
    assert h.service.store.vocabulary_path.read_bytes() == written


@LEAVING
def test_save_leaves_only_after_the_save_succeeded(tmp_path: Path, leave: Any) -> None:
    h = harness(tmp_path)
    h.presenter.select(WORD)
    h.presenter.edit("boost", 1.0)
    leave(h)
    h.presenter.resolve_guard("save")
    assert not _left(h)
    h.run()
    assert _left(h)
    entry = h.service.store.snapshot().vocabulary_entry("v_word")
    assert entry is not None and entry.boost == 1.0


@LEAVING
def test_a_failed_save_stays_with_the_draft(tmp_path: Path, leave: Any) -> None:
    h = harness(tmp_path)
    h.presenter.select(WORD)
    h.presenter.edit("written", "")
    leave(h)
    h.presenter.resolve_guard("save")
    h.run()
    assert not _left(h)
    assert h.presenter.dirty


def test_a_clean_draft_leaves_at_once(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.presenter.select(WORD)
    _select_other(h)
    assert not h.presenter.state.guard
    assert h.fields["written"] == "Other"


# -- obsolete completions -----------------------------------------------------------------------


def test_a_test_result_for_a_closed_draft_is_ignored(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.presenter.select(WORD)
    h.presenter.test("some word here")
    late = h.perform()
    _select_other(h)
    h.presenter.on_result(late)
    assert h.presenter.current.test_lines == ()


def test_regenerated_phones_never_land_in_another_draft(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.presenter.select(WORD)
    h.presenter.regenerate(0)
    late = h.perform()
    _select_other(h)
    before = h.fields
    h.presenter.on_result(late)
    assert h.fields == before


def test_a_result_nobody_is_waiting_for_is_ignored(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.presenter.on_result(AuthoringResult(9_999, error=RuntimeError("from an older window")))
    assert h.presenter.state.status == ""


# -- vocabulary editor ----------------------------------------------------------------------------


def test_the_automatic_row_is_derived_and_cannot_be_edited_or_removed(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.presenter.select(WORD)
    for attempt in (
        lambda: h.presenter.edit_pronunciation(0, "other"),
        lambda: h.presenter.remove_pronunciation(0),
    ):
        attempt()
        draft = h.presenter.current.draft
        assert draft is not None
        assert draft.error_fields == ("pronunciations",)
        assert not draft.dirty


def test_sounds_like_add_and_change_generate_phones_without_saving(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.presenter.select(WORD)
    before = h.service.store.vocabulary_path.read_bytes()
    h.presenter.add_pronunciation("sounds_like", "wur d")
    assert not h.fields["pronunciations"][1].phones
    assert h.presenter.dirty
    h.run()
    assert h.fields["pronunciations"][1] == Pronunciation(
        "sounds_like", "wur d", tuple("wurd"), "letters:1"
    )
    h.presenter.edit_pronunciation(1, "wer d")
    assert not h.fields["pronunciations"][1].phones
    h.run()
    assert h.fields["pronunciations"][1] == Pronunciation(
        "sounds_like", "wer d", tuple("werd"), "letters:1"
    )
    assert h.service.store.vocabulary_path.read_bytes() == before
    assert h.presenter.can_save
    h.presenter.save()
    h.run()
    stored = h.service.store.snapshot().vocabulary_entry("v_word")
    assert stored is not None and stored.pronunciations == h.fields["pronunciations"]
    assert not h.presenter.dirty


def test_sounds_like_can_generate_before_the_written_form_is_filled(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.presenter.add()
    h.presenter.add_pronunciation("sounds_like", "wur d")
    h.run()
    assert h.fields["pronunciations"] == (
        Pronunciation("sounds_like", "wur d", tuple("wurd"), "letters:1"),
    )
    assert h.fields["written"] == ""


def test_late_phone_results_do_not_replace_edited_or_removed_rows(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.presenter.select(WORD)
    h.presenter.add_pronunciation("sounds_like", "first")
    first = h.perform()
    h.presenter.edit_pronunciation(1, "second")
    h.presenter.on_result(first)
    assert h.fields["pronunciations"][1] == Pronunciation("sounds_like", "second")
    second = h.perform()
    h.presenter.remove_pronunciation(1)
    h.presenter.on_result(second)
    assert len(h.fields["pronunciations"]) == 1
    assert h.presenter.state.status != "Generating phones…"
    assert not h.presenter.dirty


def test_automatic_phone_generation_failure_keeps_unsaved_spelling(tmp_path: Path) -> None:
    h = harness(tmp_path, failure="espeak is missing")
    h.presenter.select(WORD)
    h.presenter.add_pronunciation("sounds_like", "wurd")
    h.run()
    assert h.fields["pronunciations"][1] == Pronunciation("sounds_like", "wurd")
    assert "espeak is missing" in h.presenter.state.warning
    assert h.presenter.dirty
    stored = h.service.store.snapshot().vocabulary_entry("v_word")
    assert stored is not None and len(stored.pronunciations) == 1


def test_manual_phones_are_authored_and_never_regenerated(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.presenter.select(WORD)
    h.presenter.add_pronunciation("manual_phones", "w ɜː d")
    rows = h.fields["pronunciations"]
    assert rows[1].phones == ("w", "ɜː", "d")
    h.presenter.regenerate(1)
    assert h.pending.empty()
    draft = h.presenter.current.draft
    assert draft is not None and "never regenerated" in draft.error
    h.presenter.edit_pronunciation(1, "w ə d")
    assert h.fields["pronunciations"][1].phones == ("w", "ə", "d")


def test_a_regeneration_failure_is_reported_and_fabricates_nothing(tmp_path: Path) -> None:
    h = harness(tmp_path, failure="espeak is missing")
    h.presenter.select(WORD)
    before = h.fields["pronunciations"]
    h.presenter.regenerate(0)
    h.run()
    assert "espeak is missing" in h.presenter.state.warning
    assert h.fields["pronunciations"] == before


def test_a_save_without_a_provider_succeeds_with_a_warning(tmp_path: Path) -> None:
    h = harness(tmp_path, failure="espeak is missing")
    h.presenter.add()
    h.presenter.edit("written", "Fresh")
    h.presenter.save()
    h.run()
    assert h.presenter.state.status == "Saved."
    assert "espeak is missing" in h.presenter.state.warning


def test_the_typed_test_shows_the_unsaved_draft(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.presenter.select(WORD)
    h.presenter.add_pronunciation("sounds_like", "quick brown")
    h.presenter.test("the quick brown fox")
    h.run()
    assert any("'quick brown' → 'Word'" in line for line in h.presenter.current.test_lines)
    entry = h.service.store.snapshot().vocabulary_entry("v_word")
    assert entry is not None and len(entry.pronunciations) == 1


def test_deleting_a_word_names_the_learned_history_that_goes_with_it(tmp_path: Path) -> None:
    h = harness(tmp_path)
    learn(h.service, linked("wurd", "v_word", "Word"))
    h.presenter.published()
    h.run()
    h.presenter.select(WORD)
    delete = next(a for a in h.presenter.editor().actions if a.id == "delete")
    assert "1 learned correction" in delete.confirm
    assert "wurd → Word" in delete.confirm
    h.presenter.run_action("delete")
    h.run()
    assert h.service.store.snapshot().vocabulary_entry("v_word") is None
    assert h.service.store.corrections() == ()


@pytest.mark.parametrize(
    ("value", "shown"), [(0.0, "0"), (1.0, "+1"), (-2.0, "-2"), (0.35, "+0.35")]
)
def test_boosts_outside_the_five_steps_keep_their_number(value: float, shown: str) -> None:
    assert boost_label(value) == shown


# -- hard replacements ------------------------------------------------------------------------------


ETC = RecordRef("replacements", "shipped", "et_cetera")
COMMA = RecordRef("punctuation", "base", "comma")


def opened(tmp_path: Path, ref: RecordRef) -> ManagerHarness:
    h = harness(tmp_path)
    h.presenter.select_tab(cast(Any, ref.catalog))
    h.presenter.select(ref)
    return h


def status_of(h: ManagerHarness, ref: RecordRef) -> str:
    row = h.presenter.current.items.row(ref)
    assert row is not None
    return row.status


def test_vocabulary_rows_show_custom_source_and_correction_only_mode(tmp_path: Path) -> None:
    h = harness(tmp_path)
    assert status_of(h, WORD) == "Custom"
    assert status_of(h, RecordRef("vocabulary", "user", "v_other")) == "Custom (correction only)"


def test_user_literals_and_punctuation_rows_show_custom_source(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.service.store.save_user_replacement(UserReplacementEntry("ur_a", ("one two",), "A"))
    h.service.punctuation.save(
        SpokenPunctuationEntry("arrow", ("right arrow",), "->", "policy", "policy")
    )
    h.presenter.refresh()
    h.run()
    h.presenter.select_tab("replacements")
    assert status_of(h, RecordRef("replacements", "user", "ur_a")) == "Custom"
    h.presenter.select_tab("punctuation")
    assert status_of(h, RecordRef("punctuation", "user", "arrow")) == "Custom"


def action_ids(h: ManagerHarness) -> list[str]:
    return [value.id for value in h.presenter.editor().actions]


def act(h: ManagerHarness, action: str) -> None:
    h.presenter.run_action(action)
    h.run()


BUILTINS = pytest.mark.parametrize(
    ("ref", "change"), [(ETC, ("written", "and so on")), (COMMA, ("spoken", ("come mark",)))]
)


@BUILTINS
def test_a_built_in_entry_is_customized_by_editing_it_and_can_be_restored(
    tmp_path: Path, ref: RecordRef, change: tuple[str, object]
) -> None:
    h = opened(tmp_path, ref)
    original = h.fields
    assert status_of(h, ref) == "Built-in"
    # Nothing to restore yet, and a built-in entry is disabled, never deleted.
    assert action_ids(h) == ["disable"]
    h.presenter.edit(*change)
    h.presenter.save()
    h.run()
    # The same row, not a second entry beside it.
    assert h.presenter.current.items.selection == ref
    assert h.fields[change[0]] == change[1]
    assert h.service.store.snapshot().replacements == ()
    assert status_of(h, ref) == "Built-in (customized)"
    assert action_ids(h) == ["disable", "restore"]
    assert "Built-in default:" in "\n".join(h.presenter.editor().notes)
    act(h, "restore")
    assert h.fields == original
    assert status_of(h, ref) == "Built-in"
    assert action_ids(h) == ["disable"]


@BUILTINS
def test_a_built_in_entry_keeps_its_customization_while_disabled(
    tmp_path: Path, ref: RecordRef, change: tuple[str, object]
) -> None:
    h = opened(tmp_path, ref)
    h.presenter.edit(*change)
    h.presenter.save()
    h.run()
    act(h, "disable")
    assert status_of(h, ref) == "Built-in (disabled)"
    assert action_ids(h) == ["enable", "restore"]
    assert "Disabled" in "\n".join(h.presenter.editor().notes)
    # Disabled is not read-only: it can be edited before it is enabled again.
    h.presenter.edit(*change)
    draft = h.presenter.current.draft
    assert draft is not None and not draft.read_only
    act(h, "enable")
    assert status_of(h, ref) == "Built-in (customized)"
    assert h.fields[change[0]] == change[1]
    act(h, "disable")
    act(h, "restore")
    assert status_of(h, ref) == "Built-in"


@BUILTINS
def test_editing_a_built_in_entry_back_to_its_default_is_not_a_customization(
    tmp_path: Path, ref: RecordRef, change: tuple[str, object]
) -> None:
    h = opened(tmp_path, ref)
    original = h.fields[change[0]]
    for value in (change[1], original):
        h.presenter.edit(change[0], value)
        h.presenter.save()
        h.run()
    assert status_of(h, ref) == "Built-in"
    assert action_ids(h) == ["disable"]


@pytest.mark.parametrize("ref", [ETC, COMMA])
def test_unsaved_edits_are_asked_about_before_an_entry_is_disabled(
    tmp_path: Path, ref: RecordRef
) -> None:
    h = opened(tmp_path, ref)
    h.presenter.edit("join_left", "join" if ref is ETC else "preserve")
    h.presenter.run_action("disable")
    assert h.presenter.state.guard
    assert h.pending.empty()
    h.presenter.resolve_guard("save")
    h.run()
    assert status_of(h, ref) == "Built-in (disabled)"
    assert h.fields["join_left"] != "policy"


@pytest.mark.parametrize("ref", [ETC, COMMA])
def test_the_filters_find_built_in_entries_by_what_was_done_to_them(
    tmp_path: Path, ref: RecordRef,
) -> None:
    h = opened(tmp_path, ref)
    act(h, "disable")
    filters = {"customized": 0, "disabled": 1, "user": 0}
    if ref == ETC:
        filters["builtin"] = len(config_at(tmp_path).replacement_catalog.entries)
    for tag, count in filters.items():
        assert any(value == tag for value, _label in h.presenter.tab.filters)
        h.presenter.set_filter(tag)
        assert sum(len(group.rows) for group in h.presenter.current.items.groups()) == count


def test_no_label_calls_a_built_in_entry_shipped(tmp_path: Path) -> None:
    h = harness(tmp_path)
    shown: list[str] = []
    for ref in (ETC, COMMA):
        h.presenter.select_tab(cast(Any, ref.catalog))
        shown += [label for _tag, label in h.presenter.tab.filters]
        for state in ("", "disable", "enable"):
            h.presenter.select(ref)
            if state:
                act(h, state)
            view = h.presenter.editor()
            shown += [view.title, view.subtitle, *view.notes, status_of(h, ref)]
            shown += [text for value in view.actions for text in (value.label, value.confirm)]
    assert not any("shipped" in value.casefold() for value in shown)


def test_my_own_literal_overrides_a_built_in_form_and_both_rows_say_so(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.presenter.select_tab("replacements")
    h.presenter.add()
    h.presenter.edit("forms", ("et cetera",))
    h.presenter.edit("written", "and so on")
    # Shown while typing, before anything is saved.
    notes = "\n".join(h.presenter.editor().notes)
    assert "Overrides 'et cetera' of the built-in 'etc.'" in notes
    assert "keeps: 'etcetera'" in notes
    h.presenter.save()
    h.run()
    mine = h.presenter.current.items.selection
    assert mine is not None and mine.layer == "user"
    assert status_of(h, mine) == "Custom (overrides built-in)"
    assert status_of(h, ETC) == "Built-in (1 of 2 overridden)"
    h.presenter.select(ETC)
    notes = "\n".join(h.presenter.editor().notes)
    assert "'et cetera' is overridden by my literal 'and so on'" in notes
    assert "Still active: 'etcetera'" in notes
    h.presenter.select(mine)
    delete = next(a for a in h.presenter.editor().actions if a.id == "delete")
    assert "et cetera" in delete.confirm
    act(h, "delete")
    assert status_of(h, ETC) == "Built-in"


def test_a_form_removed_from_a_built_in_literal_is_free_for_my_own(tmp_path: Path) -> None:
    h = opened(tmp_path, ETC)
    h.presenter.edit("forms", ("etcetera",))
    h.presenter.save()
    h.run()
    h.presenter.add()
    h.presenter.edit("forms", ("et cetera",))
    assert h.presenter.editor().notes == ()


def test_a_customized_form_another_built_in_literal_owns_is_refused(tmp_path: Path) -> None:
    h = opened(tmp_path, ETC)
    h.presenter.edit("forms", ("et cetera", "three d"))
    h.presenter.save()
    h.run()
    draft = h.presenter.current.draft
    assert draft is not None
    assert "ambiguous" in draft.error and "built-in" in draft.error
    assert draft.error_fields == ("forms",)
    assert h.service.store.snapshot().builtin_changes.is_empty


@pytest.mark.parametrize(
    ("tab", "noun"),
    [("vocabulary", "word"), ("replacements", "literal"), ("punctuation", "punctuation")],
)
def test_the_editors_own_save_names_what_it_saves(tmp_path: Path, tab: str, noun: str) -> None:
    h = harness(tmp_path)
    h.presenter.select_tab(cast(Any, tab))
    h.presenter.add()
    draft = h.presenter.current.draft
    assert draft is not None
    assert h.presenter.tab.save_label(draft) == f"Save new {noun}"
    assert h.presenter.can_save
    ref = {"vocabulary": WORD, "replacements": ETC, "punctuation": COMMA}[tab]
    h.presenter.cancel()
    h.presenter.select(ref)
    draft = h.presenter.current.draft
    assert draft is not None
    assert h.presenter.tab.save_label(draft) == "Save changes"
    # An unchanged record has nothing to save.
    assert not h.presenter.can_save


@pytest.mark.parametrize("tab", ["vocabulary", "replacements", "punctuation"])
def test_an_unsaved_entry_cannot_be_duplicated_or_deleted(tmp_path: Path, tab: str) -> None:
    h = harness(tmp_path)
    h.presenter.select_tab(cast(Any, tab))
    h.presenter.add()
    assert {a.id: a.enabled for a in h.presenter.editor().actions} == {
        "duplicate": False, "delete": False,
    }


def test_a_conflicting_form_is_named_and_the_draft_kept(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.service.store.save_user_replacement(
        UserReplacementEntry("ur_a", ("one two",), "A"), category="programming"
    )
    h.presenter.select_tab("replacements")
    h.presenter.add()
    h.presenter.edit("forms", ("ONE TWO",))
    h.presenter.edit("written", "B")
    h.presenter.save()
    h.run()
    draft = h.presenter.current.draft
    assert draft is not None
    assert "forms" in draft.error_fields
    assert draft.fields["forms"] == ("ONE TWO",)


# -- punctuation and apply ----------------------------------------------------------------------------


def test_space_and_new_line_are_shown_by_name_and_saved_exactly(tmp_path: Path) -> None:
    for exact, shown in ((" ", "Space"), ("\n", "New line"), ("!", "!")):
        assert output_label(exact) == shown
    h = harness(tmp_path)
    h.presenter.select_tab("punctuation")
    h.presenter.select(RecordRef("punctuation", "base", "new_line"))
    # The draft holds the exact characters; only labels name them.
    assert h.fields["output"] == "\n"
    assert "Enter key" in "\n".join(h.presenter.editor().notes)
    h.presenter.edit("spoken", ("new line",))
    h.presenter.save()
    h.run()
    override = h.service.punctuation.authoring().record("new_line")
    assert override is not None and override.entry.output == "\n"


def test_period_and_dot_explain_their_difference(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.presenter.select_tab("punctuation")
    for entry_id in ("period", "dot"):
        h.presenter.select(RecordRef("punctuation", "base", entry_id))
        assert "Dot joins to both sides" in "\n".join(h.presenter.editor().notes)


@pytest.mark.parametrize(
    ("change", "fields"),
    [
        (("spoken", ()), ("spoken",)),
        (("spoken", ("comma", "Comma")), ("spoken",)),
        (("spoken", ("period",)), ("spoken",)),
        (("output", "too long"), ("output",)),
    ],
)
def test_a_punctuation_error_marks_only_the_field_it_is_about(
    tmp_path: Path, change: tuple[str, object], fields: tuple[str, ...]
) -> None:
    h = opened(tmp_path, COMMA)
    h.presenter.edit(*change)
    h.presenter.save()
    h.run()
    draft = h.presenter.current.draft
    assert draft is not None and draft.error_fields == fields
    # The words of the field, not of the code behind it.
    assert "pattern" not in draft.error and "phrase" not in draft.error


def test_a_semantic_punctuation_save_asks_to_be_applied(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.presenter.select_tab("punctuation")
    h.presenter.select(RecordRef("punctuation", "base", "comma"))
    h.presenter.edit("spoken", ("comma", "come mark"))
    h.presenter.save()
    h.run()
    assert h.presenter.state.status == "Saved — apply changes"
    assert h.presenter.state.apply == "unapplied"
    # Saving alone asked the runtime for nothing.
    assert h.apply_requests == 0

    h.presenter.apply()
    assert h.presenter.state.apply == "applying"
    data = h.presenter.data
    assert data is not None
    h.active_digest = data.saved_punctuation_digest
    h.presenter.applied()
    h.run()
    assert h.presenter.state.apply == "none"


def test_a_category_only_punctuation_edit_never_asks_to_be_applied(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.presenter.select_tab("punctuation")
    h.presenter.create_category("Mine")
    h.run()
    h.presenter.select(RecordRef("punctuation", "base", "comma"))
    h.presenter.edit("category", "mine")
    h.presenter.save()
    h.run()
    record = h.service.punctuation.authoring().record("comma")
    assert record is not None and record.category == "mine"
    assert h.presenter.state.apply == "none"
    assert h.presenter.state.status == "Saved."


def test_a_failed_apply_leaves_the_saved_change_marked_unapplied(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.service.punctuation.save(
        SpokenPunctuationEntry("arrow", ("right arrow",), "->", "policy", "policy")
    )
    h.presenter.refresh()
    h.run()
    h.presenter.apply()
    h.presenter.applied("ConfigBootstrapError: broken pack")
    h.run()
    assert h.presenter.state.apply == "error"
    assert "broken pack" in h.presenter.state.apply_error
    assert h.service.punctuation.authoring().record("arrow") is not None
    # It can be tried again, and a refusal is reported too.
    h.apply_accepted = False
    h.presenter.apply()
    assert h.presenter.state.apply == "error"
    assert h.apply_requests == 2


def test_nothing_is_unapplied_before_a_runtime_exists(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.active_digest = None
    h.service.punctuation.suppress("comma")
    h.presenter.refresh()
    h.run()
    assert h.presenter.state.apply == "none"


# -- learned corrections ------------------------------------------------------------------------------


def learned(tmp_path: Path) -> tuple[ManagerHarness, str]:
    h = harness(tmp_path)
    key = learn(h.service, homophone("write", "right", near=("note",)))
    h.presenter.published()
    h.run()
    h.presenter.select_tab("corrections")
    h.presenter.select(RecordRef("corrections", "learned", key))
    return h, key


def test_counts_and_context_are_shown_but_are_not_draft_fields(tmp_path: Path) -> None:
    h, key = learned(tmp_path)
    assert set(h.fields) == {"boost", "disabled"}
    view = h.presenter.editor()
    assert view.subtitle == "Homophones" and key not in view.subtitle
    assert view.history is not None
    assert dict(view.history.dialog_counts)["Selected"] == 1
    assert view.history.context[0][:4] == ("note", "near", "1", "0")


def test_history_separates_automatic_applications_and_ranks_signed_strength(
    tmp_path: Path,
) -> None:
    h, key = learned(tmp_path)
    entry = h.service.store.correction(key)
    data, draft = h.presenter.data, h.presenter.current.draft
    assert entry is not None and data is not None and draft is not None
    entry = replace(
        entry,
        counts=CorrectionCounts(offered=10, selected=4, rejected=4, dismissed=2,
                                reverted=1, auto_applied=3),
        near={"negative": (0, 4), "positive": (3, 0), "weak": (1, 0), "neutral": (2, 2)},
        sentence={}, far={},
    )
    data = replace(
        data, corrections=(entry,),
        scoring=replace(data.scoring, context_min_support=3, context_top_words=2),
    )
    history = h.presenter.tab.history(data, draft)
    assert history is not None
    assert dict(history.dialog_counts) == {
        "Offered": 10, "Selected": 4, "Rejected": 4, "Dismissed": 2,
        "Reverted": 1,
    }
    assert history.applied_automatically == 3
    assert [row[0] for row in history.context] == ["positive", "weak", "neutral", "negative"]
    assert [float(row[4]) for row in history.context] == sorted(
        (float(row[4]) for row in history.context), reverse=True
    )
    statuses = {row[0]: row[5] for row in history.context}
    assert statuses == {
        "positive": "Yes — enough data", "weak": "No — needs 3 events",
        "neutral": "No — neutral strength", "negative": "Yes — enough data",
    }
    assert "at least 3 combined selected and rejected" in history.context_help
    assert "2 supporting and 2 opposing" in history.context_help
    for setting, reason in (
        ("context_weight_near", "No — bucket disabled"),
        ("context_clip", "No — context disabled"),
    ):
        inactive = h.presenter.tab.history(
            replace(data, scoring=replace(data.scoring, **{setting: 0})), draft
        )
        assert inactive is not None
        assert next(row[5] for row in inactive.context if row[0] == "positive") == reason


def test_learned_rows_show_source_and_disabled_state(tmp_path: Path) -> None:
    h, key = learned(tmp_path)
    ref = RecordRef("corrections", "learned", key)
    assert status_of(h, ref) == "Learned"
    h.presenter.edit("disabled", True)
    h.presenter.save()
    h.run()
    assert status_of(h, ref) == "Learned (disabled)"


def test_live_learning_updates_the_counts_under_an_open_draft(tmp_path: Path) -> None:
    h, key = learned(tmp_path)
    h.presenter.edit("boost", 1.0)
    learn(h.service, homophone("write", "right"))
    h.presenter.published()
    h.run()
    assert h.fields["boost"] == 1.0
    history = h.presenter.editor().history
    assert history is not None and dict(history.dialog_counts)["Selected"] == 2
    h.presenter.save()
    h.run()
    correction = h.service.store.correction(key)
    assert (correction.override_boost, correction.counts.selected) == (1.0, 2)


def test_promotion_reviews_a_draft_then_saves_then_disables(tmp_path: Path) -> None:
    h, key = learned(tmp_path)
    h.presenter.run_action("promote")
    h.run()
    assert h.presenter.state.active == "replacements"
    assert h.fields["forms"] == ("write",)
    assert h.service.store.snapshot().replacements == ()
    assert not h.service.store.correction(key).override_disabled
    h.presenter.edit("written", "Right")
    h.presenter.save()
    h.run()
    assert [v.written for v in h.service.store.snapshot().replacements] == ["Right"]
    assert h.service.store.correction(key).override_disabled
    assert h.presenter.state.status.startswith("Promoted")


def test_cancelling_a_promotion_changes_neither_store(tmp_path: Path) -> None:
    h, key = learned(tmp_path)
    h.presenter.run_action("promote")
    h.run()
    h.presenter.cancel()
    assert h.service.store.snapshot().replacements == ()
    assert not h.service.store.correction(key).override_disabled
    # A later, unrelated new entry is not mistaken for the cancelled promotion.
    h.presenter.add()
    h.presenter.edit("forms", ("a b",))
    h.presenter.edit("written", "AB")
    h.presenter.save()
    h.run()
    assert not h.service.store.correction(key).override_disabled


def test_a_partly_failed_promotion_stays_visible_and_retries_only_the_disable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h, key = learned(tmp_path)
    h.presenter.run_action("promote")
    h.run()
    with monkeypatch.context() as patch:
        patch.setattr(
            h.service.store, "set_correction_disabled",
            lambda *_a: (_ for _ in ()).throw(RuntimeError("store is invalid")),
        )
        # Even when the save was the answer to leaving, the warning is not lost.
        h.presenter.select_tab("vocabulary")
        h.presenter.resolve_guard("save")
        h.run()
    assert h.presenter.state.active == "replacements"
    assert "NOT disabled" in h.presenter.state.warning
    h.presenter.retry_disable()
    h.run()
    assert h.service.store.correction(key).override_disabled
    assert len(h.service.store.snapshot().replacements) == 1


def test_sounds_like_opens_the_chosen_word_for_review(tmp_path: Path) -> None:
    h, key = learned(tmp_path)
    h.presenter.run_action("sounds_like")
    # An unlinked correction needs the user to choose the word.
    assert h.presenter.state.choosing_word == key
    assert h.presenter.word_choices("wor") == (("v_word", "Word"),)
    h.presenter.add_sounds_like(key, "v_word")
    h.run()
    assert h.presenter.state.active == "vocabulary"
    assert h.presenter.dirty
    assert h.fields["pronunciations"][-1] == Pronunciation(
        "sounds_like", "write", tuple("write"), "letters:1"
    )
    stored = h.service.store.snapshot().vocabulary_entry("v_word")
    assert stored is not None and len(stored.pronunciations) == 1
    h.presenter.save()
    h.run()
    stored = h.service.store.snapshot().vocabulary_entry("v_word")
    assert stored is not None and stored.spellings == ("Word", "write")
    assert not h.service.store.correction(key).override_disabled


def test_a_linked_correction_goes_straight_to_its_own_word(tmp_path: Path) -> None:
    h = harness(tmp_path)
    key = learn(h.service, linked("wurd", "v_word", "Word"))
    h.presenter.published()
    h.run()
    h.presenter.select_tab("corrections")
    h.presenter.select(RecordRef("corrections", "learned", key))
    h.presenter.run_action("sounds_like")
    h.run()
    assert not h.presenter.state.choosing_word
    assert h.presenter.current.items.selection == WORD


def test_an_unsaved_control_is_guarded_before_a_correction_action(tmp_path: Path) -> None:
    h, _key = learned(tmp_path)
    h.presenter.edit("boost", 1.0)
    for action in ("promote", "sounds_like"):
        h.presenter.run_action(action)
        assert h.presenter.state.guard
        h.presenter.resolve_guard("stay")
        assert h.presenter.state.active == "corrections"


def test_reset_history_explains_itself_and_deletes_one_correction(tmp_path: Path) -> None:
    h, key = learned(tmp_path)
    action = next(a for a in h.presenter.editor().actions if a.id == "reset_history")
    assert "learned again" in action.confirm and "Disabled" in action.confirm
    other = learn(h.service, homophone("their", "there"))
    h.presenter.run_action("reset_history")
    h.run()
    assert [value.key for value in h.service.store.corrections()] == [other]
    assert key not in {row.ref.id for g in h.presenter.current.items.groups() for row in g.rows}


def test_derived_groups_offer_no_category_editing(tmp_path: Path) -> None:
    h, _key = learned(tmp_path)
    assert labels(h) == {"Homophones": ["write → right"]}
    h.presenter.create_category("Mine")
    assert h.pending.empty()
    assert not any(value.editable for value in h.presenter.current.items.categories)


# -- categories -------------------------------------------------------------------------------------


def test_create_rename_move_and_delete_a_category(tmp_path: Path) -> None:
    h = harness(tmp_path)
    h.presenter.create_category("Brand names")
    h.run()
    assert h.presenter.current.items.selected_category == "brand_names"
    h.presenter.move_entry(WORD, "brand_names")
    h.run()
    h.presenter.rename_category("brand_names", "Brands")
    h.run()
    assert labels(h)["Brands"] == ["Word"]
    h.presenter.delete_category("brand_names")
    h.run()
    assert "still has 1 entries" in h.presenter.state.status
    h.presenter.delete_category("brand_names", "general")
    h.run()
    assert labels(h) == {"General": ["Other", "Word"], "Names": []}


@pytest.mark.parametrize("ref", [ETC, COMMA])
def test_moving_a_built_in_entry_changes_only_where_it_is_listed(
    tmp_path: Path, ref: RecordRef
) -> None:
    h = opened(tmp_path, ref)
    before = h.service.store.snapshot().generation
    digest = h.service.punctuation.authoring().effective
    home = h.fields["category"]
    h.presenter.move_entry(ref, "general")
    h.run()
    row = h.presenter.current.items.row(ref)
    assert row is not None and row.category == "general"
    assert row.status == "Built-in (customized)"
    # Nothing that decides a match moved.
    assert h.service.store.snapshot().generation == before
    effective = h.service.punctuation.authoring().effective
    assert digest is not None and effective is not None
    assert effective.identity == digest.identity
    assert h.presenter.state.apply == "none"
    h.presenter.move_entry(ref, home)
    h.run()
    assert status_of(h, ref) == "Built-in"


def test_deleting_a_category_moves_the_built_in_entries_in_it(tmp_path: Path) -> None:
    h = opened(tmp_path, ETC)
    h.presenter.create_category("Mine")
    h.run()
    h.presenter.move_entry(ETC, "mine")
    h.run()
    assert h.presenter.category_size("mine") == 1
    h.presenter.delete_category("mine", "programming")
    h.run()
    row = h.presenter.current.items.row(ETC)
    assert row is not None and row.category == "programming"


def test_learned_rows_cannot_be_moved(tmp_path: Path) -> None:
    h, key = learned(tmp_path)
    h.presenter.move_entry(RecordRef("corrections", "learned", key), "general")
    assert h.pending.empty()
    assert "cannot be changed" in h.presenter.state.status


def test_a_store_that_failed_to_load_is_shown_with_its_path(tmp_path: Path) -> None:
    service = service_at(tmp_path)
    service.store.vocabulary_path.parent.mkdir(parents=True, exist_ok=True)
    service.store.vocabulary_path.write_text("{not json", encoding="utf-8")
    service.store.reload()
    h = ManagerHarness(service)
    assert "could not be loaded" in h.presenter.problem()
    (problem,) = h.presenter.problems()
    assert problem.path == str(service.store.vocabulary_path)
    h.presenter.select_tab("punctuation")
    assert h.presenter.problem() == ""


# -- ownership ----------------------------------------------------------------------------------------


def options(tmp_path: Path) -> EnvironmentOptions:
    config_at(tmp_path)
    path = tmp_path / "config.toml"
    path.write_text(
        f'[lexicon]\ndata_dir = "{(tmp_path / "lexicon").as_posix()}"\n'
        f'[transcription]\npunctuation_user_dir = "{(tmp_path / "t").as_posix()}"\n',
        encoding="utf-8",
    )
    return EnvironmentOptions(config_path=path)


def environment(store: LexiconStore, tmp_path: Path) -> RuntimeEnvironment:
    return cast(
        RuntimeEnvironment,
        SimpleNamespace(config=config_at(tmp_path), lexicon_store=store),
    )


def test_the_manager_borrows_the_environments_own_store(tmp_path: Path) -> None:
    store = LexiconStore.from_app_config(config_at(tmp_path))
    host = AuthoringHost(options(tmp_path), lambda: environment_, published=lambda _r: None)
    environment_ = environment(store, tmp_path)
    with host.service() as service:
        assert service.store is store
    host.close()
    # A borrowed store is the environment's to close, never the host's.
    assert not store.closed


def test_before_a_runtime_exists_the_host_owns_an_authoring_only_store(tmp_path: Path) -> None:
    host = AuthoringHost(options(tmp_path), lambda: None)
    with host.service() as service:
        own = service.store
        own.save_vocabulary_entry(VocabularyEntry("v_a", "Alpha"))
    with host.service() as again:
        assert again.store is own
    host.begin_handoff()
    # Closed before the runtime opens the same files: never two writers.
    assert own.closed
    with pytest.raises(AuthoringUnavailableError, match="loading"), host.service():
        pass
    runtime = LexiconStore.from_app_config(config_at(tmp_path))
    assert runtime.snapshot().vocabulary_entry("v_a") is not None
    host.end_handoff()


def test_a_failed_bootstrap_returns_to_authoring_only(tmp_path: Path) -> None:
    host = AuthoringHost(options(tmp_path), lambda: None)
    host.begin_handoff()
    host.end_handoff()
    with host.service() as service:
        assert not service.store.closed


def test_a_broken_punctuation_document_can_still_be_opened_and_repaired(tmp_path: Path) -> None:
    broken = tmp_path / "t" / "punctuation.json"
    broken.parent.mkdir()
    broken.write_text("{", encoding="utf-8")
    host = AuthoringHost(options(tmp_path), lambda: None)
    with host.service() as service:
        assert str(broken) in service.punctuation.authoring().error


def test_a_handoff_waits_for_the_edit_in_flight(tmp_path: Path) -> None:
    host = AuthoringHost(options(tmp_path), lambda: None)
    inside, release, handed = threading.Event(), threading.Event(), threading.Event()
    stores: list[LexiconStore] = []

    def edit() -> None:
        with host.service() as service:
            stores.append(service.store)
            inside.set()
            release.wait(5)
            assert not service.store.closed

    def hand_off() -> None:
        host.begin_handoff()
        handed.set()

    editor = threading.Thread(target=edit)
    editor.start()
    assert inside.wait(5)
    runtime = threading.Thread(target=hand_off)
    runtime.start()
    assert not handed.wait(0.1)
    release.set()
    editor.join(5)
    runtime.join(5)
    assert handed.is_set()
    assert stores[0].closed


def test_operations_run_in_order_off_the_calling_thread_and_report_failures(
    tmp_path: Path,
) -> None:
    results: list[AuthoringResult] = []
    done = threading.Event()

    def post(result: AuthoringResult) -> None:
        results.append(result)
        if len(results) == 3:
            done.set()

    worker = AuthoringWorker(AuthoringHost(options(tmp_path), lambda: None), post)
    caller = threading.get_ident()

    def fail(_service: AuthoringService) -> object:
        raise ValueError("invalid")

    ids = [
        worker.submit(lambda _service: threading.get_ident()),
        worker.submit(fail),
        worker.submit(lambda _service: "last"),
    ]
    assert done.wait(10)
    assert [value.operation_id for value in results] == ids
    assert results[0].value != caller
    assert str(results[1].error) == "invalid"
    assert results[2].value == "last"
    worker.close()
    assert worker.submit(lambda _service: None) is None


def test_publications_are_reported_without_calling_back_into_the_store(tmp_path: Path) -> None:
    seen: list[int] = []
    store = LexiconStore.from_app_config(config_at(tmp_path))
    host = AuthoringHost(
        options(tmp_path), lambda: environment(store, tmp_path), published=seen.append
    )
    with host.service():
        pass
    store.save_vocabulary_entry(VocabularyEntry("v_a", "Alpha"))
    assert len(seen) == 1
    host.close()
    store.save_vocabulary_entry(VocabularyEntry("v_b", "Beta"))
    assert len(seen) == 1


# -- preferences and window -----------------------------------------------------------------------------


def test_window_geometry_round_trips_and_junk_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "preferences.json"
    save_gui_preferences(GuiPreferences(vocabulary_manager_geometry="900x700+10-20"), path)
    assert load_gui_preferences(path).vocabulary_manager_geometry == "900x700+10-20"
    with pytest.raises(ValueError, match="geometry"):
        GuiPreferences(vocabulary_manager_geometry="wide; exit")


def test_the_window_shows_every_tab_and_closes_through_the_presenter(tmp_path: Path) -> None:
    import customtkinter as ctk

    from voice_muffin.gui.manager.window import ManagerWindow

    try:
        root = ctk.CTk()
    except TclError as exc:
        pytest.skip(f"no display: {exc}")
    root.withdraw()
    service = service_at(tmp_path)
    service.store.save_vocabulary_entry(VocabularyEntry("v_word", "Word"))
    key = learn(service, homophone("write", "right", near=("note",)))
    pending: list[tuple[int, Any]] = []
    windows: list[ManagerWindow] = []

    def submit(action: Any) -> int:
        pending.append((len(pending) + 1 + submit_base[0], action))
        submit_base[0] += 1
        return pending[-1][0]

    submit_base = [0]
    presenter = ManagerPresenter(
        submit, changed=lambda: [window.schedule_render() for window in windows] and None
    )
    closed: list[str] = []
    try:
        window = ManagerWindow(root, presenter, on_closed=closed.append)
        windows.append(window)

        def settle() -> None:
            for _ in range(20):
                while pending:
                    operation_id, action = pending.pop(0)
                    presenter.on_result(AuthoringResult(operation_id, action(service)))
                root.update()

        settle()
        for tab, ref in (
            ("vocabulary", RecordRef("vocabulary", "user", "v_word")),
            ("replacements", RecordRef("replacements", "shipped", "three_d")),
            ("punctuation", RecordRef("punctuation", "base", "new_line")),
            ("corrections", RecordRef("corrections", "learned", key)),
        ):
            presenter.select_tab(cast(Any, tab))
            presenter.select(ref)
            settle()
            assert presenter.current.draft is not None
            # Rendering values into widgets must never count as a user edit.
            assert not presenter.dirty
        presenter.request_close()
        settle()
        assert len(closed) == 1
    finally:
        root.destroy()


def test_a_long_list_scrolls_and_keeps_the_edited_row_in_view() -> None:
    import customtkinter as ctk

    from voice_muffin.gui.manager.widgets import TextListEditor

    try:
        root = ctk.CTk()
    except TclError as exc:
        pytest.skip(f"no display: {exc}")
    try:
        changes: list[tuple[str, ...]] = []
        editor = TextListEditor(root, noun="A form", on_change=changes.append)
        editor.pack(fill="both", expand=True)
        outer: list[object] = []
        root.bind_all("<MouseWheel>", outer.append)
        root.geometry("500x500+10+10")
        native = editor._list

        def show(values: tuple[str, ...]) -> None:
            editor.render(values, True)
            root.update()

        def wheel() -> None:
            native.event_generate("<MouseWheel>", delta=-120)
            root.update()

        short = ("only one",)
        show(short)
        wheel()
        # Nothing to scroll here, so the editor around the list gets the wheel.
        assert len(outer) == 1
        long = tuple(f"form {index}" for index in range(60))
        show(long)
        assert native.yview()[0] == 0.0 and native.yview()[1] < 1.0
        assert editor._bar.get() == native.yview()
        wheel()
        assert native.yview()[0] > 0.0
        assert len(outer) == 1
        # An added form is at the end; it must not appear out of sight.
        editor._set_text("the new one")
        editor._add()
        show(changes[-1])
        assert native.bbox(60) is not None
        # Another record's list starts at its top.
        show(tuple(f"other {index}" for index in range(60)))
        assert native.yview()[0] == 0.0
    finally:
        root.destroy()


def test_the_output_choice_keeps_typed_text_and_never_edits_by_itself(tmp_path: Path) -> None:
    import customtkinter as ctk

    from voice_muffin.gui.manager.window import _FieldForm

    h = opened(tmp_path, COMMA)
    try:
        root = ctk.CTk()
    except TclError as exc:
        pytest.skip(f"no display: {exc}")
    try:
        form = _FieldForm(root, h.presenter)
        form.add_output("output", "Output")
        form.pack()
        holder = next(w for w in form.winfo_children() if not isinstance(w, ctk.CTkLabel))
        widgets = holder.winfo_children()
        text, space, line = (w for w in widgets if isinstance(w, ctk.CTkRadioButton))
        entry = next(w for w in widgets if isinstance(w, ctk.CTkEntry))

        def show() -> None:
            form.show(h.presenter.editor(), True)
            root.update()

        def state() -> tuple[str, str, str]:
            return h.fields["output"], text._variable.get(), entry.cget("state")

        show()
        assert state() == (",", "text", "normal")
        assert not h.presenter.dirty
        space.invoke()
        show()
        assert state() == (" ", "space", "disabled")
        line.invoke()
        show()
        assert state() == ("\n", "line", "disabled")
        # What was typed comes back, and the record is unchanged again.
        text.invoke()
        show()
        assert state() == (",", "text", "normal")
        assert not h.presenter.dirty
        # A space typed in the box is text being typed, not a jump to Space.
        entry.delete(0, "end")
        entry.insert(0, " ")
        show()
        assert state() == (" ", "text", "normal")
        h.presenter.cancel()
        show()
        assert state() == (",", "text", "normal")
        # Another record starts from its own value, without another's typed text.
        h.presenter.select(RecordRef("punctuation", "base", "new_line"))
        show()
        assert state() == ("\n", "line", "disabled")
        assert not h.presenter.dirty
        text.invoke()
        show()
        assert state() == ("", "text", "normal")
        # Even when both records have the same choice, the typed text is not shared.
        h.presenter.cancel()
        h.presenter.select(COMMA)
        show()
        space.invoke()
        h.presenter.cancel()
        space.invoke()
        show()
        h.presenter.resolve_guard("discard")
        h.presenter.cancel()
        h.presenter.select(RecordRef("punctuation", "base", "space"))
        show()
        text.invoke()
        show()
        assert state() == ("", "text", "normal")
    finally:
        root.destroy()


def modal_window(root: Any, tmp_path: Path, **kwargs: Any) -> tuple[Any, ManagerPresenter, Any]:
    """A real manager window over a real root, and a function that runs its worker."""

    from voice_muffin.gui.manager.window import ManagerWindow

    service = kwargs.pop("service", None) or service_at(tmp_path)
    pending: list[tuple[int, Any]] = []
    windows: list[Any] = []
    count = [0]

    def submit(action: Any) -> int:
        count[0] += 1
        pending.append((count[0], action))
        return count[0]

    presenter = ManagerPresenter(
        submit, changed=lambda: [value.schedule_render() for value in windows] and None
    )
    window = ManagerWindow(root, presenter, **kwargs)
    windows.append(window)

    def settle() -> None:
        for _ in range(20):
            while pending:
                operation_id, action = pending.pop(0)
                try:
                    result = AuthoringResult(operation_id, action(service))
                except Exception as exc:  # noqa: BLE001 -- as the worker reports it.
                    result = AuthoringResult(operation_id, error=exc)
                presenter.on_result(result)
            root.update()

    settle()
    return window, presenter, settle


def hidden_root() -> Any:
    """A main window nobody sees: tests must not take the screen or the focus.

    A window that has to be laid out can still be: only mapping it is avoided.
    """

    import customtkinter as ctk

    try:
        root = ctk.CTk()
    except TclError as exc:
        pytest.skip(f"no display: {exc}")
    root.geometry("300x200+10+10")
    root.withdraw()
    return root


def shown_root() -> Any:
    """Only for what needs a mapped window: modality over it, and where it is."""

    root = hidden_root()
    root.deiconify()
    root.update()
    return root


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows can disable a window")
def test_the_main_window_is_usable_before_the_modal_one_goes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = shown_root()
    try:
        window, presenter, settle = modal_window(root, tmp_path)
        at_destroy: list[bool] = []
        destroy = window.destroy

        def observed() -> None:
            at_destroy.append(bool(root.attributes("-disabled")))
            destroy()

        monkeypatch.setattr(window, "destroy", observed)
        presenter.request_close()
        settle()
        # Otherwise Windows activates another program: a disabled window cannot be.
        assert at_destroy == [False]
    finally:
        root.destroy()


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows can disable a window")
@pytest.mark.parametrize("how", ["closed", "destroyed"])
def test_the_manager_is_modal_and_always_gives_the_main_window_back(
    tmp_path: Path, how: str
) -> None:
    root = shown_root()
    try:
        window, presenter, settle = modal_window(root, tmp_path)
        assert root.attributes("-disabled")
        # A system message box owned by the main window re-enables it on closing.
        root.attributes("-disabled", False)
        window.schedule_render()
        settle()
        assert root.attributes("-disabled")
        if how == "closed":
            presenter.request_close()
        else:
            window.destroy()
        settle()
        assert not root.attributes("-disabled")
    finally:
        root.destroy()


def test_a_declined_close_keeps_the_main_window_out_of_reach(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = shown_root()
    try:
        monkeypatch.setattr(
            "voice_muffin.gui.manager.base_window.messagebox.askyesnocancel", lambda *_a, **_k: None
        )
        window, presenter, settle = modal_window(root, tmp_path)
        presenter.add()
        presenter.edit("written", "Unsaved")
        presenter.request_close()
        settle()
        assert window._modal and not presenter.state.closed
    finally:
        root.destroy()


def test_no_problem_button_when_healthy_even_after_a_scaling_change(
    tmp_path: Path, scaling: Any
) -> None:
    root = hidden_root()
    try:
        window, presenter, settle = modal_window(root, tmp_path)
        assert presenter.problems() == ()
        assert not window._problems_button.grid_info()
        scaling(1.25)
        settle()
        assert not window._problems_button.grid_info()
    finally:
        root.destroy()


def test_the_footer_only_takes_space_for_visible_status_warnings_and_actions(
    tmp_path: Path, scaling: Any,
) -> None:
    root = hidden_root()
    try:
        window, presenter, settle = modal_window(root, tmp_path)
        footer = window._status.master

        def compact() -> None:
            assert not window._warning.grid_info()
            assert not window._footer_bar.grid_info()
            # A single status line must not reserve room for another frame.
            assert footer.winfo_height() < 2 * window._status.winfo_height()

        compact()
        presenter.state.warning = "Example warning"
        window.schedule_render()
        settle()
        assert window._warning.grid_info()
        assert window._warning.cget("text") == "Example warning"
        assert footer.winfo_height() >= (
            window._status.winfo_height() + window._warning.winfo_height()
        )
        presenter.state.warning = ""
        window.schedule_render()
        settle()
        compact()
        window._nav_buttons["punctuation"].invoke()
        settle()
        assert window._footer_bar.grid_info() and window._apply.grid_info()
        window._nav_buttons["vocabulary"].invoke()
        settle()
        compact()
        scaling(1.25)
        settle()
        compact()
    finally:
        root.destroy()


def test_vocabulary_list_controls_and_pronunciation_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_muffin.gui.manager.tabs import TAB_NAMES
    from voice_muffin.lexicon.model import VOCABULARY_MAX_PRONUNCIATIONS

    root = hidden_root()
    try:
        window, presenter, settle = modal_window(root, tmp_path)
        assert tuple(window._nav_buttons) == TAB_NAMES
        assert window._tree._tree.heading("status", "text") == "Source / status"
        nav = tuple(window._nav_buttons.values())
        from voice_muffin.gui.theme import TAB_GAP

        # Tabs keep the authored gap, so each reads as its own target.
        gap = nav[0]._apply_widget_scaling(TAB_GAP)
        for previous, following in pairwise(nav):
            assert previous.winfo_x() + previous.winfo_width() + gap <= following.winfo_x()
        # The tabs follow the window's title in the header, not at its far end.
        title, tabs = window._header_title, nav[0].master
        assert tabs.grid_info()["column"] == title.grid_info()["column"] + 1
        assert "e" not in tabs.grid_info()["sticky"]
        assert title.winfo_rootx() + title.winfo_width() < nav[0].winfo_rootx()
        description = window._tab_description
        assert description.winfo_rooty() >= max(
            button.winfo_rooty() + button.winfo_height() for button in nav
        )
        assert description.winfo_rooty() + description.winfo_height() <= (
            window._tree.master.winfo_rooty()
        )

        search, dropdown, add = window._search, window._filter, window._add
        assert add.cget("text") == "Add word"
        assert add.winfo_x() >= search.winfo_x() + search.winfo_width()
        assert add.winfo_x() >= dropdown.winfo_x() + dropdown.winfo_width()
        assert add.winfo_y() == search.winfo_y()
        assert add.winfo_y() + add.winfo_height() == dropdown.winfo_y() + dropdown.winfo_height()
        commands = (window._new_category, window._rename_category,
                    window._delete_category, window._move)
        assert len({button.winfo_rooty() for button in commands}) == 1
        for button in commands:
            assert dropdown.winfo_rooty() + dropdown.winfo_height() < button.winfo_rooty()
            assert button.winfo_rooty() + button.winfo_height() < window._tree.winfo_rooty()
        for previous, following in pairwise(commands):
            assert previous.winfo_x() + previous.winfo_width() < following.winfo_x()
        # Pills keep their text off their round ends on both sides.
        for button in (*commands, *nav):
            text_width = font.Font(font=button.cget("font")).measure(button.cget("text"))
            assert button.winfo_width() - text_width >= button.winfo_height() // 2

        add.invoke()
        settle()
        assert presenter.current.draft is not None
        assert presenter.current.draft.ref is None
        table = window._editors["vocabulary"]._pronunciations
        assert table is not None
        assert not window._subtitle.grid_info()

        def count(expected: int) -> None:
            # Count the actual rows (including the automatic one), not available slots.
            assert len(table._table._rows) == expected
            assert table._heading.cget("text") == (
                f"Pronunciations: {expected} (maximum {VOCABULARY_MAX_PRONUNCIATIONS})"
                " · Double-click or F2 to edit"
            )

        count(0)
        presenter.edit("written", "Expo")
        settle()
        count(1)
        table._entry.insert(0, "ex po")
        next(button for button in table._buttons if button.cget("text") == "Add sounds like").invoke()
        settle()
        count(2)
        assert not table._entry.get()
        assert presenter.current.draft.fields["pronunciations"][1].phones
        opened: list[str] = []

        def edit_dialog(_master: Any, **options: Any) -> Any:
            opened.append(options["initial"])
            return SimpleNamespace(ask=lambda: "ex poh")

        monkeypatch.setattr("voice_muffin.gui.manager.window.TextDialog", edit_dialog)
        table._table.select(1)
        table._table._edit_selected(table._edit_row)
        settle()
        assert opened == ["ex po"]
        assert presenter.current.draft.fields["pronunciations"][1].spelling == "ex poh"
        assert {button.cget("text") for button in table._buttons} == {
            "Add sounds like", "Remove",
        }
        assert presenter.current.draft.fields["pronunciations"][1].phones
        presenter.remove_pronunciation(1)
        settle()
        count(1)
        presenter.save()
        settle()
        assert presenter.current.draft.ref is not None
        assert not window._subtitle.grid_info()
        count(1)
    finally:
        root.destroy()


def test_a_text_list_offers_add_beside_the_text_it_adds_under_the_list() -> None:
    from voice_muffin.gui.manager.widgets import TextListEditor

    root = hidden_root()
    try:
        added: list[tuple[str, ...]] = []
        editor = TextListEditor(root, noun="A form", on_change=added.append)
        editor.pack(fill="x")
        editor.render(("alpha",), True)
        add, entry, values = editor._buttons[0], editor._entry, editor._list
        assert add.cget("text") == "Add"
        # The grid, not geometry: a window nobody sees is never laid out.
        # Add leads the text box on one line under the list, not in the side column.
        line = add.master
        assert entry.master is line and line.master is editor
        assert add.grid_info()["row"] == entry.grid_info()["row"]
        assert add.grid_info()["column"] < entry.grid_info()["column"]
        assert line.grid_info()["row"] > values.grid_info()["row"]
        assert line.grid_info()["column"] == values.grid_info()["column"]
        side = [button for button in editor._buttons if button is not add]
        assert side and all(button.master is not line for button in side)
        assert all(
            button.master.grid_info()["column"] > values.grid_info()["column"] for button in side
        )
        editor._set_text("beta")
        add.invoke()
        assert added == [("alpha", "beta")]
    finally:
        root.destroy()


def test_spoken_form_row_activation_edits_instead_of_changing_the_add_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_muffin.gui.manager.widgets import TextListEditor

    root = shown_root()
    try:
        changed: list[tuple[str, ...]] = []
        editor = TextListEditor(root, noun="Add a form", on_change=changed.append)
        editor.pack()
        editor.render(("alpha", "beta"), True)
        editor._set_text("new form")
        root.update()
        opened: list[str] = []

        def edit_dialog(_master: Any, **options: Any) -> Any:
            opened.append(options["initial"])
            return SimpleNamespace(ask=lambda: "better beta")

        monkeypatch.setattr("voice_muffin.gui.manager.widgets.TextDialog", edit_dialog)
        bounds = editor._list.bbox(1)
        assert bounds is not None
        editor._edit_at(SimpleNamespace(y=bounds[1] + 1))
        assert opened == ["beta"]
        assert changed == [("alpha", "better beta")]
        assert editor._entry.get() == "new form"
        assert "Change" not in {button.cget("text") for button in editor._buttons}
        editor.render(changed[-1], True)
        editor._add()
        assert changed[-1] == ("alpha", "better beta", "new form")
        editor.render(changed[-1], False)
        editor._edit_selected()
        assert opened == ["beta"]
    finally:
        root.destroy()


def test_manager_navigation_highlights_the_active_tab_even_if_a_switch_is_declined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_muffin.gui.manager.tabs import TAB_DESCRIPTIONS, TAB_LABELS

    root = hidden_root()
    try:
        window, presenter, settle = modal_window(root, tmp_path)

        def selected() -> None:
            active = presenter.state.active
            prefix, body = window._tab_description_prefix, window._tab_description_body
            assert prefix.cget("text") == f"{TAB_LABELS[active]}:"
            assert body.cget("text") == TAB_DESCRIPTIONS[active]
            assert prefix.cget("wraplength") == body.cget("wraplength") == 0
            assert prefix.grid_info()["row"] == body.grid_info()["row"]
            for name, button in window._nav_buttons.items():
                assert button.cget("selected") is (name == active)

        selected()
        for name in ("punctuation", "corrections", "replacements"):
            window._nav_buttons[name].invoke()
            settle()
            assert presenter.state.active == name
            selected()
        presenter.add()
        presenter.edit("written", "Unsaved")
        monkeypatch.setattr(
            "voice_muffin.gui.manager.base_window.messagebox.askyesnocancel", lambda *_a, **_k: None
        )
        window._nav_buttons["vocabulary"].invoke()
        settle()
        assert presenter.state.active == "replacements"
        selected()
    finally:
        root.destroy()


def test_the_problem_button_and_list_follow_the_problems(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scaling: Any
) -> None:
    service = service_at(tmp_path)
    path = service.store.vocabulary_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{", encoding="utf-8")
    service.store.reload()
    root = hidden_root()
    try:
        opened_files: list[Path] = []
        window, presenter, settle = modal_window(
            root, tmp_path, service=service, open_file=opened_files.append
        )
        assert "1 problem - click here" in window._problems_button.cget("text")
        assert window._problems_button.grid_info()
        assert window._add.cget("state") == "disabled"
        window._open_problems()
        settle()
        dialog = window._problems_dialog
        (problem,) = presenter.problems()
        actions = {value.id: value for value in problem.actions}
        window._fix_problem(problem, actions["open_file"])
        assert opened_files == [path]
        # Declining the question changes nothing.
        answers = [False, True]
        monkeypatch.setattr(
            "voice_muffin.gui.manager.base_window.messagebox.askokcancel",
            lambda *_a, **_k: answers.pop(0),
        )
        window._fix_problem(problem, actions["start_over"])
        settle()
        assert path.read_text(encoding="utf-8") == "{"
        window._fix_problem(problem, actions["start_over"])
        settle()
        assert presenter.problems() == ()
        assert not window._problems_button.grid_info()
        scaling(1.25)
        settle()
        assert not window._problems_button.grid_info()
        assert window._add.cget("state") == "normal"
        assert dialog._problems == () and "vocabulary.json.bak" in dialog._status.cget("text")
        dialog.close()
        assert window._problems_dialog is None
    finally:
        root.destroy()


def test_all_editors_have_local_save_and_discard_actions(tmp_path: Path) -> None:
    root = hidden_root()
    try:
        service = service_at(tmp_path)
        service.store.save_vocabulary_entry(VocabularyEntry("v_word", "Word"))
        key = learn(service, homophone("write", "right"))
        window, presenter, settle = modal_window(root, tmp_path, service=service)
        footer_labels = {button.cget("text") for button in window._retry.master.winfo_children()}
        assert not {"Save", "Cancel", "Save changes", "Discard changes"} & footer_labels
        for ref, field, value in (
            (WORD, "boost", 1.0),
            (ETC, "written", "and so on"),
            (COMMA, "output", ";"),
            (RecordRef("corrections", "learned", key), "boost", 1.0),
        ):
            presenter.select_tab(ref.catalog)
            presenter.select(ref)
            settle()
            editor = window._editors[ref.catalog]
            if ref.catalog != "corrections":
                assert not window._subtitle.grid_info()
                menu, _ids = editor._form._category
                # The sole category creation action is above the list, not in the form.
                assert menu.master is editor._form
                assert window._new_category.cget("state") == "normal"
                assert window._add.grid_info() and window._category_bar.grid_info()
            else:
                # Learned corrections are never added by hand and have no categories:
                # no Add button and no category bar, but search and the filter remain.
                assert not window._add.grid_info() and not window._category_bar.grid_info()
                assert window._search.grid_info() and window._filter.grid_info()
                left = window._search.master
                assert window._search.winfo_rootx() + window._search.winfo_width() > (
                    left.winfo_rootx() + left.winfo_width() * 0.9
                )
            assert editor._save.cget("text") == "Save changes"
            assert editor._save.cget("state") == "disabled"
            assert editor._discard.cget("state") == "disabled"
            bar = editor._save.master
            assert bar is editor._discard.master
            assert bar.winfo_rootx() + bar.winfo_width() == (
                editor.winfo_rootx() + editor.winfo_width()
            )
            original = presenter.current.draft.fields[field]
            presenter.edit(field, value)
            settle()
            assert editor._save.cget("state") == "normal"
            assert editor._discard.cget("state") == "normal"
            editor._discard.invoke()
            settle()
            assert presenter.current.draft.fields[field] == original
            presenter.edit(field, value)
            settle()
            editor._save.invoke()
            settle()
            assert presenter.current.draft.fields[field] == value
            assert not presenter.dirty
    finally:
        root.destroy()


def test_learned_history_grid_updates_without_overwriting_edits(tmp_path: Path) -> None:
    root = hidden_root()
    try:
        service = service_at(tmp_path)
        key = learn(service, homophone("write", "right", near=("note",)))
        window, presenter, settle = modal_window(root, tmp_path, service=service)
        presenter.select_tab("corrections")
        presenter.select(RecordRef("corrections", "learned", key))
        settle()
        editor = window._editors["corrections"]
        panel = editor._history
        assert panel is not None

        def check(selected: int) -> None:
            history = presenter.editor().history
            assert history is not None and dict(history.dialog_counts)["Selected"] == selected
            assert window._subtitle.cget("text") == "Homophones"
            assert not window._title.grid_info()
            assert panel._heading.cget("text") == "Correction dialog outcomes: write → right"
            assert [label.cget("text") for label in panel._count_values] == [
                str(count) for _, count in history.dialog_counts
            ]
            cells = [label.master for label in panel._count_values]
            assert len({cell.winfo_rooty() for cell in cells}) == 1
            assert panel._automatic_value.cget("text") == str(history.applied_automatically)
            assert panel._automatic_value.winfo_rooty() > (
                cells[0].winfo_rooty() + cells[0].winfo_height()
            )
            assert editor._context._rows == history.context
            assert editor._context_help.cget("text") == history.context_help

        check(1)
        presenter.edit("boost", 1.0)
        learn(service, homophone("write", "right", near=("note",)))
        presenter.published()
        settle()
        check(2)
        assert presenter.current.draft.fields["boost"] == 1.0
        assert presenter.dirty
        presenter.cancel()
        presenter.select_tab("vocabulary")
        settle()
        assert window._title.grid_info()
    finally:
        root.destroy()


def test_an_opener_that_fails_is_reported_not_raised(tmp_path: Path) -> None:
    root = hidden_root()

    def denied(_path: Path) -> None:
        raise OSError("no program for it")

    try:
        window, presenter, _settle = modal_window(root, tmp_path, open_folder=denied)
        window._show_folder()
        assert "no program for it" in presenter.state.status
    finally:
        root.destroy()


def test_a_source_that_does_not_load_fills_the_window_until_it_does(tmp_path: Path) -> None:
    from voice_muffin.gui.authoring_host import AuthoringSourceError

    root = hidden_root()
    try:
        opened_paths: list[Path] = []
        window, presenter, settle = modal_window(
            root, tmp_path, open_file=opened_paths.append
        )
        failure = AuthoringSourceError(Path("config.toml"), ValueError("bad"), builtin=False)
        presenter.data = None
        presenter.refresh()
        operation = next(iter(presenter._operations))
        presenter.on_result(AuthoringResult(operation, error=failure))
        root.update()
        assert window._failure.grid_info()
        window._failure._opened()
        assert opened_paths == [Path("config.toml")]
        presenter.retry()
        settle()
        assert presenter.data is not None
        assert not window._failure.grid_info()
    finally:
        root.destroy()


def answering(monkeypatch: pytest.MonkeyPatch, search: str, *, cancel: bool = False) -> list[Any]:
    """Answer the real choice dialog as a user would, without waiting for one."""

    from voice_muffin.gui.manager.widgets import ChoiceDialog

    offered: list[Any] = []

    def ask(dialog: Any) -> str | None:
        offered.append(dialog._list.get(0, "end"))
        dialog._search.insert(0, search)
        dialog._fill()
        # Tk can crash when a toplevel is destroyed before it was ever shown, which
        # no user can do: it stays, hidden, until the whole application goes.
        dialog.destroy = dialog.withdraw
        if cancel:
            dialog.destroy()
        else:
            dialog._choose()
        # Its own again, or the application's teardown would leave it behind.
        del dialog.destroy
        return cast("str | None", dialog.result)

    monkeypatch.setattr(ChoiceDialog, "ask", ask)
    return offered


def test_the_choice_dialogs_work_through_their_buttons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = hidden_root()
    try:
        service = service_at(tmp_path)
        service.store.create_category("vocabulary", "names", "Names")
        service.store.save_vocabulary_entry(VocabularyEntry("v_word", "Word"))
        key = learn(service, homophone("write", "right"))
        window, presenter, settle = modal_window(root, tmp_path, service=service)

        def category() -> str:
            return service.store.authoring().vocabulary_layout.category_of("v_word")

        presenter.select(WORD)
        settle()
        offered = answering(monkeypatch, "nam", cancel=True)
        window._move.invoke()
        settle()
        assert offered == [("General", "Names")] and category() == "general"
        answering(monkeypatch, "nam")
        window._move.invoke()
        settle()
        assert category() == "names"
        # A category with entries in it asks where they go.
        presenter.select_category("names")
        settle()
        answering(monkeypatch, "gen")
        window._delete_category.invoke()
        settle()
        assert category() == "general"
        assert service.store.authoring().vocabulary_layout.category("names") is None
        # An unlinked correction asks which word it sounds like.
        presenter.select_tab("corrections")
        presenter.select(RecordRef("corrections", "learned", key))
        answering(monkeypatch, "wor")
        presenter.run_action("sounds_like")
        settle()
        assert presenter.state.active == "vocabulary"
        draft = presenter.current.draft
        assert draft is not None
        assert "write" in [value.spelling for value in draft.fields["pronunciations"]]
    finally:
        root.destroy()


@pytest.fixture
def scaling() -> Any:
    """Set CustomTkinter's scaling for one test, as a monitor's DPI would."""

    import customtkinter as ctk

    def apply(factor: float) -> None:
        ctk.set_widget_scaling(factor)
        ctk.set_window_scaling(factor)

    yield apply
    apply(1.0)


def test_native_lists_follow_their_window_to_another_scaling(scaling: Any) -> None:
    from tkinter import ttk

    from voice_muffin.gui.manager.widgets import CategoryTree, ChoiceDialog, Table, TextListEditor

    root = hidden_root()
    try:
        tree = CategoryTree(
            root, on_record=lambda _v: None, on_category=lambda _v: None,
            on_toggle=lambda *_v: None,
        )
        table = Table(root, (("One", 100), ("Two", 150)))
        editor = TextListEditor(root, noun="A form", on_change=lambda _v: None)
        dialog = ChoiceDialog(root, title="T", prompt="P", options=lambda _search: [("a", "A")])
        # Owned by a hidden window it would stay hidden anyway; never mapped either way.
        dialog.withdraw()
        for widget in (tree, table, editor):
            widget.pack()
        root.update()

        def font_size(widget: Any) -> int:
            return abs(int(root.tk.splitlist(widget.cget("font"))[1]))

        def sizes() -> tuple[list[int], list[int]]:
            """Everything in pixels: text and rows, then column widths."""

            root.update()
            style = ttk.Style(root)
            text = [font_size(editor._list), font_size(dialog._list)]
            for native in (tree._tree, table._tree):
                name = native.cget("style")
                text.append(abs(int(root.tk.splitlist(style.lookup(name, "font"))[1])))
                text.append(int(style.lookup(name, "rowheight")))
                heading = style.lookup(f"{name}.Heading", "font")
                text.append(abs(int(root.tk.splitlist(heading)[1])))
            return text, [int(table._tree.column("One", "width"))]

        normal, widths = sizes()
        # The user's own column width is theirs; it scales but is not reset.
        table._tree.column("One", width=widths[0] * 2)
        scaling(2.0)
        doubled, wide = sizes()
        assert all(
            abs(after - 2 * before) <= 2 for before, after in zip(normal, doubled, strict=True)
        ), (normal, doubled)
        assert abs(wide[0] - 4 * widths[0]) <= 2
        # And back, however many times the window changes monitors.
        scaling(1.0)
        assert sizes()[0] == normal
    finally:
        root.destroy()


def test_every_editor_fits_the_window_it_first_opens_in(
    tmp_path: Path, scaling: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import customtkinter as ctk

    from voice_muffin.gui.fonts import initialize_gui_fonts
    from voice_muffin.gui.manager import base_window as window_module
    from voice_muffin.gui.monitor import WorkArea

    # Small enough for a CI screen; what fits does not depend on the factor.
    scaling(0.5)
    root = hidden_root()
    try:
        # Fit the editor with the same font metrics as the application startup.
        theme = ctk.ThemeManager.theme["CTkFont"]
        monkeypatch.setitem(theme, "family", theme["family"])
        initialize_gui_fonts(root)
        factor = window_module.work_area(root).scaling
        # A monitor with room for the default: a smaller one has to scroll.
        area = WorkArea(0, 0, round(2000 * factor), round(1200 * factor), factor)
        monkeypatch.setattr(window_module, "work_area", lambda _window: area)
        service = service_at(tmp_path)
        service.store.save_vocabulary_entry(VocabularyEntry("v_word", "Word"))
        key = learn(service, homophone("write", "right", near=("note",)))
        window, presenter, settle = modal_window(root, tmp_path, service=service)
        for tab, ref in (
            ("vocabulary", RecordRef("vocabulary", "user", "v_word")),
            ("replacements", ETC),
            ("punctuation", RecordRef("punctuation", "base", "new_line")),
            ("corrections", RecordRef("corrections", "learned", key)),
        ):
            presenter.select_tab(cast(Any, tab))
            presenter.select(ref)
            settle()
            host = window._editor_host
            assert host.winfo_reqheight() <= host._parent_canvas.winfo_height(), tab
            description = window._tab_description
            assert description.winfo_rootx() >= window.winfo_rootx(), tab
            assert description.winfo_rootx() + description.winfo_width() <= (
                window.winfo_rootx() + window.winfo_width()
            ), tab
    finally:
        root.destroy()


@pytest.mark.parametrize(
    ("area", "expected"),
    [
        # Room to spare: centered, at the size asked for.
        ((0, 0, 2560, 1400, 1.0), (1080, 880, 740, 240)),
        # Logical size, physical position; a monitor left of the main one.
        ((-2560, 0, 2560, 1400, 1.5), (1080, 880, -2090, 10)),
        # Too small: as large as it can be, title bar included, and fully on it.
        ((0, 0, 1366, 728, 1.0), (1080, 688, 143, 0)),
        ((0, 0, 800, 600, 1.0), (800, 560, 0, 0)),
    ],
)
def test_a_window_is_fitted_to_the_monitor_it_opens_on(area: Any, expected: Any) -> None:
    from voice_muffin.gui.monitor import WorkArea, fitted_geometry

    width, height, x, y = expected
    assert fitted_geometry(1080, 880, WorkArea(*area)) == f"{width}x{height}+{x}+{y}"


def test_a_saved_place_is_kept_only_while_a_screen_shows_it(
    tmp_path: Path, scaling: Any
) -> None:
    from voice_muffin.gui.manager import base_window as window_module
    from voice_muffin.gui.monitor import fitted_geometry, work_area

    # Any real screen then has room for a size above the standard one.
    scaling(0.5)
    root = hidden_root()
    try:
        window, _presenter, _settle = modal_window(root, tmp_path)
        area = work_area(root)
        # The size it opens at: the standard one, plus its own title bar if it has one.
        standard = window._size
        assert window._size[0] == window_module.STANDARD_SIZE[0]
        width, height = standard[0] + 40, standard[1] + 20
        here = f"+{area.left + 20}+{area.top + 20}"
        assert window._starting_place(f"{width}x{height}{here}") == (
            f"{width}x{height}{here}", area
        )
        # Its monitor is gone: the size stays, in full view beside the main window.
        for lost in ("+90000+10", "+10+-90000", ""):
            assert window._starting_place(f"{width}x{height}{lost}") == (
                fitted_geometry(width, height, area), area
            )
        for unusable in ("", "junk"):
            assert window._starting_place(unusable) == (fitted_geometry(*standard, area), area)
        # A smaller saved size, whatever left it behind, is raised to the standard.
        smaller, _area = window._starting_place(f"820x540{here}")
        assert smaller == f"{standard[0]}x{standard[1]}{here}"
        for narrow in (f"820x{height}{here}", f"{width}x540{here}"):
            size = window._starting_place(narrow)[0].split("+")[0].split("x")
            assert int(size[0]) >= standard[0] and int(size[1]) >= standard[1]
    finally:
        root.destroy()


def test_a_window_that_has_not_had_its_size_yet_is_not_given_another(tmp_path: Path) -> None:
    from voice_muffin.gui.manager import base_window as window_module

    root = hidden_root()
    try:
        window, presenter, _settle = modal_window(root, tmp_path)
        scale = window._get_window_scaling()
        wanted = window._wanted
        # What happens when it opens on a monitor with another scaling: CTk has seen
        # only its default size so far, and takes it for the window's own.
        window._placed = False
        window._current_width, window._current_height = 133, 88
        window._set_scaling(scale, scale)
        assert (window._current_width, window._current_height) == wanted
        # Once it has been the right size, a size the user gave it is theirs.
        window._placed = True
        bigger = (wanted[0] + 30, wanted[1] + 10)
        window._current_width, window._current_height = bigger
        window._set_scaling(scale, scale)
        assert (window._current_width, window._current_height) == bigger
        # A size never reached is not saved as if it had been chosen.
        saved: list[str] = []
        window._on_closed = saved.append
        window._placed = False
        window._start = "1234x987+6+5"
        presenter.request_close()
        window._render()
        assert saved == ["1234x987+6+5"]
        assert window_module.STANDARD_SIZE[0] >= window._wanted[0]
    finally:
        root.destroy()


def test_its_own_title_bar_takes_the_native_captions_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from voice_muffin.gui.manager.window import ManagerWindow

    # Tk enforces the minimum around the native caption it no longer has (31 px
    # at 100% against the strip's 30), so open well above the minimum, and small
    # enough for CI's 1024x768 screen not to clamp it to that minimum.
    monkeypatch.setattr(ManagerWindow, "standard_size", (800, 500))
    root = hidden_root()
    try:
        window, _presenter, _settle = modal_window(root, tmp_path, geometry="800x600")
        caption = window._caption
        if caption is None or caption.failed or caption.frame is None:
            pytest.skip("no custom caption on this platform")
        # Removing the native caption gives its rows to the window; the size it
        # opened at is applied again rather than growing by them.
        assert window.geometry().split("+")[0] == window._start.split("+")[0]
        assert window._placed
    finally:
        root.destroy()


def test_the_smallest_size_is_the_standard_one_or_what_the_monitor_has_room_for(
    tmp_path: Path, scaling: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from voice_muffin.gui import placed_window
    from voice_muffin.gui.manager import base_window as window_module
    from voice_muffin.gui.monitor import WorkArea

    scaling(0.5)
    root = hidden_root()
    try:
        window, _presenter, settle = modal_window(root, tmp_path)
        standard = window_module.STANDARD_SIZE

        def smallest() -> tuple[int, int]:
            return window._min_width, window._min_height

        assert smallest() == standard
        window._placed = True
        # Dragged to a monitor with less room, and back to one with enough.
        small = WorkArea(0, 0, 1000, 640, 1.0)
        for area, expected in ((small, small.room), (WorkArea(0, 0, 3840, 2088, 1.5), standard)):
            monkeypatch.setattr(placed_window, "work_area", lambda _window, area=area: area)
            window._follow_monitor()
            assert smallest() == expected
        settle()
    finally:
        root.destroy()


@pytest.mark.parametrize(
    ("asked", "area", "expected"),
    [
        # In full view already: exactly where it was.
        ((1080, 880, 300, 50), (0, 0, 2560, 1400, 1.0), (1080, 880, 300, 50)),
        ((1236, 863, -1636, 92), (-2048, 0, 2048, 1104, 1.0), (1236, 863, -1636, 92)),
        # Reaching past an edge: moved only as far as that requires.
        ((1080, 880, 2000, 900), (0, 0, 2560, 1400, 1.0), (1080, 880, 1480, 480)),
        ((1080, 880, -20, -20), (0, 0, 2560, 1400, 1.0), (1080, 880, 0, 0)),
        # Physical position, logical size.
        ((1080, 880, 3000, 50), (0, 0, 3840, 2088, 1.5), (1080, 880, 2220, 50)),
        # Saved on a larger monitor: as much of it as this one has room for.
        ((2000, 1300, 10, 10), (0, 0, 1366, 728, 1.0), (1366, 688, 0, 0)),
    ],
)
def test_a_saved_place_stays_in_full_view(asked: Any, area: Any, expected: Any) -> None:
    from voice_muffin.gui.monitor import WorkArea, kept_geometry

    width, height, x, y = expected
    assert kept_geometry(*asked, WorkArea(*area)) == f"{width}x{height}+{x}+{y}"


@pytest.mark.parametrize("kind", ["choice", "text", "problems"])
def test_a_dialog_opens_over_its_owner_wherever_that_is(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from voice_muffin.gui import placed_window
    from voice_muffin.gui.manager.problems_view import ProblemsDialog
    from voice_muffin.gui.manager.widgets import ChoiceDialog, TextDialog
    from voice_muffin.gui.monitor import WorkArea

    root = hidden_root()
    try:
        # A monitor left of the main one with a scaling of its own: what a modal
        # question on the other screen would look like is a window that froze.
        area = WorkArea(-2048, 0, 2048, 1104, 1.0)
        monkeypatch.setattr(placed_window, "work_area", lambda _window: area)
        for name, value in (
            ("winfo_rootx", -1600), ("winfo_rooty", 100),
            ("winfo_width", 1080), ("winfo_height", 880),
        ):
            monkeypatch.setattr(root, name, lambda value=value: value)
        dialog: Any
        if kind == "choice":
            dialog = ChoiceDialog(root, title="T", prompt="P", options=lambda _search: [])
        elif kind == "text":
            dialog = TextDialog(root, title="T", prompt="P")
        else:
            dialog = ProblemsDialog(
                root, on_action=lambda *_v: None, on_closed=lambda: None
            )
        dialog.withdraw()
        size, x, y = dialog._start.split("+")
        width, height = (int(value) for value in size.split("x"))
        # Centered on the owner, to the pixel rounding allows.
        assert abs(int(x) + width // 2 - (-1600 + 540)) <= 1
        assert abs(int(y) + height // 2 - (100 + 440)) <= 1
        # And at its own size until it has had it, and never smaller.
        assert (dialog._min_width, dialog._min_height) == (width, height)
        dialog._current_width, dialog._current_height = 133, 88
        dialog._set_scaling(1.0, 1.0)
        assert (dialog._current_width, dialog._current_height) == (width, height)
    finally:
        root.destroy()


def test_the_name_prompt_answers_with_text_or_nothing() -> None:
    from voice_muffin.gui.manager.widgets import TextDialog

    root = hidden_root()
    try:
        for typed, act, expected in (
            ("Brands", "_accept", "Brands"), ("Brands", "destroy", None), ("", "_accept", ""),
        ):
            dialog: Any = TextDialog(root, title="T", prompt="P")
            dialog._entry.insert(0, typed)
            # Hidden, not destroyed: see `answering`.
            dialog.destroy = dialog.withdraw
            getattr(dialog, act)()
            del dialog.destroy
            assert dialog.result == expected
    finally:
        root.destroy()


def test_a_point_finds_the_monitor_it_is_on() -> None:
    from voice_muffin.gui.monitor import work_area, work_area_at

    root = shown_root()
    try:
        area = work_area(root)
        assert work_area_at(root.winfo_rootx(), root.winfo_rooty(), root) == area
        # The monitor's scaling is what CTk settles on for a window that is there.
        assert area.scaling == root._get_window_scaling()
        # Off every screen, the nearest one is meant.
        nearest = work_area_at(10_000_000, 10_000_000, root)
        assert nearest.width > 0 and nearest.height > 0
    finally:
        root.destroy()


@pytest.mark.skipif(sys.platform != "win32", reason="asks Windows for the monitors")
def test_every_monitor_is_found_by_a_point_on_it() -> None:
    import ctypes
    from ctypes import wintypes

    from voice_muffin.gui.monitor import work_area_at

    user32 = ctypes.WinDLL("user32")
    callback = ctypes.WINFUNCTYPE(
        wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC,
        ctypes.POINTER(wintypes.RECT), wintypes.LPARAM,
    )
    user32.EnumDisplayMonitors.argtypes = (
        wintypes.HDC, ctypes.POINTER(wintypes.RECT), callback, wintypes.LPARAM,
    )
    root = hidden_root()
    try:
        bounds: list[tuple[int, int, int, int]] = []

        def found(_monitor: Any, _dc: Any, rect: Any, _data: Any) -> bool:
            value = rect.contents
            bounds.append((value.left, value.top, value.right, value.bottom))
            return True

        user32.EnumDisplayMonitors(None, None, callback(found), 0)
        assert bounds
        for left, top, right, bottom in bounds:
            area = work_area_at((left + right) // 2, (top + bottom) // 2, root)
            # Its own work area: inside its bounds, whichever monitor the window is on.
            assert left <= area.left and area.left + area.width <= right
            assert top <= area.top and area.top + area.height <= bottom
    finally:
        root.destroy()


def test_the_work_area_is_where_the_window_is(scaling: Any) -> None:
    from voice_muffin.gui.monitor import work_area

    root = shown_root()
    try:
        area = work_area(root)
        assert area.left <= root.winfo_rootx() < area.left + area.width
        assert area.top <= root.winfo_rooty() < area.top + area.height
        scaling(2.0)
        assert work_area(root).scaling == area.scaling * 2
    finally:
        root.destroy()


def test_a_click_anywhere_on_a_category_row_toggles_it() -> None:
    import customtkinter as ctk

    from voice_muffin.gui.manager.model import CategoryListModel, ListRow
    from voice_muffin.gui.manager.widgets import CategoryTree

    try:
        root = ctk.CTk()
    except TclError as exc:
        pytest.skip(f"no display: {exc}")
    try:
        model = CategoryListModel()
        ref = RecordRef("replacements", "user", "ur_a")
        model.set_contents(
            (Category("mine", "Mine"), Category("other", "Other")),
            (ListRow(ref, "Alpha", "mine", "Built-in"), ListRow(
                RecordRef("replacements", "user", "ur_b"), "Beta", "other")),
        )
        opened_records: list[RecordRef] = []
        chosen: list[str] = []

        def select_category(category: str) -> None:
            chosen.append(category)
            model.selection = None
            model.selected_category = category

        tree = CategoryTree(
            root, on_record=opened_records.append, on_category=select_category,
            on_toggle=model.toggle,
        )
        tree.pack(fill="both", expand=True)
        root.geometry("500x300+10+10")

        def show() -> None:
            tree.render(model.groups(), model.selection, model.selected_category)
            root.update()

        show()
        native = tree._tree
        mine, _other = native.get_children()

        def press(item: str, column: str) -> None:
            x, y, width, height = native.bbox(item, column)
            native.event_generate("<Button-1>", x=x + width - 4, y=y + height // 2)
            native.event_generate("<ButtonRelease-1>", x=x + width - 4, y=y + height // 2)
            root.update()

        # A category is a heading: no status, and its own background.
        assert native.item(mine, "values") == ""
        tag = native.item(mine, "tags")[0]
        background = native.tag_configure(tag, "background")
        assert background
        x, y, width, height = native.bbox(mine, "status")
        native.event_generate("<Motion>", x=x + width - 4, y=y + height // 2)
        root.update()
        hovered_tag = native.item(mine, "tags")[0]
        assert native.tag_configure(hovered_tag, "background") != background
        native.event_generate("<Leave>")
        root.update()
        assert native.item(mine, "tags") == (tag,)
        # The far end of the status column, nowhere near the indicator.
        press(mine, "status")
        show()
        assert not native.item(mine, "open")
        assert not model.groups()[0].expanded
        assert chosen == ["mine"]
        assert native.selection() == (mine,)
        # An entry selected inside must not force the category open again.
        model.selection = ref
        show()
        assert not native.item(mine, "open")
        press(mine, "#0")
        show()
        assert native.item(mine, "open") and model.groups()[0].expanded
        assert native.selection() == (mine,)
        # Entries are selected as before, and toggle nothing.
        model.selection = None
        show()
        press(native.get_children(mine)[0], "status")
        assert opened_records == [ref]
        assert native.item(mine, "open")
    finally:
        root.destroy()


def _let_caption_settle(root: Any, window: Any) -> None:
    """Wait for the posted frame change and the resize that follows it."""

    root.update()
    caption = window._caption
    deadline = time.monotonic() + 5
    while caption is not None and not caption.failed and not caption.frame.applied:
        assert time.monotonic() < deadline, "the frame change never came"
        time.sleep(0.01)
        root.update()
    settled = time.monotonic() + 0.1
    while time.monotonic() < settled:
        time.sleep(0.01)
        root.update()


@pytest.mark.parametrize(
    "late_ms",
    [0, pytest.param(60, marks=pytest.mark.skipif(sys.platform != "win32", reason="Windows caption"))],
)
def test_geometry_survives_scaling_and_a_monitor_that_is_gone(
    late_ms: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import customtkinter as ctk

    from voice_muffin.gui.manager.base_window import STANDARD_SIZE
    from voice_muffin.gui.manager.window import ManagerWindow

    try:
        root = ctk.CTk()
    except TclError as exc:
        pytest.skip(f"no display: {exc}")
    root.withdraw()
    # Any factor but 1 separates logical from physical pixels on every host;
    # well below 1 a size above the standard one also fits a small CI screen.
    ctk.set_window_scaling(0.5)
    # Tk holds the smallest size around the native caption, so under the custom
    # one the client cannot be shorter than standard plus that caption (~60
    # logical px at this scaling); a size below it is never reached.
    size = f"{STANDARD_SIZE[0] + 120}x{STANDARD_SIZE[1] + 120}"
    closed: list[str] = []
    if late_ms:
        # A busy PC: Windows makes the caption's frame change after Tk went idle.
        from voice_muffin.platform.windows.custom_frame import CustomFrame

        post = CustomFrame._post_apply
        monkeypatch.setattr(
            CustomFrame, "_post_apply", lambda frame: root.after(late_ms, lambda: post(frame)),
        )

    def reopen(geometry: str) -> str:
        presenter = ManagerPresenter(lambda _action: 1)
        window = ManagerWindow(root, presenter, geometry=geometry, on_closed=closed.append)
        _let_caption_settle(root, window)
        presenter.request_close()
        window._render()
        return closed[-1]

    try:
        first = reopen(f"{size}+10+10")
        assert first.startswith(size)
        # Logical size: reopening from the saved value never grows or shrinks it.
        assert reopen(first).startswith(size)
        # A position no screen covers is dropped, or the window could not be reached.
        assert "+90000" not in reopen(f"{size}+90000+10")
        assert "+-90000" not in reopen(f"{size}+-90000+10")
    finally:
        ctk.set_window_scaling(1.0)
        root.destroy()


def test_disabling_punctuation_applies_at_once_and_a_literal_never_applies(
    tmp_path: Path,
) -> None:
    h = opened(tmp_path, COMMA)
    h.presenter.run_action("disable")
    h.run()
    assert status_of(h, COMMA) == "Built-in (disabled)"
    # A finished choice takes effect at once; a saved draft still waits for Apply.
    assert h.apply_requests == 1
    assert h.presenter.problems() == ()

    literal = opened(tmp_path / "literal", ETC)
    literal.presenter.run_action("disable")
    literal.run()
    # Literal replacements are live: nothing to apply.
    assert literal.apply_requests == 0
