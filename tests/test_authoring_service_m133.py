# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared authoring operations: merge, preview, promotion, sounds-like (V133-5, V133-7, V133-8)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from tests.m133_helpers import homophone, learn, linked, service_at
from voice_muffin.authoring.preview import preview_render
from voice_muffin.authoring.records import (
    FieldConflictError,
    RecordExistsError,
    RecordRemovedError,
    ReplacementRecord,
    VocabularyRecord,
    merge_fields,
    vocabulary_record,
)
from voice_muffin.authoring.service import AuthoringService
from voice_muffin.core.json_store import AuthoringConflictError
from voice_muffin.lexicon.model import Pronunciation, UserReplacementEntry, VocabularyEntry


def stored(service: AuthoringService, entry: VocabularyEntry) -> VocabularyRecord:
    return service.save_vocabulary(VocabularyRecord(entry), None).record


def files(service: AuthoringService) -> dict[str, bytes]:
    """Every authored and learned file, as bytes: what a preview must not change."""

    assert service.store.flush(5)
    paths = (
        service.store.vocabulary_path, service.store.replacements_path,
        service.store.corrections_path, service.punctuation.path,
    )
    return {str(path): path.read_bytes() for path in paths if path.is_file()}


# -- merging --------------------------------------------------------------------


def test_untouched_fields_take_the_current_value_and_edited_ones_the_draft() -> None:
    merged = merge_fields(
        "x", {"a": 1, "b": 1, "c": 1}, {"a": 2, "b": 1, "c": 1}, {"a": 1, "b": 1, "c": 3}
    )
    assert merged == {"a": 2, "b": 1, "c": 3}


def test_a_field_changed_on_both_sides_is_a_named_conflict() -> None:
    with pytest.raises(FieldConflictError) as failure:
        merge_fields("x", {"a": 1, "b": 1}, {"a": 2, "b": 1}, {"a": 3, "b": 1})
    assert failure.value.fields == ("a",)
    # The same change on both sides is agreement, not a conflict.
    assert merge_fields("x", {"a": 1}, {"a": 2}, {"a": 2}) == {"a": 2}


def test_a_removed_or_already_existing_record_is_never_silently_replaced() -> None:
    with pytest.raises(RecordRemovedError):
        merge_fields("x", {"a": 1}, {"a": 2}, None)
    with pytest.raises(RecordExistsError):
        merge_fields("x", None, {"a": 2}, {"a": 1})


# -- custom vocabulary ------------------------------------------------------------


def test_every_existing_vocabulary_field_round_trips(tmp_path: Path) -> None:
    service = service_at(tmp_path)
    service.store.create_category("vocabulary", "names", "Names")
    entry = VocabularyEntry(
        "v_x", "PyTorch", "literal", "join", "policy", 0.35, False,
        (Pronunciation("sounds_like", "pie torch"),
         Pronunciation("manual_phones", phones=("p", "aɪ"))),
    )
    service.save_vocabulary(VocabularyRecord(entry, "names"), None)
    reopened = vocabulary_record(service_at(tmp_path).store.authoring(), "v_x")
    assert reopened is not None
    saved = reopened.entry
    assert reopened.category == "names"
    # A hand-authored boost between the five suggested steps is preserved.
    assert (saved.capitalization, saved.join_left, saved.boost, saved.auto_replace) == (
        "literal", "join", 0.35, False,
    )
    assert [value.source for value in saved.pronunciations] == [
        "auto", "sounds_like", "manual_phones",
    ]
    # Generated rows have phones; authored phones are exactly what was typed.
    assert saved.pronunciations[1].phones == tuple("pietorch")
    assert saved.pronunciations[2].phones == ("p", "aɪ")


def test_renaming_regenerates_only_the_automatic_row_and_keeps_the_id(tmp_path: Path) -> None:
    service = service_at(tmp_path)
    base = stored(service, VocabularyEntry(
        "v_x", "Old", pronunciations=(
            Pronunciation("sounds_like", "owed"),
            Pronunciation("manual_phones", phones=("m", "x")),
        ),
    ))
    key = learn(service, linked("olde", "v_x", "Old"))
    saved = service.save_vocabulary(
        replace(base, entry=replace(base.entry, written="New")), base
    ).record.entry
    assert saved.id == "v_x"
    assert saved.pronunciations[0] == Pronunciation("auto", "New", tuple("new"), "letters:1")
    assert saved.pronunciations[1].spelling == "owed"
    assert saved.pronunciations[2].phones == ("m", "x")
    # The learned key survives a rename.
    assert service.store.correction(key).replacement == "New"


def test_a_provider_failure_saves_the_spelling_and_invents_no_phones(tmp_path: Path) -> None:
    service = service_at(tmp_path, failure="espeak is missing")
    result = service.save_vocabulary(
        VocabularyRecord(VocabularyEntry(
            "v_x", "Word", pronunciations=(Pronunciation("sounds_like", "wurd"),)
        )),
        None,
    )
    assert "espeak is missing" in result.pronunciation_failure
    reopened = vocabulary_record(service_at(tmp_path).store.authoring(), "v_x")
    assert reopened is not None
    assert [(v.source, v.spelling, v.phones) for v in reopened.entry.pronunciations] == [
        ("auto", "Word", ()), ("sounds_like", "wurd", ()),
    ]


def test_an_automatic_publication_during_the_edit_is_merged_not_overwritten(
    tmp_path: Path,
) -> None:
    service = service_at(tmp_path)
    base = stored(service, VocabularyEntry("v_x", "Word"))
    # While the draft is open: learning counts, and another surface changes a
    # field the draft does not touch.
    learn(service, linked("wurd", "v_x", "Word"))
    current = vocabulary_record(service.store.authoring(), "v_x")
    assert current is not None
    service.store.save_vocabulary_entry(replace(current.entry, auto_replace=False))
    service.save_vocabulary(replace(base, entry=replace(base.entry, boost=1.0)), base)
    saved = service.store.snapshot().vocabulary_entry("v_x")
    assert saved is not None
    assert (saved.boost, saved.auto_replace) == (1.0, False)
    assert service.store.corrections()[0].counts.selected == 1


def test_a_conflicting_authored_change_is_reported_and_writes_nothing(tmp_path: Path) -> None:
    service = service_at(tmp_path)
    base = stored(service, VocabularyEntry("v_x", "Word"))
    service.store.save_vocabulary_entry(replace(base.entry, boost=2.0))
    written = service.store.vocabulary_path.read_bytes()
    with pytest.raises(FieldConflictError) as failure:
        service.save_vocabulary(replace(base, entry=replace(base.entry, boost=-1.0)), base)
    assert failure.value.fields == ("boost",)
    assert service.store.vocabulary_path.read_bytes() == written


def test_a_category_move_elsewhere_survives_an_edit_of_other_fields(tmp_path: Path) -> None:
    service = service_at(tmp_path)
    service.store.create_category("vocabulary", "names", "Names")
    base = stored(service, VocabularyEntry("v_x", "Word"))
    # The move leaves the matching digest alone, so only the category shows it.
    service.store.move_entry("vocabulary", "v_x", "names")
    service.save_vocabulary(replace(base, entry=replace(base.entry, boost=1.0)), base)
    assert service.store.authoring().vocabulary_layout.category_of("v_x") == "names"


def test_a_newer_phone_cache_is_kept_when_an_older_draft_is_saved(tmp_path: Path) -> None:
    service = service_at(tmp_path)
    service.store.save_vocabulary_entry(
        VocabularyEntry("v_x", "Word", pronunciations=(
            Pronunciation("auto", "Word", ("old",), "ancient:1"),
        ))
    )
    stale = vocabulary_record(service.store.authoring(), "v_x")
    assert stale is not None
    service.store.save_vocabulary_entry(
        VocabularyEntry("v_x", "Word", pronunciations=(
            Pronunciation("auto", "Word", tuple("word"), "letters:1"),
        ))
    )
    service.save_vocabulary(replace(stale, entry=replace(stale.entry, boost=1.0)), stale)
    saved = service.store.snapshot().vocabulary_entry("v_x")
    assert saved is not None
    assert saved.pronunciations[0].phones == tuple("word")


def test_deleting_states_and_performs_the_existing_learned_cascade(tmp_path: Path) -> None:
    service = service_at(tmp_path)
    base = stored(service, VocabularyEntry("v_x", "Word"))
    key = learn(service, linked("wurd", "v_x", "Word"))
    other = learn(service, homophone("write", "right"))
    assert [value.key for value in service.linked_corrections("v_x")] == [key]
    assert service.delete_vocabulary(base) == (key,)
    assert [value.key for value in service.store.corrections()] == [other]


def test_deleting_an_entry_that_changed_elsewhere_asks_for_a_review(tmp_path: Path) -> None:
    service = service_at(tmp_path)
    base = stored(service, VocabularyEntry("v_x", "Word"))
    service.store.save_vocabulary_entry(replace(base.entry, written="Other"))
    with pytest.raises(AuthoringConflictError, match="changed elsewhere"):
        service.delete_vocabulary(base)
    assert service.store.snapshot().vocabulary_entry("v_x") is not None


def test_withheld_history_returns_to_its_own_word_and_to_no_other(tmp_path: Path) -> None:
    service = service_at(tmp_path)
    stored(service, VocabularyEntry("v_word", "Word"))
    key = learn(service, linked("wurd", "v_word", "Word"))
    assert service.store.close()
    service.store.vocabulary_path.unlink()
    service = service_at(tmp_path)
    # "word!" would be given the id `v_word` too, and with it another word's past.
    assert service.new_vocabulary_id("word!") == "v_word_2"
    assert service.new_vocabulary_id("Word") == "v_word"
    service.save_vocabulary(VocabularyRecord(VocabularyEntry("v_word", "Word")), None)
    assert [value.id for value in service.store.snapshot().learned] == [key]


# -- hard replacements ----------------------------------------------------------------


def test_an_override_shadows_forms_one_by_one_and_deleting_it_restores_them(
    tmp_path: Path,
) -> None:
    service = service_at(tmp_path)
    record = ReplacementRecord(
        UserReplacementEntry("ur_etc", ("et cetera",), "and so on"), "programming"
    )
    service.save_replacement(record, None)
    assert service.preview_replacement("x et cetera").rendered == "X and so on"
    # Forms the override does not claim still belong to the shipped entry.
    assert service.preview_replacement("x etcetera").rendered == "X etc."
    service.delete_replacement(record)
    assert service.preview_replacement("x et cetera").rendered == "X etc."


def test_a_form_claimed_by_two_user_entries_is_refused_across_categories(
    tmp_path: Path,
) -> None:
    service = service_at(tmp_path)
    service.save_replacement(
        ReplacementRecord(UserReplacementEntry("ur_a", ("one two",), "A"), "programming"), None
    )
    with pytest.raises(ValueError, match="ambiguous between"):
        service.save_replacement(
            ReplacementRecord(UserReplacementEntry("ur_b", ("One Two",), "B"), "general"), None
        )


@pytest.mark.parametrize("field", ["join_left", "join_right"])
def test_preserve_is_punctuation_only(field: str) -> None:
    changes: dict[str, Any] = {field: "preserve"}
    with pytest.raises(ValueError, match="is invalid"):
        VocabularyEntry("v_x", "Word", **changes)
    with pytest.raises(ValueError, match="is invalid"):
        UserReplacementEntry("ur_x", ("a b",), "AB", **changes)


def test_the_exposed_formatting_values_are_the_existing_ones() -> None:
    from typing import get_args

    from voice_muffin.gui.manager.tabs import (
        CAPITALIZATION_OPTIONS,
        JOIN_OPTIONS,
        PUNCTUATION_JOIN_OPTIONS,
    )
    from voice_muffin.transcription.punctuation import PunctuationJoin
    from voice_muffin.transcription.replacements import (
        ReplacementCapitalization,
        ReplacementJoin,
    )

    assert {value for value, _ in CAPITALIZATION_OPTIONS} == set(
        get_args(ReplacementCapitalization)
    )
    assert {value for value, _ in JOIN_OPTIONS} == set(get_args(ReplacementJoin))
    assert {value for value, _ in PUNCTUATION_JOIN_OPTIONS} == set(get_args(PunctuationJoin))


def test_authored_formatting_reaches_real_renders(tmp_path: Path) -> None:
    service = service_at(tmp_path)
    service.save_replacement(
        ReplacementRecord(
            UserReplacementEntry("ur_x", ("sub zero",), "zero", "literal", "join", "policy")
        ),
        None,
    )
    shown = service.preview_replacement("x sub zero y")
    # `join` removes the space on its side only.
    assert shown.rendered == "Xzero y"
    # `literal` protects the target from sentence casing; `normal` takes it.
    assert service.preview_replacement("sub zero").rendered == "zero"
    assert service.preview_replacement("et cetera").rendered == "Etc."


# -- previews ---------------------------------------------------------------------------


def test_the_typed_test_uses_the_draft_and_its_competitors_and_changes_nothing(
    tmp_path: Path,
) -> None:
    service = service_at(tmp_path)
    stored(service, VocabularyEntry("v_a", "Alpha", pronunciations=(
        Pronunciation("sounds_like", "quick brown"),
    )))
    learn(service, homophone("write", "right"))
    before, generation = files(service), service.store.snapshot().generation
    draft = VocabularyEntry("v_b", "Beta", pronunciations=(
        Pronunciation("sounds_like", "quick brown"),
    ))
    preview = service.preview_match("the quick brown fox", draft)
    assert {row.entry_id for row in preview.rows} >= {"v_a", "v_b"}
    assert {row.entry_id for row in preview.rows if row.is_draft} == {"v_b"}
    row = next(value for value in preview.rows if value.entry_id == "v_b")
    assert row.heard == "quick brown"
    assert 0.0 < row.similarity <= 1.0
    assert files(service) == before
    assert service.store.snapshot().generation == generation
    assert service.store.snapshot().vocabulary_entry("v_b") is None


def test_an_unavailable_provider_still_previews_exact_spellings(tmp_path: Path) -> None:
    service = service_at(tmp_path, failure="espeak is missing")
    draft = VocabularyEntry("v_a", "Alpha", pronunciations=(
        Pronunciation("sounds_like", "quick brown"),
    ))
    preview = service.preview_match("the quick brown fox", draft)
    assert "espeak is missing" in preview.phones_unavailable
    assert [row.entry_id for row in preview.rows] == ["v_a"]


def test_a_render_preview_is_effect_free_and_reports_failures(tmp_path: Path) -> None:
    service = service_at(tmp_path)
    before = files(service)
    shown = preview_render("three d period", service.config)
    assert shown.rendered == "3D."
    assert any("shipped:three_d" in value for value in shown.replacements)
    assert preview_render("   ", service.config).rendered is None
    assert files(service) == before


def test_previews_borrow_the_running_service_and_never_start_their_own(tmp_path: Path) -> None:
    from tests.test_lexicon_store_m125 import FakePronunciationProvider, service_with

    service = service_at(tmp_path)
    running = service_with(FakePronunciationProvider())
    service.store.attach_pronunciation_service(running)
    assert service.pronunciation_service() is running
    service.store.attach_pronunciation_service(None)
    assert service.pronunciation_service() is not running


# -- learned corrections --------------------------------------------------------------------


def test_controls_change_only_what_was_asked_and_survive_a_reload(tmp_path: Path) -> None:
    service = service_at(tmp_path)
    key = learn(service, homophone("write", "right", near=("note",)))
    before = service.store.correction(key)
    # Learning continues while the editor is open.
    learn(service, homophone("write", "right", near=("note",)))
    assert service.set_correction_controls(key, boost=1.5).persisted
    assert service.set_correction_controls(key, disabled=True).persisted
    reopened = service_at(tmp_path).store.correction(key)
    assert (reopened.override_boost, reopened.override_disabled) == (1.5, True)
    assert reopened.counts.selected == before.counts.selected + 1
    assert reopened.table("near")["note"][0] == 2


def test_reset_history_deletes_one_entry_and_it_can_be_learned_again(tmp_path: Path) -> None:
    service = service_at(tmp_path)
    key = learn(service, homophone("write", "right"))
    other = learn(service, homophone("their", "there"))
    learn(service, homophone("write", "right"))
    assert service.delete_correction(key).persisted
    assert [value.key for value in service.store.corrections()] == [other]
    assert learn(service, homophone("write", "right")) == key
    assert service.store.correction(key).counts.selected == 1


def test_promotion_prefills_from_the_linked_entry(tmp_path: Path) -> None:
    service = service_at(tmp_path)
    for store in ("vocabulary", "replacements"):
        service.store.create_category(store, "names", "Names")  # type: ignore[arg-type]
    service.save_vocabulary(
        VocabularyRecord(VocabularyEntry("v_x", "PyTorch", "literal", "join"), "names"), None
    )
    key = learn(service, linked("pie torch", "v_x", "PyTorch"))
    draft = service.promotion_draft(key)
    assert draft.entry.forms == ("pie torch",)
    assert (draft.entry.written, draft.entry.capitalization, draft.entry.join_left) == (
        "PyTorch", "literal", "join",
    )
    assert draft.category == "names"
    # A prefill is only a draft: nothing is saved by asking for it.
    assert service.store.snapshot().replacements == ()


def test_a_promotion_category_that_does_not_exist_there_falls_back_to_general(
    tmp_path: Path,
) -> None:
    service = service_at(tmp_path)
    service.store.create_category("vocabulary", "only_here", "Only here")
    service.save_vocabulary(
        VocabularyRecord(VocabularyEntry("v_x", "PyTorch"), "only_here"), None
    )
    assert service.promotion_draft(
        learn(service, linked("pie torch", "v_x", "PyTorch"))
    ).category == "general"


def test_promotion_saves_the_authored_entry_before_disabling_the_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = service_at(tmp_path)
    key = learn(service, homophone("write", "right"))
    order: list[str] = []
    save, disable = service.store.save_user_replacement, service.store.set_correction_disabled
    monkeypatch.setattr(
        service.store, "save_user_replacement",
        lambda *a, **k: (order.append("save"), save(*a, **k))[1],
    )
    monkeypatch.setattr(
        service.store, "set_correction_disabled",
        lambda *a, **k: (order.append("disable"), disable(*a, **k))[1],
    )
    result = service.promote_correction(key, service.promotion_draft(key))
    assert result.disabled
    assert order == ["save", "disable"]
    reopened = service_at(tmp_path).store
    assert reopened.correction(key).override_disabled
    assert reopened.correction(key).counts.selected == 1
    assert [value.written for value in reopened.snapshot().replacements] == ["right"]


def test_a_failed_authored_save_leaves_the_correction_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = service_at(tmp_path)
    key = learn(service, homophone("write", "right"))
    draft = service.promotion_draft(key)

    def denied(*_args: object, **_kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(service.store, "save_user_replacement", denied)
    with pytest.raises(OSError, match="disk full"):
        service.promote_correction(key, draft)
    assert not service.store.correction(key).override_disabled


def test_a_failed_disable_is_a_reported_partial_success_that_can_be_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = service_at(tmp_path)
    key = learn(service, homophone("write", "right"))
    with monkeypatch.context() as patch:
        patch.setattr(
            service.store, "set_correction_disabled",
            lambda *_a: (_ for _ in ()).throw(RuntimeError("store is invalid")),
        )
        result = service.promote_correction(key, service.promotion_draft(key))
    assert not result.disabled
    assert "store is invalid" in result.error
    assert len(service.store.snapshot().replacements) == 1
    retried = service.disable_promoted(key, result.record)
    assert retried.disabled
    # The retry is only the second half: nothing is authored twice.
    assert len(service.store.snapshot().replacements) == 1


def test_sounds_like_adds_only_a_validated_pronunciation(tmp_path: Path) -> None:
    service = service_at(tmp_path)
    service.save_vocabulary(VocabularyRecord(VocabularyEntry("v_x", "PyTorch")), None)
    key = learn(service, homophone("pie torch", "right"))
    counts = service.store.correction(key).counts
    with pytest.raises(ValueError, match="no linked entry"):
        service.add_sounds_like(key)
    saved = service.add_sounds_like(key, "v_x").record.entry
    assert saved.pronunciations[-1] == Pronunciation(
        "sounds_like", "pie torch", tuple("pietorch"), "letters:1"
    )
    # Neither counters nor the disabled control are touched as a side effect.
    assert service.store.correction(key).counts == counts
    assert not service.store.correction(key).override_disabled
    # A second add is the existing duplicate-pronunciation error.
    with pytest.raises(ValueError, match="duplicate pronunciation"):
        service.add_sounds_like(key, "v_x")
