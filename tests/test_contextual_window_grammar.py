# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from voice_muffin.context.model import WindowCatalog, WindowInfo, WindowRef
from voice_muffin.recognition.window_vocabulary import (
    WindowVocabularyInput,
    initial_prepared_bias_vocabulary,
    prepare_bias_vocabulary,
    window_recognition_terms,
    window_vocabulary_input,
)


def test_bias_source_and_fresh_terms_share_literal_and_generated_forms() -> None:
    window = WindowInfo(
        WindowRef("fake", "private-ref"),
        app_name="Editor",
        title="m7-target.txt",
        is_visible=True,
    )

    terms = window_recognition_terms(window)
    source = window_vocabulary_input(
        WindowCatalog(windows=(window,)),
        captured_at_ns=10,
    )

    assert terms.app_tokens == ("editor",)
    assert terms.title_tokens == ("m7", "target", "txt", "m", "seven")
    assert source.source_candidate_words == (
        "editor",
        "m",
        "m7",
        "seven",
        "target",
        "txt",
    )
    assert "private-ref" not in repr(source)


def test_over_cap_source_retains_active_z_order_and_form_admission_priority() -> None:
    active = _window(
        "z-active",
        app="build17 extra",
        title="active title",
        z_order=99,
    )
    front = _window("z-front", app="frontapp", title="fronttitle", z_order=0)
    back = _window("a-back", app="backapp", title="backtitle", z_order=5)
    unknown = _window("a-unknown", app="unknownapp", title="unknowntitle", z_order=None)
    catalog = WindowCatalog(
        active_window=active.ref,
        windows=(unknown, back, front, active),
    )

    source = window_vocabulary_input(
        catalog,
        captured_at_ns=10,
        max_dynamic_words=6,
    )

    # All active app literals precede its generated forms, and all app forms
    # precede title forms. Remaining windows then follow known front-to-back z-order.
    assert source.source_candidate_words[:6] == (
        "build17",
        "extra",
        "build",
        "seventeen",
        "one",
        "seven",
    )
    assert source.source_candidate_words.index("active") < source.source_candidate_words.index(
        "frontapp"
    )
    assert source.source_candidate_words.index("frontapp") < source.source_candidate_words.index(
        "backapp"
    )
    assert source.source_candidate_words.index("backapp") < source.source_candidate_words.index(
        "unknownapp"
    )


def test_under_cap_source_is_canonical_across_catalog_and_z_order_changes() -> None:
    alpha = _window("alpha", app="Alpha", title="7", z_order=10)
    beta = _window("beta", app="Beta", title="Notes", z_order=0)
    first = window_vocabulary_input(
        WindowCatalog(active_window=alpha.ref, windows=(alpha, beta)),
        captured_at_ns=1,
        max_dynamic_words=100,
    )
    reordered = window_vocabulary_input(
        WindowCatalog(
            active_window=beta.ref,
            windows=(
                _window("beta", app="Beta", title="Notes", z_order=20),
                _window("alpha", app="Alpha", title="7", z_order=None),
            ),
        ),
        captured_at_ns=2,
        max_dynamic_words=100,
    )

    assert first.source_candidate_words == reordered.source_candidate_words
    assert first.source_candidate_words == ("7", "alpha", "beta", "notes", "seven")


def test_case_and_equivalent_punctuation_boundaries_do_not_change_stale_terms() -> None:
    punctuated = _window(
        "target",
        app="BUILD17 Editor",
        title="M7-target.txt",
        z_order=0,
    )
    spaced = _window(
        "target",
        app="build17 editor",
        title="m7 target txt",
        z_order=0,
    )

    first = window_vocabulary_input(
        WindowCatalog(windows=(punctuated,)),
        captured_at_ns=1,
    )
    second = window_vocabulary_input(
        WindowCatalog(windows=(spaced,)),
        captured_at_ns=2,
    )

    assert first.source_candidate_words == second.source_candidate_words


def test_model_filter_and_global_cap_query_every_word_without_leaking_values() -> None:
    source = WindowVocabularyInput(("active", "oov", "later"), 2, 10)
    initial = initial_prepared_bias_vocabulary(("switch", "to", "[unk]"), prepared_at_ns=1)
    lexicon = RecordingLexicon({"active", "later"})

    prepared = prepare_bias_vocabulary(
        source,
        initial,
        ("switch", "to", "[unk]"),
        lexicon,
        mode="command_plus_context",
        max_dynamic_words=1,
        prepared_at_ns=20,
    )

    assert lexicon.queries == ["active", "oov", "later"]
    assert prepared.dynamic_words == ("active",)
    assert prepared.grammar_words == ("active", "switch", "to", "[unk]")
    assert prepared.omitted_oov_count == 1
    assert prepared.truncated_count == 1
    assert prepared.dynamic_cap_reached
    assert prepared.version == 1


def test_cache_version_tracks_admitted_words_while_pure_source_stays_fresh() -> None:
    fixed = ("switch", "to", "[unk]")
    lexicon = RecordingLexicon({"alpha", "beta", "delta", "private"})
    initial = initial_prepared_bias_vocabulary(fixed, prepared_at_ns=1)
    first_source = WindowVocabularyInput(("alpha", "beta", "private"), 1, 2)
    same_admission_source = WindowVocabularyInput(("alpha", "beta", "delta"), 1, 3)
    changed_admission_source = WindowVocabularyInput(("beta", "delta", "alpha"), 1, 4)

    first = prepare_bias_vocabulary(
        first_source,
        initial,
        fixed,
        lexicon,
        mode="command_plus_context",
        max_dynamic_words=2,
        prepared_at_ns=5,
    )
    same_admission = prepare_bias_vocabulary(
        same_admission_source,
        first,
        fixed,
        lexicon,
        mode="command_plus_context",
        max_dynamic_words=2,
        prepared_at_ns=6,
    )
    changed_admission = prepare_bias_vocabulary(
        changed_admission_source,
        same_admission,
        fixed,
        lexicon,
        mode="command_plus_context",
        max_dynamic_words=2,
        prepared_at_ns=7,
    )

    assert first.dynamic_words == ("alpha", "beta")
    assert same_admission.dynamic_words == first.dynamic_words
    assert same_admission.version == first.version
    assert same_admission.source_candidate_words == same_admission_source.source_candidate_words
    assert changed_admission.dynamic_words == ("beta", "delta")
    assert changed_admission.version == first.version + 1


class RecordingLexicon:
    def __init__(self, words: set[str]) -> None:
        self.words = words
        self.queries: list[str] = []

    def contains(self, word: str) -> bool:
        self.queries.append(word)
        return word in self.words


def _window(
    opaque_id: str,
    *,
    app: str,
    title: str,
    z_order: int | None,
) -> WindowInfo:
    return WindowInfo(
        WindowRef("fake", opaque_id),
        app_name=app,
        title=title,
        is_visible=True,
        z_order=z_order,
    )
