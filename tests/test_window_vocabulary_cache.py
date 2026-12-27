# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from voice_muffin.context.model import WindowCatalog, WindowInfo, WindowRef
from voice_muffin.recognition.window_vocabulary import (
    initial_prepared_bias_vocabulary,
    prepare_bias_vocabulary,
    window_vocabulary_input,
)


def test_m13c_window_input_is_ref_free_sorted_generated_vocabulary() -> None:
    catalog = WindowCatalog(
        windows=(
            WindowInfo(
                WindowRef("fake", "secret-ref-1"),
                app_name="Visual Studio Code",
                title="README.md — m7-target.txt",
            ),
            WindowInfo(
                WindowRef("fake", "secret-ref-2"),
                app_name="Notepad",
                title="README.md",
            ),
        )
    )

    source = window_vocabulary_input(catalog, captured_at_ns=123)

    assert source.source_candidate_words == (
        "code",
        "m",
        "m7",
        "md",
        "notepad",
        "readme",
        "seven",
        "studio",
        "target",
        "txt",
        "visual",
    )
    assert source.source_window_count == 2
    assert source.provider_locale == "en-US"
    assert source.literal_candidate_count == 9
    assert source.generated_candidate_count == 2
    assert source.provenance_counts == (("literal", 9), ("alphanumeric_split", 2))
    assert "secret-ref" not in repr(source)


def test_preparation_filters_oov_and_equal_inputs_do_not_churn_version() -> None:
    fixed = ("space", "switch", "to", "[unk]")
    initial = initial_prepared_bias_vocabulary(fixed, prepared_at_ns=10)
    source = window_vocabulary_input(
        WindowCatalog(
            windows=(
                WindowInfo(
                    WindowRef("fake", "1"),
                    app_name="Notepad",
                    title="Private Sapphire",
                ),
            )
        ),
        captured_at_ns=20,
    )
    lexicon = SetLexicon({"notepad", "sapphire"})

    prepared = prepare_bias_vocabulary(
        source,
        initial,
        fixed,
        lexicon,
        mode="command_plus_context",
        prepared_at_ns=30,
    )
    repeated = prepare_bias_vocabulary(
        source,
        prepared,
        fixed,
        lexicon,
        mode="command_plus_context",
        prepared_at_ns=40,
    )

    assert prepared.dynamic_words == ("notepad", "sapphire")
    assert prepared.grammar_words == (
        "notepad",
        "sapphire",
        "space",
        "switch",
        "to",
        "[unk]",
    )
    assert prepared.omitted_oov_count == 1
    assert prepared.version == 1
    assert repeated is prepared
    assert lexicon.queries == ["notepad", "private", "sapphire"]


class SetLexicon:
    def __init__(self, words: set[str]) -> None:
        self.words = words
        self.queries: list[str] = []

    def contains(self, word: str) -> bool:
        self.queries.append(word)
        return word in self.words
