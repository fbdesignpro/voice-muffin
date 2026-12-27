# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from pathlib import Path

import pytest

import voice_muffin.devtools.export_vosk_grammar as vosk_grammar
from voice_muffin.commands.loader import load_command_packs
from voice_muffin.commands.model import CommandSpec, SlotSpec, TextStep
from voice_muffin.devtools.export_vosk_grammar import (
    grammar_word_sources,
    grammar_words_for_specs,
)


def test_vosk_grammar_includes_literals_slot_vocab_and_unknown() -> None:
    spec = CommandSpec(
        id="sample.command",
        spoken_patterns=("open <target> <n> press <keys> say <text>",),
        slots={
            "target": SlotSpec(
                name="target",
                type="choice",
                choices={"new file": "new", "settings panel": "settings"},
            ),
            "n": SlotSpec(name="n", type="integer"),
            "keys": SlotSpec(name="keys", type="key_chord"),
            "text": SlotSpec(name="text", type="dictation"),
        },
        steps=(TextStep("x"),),
    )

    words = set(grammar_words_for_specs((spec,)))

    assert {"open", "press", "say", "new", "file", "settings", "panel"} <= words
    assert {"one", "twenty", "ninety"} <= words
    assert {"control", "zed", "enter"} <= words
    assert "[unk]" in words


def test_shipped_new_line_aliases_reach_command_grammar() -> None:
    loaded = load_command_packs("config/commands")
    assert not loaded.has_errors

    words = grammar_words_for_specs(loaded.specs)
    sources = grammar_word_sources(loaded.specs)

    assert {"new", "line", "newline"} <= set(words)
    assert all(
        "core.editing.enter" in sources[word]
        for word in ("new", "line", "newline")
    )


def test_exported_grammar_always_includes_registered_directive_words() -> None:
    words = set(grammar_words_for_specs(()))

    assert {"caps", "on", "off", "no", "space", "[unk]"} <= words


def test_integer_repair_policy_never_expands_grammar_or_source_provenance() -> None:
    enabled = CommandSpec(
        id="sample",
        spoken_patterns=("pick <n>",),
        slots={"n": SlotSpec("n", "integer", homophone_repair=True)},
        steps=(TextStep("x"),),
    )
    disabled = CommandSpec(
        id="sample",
        spoken_patterns=("pick <n>",),
        slots={"n": SlotSpec("n", "integer", homophone_repair=False)},
        steps=(TextStep("x"),),
    )

    enabled_words = grammar_words_for_specs((enabled,), directive_specs=())
    disabled_words = grammar_words_for_specs((disabled,), directive_specs=())

    assert enabled_words == disabled_words
    assert not {"won", "to", "too", "tree", "for", "fore", "ate"}.intersection(
        enabled_words
    )
    assert grammar_word_sources((enabled,), directive_specs=()) == grammar_word_sources(
        (disabled,),
        directive_specs=(),
    )


def test_independent_homophone_literal_keeps_only_literal_provenance() -> None:
    spec = CommandSpec(
        id="literal.for",
        spoken_patterns=("for <n>",),
        slots={"n": SlotSpec("n", "integer")},
        steps=(TextStep("x"),),
    )

    sources = grammar_word_sources((spec,), directive_specs=())

    assert sources["for"] == ("literal.for",)


def test_vosk_audit_queries_the_model_lexicon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeModel:
        def vosk_model_find_word(self, word: str) -> int:
            return 0 if word in {"known", "[unk]"} else -1

    monkeypatch.setattr(
        vosk_grammar,
        "load_model",
        lambda _config: FakeModel(),
    )

    assert vosk_grammar.audit_vosk_grammar(
        Path("config/default.toml"),
        ("known", "missing", "[unk]"),
    ) == ("missing",)
