# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import string

import pytest

from voice_muffin.commands.characters import parse_character_sequence
from voice_muffin.commands.loader import load_command_packs
from voice_muffin.commands.matcher import CommandMatcher
from voice_muffin.commands.model import CharacterSequence, Chord, CommandSpec, OpKeyTap
from voice_muffin.commands.planner import build_plan
from voice_muffin.recognition.grammar import grammar_word_sources, grammar_words_for_specs
from voice_muffin.spoken_letters import parse_spoken_letter, spoken_letter_vocabulary

_NATO_PHRASES = (
    "alpha",
    "bravo",
    "charlie",
    "delta",
    "echo",
    "foxtrot",
    "golf",
    "hotel",
    "india",
    "juliet",
    "kilo",
    "lima",
    "mike",
    "november",
    "oscar",
    "papa",
    "quebec",
    "romeo",
    "sierra",
    "tango",
    "uniform",
    "victor",
    "whiskey",
    "x ray",
    "yankee",
    "zulu",
)


@pytest.fixture(scope="module")
def press_spec() -> CommandSpec:
    loaded = load_command_packs("config/commands")
    assert loaded.diagnostics == ()
    return next(spec for spec in loaded.specs if spec.id == "key.press")


@pytest.mark.parametrize(
    ("phrase", "letter"),
    tuple(zip(_NATO_PHRASES, string.ascii_lowercase, strict=True)),
)
def test_every_nato_letter_is_shared_by_spelling_and_key_presses(
    press_spec: CommandSpec,
    phrase: str,
    letter: str,
) -> None:
    assert parse_spoken_letter(phrase) == (letter, len(phrase.split()))
    sequence = parse_character_sequence(phrase)
    assert isinstance(sequence, CharacterSequence)
    assert sequence.text == letter

    matches = CommandMatcher((press_spec,)).match(f"press control {phrase}")
    assert len(matches) == 1
    plan = build_plan(matches[0], press_spec, "nato-press")
    assert plan.ops == (OpKeyTap(Chord(letter, frozenset({"ctrl"}))),)


@pytest.mark.parametrize(
    ("tokens", "expected"),
    (
        ("  ALPHA  ", ("a", 1)),
        ("B", ("b", 1)),
        ("alpha bravo", ("a", 1)),
        ("x ray seven", ("x", 2)),
        (("X", "RAY", "seven"), ("x", 2)),
        (("X", "seven"), ("x", 1)),
    ),
)
def test_letter_parser_reports_the_prefix_boundary_for_other_consumers(
    tokens: str | tuple[str, ...],
    expected: tuple[str, int],
) -> None:
    assert parse_spoken_letter(tokens) == expected


def test_reviewed_see_alias_is_shared_by_spelling_and_key_presses(
    press_spec: CommandSpec,
) -> None:
    sequence = parse_character_sequence("see")

    assert parse_spoken_letter("see") == ("c", 1)
    assert isinstance(sequence, CharacterSequence)
    assert sequence.text == "c"
    matches = CommandMatcher((press_spec,)).match("press control see")
    assert len(matches) == 1
    plan = build_plan(matches[0], press_spec, "see-press")
    assert plan.ops == (OpKeyTap(Chord("c", frozenset({"ctrl"}))),)


@pytest.mark.parametrize(
    "phrase",
    ("", "[unk]", "cap alpha", "one", "underscore", "control", "alphabet", "alpha,"),
)
def test_letter_parser_does_not_admit_other_spelling_items_or_guess(phrase: str) -> None:
    assert parse_spoken_letter(phrase) is None


def test_letter_vocabulary_can_be_limited_to_available_labels() -> None:
    assert spoken_letter_vocabulary({"a", "x"}) == ("a", "alpha", "ray", "x")
    assert spoken_letter_vocabulary(set()) == ()
    assert spoken_letter_vocabulary({"enter", "1"}) == ()


def test_press_grammar_includes_nato_without_the_spelling_command(
    press_spec: CommandSpec,
) -> None:
    words = grammar_words_for_specs((press_spec,), directive_specs=())
    sources = grammar_word_sources((press_spec,), directive_specs=())
    for phrase in _NATO_PHRASES:
        for word in phrase.split():
            assert word in words
            assert sources[word] == ("key.press:keys",)
    assert sources["see"] == ("key.press:keys",)
    assert "cap" not in words
    assert "underscore" not in words
