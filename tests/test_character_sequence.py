# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from collections import Counter

import pytest

from voice_muffin.commands.characters import (
    CHARACTER_SEQUENCE_DEFAULT_MAX_ITEMS,
    DEFAULT_CHARACTER_VOCABULARY,
    CharacterSequenceParseFailure,
    CharacterVocabularyItem,
    parse_character_sequence,
    render_character_sequence,
)
from voice_muffin.commands.model import CharacterSequence


def _parsed(text: str, **kwargs: int) -> CharacterSequence:
    result = parse_character_sequence(text, **kwargs)
    assert isinstance(result, CharacterSequence)
    return result


def test_every_letter_and_nato_alias_has_the_same_canonical_output() -> None:
    letter_items = tuple(
        value
        for value in DEFAULT_CHARACTER_VOCABULARY
        if value.stable_id.startswith("letter_")
    )

    assert len(letter_items) == 26
    for item in letter_items:
        for alias in item.spoken_patterns:
            parsed = _parsed(alias)
            assert parsed.characters == (item.output,)
            assert parsed.items[0].stable_id == item.stable_id


def test_nato_aliases_use_only_the_model_supported_spellings() -> None:
    by_id = {item.stable_id: item for item in DEFAULT_CHARACTER_VOCABULARY}

    assert by_id["letter_j"].spoken_patterns == ("j", "juliet")
    assert by_id["letter_x"].spoken_patterns == ("x", "x ray")


def test_digits_and_reviewed_symbols_map_exactly() -> None:
    items = tuple(
        value
        for value in DEFAULT_CHARACTER_VOCABULARY
        if value.stable_id.startswith(("digit_", "symbol_"))
    )

    assert len(items) == 22
    for item in items:
        for alias in item.spoken_patterns:
            assert _parsed(alias).text == item.output


def test_sequence_is_total_coverage_and_exact_concatenation() -> None:
    sequence = _parsed(
        "alpha bravo three underscore dash dot slash backslash "
        "at hash plus star colon semicolon equals"
    )

    assert sequence.text == "ab3_-./\\@#+*:;="
    assert render_character_sequence(sequence) == sequence.text
    assert Counter(value.kind for value in sequence.items) == {
        "character": 15
    }


def test_local_cap_affects_exactly_one_following_cased_character() -> None:
    sequence = _parsed("cap alpha bravo cap three cap charlie delta")

    assert render_character_sequence(sequence) == "Ab3Cd"
    assert [
        value.local_cap_applied
        for value in sequence.items
        if value.kind == "character"
    ] == [True, False, True, True, False]


def test_local_cap_is_final_after_persistent_case() -> None:
    sequence = _parsed("cap alpha bravo")

    assert render_character_sequence(sequence, persistent_caps="upper") == "AB"
    assert render_character_sequence(sequence, persistent_caps="lower") == "Ab"


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("", "missing_characters"),
        ("unknown", "unknown_item"),
        ("[unk]", "unknown_token"),
        ("cap", "dangling_modifier"),
        ("cap cap alpha", "repeated_modifier"),
    ],
)
def test_malformed_sequences_return_closed_typed_failures(
    text: str,
    code: str,
) -> None:
    result = parse_character_sequence(text)

    assert isinstance(result, CharacterSequenceParseFailure)
    assert result.code == code


def test_item_token_and_output_bounds_are_independent() -> None:
    item_bound = parse_character_sequence(
        "alpha bravo",
        max_items=1,
    )
    token_bound = parse_character_sequence(
        "x ray",
        max_tokens=1,
    )
    output_bound = parse_character_sequence(
        "alpha bravo",
        max_output_chars=1,
    )

    assert isinstance(item_bound, CharacterSequenceParseFailure)
    assert item_bound.code == "item_bound"
    assert isinstance(token_bound, CharacterSequenceParseFailure)
    assert token_bound.code == "token_bound"
    assert isinstance(output_bound, CharacterSequenceParseFailure)
    assert output_bound.code == "output_bound"
    assert CHARACTER_SEQUENCE_DEFAULT_MAX_ITEMS == 64


def test_equivalent_alias_declarations_deduplicate_deterministically() -> None:
    vocabulary = (
        CharacterVocabularyItem("later", "character", ("same",), "x"),
        CharacterVocabularyItem("earlier", "character", ("same",), "x"),
    )

    result = parse_character_sequence("same", vocabulary=vocabulary)

    assert isinstance(result, CharacterSequence)
    assert result.text == "x"
    assert result.items[0].stable_id == "earlier"


def test_non_equivalent_alias_ambiguity_rejects_the_vocabulary() -> None:
    vocabulary = (
        CharacterVocabularyItem("first", "character", ("same",), "x"),
        CharacterVocabularyItem("second", "character", ("same",), "y"),
    )

    with pytest.raises(ValueError, match="ambiguity"):
        parse_character_sequence("same", vocabulary=vocabulary)
