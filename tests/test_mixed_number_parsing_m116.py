# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import pytest

from tests.m18_helpers import render_case
from voice_muffin.number_parsing import (
    NumberParse,
    parse_number_candidates,
    parse_number_tokens,
)
from voice_muffin.transcription.model import TextInsertionProposal
from voice_muffin.transcription.numbers import (
    CanonicalNumberPhrase,
    MalformedNumberPhrase,
    scan_number_phrases,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "3 point 5",
            NumberParse(
                kind="decimal",
                tokens_consumed=3,
                negative=False,
                integer_digits="3",
                fraction_digits="5",
                source_is_digits=False,
            ),
        ),
        (
            "3 point five",
            NumberParse(
                kind="decimal",
                tokens_consumed=3,
                negative=False,
                integer_digits="3",
                fraction_digits="5",
                source_is_digits=False,
            ),
        ),
        (
            "3 point one five",
            NumberParse(
                kind="decimal",
                tokens_consumed=4,
                negative=False,
                integer_digits="3",
                fraction_digits="15",
                source_is_digits=False,
            ),
        ),
        (
            "3 point 05",
            NumberParse(
                kind="decimal",
                tokens_consumed=3,
                negative=False,
                integer_digits="3",
                fraction_digits="05",
                source_is_digits=False,
            ),
        ),
    ],
)
def test_digit_leading_decimals_are_canonical(
    text: str,
    expected: NumberParse,
) -> None:
    assert parse_number_tokens(text.split()) == expected


@pytest.mark.parametrize(
    ("digit_text", "spoken_text"),
    [
        ("3 point five", "three point five"),
        ("3 point one five", "three point one five"),
    ],
)
def test_digit_leading_spoken_fractions_match_fully_spoken_values(
    digit_text: str,
    spoken_text: str,
) -> None:
    assert parse_number_tokens(digit_text.split()) == parse_number_tokens(
        spoken_text.split()
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "3 hundred",
            NumberParse(
                kind="cardinal",
                tokens_consumed=2,
                negative=False,
                integer_digits="300",
                source_is_digits=False,
            ),
        ),
        (
            "3 million",
            NumberParse(
                kind="cardinal",
                tokens_consumed=2,
                negative=False,
                integer_digits="3000000",
                source_is_digits=False,
            ),
        ),
        (
            "100 thousand",
            NumberParse(
                kind="cardinal",
                tokens_consumed=2,
                negative=False,
                integer_digits="100000",
                source_is_digits=False,
            ),
        ),
        (
            "minus 3 million",
            NumberParse(
                kind="cardinal",
                tokens_consumed=3,
                negative=True,
                integer_digits="3000000",
                source_is_digits=False,
            ),
        ),
        (
            "negative 100 thousand",
            NumberParse(
                kind="cardinal",
                tokens_consumed=3,
                negative=True,
                integer_digits="100000",
                source_is_digits=False,
            ),
        ),
    ],
)
def test_digit_token_plus_one_scale_is_canonical(
    text: str,
    expected: NumberParse,
) -> None:
    assert parse_number_tokens(text.split()) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "minus 3",
            NumberParse("cardinal", 2, True, "3", source_is_digits=False),
        ),
        (
            "negative 3",
            NumberParse("cardinal", 2, True, "3", source_is_digits=False),
        ),
        (
            "minus 3 point 5",
            NumberParse("decimal", 4, True, "3", "5", False),
        ),
        (
            "three point 5",
            NumberParse("decimal", 3, False, "3", "5", False),
        ),
        (
            "3",
            NumberParse("cardinal", 1, False, "3", source_is_digits=True),
        ),
        (
            "-3",
            NumberParse("cardinal", 1, True, "3", source_is_digits=True),
        ),
        (
            "1994",
            NumberParse("cardinal", 1, False, "1994", source_is_digits=True),
        ),
    ],
)
def test_existing_mixed_and_standalone_digit_parses_are_unchanged(
    text: str,
    expected: NumberParse,
) -> None:
    assert parse_number_tokens(text.split()) == expected


def test_configured_maximum_scale_still_bounds_promoted_compositions() -> None:
    candidates = parse_number_candidates(
        ("3", "million"),
        maximum_scale="thousand",
    )

    assert all(value.tokens_consumed != 2 for value in candidates)


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("1500 million", "out_of_range"),
        ("3 point 1234567890123", "fraction_too_long"),
        ("3 5", "ambiguous"),
        ("3 30", "ambiguous"),
        ("one hundred 5", "mixed_words_digits"),
        ("3 hundred and five", "mixed_words_digits"),
        ("3 million five", "mixed_words_digits"),
        ("3 million point 5", "mixed_words_digits"),
        ("3 point 5 5", "mixed_words_digits"),
    ],
)
def test_non_promoted_mixed_envelopes_remain_atomic(
    text: str,
    code: str,
) -> None:
    scanned = scan_number_phrases(text)

    assert len(scanned) == 1
    phrase = scanned[0]
    assert isinstance(phrase, MalformedNumberPhrase)
    assert phrase.code == code
    assert (phrase.token_start, phrase.token_end) == (0, len(text.split()))
    assert (phrase.character_start, phrase.character_end) == (0, len(text))


@pytest.mark.parametrize(
    ("source", "kind", "integer_digits", "fraction_digits"),
    [
        ("3 point 05", "decimal", "3", "05"),
        ("3 million", "cardinal", "3000000", None),
        ("minus 3 million", "cardinal", "3000000", None),
    ],
)
def test_promoted_scanner_spans_select_the_exact_original_text(
    source: str,
    kind: str,
    integer_digits: str,
    fraction_digits: str | None,
) -> None:
    text = f"before {source} after"
    scanned = scan_number_phrases(text)

    assert len(scanned) == 1
    phrase = scanned[0]
    assert isinstance(phrase, CanonicalNumberPhrase)
    assert phrase.parse.kind == kind
    assert phrase.parse.integer_digits == integer_digits
    assert phrase.parse.fraction_digits == fraction_digits
    assert phrase.parse.source_is_digits is False
    assert phrase.token_start == 1
    assert phrase.token_end == 1 + len(source.split())
    assert text[phrase.character_start : phrase.character_end] == source


@pytest.mark.parametrize(
    ("text", "rendered"),
    [
        ("3 point 5", "3.5"),
        ("3 hundred", "300"),
        ("3 million", "3,000,000"),
        ("100 thousand", "100,000"),
        ("minus 3 million", "-3,000,000"),
    ],
)
def test_promoted_shapes_flow_through_automatic_number_rendering(
    text: str,
    rendered: str,
) -> None:
    result = render_case(text).result

    assert isinstance(result, TextInsertionProposal)
    assert result.rendered_text == rendered
    assert len(result.number_decisions) == 1
    decision = result.number_decisions[0]
    assert decision.source == "automatic"
    assert decision.outcome == "converted"
    assert decision.reason is None


def test_adjacent_time_digits_keep_the_accepted_preserved_result() -> None:
    result = render_case("3 30").result

    assert isinstance(result, TextInsertionProposal)
    assert result.rendered_text == "3 30"
    assert len(result.number_decisions) == 1
    decision = result.number_decisions[0]
    assert decision.kind == "malformed"
    assert decision.outcome == "skipped"
    assert decision.reason == "ambiguous"
