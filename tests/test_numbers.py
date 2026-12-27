# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

import pytest

from voice_muffin.commands.numbers import (
    IntegerReading,
    IntegerTokenRepair,
    integer_readings,
    parse_int_tokens,
)


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        (["0"], (0, 1)),
        (["5"], (5, 1)),
        (["25"], (25, 1)),
        (["zero"], (0, 1)),
        (["nine"], (9, 1)),
        (["ten"], (10, 1)),
        (["nineteen"], (19, 1)),
        (["twenty"], (20, 1)),
        (["twenty", "five"], (25, 2)),
        (["ninety", "nine"], (99, 2)),
        (["one", "eighty"], (180, 2)),
        (["two", "oh", "five"], (205, 3)),
        (["four", "ninety", "nine"], (499, 3)),
        (["five", "hundred"], (500, 2)),
        (["twenty", "five", "tokens"], (25, 2)),
        (["100"], (100, 1)),
        (["-1"], (-1, 1)),
        (["minus", "one"], (-1, 2)),
        (["one", "million", "five"], (1_000_005, 3)),
        (["twenty", "twenty", "six"], (2026, 3)),
    ],
)
def test_parse_int_tokens_accepts_supported_numbers(
    tokens: list[str],
    expected: tuple[int, int],
) -> None:
    assert parse_int_tokens(tokens) == expected


@pytest.mark.parametrize(
    "tokens",
    [
        [],
        ["hundred"],
        ["one-hundred"],
        ["one", "point", "five"],
        ["to"],
        ["for"],
    ],
)
def test_parse_int_tokens_rejects_unsupported_numbers(tokens: list[str]) -> None:
    assert parse_int_tokens(tokens) is None


@pytest.mark.parametrize(
    ("observed", "canonical", "value"),
    [
        ("won", "one", 1),
        ("on", "one", 1),
        ("to", "two", 2),
        ("too", "two", 2),
        ("tree", "three", 3),
        ("for", "four", 4),
        ("fore", "four", 4),
        ("ate", "eight", 8),
    ],
)
def test_integer_readings_accepts_only_reviewed_homophones(
    observed: str,
    canonical: str,
    value: int,
) -> None:
    assert integer_readings((observed,), allow_homophones=True) == (
        IntegerReading(
            value,
            1,
            (IntegerTokenRepair(0, observed, canonical),),
        ),
    )


def test_integer_readings_keeps_canonical_shorter_reading_before_repaired_compound() -> None:
    assert integer_readings(("twenty", "for", "later"), allow_homophones=True) == (
        IntegerReading(20, 1),
        IntegerReading(
            24,
            2,
            (IntegerTokenRepair(1, "for", "four"),),
        ),
    )
    assert integer_readings(("twenty", "ate"), allow_homophones=True)[-1].value == 28


def test_integer_readings_repairs_letter_o_in_compact_numbers_with_evidence() -> None:
    assert integer_readings(("three", "o", "one"), allow_homophones=True) == (
        IntegerReading(3, 1),
        IntegerReading(301, 3, (IntegerTokenRepair(1, "o", "oh"),)),
    )


def test_integer_readings_canonical_values_have_zero_cost_and_remain_normalized() -> None:
    assert integer_readings(("TWO",), allow_homophones=True) == (IntegerReading(2, 1),)
    assert integer_readings(("25",), allow_homophones=True) == (IntegerReading(25, 1),)


def test_integer_readings_can_disable_homophones_without_changing_canonical_parsing() -> None:
    assert integer_readings(("to",), allow_homophones=False) == ()
    assert integer_readings(("two",), allow_homophones=False) == (IntegerReading(2, 1),)
    assert integer_readings(("twenty", "for"), allow_homophones=False) == (
        IntegerReading(20, 1),
    )
    assert integer_readings(("three", "o", "one"), allow_homophones=False) == (
        IntegerReading(3, 1),
    )


@pytest.mark.parametrize(
    "tokens",
    [(), ("hundred",), ("one", "point", "five"), ("o",), ("o", "one")],
)
def test_integer_readings_rejects_unsupported_values(tokens: tuple[str, ...]) -> None:
    assert integer_readings(tokens, allow_homophones=True) == ()
