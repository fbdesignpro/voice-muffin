# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import pytest

from voice_muffin.commands.numbers import render_int_tokens
from voice_muffin.recognition.spoken_forms import (
    MAX_GENERATED_FORMS_PER_TOKEN,
    MAX_SPOKEN_FORM_TOKENS,
    EnUsSpokenFormProvider,
    SpokenForm,
    tokenize_context_text,
)

_DIGIT_WORDS = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
)
_TEENS = (
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS = (
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
)


def test_all_single_digits_have_one_bounded_digit_word() -> None:
    provider = EnUsSpokenFormProvider()

    for digit, word in enumerate(_DIGIT_WORDS):
        assert provider.forms_for_token(str(digit)) == (
            SpokenForm((str(digit),), "literal"),
            SpokenForm((word,), "digit_word"),
        )


def test_all_two_digit_values_have_cardinal_then_digit_sequence_forms() -> None:
    provider = EnUsSpokenFormProvider()

    for value in range(10, 100):
        digit_tokens = tuple(_DIGIT_WORDS[int(digit)] for digit in str(value))
        assert provider.forms_for_token(str(value)) == (
            SpokenForm((str(value),), "literal"),
            SpokenForm(_expected_cardinal(value), "cardinal_0_99"),
            SpokenForm(digit_tokens, "digit_sequence"),
        )

    assert render_int_tokens(40) == ("forty",)
    assert render_int_tokens(42) == ("forty", "two")


@pytest.mark.parametrize(
    ("token", "generated"),
    [
        ("007", (("zero", "zero", "seven"),)),
        ("202", (("two", "zero", "two"),)),
        ("2026", (("two", "zero", "two", "six"),)),
        ("123456", (("one", "two", "three", "four", "five", "six"),)),
        ("1234567", ()),
    ],
)
def test_leading_zero_multi_digit_and_over_six_digit_rules(
    token: str,
    generated: tuple[tuple[str, ...], ...],
) -> None:
    forms = EnUsSpokenFormProvider().forms_for_token(token)

    assert forms[0] == SpokenForm((token,), "literal")
    assert tuple(form.tokens for form in forms[1:]) == generated
    assert all(form.provenance == "digit_sequence" for form in forms[1:])


@pytest.mark.parametrize(
    ("token", "generated"),
    [
        ("m7", (("m", "seven"),)),
        ("v17", (("v", "seventeen"), ("v", "one", "seven"))),
        (
            "build42",
            (("build", "forty", "two"), ("build", "four", "two")),
        ),
        (
            "a12b34",
            (
                ("a", "twelve", "b", "thirty", "four"),
                ("a", "one", "two", "b", "three", "four"),
            ),
        ),
    ],
)
def test_embedded_letter_digit_runs_preserve_component_order(
    token: str,
    generated: tuple[tuple[str, ...], ...],
) -> None:
    forms = EnUsSpokenFormProvider().forms_for_token(token)

    assert forms[0] == SpokenForm((token,), "literal")
    assert tuple(form.tokens for form in forms[1:]) == generated
    assert all(form.provenance == "alphanumeric_split" for form in forms[1:])
    assert "em" not in {word for form in forms for word in form.tokens}


def test_normalization_punctuation_and_whitespace_are_deterministic_boundaries() -> None:
    provider = EnUsSpokenFormProvider()

    assert tokenize_context_text("  Ｍ７-target.txt  ") == ("m7", "target", "txt")
    assert tokenize_context_text("Straße") == ("strasse",)
    assert tokenize_context_text("v2.0 + 7%") == ("v2", "0", "7")
    assert tokenize_context_text("---") == ()
    assert provider.forms_for_token("---") == ()
    assert provider.forms_for_token("Ｍ７-target.txt") == (
        SpokenForm(("m7",), "literal"),
        SpokenForm(("m", "seven"), "alphanumeric_split"),
        SpokenForm(("target",), "literal"),
        SpokenForm(("txt",), "literal"),
    )
    assert provider.forms_for_token("7 7") == (
        SpokenForm(("7",), "literal"),
        SpokenForm(("seven",), "digit_word"),
    )


def test_per_token_form_and_output_token_bounds_drop_oversized_generation() -> None:
    provider = EnUsSpokenFormProvider()

    assert provider.forms_for_token("build1234567") == (
        SpokenForm(("build1234567",), "literal"),
    )
    assert provider.forms_for_token("a1b2c3d4") == (
        SpokenForm(("a1b2c3d4",), "literal"),
    )
    for token in ("7", "17", "v17", "a12b34"):
        forms = provider.forms_for_token(token)
        assert len(forms) - 1 <= MAX_GENERATED_FORMS_PER_TOKEN
        assert all(len(form.tokens) <= MAX_SPOKEN_FORM_TOKENS for form in forms)


@pytest.mark.parametrize("value", [-1_000_000_000, 1_000_000_000])
def test_reverse_cardinal_renderer_rejects_out_of_range_values(value: int) -> None:
    with pytest.raises(ValueError, match="between -999999999 and 999999999"):
        render_int_tokens(value)


def _expected_cardinal(value: int) -> tuple[str, ...]:
    if value < 20:
        return (_TEENS[value - 10],)
    tens, units = divmod(value, 10)
    return (_TENS[tens - 2],) + (() if units == 0 else (_DIGIT_WORDS[units],))
