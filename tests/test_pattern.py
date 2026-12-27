# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

import pytest

from voice_muffin.commands.model import SlotSpec
from voice_muffin.commands.pattern import (
    Alt,
    Lit,
    Opt,
    PatternValidationError,
    Seq,
    SlotRef,
    compile_pattern,
)


def slot(name: str, slot_type: str, **kwargs: object) -> SlotSpec:
    return SlotSpec(name=name, type=slot_type, **kwargs)  # type: ignore[arg-type]


def test_top_level_alternative_has_lowest_precedence() -> None:
    compiled = compile_pattern("a | b [to]", {})

    assert isinstance(compiled.ast, Alt)
    assert len(compiled.ast.options) == 2
    first, second = compiled.ast.options

    assert isinstance(first, Seq)
    assert [term.value for term in first.terms if isinstance(term, Lit)] == ["a"]

    assert isinstance(second, Seq)
    assert isinstance(second.terms[0], Lit)
    assert second.terms[0].value == "b"
    assert isinstance(second.terms[1], Opt)


def test_parenthesized_alternatives_compile() -> None:
    compiled = compile_pattern("(not equals) | (not equal) [to]", {})

    assert isinstance(compiled.ast, Alt)
    assert len(compiled.ast.options) == 2


def test_optional_trailing_dictation_is_valid() -> None:
    compiled = compile_pattern("semi [<text>]", {"text": slot("text", "dictation")})

    assert compiled.slot_names == ("text",)


def test_unknown_slot_reference_reports_pattern_and_position() -> None:
    with pytest.raises(PatternValidationError) as exc_info:
        compile_pattern("up <n>", {})

    error = exc_info.value
    assert error.pattern == "up <n>"
    assert error.position == 3
    assert "Unknown slot reference <n>" in str(error)


@pytest.mark.parametrize("slot_type", ["dictation", "open_window", "document_text"])
def test_free_text_slot_followed_by_another_term_is_rejected(slot_type: str) -> None:
    with pytest.raises(PatternValidationError, match="final term"):
        compile_pattern("say <text> now", {"text": slot("text", slot_type)})


@pytest.mark.parametrize(
    ("first_type", "second_type"),
    [
        ("dictation", "dictation"),
        ("open_window", "document_text"),
        ("document_text", "dictation"),
    ],
)
def test_two_free_text_slots_in_one_concrete_path_are_rejected(
    first_type: str,
    second_type: str,
) -> None:
    slots = {
        "one": slot("one", first_type),
        "two": slot("two", second_type),
    }

    with pytest.raises(PatternValidationError, match="At most one free-text"):
        compile_pattern("say <one> <two>", slots)


@pytest.mark.parametrize(
    "pattern",
    [
        "",
        "a |",
        "[]",
        "(a",
        "a)",
        "<>",
        "<n",
        "<n m>",
    ],
)
def test_malformed_patterns_are_rejected(pattern: str) -> None:
    with pytest.raises(PatternValidationError):
        compile_pattern(pattern, {"n": slot("n", "integer")})


def test_slot_references_are_parsed() -> None:
    compiled = compile_pattern("press <keys>", {"keys": slot("keys", "key_chord")})

    assert isinstance(compiled.ast, Seq)
    assert isinstance(compiled.ast.terms[1], SlotRef)
    assert compiled.ast.terms[1].name == "keys"
