# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from pathlib import Path

import pytest

from voice_muffin.commands.loader import load_command_packs
from voice_muffin.commands.matcher import CommandMatcher
from voice_muffin.commands.model import Chord, KeyStep, OpKeyTap
from voice_muffin.commands.planner import build_plan
from voice_muffin.recognition.grammar import grammar_words_for_specs

PACKS_DIR = Path(__file__).resolve().parents[1] / "config" / "commands"
FUNCTION_KEYS = (
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen", "twenty", "twenty one", "twenty two",
    "twenty three", "twenty four",
)


@pytest.mark.parametrize(("number", "word"), tuple(enumerate(FUNCTION_KEYS, 1)))
def test_every_supported_function_key_uses_one_bounded_command(number: int, word: str) -> None:
    result = load_command_packs(PACKS_DIR)
    assert not result.has_errors
    matcher = CommandMatcher(result.specs)
    command = next(spec for spec in result.specs if spec.id == "key.function")
    assert isinstance(command.steps[0], KeyStep)
    # Both recognition lanes and typed recognizer output use the same parser.
    for utterance in (f"f {word}", f"f {number}", f"F{number}"):
        matches = matcher.match(utterance)
        assert [match.command_id for match in matches] == [command.id]
        assert build_plan(matches[0], command, "utt").ops == (
            OpKeyTap(Chord(f"f{number}"), repeat=1, interval_ms=command.steps[0].interval_ms),
        )


@pytest.mark.parametrize(
    ("utterance", "key", "mods", "repeat"),
    [
        ("shift f five", "f5", {"shift"}, 1),
        ("control alt f twelve", "f12", {"ctrl", "alt"}, 1),
        ("windows f one", "f1", {"win"}, 1),
        ("control shift f twenty for", "f24", {"ctrl", "shift"}, 1),
        ("f ten repeat three", "f10", set(), 3),
        ("f twenty repeat three", "f20", set(), 3),
        ("f twenty three", "f23", set(), 1),
        ("f twenty one repeat ninety nine", "f21", set(), 99),
    ],
)
def test_function_key_modifiers_and_explicit_repeat(
    utterance: str, key: str, mods: set[str], repeat: int,
) -> None:
    result = load_command_packs(PACKS_DIR)
    command = next(spec for spec in result.specs if spec.id == "key.function")
    assert isinstance(command.steps[0], KeyStep)
    matches = CommandMatcher(result.specs).match(utterance)
    assert [match.command_id for match in matches] == [command.id]
    assert build_plan(matches[0], command, "utt").ops == (
        OpKeyTap(
            Chord(key, frozenset(mods)), repeat=repeat, interval_ms=command.steps[0].interval_ms,
        ),
    )


@pytest.mark.parametrize(
    "utterance",
    ["f zero", "f 25", "f twenty five", "F25", "f ten repeat zero",
     "f ten repeat one hundred", "f twenty five repeat three", "f ten three"],
)
def test_out_of_range_or_ambiguous_function_keys_do_not_match(utterance: str) -> None:
    result = load_command_packs(PACKS_DIR)
    assert not CommandMatcher(result.specs).match(utterance)


def test_function_key_vocabulary_and_generic_press_share_spoken_forms() -> None:
    result = load_command_packs(PACKS_DIR)
    command = next(spec for spec in result.specs if spec.id == "key.function")
    words = set(grammar_words_for_specs((command,), directive_specs=()))
    assert {"f", "thirteen", "twenty", "four", "shift", "repeat"} <= words
    assert not any(word.isdecimal() for word in words)
    assert not {f"f{number}" for number in range(1, 25)} & words
    matches = CommandMatcher(result.specs).match("press control f twenty four")
    assert [match.command_id for match in matches] == ["key.press"]
    assert matches[0].slot_values["keys"] == Chord("f24", frozenset({"ctrl"}))
