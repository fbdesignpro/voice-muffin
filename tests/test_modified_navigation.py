# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from pathlib import Path

import pytest

from voice_muffin.commands.loader import load_command_packs
from voice_muffin.commands.matcher import CommandMatcher
from voice_muffin.commands.model import Chord, CommandSpec, OpKeyTap, OpModifierUp
from voice_muffin.commands.planner import build_plan
from voice_muffin.commands.resolver import CommandResolver
from voice_muffin.context.model import ContextSnapshot
from voice_muffin.recognition.arbitration import Phase3CandidateArbitrator
from voice_muffin.recognition.model import RecognitionCandidate

PACKS_DIR = Path(__file__).resolve().parents[1] / "config" / "commands"

MODIFIED_COMMAND_ID = "core.navigation.modified"

SPOKEN_KEYS: tuple[tuple[str, str], ...] = (
    ("up", "up"),
    ("down", "down"),
    ("left", "left"),
    ("right", "right"),
    ("home", "home"),
    ("end", "end"),
    ("page up", "pgup"),
    ("page down", "pgdown"),
)
SPOKEN_MODIFIERS: tuple[tuple[str, frozenset[str]], ...] = (
    ("shift", frozenset({"shift"})),
    ("control", frozenset({"ctrl"})),
    ("control shift", frozenset({"ctrl", "shift"})),
)
MODIFIED_COMBINATIONS = tuple(
    (f"{spoken_modifier} {spoken_key}", key, mods)
    for spoken_modifier, mods in SPOKEN_MODIFIERS
    for spoken_key, key in SPOKEN_KEYS
)


def load_specs() -> tuple[CommandSpec, ...]:
    result = load_command_packs(PACKS_DIR)
    assert not result.has_errors
    return result.specs


def spec_by_id(specs: tuple[CommandSpec, ...], command_id: str) -> CommandSpec:
    return next(spec for spec in specs if spec.id == command_id)


def candidate(text: str) -> RecognitionCandidate:
    return RecognitionCandidate(
        source="general",
        text=text,
        tokens=tuple(text.split()),
        utterance_id="utt-1",
    )


def test_modified_navigation_covers_all_twenty_four_combinations() -> None:
    specs = load_specs()
    matcher = CommandMatcher(specs)
    command = spec_by_id(specs, MODIFIED_COMMAND_ID)

    assert len(MODIFIED_COMBINATIONS) == 24
    for utterance, key, mods in MODIFIED_COMBINATIONS:
        matches = matcher.match(utterance)
        assert [match.command_id for match in matches] == [MODIFIED_COMMAND_ID], utterance
        assert build_plan(matches[0], command, "utt-1").ops == (
            OpKeyTap(Chord(key=key, mods=mods), repeat=1, interval_ms=20),
        ), utterance


def test_modified_navigation_repeats_with_a_spoken_count() -> None:
    specs = load_specs()
    matcher = CommandMatcher(specs)

    matches = matcher.match("control shift right four")

    assert [match.command_id for match in matches] == [MODIFIED_COMMAND_ID]
    assert build_plan(matches[0], spec_by_id(specs, MODIFIED_COMMAND_ID), "utt-1").ops == (
        OpKeyTap(Chord(key="right", mods=frozenset({"ctrl", "shift"})), repeat=4, interval_ms=20),
    )


@pytest.mark.parametrize(
    ("utterance", "repeat"),
    [("shift tab", 1), ("shift tab eight", 8), ("shift tab 8", 8)],
)
def test_shift_tab_is_a_repeatable_sequence_safe_command(
    utterance: str,
    repeat: int,
) -> None:
    specs = load_specs()
    command_id = "core.editing.shift_tab"
    command = spec_by_id(specs, command_id)
    matches = CommandMatcher(specs).match(utterance)

    assert [match.command_id for match in matches] == [command_id]
    assert command.composition.sequence_policy == "sequence_safe"
    assert build_plan(matches[0], command, "utt-1").ops == (
        OpKeyTap(Chord(key="tab", mods=frozenset({"shift"})), repeat=repeat),
    )


def test_shift_tab_with_count_composes_with_a_following_command() -> None:
    resolution = CommandResolver(load_specs()).resolve_program(
        candidate("shift tab eight copy"),
        "utt-1",
        ContextSnapshot(snapshot_id="ctx"),
    )

    assert resolution.reason == "program_selected"
    assert resolution.program is not None
    assert [step.command_id for step in resolution.program.closed_commands] == [
        "core.editing.shift_tab",
        "core.editing.copy",
    ]
    assert resolution.program.closed_commands[0].slot_values["n"] == 8


@pytest.mark.parametrize(
    ("utterance", "repeat", "key"),
    [
        ("law", 1, "left"),
        ("law two", 2, "left"),
        ("left three words", 3, "left"),
        ("righty", 1, "right"),
        ("righty three", 3, "right"),
        ("right word", 1, "right"),
        ("right three words", 3, "right"),
    ],
)
def test_word_navigation_builds_the_expected_chord(
    utterance: str,
    repeat: int,
    key: str,
) -> None:
    specs = load_specs()
    command_id = f"core.navigation.word_{key}"
    command = spec_by_id(specs, command_id)
    matches = CommandMatcher(specs).match(utterance)

    assert [match.command_id for match in matches] == [command_id]
    assert build_plan(matches[0], command, "utt-1").ops == (
        OpKeyTap(Chord(key=key, mods=frozenset({"ctrl"})), repeat=repeat),
    )


@pytest.mark.parametrize("utterance", ["fo", "fo three"])
def test_retired_word_right_alias_no_longer_matches(utterance: str) -> None:
    matches = CommandMatcher(load_specs()).match(utterance)

    assert all(match.command_id != "core.navigation.word_right" for match in matches)


@pytest.mark.parametrize(
    ("utterance", "command_id", "key", "repeat"),
    [
        ("shift left three words", "core.navigation.select_words_left", "left", 3),
        ("shift right four words", "core.navigation.select_words_right", "right", 4),
    ],
)
def test_word_selection_is_one_sequence_safe_command(
    utterance: str,
    command_id: str,
    key: str,
    repeat: int,
) -> None:
    specs = load_specs()
    command = spec_by_id(specs, command_id)
    matches = CommandMatcher(specs).match(utterance)

    assert [match.command_id for match in matches] == [command_id]
    assert command.composition.sequence_policy == "sequence_safe"
    assert build_plan(matches[0], command, "utt-1").ops == (
        OpKeyTap(Chord(key=key, mods=frozenset({"ctrl", "shift"})), repeat=repeat),
    )


def test_logged_word_selection_candidate_wins_arbitration() -> None:
    arbitration = Phase3CandidateArbitrator().resolve(
        (
            candidate("just left three words"),
            RecognitionCandidate(
                source="command_bias",
                text="shift left three words",
                tokens=("shift", "left", "three", "words"),
                utterance_id="utt-1",
            ),
        ),
        CommandResolver(load_specs()),
        "utt-1",
        ContextSnapshot(snapshot_id="ctx"),
    )

    assert arbitration.status == "selected"
    assert arbitration.selected_source == "command_bias"
    assert arbitration.selected is not None
    assert arbitration.selected.command is not None
    assert arbitration.selected.command.id == "core.navigation.select_words_left"


def test_modified_navigation_keeps_persistent_modifiers_held() -> None:
    """auto_release: false leaves a previously held shift or ctrl in place."""

    specs = load_specs()
    command = spec_by_id(specs, MODIFIED_COMMAND_ID)
    matches = CommandMatcher(specs).match("shift down")

    assert command.auto_release is False
    assert not any(
        isinstance(op, OpModifierUp) for op in build_plan(matches[0], command, "utt-1").ops
    )


@pytest.mark.parametrize(
    "utterance",
    [
        "shift a",
        "shift enter",
        "shift delete",
        "alt home",
        "alt left",
        "windows left",
        "shift f seven",
    ],
)
def test_modified_navigation_rejects_keys_and_modifiers_it_does_not_own(utterance: str) -> None:
    matcher = CommandMatcher(load_specs())

    assert [
        match.command_id
        for match in matcher.match(utterance)
        if match.command_id == MODIFIED_COMMAND_ID
    ] == []


@pytest.mark.parametrize(
    ("utterance", "command_id"),
    [
        ("up", "core.navigation.up"),
        ("down five", "core.navigation.down"),
        ("home", "core.navigation.home"),
        ("end", "core.navigation.end"),
        ("page down", "core.navigation.page_down"),
        ("left three words", "core.navigation.word_left"),
        ("alt up", "core.navigation.alt_up"),
        ("shift f five", "key.function"),
        ("control o", "core.editing.control_o"),
        ("shift", "core.editing.hold_shift"),
        ("control", "core.editing.hold_control"),
    ],
)
def test_existing_literal_commands_keep_their_utterances(
    utterance: str,
    command_id: str,
) -> None:
    matcher = CommandMatcher(load_specs())

    assert [match.command_id for match in matcher.match(utterance)] == [command_id]


def test_press_still_reaches_chords_the_navigation_command_refuses() -> None:
    matcher = CommandMatcher(load_specs())

    match = matcher.match("press alt home")[0]

    assert match.command_id == "key.press"
    assert match.slot_values["keys"] == Chord(key="home", mods=frozenset({"alt"}))


def test_modified_navigation_composes_into_a_single_unambiguous_program() -> None:
    resolver = CommandResolver(load_specs())

    resolution = resolver.resolve_program(
        candidate("shift page down control left three"),
        "utt-1",
        ContextSnapshot(snapshot_id="ctx"),
    )

    assert resolution.reason == "program_selected"
    assert resolution.program is not None
    steps = resolution.program.closed_commands
    assert [step.command_id for step in steps] == [MODIFIED_COMMAND_ID] * 2
    assert [step.slot_values["chord"] for step in steps] == [
        Chord(key="pgdown", mods=frozenset({"shift"})),
        Chord(key="left", mods=frozenset({"ctrl"})),
    ]
    assert [step.slot_values["n"] for step in steps] == [1, 3]


def test_word_selection_composes_with_a_following_command() -> None:
    resolution = CommandResolver(load_specs()).resolve_program(
        candidate("shift left three words copy"),
        "utt-1",
        ContextSnapshot(snapshot_id="ctx"),
    )

    assert resolution.reason == "program_selected"
    assert resolution.program is not None
    assert [step.command_id for step in resolution.program.closed_commands] == [
        "core.navigation.select_words_left",
        "core.editing.copy",
    ]
