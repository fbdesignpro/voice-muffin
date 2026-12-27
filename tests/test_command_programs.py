# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue
import time
from collections.abc import Callable
from dataclasses import replace
from itertools import product
from typing import Any

import pytest

from voice_muffin.audio.spans import SampleSpan
from voice_muffin.commands.loader import load_command_packs
from voice_muffin.commands.matcher import CommandMatcher
from voice_muffin.commands.model import (
    Chord,
    CommandComposition,
    CommandSpec,
    KeyStep,
    LastDictationVerb,
    OpKeyTap,
    OpText,
    SlotSpec,
    TokenSpan,
)
from voice_muffin.commands.program import BoundedProgramParser
from voice_muffin.commands.resolver import CommandResolver
from voice_muffin.context.model import CapabilityReport, ContextSnapshot, WindowRef
from voice_muffin.core.config import (
    ActionsConfig,
    AppConfig,
    AudioConfig,
    DebugConfig,
    EndpointingConfig,
    RecognitionConfig,
)
from voice_muffin.core.events import AudioFormat, SpeechEnd
from voice_muffin.platform.base import EffectEvidence, ExecutionResult
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.platform.effects import platform_effect_count
from voice_muffin.recognition.arbitration import Phase3CandidateArbitrator
from voice_muffin.recognition.model import (
    CandidateTiming,
    RecognitionCandidate,
    RecognizerProfile,
    TimedWord,
    completed_recognition_ticket,
)
from voice_muffin.runtime.events import (
    CommandMatched,
    CommandProgramAdmission,
    CommandProgramOutcome,
    CommandProgramResolved,
    CommandProgramStepOutcome,
)
from voice_muffin.runtime.session import CommandSession

_SHIPPED_SEQUENCE_SAFE_IDS = {
    "core.navigation.up",
    "core.navigation.down",
    "core.navigation.left",
    "core.navigation.right",
    "core.navigation.page_up",
    "core.navigation.page_down",
    "core.navigation.word_left",
    "core.navigation.word_right",
    "core.navigation.select_words_left",
    "core.navigation.select_words_right",
    "core.navigation.modified",
    "core.navigation.home",
    "core.navigation.end",
    "core.navigation.switch",
    "core.navigation.reswap",
    "core.navigation.swap",
    "core.editing.undo",
    "core.editing.redo",
    "core.editing.bold",
    "core.editing.underline",
    "core.editing.space",
    "core.editing.enter",
    "core.editing.tab",
    "core.editing.shift_tab",
    "core.editing.delete_char",
    "core.editing.backspace",
    "core.editing.delete_words",
    "core.editing.copy",
    "core.editing.cut",
    "core.editing.paste",
    "format.bullet",
    "core.editing.select_all",
    "core.navigation.escape",
    "core.navigation.save_doc",
}


def test_shipped_pack_has_only_the_audited_navigation_allowlist(tmp_path) -> None:
    import shutil

    from voice_muffin.devtools.build_release import _CONFIG_FILES

    # Load exactly the packs the release ships; private optional packs live in a subfolder.
    for path in _CONFIG_FILES:
        if path.parent.as_posix() == "config/commands":
            shutil.copy2(path, tmp_path / path.name)
    result = load_command_packs(tmp_path)

    assert not result.has_errors
    assert {
        spec.id
        for spec in result.specs
        if spec.composition.sequence_policy == "sequence_safe"
    } == _SHIPPED_SEQUENCE_SAFE_IDS


@pytest.mark.parametrize(
    ("phrase", "command_id", "verb"),
    [
        ("cap that", "text.cap_that", "cap"),
        ("capitalize that", "text.cap_that", "cap"),
        ("upper that", "text.upper_that", "upper"),
        ("all caps that", "text.upper_that", "upper"),
        ("uppercase that", "text.upper_that", "upper"),
        ("lower that", "text.lower_that", "lower"),
        ("no caps that", "text.lower_that", "lower"),
        ("lowercase that", "text.lower_that", "lower"),
        ("quote that", "text.quote_that", "quote"),
        ("snake that", "text.snake_that", "snake"),
        ("kebab that", "text.kebab_that", "kebab"),
        ("camel that", "text.camel_that", "camel"),
        ("pascal that", "text.pascal_that", "pascal"),
        ("title that", "text.title_that", "title"),
        ("delete that", "text.delete_that", "delete"),
        ("scratch that", "text.delete_that", "delete"),
    ],
)
def test_shipped_last_dictation_mutations_are_closed_commands(
    phrase: str,
    command_id: str,
    verb: LastDictationVerb,
) -> None:
    loaded = load_command_packs("config/commands")
    assert not loaded.has_errors

    resolution = CommandResolver(loaded.specs).resolve(
        phrase,
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
    )

    assert resolution.matches
    assert resolution.matches[0].command_id == command_id
    assert resolution.plan is not None
    assert resolution.plan.last_dictation_verb == verb
    assert resolution.plan.ops == ()


def test_delete_that_arbitrates_to_guarded_delete_not_delete_char() -> None:
    loaded = load_command_packs("config/commands")
    assert not loaded.has_errors
    arbitration = Phase3CandidateArbitrator().resolve(
        (
            candidate("general", "delete that"),
            candidate("command_bias", "delete that"),
        ),
        CommandResolver(loaded.specs),
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
    )

    assert arbitration.status == "selected"
    assert arbitration.selected_source == "command_bias"
    assert arbitration.selected is not None
    assert arbitration.selected.command is not None
    assert arbitration.selected.command.id == "text.delete_that"
    assert arbitration.selected.resolution.plan is not None
    assert arbitration.selected.resolution.plan.last_dictation_verb == "delete"


@pytest.mark.parametrize(
    ("utterance", "command_id"),
    [
        ("click", "core.editing.click"),
        ("left click", "core.editing.click"),
        ("double click", "core.editing.double_click"),
        ("right click", "core.editing.right_click"),
        ("write click", "core.editing.right_click"),
        ("middle click", "core.editing.middle_click"),
    ],
)
def test_shipped_in_place_clicks_win_over_the_arrow_key_chain(
    utterance: str, command_id: str
) -> None:
    # "right click" and "left click" would otherwise parse as an arrow-key step
    # plus core.editing.click and be refused as program_step_not_sequence_safe;
    # an exact whole-utterance match short-circuits program parsing instead.
    result = load_command_packs("config/commands")
    assert not result.has_errors

    resolution = CommandResolver(result.specs).resolve_program(
        candidate("command_bias", utterance, utterance_id="utt"),
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
    )

    assert resolution.reason == "exact_single_precedence"
    assert CommandMatcher(result.specs).match(utterance)[0].command_id == command_id


def test_shipped_home_and_end_alias_compose() -> None:
    result = load_command_packs("config/commands")
    assert not result.has_errors
    resolution = CommandResolver(result.specs).resolve_program(
        candidate("command_bias", "home endo", utterance_id="utt"),
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
    )

    assert resolution.reason == "program_selected"
    assert resolution.program is not None
    assert [step.command_id for step in resolution.program.closed_commands] == [
        "core.navigation.home",
        "core.navigation.end",
    ]


def test_shipped_comma_alias_routes_two_token_recognition_through_plain_payload() -> None:
    result = load_command_packs("config/commands")
    assert not result.has_errors
    resolver = CommandResolver(result.specs)

    arbitration = Phase3CandidateArbitrator().resolve(
        (
            candidate("general", "come up"),
            candidate("command_bias", "come up"),
        ),
        resolver,
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
    )

    assert arbitration.status == "selected"
    assert arbitration.reason == "general_plain_payload_preferred"
    assert arbitration.selected_source == "general"
    assert arbitration.selected is not None
    assert arbitration.selected.command is None
    assert arbitration.selected.program_resolution is not None
    assert arbitration.selected.program_resolution.reason == "plain_payload_selected"
    assert arbitration.selected.program is not None
    assert arbitration.selected.program.form == "plain_payload"
    assert arbitration.selected.program.payload is not None
    assert arbitration.selected.program.payload.fallback_text == "come up"


@pytest.mark.parametrize(
    ("general_text", "command_text", "command_id", "expected_op"),
    [
        ("new lion", "new line", "core.editing.enter", OpKeyTap(Chord("enter"))),
        ("new lion", "newline", "core.editing.enter", OpKeyTap(Chord("enter"))),
        (
            "new lion three",
            "new line three",
            "core.editing.enter",
            OpKeyTap(Chord("enter"), repeat=3),
        ),
    ],
)
def test_shipped_new_line_key_command_wins_over_misrecognized_general_text(
    general_text: str,
    command_text: str,
    command_id: str,
    expected_op: OpKeyTap,
) -> None:
    result = load_command_packs("config/commands")
    assert not result.has_errors
    resolver = CommandResolver(result.specs)

    arbitration = Phase3CandidateArbitrator().resolve(
        (
            candidate("general", general_text),
            candidate("command_bias", command_text),
        ),
        resolver,
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
    )

    assert arbitration.status == "selected"
    assert arbitration.reason == "command_bias_closed_preferred"
    assert arbitration.selected_source == "command_bias"
    assert arbitration.selected is not None
    assert arbitration.selected.command is not None
    assert arbitration.selected.command.id == command_id
    assert arbitration.selected.plan is not None
    assert arbitration.selected.plan.ops[-1] == expected_op


@pytest.mark.parametrize(
    "utterance",
    [
        "hyphen",
        "e g",
        "i e",
        "examples e g apples",
        "a term i e this",
        "well hyphen known",
        "hello new line world",
        "hello newline world",
        "new line hello",
        "hello new line",
    ],
)
def test_shipped_text_forms_route_as_plain_dictation(utterance: str) -> None:
    result = load_command_packs("config/commands")
    assert not result.has_errors

    arbitration = Phase3CandidateArbitrator().resolve(
        (
            candidate("general", utterance),
            candidate("command_bias", utterance),
        ),
        CommandResolver(result.specs),
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
    )

    assert arbitration.status == "selected"
    assert arbitration.reason == "general_plain_payload_preferred"
    assert arbitration.selected_source == "general"
    assert arbitration.selected is not None
    assert arbitration.selected.command is None
    assert arbitration.selected.program is not None
    assert arbitration.selected.program.form == "plain_payload"
    assert arbitration.selected.program.payload is not None
    assert arbitration.selected.program.payload.fallback_text == utterance


@pytest.mark.parametrize(
    ("utterance", "command_ids"),
    [
        ("undo redo", ["core.editing.undo", "core.editing.redo"]),
        (
            "law two righty",
            ["core.navigation.word_left", "core.navigation.word_right"],
        ),
        ("bold underline", ["core.editing.bold", "core.editing.underline"]),
        (
            "space enter tab",
            ["core.editing.space", "core.editing.enter", "core.editing.tab"],
        ),
        (
            "delete back del word",
            [
                "core.editing.delete_char",
                "core.editing.backspace",
                "core.editing.delete_words",
            ],
        ),
        (
            "select all copy cut paste",
            [
                "core.editing.select_all",
                "core.editing.copy",
                "core.editing.cut",
                "core.editing.paste",
            ],
        ),
        (
            "copy switch paste swap re swap",
            [
                "core.editing.copy",
                "core.navigation.switch",
                "core.editing.paste",
                "core.navigation.swap",
                "core.navigation.reswap",
            ],
        ),
        (
            "escape save doc",
            ["core.navigation.escape", "core.navigation.save_doc"],
        ),
    ],
)
def test_shipped_direct_keystroke_batch_composes(
    utterance: str,
    command_ids: list[str],
) -> None:
    result = load_command_packs("config/commands")
    assert not result.has_errors
    resolution = CommandResolver(result.specs).resolve_program(
        candidate("command_bias", utterance, utterance_id="utt"),
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
    )

    assert resolution.reason == (
        "closed_over_open_tail_preferred"
        if utterance == "select all copy cut paste"
        else "program_selected"
    )
    assert resolution.program is not None
    assert [step.command_id for step in resolution.program.closed_commands] == command_ids


def test_exact_single_has_first_refusal_and_sequence_retains_provenance() -> None:
    specs = navigation_specs()
    resolver = CommandResolver(specs)
    snapshot = ContextSnapshot(snapshot_id="ctx", utterance_id="utt")

    exact = resolver.resolve("up two", "utt", snapshot)
    exact_program = resolver.resolve_program(
        candidate("general", "up two", utterance_id="utt"),
        "utt",
        snapshot,
        exact_resolution=exact,
    )

    assert exact.lexical_match
    assert exact.plan is not None
    assert exact_program.program is None
    assert exact_program.reason == "exact_single_precedence"

    timed = timed_candidate("up two down three", utterance_id="utt")
    sequence = resolver.resolve_program(timed, "utt", snapshot)

    assert sequence.reason == "program_selected"
    assert sequence.program is not None
    program = sequence.program
    assert program.candidate_id == "utt:general:timed"
    assert program.source == "general"
    assert program.candidate_timing is timed.timing
    assert program.endpoint_context_id == "ctx"
    assert [step.command_id for step in program.closed_commands] == ["up", "down"]
    assert [(step.token_span.start, step.token_span.end) for step in program.closed_commands] == [
        (0, 2),
        (2, 4),
    ]
    assert [dict(step.slot_values) for step in program.closed_commands] == [
        {"n": 2},
        {"n": 3},
    ]
    assert all(
        step.action_plan.endpoint_context_id == "ctx"
        for step in program.closed_commands
    )
    with pytest.raises(TypeError):
        program.closed_commands[0].slot_values["n"] = 99  # type: ignore[index]


def test_exact_phrase_containing_smaller_command_words_is_never_resegmented() -> None:
    resolver = CommandResolver(
        (
            safe_spec("page-up", ("page up",), "up"),
            safe_spec("page", ("page",), "pgup"),
            safe_spec("up", ("up",), "up"),
        )
    )
    value = candidate("general", "page up")

    exact = resolver.resolve("page up", "utt", ContextSnapshot(snapshot_id="ctx"))
    program = resolver.resolve_program(
        value,
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
        exact_resolution=exact,
    )

    assert exact.matches[0].command_id == "page-up"
    assert exact.plan is not None
    assert program.program is None
    assert program.reason == "exact_single_precedence"


def test_rejected_exact_match_still_blocks_sequence_reinterpretation() -> None:
    resolver = CommandResolver(
        (
            safe_spec("up", ("up",), "up"),
            safe_spec("down", ("down",), "down"),
            CommandSpec(
                id="inactive-combined",
                spoken_patterns=("up down",),
                slots={},
                steps=(KeyStep(Chord("home")),),
                active=False,
                inactive_reason="disabled for test",
            ),
        )
    )
    snapshot = ContextSnapshot(snapshot_id="ctx")
    exact = resolver.resolve("up down", "utt", snapshot)

    program = resolver.resolve_program(
        candidate("general", "up down"),
        "utt",
        snapshot,
        exact_resolution=exact,
    )

    assert exact.lexical_match
    assert exact.plan is None
    assert exact.rejection_reason == "disabled for test"
    assert program.program is None
    assert program.reason == "exact_single_precedence"


def test_partial_control_forms_become_whole_plain_payloads_without_prefix_programs() -> None:
    specs = (
        *navigation_specs(),
        CommandSpec(
            id="format",
            spoken_patterns=("m p s <text>",),
            slots={"text": SlotSpec("text", "dictation")},
            steps=(KeyStep(Chord("space")),),
            auto_release=False,
        ),
    )
    resolver = CommandResolver(specs)
    snapshot = ContextSnapshot(snapshot_id="ctx")

    for text in (
        "up two now",
        "up two nonsense down three",
        "nonsense up two",
        "up two m p s player",
    ):
        result = resolver.resolve_program(candidate("general", text), "utt", snapshot)
        assert result.program is not None
        assert result.program.form == "plain_payload"
        assert result.program.closed_commands == ()
        assert result.program.payload is not None
        assert result.program.payload.token_span == TokenSpan(0, len(text.split()))
        assert result.program.payload.fallback_text == text

    with pytest.raises(ValueError, match="nonempty and canonical"):
        candidate("general", "")


def test_complete_single_only_segmentation_is_rejected_with_distinct_reason() -> None:
    resolver = CommandResolver(
        (
            safe_spec("up", ("up",), "up"),
            CommandSpec(
                id="copy",
                spoken_patterns=("copy",),
                slots={},
                steps=(KeyStep(Chord("c")),),
                auto_release=False,
            ),
        )
    )

    result = resolver.resolve_program(
        candidate("general", "up copy"),
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
    )

    assert result.program is None
    assert result.reason == "program_step_not_sequence_safe"
    assert "single_only" in result.rejection_details
    assert result.fatal


def test_shipped_close_window_cannot_join_a_multi_command_utterance() -> None:
    loaded = load_command_packs("config/commands")
    assert not loaded.has_errors

    result = CommandResolver(loaded.specs).resolve_program(
        candidate("command_bias", "up close window", utterance_id="utt"),
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
    )

    assert result.program is None
    assert result.reason == "program_step_not_sequence_safe"
    assert result.rejection_details == "step 1: window.close defaults to single_only"
    assert result.fatal


def test_non_equivalent_complete_segmentations_reject_and_equivalent_ones_deduplicate() -> None:
    ambiguous = CommandResolver(
        (
            safe_spec("a", ("a",), "up"),
            safe_spec("ab", ("a b",), "down"),
            safe_spec("b", ("b",), "left"),
            safe_spec("c", ("c",), "right"),
        )
    ).resolve_program(
        candidate("general", "a b c"),
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
    )

    assert ambiguous.program is None
    assert ambiguous.reason == "program_ambiguous"
    assert ambiguous.equivalence_classes == 2

    equivalent = CommandResolver(
        (
            safe_spec("first", ("a [x]",), "up"),
            safe_spec("second", ("b", "x b"), "down"),
        )
    ).resolve_program(
        candidate("general", "a x b"),
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
    )

    assert equivalent.program is not None
    assert equivalent.resolved_programs == 2
    assert equivalent.equivalence_classes == 1
    assert [step.command_id for step in equivalent.program.closed_commands] == [
        "first",
        "second",
    ]


def test_step_and_segmentation_bounds_fail_closed() -> None:
    repeated = CommandResolver((safe_spec("go", ("go",), "up"),))
    ninth = repeated.resolve_program(
        candidate("general", " ".join(["go"] * 9)),
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
    )

    assert ninth.program is None
    assert ninth.reason == "program_max_steps_exceeded"
    assert ninth.parse.minimum_complete_steps == 9

    bounded = CommandResolver(
        (
            safe_spec("first", ("a [x]",), "up"),
            safe_spec("second", ("b", "x b"), "down"),
        ),
        program_max_segmentations=1,
    ).resolve_program(
        candidate("general", "a x b"),
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
    )

    assert bounded.program is None
    assert bounded.reason == "program_segmentation_budget_exhausted"
    assert bounded.fatal


@pytest.mark.parametrize("step_count", range(2, 9))
def test_two_through_eight_fully_covered_steps_resolve(step_count: int) -> None:
    resolver = CommandResolver((safe_spec("go", ("go",), "up"),))

    result = resolver.resolve_program(
        candidate("general", " ".join(["go"] * step_count)),
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
    )

    assert result.program is not None
    assert len(result.program.closed_commands) == step_count


def test_variable_width_integer_choice_and_key_chord_slots_are_adjacent() -> None:
    resolver = CommandResolver(
        (
            safe_spec(
                "move",
                ("move <n>",),
                "up",
                slots={"n": SlotSpec("n", "integer", min=1, max=99)},
                repeat="{n}",
            ),
            safe_spec(
                "choose",
                ("choose <direction>",),
                "down",
                slots={
                    "direction": SlotSpec(
                        "direction",
                        "choice",
                        choices={"left side": "left", "right": "right"},
                    )
                },
            ),
            safe_spec(
                "press",
                ("press <keys>",),
                "{keys}",
                slots={"keys": SlotSpec("keys", "key_chord")},
            ),
        )
    )

    result = resolver.resolve_program(
        candidate(
            "general",
            "move twenty one choose left side press control zed",
        ),
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
    )

    assert result.program is not None
    steps = result.program.closed_commands
    assert [(step.token_span.start, step.token_span.end) for step in steps] == [
        (0, 3),
        (3, 6),
        (6, 9),
    ]
    assert steps[0].slot_values["n"] == 21
    assert steps[1].slot_values["direction"] == "left"
    assert steps[2].slot_values["keys"] == Chord("z", frozenset({"ctrl"}))


def test_range_alternatives_keep_existing_specificity_and_priority_rules() -> None:
    resolver = CommandResolver(
        (
            safe_spec("literal", ("open settings",), "up"),
            CommandSpec(
                id="choice",
                spoken_patterns=("open <target>",),
                slots={
                    "target": SlotSpec(
                        "target",
                        "choice",
                        choices={"settings": "settings"},
                    )
                },
                steps=(KeyStep(Chord("down")),),
                priority=100,
                auto_release=False,
                composition=CommandComposition("sequence_safe"),
            ),
            safe_spec("tail", ("tail",), "left"),
            CommandSpec(
                id="snap-low",
                spoken_patterns=("snap",),
                slots={},
                steps=(KeyStep(Chord("up")),),
                priority=1,
                auto_release=False,
                composition=CommandComposition("sequence_safe"),
            ),
            CommandSpec(
                id="snap-high",
                spoken_patterns=("snap",),
                slots={},
                steps=(KeyStep(Chord("down")),),
                priority=5,
                auto_release=False,
                composition=CommandComposition("sequence_safe"),
            ),
        )
    )

    specificity = resolver.resolve_program(
        candidate("general", "open settings tail"),
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
    )
    priority = resolver.resolve_program(
        candidate("general", "snap tail"),
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
    )

    assert specificity.program is not None
    assert specificity.program.closed_commands[0].command_id == "literal"
    assert priority.program is not None
    assert priority.program.closed_commands[0].command_id == "snap-high"


def test_command_bias_unknown_is_never_used_in_a_program() -> None:
    resolver = CommandResolver(navigation_specs())
    value = candidate("command_bias", "up down", contains_unknown=True)

    result = resolver.resolve_program(
        value,
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
    )

    assert result.program is None
    assert result.reason == "program_constrained_unknown"


def test_parser_matches_small_exhaustive_segmentation_oracle() -> None:
    specs = (
        safe_spec("a", ("a",), "up"),
        safe_spec("ab", ("a b",), "down"),
        safe_spec("b", ("b",), "left"),
    )
    parser = BoundedProgramParser(CommandMatcher(specs))
    phrases = (("a",), ("a", "b"), ("b",))

    for size in range(1, 6):
        for tokens in product(("a", "b"), repeat=size):
            expected = _oracle_segmentations(tokens, phrases)
            actual = parser.parse(tokens)
            actual_boundaries = {
                tuple(step.token_span.end for step in program.steps)
                for program in actual.programs
            }
            expected_boundaries = {
                boundaries for boundaries in expected if len(boundaries) >= 2
            }
            assert actual_boundaries == expected_boundaries


def test_sources_parse_independently_deduplicate_or_reject_conflict() -> None:
    resolver = CommandResolver(navigation_specs())
    arbitrator = Phase3CandidateArbitrator()
    snapshot = ContextSnapshot(snapshot_id="ctx")

    equivalent = arbitrator.resolve(
        (
            candidate("general", "up two down three"),
            candidate("command_bias", "up two down three"),
        ),
        resolver,
        "utt",
        snapshot,
    )
    conflict = arbitrator.resolve(
        (
            candidate("general", "up two down three"),
            candidate("command_bias", "left two right three"),
        ),
        resolver,
        "utt",
        snapshot,
    )
    no_splice = arbitrator.resolve(
        (
            candidate("general", "up two nonsense"),
            candidate("command_bias", "nonsense down three"),
        ),
        resolver,
        "utt",
        snapshot,
    )

    assert equivalent.status == "selected"
    assert equivalent.selected_source == "command_bias"
    assert equivalent.deduplicated
    assert conflict.status == "recognition_ambiguous"
    assert conflict.reason == "incompatible_actionable_programs"
    assert no_splice.status == "selected"
    assert no_splice.selected_source == "general"
    assert no_splice.selected is not None
    assert no_splice.selected.program is not None
    assert no_splice.selected.program.form == "plain_payload"


def test_command_looking_prefix_preserves_the_whole_unmatched_candidate() -> None:
    backend = DryRunBackend()
    outcome, events, _ = process_program("up two now we continue", backend)

    diagnostic = one_event(events, CommandProgramResolved)
    assert outcome.status == "unsupported"
    assert outcome.text == "up two now we continue"
    assert diagnostic.status == "selected"
    assert diagnostic.program_form == "plain_payload"
    assert diagnostic.payload_owner == "plain"
    assert (diagnostic.payload_token_start, diagnostic.payload_token_end) == (0, 5)
    assert diagnostic.reason == "plain_payload_selected"
    assert backend.plans == []
    assert backend.ops == []


@pytest.mark.parametrize(
    ("utterance", "expected_keys"),
    [
        ("new line", [("enter", 1)]),
        ("newline", [("enter", 1)]),
        ("new line new line", [("enter", 1), ("enter", 1)]),
        ("end new line tab", [("end", 1), ("enter", 1), ("tab", 1)]),
        ("newline two tab", [("enter", 2), ("tab", 1)]),
    ],
)
def test_session_executes_new_line_commands_from_command_recognizer(
    utterance: str,
    expected_keys: list[tuple[str, int]],
) -> None:
    loaded = load_command_packs("config/commands")
    assert not loaded.has_errors
    backend = DryRunBackend()
    session = CommandSession(program_config(), loaded.specs, backend)
    event = speech_end("utt")

    outcome = session.process_speech_end(
        event,
        completed_recognition_ticket(
            event.utterance_id,
            utterance,
            profile=RecognizerProfile(source="command_bias"),
        ),
    )

    assert outcome.status == "success"
    assert [
        (op.chord.key, op.repeat) for op in backend.ops if isinstance(op, OpKeyTap)
    ] == expected_keys
    assert not any(isinstance(op, OpText) for op in backend.ops)
    assert len(backend.plans) == len(expected_keys)


def test_session_executes_steps_in_order_and_reports_success() -> None:
    backend = DryRunBackend()
    outcome, events, _ = process_program("up two down three", backend)

    assert outcome.status == "success"
    assert backend.capture_call_count == 1
    assert [plan.plan_id for plan in backend.plans] == ["utt:up", "utt:down"]
    assert [op.chord.key for op in backend.ops if hasattr(op, "chord")] == ["up", "down"]
    selected = one_event(events, CommandProgramResolved)
    admission = one_event(events, CommandProgramAdmission)
    terminal = one_event(events, CommandProgramOutcome)
    assert selected.status == "selected"
    assert [step.command_id for step in selected.steps] == ["up", "down"]
    assert admission.status == "admitted"
    assert terminal.status == "success"
    assert terminal.completed_steps == 2
    assert terminal.platform_effects_executed == 2
    assert terminal.effect_evidence is EffectEvidence.NOT_APPLICABLE
    assert outcome.total_ops == 2
    assert outcome.executed_ops == 2
    assert outcome.effect_evidence is EffectEvidence.NOT_APPLICABLE


@pytest.mark.parametrize(
    ("fail_call", "expected_waits"),
    ((None, 2), (1, 0), (2, 1), (3, 2)),
)
def test_session_paces_only_between_successful_program_steps(
    fail_call: int | None,
    expected_waits: int,
) -> None:
    waits: list[float] = []

    def record_wait(seconds: float) -> bool:
        waits.append(seconds)
        return False

    backend = (
        DryRunBackend()
        if fail_call is None
        else FailingPlanBackend(fail_call=fail_call)
    )
    process_program(
        "up down left",
        backend,
        program_step_delay_ms=50,
        program_step_wait=record_wait,
    )

    assert waits == pytest.approx([0.05] * expected_waits)


def test_session_stop_during_program_step_delay_prevents_next_effect() -> None:
    waits: list[float] = []

    def request_stop(seconds: float) -> bool:
        waits.append(seconds)
        return True

    backend = DryRunBackend()
    outcome, events, _ = process_program(
        "up down left",
        backend,
        program_step_delay_ms=50,
        program_step_wait=request_stop,
    )

    terminal = one_event(events, CommandProgramOutcome)
    assert outcome.status == "cancelled"
    assert [plan.plan_id for plan in backend.plans] == ["utt:up"]
    assert waits == pytest.approx([0.05])
    assert terminal.completed_steps == 1
    assert terminal.failed_step_index == 1
    assert terminal.unstarted_steps == 1


def test_session_exact_event_reports_selected_source_and_integer_repair() -> None:
    outcome, events, _ = process_program("up to", DryRunBackend())

    matched = one_event(events, CommandMatched)
    assert outcome.status == "success"
    assert outcome.text == "up to"
    assert matched.source == "general"
    assert matched.slot_values == {"n": 2}
    assert len(matched.repairs) == 1
    assert matched.repairs[0].observed_tokens == ("to",)
    assert matched.repairs[0].canonical_tokens == ("two",)
    assert matched.repairs[0].token_span == TokenSpan(1, 2)


def test_session_program_event_reports_only_selected_step_repairs() -> None:
    outcome, events, _ = process_program("up to down tree", DryRunBackend())

    selected = one_event(events, CommandProgramResolved)
    assert outcome.status == "success"
    assert outcome.text == "up to down tree"
    assert [step.slot_values for step in selected.steps] == [{"n": 2}, {"n": 3}]
    assert [
        repair.observed_tokens
        for step in selected.steps
        for repair in step.repairs
    ] == [("to",), ("tree",)]
    assert [
        repair.canonical_tokens
        for step in selected.steps
        for repair in step.repairs
    ] == [("two",), ("three",)]


def test_all_initial_preconditions_are_checked_before_step_zero() -> None:
    backend = ThirdAdmissionFailureBackend()
    outcome, events, _ = process_program("up down left", backend)

    assert outcome.status == "precondition_failed"
    assert backend.plans == []
    assert backend.ops == []
    admission = one_event(events, CommandProgramAdmission)
    terminal = one_event(events, CommandProgramOutcome)
    assert admission.status == "rejected"
    assert admission.failed_step_index == 2
    assert terminal.status == "rejected"
    assert terminal.completed_steps == 0
    assert terminal.failed_step_index == 2
    assert terminal.unstarted_steps == 2


def test_missing_capability_rejects_the_whole_program_before_effects() -> None:
    backend = NoKeyCapabilityBackend()
    outcome, events, _ = process_program("up down", backend)

    admission = one_event(events, CommandProgramAdmission)
    assert outcome.status == "unsupported"
    assert admission.status == "rejected"
    assert admission.reason == "unsupported"
    assert backend.plans == []
    assert backend.ops == []


@pytest.mark.parametrize(
    ("fail_call", "completed", "failed", "unstarted"),
    [(1, 0, 0, 2), (2, 1, 1, 1), (3, 2, 2, 0)],
)
def test_step_failure_preserves_exact_completed_and_unstarted_counts(
    fail_call: int,
    completed: int,
    failed: int,
    unstarted: int,
) -> None:
    backend = FailingPlanBackend(fail_call=fail_call)
    outcome, events, _ = process_program("up down left", backend)

    terminal = one_event(events, CommandProgramOutcome)
    steps = [event for event in events if isinstance(event, CommandProgramStepOutcome)]
    assert outcome.status == "partial_failure"
    assert backend.execute_calls == fail_call
    assert len(backend.ops) == completed
    assert terminal.status == "partial_failure"
    assert terminal.completed_steps == completed
    assert terminal.failed_step_index == failed
    assert terminal.unstarted_steps == unstarted
    assert [step.status for step in steps] == [
        *(["success"] * completed),
        "error",
        *(["not_started_after_failure"] * unstarted),
    ]


def test_cancellation_after_first_step_never_starts_a_later_backend_plan() -> None:
    backend = StopAfterFirstBackend()
    outcome, events, _ = process_program("up down left", backend)

    terminal = one_event(events, CommandProgramOutcome)
    assert outcome.status == "cancelled"
    assert backend.execute_calls == 1
    assert terminal.status == "cancelled"
    assert terminal.completed_steps == 1
    assert terminal.failed_step_index == 1
    assert terminal.unstarted_steps == 1


def navigation_specs() -> tuple[CommandSpec, ...]:
    number = SlotSpec("n", "integer", min=1, max=99, default=1)
    return (
        safe_spec("up", ("up [<n>]",), "up", slots={"n": number}, repeat="{n}"),
        safe_spec(
            "down",
            ("down [<n>]",),
            "down",
            slots={"n": number},
            repeat="{n}",
        ),
        safe_spec(
            "left",
            ("left [<n>]",),
            "left",
            slots={"n": number},
            repeat="{n}",
        ),
        safe_spec(
            "right",
            ("right [<n>]",),
            "right",
            slots={"n": number},
            repeat="{n}",
        ),
    )


def safe_spec(
    command_id: str,
    spoken: tuple[str, ...],
    key: str,
    *,
    slots: dict[str, SlotSpec] | None = None,
    repeat: int | str | None = None,
) -> CommandSpec:
    chord: Chord | str = key if key.startswith("{") else Chord(key)
    return CommandSpec(
        id=command_id,
        spoken_patterns=spoken,
        slots=slots or {},
        steps=(KeyStep(chord, repeat_expr=repeat),),
        auto_release=False,
        composition=CommandComposition("sequence_safe"),
    )


def candidate(
    source: str,
    text: str,
    *,
    utterance_id: str = "",
    contains_unknown: bool = False,
) -> RecognitionCandidate:
    return RecognitionCandidate(
        source=source,  # type: ignore[arg-type]
        text=text,
        tokens=tuple(text.split()),
        utterance_id=utterance_id,
        contains_unknown=contains_unknown,
    )


def timed_candidate(text: str, *, utterance_id: str) -> RecognitionCandidate:
    tokens = tuple(text.split())
    words = tuple(
        TimedWord(token, token, SampleSpan(index * 100, (index + 1) * 100))
        for index, token in enumerate(tokens)
    )
    timing = CandidateTiming(utterance_id, "general", 16000, words, True)
    return RecognitionCandidate(
        source="general",
        text=text,
        tokens=tokens,
        candidate_id=f"{utterance_id}:general:timed",
        utterance_id=utterance_id,
        timing=timing,
    )


def _oracle_segmentations(
    tokens: tuple[str, ...],
    phrases: tuple[tuple[str, ...], ...],
) -> set[tuple[int, ...]]:
    results: set[tuple[int, ...]] = set()

    def visit(start: int, boundaries: tuple[int, ...]) -> None:
        if start == len(tokens):
            results.add(boundaries)
            return
        for phrase in phrases:
            end = start + len(phrase)
            if tokens[start:end] == phrase:
                visit(end, (*boundaries, end))

    visit(0, ())
    return results


def process_program(
    text: str,
    backend: DryRunBackend,
    *,
    program_step_delay_ms: int = 0,
    program_step_wait: Callable[[float], bool] | None = None,
) -> tuple[Any, list[object], CommandSession]:
    session = CommandSession(
        program_config(program_step_delay_ms=program_step_delay_ms),
        navigation_specs(),
        backend,
        program_step_wait=program_step_wait,
    )
    event = speech_end("utt")
    outcome = session.process_speech_end(
        event,
        completed_recognition_ticket(event.utterance_id, text),
    )
    return outcome, drain(session), session


def program_config(*, program_step_delay_ms: int = 0) -> AppConfig:
    return AppConfig(
        audio=AudioConfig(),
        endpointing=EndpointingConfig(),
        debug=DebugConfig(),
        recognition=RecognitionConfig(),
        actions=ActionsConfig(
            program_step_delay_ms=program_step_delay_ms,
        ),
    )


def speech_end(utterance_id: str) -> SpeechEnd:
    now = time.monotonic()
    return SpeechEnd(
        utterance_id,
        now,
        now + 0.01,
        b"\0\0" * 160,
        AudioFormat(16000, 1, 2),
        "end_silence",
    )


def drain(session: CommandSession) -> list[object]:
    values: list[object] = []
    while True:
        try:
            values.append(session.events.get_nowait())
        except queue.Empty:
            return values


def one_event(events: list[object], event_type: type[Any]) -> Any:
    values = [event for event in events if isinstance(event, event_type)]
    assert len(values) == 1
    return values[0]


class FailingPlanBackend(DryRunBackend):
    def __init__(self, *, fail_call: int) -> None:
        super().__init__()
        self.fail_call = fail_call
        self.execute_calls = 0

    def execute(self, plan: Any, cancel: Any = None) -> ExecutionResult:
        self.execute_calls += 1
        if self.execute_calls == self.fail_call:
            self.plans.append(plan)
            return ExecutionResult(
                "error",
                "injected step failure",
                executed_ops=0,
                total_ops=platform_effect_count(plan.ops),
            )
        return super().execute(plan, cancel)


class StopAfterFirstBackend(DryRunBackend):
    def __init__(self) -> None:
        super().__init__()
        self.execute_calls = 0

    def execute(self, plan: Any, cancel: Any = None) -> ExecutionResult:
        self.execute_calls += 1
        result = super().execute(plan, cancel)
        if self.execute_calls == 1 and cancel is not None:
            cancel.set()
        return result


class ThirdAdmissionFailureBackend(DryRunBackend):
    def __init__(self) -> None:
        super().__init__()
        self.foreground_reads = 0

    def read_foreground_stamp(self) -> WindowRef | None:
        self.foreground_reads += 1
        if self.foreground_reads == 3:
            return WindowRef("dryrun", "different-window")
        return super().read_foreground_stamp()


class NoKeyCapabilityBackend(DryRunBackend):
    def info(self) -> Any:
        return replace(
            super().info(),
            capabilities=CapabilityReport(),
        )
