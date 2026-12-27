# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from pathlib import Path

import pytest

from voice_muffin.commands.loader import load_pack_file
from voice_muffin.commands.model import (
    Chord,
    CommandComposition,
    CommandSpec,
    KeyStep,
    SlotSpec,
)
from voice_muffin.commands.resolver import CommandResolver
from voice_muffin.context.model import ContextSnapshot
from voice_muffin.directives.catalog import load_default_directive_catalog
from voice_muffin.directives.matcher import DirectiveMatcher
from voice_muffin.directives.model import DirectiveHomophone, DirectiveSpec
from voice_muffin.recognition.model import RecognitionCandidate, RecognitionSource


def test_directive_matcher_uses_longest_then_priority_and_rejects_semantic_tie() -> None:
    matcher = DirectiveMatcher(
        (
            DirectiveSpec("short", ("caps",), "capitalization", "one_shot", 99),
            DirectiveSpec("long", ("caps on",), "capitalization", "persistent"),
            DirectiveSpec("low", ("tight",), "spacing", "one_shot"),
            DirectiveSpec("high", ("tight",), "spacing", "one_shot", 1),
        )
    )

    longest = matcher.match_chain("caps on hello", 0)
    priority = matcher.match_chain("tight hello", 0)

    assert longest.matched
    assert [step.directive_id for step in longest.steps] == ["long"]
    assert longest.end == 2
    assert priority.matched
    assert [step.directive_id for step in priority.steps] == ["high"]

    ambiguous = DirectiveMatcher(
        (
            DirectiveSpec("capital", ("change",), "capitalization", "one_shot"),
            DirectiveSpec("alternate", ("change",), "capitalization", "one_shot"),
        )
    ).match_chain("change now", 0)
    assert not ambiguous.matched
    assert ambiguous.reason == "directive_ambiguous"
    assert ambiguous.steps == ()


def test_directive_matcher_records_exact_and_repaired_evidence() -> None:
    catalog = load_default_directive_catalog()
    matcher = DirectiveMatcher(
        catalog.recognition_specs,
        homophones=catalog.homophones,
    )

    exact = matcher.match_chain("all caps on no caps off", 0)
    repaired = matcher.match_chain("all caps on know caps off", 0)

    assert [step.directive_id for step in exact.steps] == [
        "all_caps_on",
        "caps_off",
    ]
    assert all(not step.repairs for step in exact.steps)
    assert [step.directive_id for step in repaired.steps] == [
        "all_caps_on",
        "caps_off",
    ]
    assert not repaired.steps[0].repairs
    assert len(repaired.steps[1].repairs) == 1
    repair = repaired.steps[1].repairs[0]
    assert repair.kind == "directive_homophone"
    assert repair.directive_id == "caps_off"
    assert repair.token_span.start == 3
    assert repair.token_span.end == 4
    assert repair.observed_tokens == ("know",)
    assert repair.canonical_tokens == ("no",)


def test_starts_at_and_match_chain_share_homophone_matching() -> None:
    catalog = load_default_directive_catalog()
    matcher = DirectiveMatcher(
        catalog.recognition_specs,
        homophones=catalog.homophones,
    )
    tokens = ("up", "two", "all", "caps", "on", "know", "caps", "off")

    assert matcher.starts_at(tokens, 2)
    chain = matcher.match_chain(tokens, 2, first_step_index=1)
    assert chain.matched
    assert [step.directive_id for step in chain.steps] == [
        "all_caps_on",
        "caps_off",
    ]
    assert chain.steps[1].repairs[0].token_span.start == 5


def test_exact_match_suppresses_repaired_alternatives_at_one_boundary() -> None:
    matcher = DirectiveMatcher(
        (
            DirectiveSpec(
                "exact",
                ("know caps",),
                "capitalization",
                "persistent",
            ),
            DirectiveSpec(
                "repaired",
                ("no caps",),
                "capitalization",
                "persistent",
                99,
            ),
        ),
        homophones=(DirectiveHomophone("know", "no"),),
    )

    result = matcher.match_chain("know caps", 0)

    assert result.matched
    assert [step.directive_id for step in result.steps] == ["exact"]
    assert result.steps[0].repairs == ()


def test_repaired_phrase_cap_and_non_equivalent_tie_fail_closed() -> None:
    capped = DirectiveMatcher(
        (
            DirectiveSpec(
                "double",
                ("no no",),
                "capitalization",
                "persistent",
            ),
        ),
        homophones=(DirectiveHomophone("know", "no"),),
    ).match_chain("know know", 0)
    ambiguous = DirectiveMatcher(
        (
            DirectiveSpec(
                "first",
                ("no kaps",),
                "capitalization",
                "persistent",
            ),
            DirectiveSpec(
                "second",
                ("know caps",),
                "spacing",
                "one_shot",
            ),
        ),
        homophones=(
            DirectiveHomophone("know", "no"),
            DirectiveHomophone("kaps", "caps"),
        ),
    ).match_chain("know kaps", 0)

    assert not capped.matched
    assert capped.reason == "directive_not_found"
    assert not ambiguous.matched
    assert ambiguous.reason == "directive_ambiguous"


def test_directive_matcher_enforces_four_directive_default() -> None:
    result = DirectiveMatcher(
        load_default_directive_catalog().recognition_specs
    ).match_chain(
        "all caps on caps off no space all caps on caps off hello",
        0,
    )

    assert not result.matched
    assert result.reason == "directive_max_steps_exceeded"
    assert result.steps == ()


@pytest.mark.parametrize(
    ("text", "form", "directive_ids", "payload_span", "fallback_text"),
    [
        ("all caps on", "directive_prefix", ("all_caps_on",), None, None),
        (
            "all caps on no space",
            "directive_prefix",
            ("all_caps_on", "no_space"),
            None,
            None,
        ),
        (
            "all caps on no space hello",
            "directive_prefix_payload",
            ("all_caps_on", "no_space"),
            (5, 6),
            "hello",
        ),
        (
            "all caps on know caps off",
            "directive_prefix",
            ("all_caps_on", "caps_off"),
            None,
            None,
        ),
        (
            "all caps on hello no space up",
            "directive_prefix_payload",
            ("all_caps_on",),
            (3, 7),
            "hello no space up",
        ),
        (
            "all caps on up two",
            "directive_prefix_payload",
            ("all_caps_on",),
            (3, 5),
            "up two",
        ),
        (
            "I am caps really happy",
            "plain_payload",
            (),
            (0, 5),
            "I am caps really happy",
        ),
        (
            "up to now we have three choices",
            "plain_payload",
            (),
            (0, 7),
            "up to now we have three choices",
        ),
    ],
)
def test_classifier_declares_directive_and_plain_payload_ownership(
    text: str,
    form: str,
    directive_ids: tuple[str, ...],
    payload_span: tuple[int, int] | None,
    fallback_text: str | None,
) -> None:
    result = classify(text)

    assert result.program is not None
    program = result.program
    assert program.form == form
    assert tuple(step.directive_id for step in program.directives) == directive_ids
    assert program.requires_directive_consumer == bool(directive_ids)
    if payload_span is None:
        assert program.payload is None
    else:
        assert program.payload is not None
        assert (program.payload.token_span.start, program.payload.token_span.end) == payload_span
        assert program.payload.fallback_text == fallback_text
        assert program.payload.payload_word_span is None
        assert program.payload.recognizer_input_span is None
        assert program.payload.boundary_status == "not_computed"


def test_now_space_alias_is_scoped_to_no_space() -> None:
    alias = classify("now space cap all networking")
    unrelated = classify("now caps on heading")

    assert alias.program is not None
    assert tuple(step.directive_id for step in alias.program.directives) == (
        "no_space",
        "initial_cap_next",
    )
    assert all(not step.repairs for step in alias.program.directives)
    assert alias.program.payload is not None
    assert alias.program.payload.fallback_text == "all networking"
    assert unrelated.program is not None
    assert unrelated.program.form == "plain_payload"


def test_mixed_prefix_preserves_command_and_directive_order_and_exact_payload() -> None:
    result = classify(
        "up two right three no space caps off hello",
        navigation_specs(),
    )

    assert result.program is not None
    program = result.program
    assert program.form == "directive_prefix_payload"
    assert [step.command_id for step in program.closed_commands] == ["up", "right"]
    assert [step.index for step in program.closed_commands] == [0, 1]
    assert [(step.token_span.start, step.token_span.end) for step in program.closed_commands] == [
        (0, 2),
        (2, 4),
    ]
    assert [step.directive_id for step in program.directives] == ["no_space", "caps_off"]
    assert [step.index for step in program.directives] == [2, 3]
    assert [(step.token_span.start, step.token_span.end) for step in program.directives] == [
        (4, 6),
        (6, 8),
    ]
    assert program.payload is not None
    assert program.payload.owner == "directive_prefix"
    assert program.payload.token_span.start == 8
    assert program.payload.token_span.end == 9
    assert program.payload.fallback_text == "hello"
    assert result.directive_consumer_required
    assert not result.directive_consumer_available


def test_one_sequence_safe_command_can_precede_a_directive() -> None:
    result = classify("up two no space hello", navigation_specs())

    assert result.program is not None
    assert [step.command_id for step in result.program.closed_commands] == ["up"]
    assert [step.directive_id for step in result.program.directives] == ["no_space"]
    assert result.program.payload is not None
    assert result.program.payload.fallback_text == "hello"


def test_combined_eight_control_bound_counts_commands_and_directives() -> None:
    within = classify(
        "up up up up up up all caps on no space",
        navigation_specs(),
    )
    over = classify(
        "up up up up up up up all caps on no space",
        navigation_specs(),
    )

    assert within.program is not None
    assert within.program.control_count == 8
    assert over.program is None
    assert over.reason == "program_max_steps_exceeded"


def test_one_closed_command_before_directive_still_requires_sequence_safety() -> None:
    unsafe = CommandSpec(
        id="up",
        spoken_patterns=("up [<n>]",),
        slots={"n": SlotSpec("n", "integer", min=1, max=9, default=1)},
        steps=(KeyStep(Chord("up"), repeat_expr="{n}"),),
    )

    result = classify("up two no space hello", (unsafe,))

    assert result.program is not None
    assert result.program.form == "plain_payload"
    assert result.program.closed_commands == ()
    assert result.program.payload is not None
    assert result.program.payload.fallback_text == "up two no space hello"


def test_open_tail_exact_command_declares_only_its_registered_slot() -> None:
    formatter = CommandSpec(
        id="format.mps",
        spoken_patterns=("m p s <dictation>",),
        slots={"dictation": SlotSpec("dictation", "dictation")},
        steps=(KeyStep(Chord("space")),),
    )

    result = classify("m p s player velocity", (formatter,))

    assert result.program is not None
    program = result.program
    assert program.form == "open_tail_command_payload"
    assert program.open_tail_command is not None
    assert program.open_tail_command.command_id == "format.mps"
    assert program.open_tail_command.payload_slot_name == "dictation"
    assert program.open_tail_command.token_span.start == 0
    assert program.open_tail_command.token_span.end == 3
    assert program.payload is not None
    assert program.payload.owner == "open_tail_command"
    assert program.payload.slot_name == "dictation"
    assert program.payload.token_span.start == 3
    assert program.payload.token_span.end == 5
    assert program.payload.fallback_text == "player velocity"


def test_command_bias_cannot_own_directive_payload_but_can_own_directive_only() -> None:
    resolver = CommandResolver(())
    snapshot = ContextSnapshot(snapshot_id="ctx")

    payload = resolver.resolve_program(
        candidate("all caps on hello", source="command_bias"),
        "utt",
        snapshot,
    )
    control = resolver.resolve_program(
        candidate("all caps on", source="command_bias"),
        "utt",
        snapshot,
    )

    assert payload.program is None
    assert payload.reason == "program_explicit_payload_requires_general"
    assert control.program is not None
    assert control.program.form == "directive_prefix"


def test_command_bias_directive_payload_is_quality_required_when_enabled() -> None:
    resolver = CommandResolver(navigation_specs())
    snapshot = ContextSnapshot(snapshot_id="ctx")

    result = resolver.resolve_program(
        candidate(
            "up two all caps on no space [unk]",
            source="command_bias",
            contains_unknown=True,
        ),
        "utt",
        snapshot,
        allow_quality_required_bias_payload=True,
    )

    assert result.program is not None
    program = result.program
    assert program.form == "directive_prefix_payload"
    assert [step.command_id for step in program.closed_commands] == ["up"]
    assert [step.directive_id for step in program.directives] == [
        "all_caps_on",
        "no_space",
    ]
    assert program.payload is not None
    assert program.payload.owner == "directive_prefix"
    assert program.payload.text_policy == "quality_required"
    assert program.payload.fallback_text == "[unk]"


@pytest.mark.parametrize(
    "text",
    (
        "[unk] all caps on hello",
        "up [unk] all caps on hello",
        "caps [unk] hello",
    ),
)
def test_command_bias_unknown_before_payload_boundary_rejects(text: str) -> None:
    result = CommandResolver(navigation_specs()).resolve_program(
        candidate(text, source="command_bias", contains_unknown=True),
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
        allow_quality_required_bias_payload=True,
    )

    assert result.program is None


@pytest.mark.parametrize(
    ("text", "directive_ids", "payload_start", "fallback_text"),
    (
        (
            "all caps on no [unk] hello",
            ("all_caps_on",),
            3,
            "no [unk] hello",
        ),
        (
            "no space cap all [unk]",
            ("no_space", "initial_cap_next"),
            3,
            "all [unk]",
        ),
    ),
)
def test_command_bias_partial_directive_prefix_stays_in_quality_payload(
    text: str,
    directive_ids: tuple[str, ...],
    payload_start: int,
    fallback_text: str,
) -> None:
    result = CommandResolver(()).resolve_program(
        candidate(text, source="command_bias", contains_unknown=True),
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
        allow_quality_required_bias_payload=True,
    )

    assert result.program is not None
    assert tuple(
        step.directive_id for step in result.program.directives
    ) == directive_ids
    assert result.program.payload is not None
    assert result.program.payload.token_span.start == payload_start
    assert result.program.payload.fallback_text == fallback_text
    assert result.program.payload.text_policy == "quality_required"


def test_command_bias_known_tail_substitution_is_boundary_only() -> None:
    result = CommandResolver(()).resolve_program(
        candidate("all caps on hello", source="command_bias"),
        "utt",
        ContextSnapshot(snapshot_id="ctx"),
        allow_quality_required_bias_payload=True,
    )

    assert result.program is not None
    assert result.program.payload is not None
    assert result.program.payload.text_policy == "quality_required"
    assert result.program.payload.fallback_text == "hello"


def test_command_directive_collision_fails_at_resolver_and_pack_load(
    tmp_path: Path,
) -> None:
    collision = CommandSpec(
        id="bad.caps",
        spoken_patterns=("ALL   CAPS   ON",),
        slots={},
        steps=(KeyStep(Chord("a")),),
    )
    with pytest.raises(ValueError, match="directive/command spoken-form collision"):
        CommandResolver((collision,))

    pack = tmp_path / "collision.yaml"
    pack.write_text(
        """
schema_version: 1
category:
  id: test_1
  label: Test 1
commands:
  bad.caps:
    spoken: ["all caps on"]
    do: [{key: a}]
""",
        encoding="utf-8",
    )
    loaded = load_pack_file(pack)
    assert loaded.has_errors
    assert loaded.specs == ()
    assert "collides with directive 'all_caps_on'" in "\n".join(
        diagnostic.message for diagnostic in loaded.diagnostics
    )


def test_repaired_directive_collision_fails_at_resolver_and_pack_load(
    tmp_path: Path,
) -> None:
    collision = CommandSpec(
        id="bad.know_caps",
        spoken_patterns=("know caps off",),
        slots={},
        steps=(KeyStep(Chord("a")),),
    )
    with pytest.raises(ValueError, match="directive/command spoken-form collision"):
        CommandResolver((collision,))

    pack = tmp_path / "repair-collision.yaml"
    pack.write_text(
        """
schema_version: 1
category:
  id: test_2
  label: Test 2
commands:
  bad.know_caps:
    spoken: ["know caps off"]
    do: [{key: a}]
""",
        encoding="utf-8",
    )
    loaded = load_pack_file(pack)
    assert loaded.has_errors
    assert loaded.specs == ()
    assert "collides with directive 'caps_off'" in "\n".join(
        diagnostic.message for diagnostic in loaded.diagnostics
    )


def classify(
    text: str,
    specs: tuple[CommandSpec, ...] = (),
):  # type: ignore[no-untyped-def]
    resolver = CommandResolver(specs)
    return resolver.resolve_program(
        candidate(text),
        "utt",
        ContextSnapshot(snapshot_id="ctx", utterance_id="utt"),
    )


def candidate(
    text: str,
    *,
    source: RecognitionSource = "general",
    contains_unknown: bool = False,
) -> RecognitionCandidate:
    return RecognitionCandidate(
        source=source,
        text=text,
        tokens=tuple(text.split()),
        candidate_id=f"utt:{source}:top",
        utterance_id="utt",
        contains_unknown=contains_unknown,
    )


def navigation_specs() -> tuple[CommandSpec, ...]:
    number = SlotSpec("n", "integer", min=1, max=99, default=1)
    return (
        CommandSpec(
            id="up",
            spoken_patterns=("up [<n>]",),
            slots={"n": number},
            steps=(KeyStep(Chord("up"), repeat_expr="{n}"),),
            composition=CommandComposition("sequence_safe"),
        ),
        CommandSpec(
            id="right",
            spoken_patterns=("right [<n>]",),
            slots={"n": number},
            steps=(KeyStep(Chord("right"), repeat_expr="{n}"),),
            composition=CommandComposition("sequence_safe"),
        ),
    )
