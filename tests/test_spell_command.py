# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from voice_muffin.commands.loader import load_command_packs
from voice_muffin.commands.matcher import CommandMatcher
from voice_muffin.commands.model import (
    CharacterSequence,
    Chord,
    CommandSpec,
    InsertCharactersStep,
    KeyStep,
    OpText,
)
from voice_muffin.commands.resolver import CommandResolver
from voice_muffin.context.model import ContextSnapshot
from voice_muffin.directives.catalog import load_default_directive_catalog
from voice_muffin.recognition.arbitration import Phase3CandidateArbitrator
from voice_muffin.recognition.model import RecognitionCandidate


def _spell_spec():
    loaded = load_command_packs(
        "config/commands",
        directive_catalog=load_default_directive_catalog(),
    )
    assert not loaded.has_errors
    return next(value for value in loaded.specs if value.id == "text.spell")


def _snapshot(utterance_id: str = "spell") -> ContextSnapshot:
    return ContextSnapshot(
        snapshot_id=f"{utterance_id}:endpoint",
        utterance_id=utterance_id,
        environment_generation=20,
    )


def _candidate(source: str, text: str) -> RecognitionCandidate:
    return RecognitionCandidate(
        source=source,  # type: ignore[arg-type]
        text=text,
        tokens=tuple(text.split()),
        bias_vocabulary_mode=("command" if source == "command_bias" else None),
    )


def test_shipped_spell_command_is_closed_single_only_and_auto_release_false() -> None:
    spec = _spell_spec()

    assert spec.spoken_patterns == ("spell <characters>",)
    assert spec.auto_release is False
    assert spec.composition.sequence_policy == "single_only"
    assert spec.window_precondition is True
    assert tuple(spec.slots) == ("characters",)
    assert spec.slots["characters"].type == "character_sequence"
    assert spec.slots["characters"].max_items == 64
    assert spec.steps == (InsertCharactersStep("characters", True),)


def test_spell_match_binds_one_typed_total_coverage_sequence() -> None:
    matches = CommandMatcher((_spell_spec(),)).match(
        "spell alpha bravo three underscore"
    )

    assert len(matches) == 1
    sequence = matches[0].slot_values["characters"]
    assert isinstance(sequence, CharacterSequence)
    assert sequence.text == "ab3_"
    assert len(sequence.items) == 4


def test_spell_resolution_plans_exactly_one_guarded_text_op() -> None:
    spec = _spell_spec()
    resolver = CommandResolver(
        (spec,),
        configuration_generation="m20",
    )

    resolution = resolver.resolve(
        "spell cap alpha bravo",
        "spell",
        _snapshot(),
        program_source="general",
        source_candidate_id="spell:candidate",
    )

    assert resolution.matches
    assert resolution.plan is not None
    assert resolution.plan.ops == (OpText("Ab"),)
    assert resolution.plan.guarded_text_intent is not None
    assert resolution.plan.guarded_text_intent.purpose == "spell"
    assert resolution.plan.guarded_text_intent.modifier_policy == "require_neutral"
    assert resolution.plan.guarded_text_intent.configuration_generation == "m20"


def test_every_invalid_exact_spell_prefix_is_a_terminal_typed_refusal() -> None:
    resolver = CommandResolver((_spell_spec(),), configuration_generation="m20")
    snapshot = _snapshot("bad")

    for text, detail in (
        ("spell", "missing_characters"),
        ("spell mystery", "unknown_item"),
        ("spell [unk]", "unknown_token"),
        ("spell cap", "dangling_modifier"),
        ("spell cap cap alpha", "repeated_modifier"),
    ):
        candidate = _candidate("general", text)
        exact = resolver.resolve(
            text,
            "bad",
            snapshot,
            program_source="general",
            source_candidate_id="bad:candidate",
        )
        program = resolver.resolve_program(
            candidate,
            "bad",
            snapshot,
            exact_resolution=exact,
        )

        assert program.program is None
        assert program.reason == "spell_malformed"
        assert program.terminal_control_refusal
        assert program.reserved_refusal is not None
        assert program.reserved_refusal.detail_code == detail


def test_unplannable_spell_refuses_without_impersonating_a_vocabulary_failure() -> None:
    resolver = CommandResolver((_spell_spec(),), configuration_generation="m20")
    candidate = _candidate("general", "spell alpha bravo")
    unplannable = resolver.resolve("spell alpha bravo", "unplanned", None)
    assert unplannable.matches
    assert unplannable.plan is None

    program = resolver.resolve_program(
        candidate,
        "unplanned",
        _snapshot("unplanned"),
        exact_resolution=unplannable,
    )

    assert program.program is None
    assert program.reason == "spell_malformed"
    assert program.terminal_control_refusal
    assert program.reserved_refusal is not None
    assert program.reserved_refusal.detail_code == "plan_unavailable"
    assert program.reserved_refusal.token_count == 2
    assert program.reserved_refusal.item_count == 2
    assert program.reserved_refusal.output_count == 2
    assert "unknown_item" not in program.rejection_details


def test_malformed_spell_refusal_outranks_other_source_plain_payload() -> None:
    resolver = CommandResolver((_spell_spec(),), configuration_generation="m20")
    result = Phase3CandidateArbitrator().resolve(
        (
            _candidate("general", "ordinary words"),
            _candidate("command_bias", "spell cap"),
        ),
        resolver,
        "cross-source",
        _snapshot("cross-source"),
    )

    assert result.status == "program_rejected"
    assert result.reason == "spell_malformed"
    assert result.selected_source == "command_bias"
    assert result.selected is not None
    assert result.selected.terminal_control_refusal


def test_exact_spell_supersedes_other_source_reserved_spell_refusal() -> None:
    resolver = CommandResolver((_spell_spec(),), configuration_generation="m20")
    result = Phase3CandidateArbitrator().resolve(
        (
            _candidate("general", "spell kappa alpha bravo"),
            _candidate("command_bias", "spell cap alpha bravo"),
        ),
        resolver,
        "same-reserved-command",
        _snapshot("same-reserved-command"),
    )

    assert result.status == "selected"
    assert result.reason == "command_bias_closed_preferred"
    assert result.selected_source == "command_bias"
    assert result.selected is not None
    assert result.selected.plan is not None
    assert result.selected.plan.ops == (OpText("Ab"),)
    general = next(
        value for value in result.evaluations if value.candidate.source == "general"
    )
    assert general.terminal_control_refusal
    assert general.program_resolution is not None
    assert general.program_resolution.reserved_refusal is not None
    assert general.program_resolution.reserved_refusal.detail_code == "unknown_item"


def test_reserved_spell_refusal_still_outranks_unrelated_exact_control() -> None:
    unrelated = CommandSpec(
        id="navigation.up",
        spoken_patterns=("up",),
        slots={},
        steps=(KeyStep(Chord(key="up")),),
        auto_release=False,
    )
    resolver = CommandResolver(
        (_spell_spec(), unrelated),
        configuration_generation="m20",
    )
    result = Phase3CandidateArbitrator().resolve(
        (
            _candidate("general", "spell kappa alpha bravo"),
            _candidate("command_bias", "up"),
        ),
        resolver,
        "unrelated-command",
        _snapshot("unrelated-command"),
    )

    assert result.status == "program_rejected"
    assert result.reason == "spell_malformed"
    assert result.selected_source == "general"
    assert result.selected is not None
    assert result.selected.terminal_control_refusal


def test_non_spell_prefix_remains_an_ordinary_plain_payload() -> None:
    resolver = CommandResolver((_spell_spec(),), configuration_generation="m20")
    candidate = _candidate("general", "spelling alpha")
    snapshot = _snapshot("plain")
    program = resolver.resolve_program(
        candidate,
        "plain",
        snapshot,
        exact_resolution=resolver.resolve(
            candidate.text,
            "plain",
            snapshot,
            source_candidate_id="plain:candidate",
        ),
    )

    assert program.program is not None
    assert program.program.form == "plain_payload"
    assert program.reserved_refusal is None


def test_cap_spell_alpha_is_directive_payload_not_a_composed_spell() -> None:
    resolver = CommandResolver((_spell_spec(),), configuration_generation="m20")
    candidate = _candidate("general", "cap spell alpha")
    snapshot = _snapshot("directive")
    exact = resolver.resolve(
        candidate.text,
        "directive",
        snapshot,
        source_candidate_id="directive:candidate",
    )
    program = resolver.resolve_program(
        candidate,
        "directive",
        snapshot,
        exact_resolution=exact,
    )

    assert program.program is not None
    assert program.program.form == "directive_prefix_payload"
    assert [value.directive_id for value in program.program.directives] == [
        "initial_cap_next"
    ]
    assert program.program.payload is not None
    assert program.program.payload.fallback_text == "spell alpha"
