# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from dataclasses import replace
from pathlib import Path

import pytest

from voice_muffin.commands.loader import load_command_packs
from voice_muffin.commands.model import (
    CommandSpec,
    DictationContinuityLease,
    OpKeyTap,
    OpSelectText,
    ResolvedTextTarget,
    SelectTextRangeStep,
)
from voice_muffin.commands.resolver import CommandResolver, TextResolution
from voice_muffin.commands.slots import SlotResolutionFailure, TextSlotResolver
from voice_muffin.context.model import (
    CapabilityReport,
    ContextSnapshot,
    SelectionContext,
    SurroundingTextContext,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.devtools.export_vosk_grammar import grammar_words_for_specs
from voice_muffin.recognition.arbitration import Phase3CandidateArbitrator
from voice_muffin.recognition.model import RecognitionCandidate

ACTIVE_REF = WindowRef("test", "active")
PACKS = Path("config/commands")


def test_selection_pack_is_active_and_literal_select_all_wins() -> None:
    loaded = load_command_packs(PACKS)
    by_id = {spec.id: spec for spec in loaded.specs}

    assert not loaded.has_errors
    select = by_id["edit.select_text"]
    assert select.steps == (SelectTextRangeStep("phrase"),)
    assert select.active
    assert select.inactive_reason is None
    assert select.risk == "medium"
    assert not select.auto_release
    assert select.window_precondition
    assert select.spoken_patterns == ("select <phrase>", "select text <phrase>")
    assert select.composition.sequence_policy == "single_only"

    result = CommandResolver(loaded.specs).resolve("select all", "utt")

    assert result.plan is not None
    assert result.matches[0].command_id == "core.editing.select_all"
    assert isinstance(result.plan.ops[-1], OpKeyTap)

    assert grammar_words_for_specs((select,), directive_specs=()) == (
        "select",
        "text",
        "[unk]",
    )


def test_active_selection_contract_builds_one_guarded_exact_target_op() -> None:
    select = _active_spec("edit.select_text")
    resolver = CommandResolver(
        (select,),
        capabilities=CapabilityReport(can_select_text_range=True),
        target_context_chars=3,
    )

    result = resolver.resolve("select target", "utt", _snapshot("left target right"))

    assert result.plan is not None
    assert len(result.plan.ops) == 1
    op = result.plan.ops[0]
    assert isinstance(op, OpSelectText)
    assert isinstance(op.target, ResolvedTextTarget)
    assert op.target.match_strategy == "exact_normalized"
    assert op.target.context_before == "ft "
    assert op.target.context_after == " ri"
    assert result.plan.preconditions.expected_active_window == ACTIVE_REF
    assert result.plan.endpoint_context_id == "endpoint"
    assert result.plan.endpoint_generation == 11


def test_general_open_tail_defers_then_resolves_only_the_final_payload() -> None:
    counting = _CountingTextResolver()
    select = _active_spec("edit.select_text")
    resolver = CommandResolver(
        (select,),
        capabilities=CapabilityReport(can_select_text_range=True),
        context_slot_resolver=counting,
    )
    snapshot = _snapshot("left target right")
    candidate = _candidate("general", "select target")

    arbitration = Phase3CandidateArbitrator().resolve(
        (candidate,),
        resolver,
        "utt",
        snapshot,
    )

    assert arbitration.status == "selected"
    assert arbitration.selected is not None
    initial = arbitration.selected.resolution
    program_resolution = arbitration.selected.program_resolution
    assert initial.target_resolution_deferred
    assert initial.plan is None
    assert program_resolution is not None and program_resolution.program is not None
    assert program_resolution.program.open_tail_command is not None
    assert program_resolution.program.open_tail_command.action_plan is None
    assert counting.calls == []

    rebound, rebound_program = resolver.bind_open_tail_payload(
        initial,
        program_resolution,
        "TARGET",
        snapshot,
    )

    assert counting.calls == [("TARGET",)]
    assert rebound.plan is not None
    assert isinstance(rebound.plan.ops[0], OpSelectText)
    assert rebound.plan.ops[0].target.text == "target"
    assert rebound_program.program is not None
    assert rebound_program.program.program_id == program_resolution.program.program_id
    assert rebound_program.program.candidate_id == program_resolution.program.candidate_id
    assert rebound_program.program.payload == program_resolution.program.payload
    assert rebound_program.program.open_tail_command is not None
    assert rebound_program.program.open_tail_command.action_plan == rebound.plan
    assert isinstance(
        rebound_program.program.open_tail_command.slot_values["phrase"],
        ResolvedTextTarget,
    )


def test_missing_final_quality_phrase_is_rejected_without_general_retry() -> None:
    counting = _CountingTextResolver()
    resolver = CommandResolver(
        (_active_spec("edit.select_text"),),
        capabilities=CapabilityReport(can_select_text_range=True),
        context_slot_resolver=counting,
    )
    snapshot = _snapshot("left fallback right")
    candidate = _candidate("general", "select fallback")
    arbitration = Phase3CandidateArbitrator().resolve(
        (candidate,),
        resolver,
        "utt",
        snapshot,
    )
    assert arbitration.selected is not None
    assert arbitration.selected.program_resolution is not None

    rebound, rebound_program = resolver.bind_open_tail_payload(
        arbitration.selected.resolution,
        arbitration.selected.program_resolution,
        "missing quality phrase",
        snapshot,
    )

    assert counting.calls == [("missing", "quality", "phrase")]
    assert rebound.plan is None
    assert rebound.rejection_reason == "text_not_found"
    assert rebound.rejection_details == "text was not found in captured context"
    assert not rebound.target_resolution_deferred
    assert rebound_program.program is not None
    assert rebound_program.program.open_tail_command is not None
    assert rebound_program.program.open_tail_command.action_plan is None


@pytest.mark.parametrize(
    ("command_id", "recognized"),
    (
        ("edit.select_text", "select target"),
        ("edit.cursor_after_text", "cursor after target"),
    ),
)
def test_quality_payload_reconciles_one_cross_source_leading_to_after_exact_miss(
    command_id: str,
    recognized: str,
) -> None:
    capability = (
        CapabilityReport(can_select_text_range=True)
        if command_id == "edit.select_text"
        else CapabilityReport(can_move_caret_to_text=True)
    )
    resolver = CommandResolver(
        (_active_spec(command_id),),
        capabilities=capability,
    )
    snapshot = _snapshot("left target right")
    arbitration = Phase3CandidateArbitrator().resolve(
        (_candidate("general", recognized),),
        resolver,
        "utt-leading-to",
        snapshot,
    )
    assert arbitration.selected is not None
    assert arbitration.selected.program_resolution is not None

    rebound, _ = resolver.bind_open_tail_payload(
        arbitration.selected.resolution,
        arbitration.selected.program_resolution,
        "to target",
        snapshot,
        payload_from_quality=True,
    )

    assert rebound.plan is not None
    target = rebound.plan.ops[0].target
    assert isinstance(target, ResolvedTextTarget)
    assert target.text == "target"
    if rebound.text_target_diagnostics is not None:
        assert rebound.text_target_diagnostics.query == "target"
        assert (
            rebound.text_target_diagnostics.detail_code
            == "matched_after_quality_leading_to_repair"
        )


def test_quality_payload_keeps_leading_to_when_the_exact_phrase_exists() -> None:
    resolver = CommandResolver(
        (_active_spec("edit.cursor_after_text"),),
        capabilities=CapabilityReport(can_move_caret_to_text=True),
    )
    snapshot = _snapshot("left to target right")
    arbitration = Phase3CandidateArbitrator().resolve(
        (_candidate("general", "cursor after target"),),
        resolver,
        "utt-leading-to-exact",
        snapshot,
    )
    assert arbitration.selected is not None
    assert arbitration.selected.program_resolution is not None

    rebound, _ = resolver.bind_open_tail_payload(
        arbitration.selected.resolution,
        arbitration.selected.program_resolution,
        "to target",
        snapshot,
        payload_from_quality=True,
    )

    assert rebound.plan is not None
    target = rebound.plan.ops[0].target
    assert isinstance(target, ResolvedTextTarget)
    assert target.text == "to target"
    assert rebound.text_target_diagnostics is not None
    assert rebound.text_target_diagnostics.query == "to target"
    assert rebound.text_target_diagnostics.detail_code == "matched"


def test_quality_leading_to_is_not_removed_without_matching_fast_evidence() -> None:
    resolver = CommandResolver(
        (_active_spec("edit.select_text"),),
        capabilities=CapabilityReport(can_select_text_range=True),
    )
    snapshot = _snapshot("left target right")
    arbitration = Phase3CandidateArbitrator().resolve(
        (_candidate("general", "select fallback"),),
        resolver,
        "utt-leading-to-unconfirmed",
        snapshot,
    )
    assert arbitration.selected is not None
    assert arbitration.selected.program_resolution is not None

    rebound, _ = resolver.bind_open_tail_payload(
        arbitration.selected.resolution,
        arbitration.selected.program_resolution,
        "to target",
        snapshot,
        payload_from_quality=True,
    )

    assert rebound.plan is None
    assert rebound.rejection_reason == "text_not_found"


def test_command_bias_document_text_can_only_trigger_a_quality_payload() -> None:
    resolver = CommandResolver(
        (_active_spec("edit.select_text"),),
        capabilities=CapabilityReport(can_select_text_range=True),
    )
    snapshot = _snapshot("left target right")
    result = Phase3CandidateArbitrator().resolve(
        (
            _candidate("command_bias", "select [unk]", contains_unknown=True),
            _candidate("general", "select target"),
        ),
        resolver,
        "utt",
        snapshot,
    )

    assert result.status == "selected"
    assert result.selected_source == "general"
    bias = next(
        value for value in result.evaluations if value.candidate.source == "command_bias"
    )
    assert bias.eligible
    assert bias.ineligible_reason is None
    assert bias.quality_payload_required

    substituted = Phase3CandidateArbitrator().resolve(
        (_candidate("command_bias", "select target"),),
        resolver,
        "utt-2",
        snapshot,
    )
    assert substituted.status == "selected"
    assert substituted.selected_source == "command_bias"
    assert substituted.reason == "command_bias_free_text_quality_required"
    assert substituted.selected is not None
    assert substituted.selected.quality_payload_required
    assert substituted.selected.program_resolution is not None

    rebound, _ = resolver.bind_open_tail_payload(
        substituted.selected.resolution,
        substituted.selected.program_resolution,
        "target",
        snapshot,
        payload_from_quality=True,
    )
    assert rebound.plan is not None
    assert isinstance(rebound.plan.ops[0], OpSelectText)

    eagerly_resolved = resolver.resolve("select target", "utt-3", snapshot)
    direct_program = resolver.resolve_program(
        _candidate("command_bias", "select target"),
        "utt-3",
        snapshot,
        exact_resolution=eagerly_resolved,
    )
    assert direct_program.program is None
    assert direct_program.reason == "program_explicit_payload_requires_general"


def test_captured_selection_target_precedes_valid_continuity() -> None:
    rebound = _bind_final_target(
        "edit.select_text",
        "select target",
        "target",
        _snapshot("captured target here"),
        _lease("different retained target"),
    )

    assert rebound.plan is not None
    op = rebound.plan.ops[0]
    assert isinstance(op, OpSelectText)
    assert op.target.source == "surrounding"
    assert op.target.evidence == "captured_match"
    assert op.target.continuity_lease is None


def test_unavailable_and_truncated_left_context_fall_back_to_continuity() -> None:
    unavailable = replace(_snapshot(""), surrounding_text=None)
    truncated = replace(
        _snapshot("suffix"),
        surrounding_text=SurroundingTextContext(
            before="suffix",
            before_truncated=True,
            before_edge="contiguous",
        ),
    )

    unavailable_result = _bind_final_target(
        "edit.select_text",
        "select target",
        "target",
        unavailable,
        _lease("older target suffix"),
    )
    truncated_result = _bind_final_target(
        "edit.select_text",
        "select target",
        "target",
        truncated,
        _lease("older target suffix"),
    )

    for result, evidence in (
        (unavailable_result, "context_unavailable"),
        (truncated_result, "incomplete_left_miss"),
    ):
        assert result.plan is not None
        op = result.plan.ops[0]
        assert isinstance(op, OpSelectText)
        assert op.target.source == "dictation_continuity"
        assert op.target.evidence == evidence
        assert op.target.continuity_lease is not None


def test_complete_miss_and_overlap_contradiction_reject_continuity() -> None:
    complete = replace(
        _snapshot("older other"),
        surrounding_text=SurroundingTextContext(
            before="older other",
            before_edge="document_edge",
        ),
    )
    contradictory = replace(
        _snapshot("changed suffix"),
        surrounding_text=SurroundingTextContext(
            before="changed suffix",
            before_truncated=True,
            before_edge="contiguous",
        ),
    )

    complete_result = _bind_final_target(
        "edit.select_text",
        "select target",
        "target",
        complete,
        _lease("older other"),
    )
    contradiction_result = _bind_final_target(
        "edit.select_text",
        "select target",
        "target",
        contradictory,
        _lease("older target original suffix"),
    )

    assert complete_result.plan is None
    assert complete_result.rejection_reason == "continuity_complete_miss"
    assert contradiction_result.plan is None
    assert (
        contradiction_result.rejection_reason
        == "continuity_overlap_contradiction"
    )


def test_caret_open_tail_never_uses_selection_continuity_lease() -> None:
    snapshot = replace(_snapshot(""), surrounding_text=None)

    rebound = _bind_final_target(
        "edit.cursor_before_text",
        "cursor before target",
        "target",
        snapshot,
        _lease("retained target"),
    )

    assert rebound.plan is None
    assert rebound.rejection_reason == "context_unavailable"


class _CountingTextResolver:
    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []
        self._delegate = TextSlotResolver()

    def resolve(
        self,
        tokens: tuple[str, ...],
        snapshot: ContextSnapshot,
    ) -> ResolvedTextTarget | SlotResolutionFailure:
        self.calls.append(tokens)
        return self._delegate.resolve(tokens, snapshot)


def _active_spec(command_id: str) -> CommandSpec:
    loaded = load_command_packs(PACKS)
    spec = next(value for value in loaded.specs if value.id == command_id)
    return replace(spec, active=True, inactive_reason=None)


def _candidate(
    source: str,
    text: str,
    *,
    contains_unknown: bool = False,
) -> RecognitionCandidate:
    return RecognitionCandidate(
        source=source,  # type: ignore[arg-type]
        text=text,
        tokens=tuple(text.split()),
        contains_unknown=contains_unknown,
    )


def _bind_final_target(
    command_id: str,
    recognized: str,
    payload: str,
    snapshot: ContextSnapshot,
    lease: DictationContinuityLease,
) -> TextResolution:
    capability = (
        CapabilityReport(can_select_text_range=True)
        if command_id == "edit.select_text"
        else CapabilityReport(can_move_caret_to_text=True)
    )
    resolver = CommandResolver(
        (_active_spec(command_id),),
        capabilities=capability,
    )
    arbitration = Phase3CandidateArbitrator().resolve(
        (_candidate("general", recognized),),
        resolver,
        "utt-continuity",
        snapshot,
    )
    assert arbitration.selected is not None
    assert arbitration.selected.program_resolution is not None
    rebound, _ = resolver.bind_open_tail_payload(
        arbitration.selected.resolution,
        arbitration.selected.program_resolution,
        payload,
        snapshot,
        continuity_lease=lease,
    )
    return rebound


def _lease(tail: str) -> DictationContinuityLease:
    return DictationContinuityLease(
        chain_id="dictation-context:test",
        source_utterance_id="dictated",
        retained_tail=tail,
        expected_foreground_count=1,
        expected_keyboard_count=2,
        expected_mouse_button_count=3,
    )


def _snapshot(text: str) -> ContextSnapshot:
    anchor = len(text)
    info = WindowInfo(
        ACTIVE_REF,
        title="Editor",
        app_name="Code",
        is_active=True,
        is_visible=True,
    )
    return ContextSnapshot(
        snapshot_id="endpoint",
        environment_generation=11,
        windows=WindowCatalog(active_window=ACTIVE_REF, windows=(info,)),
        selection=SelectionContext(text="", is_collapsed=True),
        surrounding_text=SurroundingTextContext(before=text[:anchor], after=""),
    )
