# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace

from tests.test_command_session_m19 import (
    DeterministicLiveBackend,
    _one,
    _run,
    _simulated_backend,
)
from tests.test_mixed_programs import config, speech_end
from tests.test_spell_command import _candidate, _snapshot, _spell_spec
from voice_muffin.commands.model import ActionPlan, OpText
from voice_muffin.commands.resolver import CommandResolver
from voice_muffin.context.builder import CaptureOutcome
from voice_muffin.context.directive_state import DirectiveState
from voice_muffin.context.model import VoiceMuffinContext
from voice_muffin.context.state_store import StateSnapshot, StateStore
from voice_muffin.platform.base import ModifierStateEvidence
from voice_muffin.recognition.model import (
    RecognitionCandidate,
    completed_recognition_ticket,
)
from voice_muffin.runtime.events import (
    CommandMatched,
    CommandProgramResolved,
    CommandRejected,
    EffectiveInsertionContextResolved,
    MixedTextConsumed,
    PlanExecuted,
    RuntimeEvent,
)
from voice_muffin.runtime.explanation import ExplanationCollector
from voice_muffin.runtime.explanation_gui import render_gui
from voice_muffin.runtime.live_mixed_text import LiveMixedTextConsumer
from voice_muffin.runtime.mixed_text import RecordingMixedTextConsumer
from voice_muffin.runtime.session import CommandSession, _program_resolution_event


class UnknownModifierBackend(DeterministicLiveBackend):
    def read_modifier_state(self) -> ModifierStateEvidence:
        return ModifierStateEvidence("unknown")


def _live_session(
    backend: DeterministicLiveBackend | None = None,
    *,
    sink: list[RuntimeEvent] | None = None,
) -> tuple[CommandSession, DeterministicLiveBackend]:
    selected = backend or DeterministicLiveBackend()
    app_config = config()
    return (
        CommandSession(
            app_config,
            (_spell_spec(),),
            selected,
            mixed_text_consumer=LiveMixedTextConsumer(
                app_config,
                selected.info(),
            ),
            diagnostic_event_sink=(None if sink is None else sink.append),
        ),
        selected,
    )


def test_live_spell_uses_one_guarded_text_effect_with_no_modifier_ops() -> None:
    session, backend = _live_session()

    outcome, events = _run(
        session,
        "spell-live",
        "spell alpha bravo three underscore",
    )

    executed = _one(events, PlanExecuted)
    effective = _one(events, EffectiveInsertionContextResolved)
    assert outcome.status == "success"
    assert backend.text_calls == 1
    assert len(backend.plans) == 1
    assert backend.plans[0].ops == (OpText("ab3_"),)
    assert executed.platform_ops_total == 1
    assert executed.platform_ops_executed == 1
    assert executed.ops_summary == "text(<redacted length=4>)"
    assert effective.program_id
    assert effective.source == "endpoint"
    if not effective.text_redacted:
        assert effective.left_text_length == len(effective.left_text)
        assert effective.right_text_length == len(effective.right_text)
    assert events.index(effective) < events.index(executed)


def test_spell_ignores_global_pending_one_shots_but_applies_persistent_caps() -> None:
    session, backend = _live_session()

    state_outcome, _ = _run(
        session,
        "spell-state",
        "all caps on cap numeral literal",
    )
    before = session.state_store.snapshot()
    spell_outcome, _ = _run(
        session,
        "spell-with-state",
        "spell cap alpha bravo three underscore",
    )
    after = session.state_store.snapshot()

    assert state_outcome.status == "success"
    assert spell_outcome.status == "success"
    assert backend.plans[-1].ops == (OpText("AB3_"),)
    assert before.voice_muffin.directive_state == after.voice_muffin.directive_state
    assert after.voice_muffin.directive_state.caps == "upper"
    assert after.voice_muffin.directive_state.next_token_case == "capitalized"
    assert after.voice_muffin.directive_state.next_number_style == "digits"
    assert after.voice_muffin.directive_state.literal_next is True


def test_held_or_unknown_modifier_state_refuses_without_cleanup_or_text() -> None:
    held_backend = DeterministicLiveBackend()
    held_backend._held_modifiers.add("ctrl")
    held_session, _ = _live_session(held_backend)

    held_outcome, _ = _run(
        held_session,
        "spell-held",
        "spell alpha",
    )

    assert held_outcome.status == "precondition_failed"
    assert held_outcome.details.startswith("modifiers_not_neutral; held=ctrl; ")
    assert "earlier voice command" in held_outcome.details
    assert held_backend.text_calls == 0
    assert held_backend._held_modifiers == {"ctrl"}
    assert held_backend.ops == []

    unknown_backend = UnknownModifierBackend()
    unknown_session, _ = _live_session(unknown_backend)
    unknown_outcome, _ = _run(
        unknown_session,
        "spell-unknown",
        "spell alpha",
    )

    assert unknown_outcome.status == "precondition_failed"
    assert unknown_outcome.details == "modifier_state_unknown"
    assert unknown_backend.text_calls == 0
    assert unknown_backend.ops == []


# Observe-only: a password-classified target no longer refuses spell text,
# and it no longer hides ordered ids from the opted-in debug sink; ordinary
# events stay summarized by the default diagnostic policy
# (see AGENTS.md core design decision).
def test_password_target_still_spells_and_debug_sink_keeps_ordered_ids() -> None:
    backend = DeterministicLiveBackend()
    assert backend.platform_context.focus is not None
    backend.platform_context = replace(
        backend.platform_context,
        focus=replace(
            backend.platform_context.focus,
            is_password=True,
        ),
    )
    sink: list[RuntimeEvent] = []
    session, _ = _live_session(backend, sink=sink)

    outcome, events = _run(
        session,
        "spell-password",
        "spell alpha bravo three underscore",
    )

    matched = _one(events, CommandMatched)
    debug_matched = _one(sink, CommandMatched)
    effective = _one(events, EffectiveInsertionContextResolved)
    assert outcome.status == "success"
    assert backend.text_calls == 1
    assert backend.plans[0].ops == (OpText("ab3_"),)
    assert effective.is_password is True
    for value in (
        matched.slot_values["characters"],
        debug_matched.slot_values["characters"],
    ):
        assert value["kind"] == "character_sequence"
        assert value["item_count"] == 4
        assert value["output_length"] == 4
    assert matched.slot_values["characters"] == debug_matched.slot_values["characters"]
    debug_value = debug_matched.slot_values["characters"]
    assert "ordered_item_ids" in debug_value
    assert len(debug_value["ordered_item_ids"]) == 4


def test_default_spell_diagnostics_expose_counts_and_ordered_output() -> None:
    session, _ = _live_session()

    _, events = _run(
        session,
        "spell-private",
        "spell cap alpha bravo three underscore",
    )

    matched = _one(events, CommandMatched)
    safe = matched.slot_values["characters"]
    assert {key: value for key, value in safe.items()
            if key not in {"ordered_item_ids", "characters"}} == {
        "kind": "character_sequence",
        "item_count": 5,
        "character_count": 4,
        "local_modifier_count": 1,
        "letter_count": 2,
        "digit_count": 1,
        "symbol_count": 1,
        "output_length": 4,
    }
    assert safe["characters"] == ("a", "b", "3", "_")
    assert len(safe["ordered_item_ids"]) == 5


def test_simulated_and_recording_spell_never_claim_a_live_effect() -> None:
    app_config = config()
    simulated = _simulated_backend()
    simulated_session = CommandSession(
        app_config,
        (_spell_spec(),),
        simulated,
    )

    simulated_outcome, simulated_events = _run(
        simulated_session,
        "spell-simulated",
        "spell alpha",
    )
    simulated_plan = _one(simulated_events, PlanExecuted)
    assert simulated_outcome.status == "success"
    assert simulated_plan.platform_ops_executed == 1
    assert simulated.info().effect_mode == "simulated"

    recording_backend = _simulated_backend()
    recording_session = CommandSession(
        app_config,
        (_spell_spec(),),
        recording_backend,
        mixed_text_consumer=RecordingMixedTextConsumer(),
    )
    recording_outcome, recording_events = _run(
        recording_session,
        "spell-recording",
        "spell alpha",
    )
    recording_plan = _one(recording_events, PlanExecuted)
    assert recording_outcome.status == "success"
    assert recording_plan.platform_ops_total == 1
    assert recording_plan.platform_ops_executed == 0
    assert recording_backend.ops == []


def test_ordinary_backend_executor_refuses_a_guarded_intent_plan() -> None:
    resolver = CommandResolver(
        (_spell_spec(),),
        configuration_generation="m20",
    )
    resolution = resolver.resolve(
        "spell alpha",
        "bypass",
        _snapshot("bypass"),
        source_candidate_id="bypass:candidate",
    )
    assert resolution.plan is not None
    backend = _simulated_backend()

    result = backend.execute(resolution.plan)

    assert result.status == "internal_error"
    assert result.details == "guarded_text_service_required"
    assert result.executed_ops == 0


def test_spell_requires_no_quality_ticket_or_payload_wait() -> None:
    session, backend = _live_session()
    event = replace(
        speech_end(),
        utterance_id="spell-immediate",
    )

    outcome = session.process_speech_end(
        event,
        completed_recognition_ticket(
            "spell-immediate",
            "spell alpha",
        ),
    )

    assert outcome.status == "success"
    assert backend.text_calls == 1


def test_malformed_spell_remains_a_typed_refusal_through_session() -> None:
    session, backend = _live_session()

    outcome, events = _run(
        session,
        "spell-malformed-session",
        "spell cap",
    )

    resolved = _one(events, CommandProgramResolved)
    rejected = _one(events, CommandRejected)
    assert outcome.status == "rejected"
    assert outcome.primary_failure_reason == "spell_malformed"
    assert rejected.reason == "spell_malformed"
    assert resolved.status == "rejected"
    assert resolved.reason == "spell_malformed"
    assert resolved.reserved_refusal_command_id == "text.spell"
    assert resolved.reserved_refusal_detail_code == "dangling_modifier"
    assert resolved.reserved_refusal_token_count == 1
    assert resolved.reserved_refusal_item_count == 1
    assert resolved.reserved_refusal_output_count == 0
    assert backend.text_calls == 0

    collector = ExplanationCollector(retention_count=1)
    collector.start()
    try:
        assert all(collector.submit(runtime_event) for runtime_event in events)
        assert collector.flush(timeout=1)
        explanation = collector.get("spell-malformed-session")
        assert explanation is not None
        rendered = render_gui(explanation.to_gui())
        assert (
            'Command rejected: Spell — "cap" was not followed by a character'
            in rendered
        )
        assert "routing.spell.detail_code=dangling_modifier" in rendered
        assert "no command matched" not in rendered
        assert "outcome.status=rejected" in rendered
        assert "outcome.primary_failure_reason=spell_malformed" in rendered
    finally:
        assert collector.shutdown(timeout=1)


def test_malformed_spell_event_exposes_only_categorical_bounded_refusal() -> None:
    resolver = CommandResolver(
        (_spell_spec(),),
        configuration_generation="m20",
    )
    snapshot = _snapshot("spell-malformed")
    candidate = _candidate("general", "spell cap")
    resolution = resolver.resolve_program(
        candidate,
        "spell-malformed",
        snapshot,
        exact_resolution=resolver.resolve(
            candidate.text,
            "spell-malformed",
            snapshot,
            program_source=candidate.source,
            source_candidate_id=candidate.candidate_id,
        ),
    )
    resolved = _program_resolution_event(
        "spell-malformed",
        candidate,
        resolution,
    )

    assert resolved.status == "rejected"
    assert resolved.reason == "spell_malformed"
    assert resolved.reserved_refusal_command_id == "text.spell"
    assert resolved.reserved_refusal_detail_code == "dangling_modifier"
    assert resolved.reserved_refusal_token_count == 1
    assert resolved.reserved_refusal_item_count == 1
    assert resolved.reserved_refusal_output_count == 0


def _rebind_endpoint(plan: ActionPlan, endpoint_id: str) -> ActionPlan:
    """Rebase a spell plan and its intent onto a different endpoint capture."""

    intent = plan.guarded_text_intent
    assert intent is not None
    return replace(
        plan,
        endpoint_context_id=endpoint_id,
        guarded_text_intent=replace(
            intent,
            endpoint_capture_id=endpoint_id,
            identity=replace(intent.identity, endpoint_context_id=endpoint_id),
        ),
    )


def test_guarded_spell_basis_mismatches_refuse_before_any_text_effect() -> None:
    session, backend = _live_session()
    original = session._execute_guarded_spell
    observed: list[tuple[str, str, str, int]] = []

    def probe_then_execute(
        utterance_id: str,
        command_id: str,
        plan: ActionPlan,
        plan_ms: float,
        capture: CaptureOutcome,
        candidate: RecognitionCandidate | None,
    ) -> object:
        intent = plan.guarded_text_intent
        assert intent is not None
        assert candidate is not None
        variants: tuple[tuple[str, ActionPlan, RecognitionCandidate], ...] = (
            ("extra_op", replace(plan, ops=(*plan.ops, OpText("x"))), candidate),
            ("endpoint", _rebind_endpoint(plan, "other-endpoint-capture"), candidate),
            ("candidate", plan, replace(candidate, candidate_id="other:candidate")),
            (
                "configuration",
                replace(
                    plan,
                    guarded_text_intent=replace(
                        intent,
                        configuration_generation="other-generation",
                    ),
                ),
                candidate,
            ),
            (
                "state",
                replace(
                    plan,
                    guarded_text_intent=replace(
                        intent,
                        expected_state_epoch=intent.expected_state_epoch + 1,
                    ),
                ),
                candidate,
            ),
        )
        for name, mutated_plan, mutated_candidate in variants:
            refused = original(
                utterance_id,
                command_id,
                mutated_plan,
                plan_ms,
                capture,
                mutated_candidate,
            )
            observed.append(
                (
                    name,
                    refused.result.status,
                    refused.result.details,
                    refused.plan_outcome.platform_ops_executed,
                )
            )
        return original(utterance_id, command_id, plan, plan_ms, capture, candidate)

    session._execute_guarded_spell = probe_then_execute  # type: ignore[method-assign]
    outcome, _ = _run(session, "spell-basis", "spell alpha")

    assert observed == [
        ("extra_op", "precondition_failed", "invalid_semantic_plan", 0),
        ("endpoint", "precondition_failed", "guarded_spell_identity_mismatch", 0),
        ("candidate", "precondition_failed", "guarded_spell_candidate_mismatch", 0),
        (
            "configuration",
            "precondition_failed",
            "guarded_spell_configuration_mismatch",
            0,
        ),
        ("state", "precondition_failed", "guarded_spell_endpoint_state_mismatch", 0),
    ]
    assert outcome.status == "success"
    assert backend.text_calls == 1
    assert backend.ops == [OpText("a")]


def test_guarded_spell_refuses_a_stale_directive_state_basis() -> None:
    session, backend = _live_session()
    original = session._execute_guarded_spell
    captured: list[tuple[object, ...]] = []

    def record_then_execute(*args: object) -> object:
        captured.append(args)
        return original(*args)  # type: ignore[arg-type]

    session._execute_guarded_spell = record_then_execute  # type: ignore[method-assign]
    outcome, _ = _run(session, "spell-stale", "spell alpha")

    assert outcome.status == "success"
    assert backend.text_calls == 1
    assert len(captured) == 1

    replayed = original(*captured[0])  # type: ignore[arg-type]

    assert replayed.result.status == "precondition_failed"
    assert replayed.result.details == "guarded_spell_state_stale"
    assert replayed.plan_outcome.platform_ops_executed == 0
    assert backend.text_calls == 1


def test_guarded_spell_refuses_after_the_environment_generation_changes() -> None:
    session, backend = _live_session()
    original = session._execute_guarded_spell
    results: list[object] = []

    def invalidate_then_execute(*args: object) -> object:
        session._generation.increment("test_environment_change")
        execution = original(*args)  # type: ignore[arg-type]
        results.append(execution)
        return execution

    session._execute_guarded_spell = invalidate_then_execute  # type: ignore[method-assign]
    outcome, _ = _run(session, "spell-envgen", "spell alpha")

    assert len(results) == 1
    execution = results[0]
    assert execution.result.status == "precondition_failed"  # type: ignore[attr-defined]
    assert execution.result.details == "environment_generation_changed"  # type: ignore[attr-defined]
    assert outcome.status == "precondition_failed"
    assert backend.text_calls == 0
    assert backend.ops == []


def test_asleep_microphone_rejects_spell_before_the_guarded_path() -> None:
    app_config = config()
    backend = DeterministicLiveBackend()
    session = CommandSession(
        app_config,
        (_spell_spec(),),
        backend,
        mixed_text_consumer=LiveMixedTextConsumer(app_config, backend.info()),
        state_store=StateStore(
            initial_state=StateSnapshot(
                voice_muffin=VoiceMuffinContext(mic_state="asleep"),
            )
        ),
    )

    outcome, _ = _run(session, "spell-asleep", "spell alpha")

    assert outcome.status == "mic_asleep"
    assert backend.text_calls == 0
    assert backend.ops == []


def test_one_shots_cross_utterances_and_clear_only_when_applicable() -> None:
    session, backend = _live_session()

    pending_outcome, _ = _run(
        session,
        "oneshot-pending",
        "cap numeral literal",
    )
    cap_outcome, cap_events = _run(
        session,
        "oneshot-cap",
        "hello",
    )
    after_cap = session.state_store.snapshot().voice_muffin.directive_state
    literal_outcome, literal_events = _run(
        session,
        "oneshot-literal",
        "twenty five",
    )
    after_literal = session.state_store.snapshot().voice_muffin.directive_state
    numeral_outcome, numeral_events = _run(
        session,
        "oneshot-numeral",
        "twenty five",
    )
    after_numeral = session.state_store.snapshot().voice_muffin.directive_state

    assert [
        pending_outcome.status,
        cap_outcome.status,
        literal_outcome.status,
        numeral_outcome.status,
    ] == ["success"] * 4
    assert [plan.ops for plan in backend.plans] == [
        (OpText("Hello"),),
        (OpText("25"),),
        (OpText("25"),),
    ]
    assert after_cap.next_token_case is None
    assert after_cap.literal_next is False
    assert after_cap.next_number_style == "digits"
    assert after_literal == DirectiveState()
    assert after_numeral == DirectiveState()
    cap_consumed = _one(cap_events, MixedTextConsumed)
    literal_consumed = _one(literal_events, MixedTextConsumed)
    numeral_consumed = _one(numeral_events, MixedTextConsumed)
    assert cap_consumed.applicable_one_shot_slots == (
        "next_literal",
        "next_token_capitalization",
    )
    assert cap_consumed.consumed_one_shot_slots == (
        "next_literal",
        "next_token_capitalization",
    )
    assert cap_consumed.directive_state_proposed is not None
    assert cap_consumed.directive_state_after == cap_consumed.directive_state_proposed
    assert cap_consumed.literal_veto_target_kinds == ()
    assert literal_consumed.applicable_one_shot_slots == ("next_number",)
    assert literal_consumed.consumed_one_shot_slots == ("next_number",)
    assert literal_consumed.literal_veto_target_kinds == ()
    assert numeral_consumed.applicable_one_shot_slots == ()
    assert numeral_consumed.consumed_one_shot_slots == ()
    assert any(
        value.startswith("number_digits:")
        for value in literal_consumed.text_transform_ids
    )


def test_partial_or_malformed_one_shot_payload_preserves_directive_state() -> None:
    partial_backend = DeterministicLiveBackend(delivery="partial")
    partial_session, _ = _live_session(partial_backend)

    partial_outcome, partial_events = _run(
        partial_session,
        "oneshot-partial",
        "cap numeral twenty five hello",
    )

    assert partial_outcome.status == "partial_failure"
    assert partial_backend.text_calls == 1
    partial_consumed = _one(partial_events, MixedTextConsumed)
    assert partial_consumed.applicable_one_shot_slots == (
        "next_number",
        "next_token_capitalization",
    )
    assert partial_consumed.consumed_one_shot_slots == ()
    assert partial_consumed.directive_state_after == (
        partial_consumed.directive_state_before
    )
    assert (
        partial_session.state_store.snapshot().voice_muffin.directive_state
        == DirectiveState()
    )

    malformed_session, malformed_backend = _live_session()
    malformed_outcome, malformed_events = _run(
        malformed_session,
        "oneshot-malformed",
        "numeral twenty 5",
    )

    assert malformed_outcome.status != "success"
    assert malformed_backend.text_calls == 0
    assert _one(malformed_events, MixedTextConsumed).failure_code == (
        "text_render_malformed_number_phrase_mixed_words_digits"
    )
    assert (
        malformed_session.state_store.snapshot().voice_muffin.directive_state
        == DirectiveState()
    )
