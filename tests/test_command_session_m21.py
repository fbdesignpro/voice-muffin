# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from tests.test_command_session_m14f import one as one_m14f
from tests.test_command_session_m14f import process as process_m14f
from tests.test_command_session_m19 import (
    DeterministicLiveBackend,
    _one,
    _process,
    _simulated_backend,
)
from voice_muffin.commands.model import OpText
from voice_muffin.platform.base import EffectEvidence
from voice_muffin.recognition.quality import QualityAdapterResult
from voice_muffin.runtime.events import (
    CommandProgramOutcome,
    MixedTextConsumed,
)
from voice_muffin.runtime.mixed_text import (
    MixedTextOutcome,
    RecordingMixedTextConsumer,
)


def test_live_terminal_surfaces_share_mixed_success_receipt_and_provenance() -> None:
    outcome, events, session, _ = _process("caps on hello")
    program = _one(events, CommandProgramOutcome)
    mixed = _one(events, MixedTextConsumed)
    receipt = session.last_state_commit_receipt

    assert receipt is not None
    assert receipt.role == "mixed_success"
    assert outcome.terminal_stage == program.terminal_stage == mixed.terminal_stage == (
        "complete"
    )
    assert (
        outcome.state_transaction_id
        == program.state_transaction_id
        == mixed.state_transaction_id
        == receipt.state_transaction_id
    )
    assert (
        outcome.state_commit_disposition
        == program.state_commit_disposition
        == mixed.state_commit_disposition
        == receipt.disposition
        == "committed"
    )
    assert (
        outcome.state_commit_role
        == program.state_commit_role
        == mixed.state_commit_role
        == receipt.role
    )
    assert (
        outcome.resulting_state_epoch
        == program.resulting_state_epoch
        == mixed.resulting_state_epoch
        == receipt.resulting_epoch
        == 1
    )
    assert mixed.insertion_policy == "smart"
    assert mixed.insertion_policy_source == "endpoint"
    assert mixed.insertion_policy_rule_id is not None
    assert mixed.guideline_applied_overlays
    assert len(mixed.guideline_property_sources) == 19
    assert mixed.guideline_sentence_initial_caps is True
    assert mixed.guideline_after_terminal_punctuation is True
    assert mixed.render_status == "prepared"
    assert mixed.text_plan_part_count == 1
    assert mixed.platform_text_effects_total == 1
    assert mixed.platform_text_effects_executed == 1
    assert mixed.text_effect_evidence is EffectEvidence.INPUT_DELIVERED
    assert mixed.consumed and mixed.committed


def test_text_failure_uses_failure_bookkeeping_without_claiming_commit() -> None:
    backend = DeterministicLiveBackend(delivery="partial")
    outcome, events, session, _ = _process("caps on hello", backend=backend)
    program = _one(events, CommandProgramOutcome)
    mixed = _one(events, MixedTextConsumed)
    receipt = session.last_state_commit_receipt

    assert receipt is not None
    assert receipt.role == "failure_bookkeeping"
    assert outcome.terminal_stage == program.terminal_stage == mixed.terminal_stage == (
        "text_effect"
    )
    assert (
        outcome.primary_failure_reason
        == program.failure_reason
        == mixed.primary_failure_reason
        == "mixed_text_text_delivery_partial"
    )
    assert program.platform_effects_executed == mixed.platform_text_effects_executed == 1
    assert program.effect_evidence is mixed.text_effect_evidence
    assert mixed.state_commit_role == "failure_bookkeeping"
    assert mixed.state_commit_disposition == "committed"
    assert not mixed.consumed
    assert not mixed.committed


def test_simulated_state_receipt_is_isolated_and_never_looks_live() -> None:
    backend = _simulated_backend()
    outcome, events, session, _ = _process("caps on hello", backend=backend)
    program = _one(events, CommandProgramOutcome)
    mixed = _one(events, MixedTextConsumed)

    assert session.last_state_commit_receipt is not None
    assert (
        outcome.state_commit_role
        == program.state_commit_role
        == mixed.state_commit_role
        == session.last_state_commit_receipt.role
        == "isolated_simulation"
    )
    assert program.execution_mode == "simulated"
    assert program.text_effect_disposition == "simulated"
    assert mixed.consumed
    assert not mixed.committed


def test_render_failure_is_typed_before_text_or_directive_state_effect() -> None:
    outcome, events, session, backend = _process("numeral twenty 5")
    program = _one(events, CommandProgramOutcome)
    mixed = _one(events, MixedTextConsumed)

    assert outcome.terminal_stage == program.terminal_stage == mixed.terminal_stage == (
        "render"
    )
    assert mixed.render_status == "failed"
    assert mixed.failure_code == (
        "text_render_malformed_number_phrase_mixed_words_digits"
    )
    assert len(mixed.number_decisions) == 1
    assert mixed.number_decisions[0].source == "numeral"
    assert mixed.number_decisions[0].outcome == "rejected"
    assert mixed.number_decisions[0].text == "twenty 5"
    assert mixed.platform_text_effects_total == 0
    assert mixed.platform_text_effects_executed == 0
    assert backend.text_calls == 0
    assert session.last_state_commit_receipt is not None
    assert session.last_state_commit_receipt.role == "failure_bookkeeping"


def test_detected_numeral_repairs_to_and_delivers_two() -> None:
    outcome, events, _, backend = _process("numeral to")
    mixed = _one(events, MixedTextConsumed)

    assert outcome.status == "success"
    assert backend.plans[-1].ops == (OpText("2"),)
    assert len(mixed.number_decisions) == 1
    decision = mixed.number_decisions[0]
    assert decision.source == "numeral"
    assert decision.text == "to"
    assert decision.rendered == "2"
    assert [
        (repair.observed_token, repair.canonical_token)
        for repair in decision.repairs
    ] == [("to", "two")]


def test_success_event_retains_exact_automatic_number_decision() -> None:
    _, events, _, _ = _process("twenty twenty six")
    mixed = _one(events, MixedTextConsumed)

    assert len(mixed.number_decisions) == 1
    decision = mixed.number_decisions[0]
    assert (
        decision.source,
        decision.kind,
        decision.outcome,
        decision.reason,
        decision.text,
        decision.rendered,
        decision.token_start,
        decision.token_end,
        decision.character_start,
        decision.character_end,
    ) == (
        "automatic",
        "year",
        "converted",
        None,
        "twenty twenty six",
        "2026",
        0,
        3,
        0,
        17,
    )


def test_payload_failure_remains_primary_when_consumer_failure_is_secondary() -> None:
    consumer = RecordingMixedTextConsumer(
        outcome=MixedTextOutcome(
            "error",
            consumed=False,
            committed=False,
            details="injected persistent handoff failure",
        )
    )
    outcome, events, _, _ = process_m14f(
        bias_text="caps on [unk]",
        payload_result=QualityAdapterResult("no_text"),
        consumer=consumer,
    )
    program = one_m14f(events, CommandProgramOutcome)
    mixed = one_m14f(events, MixedTextConsumed)

    assert outcome.terminal_stage == program.terminal_stage == "payload"
    assert outcome.primary_failure_reason == program.failure_reason == (
        "quality_payload_required"
    )
    assert (
        outcome.secondary_failure_reason
        == program.secondary_failure_reason
        == mixed.secondary_failure_reason
        == "mixed_text_consumer_error"
    )
    assert mixed.primary_failure_reason == "quality_payload_required"
    assert not mixed.committed
