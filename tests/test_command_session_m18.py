# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from tests.test_execution_observation_m17 import rich_backend
from tests.test_mixed_programs import config, one, process
from voice_muffin.commands.model import OpText
from voice_muffin.runtime.events import (
    CommandProgramOutcome,
    MixedTextConsumed,
)
from voice_muffin.runtime.mixed_text import RecordingMixedTextConsumer
from voice_muffin.transcription.model import (
    DirectiveOnlyStateProposal,
    TextCompileFailure,
    TextInsertionProposal,
)


def test_recording_consumer_builds_text_proposal_without_effect_or_commit() -> None:
    app_config = config()
    backend = rich_backend()
    consumer = RecordingMixedTextConsumer(
        insertion_policy=app_config.insertion_policy,
        transcription_guidelines=app_config.transcription_guidelines,
        configuration_generation=app_config.configuration_generation,
        max_render_chars=app_config.transcription.max_render_chars,
    )

    outcome, events = process(
        "all caps on hello",
        backend,
        consumer=consumer,
        app_config=app_config,
    )

    consumed = one(events, MixedTextConsumed)
    terminal = one(events, CommandProgramOutcome)
    assert outcome.status == "success"
    assert len(consumer.formatting_records) == 1
    assert len(consumer.proposal_records) == 1
    record = consumer.proposal_records[0]
    assert record.kind == "text_insertion"
    assert isinstance(record.application, TextInsertionProposal)
    assert record.application.rendered_text == "HELLO"
    assert record.application.successor_state_after_success.caps == "upper"
    assert consumed.boundary_decisions == tuple(
        (decision.side, decision.status, decision.rule_id)
        for decision in record.application.boundary_decisions
    )
    assert consumed.boundary_decision_details == tuple(
        (
            decision.side,
            decision.status,
            decision.characters,
            decision.rule_id,
        )
        for decision in record.application.boundary_decisions
    )
    assert len(consumed.boundary_decisions) == 2
    assert consumed.consumed and not consumed.committed
    assert terminal.mixed_text_consumed
    assert not terminal.mixed_text_committed
    assert not any(isinstance(op, OpText) for op in backend.ops)


def test_mixed_text_event_retains_exact_punctuation_replacements() -> None:
    app_config = config()
    backend = rich_backend()
    consumer = RecordingMixedTextConsumer(
        insertion_policy=app_config.insertion_policy,
        transcription_guidelines=app_config.transcription_guidelines,
        configuration_generation=app_config.configuration_generation,
        max_render_chars=app_config.transcription.max_render_chars,
    )

    outcome, events = process(
        "hello comma new line world",
        backend,
        consumer=consumer,
        app_config=app_config,
    )

    consumed = one(events, MixedTextConsumed)
    assert outcome.status == "success"
    assert consumed.punctuation_replacements == (
        ("spoken_punctuation:comma", "comma", ","),
        ("spoken_punctuation:new_line", "new line", "\n"),
    )


def test_recording_consumer_prepares_directive_only_variant_without_render() -> None:
    app_config = config()
    backend = rich_backend()
    consumer = RecordingMixedTextConsumer(
        insertion_policy=app_config.insertion_policy,
        transcription_guidelines=app_config.transcription_guidelines,
        configuration_generation=app_config.configuration_generation,
    )

    outcome, events = process(
        "no space",
        backend,
        consumer=consumer,
        app_config=app_config,
    )

    consumed = one(events, MixedTextConsumed)
    assert outcome.status == "success"
    assert consumer.formatting_records == ()
    assert len(consumer.proposal_records) == 1
    record = consumer.proposal_records[0]
    assert record.kind == "directive_only"
    assert isinstance(record.application, DirectiveOnlyStateProposal)
    assert record.application.successor_state.suppress_next_boundary
    assert record.plan is None
    assert consumed.consumed and not consumed.committed
    assert backend.ops == []


def test_recording_render_overflow_is_tagged_and_never_retried_or_applied() -> None:
    app_config = config()
    backend = rich_backend()
    consumer = RecordingMixedTextConsumer(
        insertion_policy=app_config.insertion_policy,
        transcription_guidelines=app_config.transcription_guidelines,
        configuration_generation=app_config.configuration_generation,
        max_render_chars=3,
    )

    outcome, events = process(
        "hello",
        backend,
        consumer=consumer,
        app_config=app_config,
    )

    consumed = one(events, MixedTextConsumed)
    assert outcome.status == "rejected"
    assert len(consumer.handoffs) == 1
    assert len(consumer.proposal_records) == 1
    record = consumer.proposal_records[0]
    assert record.kind == "compile_failure"
    assert isinstance(record.application, TextCompileFailure)
    assert record.application.code == "overflow"
    assert not consumed.consumed
    assert not consumed.committed
    assert backend.ops == []
