# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from tests.test_command_session_m14f import (
    command_specs as m14f_command_specs,
)
from tests.test_command_session_m14f import config as m14f_config
from tests.test_command_session_m14f import (
    process as process_m14f,
)
from tests.test_execution_observation_m17 import (
    docs_degraded_backend,
    rich_backend,
    sheets_backend,
)
from tests.test_mixed_programs import config, one, process
from voice_muffin.commands.model import OpText
from voice_muffin.context.directive_state import DirectiveState
from voice_muffin.recognition.quality import QualityAdapterResult
from voice_muffin.runtime.events import (
    CommandProgramAdmission,
    CommandProgramOutcome,
    ExecutionObservationCaptured,
    MixedTextConsumed,
)
from voice_muffin.runtime.mixed_text import RecordingMixedTextConsumer


def test_configured_m17_recorder_resolves_after_exact_fresh_observation() -> None:
    app_config = config()
    backend = rich_backend()
    consumer = RecordingMixedTextConsumer(
        insertion_policy=app_config.insertion_policy,
        transcription_guidelines=app_config.transcription_guidelines,
        configuration_generation=app_config.configuration_generation,
    )

    outcome, events = process(
        "up two no space hello",
        backend,
        consumer=consumer,
        app_config=app_config,
    )

    admission = one(events, CommandProgramAdmission)
    observed = one(events, ExecutionObservationCaptured)
    consumed = one(events, MixedTextConsumed)
    terminal = one(events, CommandProgramOutcome)
    assert outcome.status == "success"
    assert admission.execution_observation_required
    assert {
        "windows.active_window",
        "focus.owner_window",
        "focus.is_password",
        "focus.is_editable",
    } <= set(admission.required_observation_fields)
    assert observed.status == "captured"
    assert observed.required_fields
    assert observed.advisory_fields
    assert observed.unavailable_required_fields == ()
    assert len(consumer.formatting_records) == 1
    record = consumer.formatting_records[0]
    assert record.insertion_policy.name == "smart"
    assert (
        record.insertion_policy.matched_rule_id
        == "markdown-in-code-editor"
    )
    assert record.insertion_policy.used_observation
    assert record.guidelines.directive_overlay.suppress_next_boundary
    assert "directive-state" in record.guidelines.applied_overlays
    assert record.guidelines.identity is consumer.handoffs[0].identity
    assert consumed.consumed and not consumed.committed
    assert terminal.mixed_text_consumed
    assert not terminal.mixed_text_committed
    assert not any(isinstance(op, OpText) for op in backend.ops)


def test_sheets_observation_event_exposes_override_hint() -> None:
    app_config = config()
    backend = sheets_backend()
    consumer = RecordingMixedTextConsumer(
        insertion_policy=app_config.insertion_policy,
        transcription_guidelines=app_config.transcription_guidelines,
        configuration_generation=app_config.configuration_generation,
    )

    outcome, events = process(
        "up two no space hello",
        backend,
        consumer=consumer,
        app_config=app_config,
    )

    observed = one(events, ExecutionObservationCaptured)
    assert outcome.status == "success"
    assert observed.status == "captured"
    assert [hint.id for hint in observed.hints] == [
        "gridcell_keyboard_editable",
        "gridcell_fresh_entry",
    ]


def test_docs_degraded_observation_event_exposes_hint() -> None:
    app_config = config()
    backend = docs_degraded_backend()
    consumer = RecordingMixedTextConsumer(
        insertion_policy=app_config.insertion_policy,
        transcription_guidelines=app_config.transcription_guidelines,
        configuration_generation=app_config.configuration_generation,
    )

    outcome, events = process(
        "up two no space hello",
        backend,
        consumer=consumer,
        app_config=app_config,
    )

    observed = one(events, ExecutionObservationCaptured)
    assert outcome.status == "success"
    assert observed.status == "captured_degraded"
    assert [hint.id for hint in observed.hints] == [
        "docs_braille_off_or_empty"
    ]


def test_m17_directive_only_requests_no_platform_observation_or_commit() -> None:
    app_config = config()
    backend = rich_backend()
    consumer = RecordingMixedTextConsumer(
        insertion_policy=app_config.insertion_policy,
        transcription_guidelines=app_config.transcription_guidelines,
        configuration_generation=app_config.configuration_generation,
    )

    outcome, events = process(
        "all caps on no space",
        backend,
        consumer=consumer,
        app_config=app_config,
    )

    admission = one(events, CommandProgramAdmission)
    consumed = one(events, MixedTextConsumed)
    terminal = one(events, CommandProgramOutcome)
    assert outcome.status == "success"
    assert not admission.execution_observation_required
    assert not any(
        isinstance(event, ExecutionObservationCaptured)
        for event in events
    )
    assert consumer.formatting_records == ()
    assert consumed.transition_proposed
    assert not consumed.committed
    assert terminal.observation_status == "not_required"
    assert not terminal.mixed_text_committed
    assert backend.ops == []
    assert consumer.handoffs[0].endpoint_context.voice_muffin.directive_state == (
        DirectiveState()
    )


def test_m17_persistent_payload_failure_skips_fresh_target_capture() -> None:
    app_config = m14f_config()
    consumer = RecordingMixedTextConsumer(
        insertion_policy=app_config.insertion_policy,
        transcription_guidelines=app_config.transcription_guidelines,
        configuration_generation=app_config.configuration_generation,
    )

    outcome, events, backend, _ = process_m14f(
        bias_text="up all caps on no space [unk]",
        payload_result=QualityAdapterResult("no_text"),
        consumer=consumer,
        specs=m14f_command_specs("up"),
        app_config=app_config,
    )

    assert outcome.status == "partial_failure"
    admission = one(events, CommandProgramAdmission)
    assert admission.execution_observation_required
    assert "windows.active_window" in admission.required_observation_fields
    assert not any(
        isinstance(event, ExecutionObservationCaptured)
        for event in events
    )
    assert not any(
        request.reason == "execution_observation"
        for request in backend.capture_requests
    )
    assert len(consumer.handoffs) == 1
    handoff = consumer.handoffs[0]
    assert handoff.handoff_kind == "persistent_after_payload_failure"
    assert handoff.payload is None
    assert [step.directive_id for step in handoff.directives] == [
        "all_caps_on"
    ]
    replayed = consumer.consume(handoff)
    assert replayed.state_proposed
    assert replayed.transition_id == (
        handoff.directive_transition.transition_id
        if handoff.directive_transition is not None
        else None
    )
    assert not replayed.committed
    assert consumer.formatting_records == ()
