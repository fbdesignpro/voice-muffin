# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue
import threading
import time
from dataclasses import replace
from typing import TypeVar

from voice_muffin.commands.model import (
    Chord,
    CommandComposition,
    CommandSpec,
    KeyStep,
    SlotSpec,
)
from voice_muffin.context.generation import EnvironmentGenerationCounter
from voice_muffin.context.model import ContextQuality
from voice_muffin.core.config import (
    AppConfig,
    AudioConfig,
    ContextConfig,
    DebugConfig,
    EndpointingConfig,
    InsertionConfig,
    LexiconChooserConfig,
    LexiconConfig,
)
from voice_muffin.core.events import AudioFormat, SpeechEnd
from voice_muffin.insertion.requirements import observation_request_for_program
from voice_muffin.platform.base import ExecutionResult
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.recognition.model import completed_recognition_ticket
from voice_muffin.runtime.events import (
    CommandProgramAdmission,
    CommandProgramOutcome,
    CommandProgramResolved,
    CommandRejected,
    ExecutionObservationCaptured,
    MixedTextConsumed,
)
from voice_muffin.runtime.mixed_text import (
    MixedTextOutcome,
    RecordingMixedTextConsumer,
)
from voice_muffin.runtime.session import CommandSession

_EventT = TypeVar("_EventT")


def test_directive_bearing_mixed_program_rejects_before_every_command_effect() -> None:
    backend = DryRunBackend()
    outcome, events = process(
        "up two right three no space caps off hello",
        backend,
    )

    resolved = one(events, CommandProgramResolved)
    admission = one(events, CommandProgramAdmission)
    terminal = one(events, CommandProgramOutcome)
    rejected = one(events, CommandRejected)
    assert outcome.status == "unsupported"
    assert backend.plans == []
    assert backend.ops == []
    assert resolved.program_form == "directive_prefix_payload"
    assert [step.command_id for step in resolved.steps] == ["up", "right"]
    assert [step.directive_id for step in resolved.directives] == [
        "no_space",
        "caps_off",
    ]
    assert resolved.payload_owner == "directive_prefix"
    assert (resolved.payload_token_start, resolved.payload_token_end) == (8, 9)
    assert resolved.payload_boundary_status == "not_computed"
    assert resolved.directive_consumer_required
    assert not resolved.directive_consumer_available
    assert admission.status == "rejected"
    assert admission.reason == "directive_consumer_unavailable"
    assert admission.failed_step_index is None
    assert admission.step_count == 4
    assert terminal.completed_steps == 0
    assert terminal.failed_step_index is None
    assert terminal.unstarted_steps == 2
    assert [step.status for step in terminal.step_outcomes] == [
        "not_started_after_failure",
        "not_started_after_failure",
    ]
    assert rejected.reason == "directive_consumer_unavailable"


def test_directive_only_gate_has_no_synthetic_command_failure_or_effect() -> None:
    backend = DryRunBackend()
    outcome, events = process("all caps on no space", backend)

    resolved = one(events, CommandProgramResolved)
    admission = one(events, CommandProgramAdmission)
    terminal = one(events, CommandProgramOutcome)
    assert outcome.status == "unsupported"
    assert backend.plans == []
    assert backend.ops == []
    assert resolved.program_form == "directive_prefix"
    assert resolved.steps == ()
    assert [step.directive_id for step in resolved.directives] == [
        "all_caps_on",
        "no_space",
    ]
    assert admission.reason == "directive_consumer_unavailable"
    assert admission.failed_step_index is None
    assert terminal.step_outcomes == ()
    assert terminal.failed_step_index is None
    assert terminal.unstarted_steps == 0


def test_closed_plus_arbitrary_text_becomes_whole_plain_payload_with_zero_effects() -> None:
    backend = DryRunBackend()
    outcome, events = process("up two hello", backend)

    resolved = one(events, CommandProgramResolved)
    rejected = one(events, CommandRejected)
    assert outcome.status == "unsupported"
    assert backend.plans == []
    assert backend.ops == []
    assert resolved.status == "selected"
    assert resolved.program_form == "plain_payload"
    assert resolved.payload_owner == "plain"
    assert (resolved.payload_token_start, resolved.payload_token_end) == (0, 3)
    assert rejected.reason == "mixed_text_consumer_unavailable"


def test_pure_closed_sequence_retains_d2_execution_behavior() -> None:
    backend = DryRunBackend()
    outcome, events = process("up two right three", backend)

    admission = one(events, CommandProgramAdmission)
    terminal = one(events, CommandProgramOutcome)
    assert outcome.status == "success"
    assert admission.status == "admitted"
    assert [plan.plan_id for plan in backend.plans] == ["utt:up", "utt:right"]
    assert [op.chord.key for op in backend.ops if hasattr(op, "chord")] == [
        "up",
        "right",
    ]
    assert terminal.completed_steps == 2


def test_recording_consumer_receives_ordered_directives_and_one_payload() -> None:
    backend = DryRunBackend()
    consumer = RecordingMixedTextConsumer()
    outcome, events = process(
        "all caps on no space hello",
        backend,
        consumer=consumer,
    )

    resolved = one(events, CommandProgramResolved)
    consumed = one(events, MixedTextConsumed)
    terminal = one(events, CommandProgramOutcome)
    assert outcome.status == "success"
    assert resolved.directive_consumer_available
    assert resolved.payload_boundary_status == "timing_unavailable"
    assert len(consumer.handoffs) == 1
    handoff = consumer.handoffs[0]
    assert [step.directive_id for step in handoff.directives] == [
        "all_caps_on",
        "no_space",
    ]
    assert handoff.payload is not None
    assert handoff.payload.text == "hello"
    assert handoff.payload.source == "general_fallback"
    assert handoff.execution_observation is None
    assert [request.reason for request in backend.capture_requests] == ["barrier"]
    assert consumed.status == "success"
    assert consumed.consumed
    assert not consumed.committed
    assert terminal.terminal_stage == "complete"
    assert terminal.mixed_text_consumed
    assert not terminal.mixed_text_committed
    assert terminal.payload_source == "general_fallback"


def test_commands_then_one_fresh_observation_then_one_consumer_call() -> None:
    backend = DryRunBackend()
    consumer = RecordingMixedTextConsumer()
    outcome, events = process(
        "up two right three no space caps off hello",
        backend,
        consumer=consumer,
    )

    observation = one(events, ExecutionObservationCaptured)
    terminal = one(events, CommandProgramOutcome)
    assert outcome.status == "success"
    assert [plan.plan_id for plan in backend.plans] == ["utt:up", "utt:right"]
    assert [request.reason for request in backend.capture_requests] == [
        "barrier",
        "execution_observation",
    ]
    assert observation.status == "captured"
    assert observation.observed_after_step_index == 1
    assert observation.parent_context_id == consumer.handoffs[0].endpoint_context.snapshot_id
    assert len(consumer.handoffs) == 1
    handoff = consumer.handoffs[0]
    assert handoff.execution_observation is not None
    assert handoff.execution_observation.observed_after_step_index == 1
    assert [step.directive_id for step in handoff.directives] == [
        "no_space",
        "caps_off",
    ]
    assert handoff.payload is not None and handoff.payload.text == "hello"
    assert terminal.completed_steps == 2
    assert terminal.observation_status == "captured"


def test_empty_observation_request_uses_endpoint_context_without_recapture() -> None:
    backend = DryRunBackend()
    consumer = RecordingMixedTextConsumer(observation_fields=frozenset())
    outcome, events = process(
        "up two no space hello",
        backend,
        consumer=consumer,
    )

    admission = one(events, CommandProgramAdmission)
    assert outcome.status == "success"
    assert not admission.execution_observation_required
    assert not any(isinstance(event, ExecutionObservationCaptured) for event in events)
    assert [request.reason for request in backend.capture_requests] == ["barrier"]
    assert consumer.handoffs[0].execution_observation is None


def test_final_payload_stays_exact_while_inline_directive_enters_timeline() -> None:
    backend = DryRunBackend()
    consumer = RecordingMixedTextConsumer()
    outcome, _ = process(
        "all caps on hello no space",
        backend,
        consumer=consumer,
    )

    assert outcome.status == "success"
    handoff = consumer.handoffs[0]
    assert [step.directive_id for step in handoff.directives] == ["all_caps_on"]
    assert handoff.payload is not None
    assert handoff.payload.text == "hello no space"
    assert handoff.directive_timeline is not None
    assert tuple(
        step.directive_id
        for chain in handoff.directive_timeline.inline_chains
        for step in chain.steps
    ) == ("no_space",)


def test_command_plus_directive_only_needs_no_insertion_observation() -> None:
    backend = DryRunBackend()
    consumer = RecordingMixedTextConsumer()
    outcome, events = process(
        "up two no space",
        backend,
        consumer=consumer,
    )

    admission = one(events, CommandProgramAdmission)
    assert outcome.status == "success"
    assert not admission.execution_observation_required
    assert not any(isinstance(event, ExecutionObservationCaptured) for event in events)
    assert [request.reason for request in backend.capture_requests] == ["barrier"]
    assert consumer.handoffs[0].payload is None


def test_second_command_failure_stops_observation_and_consumer() -> None:
    backend = SecondPlanFailsBackend()
    consumer = RecordingMixedTextConsumer()
    outcome, events = process(
        "up two right three no space hello",
        backend,
        consumer=consumer,
    )

    terminal = one(events, CommandProgramOutcome)
    assert outcome.status == "partial_failure"
    assert terminal.completed_steps == 1
    assert terminal.failed_step_index == 1
    assert terminal.failure_reason == "command_step_error"
    assert terminal.terminal_stage == "commands"
    assert not any(isinstance(event, ExecutionObservationCaptured) for event in events)
    assert not any(isinstance(event, MixedTextConsumed) for event in events)
    assert consumer.handoffs == ()
    assert [request.reason for request in backend.capture_requests] == ["barrier"]


def test_stale_observation_after_commands_is_truthful_partial_completion() -> None:
    generation = EnvironmentGenerationCounter()
    backend = InvalidatingObservationBackend(generation)
    consumer = RecordingMixedTextConsumer()
    outcome, events = process(
        "up two right three no space hello",
        backend,
        consumer=consumer,
        generation=generation,
    )

    observation = one(events, ExecutionObservationCaptured)
    terminal = one(events, CommandProgramOutcome)
    assert outcome.status == "partial_failure"
    assert observation.status == "stale"
    assert terminal.completed_steps == 2
    assert terminal.failed_step_index is None
    assert terminal.terminal_stage == "observation"
    assert terminal.failure_reason == "execution_observation_stale"
    assert terminal.platform_effects_executed == 6
    assert consumer.handoffs == ()
    assert not terminal.mixed_text_committed


def test_observation_timeout_after_commands_has_exact_partial_status() -> None:
    backend = TimeoutObservationBackend()
    consumer = RecordingMixedTextConsumer()
    try:
        outcome, events = process(
            "up two no space hello",
            backend,
            consumer=consumer,
            app_config=config(capture_timeout_ms=20),
        )
    finally:
        backend.release.set()

    observation = one(events, ExecutionObservationCaptured)
    terminal = one(events, CommandProgramOutcome)
    assert outcome.status == "partial_failure"
    assert observation.status == "timeout"
    assert terminal.completed_steps == 1
    assert terminal.terminal_stage == "observation"
    assert terminal.failure_reason == "execution_observation_timeout"
    assert consumer.handoffs == ()


def test_unknown_editability_enabled_continues_after_degraded_observation() -> None:
    backend = unknown_editability_backend()
    app_config = config(allow_unknown_editability=True)
    consumer = ExactObservationRecordingConsumer(app_config)

    outcome, events = process(
        "up two no space hello",
        backend,
        consumer=consumer,
        app_config=app_config,
    )

    observation = one(events, ExecutionObservationCaptured)
    terminal = one(events, CommandProgramOutcome)
    assert outcome.status == "success"
    assert observation.status == "captured_degraded"
    assert observation.unavailable_required_fields == (
        "focus.is_editable",
    )
    assert len(consumer.handoffs) == 1
    assert terminal.observation_status == "captured_degraded"
    assert terminal.failure_reason is None


def test_unknown_editability_disabled_fails_after_command_effects() -> None:
    backend = unknown_editability_backend()
    app_config = config(allow_unknown_editability=False)
    consumer = ExactObservationRecordingConsumer(app_config)

    outcome, events = process(
        "up two no space hello",
        backend,
        consumer=consumer,
        app_config=app_config,
    )

    observation = one(events, ExecutionObservationCaptured)
    terminal = one(events, CommandProgramOutcome)
    assert outcome.status == "partial_failure"
    assert observation.status == "capture_failed"
    assert terminal.terminal_stage == "observation"
    assert terminal.failure_reason == "execution_observation_capture_failed"
    assert consumer.handoffs == ()
    assert not any(isinstance(event, MixedTextConsumed) for event in events)


def test_invalid_consumer_observation_request_rejects_before_effects() -> None:
    backend = DryRunBackend()
    consumer = RecordingMixedTextConsumer(
        observation_fields=frozenset({"transcript"})
    )
    outcome, events = process(
        "up two no space hello",
        backend,
        consumer=consumer,
    )

    admission = one(events, CommandProgramAdmission)
    terminal = one(events, CommandProgramOutcome)
    assert outcome.status == "unsupported"
    assert admission.reason == "directive_consumer_invalid_observation_request"
    assert terminal.terminal_stage == "admission"
    assert backend.plans == []
    assert backend.ops == []
    assert consumer.handoffs == ()


def test_consumer_failure_does_not_claim_a_commit_or_rollback_commands() -> None:
    backend = DryRunBackend()
    consumer = RecordingMixedTextConsumer(
        outcome=MixedTextOutcome(
            "error",
            consumed=False,
            committed=False,
            details="injected consumer failure",
        )
    )
    outcome, events = process(
        "up two no space hello",
        backend,
        consumer=consumer,
    )

    consumed = one(events, MixedTextConsumed)
    terminal = one(events, CommandProgramOutcome)
    assert outcome.status == "partial_failure"
    assert consumed.status == "error"
    assert terminal.completed_steps == 1
    assert terminal.platform_effects_executed == 3
    assert terminal.terminal_stage == "consumer"
    assert terminal.failure_reason == "mixed_text_consumer_error"
    assert not terminal.mixed_text_committed
    assert len(consumer.handoffs) == 1


def process(
    text: str,
    backend: DryRunBackend,
    *,
    consumer: RecordingMixedTextConsumer | None = None,
    generation: EnvironmentGenerationCounter | None = None,
    app_config: AppConfig | None = None,
):  # type: ignore[no-untyped-def]
    session = CommandSession(
        app_config or config(),
        navigation_specs(),
        backend,
        mixed_text_consumer=consumer,
        generation=generation,
    )
    event = speech_end()
    outcome = session.process_speech_end(
        event,
        completed_recognition_ticket(event.utterance_id, text),
    )
    events: list[object] = []
    while True:
        try:
            events.append(session.events.get_nowait())
        except queue.Empty:
            return outcome, events


def one(events: list[object], event_type: type[_EventT]) -> _EventT:
    values = [event for event in events if isinstance(event, event_type)]
    assert len(values) == 1
    return values[0]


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


def config(
    *,
    capture_timeout_ms: int = 400,
    allow_unknown_editability: bool = True,
) -> AppConfig:
    return AppConfig(
        audio=AudioConfig(),
        endpointing=EndpointingConfig(),
        debug=DebugConfig(),
        context=ContextConfig(capture_timeout_ms=capture_timeout_ms),
        insertion=InsertionConfig(
            allow_unknown_editability=allow_unknown_editability
        ),
        # The correction session tests built on this config cover the numbered
        # list; pinned so the M132D column-view default leaves them unchanged.
        lexicon=LexiconConfig(chooser=LexiconChooserConfig(column_view=False)),
    )


def speech_end() -> SpeechEnd:
    now = time.monotonic()
    return SpeechEnd(
        utterance_id="utt",
        started_at_monotonic=now,
        ended_at_monotonic=now + 0.1,
        pcm=b"\0" * 320,
        format=AudioFormat(16000, 1, 2),
        reason="end_silence",
    )


class SecondPlanFailsBackend(DryRunBackend):
    def __init__(self) -> None:
        super().__init__()
        self._execute_calls = 0

    def execute(self, plan, cancel=None):  # type: ignore[no-untyped-def]
        self._execute_calls += 1
        if self._execute_calls == 2:
            self.plans.append(plan)
            return ExecutionResult(
                "error",
                "injected second-command failure",
                executed_ops=0,
                total_ops=1,
            )
        return super().execute(plan, cancel)


class InvalidatingObservationBackend(DryRunBackend):
    def __init__(self, generation: EnvironmentGenerationCounter) -> None:
        super().__init__()
        self._generation = generation

    def capture_context(self, request):  # type: ignore[no-untyped-def]
        if self.capture_call_count == 1:
            self._generation.increment("external_input")
        return super().capture_context(request)


class TimeoutObservationBackend(DryRunBackend):
    def __init__(self) -> None:
        super().__init__()
        self.release = threading.Event()

    def capture_context(self, request):  # type: ignore[no-untyped-def]
        if self.capture_call_count == 1:
            assert self.release.wait(timeout=2)
        return super().capture_context(request)


def unknown_editability_backend() -> DryRunBackend:
    backend = DryRunBackend()
    focus = backend.platform_context.focus
    assert focus is not None
    backend.platform_context = replace(
        backend.platform_context,
        focus=replace(focus, is_editable=None),
        quality=ContextQuality(
            unavailable_fields=("focus.is_editable",)
        ),
    )
    return backend


class ExactObservationRecordingConsumer(RecordingMixedTextConsumer):
    def __init__(self, app_config: AppConfig) -> None:
        super().__init__()
        self._app_config = app_config

    def observation_request(self, program):  # type: ignore[no-untyped-def]
        return observation_request_for_program(
            program,
            self._app_config.insertion_policy,
            self._app_config.transcription_guidelines,
        )
