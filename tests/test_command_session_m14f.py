# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from dataclasses import replace
from typing import TypeVar

import pytest

from voice_muffin.audio.spans import SampleSpan
from voice_muffin.commands.model import (
    Chord,
    CommandComposition,
    CommandSpec,
    KeyStep,
)
from voice_muffin.core.config import (
    AppConfig,
    AudioConfig,
    DebugConfig,
    EndpointingConfig,
)
from voice_muffin.core.events import (
    AudioChunk,
    AudioFormat,
    SpeechEnd,
    SpeechFrame,
    SpeechStart,
)
from voice_muffin.platform.base import ExecutionResult
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.recognition.model import (
    CandidateTiming,
    RecognitionTicket,
    RecognizerProfile,
    StreamingRecognitionOutcome,
    TimedWord,
    failed_recognition_outcome,
    successful_recognition_outcome,
)
from voice_muffin.recognition.quality import (
    QualityAdapterResult,
    QualityProviderInfo,
    QualityPurpose,
)
from voice_muffin.recognition.quality_manager import QualityRecognitionManager
from voice_muffin.runtime.events import (
    CommandProgramAdmission,
    CommandProgramOutcome,
    CommandProgramResolved,
    MixedTextConsumed,
    QualityRecognitionResolved,
    RuntimeEvent,
)
from voice_muffin.runtime.mixed_text import (
    MixedTextOutcome,
    RecordingMixedTextConsumer,
)
from voice_muffin.runtime.session import CommandSession

_EventT = TypeVar("_EventT")


def test_bias_directive_payload_uses_quality_text_once() -> None:
    consumer = RecordingMixedTextConsumer()
    outcome, events, backend, provider = process(
        bias_text="all caps on no space [unk]",
        payload_result=QualityAdapterResult("success", "quality words"),
        consumer=consumer,
    )

    resolved = one(events, CommandProgramResolved)
    consumed = one(events, MixedTextConsumed)
    terminal = one(events, CommandProgramOutcome)
    assert outcome.status == "success"
    assert resolved.source == "command_bias"
    assert resolved.payload_text_policy == "quality_required"
    assert resolved.payload_boundary_status == "validated"
    assert resolved.recognizer_input_start_sample == 480
    assert backend.plans == []
    assert len(consumer.handoffs) == 1
    handoff = consumer.handoffs[0]
    assert handoff.handoff_kind == "complete_program"
    assert [step.directive_id for step in handoff.directives] == [
        "all_caps_on",
        "no_space",
    ]
    assert handoff.payload is not None
    assert handoff.payload.source == "quality"
    assert handoff.payload.text == "quality words"
    proposal = handoff.directive_transition
    assert proposal is not None
    assert proposal.form == "directive_payload"
    assert proposal.applied_directive_ids == ("all_caps_on", "no_space")
    assert proposal.effective_for_text.caps == "upper"
    assert proposal.effective_for_text.suppress_next_boundary
    assert proposal.state_only_successor is None
    assert consumed.handoff_kind == "complete_program"
    assert consumed.transition_id == proposal.transition_id
    assert consumed.transition_proposed
    assert not consumed.committed
    assert terminal.handoff_kind == "complete_program"
    assert terminal.payload_source == "quality"
    assert provider.starts[-1] == ("utt", "explicit_payload", 480)


def test_required_payload_failure_retains_only_persistent_directives() -> None:
    consumer = RecordingMixedTextConsumer()
    outcome, events, backend, _ = process(
        bias_text="all caps on no space [unk]",
        payload_result=QualityAdapterResult("no_text"),
        consumer=consumer,
    )

    quality = explicit_quality(events)
    consumed = one(events, MixedTextConsumed)
    terminal = one(events, CommandProgramOutcome)
    assert outcome.status == "partial_failure"
    assert backend.plans == []
    assert quality.use == "quality_required_unavailable"
    assert quality.text is None
    assert quality.fallback_reason == "quality_no_text"
    assert len(consumer.handoffs) == 1
    handoff = consumer.handoffs[0]
    assert handoff.handoff_kind == "persistent_after_payload_failure"
    assert handoff.payload is None
    assert [(step.index, step.directive_id) for step in handoff.directives] == [
        (0, "all_caps_on")
    ]
    proposal = handoff.directive_transition
    assert proposal is not None
    assert proposal.form == "persistent_payload_failure"
    assert proposal.applied_directive_ids == ("all_caps_on",)
    assert proposal.effective_for_text.caps == "upper"
    assert not proposal.effective_for_text.suppress_next_boundary
    assert proposal.state_only_successor == proposal.effective_for_text
    assert consumed.directive_ids == ("all_caps_on",)
    assert consumed.discarded_one_shot_directive_ids == ("no_space",)
    assert consumed.transition_id == proposal.transition_id
    assert consumed.transition_proposed
    assert consumed.consumed
    assert not consumed.committed
    assert terminal.status == "partial_failure"
    assert terminal.terminal_stage == "payload"
    assert terminal.failure_reason == "quality_payload_required"
    assert terminal.failed_step_index is None
    assert terminal.completed_steps == 0
    assert terminal.platform_effects_executed == 0
    assert terminal.handoff_kind == "persistent_after_payload_failure"
    assert terminal.persistent_directive_ids == ("all_caps_on",)
    assert terminal.discarded_one_shot_directive_ids == ("no_space",)
    assert terminal.payload_fallback_reason == "quality_no_text"
    assert terminal.payload_fallback_disposition == "selection_error"
    assert consumed.payload_fallback_reason == "quality_no_text"
    assert consumed.payload_fallback_disposition == "selection_error"


def test_pure_one_shot_failure_has_no_handoff_and_is_rejected() -> None:
    consumer = RecordingMixedTextConsumer()
    outcome, events, backend, _ = process(
        bias_text="no space [unk]",
        payload_result=QualityAdapterResult("no_text"),
        consumer=consumer,
    )

    terminal = one(events, CommandProgramOutcome)
    assert outcome.status == "rejected"
    assert backend.plans == []
    assert consumer.handoffs == ()
    assert not any(isinstance(event, MixedTextConsumed) for event in events)
    assert terminal.status == "rejected"
    assert terminal.terminal_stage == "payload"
    assert terminal.failure_reason == "quality_payload_required"
    assert terminal.handoff_kind is None
    assert terminal.persistent_directive_ids == ()
    assert terminal.discarded_one_shot_directive_ids == ("no_space",)


def test_partial_directive_shaped_bias_tail_still_requires_quality() -> None:
    consumer = RecordingMixedTextConsumer()
    outcome, events, backend, _ = process(
        bias_text="no space cap all [unk]",
        payload_result=QualityAdapterResult("no_text"),
        consumer=consumer,
    )

    terminal = one(events, CommandProgramOutcome)
    assert outcome.status == "rejected"
    assert backend.plans == []
    assert explicit_quality(events).use == "quality_required_unavailable"
    assert consumer.handoffs == ()
    assert terminal.terminal_stage == "payload"
    assert terminal.failure_reason == "quality_payload_required"
    assert terminal.discarded_one_shot_directive_ids == (
        "no_space",
        "initial_cap_next",
    )


def test_completed_command_effect_survives_required_payload_failure() -> None:
    consumer = RecordingMixedTextConsumer()
    outcome, events, backend, _ = process(
        bias_text="up all caps on no space [unk]",
        payload_result=QualityAdapterResult("no_text"),
        consumer=consumer,
        specs=command_specs("up"),
    )

    terminal = one(events, CommandProgramOutcome)
    assert outcome.status == "partial_failure"
    assert [plan.plan_id for plan in backend.plans] == ["utt:nav.up"]
    assert terminal.completed_steps == 1
    assert terminal.failed_step_index is None
    assert terminal.platform_effects_total == 3
    assert terminal.platform_effects_executed == 3
    assert terminal.terminal_stage == "payload"
    assert terminal.failure_reason == "quality_payload_required"
    assert terminal.persistent_directive_ids == ("all_caps_on",)
    assert terminal.discarded_one_shot_directive_ids == ("no_space",)
    assert len(consumer.handoffs) == 1
    assert consumer.handoffs[0].payload is None


def test_closed_command_does_not_wait_for_qpayload() -> None:
    release = threading.Event()
    provider = RestartQualityProvider(
        (
            QualityAdapterResult("success", "discarded q0"),
            QualityAdapterResult("success", "quality payload"),
        ),
        payload_finish_release=release,
    )
    event = speech_end()
    manager = prepare_quality(event, provider)
    backend = SignallingBackend()
    consumer = RecordingMixedTextConsumer()
    session = CommandSession(
        config(),
        command_specs("up"),
        backend,
        quality_manager=manager,
        mixed_text_consumer=consumer,
    )
    outcomes: list[object] = []
    worker = threading.Thread(
        target=lambda: outcomes.append(
            session.process_speech_end(
                event,
                dual_ticket(
                    event,
                    general_text="ordinary unmatched words",
                    bias_text="up all caps on [unk]",
                ),
            )
        )
    )

    worker.start()
    assert provider.payload_finish_started.wait(timeout=1)
    assert backend.execute_started.wait(timeout=1)
    assert worker.is_alive()
    assert len(backend.plans) == 1
    release.set()
    worker.join(timeout=1)

    assert not worker.is_alive()
    assert len(outcomes) == 1
    assert outcomes[0].status == "success"
    assert len(consumer.handoffs) == 1
    assert consumer.handoffs[0].payload is not None
    assert manager.stop(time.monotonic() + 1)


def test_second_command_failure_cancels_quality_and_suppresses_handoffs() -> None:
    release = threading.Event()
    provider = RestartQualityProvider(
        (
            QualityAdapterResult("success", "discarded q0"),
            QualityAdapterResult("success", "must remain inert"),
        ),
        payload_finish_release=release,
    )
    event = speech_end()
    manager = prepare_quality(event, provider)
    backend = SecondCommandFailsBackend()
    consumer = RecordingMixedTextConsumer()
    session = CommandSession(
        config(),
        command_specs("up", "down"),
        backend,
        quality_manager=manager,
        mixed_text_consumer=consumer,
    )

    outcome = session.process_speech_end(
        event,
        dual_ticket(
            event,
            general_text="ordinary unmatched words",
            bias_text="up down all caps on [unk]",
        ),
    )
    release.set()

    events = drain(session)
    terminal = one(events, CommandProgramOutcome)
    assert outcome.status == "partial_failure"
    assert terminal.completed_steps == 1
    assert terminal.failed_step_index == 1
    assert terminal.terminal_stage == "commands"
    assert terminal.failure_reason == "command_step_error"
    assert consumer.handoffs == ()
    assert not any(isinstance(event, MixedTextConsumed) for event in events)
    assert explicit_quality(events).use == "quality_required_unavailable"
    assert manager.stop(time.monotonic() + 1)


def test_ordered_persistent_subset_keeps_original_indices() -> None:
    consumer = RecordingMixedTextConsumer()
    outcome, events, _, _ = process(
        bias_text="all caps on caps off [unk]",
        payload_result=QualityAdapterResult("no_text"),
        consumer=consumer,
    )

    assert outcome.status == "partial_failure"
    assert len(consumer.handoffs) == 1
    handoff = consumer.handoffs[0]
    assert [(step.index, step.directive_id) for step in handoff.directives] == [
        (0, "all_caps_on"),
        (1, "caps_off"),
    ]
    terminal = one(events, CommandProgramOutcome)
    assert terminal.persistent_directive_ids == ("all_caps_on", "caps_off")
    assert terminal.discarded_one_shot_directive_ids == ()


def test_persistent_handoff_consumer_failure_is_secondary() -> None:
    consumer = RecordingMixedTextConsumer(
        outcome=MixedTextOutcome(
            "error",
            consumed=False,
            committed=False,
            details="injected persistent handoff failure",
        )
    )
    outcome, events, _, _ = process(
        bias_text="all caps on [unk]",
        payload_result=QualityAdapterResult("no_text"),
        consumer=consumer,
    )

    consumed = one(events, MixedTextConsumed)
    terminal = one(events, CommandProgramOutcome)
    assert outcome.status == "rejected"
    assert consumed.status == "error"
    assert consumed.handoff_kind == "persistent_after_payload_failure"
    assert terminal.terminal_stage == "payload"
    assert terminal.failure_reason == "quality_payload_required"
    assert not terminal.mixed_text_consumed
    assert not terminal.mixed_text_committed
    assert "fallback_reason=quality_no_text" in terminal.details
    assert "injected persistent handoff failure" in terminal.details


def test_consumer_gate_rejects_before_command_and_payload_replay() -> None:
    outcome, events, backend, provider = process(
        bias_text="up all caps on [unk]",
        payload_result=QualityAdapterResult("success", "quality payload"),
        consumer=None,
        specs=command_specs("up"),
    )

    admission = one(events, CommandProgramAdmission)
    terminal = one(events, CommandProgramOutcome)
    assert outcome.status == "unsupported"
    assert admission.status == "rejected"
    assert admission.reason == "directive_consumer_unavailable"
    assert backend.plans == []
    assert terminal.terminal_stage == "admission"
    assert provider.starts == [("utt", "whole_utterance", 0)]


def test_missing_bias_timing_still_preserves_command_and_persistent_intent() -> None:
    consumer = RecordingMixedTextConsumer()
    outcome, events, backend, provider = process(
        bias_text="up all caps on no space [unk]",
        payload_result=QualityAdapterResult("success", "must not be selected"),
        consumer=consumer,
        specs=command_specs("up"),
        bias_timing_available=False,
    )

    resolved = one(events, CommandProgramResolved)
    terminal = one(events, CommandProgramOutcome)
    assert outcome.status == "partial_failure"
    assert resolved.payload_boundary_status == "timing_unavailable"
    assert [plan.plan_id for plan in backend.plans] == ["utt:nav.up"]
    assert terminal.completed_steps == 1
    assert terminal.payload_fallback_reason == "timing_unavailable"
    assert terminal.payload_fallback_disposition == "boundary_unavailable"
    assert terminal.persistent_directive_ids == ("all_caps_on",)
    assert terminal.discarded_one_shot_directive_ids == ("no_space",)
    assert provider.starts == [("utt", "whole_utterance", 0)]


def test_actionable_general_directive_payload_remains_primary() -> None:
    consumer = RecordingMixedTextConsumer()
    outcome, events, _, _ = process(
        general_text="all caps on general words",
        bias_text="all caps on [unk]",
        payload_result=QualityAdapterResult("no_text"),
        consumer=consumer,
    )

    resolved = one(events, CommandProgramResolved)
    terminal = one(events, CommandProgramOutcome)
    assert outcome.status == "success"
    assert resolved.source == "general"
    assert resolved.payload_text_policy == "general_fallback_allowed"
    assert len(consumer.handoffs) == 1
    handoff = consumer.handoffs[0]
    assert handoff.payload is not None
    assert handoff.payload.source == "general_fallback"
    assert handoff.payload.text == "general words"
    assert terminal.terminal_stage == "complete"
    assert terminal.payload_source == "general_fallback"


def test_persistent_failure_handoff_validation_rejects_one_shot_step() -> None:
    consumer = RecordingMixedTextConsumer()
    _, _, _, _ = process(
        bias_text="all caps on no space [unk]",
        payload_result=QualityAdapterResult("success", "quality words"),
        consumer=consumer,
    )
    complete = consumer.handoffs[0]
    one_shot = tuple(
        step for step in complete.directives if step.lifetime == "one_shot"
    )

    with pytest.raises(ValueError, match="only persistent directives"):
        replace(
            complete,
            directives=one_shot,
            payload=None,
            handoff_kind="persistent_after_payload_failure",
        )


def process(
    *,
    bias_text: str,
    payload_result: QualityAdapterResult,
    consumer: RecordingMixedTextConsumer | None,
    specs: tuple[CommandSpec, ...] = (),
    general_text: str | None = None,
    bias_timing_available: bool = True,
    app_config: AppConfig | None = None,
    backend: DryRunBackend | None = None,
) -> tuple[
    object,
    list[RuntimeEvent],
    DryRunBackend,
    RestartQualityProvider,
]:
    provider = RestartQualityProvider(
        (
            QualityAdapterResult("success", "discarded q0"),
            payload_result,
        )
    )
    event = speech_end()
    manager = prepare_quality(event, provider)
    selected_backend = backend or DryRunBackend()
    session = CommandSession(
        app_config or config(),
        specs,
        selected_backend,
        quality_manager=manager,
        mixed_text_consumer=consumer,
    )

    outcome = session.process_speech_end(
        event,
        dual_ticket(
            event,
            general_text=general_text,
            bias_text=bias_text,
            bias_timing_available=bias_timing_available,
        ),
    )
    events = drain(session)
    assert manager.stop(time.monotonic() + 1)
    return outcome, events, selected_backend, provider


def dual_ticket(
    event: SpeechEnd,
    *,
    general_text: str | None,
    bias_text: str,
    bias_timing_available: bool = True,
) -> RecognitionTicket:
    general_profile = RecognizerProfile()
    bias_profile = RecognizerProfile(source="command_bias")
    bias_tokens = tuple(bias_text.split())
    # These fixtures exercise uncontested bias rescue; a valid plain general
    # candidate now disputes a directive prefix and selects whole-utterance HQ.
    general = (
        failed_recognition_outcome(event.utterance_id, (general_profile,), "no_text")
        if general_text is None
        else successful_recognition_outcome(
            event.utterance_id, general_profile, general_text,
            timing=token_timing(event, tuple(general_text.split()), source="general"),
        )
    )
    bias = successful_recognition_outcome(
        event.utterance_id,
        bias_profile,
        bias_text,
        contains_unknown="[unk]" in bias_tokens,
        timing=(
            token_timing(event, bias_tokens, source="command_bias")
            if bias_timing_available
            else CandidateTiming(
                event.utterance_id,
                "command_bias",
                event.format.sample_rate,
                (),
                False,
                "missing_word_results",
            )
        ),
    )
    ticket = RecognitionTicket(
        event.utterance_id,
        (general_profile, bias_profile),
    )
    ticket.complete(
        StreamingRecognitionOutcome(
            event.utterance_id,
            (*general.sources, *bias.sources),
            (*general.candidates, *bias.candidates),
        )
    )
    return ticket


def token_timing(
    event: SpeechEnd,
    tokens: tuple[str, ...],
    *,
    source: str,
) -> CandidateTiming:
    return CandidateTiming(
        event.utterance_id,
        source,  # type: ignore[arg-type]
        event.format.sample_rate,
        tuple(
            TimedWord(
                token,
                token,
                SampleSpan(index * 100, index * 100 + 80),
            )
            for index, token in enumerate(tokens)
        ),
        True,
    )


def prepare_quality(
    event: SpeechEnd,
    provider: RestartQualityProvider,
) -> QualityRecognitionManager:
    manager = QualityRecognitionManager(provider, RecognizerProfile())
    manager.start()
    manager.begin_utterance(
        SpeechStart(event.utterance_id, event.started_at_monotonic, 0)
    )
    assert manager.accept_frame(
        SpeechFrame(
            event.utterance_id,
            AudioChunk(event.pcm, event.format, event.started_at_monotonic, 0),
            True,
        )
    )
    manager.finalize_utterance(event)
    return manager


def command_specs(*words: str) -> tuple[CommandSpec, ...]:
    composition = CommandComposition(sequence_policy="sequence_safe")
    return tuple(
        CommandSpec(
            id=f"nav.{word}",
            spoken_patterns=(word,),
            slots={},
            steps=(KeyStep(Chord(word)),),
            composition=composition,
        )
        for word in words
    )


def speech_end() -> SpeechEnd:
    now = time.monotonic()
    return SpeechEnd(
        "utt",
        now,
        now + 0.001,
        b"\0\0" * 1200,
        AudioFormat(16000, 1, 2),
        "end_silence",
    )


def config() -> AppConfig:
    return AppConfig(
        audio=AudioConfig(),
        endpointing=EndpointingConfig(),
        debug=DebugConfig(),
    )


def drain(session: CommandSession) -> list[RuntimeEvent]:
    events: list[RuntimeEvent] = []
    while True:
        try:
            events.append(session.events.get_nowait())
        except queue.Empty:
            return events


def one(events: list[RuntimeEvent], event_type: type[_EventT]) -> _EventT:
    values = [event for event in events if isinstance(event, event_type)]
    assert len(values) == 1
    return values[0]


def explicit_quality(events: list[RuntimeEvent]) -> QualityRecognitionResolved:
    values = [
        event
        for event in events
        if isinstance(event, QualityRecognitionResolved)
        and event.purpose == "explicit_payload"
    ]
    assert len(values) == 1
    return values[0]


class RestartQualityProvider:
    def __init__(
        self,
        results: tuple[QualityAdapterResult, ...],
        *,
        payload_finish_release: threading.Event | None = None,
    ) -> None:
        self.info = QualityProviderInfo(
            "m14f-fake",
            "m14f-model",
            "local",
            True,
            True,
            True,
            emits_cased_text=False,
        )
        self.results = deque(results)
        self.payload_finish_release = payload_finish_release
        self.payload_finish_started = threading.Event()
        self.starts: list[tuple[str, QualityPurpose, int]] = []

    def start_session(
        self,
        *,
        utterance_id: str,
        purpose: QualityPurpose,
        profile: RecognizerProfile,
        origin_sample: int,
    ) -> RestartQualitySession:
        del profile
        self.starts.append((utterance_id, purpose, origin_sample))
        return RestartQualitySession(
            f"{utterance_id}:{purpose}:{len(self.starts)}",
            self.results.popleft(),
            (
                self.payload_finish_release
                if purpose == "explicit_payload"
                else None
            ),
            self.payload_finish_started,
            purpose,
        )

    def close(self) -> None:
        pass


class RestartQualitySession:
    def __init__(
        self,
        session_id: str,
        result: QualityAdapterResult,
        finish_release: threading.Event | None,
        payload_finish_started: threading.Event,
        purpose: QualityPurpose,
    ) -> None:
        self.session_id = session_id
        self.result = result
        self.finish_release = finish_release
        self.payload_finish_started = payload_finish_started
        self.purpose = purpose

    def accept_audio(self, pcm: bytes) -> None:
        del pcm

    def finish(self) -> QualityAdapterResult:
        if self.purpose == "explicit_payload":
            self.payload_finish_started.set()
        if self.finish_release is not None:
            assert self.finish_release.wait(timeout=2)
        return self.result

    def cancel(self) -> None:
        pass

    def close(self) -> None:
        pass


class SignallingBackend(DryRunBackend):
    def __init__(self) -> None:
        super().__init__()
        self.execute_started = threading.Event()

    def execute(self, plan, cancel=None):  # type: ignore[no-untyped-def]
        self.execute_started.set()
        return super().execute(plan, cancel)


class SecondCommandFailsBackend(DryRunBackend):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def execute(self, plan, cancel=None):  # type: ignore[no-untyped-def]
        self.calls += 1
        if self.calls == 2:
            self.plans.append(plan)
            return ExecutionResult(
                "error",
                "injected second-command failure",
                executed_ops=0,
                total_ops=1,
            )
        return super().execute(plan, cancel)
