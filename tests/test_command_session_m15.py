# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import cast

from voice_muffin.audio.spans import SampleSpan
from voice_muffin.commands.model import (
    Chord,
    CommandSpec,
    ContextCondition,
    KeyStep,
)
from voice_muffin.context.model import FocusContext, VoiceMuffinContext
from voice_muffin.context.state_store import StateSnapshot, StateStore
from voice_muffin.core.config import (
    AppConfig,
    AudioConfig,
    DebugConfig,
    EndpointingConfig,
)
from voice_muffin.core.events import AudioFormat, SpeechEnd
from voice_muffin.platform.base import PlatformContextSnapshot
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.recognition.model import (
    RecognitionOption,
    RecognitionSource,
    RecognizerProfile,
    completed_recognition_ticket,
)
from voice_muffin.recognition.quality import QualityRecognitionOutcome
from voice_muffin.runtime.events import (
    CommandProgramAdmission,
    CommandProgramOutcome,
    CommandRejected,
    MixedTextConsumed,
    QualityRecognitionResolved,
    RuntimeEvent,
    UtteranceRecognized,
)
from voice_muffin.runtime.mixed_text import RecordingMixedTextConsumer
from voice_muffin.runtime.session import CommandSession


def test_plain_payload_records_whole_general_candidate_without_effects() -> None:
    backend = DryRunBackend()
    consumer = RecordingMixedTextConsumer()

    outcome, events, session = process(
        "up to now we have three choices",
        backend=backend,
        consumer=consumer,
        specs=(up_spec(),),
    )

    assert outcome.status == "success"
    assert backend.plans == []
    assert backend.ops == []
    assert len(consumer.handoffs) == 1
    handoff = consumer.handoffs[0]
    assert handoff.directives == ()
    assert handoff.payload is not None
    assert handoff.payload.text == "up to now we have three choices"
    assert handoff.payload.declared_payload.fallback_text == handoff.payload.text
    assert handoff.payload.declared_payload.token_span.start == 0
    assert handoff.payload.declared_payload.token_span.end == 7
    assert handoff.payload.source == "general_fallback"
    assert handoff.payload.fallback_reason == "provider_unavailable"
    assert handoff.payload.identity is handoff.identity
    assert handoff.endpoint_capture.snapshot_id == handoff.endpoint_context.snapshot_id
    consumed = one(events, MixedTextConsumed)
    assert consumed.program_form == "plain_payload"
    assert consumed.directive_ids == ()
    assert consumed.payload_owner == "plain"
    assert consumed.payload_text_length == len(handoff.payload.text)
    assert consumed.consumed and not consumed.committed
    admission = one(events, CommandProgramAdmission)
    assert admission.mixed_text_consumer_required
    assert admission.mixed_text_consumer_available
    assert not admission.directive_consumer_required
    assert not admission.directive_consumer_available
    assert session.state_store.snapshot().voice_muffin.prior_utterance.text == ""


def test_unmatched_q0_keeps_plain_payload_identity() -> None:
    consumer = RecordingMixedTextConsumer()
    quality = StubQualityManager(successful_q0("q0", "quality punctuation, kept"))

    outcome, events, _ = process(
        "general fallback words",
        consumer=consumer,
        quality_manager=quality,
        utterance_id="q0",
    )

    assert outcome.status == "success"
    handoff = consumer.handoffs[0]
    assert handoff.payload is not None
    assert handoff.payload.text == "quality punctuation, kept"
    assert handoff.payload.source == "quality"
    assert handoff.payload.quality_outcome is quality.outcome
    assert handoff.payload.declared_payload.fallback_text == "general fallback words"
    assert handoff.payload.identity is handoff.identity
    resolved = one(events, QualityRecognitionResolved)
    assert resolved.status == "success"
    assert resolved.use == "whole_utterance_candidate"


def test_q0_unavailable_keeps_exact_fallback_and_one_handoff() -> None:
    consumer = RecordingMixedTextConsumer()
    quality = StubQualityManager(unavailable_q0("fallback", "exact fallback"))

    outcome, events, _ = process(
        "exact fallback",
        consumer=consumer,
        quality_manager=quality,
        utterance_id="fallback",
    )

    assert outcome.status == "success"
    assert quality.selection_calls == 1
    assert len(consumer.handoffs) == 1
    payload = consumer.handoffs[0].payload
    assert payload is not None
    assert payload.text == "exact fallback"
    assert payload.source == "general_fallback"
    assert payload.fallback_reason == "provider_unavailable"
    assert payload.fallback_disposition == "provider_absent"
    quality_event = one(events, QualityRecognitionResolved)
    assert quality_event.fallback_reason == "provider_unavailable"
    assert quality_event.fallback_disposition == "provider_absent"
    assert one(events, MixedTextConsumed).payload_fallback_reason == (
        "provider_unavailable"
    )
    assert one(events, MixedTextConsumed).payload_fallback_disposition == (
        "provider_absent"
    )
    terminal = one(events, CommandProgramOutcome)
    assert terminal.payload_fallback_reason == "provider_unavailable"
    assert terminal.payload_fallback_disposition == "provider_absent"


def test_plain_program_without_consumer_rejects_after_quality_probe_without_effects() -> None:
    backend = DryRunBackend()
    quality = StubQualityManager(successful_q0("no-consumer", "quality words"))

    outcome, events, _ = process(
        "ordinary words",
        backend=backend,
        quality_manager=quality,
        utterance_id="no-consumer",
    )

    admission = one(events, CommandProgramAdmission)
    assert outcome.status == "unsupported"
    assert admission.reason == "mixed_text_consumer_unavailable"
    assert quality.selection_calls == 1
    assert backend.plans == []
    assert backend.ops == []
    assert not any(isinstance(value, MixedTextConsumed) for value in events)


def test_complete_ineligible_command_never_falls_through_to_plain() -> None:
    guarded = CommandSpec(
        id="guarded",
        spoken_patterns=("guarded",),
        slots={},
        steps=(KeyStep(Chord("g")),),
        conditions=(ContextCondition("app", "not-the-dry-run-app"),),
    )
    consumer = RecordingMixedTextConsumer()

    outcome, events, _ = process(
        "guarded",
        consumer=consumer,
        specs=(guarded,),
    )

    assert outcome.status == "rejected"
    assert consumer.handoffs == ()
    assert one(events, CommandRejected).reason == "conditions_not_met"


def test_command_bias_cannot_own_plain_payload() -> None:
    consumer = RecordingMixedTextConsumer()

    outcome, _, _ = process(
        "ordinary unmatched words",
        consumer=consumer,
        source="command_bias",
    )

    assert outcome.status == "unmatched"
    assert consumer.handoffs == ()


def test_asleep_plain_and_awake_to_asleep_both_produce_zero_handoffs() -> None:
    asleep_consumer = RecordingMixedTextConsumer()
    asleep_store = StateStore(
        initial_state=StateSnapshot(
            voice_muffin=VoiceMuffinContext(mic_state="asleep")
        )
    )
    asleep, asleep_events, _ = process(
        "ordinary words",
        consumer=asleep_consumer,
        state_store=asleep_store,
    )
    assert asleep.status == "mic_asleep"
    assert asleep_consumer.handoffs == ()
    assert one(asleep_events, CommandRejected).reason == "mic_asleep"

    race_consumer = RecordingMixedTextConsumer()
    race_store = AwakeThenAsleepStore()
    raced, raced_events, _ = process(
        "ordinary words",
        consumer=race_consumer,
        state_store=race_store,
        utterance_id="race",
    )
    assert raced.status == "rejected"
    assert race_consumer.handoffs == ()
    terminal = one(raced_events, CommandProgramOutcome)
    assert terminal.failure_reason == "microphone_state_changed"


def test_recognition_events_and_timeline_diagnostics_follow_text_setting() -> None:
    secret = "private payload 4821"
    alternative = "private payload 4822"
    model_options = (
        RecognitionOption(secret, 19.5),
        RecognitionOption(alternative, 18.25),
    )
    consumer = RecordingMixedTextConsumer()
    _, events, session = process(
        secret,
        consumer=consumer,
        alternatives=(alternative,),
        model_options=model_options,
    )
    recognized = one(events, UtteranceRecognized)
    assert recognized.text == secret
    assert recognized.model_options == model_options
    assert recognized.text_length == len(secret)
    mixed = one(events, MixedTextConsumed)
    assert tuple(
        segment.diagnostic_text
        for segment in mixed.directive_timeline_segments
    ) == (secret,)
    assert secret in repr(events)
    assert alternative in repr(events)
    assert secret not in repr(session.state_store.snapshot())

    visible_config = config()
    assert visible_config.debug.allow_sensitive_transcript_text
    visible_sink: list[RuntimeEvent] = []
    _, visible_events, _ = process(
        secret,
        consumer=RecordingMixedTextConsumer(),
        app_config=visible_config,
        utterance_id="visible",
        diagnostic_events=visible_sink,
        alternatives=(alternative,),
        model_options=model_options,
    )
    assert one(visible_events, UtteranceRecognized).text == secret
    visible_recognized = one(visible_sink, UtteranceRecognized)
    assert visible_recognized.text == secret
    assert visible_recognized.model_options == model_options
    visible_mixed = one(visible_sink, MixedTextConsumed)
    assert tuple(
        segment.diagnostic_text
        for segment in visible_mixed.directive_timeline_segments
    ) == (secret,)

    locked_sink: list[RuntimeEvent] = []
    _, _, _ = process(
        secret,
        consumer=RecordingMixedTextConsumer(),
        app_config=config(
            debug=DebugConfig(allow_sensitive_transcript_text=False)
        ),
        utterance_id="locked",
        diagnostic_events=locked_sink,
        alternatives=(alternative,),
        model_options=model_options,
    )
    assert one(locked_sink, UtteranceRecognized).text == ""
    assert one(locked_sink, UtteranceRecognized).model_options == ()

    # Password classification is observe-only for both event consumers and Copy.
    password_backend = PasswordFocusBackend()
    password_sink: list[RuntimeEvent] = []
    _, password_events, _ = process(
        secret,
        backend=password_backend,
        consumer=RecordingMixedTextConsumer(),
        app_config=visible_config,
        utterance_id="password",
        diagnostic_events=password_sink,
        alternatives=(alternative,),
        model_options=model_options,
    )
    assert one(password_events, UtteranceRecognized).text == secret
    assert one(password_sink, UtteranceRecognized).text == secret
    assert one(password_sink, UtteranceRecognized).model_options == model_options


def process(
    text: str,
    *,
    backend: DryRunBackend | None = None,
    consumer: RecordingMixedTextConsumer | None = None,
    specs: tuple[CommandSpec, ...] = (),
    quality_manager: StubQualityManager | None = None,
    state_store: StateStore | None = None,
    app_config: AppConfig | None = None,
    utterance_id: str = "m15",
    source: RecognitionSource = "general",
    diagnostic_events: list[RuntimeEvent] | None = None,
    alternatives: tuple[str, ...] = (),
    model_options: tuple[RecognitionOption, ...] = (),
) -> tuple[object, list[RuntimeEvent], CommandSession]:
    selected_backend = backend or DryRunBackend()
    session = CommandSession(
        app_config or config(),
        specs,
        selected_backend,
        mixed_text_consumer=consumer,
        quality_manager=cast(object, quality_manager),
        state_store=state_store,
        diagnostic_event_sink=(
            None if diagnostic_events is None else diagnostic_events.append
        ),
    )
    event = speech_end(utterance_id)
    outcome = session.process_speech_end(
        event,
        completed_recognition_ticket(
            utterance_id,
            text,
            profile=RecognizerProfile(source=source),
            alternatives=alternatives,
            model_options=model_options,
        ),
    )
    events: list[RuntimeEvent] = []
    while True:
        try:
            events.append(session.events.get_nowait())
        except queue.Empty:
            return outcome, events, session


def one(events: list[RuntimeEvent], event_type: type[object]):  # type: ignore[no-untyped-def]
    selected = [value for value in events if isinstance(value, event_type)]
    assert len(selected) == 1
    return selected[0]


def config(*, debug: DebugConfig | None = None) -> AppConfig:
    return AppConfig(
        audio=AudioConfig(),
        endpointing=EndpointingConfig(),
        debug=debug or DebugConfig(),
    )


def speech_end(utterance_id: str) -> SpeechEnd:
    now = time.monotonic()
    return SpeechEnd(
        utterance_id,
        now,
        now + 0.1,
        b"\0" * 320,
        AudioFormat(16000, 1, 2),
        "end_silence",
    )


def up_spec() -> CommandSpec:
    return CommandSpec(
        id="up",
        spoken_patterns=("up",),
        slots={},
        steps=(KeyStep(Chord("up")),),
    )


def successful_q0(
    utterance_id: str,
    text: str,
) -> QualityRecognitionOutcome:
    return QualityRecognitionOutcome(
        utterance_id=utterance_id,
        quality_session_id="quality",
        provider_id="fake",
        model_id="fake",
        purpose="whole_utterance",
        status="success",
        canonical_audio_span=SampleSpan(0, 160),
        text=text,
        use="fast_plain_payload",
        started_monotonic=1.0,
        completed_monotonic=1.1,
        decode_duration_ms=1.0,
        decode_duration_known=True,
    )


def unavailable_q0(
    utterance_id: str,
    fallback: str,
) -> QualityRecognitionOutcome:
    return QualityRecognitionOutcome(
        utterance_id=utterance_id,
        quality_session_id=None,
        provider_id=None,
        model_id=None,
        purpose="whole_utterance",
        status="disabled",
        canonical_audio_span=SampleSpan(0, 160),
        text=fallback,
        use="general_fallback",
        started_monotonic=None,
        completed_monotonic=1.1,
        decode_duration_ms=0.0,
        decode_duration_known=False,
        fallback_reason="provider_unavailable",
        fallback_disposition="provider_absent",
    )


class StubQualityManager:
    payload_lead_in_ms = 80
    payload_finalize_timeout_ms = 1000
    fast_finalize_timeout_ms = 500
    profile = RecognizerProfile(source="general")

    def __init__(self, outcome: QualityRecognitionOutcome) -> None:
        self.outcome = outcome
        self.selection_calls = 0

    def set_suppressed_result_callback(self, callback) -> None:  # type: ignore[no-untyped-def]
        del callback

    def diagnostics(self) -> SimpleNamespace:
        return SimpleNamespace(
            queue_high_water_mark=0,
            frame_admission_failures=0,
            producer_delay_ms_max=0.0,
        )

    def select_plain_payload(
        self,
        utterance_id: str,
        fallback: str,
    ) -> QualityRecognitionOutcome:
        assert utterance_id == self.outcome.utterance_id
        assert fallback
        self.selection_calls += 1
        return self.outcome

    def select_whole_utterance(
        self,
        utterance_id: str,
        fallback: str,
    ) -> QualityRecognitionOutcome:
        if self.outcome.use == "fast_plain_payload":
            self.outcome = replace(self.outcome, use="whole_utterance_candidate")
        return self.select_plain_payload(utterance_id, fallback)

    def discard_control_program(self, utterance_id: str) -> None:
        del utterance_id

    discard_explicit_payload = discard_control_program
    discard_unroutable = discard_control_program

    def release_ticket(self, utterance_id: str) -> None:
        del utterance_id


class AwakeThenAsleepStore(StateStore):
    def __init__(self) -> None:
        super().__init__()
        self._snapshot_calls = 0

    def snapshot(self) -> StateSnapshot:
        self._snapshot_calls += 1
        current = super().snapshot()
        if self._snapshot_calls < 3:
            return current
        return replace(
            current,
            voice_muffin=replace(
                current.voice_muffin,
                mic_state="asleep",
            ),
        )


class PasswordFocusBackend(DryRunBackend):
    def capture_context(self, request) -> PlatformContextSnapshot:  # type: ignore[no-untyped-def]
        captured = super().capture_context(request)
        return replace(
            captured,
            focus=FocusContext(is_editable=True, is_password=True),
        )
