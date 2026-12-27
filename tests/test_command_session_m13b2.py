# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue
import time

from voice_muffin.commands.model import (
    ActivateWindowStep,
    CommandSpec,
    OpActivateWindow,
    SlotSpec,
)
from voice_muffin.context.model import (
    CapabilityReport,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.core.config import (
    AppConfig,
    AudioConfig,
    DebugConfig,
    EndpointingConfig,
)
from voice_muffin.core.events import AudioFormat, SpeechEnd
from voice_muffin.platform.base import CaptureGroup, PlatformContextSnapshot
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.recognition.model import (
    AdapterFinalResult,
    RecognitionCandidate,
    RecognitionTicket,
    RecognizerProfile,
    SourceRecognitionOutcome,
    StreamingRecognitionOutcome,
)
from voice_muffin.recognition.streaming import (
    MultiSourceStreamingRecognitionManager,
    StreamingRecognitionManager,
)
from voice_muffin.recognition.window_vocabulary import PreparedBiasVocabulary
from voice_muffin.runtime.events import (
    CommandRejected,
    PlanExecuted,
    RecognitionArbitrated,
)
from voice_muffin.runtime.mixed_text import RecordingMixedTextConsumer
from voice_muffin.runtime.session import CommandSession


def test_stale_bias_without_general_fallback_rejects_with_zero_effects() -> None:
    backend = window_backend()
    manager = idle_dual_manager()
    session = CommandSession(
        config(),
        (window_spec(),),
        backend,
        recognition_manager=manager,
    )
    event = speech_end("stale-only")
    ticket = completed_dual_ticket(
        event.utterance_id,
        general_text=None,
        bias_text="switch to notepad",
    )

    outcome = session.process_speech_end(event, ticket)
    events = drain(session)

    assert outcome.status == "rejected"
    assert outcome.details == "recognition_context_stale"
    arbitration = next(value for value in events if isinstance(value, RecognitionArbitrated))
    rejection = next(value for value in events if isinstance(value, CommandRejected))
    assert arbitration.status == "recognition_context_stale"
    assert rejection.reason == "recognition_context_stale"
    assert backend.ops == []
    assert backend.plans == []


def test_stale_bias_general_fallback_resolves_fresh_catalog_and_executes_once() -> None:
    backend = window_backend()
    manager = idle_dual_manager()
    session = CommandSession(
        config(),
        (window_spec(),),
        backend,
        recognition_manager=manager,
    )
    event = speech_end("stale-fallback")
    ticket = completed_dual_ticket(
        event.utterance_id,
        general_text="switch to notepad",
        bias_text="switch to notepad",
    )

    outcome = session.process_speech_end(event, ticket)
    events = drain(session)

    arbitration = next(value for value in events if isinstance(value, RecognitionArbitrated))
    executed = [value for value in events if isinstance(value, PlanExecuted)]
    assert outcome.status == "success"
    assert arbitration.selected_source == "general"
    assert len(executed) == 1
    assert len(backend.plans) == 1
    assert len(backend.ops) == 1
    assert isinstance(backend.ops[0], OpActivateWindow)
    assert backend.ops[0].target.app_name == "notepad"


def test_resolved_bias_window_beats_general_missing_target_and_executes_once() -> None:
    backend = window_backend()
    manager = idle_dual_manager()
    session = CommandSession(
        config(),
        (window_spec(),),
        backend,
        recognition_manager=manager,
    )
    event = speech_end("resolved-window")
    ticket = completed_dual_ticket(
        event.utterance_id,
        general_text="switch to death",
        bias_text="switch to notepad",
        vocabulary_words=("calculator", "notepad"),
        source_window_count=2,
    )

    outcome = session.process_speech_end(event, ticket)
    events = drain(session)

    arbitration = next(value for value in events if isinstance(value, RecognitionArbitrated))
    executed = [value for value in events if isinstance(value, PlanExecuted)]
    assert outcome.status == "success"
    assert arbitration.status == "selected"
    assert arbitration.selected_source == "command_bias"
    assert arbitration.reason == "command_bias_open_window_preferred"
    assert not any(isinstance(value, CommandRejected) for value in events)
    assert len(executed) == 1
    assert len(backend.ops) == 1
    assert isinstance(backend.ops[0], OpActivateWindow)
    assert backend.ops[0].target.app_name == "notepad"


def test_repaired_general_and_exact_bias_directives_emit_candidate_evidence() -> None:
    manager = idle_dual_manager()
    consumer = RecordingMixedTextConsumer()
    diagnostic_events: list[object] = []
    session = CommandSession(
        config(),
        (),
        DryRunBackend(),
        recognition_manager=manager,
        mixed_text_consumer=consumer,
        diagnostic_event_sink=diagnostic_events.append,
    )
    event = speech_end("directive-repair")
    ticket = completed_dual_ticket(
        event.utterance_id,
        general_text="all caps on know caps off",
        bias_text="all caps on no caps off",
    )

    outcome = session.process_speech_end(event, ticket)
    drain(session)

    arbitration = next(
        value
        for value in diagnostic_events
        if isinstance(value, RecognitionArbitrated)
    )
    assert outcome.status == "success"
    assert arbitration.status == "selected"
    assert arbitration.selected_source == "command_bias"
    assert arbitration.reason == "equivalent_programs_deduplicated"
    assert arbitration.candidate_directive_repair_counts == (
        ("general", 1),
        ("command_bias", 0),
    )
    general_source, general_repairs = arbitration.candidate_directive_repairs[0]
    assert general_source == "general"
    assert len(general_repairs) == 1
    assert general_repairs[0].observed_tokens == ("know",)
    assert general_repairs[0].canonical_tokens == ("no",)
    assert arbitration.candidate_directive_repairs[1] == ("command_bias", ())
    assert tuple(
        step.directive_id for step in consumer.handoffs[0].directives
    ) == ("all_caps_on", "caps_off")


def completed_dual_ticket(
    utterance_id: str,
    *,
    general_text: str | None,
    bias_text: str,
    vocabulary_words: tuple[str, ...] = ("notepad",),
    source_window_count: int = 1,
) -> RecognitionTicket:
    profiles = (RecognizerProfile(), RecognizerProfile(source="command_bias"))
    vocabulary = PreparedBiasVocabulary(
        source_candidate_words=vocabulary_words,
        dynamic_words=vocabulary_words,
        grammar_words=(*vocabulary_words, "switch", "to", "[unk]"),
        version=3,
        prepared_at_ns=1,
        source_window_count=source_window_count,
        omitted_oov_count=0,
        truncated_count=0,
    )
    general_candidate = (
        None if general_text is None else recognition_candidate("general", general_text)
    )
    bias_candidate = recognition_candidate(
        "command_bias",
        bias_text,
        version=vocabulary.version,
    )
    sources = (
        SourceRecognitionOutcome(
            "general",
            "no_text" if general_candidate is None else "success",
            general_candidate,
            1,
            10.0,
            1.0,
            1.0,
        ),
        SourceRecognitionOutcome(
            "command_bias",
            "success",
            bias_candidate,
            1,
            10.0,
            1.0,
            1.0,
        ),
    )
    candidates = tuple(
        value for value in (general_candidate, bias_candidate) if value is not None
    )
    ticket = RecognitionTicket(
        utterance_id,
        profiles,
        bias_vocabulary=vocabulary,
    )
    ticket.complete(StreamingRecognitionOutcome(utterance_id, sources, candidates))
    return ticket


def recognition_candidate(
    source: str,
    text: str,
    *,
    version: int | None = None,
) -> RecognitionCandidate:
    return RecognitionCandidate(
        source=source,  # type: ignore[arg-type]
        text=text,
        tokens=tuple(text.split()),
        bias_vocabulary_mode=(
            "command_plus_context" if source == "command_bias" else None
        ),
        bias_vocabulary_version=version,
    )


def idle_dual_manager() -> MultiSourceStreamingRecognitionManager:
    general = StreamingRecognitionManager(NoopAdapter(), RecognizerProfile())
    bias = StreamingRecognitionManager(
        NoopAdapter(),
        RecognizerProfile(source="command_bias"),
        bias_vocabulary_mode="command_plus_context",
        fixed_bias_words=("switch", "to", "[unk]"),
        overflow_status="source_overloaded",
    )
    return MultiSourceStreamingRecognitionManager(
        (general, bias),
        bias_vocabulary_mode="command_plus_context",
    )


def window_backend() -> DryRunBackend:
    notepad = WindowInfo(
        WindowRef("dryrun", "notepad"),
        app_name="notepad",
        is_visible=True,
        z_order=1,
    )
    calculator = WindowInfo(
        WindowRef("dryrun", "calculator"),
        app_name="calculator",
        is_active=True,
        is_visible=True,
        z_order=0,
    )
    capabilities = CapabilityReport(
        can_list_windows=True,
        can_activate_window=True,
        can_send_keys=True,
    )
    return DryRunBackend(
        platform_context=PlatformContextSnapshot(
            windows=WindowCatalog(
                active_window=calculator.ref,
                windows=(calculator, notepad),
            ),
            capabilities=capabilities,
            obtained_groups=frozenset(CaptureGroup),
            foreground_consistent=True,
        ),
        current_foreground_stamp=calculator.ref,
    )


def window_spec() -> CommandSpec:
    return CommandSpec(
        id="window.switch",
        spoken_patterns=("switch to <target>",),
        slots={"target": SlotSpec("target", "open_window")},
        steps=(ActivateWindowStep("target"),),
        auto_release=False,
        window_precondition=False,
    )


def config() -> AppConfig:
    return AppConfig(
        audio=AudioConfig(),
        endpointing=EndpointingConfig(),
        debug=DebugConfig(),
    )


def speech_end(utterance_id: str) -> SpeechEnd:
    now = time.monotonic()
    return SpeechEnd(
        utterance_id,
        now,
        now + 0.01,
        b"audio",
        AudioFormat(16000, 1, 2),
        "end_silence",
    )


def drain(session: CommandSession) -> list[object]:
    events: list[object] = []
    while True:
        try:
            events.append(session.events.get_nowait())
        except queue.Empty:
            return events


class NoopAdapter:
    @property
    def model_lexicon(self) -> NoopAdapter:
        return self

    def contains(self, word: str) -> bool:
        del word
        return True

    def apply_bias_vocabulary(self, vocabulary: PreparedBiasVocabulary) -> None:
        del vocabulary

    def start_utterance(self, profile: RecognizerProfile) -> None:
        del profile

    def accept_audio(self, pcm: bytes) -> None:
        del pcm

    def finish_utterance(self) -> AdapterFinalResult:
        return AdapterFinalResult("no_text")

    def abort_utterance(self) -> None:
        pass

    def close(self) -> None:
        pass
