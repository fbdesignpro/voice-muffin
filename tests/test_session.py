# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from voice_muffin.audio.spans import CanonicalAudioStore, SampleSpan
from voice_muffin.commands.loader import load_pack_file
from voice_muffin.commands.model import (
    ActionPlan,
    Chord,
    CommandSpec,
    KeyStep,
    OpKeyTap,
    OpModifierUp,
    OpSetMicState,
    OpSetWindowState,
    SetMicStateStep,
    SetWindowStateStep,
    SlotSpec,
    TextStep,
)
from voice_muffin.commands.resolver import resolve_text
from voice_muffin.core.config import (
    AppConfig,
    AudioConfig,
    DebugConfig,
    EndpointingConfig,
    RecognitionConfig,
)
from voice_muffin.core.events import AudioChunk, AudioFormat, SpeechEnd, SpeechFrame, SpeechStart
from voice_muffin.gui.usage_stats import UsageMeasure, UsageStatsRecorder
from voice_muffin.platform.base import (
    CaptureGroup,
    CaptureRequest,
    ExecutionResult,
    PlatformContextSnapshot,
)
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.recognition.model import (
    AdapterFinalResult,
    CandidateTiming,
    RecognitionTicket,
    RecognizerProfile,
    TimedWord,
    completed_recognition_ticket,
    successful_recognition_outcome,
)
from voice_muffin.recognition.streaming import (
    MultiSourceStreamingRecognitionManager,
    StreamingRecognitionManager,
)
from voice_muffin.runtime.events import (
    CommandMatched,
    CommandProgramAdmission,
    CommandProgramOutcome,
    CommandProgramResolved,
    CommandRejected,
    ContextCaptured,
    ContextStatusChanged,
    MicStateChanged,
    PlanExecuted,
    RecognitionArbitrated,
    RuntimeEvent,
    UtteranceOutcome,
    UtteranceRecognized,
    UtteranceTimingLedger,
)
from voice_muffin.runtime.session import CommandSession


def test_process_speech_end_emits_recognized_matched_executed_events() -> None:
    recognizer = FakeRecognizer(["up"])
    backend = DryRunBackend()
    session = CommandSession(
        make_config(),
        (up_spec(),),
        backend,
    )

    event = speech_end("utt-1")
    session.process_speech_end(event, completed_recognition_ticket(event.utterance_id, "up"))

    events = drain_events(session)
    assert [type(event) for event in events] == [
        ContextCaptured,
        ContextStatusChanged,
        UtteranceRecognized,
        CommandMatched,
        PlanExecuted,
        UtteranceTimingLedger,
        UtteranceOutcome,
    ]
    assert events[2].text == "up"
    assert events[2].text_length == 2
    assert events[2].text_character_classes == ("letters",)
    assert events[3].command_id == "nav.up"
    assert events[3].route == "exact_single"
    assert events[4].status == "success"
    assert backend.ops == [
        OpModifierUp("shift"),
        OpModifierUp("ctrl"),
        OpKeyTap(Chord(key="up")),
    ]
    # Direct transaction tests consume a precompleted ticket and never invoke
    # the streaming adapter or decode SpeechEnd.pcm.
    assert recognizer.reset_count == 0


def test_process_window_state_command_emits_matched_and_executed_events() -> None:
    backend = DryRunBackend()
    spec = CommandSpec(
        id="window.maximize",
        spoken_patterns=("maximize window",),
        slots={},
        steps=(SetWindowStateStep("maximize"),),
        risk="medium",
        auto_release=False,
        window_precondition=True,
    )
    session = CommandSession(make_config(), (spec,), backend)
    event = speech_end("window-state")

    outcome = session.process_speech_end(
        event,
        completed_recognition_ticket(event.utterance_id, "maximize window"),
    )

    events = drain_events(session)
    matched = next(event for event in events if isinstance(event, CommandMatched))
    executed = next(event for event in events if isinstance(event, PlanExecuted))
    assert outcome.status == "success"
    assert matched.command_id == "window.maximize"
    assert matched.route == "exact_single"
    assert executed.command_id == "window.maximize"
    assert executed.status == "success"
    assert backend.ops == [OpSetWindowState("maximize")]
    assert backend.plans[0].preconditions.expected_active_window == (
        backend.platform_context.windows.active_window
    )


def test_selected_homophone_repairs_publish_final_diagnostic_text() -> None:
    spec = CommandSpec(
        id="cursor.up_many",
        spoken_patterns=("up <count>",),
        slots={"count": SlotSpec("count", "integer")},
        steps=(KeyStep(Chord(key="up")),),
    )
    diagnostics: list[RuntimeEvent] = []
    session = CommandSession(
        make_config(),
        (spec,),
        DryRunBackend(),
        diagnostic_event_sink=diagnostics.append,
    )
    event = speech_end("selected-repair")

    outcome = session.process_speech_end(
        event,
        completed_recognition_ticket(event.utterance_id, "up for"),
    )

    matched = next(
        value for value in diagnostics if isinstance(value, CommandMatched)
    )
    assert outcome.status == "success"
    assert matched.diagnostic_repaired_text == "up four"
    assert matched.repairs[0].observed_tokens == ("for",)
    assert matched.repairs[0].canonical_tokens == ("four",)


def test_process_shipped_close_window_uses_guarded_high_risk_alt_f4() -> None:
    loaded = load_pack_file(Path("config/commands/core.windows.yaml"))
    assert not loaded.has_errors
    spec = next(spec for spec in loaded.specs if spec.id == "window.close")
    assert spec.spoken_patterns == ("close window",)
    assert spec.risk == "high"
    assert spec.auto_release
    assert spec.window_precondition
    assert spec.composition.sequence_policy == "single_only"
    assert spec.slots == {}

    backend = DryRunBackend()
    session = CommandSession(make_config(), (spec,), backend)
    event = speech_end("close-window")

    outcome = session.process_speech_end(
        event,
        completed_recognition_ticket(event.utterance_id, "close window"),
    )

    events = drain_events(session)
    matched = next(event for event in events if isinstance(event, CommandMatched))
    executed = next(event for event in events if isinstance(event, PlanExecuted))
    assert outcome.status == "success"
    assert matched.command_id == "window.close"
    assert matched.route == "exact_single"
    assert matched.slot_values == {}
    assert matched.repairs == ()
    assert executed.command_id == "window.close"
    assert executed.status == "success"
    assert backend.ops == [
        OpModifierUp("shift"),
        OpModifierUp("ctrl"),
        OpKeyTap(Chord(key="f4", mods=frozenset({"alt"}))),
    ]
    assert backend.plans[0].risk == "high"
    assert backend.plans[0].preconditions.expected_active_window == (
        backend.platform_context.windows.active_window
    )


def test_direct_transaction_releases_canonical_audio_and_reports_sample_count() -> None:
    store = CanonicalAudioStore()
    session = CommandSession(
        make_config(),
        (up_spec(),),
        DryRunBackend(),
        canonical_audio_store=store,
    )
    event = speech_end("retained-audio")

    session.process_speech_end(
        event,
        completed_recognition_ticket(event.utterance_id, "up"),
    )

    recognized = next(
        value for value in drain_events(session) if isinstance(value, UtteranceRecognized)
    )
    diagnostics = store.diagnostics()
    assert recognized.canonical_sample_count == 160
    assert recognized.speech_end_reason == "end_silence"
    assert diagnostics.retained_utterance_count == 0
    assert diagnostics.active_lease_count == 0
    assert diagnostics.released_utterance_count == 1
    assert diagnostics.release_reasons == (("transaction_complete", 1),)


@pytest.mark.parametrize("timing_kind", ["valid", "absent", "invalid"])
def test_single_command_execution_is_identical_for_all_optional_timing_states(
    timing_kind: str,
) -> None:
    event = speech_end(f"timing-{timing_kind}")
    timing = None
    if timing_kind == "valid":
        timing = CandidateTiming(
            event.utterance_id,
            "general",
            16000,
            (TimedWord("up", "up", SampleSpan(0, 10), 0.9),),
            True,
        )
    elif timing_kind == "invalid":
        timing = CandidateTiming(
            event.utterance_id,
            "general",
            16000,
            (),
            False,
            "invalid_word_order",
        )
    profile = RecognizerProfile()
    ticket = RecognitionTicket(event.utterance_id, (profile,))
    ticket.complete(
        successful_recognition_outcome(
            event.utterance_id,
            profile,
            "up",
            timing=timing,
        )
    )
    backend = DryRunBackend()
    session = CommandSession(make_config(), (up_spec(),), backend)

    outcome = session.process_speech_end(event, ticket)

    assert outcome.status == "success"
    assert backend.ops == [
        OpModifierUp("shift"),
        OpModifierUp("ctrl"),
        OpKeyTap(Chord(key="up")),
    ]
    recognized = next(
        value for value in drain_events(session) if isinstance(value, UtteranceRecognized)
    )
    assert recognized.canonical_sample_count == 160
    if timing_kind == "valid":
        assert recognized.timing_complete
        assert recognized.timed_word_count == 1
        assert recognized.first_timed_sample == 0
        assert recognized.last_timed_sample == 10
        assert recognized.timing_unavailable_reason is None
    elif timing_kind == "invalid":
        assert not recognized.timing_complete
        assert recognized.timed_word_count == 0
        assert recognized.timing_unavailable_reason == "invalid_word_order"
    else:
        assert not recognized.timing_complete
        assert recognized.timing_unavailable_reason is None


def test_process_speech_end_rejects_unmatched_text() -> None:
    recognizer = FakeRecognizer(["nothing here"])
    session = CommandSession(
        make_config(),
        (up_spec(),),
        DryRunBackend(),
        lambda config, sample_rate: recognizer,
    )

    event = speech_end("utt-1")
    session.process_speech_end(
        event,
        completed_recognition_ticket(event.utterance_id, "nothing here"),
    )

    events = drain_events(session)
    assert [type(event) for event in events] == [
        ContextCaptured,
        ContextStatusChanged,
        UtteranceRecognized,
        CommandProgramResolved,
        CommandProgramAdmission,
        CommandProgramOutcome,
        CommandRejected,
        UtteranceTimingLedger,
        UtteranceOutcome,
    ]
    assert events[3].reason == "plain_payload_selected"
    assert events[3].program_form == "plain_payload"
    assert events[3].payload_owner == "plain"
    assert events[4].reason == "mixed_text_consumer_unavailable"
    assert events[6].reason == "mixed_text_consumer_unavailable"


def test_recognition_failure_is_rejected_without_resolution_or_effects() -> None:
    backend = DryRunBackend()
    session = CommandSession(
        make_config(),
        (up_spec(),),
        backend,
        lambda config, sample_rate: FakeRecognizer([]),
    )
    event = speech_end("overflow")
    ticket = RecognitionTicket(event.utterance_id, (RecognizerProfile(),))
    ticket.fail("overflow", detail="frame queue full")

    outcome = session.process_speech_end(event, ticket)

    events = drain_events(session)
    assert outcome.status == "rejected"
    assert [type(value) for value in events] == [
        ContextCaptured,
        ContextStatusChanged,
        UtteranceRecognized,
        CommandRejected,
        UtteranceTimingLedger,
        UtteranceOutcome,
    ]
    assert events[2].status == "overflow"
    assert events[3].reason == "overflow"
    assert backend.ops == []


def test_transcribe_only_publishes_final_metadata_without_effects() -> None:
    backend = DryRunBackend()
    session = CommandSession(
        make_config(),
        (up_spec(),),
        backend,
        lambda config, sample_rate: FakeRecognizer([]),
        transcribe_only=True,
    )
    event = speech_end("transcribe")

    outcome = session.process_speech_end(
        event,
        completed_recognition_ticket(event.utterance_id, "up"),
    )

    events = drain_events(session)
    assert outcome.status == "transcribed"
    assert [type(value) for value in events] == [
        ContextCaptured,
        ContextStatusChanged,
        UtteranceRecognized,
        UtteranceTimingLedger,
        UtteranceOutcome,
    ]
    assert events[2].source == "general"
    assert events[2].status == "success"
    assert backend.ops == []


def test_dual_candidates_are_arbitrated_and_equivalent_command_executes_once() -> None:
    backend = DryRunBackend()
    general = StreamingRecognitionManager(
        FakeRecognizer(["up"]),
        RecognizerProfile(source="general"),
    )
    bias = StreamingRecognitionManager(
        FakeRecognizer(["up"]),
        RecognizerProfile(source="command_bias"),
    )
    recognition = MultiSourceStreamingRecognitionManager(
        (general, bias),
        bias_vocabulary_mode="command",
    )
    recognition.start()
    event = speech_end("dual")
    ticket = recognition.begin_utterance(
        SpeechStart(event.utterance_id, event.started_at_monotonic, 0)
    )
    recognition.accept_frame(
        SpeechFrame(
            event.utterance_id,
            AudioChunk(event.pcm, event.format, event.started_at_monotonic, 1),
            True,
        )
    )
    recognition.finalize_utterance(event)
    session = CommandSession(
        make_config(),
        (up_spec(),),
        backend,
        recognition_manager=recognition,
    )

    session.process_speech_end(event, ticket)

    events = drain_events(session)
    assert [type(value) for value in events] == [
        ContextCaptured,
        ContextStatusChanged,
        UtteranceRecognized,
        UtteranceRecognized,
        RecognitionArbitrated,
        CommandMatched,
        PlanExecuted,
        UtteranceTimingLedger,
        UtteranceOutcome,
    ]
    arbitration = events[4]
    assert isinstance(arbitration, RecognitionArbitrated)
    assert arbitration.selected_source == "command_bias"
    assert arbitration.deduplicated
    assert len([value for value in events if isinstance(value, PlanExecuted)]) == 1
    assert backend.ops == [
        OpModifierUp("shift"),
        OpModifierUp("ctrl"),
        OpKeyTap(Chord(key="up")),
    ]
    assert recognition.stop(time.monotonic() + 1)


@pytest.mark.skipif(sys.platform != "win32", reason="M13B2 startup seed is Windows-only")
def test_session_seeds_passive_vocabulary_before_audio_and_speech_start_never_captures() -> None:
    backend = DryRunBackend()
    source = FakeSpeechEndSource([])
    general_adapter = FakeRecognizer([])
    bias_adapter = FakeRecognizer([])
    general = StreamingRecognitionManager(
        general_adapter,
        RecognizerProfile(source="general"),
    )
    bias = StreamingRecognitionManager(
        bias_adapter,
        RecognizerProfile(source="command_bias"),
        bias_vocabulary_mode="command_plus_context",
        fixed_bias_words=("switch", "to", "[unk]"),
        overflow_status="source_overloaded",
    )
    recognition = MultiSourceStreamingRecognitionManager(
        (general, bias),
        bias_vocabulary_mode="command_plus_context",
    )
    session = CommandSession(
        make_config(),
        (up_spec(),),
        backend,
        audio_source=source,
        recognition_manager=recognition,
    )

    session.start()
    prepared = recognition.prepared_bias_vocabulary
    assert prepared is not None
    assert prepared.source_candidate_words == ("dry", "dryrun", "run", "window")
    assert backend.capture_call_count == 1
    assert backend.capture_requests[0].reason == "diagnostic"
    assert backend.requested_groups[0] == frozenset({CaptureGroup.WINDOWS})
    assert source.started

    before_speech_start = backend.capture_call_count
    ticket = recognition.begin_utterance(
        SpeechStart("no-query", time.monotonic(), 0)
    )
    assert backend.capture_call_count == before_speech_start
    recognition.abort_utterance("no-query")
    assert ticket.wait(timeout=1) is not None
    session.stop()


@pytest.mark.skipif(sys.platform != "win32", reason="M13B2 startup seed is Windows-only")
def test_bootstrap_uses_one_deadline_and_timeout_degrades_to_command_only_bias() -> None:
    backend = SlowCaptureBackend(0.2)
    source = FakeSpeechEndSource([])
    general = StreamingRecognitionManager(
        FakeRecognizer([]),
        RecognizerProfile(source="general"),
    )
    bias = StreamingRecognitionManager(
        FakeRecognizer([]),
        RecognizerProfile(source="command_bias"),
        bias_vocabulary_mode="command_plus_context",
        fixed_bias_words=("space", "[unk]"),
        overflow_status="source_overloaded",
    )
    recognition = MultiSourceStreamingRecognitionManager(
        (general, bias),
        bias_vocabulary_mode="command_plus_context",
    )
    config = replace(
        make_config(),
        recognition=RecognitionConfig(catalog_bootstrap_timeout_ms=20),
    )
    session = CommandSession(
        config,
        (up_spec(),),
        backend,
        audio_source=source,
        recognition_manager=recognition,
    )

    started = time.monotonic()
    session.start()
    elapsed = time.monotonic() - started

    prepared = recognition.prepared_bias_vocabulary
    assert elapsed < 0.15
    assert source.started
    assert prepared is not None
    assert prepared.source_candidate_words == ()
    assert prepared.dynamic_words == ()
    assert prepared.grammar_words == ("space", "[unk]")
    session.stop()


def test_worker_loop_processes_fake_audio_source() -> None:
    recognizer = FakeRecognizer(["up"])
    source = FakeSpeechEndSource([speech_end("utt-1")])
    session = CommandSession(
        make_config(),
        (up_spec(),),
        DryRunBackend(),
        lambda config, sample_rate: recognizer,
        audio_source=source,
    )

    session.start()
    session.join(timeout=1)

    events = drain_events(session)
    assert [type(event) for event in events] == [
        ContextCaptured,
        ContextStatusChanged,
        UtteranceRecognized,
        CommandMatched,
        PlanExecuted,
        UtteranceTimingLedger,
        UtteranceOutcome,
    ]
    assert source.started
    assert source.stopped
    assert recognizer.accepted_pcm == [source.events[0].pcm]


def test_sleep_wake_filters_matching_and_consumes_internal_ops() -> None:
    recognizer = FakeRecognizer(["go to sleep", "up", "listen to me", "up"])
    backend = DryRunBackend()
    session = CommandSession(
        make_config(),
        (up_spec(), sleep_spec(), wake_spec()),
        backend,
        lambda config, sample_rate: recognizer,
    )

    for index, text in enumerate(("go to sleep", "up", "listen to me", "up")):
        event = speech_end(f"utt-{index + 1}")
        session.process_speech_end(
            event,
            completed_recognition_ticket(event.utterance_id, text),
        )

    events = drain_events(session)
    state_changes = [event for event in events if isinstance(event, MicStateChanged)]
    rejections = [event for event in events if isinstance(event, CommandRejected)]
    executed = [event for event in events if isinstance(event, PlanExecuted)]

    assert state_changes == [
        MicStateChanged("awake", "asleep", "utt-1"),
        MicStateChanged("asleep", "awake", "utt-3"),
    ]
    assert len(rejections) == 1
    assert rejections[0].utterance_id == "utt-2"
    assert rejections[0].text == "up"
    assert rejections[0].text_length == 2
    assert rejections[0].reason == "mic_asleep"
    assert [event.command_id for event in executed] == ["meta.sleep", "meta.wake", "nav.up"]
    assert all(not isinstance(op, OpSetMicState) for op in backend.ops)
    assert backend.ops == [
        OpModifierUp("shift"),
        OpModifierUp("ctrl"),
        OpKeyTap(Chord(key="up")),
    ]


@pytest.mark.parametrize("skip_initial_transition", [False, True])
def test_sleep_usage_uses_runtime_snapshots_including_empty_recognition(
    tmp_path: Path, skip_initial_transition: bool,
) -> None:
    session = CommandSession(
        make_config(), (up_spec(), sleep_spec(), wake_spec()), DryRunBackend()
    )
    recorder = UsageStatsRecorder.load(
        tmp_path / "usage.json", today=lambda: date(2026, 8, 28)
    )
    for utterance_id, text in (
        ("sleep", "go to sleep"),
        ("sleeping-command", "up"),
        ("sleeping-empty", None),
        ("wake", "listen to me"),
        ("awake-command", "up"),
        ("awake-empty", None),
    ):
        event = speech_end(utterance_id)
        if text is None:
            ticket = RecognitionTicket(utterance_id, (RecognizerProfile(),))
            ticket.fail("no_text", audio_duration_ms=250.0)
        else:
            ticket = completed_recognition_ticket(utterance_id, text)
        session.process_speech_end(event, ticket)
        events = drain_events(session)
        captured = next(item for item in events if isinstance(item, ContextCaptured))
        assert captured.mic_state == (
            "asleep" if utterance_id in {"sleeping-command", "sleeping-empty", "wake"} else "awake"
        )
        if skip_initial_transition and utterance_id == "sleep":
            # A newly attached recorder must learn sleep from the snapshot,
            # without needing the earlier microphone-transition event.
            continue
        for runtime_event in events:
            recorder.observe(runtime_event)

    stats = recorder.stats
    assert stats.today == stats.month == stats.all_time
    assert stats.today.command.count == (1 if skip_initial_transition else 2)
    assert stats.today.awaken_check == UsageMeasure(3, 250.0)
    assert stats.today.text == UsageMeasure()
    assert stats.today.false_start == UsageMeasure(1, 250.0)
    assert stats.today.total == UsageMeasure(5 if skip_initial_transition else 6, 500.0)


def test_audio_producer_drains_source_while_worker_executes() -> None:
    release = threading.Event()
    backend = BlockingBackend(release)
    source = ExhaustionTrackingSource([speech_end("utt-1"), speech_end("utt-2")])
    recognizer = FakeRecognizer(["up", "up"])
    session = CommandSession(
        make_config(),
        (up_spec(),),
        backend,
        lambda config, sample_rate: recognizer,
        audio_source=source,
    )

    session.start()
    try:
        assert backend.started.wait(timeout=1)
        # The producer must exhaust the source while the first execute is still
        # blocked — the old single-worker loop could not pull the second event
        # (let alone finish iterating) until execution returned.
        assert source.exhausted.wait(timeout=1)
    finally:
        release.set()
    session.join(timeout=2)

    events = drain_events(session)
    executed = [event for event in events if isinstance(event, PlanExecuted)]
    assert [event.utterance_id for event in executed] == ["utt-1", "utt-2"]


def test_stop_interrupts_in_flight_execution() -> None:
    backend = CancelObservingBackend()
    recognizer = FakeRecognizer(["up"])
    source = FakeSpeechEndSource([speech_end("utt-1")])
    session = CommandSession(
        make_config(),
        (up_spec(),),
        backend,
        lambda config, sample_rate: recognizer,
        audio_source=source,
    )

    session.start()
    assert backend.started.wait(timeout=1)
    stop_started = time.monotonic()
    session.stop()
    stop_elapsed = time.monotonic() - stop_started

    assert backend.cancel_seen is not None
    events = drain_events(session)
    executed = [event for event in events if isinstance(event, PlanExecuted)]
    assert [event.status for event in executed] == ["interrupted"]
    assert stop_elapsed < 4  # well under the backend's 5 s uncancelled wait


def test_stopping_a_never_started_session_reports_no_timeout() -> None:
    # The GUI loads a session and starts it only on ACTIVE; EXIT and in-app
    # uninstall from OFF stop it unstarted, and uninstall refuses any timeout.
    session = CommandSession(
        make_config(),
        (up_spec(),),
        DryRunBackend(),
        lambda config, sample_rate: FakeRecognizer([]),
        audio_source=FakeSpeechEndSource([]),
    )

    result = session.stop()

    assert result.timed_out_components == ()
    assert result.errors == ()


def test_a_busy_worker_still_reports_the_unacknowledged_show_stop() -> None:
    backend = UncancellableBackend()
    session = CommandSession(
        make_config(),
        (up_spec(),),
        backend,
        lambda config, sample_rate: FakeRecognizer(["up"]),
        audio_source=FakeSpeechEndSource([speech_end("utt-1")]),
    )
    session.start()
    assert backend.started.wait(timeout=1)

    try:
        result = session.stop(timeout=0.2)
    finally:
        backend.release.set()
        session.join(timeout=5)

    assert "show_cleanup" in result.timed_out_components


def test_resolve_text_returns_inactive_rejection_reason() -> None:
    inactive = CommandSpec(
        id="future.command",
        spoken_patterns=("future",),
        slots={},
        steps=(TextStep("future"),),
        active=False,
        inactive_reason="requires later phase",
    )

    resolution = resolve_text("future", (inactive,), utterance_id="utt-1")

    assert resolution.matches
    assert resolution.plan is None
    assert resolution.command == inactive
    assert resolution.rejection_reason == "requires later phase"


def up_spec() -> CommandSpec:
    return CommandSpec(
        id="nav.up",
        spoken_patterns=("up",),
        slots={},
        steps=(KeyStep(Chord(key="up")),),
    )


def sleep_spec() -> CommandSpec:
    return CommandSpec(
        id="meta.sleep",
        spoken_patterns=("go to sleep",),
        slots={},
        steps=(SetMicStateStep("asleep"),),
    )


def wake_spec() -> CommandSpec:
    return CommandSpec(
        id="meta.wake",
        spoken_patterns=("listen to me",),
        slots={},
        steps=(SetMicStateStep("awake"),),
        listens_when="asleep",
    )


def speech_end(utterance_id: str) -> SpeechEnd:
    audio_format = AudioFormat(
        sample_rate=16000,
        channels=1,
        sample_width_bytes=2,
    )
    now = time.monotonic()
    return SpeechEnd(
        utterance_id=utterance_id,
        started_at_monotonic=now,
        ended_at_monotonic=now + 0.1,
        pcm=b"\0" * 320,
        format=audio_format,
        reason="end_silence",
    )


def make_config() -> AppConfig:
    return AppConfig(
        audio=AudioConfig(),
        endpointing=EndpointingConfig(),
        debug=DebugConfig(),
    )


def drain_events(session: CommandSession) -> list[RuntimeEvent]:
    events: list[RuntimeEvent] = []
    while True:
        try:
            events.append(session.events.get_nowait())
        except queue.Empty:
            return events


class FakeRecognizer:
    def __init__(self, texts: list[str]) -> None:
        self.texts = texts
        self.reset_count = 0
        self.accepted_pcm: list[bytes] = []
        self.applied_vocabularies: list[object] = []

    @property
    def model_lexicon(self) -> FakeRecognizer:
        return self

    def contains(self, word: str) -> bool:
        del word
        return True

    def apply_bias_vocabulary(self, vocabulary: object) -> None:
        self.applied_vocabularies.append(vocabulary)

    def start_utterance(self, profile: RecognizerProfile) -> None:
        del profile

    def accept_audio(self, pcm: bytes) -> None:
        self.accepted_pcm.append(pcm)

    def finish_utterance(self) -> AdapterFinalResult:
        self.reset_count += 1
        return AdapterFinalResult("success", text=self.texts.pop(0))

    def abort_utterance(self) -> None:
        self.reset_count += 1

    def close(self) -> None:
        pass


class FakeSpeechEndSource:
    def __init__(self, events: list[SpeechEnd]) -> None:
        self.events = events
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def __iter__(self) -> Iterator[SpeechStart | SpeechFrame | SpeechEnd]:
        for sequence, event in enumerate(self.events):
            yield SpeechStart(event.utterance_id, event.started_at_monotonic, 0)
            yield SpeechFrame(
                event.utterance_id,
                AudioChunk(
                    event.pcm,
                    event.format,
                    event.started_at_monotonic,
                    sequence,
                ),
                True,
            )
            yield event


class ExhaustionTrackingSource(FakeSpeechEndSource):
    def __init__(self, events: list[SpeechEnd]) -> None:
        super().__init__(events)
        self.exhausted = threading.Event()

    def __iter__(self) -> Iterator[SpeechStart | SpeechFrame | SpeechEnd]:
        yield from super().__iter__()
        self.exhausted.set()


class SlowCaptureBackend(DryRunBackend):
    def __init__(self, delay_seconds: float) -> None:
        super().__init__()
        self.delay_seconds = delay_seconds

    def capture_context(self, request: CaptureRequest) -> PlatformContextSnapshot:
        time.sleep(self.delay_seconds)
        return super().capture_context(request)


class BlockingBackend:
    def __init__(self, release: threading.Event) -> None:
        self.release = release
        self.started = threading.Event()

    def execute(self, plan: ActionPlan, cancel: threading.Event | None = None) -> ExecutionResult:
        self.started.set()
        self.release.wait(timeout=5)
        return ExecutionResult("success", "released")


class CancelObservingBackend:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.cancel_seen: threading.Event | None = None

    def execute(self, plan: ActionPlan, cancel: threading.Event | None = None) -> ExecutionResult:
        self.started.set()
        self.cancel_seen = cancel
        if cancel is not None and cancel.wait(timeout=5):
            return ExecutionResult("interrupted", "interrupted after 0 of 1 ops")
        return ExecutionResult("success", "not cancelled")


class UncancellableBackend:
    """Holds the session worker inside one execution until the test releases it."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()

    def execute(self, plan: ActionPlan, cancel: threading.Event | None = None) -> ExecutionResult:
        del plan, cancel
        self.started.set()
        self.release.wait(timeout=5)
        return ExecutionResult("success", "released")
