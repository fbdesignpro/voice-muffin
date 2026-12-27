# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Iterator

import pytest

from voice_muffin.commands.model import (
    ActionPlan,
    Chord,
    CommandSpec,
    KeyStep,
    SetMicStateStep,
)
from voice_muffin.core.config import (
    AppConfig,
    AudioConfig,
    DebugConfig,
    EndpointingConfig,
)
from voice_muffin.core.events import AudioChunk, SpeechEnd, SpeechFrame, SpeechStart
from voice_muffin.platform.base import ExecutionResult
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.recognition.model import AdapterFinalResult, RecognizerProfile
from voice_muffin.recognition.streaming import StreamingRecognitionManager
from voice_muffin.runtime.events import (
    CommandRejected,
    MicStateChanged,
    PlanExecuted,
    RuntimeEvent,
    UtteranceOutcome,
)
from voice_muffin.runtime.session import CommandSession, SessionState


def test_toggle_queued_behind_voice_sleep_resolves_after_its_commit() -> None:
    release = threading.Event()
    backend = _BlockingBackend(release)
    source = _ControllableSource()
    recognizer = _QueuedRecognizer()
    session = _session(
        source,
        recognizer,
        backend=backend,
        specs=(_sleep_with_effect_spec(),),
    )

    session.start()
    try:
        source.offer(_speech_end("voice-sleep"), "sleep with effect", recognizer)
        assert backend.started.wait(timeout=1)

        assert session.request_mic_change("toggle", origin="hotkey")
        release.set()
        events = _collect_until(
            session,
            lambda values: any(
                isinstance(event, MicStateChanged)
                and event.utterance_id == ""
                for event in values
            ),
        )
    finally:
        release.set()
        session.stop()

    changes = [event for event in events if isinstance(event, MicStateChanged)]
    assert changes == [
        MicStateChanged(
            "awake",
            "asleep",
            "voice-sleep",
            origin="command",
        ),
        MicStateChanged("asleep", "awake", "", origin="hotkey"),
    ]
    voice_change_index = events.index(changes[0])
    plan_index = next(
        index for index, event in enumerate(events) if isinstance(event, PlanExecuted)
    )
    outcome_index = next(
        index
        for index, event in enumerate(events)
        if isinstance(event, UtteranceOutcome)
    )
    external_change_index = events.index(changes[1])
    assert voice_change_index < plan_index < outcome_index < external_change_index
    assert session.mic_state == "awake"
    snapshot = session.state_store.snapshot()
    assert snapshot.voice_muffin_state_epoch == 2
    assert snapshot.voice_muffin.prior_utterance.utterance_id == "voice-sleep"


def test_noop_is_accepted_without_commit_or_event() -> None:
    source = _ControllableSource()
    recognizer = _QueuedRecognizer()
    session = _session(source, recognizer)

    session.start()
    try:
        epoch_before = session.state_store.snapshot().voice_muffin_state_epoch
        assert session.request_mic_change("awake", origin="api")
        assert session.request_mic_change("asleep", origin="api")
        events = _collect_until(
            session,
            lambda values: any(isinstance(event, MicStateChanged) for event in values),
        )
    finally:
        session.stop()

    changes = [event for event in events if isinstance(event, MicStateChanged)]
    assert changes == [MicStateChanged("awake", "asleep", "", origin="api")]
    assert session.state_store.snapshot().voice_muffin_state_epoch == epoch_before + 1


def test_external_sleep_controls_awake_and_always_command_admission() -> None:
    source = _ControllableSource()
    recognizer = _QueuedRecognizer()
    backend = DryRunBackend()
    session = _session(
        source,
        recognizer,
        backend=backend,
        specs=(_awake_spec(), _always_spec()),
    )

    session.start()
    try:
        assert session.request_mic_change("asleep", origin="gui")
        _collect_until(
            session,
            lambda values: any(isinstance(event, MicStateChanged) for event in values),
        )
        source.offer(_speech_end("awake-only"), "awake only", recognizer)
        source.offer(_speech_end("always"), "always command", recognizer)
        events = _collect_until(
            session,
            lambda values: sum(
                isinstance(event, UtteranceOutcome) for event in values
            )
            == 2,
        )
    finally:
        session.stop()

    rejection = next(
        event
        for event in events
        if isinstance(event, CommandRejected)
        and event.utterance_id == "awake-only"
    )
    assert rejection.reason == "mic_asleep"
    assert any(
        isinstance(event, PlanExecuted)
        and event.utterance_id == "always"
        and event.command_id == "always.command"
        for event in events
    )
    assert len(backend.ops) == 1


def test_requests_are_false_in_new_stopping_and_stopped_states() -> None:
    source = _BlockingStopSource()
    recognizer = _QueuedRecognizer()
    session = _session(source, recognizer)

    assert not session.request_mic_change("toggle", origin="api")
    session.start()
    stop_thread = threading.Thread(target=session.stop)
    stop_thread.start()
    assert source.stop_entered.wait(timeout=1)
    assert session.lifecycle_state is SessionState.STOPPING

    assert not session.request_mic_change("toggle", origin="api")

    source.allow_stop.set()
    stop_thread.join(timeout=2)
    assert not stop_thread.is_alive()
    assert session.lifecycle_state is SessionState.STOPPED
    assert not session.request_mic_change("toggle", origin="api")


def test_queue_full_request_returns_false_without_blocking() -> None:
    release = threading.Event()
    backend = _BlockingBackend(release)
    source = _ControllableSource()
    recognizer = _QueuedRecognizer()
    session = _session(
        source,
        recognizer,
        backend=backend,
        specs=(_blocking_spec(),),
        handoff_max_events=1,
    )

    session.start()
    try:
        source.offer(_speech_end("blocking"), "blocking", recognizer)
        assert backend.started.wait(timeout=1)
        assert session.request_mic_change("asleep", origin="api")

        started = time.perf_counter()
        accepted = session.request_mic_change("toggle", origin="api")
        elapsed = time.perf_counter() - started

        assert not accepted
        assert elapsed < 0.1
        release.set()
        events = _collect_until(
            session,
            lambda values: any(
                isinstance(event, MicStateChanged)
                and event.utterance_id == ""
                for event in values
            ),
        )
    finally:
        release.set()
        session.stop()

    assert [event for event in events if isinstance(event, MicStateChanged)] == [
        MicStateChanged("awake", "asleep", "", origin="api")
    ]


def test_invalid_action_and_origin_are_api_errors_not_lifecycle_errors() -> None:
    session = _session(_ControllableSource(), _QueuedRecognizer())

    with pytest.raises(ValueError, match="unsupported mic-change action"):
        session.request_mic_change("pause", origin="api")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unsupported mic-change origin"):
        session.request_mic_change("toggle", origin="tray")  # type: ignore[arg-type]


class _ControllableSource:
    def __init__(self) -> None:
        self._events: queue.Queue[SpeechEnd | None] = queue.Queue()
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True
        self._events.put(None)

    def offer(
        self,
        event: SpeechEnd,
        text: str,
        recognizer: _QueuedRecognizer,
    ) -> None:
        recognizer.offer(text)
        self._events.put(event)

    def __iter__(self) -> Iterator[SpeechStart | SpeechFrame | SpeechEnd]:
        sequence = 0
        while True:
            event = self._events.get()
            if event is None:
                return
            yield SpeechStart(event.utterance_id, event.started_at_monotonic, sequence)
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
            sequence += 1


class _BlockingStopSource(_ControllableSource):
    def __init__(self) -> None:
        super().__init__()
        self.stop_entered = threading.Event()
        self.allow_stop = threading.Event()

    def stop(self) -> None:
        self.stop_entered.set()
        self.allow_stop.wait(timeout=2)
        super().stop()


class _QueuedRecognizer:
    def __init__(self) -> None:
        self._texts: queue.Queue[str] = queue.Queue()

    def offer(self, text: str) -> None:
        self._texts.put(text)

    def start_utterance(self, profile: RecognizerProfile) -> None:
        del profile

    def accept_audio(self, pcm: bytes) -> None:
        del pcm

    def finish_utterance(self) -> AdapterFinalResult:
        return AdapterFinalResult("success", text=self._texts.get(timeout=1))

    def abort_utterance(self) -> None:
        return

    def close(self) -> None:
        return


class _BlockingBackend(DryRunBackend):
    def __init__(self, release: threading.Event) -> None:
        super().__init__()
        self.release = release
        self.started = threading.Event()

    def execute(
        self,
        plan: ActionPlan,
        cancel: threading.Event | None = None,
    ) -> ExecutionResult:
        self.started.set()
        self.release.wait(timeout=2)
        return super().execute(plan, cancel=cancel)


def _session(
    source: _ControllableSource,
    recognizer: _QueuedRecognizer,
    *,
    backend: DryRunBackend | None = None,
    specs: tuple[CommandSpec, ...] = (),
    handoff_max_events: int = 64,
) -> CommandSession:
    manager = StreamingRecognitionManager(
        recognizer,
        RecognizerProfile(source="general"),
    )
    return CommandSession(
        AppConfig(
            audio=AudioConfig(),
            endpointing=EndpointingConfig(),
            debug=DebugConfig(),
        ),
        specs,
        backend or DryRunBackend(),
        audio_source=source,
        recognition_manager=manager,
        handoff_max_events=handoff_max_events,
    )


def _sleep_with_effect_spec() -> CommandSpec:
    return CommandSpec(
        id="sleep.effect",
        spoken_patterns=("sleep with effect",),
        slots={},
        steps=(
            KeyStep(Chord(key="up")),
            SetMicStateStep("asleep"),
        ),
        auto_release=False,
    )


def _blocking_spec() -> CommandSpec:
    return CommandSpec(
        id="blocking.command",
        spoken_patterns=("blocking",),
        slots={},
        steps=(KeyStep(Chord(key="up")),),
        auto_release=False,
    )


def _awake_spec() -> CommandSpec:
    return CommandSpec(
        id="awake.command",
        spoken_patterns=("awake only",),
        slots={},
        steps=(KeyStep(Chord(key="up")),),
        auto_release=False,
    )


def _always_spec() -> CommandSpec:
    return CommandSpec(
        id="always.command",
        spoken_patterns=("always command",),
        slots={},
        steps=(KeyStep(Chord(key="down")),),
        listens_when="always",
        auto_release=False,
    )


def _speech_end(utterance_id: str) -> SpeechEnd:
    audio_format = AudioConfig().to_audio_format()
    now = time.monotonic()
    return SpeechEnd(
        utterance_id=utterance_id,
        started_at_monotonic=now,
        ended_at_monotonic=now + 0.01,
        pcm=b"\0" * 320,
        format=audio_format,
        reason="end_silence",
    )


def _collect_until(
    session: CommandSession,
    predicate: Callable[[list[RuntimeEvent]], bool],
    *,
    timeout: float = 2.0,
) -> list[RuntimeEvent]:
    deadline = time.monotonic() + timeout
    events: list[RuntimeEvent] = []
    while time.monotonic() < deadline:
        try:
            events.append(
                session.events.get(timeout=min(0.05, deadline - time.monotonic()))
            )
        except queue.Empty:
            continue
        if predicate(events):
            return events
    raise AssertionError(f"timed out waiting for runtime events; got {events!r}")
