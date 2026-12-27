# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

import pytest

from voice_muffin.audio.spans import SampleSpan
from voice_muffin.core.events import (
    AudioChunk,
    AudioFormat,
    SpeechEnd,
    SpeechFrame,
    SpeechStart,
)
from voice_muffin.recognition.model import (
    AdapterFinalResult,
    AdapterTiming,
    RecognitionTicket,
    RecognizerProfile,
    TimedWord,
    successful_recognition_outcome,
)
from voice_muffin.recognition.streaming import StreamingRecognitionManager

FORMAT = AudioFormat(16000, 1, 2)
PROFILE = RecognizerProfile()


def test_ticket_first_terminal_transition_wins() -> None:
    ticket = RecognitionTicket("utt", (PROFILE,))
    success = successful_recognition_outcome("utt", PROFILE, "hello world")

    assert ticket.complete(success)
    assert not ticket.fail("cancelled", detail="too late")
    assert ticket.outcome is success
    assert ticket.terminal_status == "success"


def test_frames_stream_once_in_fifo_order_and_match_canonical_pcm() -> None:
    adapter = RecordingAdapter(AdapterFinalResult("success", text="hello world"))
    manager = make_manager(adapter)
    chunks = (b"one", b"two", b"three")

    ticket = stream_utterance(manager, "fifo", chunks)
    outcome = require_outcome(ticket)

    assert adapter.accepted == list(chunks)
    assert all(observed is expected for observed, expected in zip(adapter.accepted, chunks))
    assert b"".join(adapter.accepted) == b"".join(chunks)
    assert b"".join(chunks) not in adapter.accepted
    assert len(outcome.sources) == 1
    assert outcome.sources[0].source == "general"
    assert outcome.sources[0].status == "success"
    assert outcome.sources[0].frame_count == 3
    assert outcome.candidates[0].text == "hello world"
    assert outcome.candidates[0].timing is not None
    assert not outcome.candidates[0].timing.complete
    assert (
        outcome.candidates[0].timing.unavailable_reason == "adapter_unsupported"
    )
    assert adapter.owner_thread_ids == {adapter.worker_thread_id}
    assert adapter.worker_thread_id != threading.get_ident()
    assert manager.stop(time.monotonic() + 1)


def test_complete_adapter_timing_binds_to_candidate_and_canonical_audio() -> None:
    timing = AdapterTiming(
        sample_rate=16000,
        words=(TimedWord("up", "up", SampleSpan(1, 4), 0.9),),
        complete=True,
    )
    adapter = RecordingAdapter(AdapterFinalResult("success", text="up", timing=timing))
    manager = make_manager(adapter)

    outcome = require_outcome(
        stream_utterance(manager, "timed-candidate", (b"\0\0" * 6,))
    )

    candidate = outcome.candidates[0]
    assert candidate.candidate_id == "timed-candidate:general:top"
    assert candidate.utterance_id == "timed-candidate"
    assert candidate.timing is not None
    assert candidate.timing.complete
    assert candidate.timing.utterance_id == candidate.utterance_id
    assert candidate.timing.source == candidate.source
    assert candidate.timing.words == timing.words
    assert manager.stop(time.monotonic() + 1)


@pytest.mark.parametrize(
    ("timing", "end_pcm", "reason"),
    [
        (
            AdapterTiming(
                16000,
                (
                    TimedWord("hello", "hello", SampleSpan(0, 4)),
                    TimedWord("world", "world", SampleSpan(3, 6)),
                ),
                True,
            ),
            b"\0\0" * 6,
            "invalid_word_order",
        ),
        (
            AdapterTiming(
                16000,
                (TimedWord("different", "different", SampleSpan(0, 4)),),
                True,
            ),
            b"\0\0" * 6,
            "text_word_mismatch",
        ),
        (
            AdapterTiming(
                16000,
                (TimedWord("hello", "hello", SampleSpan(0, 7)),),
                True,
            ),
            b"\0\0" * 6,
            "outside_canonical_audio",
        ),
        (
            AdapterTiming(
                16000,
                (TimedWord("hello", "hello", SampleSpan(0, 4)),),
                True,
            ),
            b"\0\0" * 5,
            "audio_format_mismatch",
        ),
    ],
)
def test_invalid_optional_timing_never_discards_or_changes_candidate_text(
    timing: AdapterTiming,
    end_pcm: bytes,
    reason: str,
) -> None:
    adapter = RecordingAdapter(
        AdapterFinalResult("success", text="hello world" if len(timing.words) == 2 else "hello", timing=timing)
    )
    manager = make_manager(adapter)
    ticket = manager.begin_utterance(speech_start("degraded-timing"))
    assert manager.accept_frame(speech_frame("degraded-timing", b"\0\0" * 6, 0))
    manager.finalize_utterance(speech_end("degraded-timing", end_pcm))

    candidate = require_outcome(ticket).candidates[0]

    assert candidate.text in {"hello", "hello world"}
    assert candidate.timing is not None
    assert not candidate.timing.complete
    assert candidate.timing.words == ()
    assert candidate.timing.unavailable_reason == reason
    assert manager.stop(time.monotonic() + 1)


def test_diagnostics_separate_pre_roll_age_from_live_frame_delay() -> None:
    clock = FakeClock()
    adapter = RecordingAdapter(AdapterFinalResult("success", text="timed"))
    manager = make_manager(adapter, monotonic=clock)
    manager.begin_utterance(SpeechStart("timing", clock(), 400))

    assert manager.accept_frame(
        SpeechFrame(
            "timing",
            AudioChunk(b"pre-roll", FORMAT, clock() - 0.4, 1),
            False,
            is_pre_roll=True,
        )
    )
    assert manager.accept_frame(
        SpeechFrame(
            "timing",
            AudioChunk(b"live", FORMAT, clock() - 0.025, 2),
            True,
        )
    )

    diagnostics = manager.diagnostics()
    assert diagnostics.pre_roll_frame_age_ms_max == pytest.approx(400.0)
    assert diagnostics.live_frame_delay_ms_max == pytest.approx(25.0)
    assert diagnostics.producer_delay_ms_max == diagnostics.live_frame_delay_ms_max
    assert manager.stop(clock() + 1)


def test_empty_and_malformed_final_results_are_structured_failures() -> None:
    for result, expected in (
        (AdapterFinalResult("no_text", detail="empty"), "no_text"),
        (object(), "recognizer_error"),
    ):
        adapter = RecordingAdapter(result)
        manager = make_manager(adapter)
        outcome = require_outcome(stream_utterance(manager, expected, (b"audio",)))

        assert outcome.sources[0].status == expected
        assert outcome.candidates == ()
        assert manager.stop(time.monotonic() + 1)


def test_adapter_decode_and_finalize_exceptions_publish_no_candidate() -> None:
    for kwargs in ({"raise_accept": True}, {"raise_finish": True}):
        adapter = RecordingAdapter(AdapterFinalResult("success", text="unsafe"), **kwargs)
        manager = make_manager(adapter)
        outcome = require_outcome(stream_utterance(manager, "failure", (b"audio",)))

        assert outcome.sources[0].status == "recognizer_error"
        assert outcome.candidates == ()
        assert adapter.abort_count == 1
        assert manager.stop(time.monotonic() + 1)


def test_start_reset_failure_quarantines_later_utterances() -> None:
    adapter = RecordingAdapter(
        AdapterFinalResult("success", text="unsafe"),
        raise_start=True,
    )
    manager = make_manager(adapter)

    first = require_outcome(stream_utterance(manager, "first", (b"one",)))
    second = require_outcome(stream_utterance(manager, "second", (b"two",)))

    assert first.sources[0].status == "recognizer_error"
    assert second.sources[0].status == "recognizer_error"
    assert adapter.start_count == 1
    assert manager.diagnostics().quarantined
    assert manager.stop(time.monotonic() + 1)


def test_abort_reset_failure_quarantines_later_utterances() -> None:
    release = threading.Event()
    adapter = RecordingAdapter(
        AdapterFinalResult("success", text="unsafe"),
        accept_release=release,
        raise_abort=True,
    )
    manager = make_manager(adapter, frame_queue_capacity=1)
    ticket = manager.begin_utterance(speech_start("reset-failure"))
    assert manager.accept_frame(speech_frame("reset-failure", b"first", 1))
    assert adapter.accept_entered.wait(timeout=1)
    assert manager.accept_frame(speech_frame("reset-failure", b"queued", 2))
    assert not manager.accept_frame(speech_frame("reset-failure", b"overflow", 3))
    manager.finalize_utterance(speech_end("reset-failure", b"all"))
    assert require_outcome(ticket).sources[0].status == "overflow"

    release.set()
    wait_until(lambda: manager.diagnostics().quarantined)
    next_outcome = require_outcome(stream_utterance(manager, "after-reset", (b"next",)))
    assert next_outcome.sources[0].status == "recognizer_error"
    assert manager.stop(time.monotonic() + 1)


def test_overflow_poison_discards_queued_and_later_frames() -> None:
    release = threading.Event()
    adapter = RecordingAdapter(
        AdapterFinalResult("success", text="partial must not publish"),
        accept_release=release,
    )
    manager = make_manager(adapter, frame_queue_capacity=1)
    start = speech_start("overflow")
    ticket = manager.begin_utterance(start)

    assert manager.accept_frame(speech_frame("overflow", b"first", 1))
    assert adapter.accept_entered.wait(timeout=1)
    assert manager.accept_frame(speech_frame("overflow", b"queued", 2))
    assert not manager.accept_frame(speech_frame("overflow", b"overflow", 3))
    assert not manager.accept_frame(speech_frame("overflow", b"late", 4))
    manager.finalize_utterance(speech_end("overflow", b"firstqueuedoverflowlate"))

    outcome = require_outcome(ticket)
    assert outcome.sources[0].status == "overflow"
    assert outcome.candidates == ()
    assert manager.diagnostics().frame_admission_failures == 1

    release.set()
    wait_until(lambda: adapter.abort_count == 1)
    assert adapter.accepted == [b"first"]
    assert manager.stop(time.monotonic() + 1)


def test_finalize_is_deliverable_at_maximum_frame_occupancy() -> None:
    release = threading.Event()
    adapter = RecordingAdapter(
        AdapterFinalResult("success", text="complete"),
        accept_release=release,
    )
    manager = make_manager(adapter, frame_queue_capacity=1)
    ticket = manager.begin_utterance(speech_start("full"))

    assert manager.accept_frame(speech_frame("full", b"first", 1))
    assert adapter.accept_entered.wait(timeout=1)
    assert manager.accept_frame(speech_frame("full", b"second", 2))
    before = time.monotonic()
    assert manager.finalize_utterance(speech_end("full", b"firstsecond")) is ticket
    assert time.monotonic() - before < 0.1

    release.set()
    outcome = require_outcome(ticket)
    assert outcome.sources[0].status == "success"
    assert adapter.accepted == [b"first", b"second"]
    assert manager.diagnostics().queue_high_water_mark == 1
    assert manager.stop(time.monotonic() + 1)


def test_timeout_suppresses_late_result_and_next_utterance_resets_safely() -> None:
    finish_release = threading.Event()
    clock = FakeClock()
    adapter = RecordingAdapter(
        AdapterFinalResult("success", text="late"),
        finish_release=finish_release,
    )
    manager = make_manager(adapter, finalize_timeout_ms=20, monotonic=clock)
    first = manager.begin_utterance(SpeechStart("late", clock(), 0))
    manager.accept_frame(
        SpeechFrame("late", AudioChunk(b"audio", FORMAT, clock(), 1), True)
    )
    manager.finalize_utterance(
        SpeechEnd("late", clock(), clock(), b"audio", FORMAT, "end_silence")
    )
    assert adapter.finish_entered.wait(timeout=1)

    clock.advance(0.03)
    manager.expire_ticket(first)
    assert require_outcome(first).sources[0].status == "deadline_exceeded"

    adapter.result = AdapterFinalResult("success", text="next")
    second = manager.begin_utterance(SpeechStart("next", clock(), 0))
    manager.accept_frame(
        SpeechFrame("next", AudioChunk(b"next-audio", FORMAT, clock(), 1), True)
    )
    manager.finalize_utterance(
        SpeechEnd(
            "next",
            clock(),
            clock(),
            b"next-audio",
            FORMAT,
            "end_silence",
        )
    )
    finish_release.set()

    second_outcome = require_outcome(second)
    assert second_outcome.sources[0].status == "success"
    assert second_outcome.candidates[0].text == "next"
    wait_until(lambda: manager.diagnostics().late_results_suppressed == 1)
    assert adapter.start_count == 2
    assert manager.stop(clock() + 1)


def test_stop_during_finalization_is_bounded_and_late_result_is_inert() -> None:
    finish_release = threading.Event()
    adapter = RecordingAdapter(
        AdapterFinalResult("success", text="late command"),
        finish_release=finish_release,
    )
    manager = make_manager(adapter)
    ticket = stream_utterance(manager, "stop", (b"audio",))
    assert adapter.finish_entered.wait(timeout=1)

    assert not manager.stop(time.monotonic() + 0.01)
    assert require_outcome(ticket).sources[0].status == "stopped"
    finish_release.set()
    manager.join(timeout=1)

    assert ticket.outcome is not None
    assert ticket.outcome.candidates == ()
    assert manager.state == "stopped"


def test_stop_before_start_disposes_adapter_on_its_owner_worker() -> None:
    adapter = RecordingAdapter(AdapterFinalResult("no_text"))
    manager = StreamingRecognitionManager(adapter, PROFILE)

    assert manager.stop(time.monotonic() + 1)

    assert adapter.close_count == 1
    assert adapter.worker_thread_id != threading.get_ident()


class RecordingAdapter:
    def __init__(
        self,
        result: object,
        *,
        raise_start: bool = False,
        raise_accept: bool = False,
        raise_finish: bool = False,
        raise_abort: bool = False,
        accept_release: threading.Event | None = None,
        finish_release: threading.Event | None = None,
    ) -> None:
        self.result = result
        self.raise_start = raise_start
        self.raise_accept = raise_accept
        self.raise_finish = raise_finish
        self.raise_abort = raise_abort
        self.accept_release = accept_release
        self.finish_release = finish_release
        self.accept_entered = threading.Event()
        self.finish_entered = threading.Event()
        self.accepted: list[bytes] = []
        self.start_count = 0
        self.abort_count = 0
        self.close_count = 0
        self.worker_thread_id = -1
        self.owner_thread_ids: set[int] = set()

    def _own(self) -> None:
        thread_id = threading.get_ident()
        self.worker_thread_id = thread_id
        self.owner_thread_ids.add(thread_id)

    def start_utterance(self, profile: RecognizerProfile) -> None:
        del profile
        self._own()
        self.start_count += 1
        if self.raise_start:
            raise RuntimeError("reset failed")

    def accept_audio(self, pcm: bytes) -> None:
        self._own()
        self.accept_entered.set()
        if self.accept_release is not None:
            assert self.accept_release.wait(timeout=2)
        self.accepted.append(pcm)
        if self.raise_accept:
            raise RuntimeError("accept failed")

    def finish_utterance(self) -> AdapterFinalResult:
        self._own()
        self.finish_entered.set()
        if self.finish_release is not None:
            assert self.finish_release.wait(timeout=2)
        if self.raise_finish:
            raise RuntimeError("finish failed")
        return self.result  # type: ignore[return-value]

    def abort_utterance(self) -> None:
        self._own()
        self.abort_count += 1
        if self.raise_abort:
            raise RuntimeError("abort reset failed")

    def close(self) -> None:
        self._own()
        self.close_count += 1


class FakeClock:
    def __init__(self) -> None:
        self.value = 100.0

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


def make_manager(adapter: Any, **kwargs: Any) -> StreamingRecognitionManager:
    manager = StreamingRecognitionManager(adapter, PROFILE, **kwargs)
    manager.start()
    return manager


def stream_utterance(
    manager: StreamingRecognitionManager,
    utterance_id: str,
    chunks: tuple[bytes, ...],
) -> RecognitionTicket:
    ticket = manager.begin_utterance(speech_start(utterance_id))
    for sequence, pcm in enumerate(chunks):
        manager.accept_frame(speech_frame(utterance_id, pcm, sequence))
    manager.finalize_utterance(speech_end(utterance_id, b"".join(chunks)))
    return ticket


def speech_start(utterance_id: str) -> SpeechStart:
    return SpeechStart(utterance_id, time.monotonic(), 0)


def speech_frame(utterance_id: str, pcm: bytes, sequence: int) -> SpeechFrame:
    return SpeechFrame(
        utterance_id,
        AudioChunk(pcm, FORMAT, time.monotonic(), sequence),
        True,
    )


def speech_end(utterance_id: str, pcm: bytes) -> SpeechEnd:
    now = time.monotonic()
    return SpeechEnd(utterance_id, now - 0.1, now, pcm, FORMAT, "end_silence")


def require_outcome(ticket: RecognitionTicket) -> Any:
    outcome = ticket.wait(timeout=1)
    assert outcome is not None
    return outcome


def wait_until(predicate: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 1
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("condition did not become true")
        time.sleep(0.001)
