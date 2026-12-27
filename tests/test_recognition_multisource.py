# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
import time
from collections.abc import Callable

import pytest

from voice_muffin.audio.spans import SampleSpan
from voice_muffin.core.events import AudioChunk, AudioFormat, SpeechEnd, SpeechFrame, SpeechStart
from voice_muffin.recognition.model import (
    AdapterFinalResult,
    AdapterTiming,
    RecognitionCandidate,
    RecognizerProfile,
    TimedWord,
)
from voice_muffin.recognition.streaming import (
    MultiSourceStreamingRecognitionManager,
    StreamingRecognitionManager,
)
from voice_muffin.recognition.window_vocabulary import (
    PreparedBiasVocabulary,
    WindowVocabularyInput,
)

FORMAT = AudioFormat(16000, 1, 2)


def test_dual_manager_fans_same_frame_general_first_and_aggregates_two_sources() -> None:
    calls: list[tuple[str, SpeechFrame]] = []
    general_adapter = FakeAdapter(AdapterFinalResult("success", text="arbitrary phrase"))
    bias_adapter = FakeAdapter(AdapterFinalResult("success", text="space"))
    general = ObservingLane(
        general_adapter,
        profile("general"),
        calls=calls,
    )
    bias = ObservingLane(
        bias_adapter,
        profile("command_bias"),
        calls=calls,
        bias_vocabulary_mode="command",
        fixed_bias_words=("space", "[unk]"),
        overflow_status="source_overloaded",
    )
    manager = MultiSourceStreamingRecognitionManager(
        (general, bias),
        bias_vocabulary_mode="command",
    )
    manager.start()

    ticket = manager.begin_utterance(speech_start("dual"))
    frame = speech_frame("dual", b"immutable", 1)
    admission = manager.admit_frame(frame)
    manager.finalize_utterance(speech_end("dual", b"immutable"))
    outcome = require_outcome(ticket)

    assert calls == [("general", frame), ("command_bias", frame)]
    assert admission.results == (("general", True), ("command_bias", True))
    assert general_adapter.accepted[0] is bias_adapter.accepted[0]
    assert [source.source for source in outcome.sources] == ["general", "command_bias"]
    assert [candidate.text for candidate in outcome.candidates] == [
        "arbitrary phrase",
        "space",
    ]
    assert manager.stop(time.monotonic() + 1)


def test_two_sources_keep_independent_timing_and_reject_cross_source_pairing() -> None:
    general_timing = AdapterTiming(
        16000,
        (TimedWord("space", "space", SampleSpan(0, 4), 0.8),),
        True,
    )
    bias_timing = AdapterTiming(
        16000,
        (TimedWord("space", "space", SampleSpan(1, 5), 0.9),),
        True,
    )
    general = StreamingRecognitionManager(
        FakeAdapter(AdapterFinalResult("success", text="space", timing=general_timing)),
        profile("general"),
    )
    bias = StreamingRecognitionManager(
        FakeAdapter(AdapterFinalResult("success", text="space", timing=bias_timing)),
        profile("command_bias"),
        bias_vocabulary_mode="command",
        fixed_bias_words=("space",),
        overflow_status="source_overloaded",
    )
    manager = MultiSourceStreamingRecognitionManager(
        (general, bias),
        bias_vocabulary_mode="command",
    )
    manager.start()
    ticket = manager.begin_utterance(speech_start("independent"))
    pcm = b"\0\0" * 8
    assert manager.accept_frame(speech_frame("independent", pcm, 1))
    manager.finalize_utterance(speech_end("independent", pcm))

    outcome = require_outcome(ticket)
    general_candidate, bias_candidate = outcome.candidates

    assert general_candidate.candidate_id == "independent:general:top"
    assert bias_candidate.candidate_id == "independent:command_bias:top"
    assert general_candidate.timing is not None
    assert bias_candidate.timing is not None
    assert general_candidate.timing.words[0].span == SampleSpan(0, 4)
    assert bias_candidate.timing.words[0].span == SampleSpan(1, 5)
    with pytest.raises(ValueError, match="sources"):
        RecognitionCandidate(
            source="general",
            text="space",
            tokens=("space",),
            candidate_id="independent:general:top",
            utterance_id="independent",
            timing=bias_candidate.timing,
        )
    assert manager.stop(time.monotonic() + 1)


def test_bias_overload_is_explicit_and_never_discards_general_frame() -> None:
    bias_release = threading.Event()
    general_adapter = FakeAdapter(AdapterFinalResult("success", text="general wins"))
    bias_adapter = FakeAdapter(
        AdapterFinalResult("success", text="partial forbidden"),
        accept_release=bias_release,
    )
    general = StreamingRecognitionManager(
        general_adapter,
        profile("general"),
        frame_queue_capacity=4,
    )
    bias = StreamingRecognitionManager(
        bias_adapter,
        profile("command_bias"),
        frame_queue_capacity=1,
        bias_vocabulary_mode="command",
        fixed_bias_words=("general", "wins"),
        overflow_status="source_overloaded",
    )
    manager = MultiSourceStreamingRecognitionManager(
        (general, bias),
        bias_vocabulary_mode="command",
    )
    manager.start()
    ticket = manager.begin_utterance(speech_start("overload"))

    assert manager.admit_frame(speech_frame("overload", b"one", 1)).general_admitted
    assert bias_adapter.accept_entered.wait(timeout=1)
    assert manager.admit_frame(speech_frame("overload", b"two", 2)).general_admitted
    third = manager.admit_frame(speech_frame("overload", b"three", 3))
    manager.finalize_utterance(speech_end("overload", b"onetwothree"))

    assert third.results == (("general", True), ("command_bias", False))
    bias_release.set()
    outcome = require_outcome(ticket)
    assert outcome.sources[0].status == "success"
    assert outcome.sources[0].frame_count == 3
    assert outcome.sources[1].status == "source_overloaded"
    assert outcome.sources[1].candidate is None
    assert [candidate.text for candidate in outcome.candidates] == ["general wins"]
    assert manager.stop(time.monotonic() + 1)


@pytest.mark.parametrize("bias_status", ["no_text", "recognizer_error"])
def test_general_candidate_survives_bias_no_text_or_error(bias_status: str) -> None:
    general = StreamingRecognitionManager(
        FakeAdapter(AdapterFinalResult("success", text="space")),
        profile("general"),
    )
    bias = StreamingRecognitionManager(
        FakeAdapter(AdapterFinalResult(bias_status)),  # type: ignore[arg-type]
        profile("command_bias"),
        bias_vocabulary_mode="command",
        fixed_bias_words=("space",),
        overflow_status="source_overloaded",
    )
    manager = MultiSourceStreamingRecognitionManager(
        (general, bias),
        bias_vocabulary_mode="command",
    )
    manager.start()
    ticket = manager.begin_utterance(speech_start(f"partial-{bias_status}"))
    manager.accept_frame(speech_frame(f"partial-{bias_status}", b"audio", 1))
    manager.finalize_utterance(speech_end(f"partial-{bias_status}", b"audio"))

    outcome = require_outcome(ticket)
    assert [source.status for source in outcome.sources] == ["success", bias_status]
    assert [candidate.text for candidate in outcome.candidates] == ["space"]
    assert manager.stop(time.monotonic() + 1)


def test_one_absolute_deadline_publishes_general_and_quarantines_stuck_bias() -> None:
    clock = FakeClock()
    bias_release = threading.Event()
    general_adapter = FakeAdapter(AdapterFinalResult("success", text="timely"))
    bias_adapter = FakeAdapter(
        AdapterFinalResult("success", text="late"),
        finish_release=bias_release,
    )
    general = StreamingRecognitionManager(
        general_adapter,
        profile("general"),
        finalize_timeout_ms=20,
        monotonic=clock,
    )
    bias = StreamingRecognitionManager(
        bias_adapter,
        profile("command_bias"),
        finalize_timeout_ms=20,
        bias_vocabulary_mode="command",
        fixed_bias_words=("late",),
        overflow_status="source_overloaded",
        monotonic=clock,
    )
    manager = MultiSourceStreamingRecognitionManager(
        (general, bias),
        bias_vocabulary_mode="command",
        monotonic=clock,
    )
    manager.start()
    ticket = manager.begin_utterance(SpeechStart("deadline", clock(), 0))
    manager.accept_frame(frame_at("deadline", b"audio", 1, clock()))
    manager.finalize_utterance(end_at("deadline", b"audio", clock()))
    assert bias_adapter.finish_entered.wait(timeout=1)

    wait_until(lambda: general_adapter.finish_count == 1)
    assert not ticket.done
    clock.advance(0.03)
    outcome = manager.expire_ticket(ticket)

    assert [source.status for source in outcome.sources] == [
        "success",
        "deadline_exceeded",
    ]
    assert [candidate.text for candidate in outcome.candidates] == ["timely"]
    assert manager.enabled_sources == ("general",)

    bias_release.set()
    wait_until(lambda: bias.diagnostics().late_results_suppressed == 1)
    assert manager.stop(clock() + 1)


def test_dynamic_vocabulary_is_prepared_and_applied_only_on_bias_worker() -> None:
    bias_adapter = FakeAdapter(
        AdapterFinalResult("success", text="switch to notepad"),
        lexicon_words={"notepad"},
    )
    general = StreamingRecognitionManager(
        FakeAdapter(AdapterFinalResult("no_text")),
        profile("general"),
    )
    bias = StreamingRecognitionManager(
        bias_adapter,
        profile("command_bias"),
        bias_vocabulary_mode="command_plus_context",
        fixed_bias_words=("switch", "to", "[unk]"),
        overflow_status="source_overloaded",
    )
    manager = MultiSourceStreamingRecognitionManager(
        (general, bias),
        bias_vocabulary_mode="command_plus_context",
    )
    manager.start()
    source = WindowVocabularyInput(("notepad", "private"), 2, 10)

    assert manager.offer_window_vocabulary(source)
    assert manager.wait_for_window_vocabulary(
        source.source_candidate_words,
        time.monotonic() + 1,
    )
    prepared = manager.prepared_bias_vocabulary
    assert prepared is not None
    assert prepared.dynamic_words == ("notepad",)
    assert prepared.omitted_oov_count == 1
    assert bias_adapter.lexicon_thread_ids == {bias_adapter.worker_thread_id}
    assert bias_adapter.worker_thread_id != threading.get_ident()

    ticket = manager.begin_utterance(speech_start("vocabulary"))
    manager.accept_frame(speech_frame("vocabulary", b"audio", 1))
    manager.finalize_utterance(speech_end("vocabulary", b"audio"))
    outcome = require_outcome(ticket)
    bias_candidate = outcome.sources[1].candidate
    assert bias_candidate is not None
    assert bias_candidate.bias_vocabulary_mode == "command_plus_context"
    assert bias_candidate.bias_vocabulary_version == prepared.version
    assert bias_adapter.applied == [prepared]
    assert manager.stop(time.monotonic() + 1)


def test_bias_worker_applies_configured_dynamic_word_cap_and_count_diagnostics() -> None:
    bias_adapter = FakeAdapter(
        AdapterFinalResult("no_text"),
        lexicon_words={"active", "second", "third"},
    )
    general = StreamingRecognitionManager(
        FakeAdapter(AdapterFinalResult("no_text")),
        profile("general"),
    )
    bias = StreamingRecognitionManager(
        bias_adapter,
        profile("command_bias"),
        bias_vocabulary_mode="command_plus_context",
        fixed_bias_words=("switch", "to", "[unk]"),
        bias_context_max_dynamic_words=2,
        overflow_status="source_overloaded",
    )
    manager = MultiSourceStreamingRecognitionManager(
        (general, bias),
        bias_vocabulary_mode="command_plus_context",
    )
    manager.start()
    source = WindowVocabularyInput(("active", "second", "third"), 3, 10)

    assert manager.offer_window_vocabulary(source)
    assert manager.wait_for_window_vocabulary(
        source.source_candidate_words,
        time.monotonic() + 1,
    )

    prepared = manager.prepared_bias_vocabulary
    diagnostics = manager.diagnostics().for_source("command_bias")
    assert prepared is not None
    assert prepared.dynamic_words == ("active", "second")
    assert prepared.truncated_count == 1
    assert diagnostics is not None
    assert diagnostics.bias_dynamic_word_count == 2
    assert diagnostics.bias_truncated_count == 1
    assert diagnostics.bias_dynamic_cap_reached
    assert manager.stop(time.monotonic() + 1)


def test_passive_vocabulary_mailbox_is_latest_only() -> None:
    lexicon_release = threading.Event()
    bias_adapter = FakeAdapter(
        AdapterFinalResult("no_text"),
        lexicon_words={"alpha", "beta", "gamma"},
        lexicon_release=lexicon_release,
    )
    general = StreamingRecognitionManager(
        FakeAdapter(AdapterFinalResult("no_text")),
        profile("general"),
    )
    bias = StreamingRecognitionManager(
        bias_adapter,
        profile("command_bias"),
        bias_vocabulary_mode="command_plus_context",
        fixed_bias_words=("space",),
        overflow_status="source_overloaded",
    )
    manager = MultiSourceStreamingRecognitionManager(
        (general, bias),
        bias_vocabulary_mode="command_plus_context",
    )
    manager.start()

    manager.offer_window_vocabulary(WindowVocabularyInput(("alpha",), 1, 1))
    assert bias_adapter.lexicon_entered.wait(timeout=1)
    manager.offer_window_vocabulary(WindowVocabularyInput(("beta",), 1, 2))
    manager.offer_window_vocabulary(WindowVocabularyInput(("gamma",), 1, 3))
    lexicon_release.set()
    assert manager.wait_for_window_vocabulary(("gamma",), time.monotonic() + 1)

    prepared = manager.prepared_bias_vocabulary
    assert prepared is not None
    assert prepared.source_candidate_words == ("gamma",)
    assert prepared.version == 2
    assert bias_adapter.lexicon_queries == ["alpha", "gamma"]
    assert manager.stop(time.monotonic() + 1)


class ObservingLane(StreamingRecognitionManager):
    def __init__(
        self,
        *args: object,
        calls: list[tuple[str, SpeechFrame]],
        **kwargs: object,
    ) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.calls = calls

    def accept_frame(self, event: SpeechFrame) -> bool:
        self.calls.append((self.profile.source, event))
        return super().accept_frame(event)


class FakeAdapter:
    def __init__(
        self,
        result: AdapterFinalResult,
        *,
        accept_release: threading.Event | None = None,
        finish_release: threading.Event | None = None,
        lexicon_words: set[str] | None = None,
        lexicon_release: threading.Event | None = None,
    ) -> None:
        self.result = result
        self.accept_release = accept_release
        self.finish_release = finish_release
        self.lexicon_words = lexicon_words or set()
        self.lexicon_release = lexicon_release
        self.accept_entered = threading.Event()
        self.finish_entered = threading.Event()
        self.accepted: list[bytes] = []
        self.applied: list[PreparedBiasVocabulary] = []
        self.lexicon_thread_ids: set[int] = set()
        self.lexicon_queries: list[str] = []
        self.lexicon_entered = threading.Event()
        self.worker_thread_id = -1
        self.finish_count = 0

    @property
    def model_lexicon(self) -> FakeAdapter:
        return self

    def contains(self, word: str) -> bool:
        self._own()
        self.lexicon_thread_ids.add(threading.get_ident())
        self.lexicon_queries.append(word)
        self.lexicon_entered.set()
        if self.lexicon_release is not None:
            assert self.lexicon_release.wait(timeout=2)
        return word in self.lexicon_words

    def apply_bias_vocabulary(self, vocabulary: PreparedBiasVocabulary) -> None:
        self._own()
        self.applied.append(vocabulary)

    def start_utterance(self, profile: RecognizerProfile) -> None:
        del profile
        self._own()

    def accept_audio(self, pcm: bytes) -> None:
        self._own()
        self.accept_entered.set()
        if self.accept_release is not None:
            assert self.accept_release.wait(timeout=2)
        self.accepted.append(pcm)

    def finish_utterance(self) -> AdapterFinalResult:
        self._own()
        self.finish_entered.set()
        if self.finish_release is not None:
            assert self.finish_release.wait(timeout=2)
        self.finish_count += 1
        return self.result

    def abort_utterance(self) -> None:
        self._own()

    def close(self) -> None:
        self._own()

    def _own(self) -> None:
        self.worker_thread_id = threading.get_ident()


class FakeClock:
    def __init__(self) -> None:
        self.value = 100.0

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


def profile(source: str) -> RecognizerProfile:
    return RecognizerProfile(source=source)  # type: ignore[arg-type]


def speech_start(utterance_id: str) -> SpeechStart:
    return SpeechStart(utterance_id, time.monotonic(), 0)


def speech_frame(utterance_id: str, pcm: bytes, sequence: int) -> SpeechFrame:
    return frame_at(utterance_id, pcm, sequence, time.monotonic())


def frame_at(
    utterance_id: str,
    pcm: bytes,
    sequence: int,
    timestamp: float,
) -> SpeechFrame:
    return SpeechFrame(
        utterance_id,
        AudioChunk(pcm, FORMAT, timestamp, sequence),
        True,
    )


def speech_end(utterance_id: str, pcm: bytes) -> SpeechEnd:
    return end_at(utterance_id, pcm, time.monotonic())


def end_at(utterance_id: str, pcm: bytes, timestamp: float) -> SpeechEnd:
    return SpeechEnd(
        utterance_id,
        timestamp - 0.1,
        timestamp,
        pcm,
        FORMAT,
        "end_silence",
    )


def require_outcome(ticket: object) -> object:
    outcome = ticket.wait(timeout=1)  # type: ignore[attr-defined]
    assert outcome is not None
    return outcome


def wait_until(predicate: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 1
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("condition did not become true")
        time.sleep(0.001)
