# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import replace
from typing import Literal

import pytest

from voice_muffin.audio.spans import (
    CanonicalAudioStore,
    CanonicalUtteranceAudio,
    SampleSpan,
)
from voice_muffin.commands.model import (
    DeclaredPayload,
    ProgramExecutionIdentity,
    TokenSpan,
)
from voice_muffin.core.events import AudioChunk, AudioFormat, SpeechEnd, SpeechFrame, SpeechStart
from voice_muffin.recognition.model import RecognizerProfile
from voice_muffin.recognition.payload import PayloadRecognition, UnavailablePayload
from voice_muffin.recognition.quality import (
    QualityAdapterResult,
    QualityProviderInfo,
    QualityPurpose,
)
from voice_muffin.recognition.quality_manager import (
    QualityRecognitionManager,
    ReplayInvariantError,
    ReplayToLiveCursor,
)


def test_replay_to_live_uses_one_gap_free_nondecreasing_cursor() -> None:
    audio = canonical_audio("cursor", 300)
    cursor = ReplayToLiveCursor("cursor", 7, audio.format, 100)

    replay = cursor.snapshot_replay(audio, 300, 60)
    live = cursor.accept_live(
        utterance_id="cursor",
        generation=7,
        audio_format=audio.format,
        start_sample=300,
        pcm=b"\1\0" * 50,
    )
    diagnostic = cursor.finish()

    assert [chunk.span for chunk in replay] == [
        SampleSpan(100, 160),
        SampleSpan(160, 220),
        SampleSpan(220, 280),
        SampleSpan(280, 300),
    ]
    assert live.span == SampleSpan(300, 350)
    assert diagnostic.replayed_sample_count == 200
    assert diagnostic.live_sample_count == 50
    assert diagnostic.handoff_sample == 300
    assert diagnostic.next_expected_sample == 350


def test_live_publication_racing_replay_is_drained_after_replay_without_duplication() -> None:
    BlockingCanonicalAudio.replay_entered = threading.Event()
    BlockingCanonicalAudio.replay_release = threading.Event()
    audio = BlockingCanonicalAudio(
        "race",
        AudioFormat(1000, 1, 2),
        b"\0\0" * 300,
        300,
    )
    cursor = ReplayToLiveCursor("race", 4, audio.format, 100)
    replay_result: list[object] = []
    worker = threading.Thread(
        target=lambda: replay_result.extend(cursor.snapshot_replay(audio, 300, 100))
    )

    worker.start()
    assert BlockingCanonicalAudio.replay_entered.wait(timeout=1)
    cursor.accept_live(
        utterance_id="race",
        generation=4,
        audio_format=audio.format,
        start_sample=300,
        pcm=b"\1\0" * 20,
    )
    assert cursor.drain_pending() == ()
    BlockingCanonicalAudio.replay_release.set()
    worker.join(timeout=1)
    assert not worker.is_alive()

    ordered = cursor.drain_pending()
    assert [chunk.source for chunk in ordered] == ["replay", "replay", "live"]
    assert [chunk.span for chunk in ordered] == [
        SampleSpan(100, 200),
        SampleSpan(200, 300),
        SampleSpan(300, 320),
    ]
    assert sum(chunk.span.sample_count for chunk in ordered) == 220
    assert len(replay_result) == 2
    cursor.finish()


@pytest.mark.parametrize(
    ("start_sample", "reason"),
    [(320, "gap"), (290, "overlap"), (250, "duplicate")],
)
def test_replay_to_live_rejects_gap_overlap_and_duplicate(
    start_sample: int,
    reason: str,
) -> None:
    audio = canonical_audio("cursor", 300)
    cursor = ReplayToLiveCursor("cursor", 1, audio.format, 100)
    cursor.snapshot_replay(audio, 300, 100)

    with pytest.raises(ReplayInvariantError) as raised:
        cursor.accept_live(
            utterance_id="cursor",
            generation=1,
            audio_format=audio.format,
            start_sample=start_sample,
            pcm=b"\0\0" * 20,
        )

    assert raised.value.reason == reason


@pytest.mark.parametrize(
    ("utterance_id", "generation", "audio_format", "reason"),
    [
        ("stale", 1, AudioFormat(1000, 1, 2), "stale_utterance"),
        ("cursor", 2, AudioFormat(1000, 1, 2), "stale_generation"),
        ("cursor", 1, AudioFormat(2000, 1, 2), "format_change"),
    ],
)
def test_replay_to_live_rejects_stale_identity_and_format(
    utterance_id: str,
    generation: int,
    audio_format: AudioFormat,
    reason: str,
) -> None:
    audio = canonical_audio("cursor", 300)
    cursor = ReplayToLiveCursor("cursor", 1, audio.format, 100)
    cursor.snapshot_replay(audio, 300, 100)

    with pytest.raises(ReplayInvariantError) as raised:
        cursor.accept_live(
            utterance_id=utterance_id,
            generation=generation,
            audio_format=audio_format,
            start_sample=300,
            pcm=b"\0\0" * 20,
        )

    assert raised.value.reason == reason


def test_one_provider_runs_q0_then_prefix_free_qpayload_without_model_reload() -> None:
    provider = FakeProvider(
        [
            QualityAdapterResult("success", "whole utterance is discarded"),
            QualityAdapterResult("success", "quality tail"),
        ]
    )
    manager, event = prepared_manager("restart", provider)
    store = retained_store(event)
    q0 = manager.discard_explicit_payload(event.utterance_id)

    recognition = manager.select_explicit_payload(
        event.utterance_id,
        declared_payload(event, 80),
        store.lease(event.utterance_id),
        identity=payload_identity(event),
        ended_at_monotonic=event.ended_at_monotonic,
    )

    assert q0 is not None
    assert q0.use == "discarded_because_payload"
    assert q0.text is None
    assert recognition.source == "quality"
    assert recognition.text == "quality tail"
    assert recognition.quality_outcome is not None
    assert recognition.quality_outcome.use == "timely_quality_payload"
    assert recognition.quality_outcome.provider_text_trace is not None
    assert (
        recognition.quality_outcome.provider_text_trace.raw_text
        == "quality tail"
    )
    assert (
        recognition.quality_outcome.provider_text_trace.published_text
        == "quality tail"
    )
    assert recognition.quality_outcome.replayed_sample_count == 80
    assert provider.starts == [
        ("restart", "whole_utterance", 0),
        ("restart", "explicit_payload", 80),
    ]
    assert not provider.q0_finish_started.is_set()
    assert b"".join(provider.sessions[1].accepted) == event.pcm[80 * 2 :]
    diagnostics = manager.diagnostics()
    assert diagnostics.provider_sessions_started == 2
    assert diagnostics.payload_sessions_started == 1
    assert diagnostics.payload_replayed_samples == 80
    store.release_retained(event.utterance_id, "test_complete")
    assert manager.stop(time.monotonic() + 1)
    assert store.diagnostics().active_lease_count == 0


def test_missing_q0_ticket_has_distinct_typed_fallback_evidence() -> None:
    provider = FakeProvider([QualityAdapterResult("success", "unused")])
    manager = QualityRecognitionManager(provider, RecognizerProfile())
    manager.start()
    event = speech_end("missing-ticket")
    store = retained_store(event)

    recognition = manager.select_explicit_payload(
        event.utterance_id,
        declared_payload(event, 80),
        store.lease(event.utterance_id),
        identity=payload_identity(event),
        ended_at_monotonic=event.ended_at_monotonic,
    )

    assert isinstance(recognition, PayloadRecognition)
    assert recognition.source == "general_fallback"
    assert recognition.fallback_reason == "q0_not_releasable"
    assert recognition.fallback_disposition == "ticket_unavailable"
    assert recognition.quality_outcome is not None
    assert recognition.quality_outcome.status == "cancelled"
    assert provider.starts == []
    store.release_retained(event.utterance_id, "test_complete")
    assert manager.stop(time.monotonic() + 1)


def test_qpayload_begin_is_nonblocking_and_finish_selects_the_same_ticket() -> None:
    payload_release = threading.Event()
    provider = FakeProvider(
        [
            QualityAdapterResult("success", "discarded whole utterance"),
            QualityAdapterResult("success", "quality tail"),
        ],
        payload_finish_release=payload_release,
    )
    manager, event = prepared_manager("split-selection", provider)
    store = retained_store(event)
    manager.discard_explicit_payload(event.utterance_id)

    started = time.perf_counter()
    handle = manager.begin_explicit_payload(
        event.utterance_id,
        declared_payload(event, 80),
        store.lease(event.utterance_id),
        identity=payload_identity(event),
        ended_at_monotonic=event.ended_at_monotonic,
    )
    elapsed = time.perf_counter() - started

    assert elapsed < 0.05
    assert provider.payload_finish_started.wait(timeout=1)
    assert handle.ticket.outcome is None
    payload_release.set()
    recognition = manager.finish_explicit_payload(handle)

    assert recognition.source == "quality"
    assert recognition.text == "quality tail"
    assert recognition.quality_outcome is not None
    assert recognition.quality_outcome.generation == handle.ticket.generation
    store.release_retained(event.utterance_id, "test_complete")
    assert manager.stop(time.monotonic() + 1)
    assert store.diagnostics().active_lease_count == 0


def test_quality_required_selection_never_manufactures_general_fallback() -> None:
    provider = FakeProvider(
        [
            QualityAdapterResult("success", "discarded whole utterance"),
            QualityAdapterResult("no_text"),
        ]
    )
    manager, event = prepared_manager("required-unavailable", provider)
    store = retained_store(event)
    manager.discard_explicit_payload(event.utterance_id)
    payload = replace(
        declared_payload(event, 80),
        text_policy="quality_required",
    )

    selection = manager.select_explicit_payload(
        event.utterance_id,
        payload,
        store.lease(event.utterance_id),
        identity=payload_identity(event),
        ended_at_monotonic=event.ended_at_monotonic,
    )

    assert isinstance(selection, UnavailablePayload)
    assert selection.fallback_reason == "quality_no_text"
    assert selection.quality_outcome is not None
    assert selection.quality_outcome.use == "quality_required_unavailable"
    assert selection.quality_outcome.text is None
    store.release_retained(event.utterance_id, "test_complete")
    assert manager.stop(time.monotonic() + 1)


def test_active_q0_audio_call_drains_before_qpayload_restart() -> None:
    q0_accept_release = threading.Event()
    provider = FakeProvider(
        [
            QualityAdapterResult("success", "whole utterance is discarded"),
            QualityAdapterResult("success", "quality tail"),
        ],
        q0_accept_release=q0_accept_release,
    )
    manager, event = prepared_manager("active-q0-audio", provider)
    assert provider.q0_accept_started.wait(timeout=1)
    store = retained_store(event)
    manager.discard_explicit_payload(event.utterance_id)
    releaser = threading.Timer(0.02, q0_accept_release.set)
    releaser.start()

    recognition = manager.select_explicit_payload(
        event.utterance_id,
        declared_payload(event, 80),
        store.lease(event.utterance_id),
        identity=payload_identity(event),
        ended_at_monotonic=event.ended_at_monotonic,
    )
    releaser.join(timeout=1)

    assert not releaser.is_alive()
    assert recognition.source == "quality"
    assert recognition.text == "quality tail"
    assert recognition.quality_outcome is not None
    assert recognition.quality_outcome.replayed_sample_count == 80
    assert provider.starts == [
        (event.utterance_id, "whole_utterance", 0),
        (event.utterance_id, "explicit_payload", 80),
    ]
    assert provider.sessions[0].closed
    store.release_retained(event.utterance_id, "test_complete")
    assert manager.stop(time.monotonic() + 1)
    assert store.diagnostics().active_lease_count == 0


def test_nonreleasable_q0_causes_immediate_general_fallback() -> None:
    q0_release = threading.Event()
    provider = FakeProvider(
        [
            QualityAdapterResult("success", "blocked q0"),
            QualityAdapterResult("success", "must not start"),
        ],
        q0_finish_release=q0_release,
    )
    manager, event = prepared_manager("blocked", provider)
    ticket = manager.ticket_for(event.utterance_id)
    assert ticket is not None
    assert ticket.request_q0_finish()
    assert provider.q0_finish_started.wait(timeout=1)
    store = retained_store(event)
    manager.discard_explicit_payload(event.utterance_id)

    started = time.perf_counter()
    recognition = manager.select_explicit_payload(
        event.utterance_id,
        declared_payload(event, 80),
        store.lease(event.utterance_id),
        identity=payload_identity(event),
        ended_at_monotonic=event.ended_at_monotonic,
    )
    elapsed = time.perf_counter() - started

    assert elapsed < 0.05
    assert recognition.source == "general_fallback"
    assert recognition.text == "general tail"
    assert recognition.fallback_reason == "q0_not_releasable"
    assert recognition.fallback_disposition == "decoder_busy"
    assert len(provider.starts) == 1
    assert store.diagnostics().active_lease_count == 0
    q0_release.set()
    store.release_retained(event.utterance_id, "test_complete")
    assert manager.stop(time.monotonic() + 1)


@pytest.mark.parametrize(
    ("consent", "expected_source", "expected_starts"),
    [
        (True, "quality", 1),
        (False, "general_fallback", 0),
    ],
)
def test_remote_lazy_qpayload_requires_consent_and_sends_only_bounded_tail(
    consent: bool,
    expected_source: str,
    expected_starts: int,
) -> None:
    provider = FakeProvider(
        [QualityAdapterResult("success", "remote payload")],
        transport="remote",
    )
    manager = QualityRecognitionManager(
        provider,
        RecognizerProfile(),
        eager_remote=False,
        remote_audio_consent=consent,
    )
    manager.start()
    event = speech_end(f"remote-{consent}")
    manager.begin_utterance(
        SpeechStart(event.utterance_id, event.started_at_monotonic, 0)
    )
    assert not manager.accept_frame(speech_frame(event))
    manager.finalize_utterance(event)
    store = retained_store(event)
    manager.discard_explicit_payload(event.utterance_id)

    recognition = manager.select_explicit_payload(
        event.utterance_id,
        declared_payload(event, 80),
        store.lease(event.utterance_id),
        identity=payload_identity(event),
        ended_at_monotonic=event.ended_at_monotonic,
    )

    assert recognition.source == expected_source
    assert len(provider.starts) == expected_starts
    if consent:
        assert provider.starts == [(event.utterance_id, "explicit_payload", 80)]
        assert b"".join(provider.sessions[0].accepted) == event.pcm[160:]
    else:
        assert recognition.fallback_reason == "provider_unavailable"
        assert recognition.fallback_disposition == "provider_absent"
    store.release_retained(event.utterance_id, "test_complete")
    assert manager.stop(time.monotonic() + 1)


def test_late_qpayload_falls_back_once_and_late_text_is_diagnostic_only() -> None:
    payload_release = threading.Event()
    suppressed: list[object] = []
    provider = FakeProvider(
        [
            QualityAdapterResult("success", "discarded q0"),
            QualityAdapterResult("success", "late private payload"),
        ],
        payload_finish_release=payload_release,
    )
    manager, event = prepared_manager(
        "late-payload",
        provider,
        payload_finalize_timeout_ms=30,
        suppressed_result_callback=suppressed.append,
    )
    store = retained_store(event)
    manager.discard_explicit_payload(event.utterance_id)

    recognition = manager.select_explicit_payload(
        event.utterance_id,
        declared_payload(event, 80),
        store.lease(event.utterance_id),
        identity=payload_identity(event),
        ended_at_monotonic=event.ended_at_monotonic,
    )

    assert recognition.source == "general_fallback"
    assert recognition.text == "general tail"
    assert recognition.fallback_reason == "quality_deadline"
    assert recognition.fallback_disposition == "late_suppressed"
    assert recognition.quality_outcome is not None
    assert recognition.quality_outcome.status == "deadline_exceeded"
    payload_release.set()
    assert wait_for(lambda: len(suppressed) == 1)
    assert not hasattr(suppressed[0], "text")
    assert manager.ticket_for(event.utterance_id) is not None
    store.release_retained(event.utterance_id, "test_complete")
    assert manager.stop(time.monotonic() + 1)


def test_stale_qpayload_generation_cannot_publish_after_replacement() -> None:
    payload_release = threading.Event()
    provider = FakeProvider(
        [
            QualityAdapterResult("success", "q0"),
            QualityAdapterResult("success", "stale payload text"),
        ],
        payload_finish_release=payload_release,
    )
    manager, event = prepared_manager(
        "stale-generation",
        provider,
        payload_finalize_timeout_ms=500,
    )
    store = retained_store(event)
    manager.discard_explicit_payload(event.utterance_id)
    first: list[PayloadRecognition] = []
    first_worker = threading.Thread(
        target=lambda: first.append(
            manager.select_explicit_payload(
                event.utterance_id,
                declared_payload(event, 80),
                store.lease(event.utterance_id),
                identity=payload_identity(event),
                ended_at_monotonic=event.ended_at_monotonic,
            )
        )
    )
    first_worker.start()
    assert provider.payload_finish_started.wait(timeout=1)

    replacement = manager.select_explicit_payload(
        event.utterance_id,
        declared_payload(event, 80),
        store.lease(event.utterance_id),
        identity=payload_identity(event),
        ended_at_monotonic=event.ended_at_monotonic,
    )
    payload_release.set()
    first_worker.join(timeout=1)

    assert not first_worker.is_alive()
    assert replacement.source == "general_fallback"
    assert replacement.fallback_reason == "q0_not_releasable"
    assert len(first) == 1
    stale = first[0]
    assert stale.source == "general_fallback"
    assert stale.fallback_reason == "cancelled"
    store.release_retained(event.utterance_id, "test_complete")
    assert manager.stop(time.monotonic() + 1)


@pytest.mark.parametrize(
    ("result", "fallback_reason"),
    [
        (QualityAdapterResult("no_text"), "quality_no_text"),
        (QualityAdapterResult("provider_error", detail="failed"), "quality_error"),
    ],
)
def test_payload_no_text_and_provider_error_use_exact_fallback_reason(
    result: QualityAdapterResult,
    fallback_reason: str,
) -> None:
    provider = FakeProvider(
        [QualityAdapterResult("success", "q0"), result]
    )
    manager, event = prepared_manager(fallback_reason, provider)
    store = retained_store(event)
    manager.discard_explicit_payload(event.utterance_id)

    recognition = manager.select_explicit_payload(
        event.utterance_id,
        declared_payload(event, 80),
        store.lease(event.utterance_id),
        identity=payload_identity(event),
        ended_at_monotonic=event.ended_at_monotonic,
    )

    assert recognition.source == "general_fallback"
    assert recognition.fallback_reason == fallback_reason
    assert recognition.fallback_disposition == "selection_error"
    store.release_retained(event.utterance_id, "test_complete")
    assert manager.stop(time.monotonic() + 1)


def test_payload_replay_overflow_uses_general_fallback_once() -> None:
    provider = FakeProvider(
        [
            QualityAdapterResult("success", "q0"),
            QualityAdapterResult("success", "must not publish"),
        ],
        payload_accept_error=OverflowError("bounded replay queue full"),
    )
    manager, event = prepared_manager("payload-overflow", provider)
    store = retained_store(event)
    manager.discard_explicit_payload(event.utterance_id)

    recognition = manager.select_explicit_payload(
        event.utterance_id,
        declared_payload(event, 80),
        store.lease(event.utterance_id),
        identity=payload_identity(event),
        ended_at_monotonic=event.ended_at_monotonic,
    )

    assert recognition.source == "general_fallback"
    assert recognition.fallback_reason == "quality_overflow"
    assert recognition.fallback_disposition == "selection_error"
    assert provider.sessions[1].closed
    store.release_retained(event.utterance_id, "test_complete")
    assert manager.stop(time.monotonic() + 1)


def prepared_manager(
    utterance_id: str,
    provider: FakeProvider,
    **kwargs: object,
) -> tuple[QualityRecognitionManager, SpeechEnd]:
    manager = QualityRecognitionManager(
        provider,
        RecognizerProfile(),
        **kwargs,  # type: ignore[arg-type]
    )
    manager.start()
    event = speech_end(utterance_id)
    manager.begin_utterance(
        SpeechStart(event.utterance_id, event.started_at_monotonic, 0)
    )
    assert manager.accept_frame(speech_frame(event))
    manager.finalize_utterance(event)
    assert wait_for(lambda: manager.diagnostics().provider_sessions_started == 1)
    return manager, event


def declared_payload(event: SpeechEnd, replay_start: int) -> DeclaredPayload:
    sample_count = len(event.pcm) // 2
    return DeclaredPayload(
        "open_tail_command",
        "dictation",
        TokenSpan(3, 5),
        "general tail",
        SampleSpan(100, sample_count),
        SampleSpan(replay_start, sample_count),
        "validated",
    )


def payload_identity(event: SpeechEnd) -> ProgramExecutionIdentity:
    return ProgramExecutionIdentity(
        utterance_id=event.utterance_id,
        program_id=f"{event.utterance_id}:program",
        candidate_id=f"{event.utterance_id}:general:top",
        program_source="general",
        endpoint_context_id=f"{event.utterance_id}:context",
        endpoint_generation=0,
    )


def retained_store(event: SpeechEnd) -> CanonicalAudioStore:
    store = CanonicalAudioStore()
    store.retain_speech_end(event)
    return store


def speech_end(utterance_id: str) -> SpeechEnd:
    now = time.monotonic()
    pcm = b"".join(index.to_bytes(2, "little") for index in range(160))
    return SpeechEnd(
        utterance_id,
        now,
        now + 0.001,
        pcm,
        AudioFormat(16000, 1, 2),
        "end_silence",
    )


def speech_frame(event: SpeechEnd) -> SpeechFrame:
    return SpeechFrame(
        event.utterance_id,
        AudioChunk(event.pcm, event.format, event.started_at_monotonic, 0),
        True,
    )


def canonical_audio(utterance_id: str, sample_count: int) -> CanonicalUtteranceAudio:
    return CanonicalUtteranceAudio(
        utterance_id,
        AudioFormat(1000, 1, 2),
        b"\0\0" * sample_count,
        sample_count,
    )


def wait_for(predicate: object, timeout: float = 1.0) -> bool:
    assert callable(predicate)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return bool(predicate())


class FakeProvider:
    def __init__(
        self,
        results: list[QualityAdapterResult],
        *,
        transport: Literal["local", "remote"] = "local",
        q0_accept_release: threading.Event | None = None,
        q0_finish_release: threading.Event | None = None,
        payload_finish_release: threading.Event | None = None,
        payload_accept_error: BaseException | None = None,
    ) -> None:
        self.info = QualityProviderInfo(
            "fake",
            "one-resident-model",
            transport,
            True,
            True,
            True,
            emits_cased_text=False,
        )
        self.results = deque(results)
        self.q0_accept_release = q0_accept_release
        self.q0_finish_release = q0_finish_release
        self.payload_finish_release = payload_finish_release
        self.payload_accept_error = payload_accept_error
        self.q0_accept_started = threading.Event()
        self.q0_finish_started = threading.Event()
        self.payload_finish_started = threading.Event()
        self.starts: list[tuple[str, QualityPurpose, int]] = []
        self.sessions: list[FakeSession] = []

    def start_session(
        self,
        *,
        utterance_id: str,
        purpose: QualityPurpose,
        profile: RecognizerProfile,
        origin_sample: int,
    ) -> FakeSession:
        del profile
        self.starts.append((utterance_id, purpose, origin_sample))
        release = (
            self.q0_finish_release
            if purpose == "whole_utterance"
            else self.payload_finish_release
        )
        started = (
            self.q0_finish_started
            if purpose == "whole_utterance"
            else self.payload_finish_started
        )
        session = FakeSession(
            f"{utterance_id}:{purpose}:q{len(self.sessions) + 1}",
            self.results.popleft(),
            self.q0_accept_release if purpose == "whole_utterance" else None,
            self.q0_accept_started if purpose == "whole_utterance" else None,
            release,
            started,
            self.payload_accept_error if purpose == "explicit_payload" else None,
        )
        self.sessions.append(session)
        return session

    def close(self) -> None:
        pass


class BlockingCanonicalAudio(CanonicalUtteranceAudio):
    replay_entered = threading.Event()
    replay_release = threading.Event()

    def iter_chunks(self, span: SampleSpan, max_samples: int) -> Iterator[bytes]:
        self.replay_entered.set()
        assert self.replay_release.wait(timeout=2)
        return super().iter_chunks(span, max_samples)


class FakeSession:
    def __init__(
        self,
        session_id: str,
        result: QualityAdapterResult,
        accept_release: threading.Event | None,
        accept_started: threading.Event | None,
        finish_release: threading.Event | None,
        finish_started: threading.Event,
        accept_error: BaseException | None,
    ) -> None:
        self.session_id = session_id
        self.result = result
        self.accept_release = accept_release
        self.accept_started = accept_started
        self.finish_release = finish_release
        self.finish_started = finish_started
        self.accept_error = accept_error
        self.accepted: list[bytes] = []
        self.closed = False

    def accept_audio(self, pcm: bytes) -> None:
        if self.accept_started is not None:
            self.accept_started.set()
        if self.accept_release is not None:
            assert self.accept_release.wait(timeout=2)
        if self.accept_error is not None:
            raise self.accept_error
        self.accepted.append(pcm)

    def finish(self) -> QualityAdapterResult:
        self.finish_started.set()
        if self.finish_release is not None:
            assert self.finish_release.wait(timeout=2)
        return self.result

    def cancel(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True
