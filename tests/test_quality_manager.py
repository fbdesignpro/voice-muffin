# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Literal

import pytest

from voice_muffin.core.events import AudioChunk, AudioFormat, SpeechEnd, SpeechFrame, SpeechStart
from voice_muffin.recognition.casing import CasingRepair, casing_lexicon_from_data
from voice_muffin.recognition.model import RecognizerProfile
from voice_muffin.recognition.quality import (
    QualityAdapterResult,
    QualityProviderInfo,
    QualityPurpose,
)
from voice_muffin.recognition.quality_manager import (
    QualityRecognitionManager,
    QualityRecognitionTicket,
)


def test_q0_starts_at_zero_and_receives_each_immutable_frame_once_in_order() -> None:
    provider = FakeProvider(results=[QualityAdapterResult("success", "quality words")])
    manager = quality_manager(provider)
    manager.start()
    event, frames = utterance("ordered", (b"\x01\x00" * 80, b"\x02\x00" * 80))

    ticket = manager.begin_utterance(
        SpeechStart(event.utterance_id, event.started_at_monotonic, 0)
    )
    for frame in frames:
        assert manager.accept_frame(frame)
    assert manager.finalize_utterance(event) is ticket
    outcome = manager.select_plain_payload(event.utterance_id, "general words")

    assert outcome is not None
    assert outcome.status == "success"
    assert outcome.use == "fast_plain_payload"
    assert outcome.text == "quality words"
    assert outcome.canonical_audio_span is not None
    assert outcome.canonical_audio_span.start_sample == 0
    assert outcome.canonical_audio_span.end_sample == 160
    assert provider.starts == [
        (event.utterance_id, "whole_utterance", 0, RecognizerProfile())
    ]
    session = provider.sessions[0]
    assert session.accepted == [frame.chunk.pcm for frame in frames]
    assert all(
        accepted is frame.chunk.pcm
        for accepted, frame in zip(session.accepted, frames, strict=True)
    )
    diagnostics = manager.diagnostics()
    assert diagnostics.accepted_frames == 2
    assert diagnostics.frame_admission_failures == 0
    assert manager.stop(time.monotonic() + 1)


@pytest.mark.parametrize(
    (
        "enabled",
        "transport",
        "eager_local",
        "eager_remote",
        "consent",
        "expected_status",
        "expected_starts",
    ),
    [
        (False, "local", True, False, False, "disabled", 0),
        (True, "local", False, False, False, "not_permitted", 0),
        (True, "local", True, False, False, "success", 1),
        (True, "remote", True, False, False, "not_permitted", 0),
        (True, "remote", True, True, False, "not_permitted", 0),
        (True, "remote", True, True, True, "success", 1),
    ],
)
def test_static_local_and_remote_eager_policy(
    enabled: bool,
    transport: Literal["local", "remote"],
    eager_local: bool,
    eager_remote: bool,
    consent: bool,
    expected_status: str,
    expected_starts: int,
) -> None:
    provider = FakeProvider(
        transport=transport,
        results=[QualityAdapterResult("success", "quality")],
    )
    manager = quality_manager(
        provider,
        enabled=enabled,
        eager_local=eager_local,
        eager_remote=eager_remote,
        remote_audio_consent=consent,
    )
    manager.start()
    event, frames = utterance(f"policy-{transport}", (b"\0\0" * 80,))

    manager.begin_utterance(
        SpeechStart(event.utterance_id, event.started_at_monotonic, 0)
    )
    admitted = manager.accept_frame(frames[0])
    manager.finalize_utterance(event)
    outcome = manager.select_plain_payload(event.utterance_id, "general")

    assert outcome is not None
    assert outcome.status == expected_status
    assert outcome.text == ("quality" if expected_status == "success" else "general")
    if expected_status == "success":
        assert outcome.fallback_reason is None
        assert outcome.fallback_disposition is None
    else:
        assert outcome.fallback_reason == "provider_unavailable"
        assert outcome.fallback_disposition == "provider_absent"
    assert admitted is (expected_starts == 1)
    assert len(provider.starts) == expected_starts
    assert manager.stop(time.monotonic() + 1)


def test_missing_provider_degrades_explicitly_without_audio_admission() -> None:
    manager = quality_manager(None, unavailable_detail="optional model path missing")
    manager.start()
    event, frames = utterance("missing", (b"\0\0" * 80,))

    manager.begin_utterance(
        SpeechStart(event.utterance_id, event.started_at_monotonic, 0)
    )
    assert not manager.accept_frame(frames[0])
    manager.finalize_utterance(event)
    outcome = manager.select_plain_payload(event.utterance_id, "general")

    assert outcome is not None
    assert outcome.status == "disabled"
    assert outcome.use == "general_fallback"
    assert outcome.text == "general"
    assert outcome.provider_id is None
    assert outcome.detail == "optional model path missing"
    assert outcome.fallback_reason == "provider_unavailable"
    assert outcome.fallback_disposition == "provider_absent"
    assert manager.stop(time.monotonic() + 1)


def test_nonstreaming_provider_is_not_started_eagerly() -> None:
    provider = FakeProvider(supports_streaming=False)
    manager = quality_manager(provider)
    manager.start()
    event, frames = utterance("nonstreaming", (b"\0\0" * 80,))
    manager.begin_utterance(
        SpeechStart(event.utterance_id, event.started_at_monotonic, 0)
    )

    assert not manager.accept_frame(frames[0])
    manager.finalize_utterance(event)
    outcome = manager.select_plain_payload(event.utterance_id, "general")

    assert outcome is not None
    assert outcome.status == "not_permitted"
    assert provider.starts == []
    assert manager.stop(time.monotonic() + 1)


def test_remote_cancellation_records_that_audio_may_have_left_machine() -> None:
    provider = FakeProvider(
        transport="remote",
        results=[QualityAdapterResult("success", "remote result")],
    )
    manager = quality_manager(
        provider,
        eager_remote=True,
        remote_audio_consent=True,
    )
    manager.start()
    event, frames = utterance("remote-cancel", (b"\0\0" * 80,))
    manager.begin_utterance(
        SpeechStart(event.utterance_id, event.started_at_monotonic, 0)
    )
    assert manager.accept_frame(frames[0])
    manager.finalize_utterance(event)

    outcome = manager.discard_control_program(event.utterance_id)

    assert outcome is not None
    assert outcome.use == "discarded_q0"
    assert outcome.detail is not None
    assert "may already have been transmitted" in outcome.detail
    assert manager.stop(time.monotonic() + 1)


def test_quality_overflow_isolated_and_incomplete_audio_never_finalizes() -> None:
    accept_release = threading.Event()
    provider = FakeProvider(
        results=[QualityAdapterResult("success", "must not publish")],
        accept_release=accept_release,
    )
    manager = quality_manager(provider, frame_queue_capacity=1)
    manager.start()
    event, frames = utterance(
        "overflow",
        (b"\x01\x00" * 80, b"\x02\x00" * 80),
    )
    manager.begin_utterance(
        SpeechStart(event.utterance_id, event.started_at_monotonic, 0)
    )

    assert manager.accept_frame(frames[0])
    assert provider.accept_started.wait(timeout=1)
    started = time.perf_counter()
    assert not manager.accept_frame(frames[1])
    producer_elapsed = time.perf_counter() - started
    manager.finalize_utterance(event)
    outcome = manager.select_plain_payload(event.utterance_id, "complete general")

    assert producer_elapsed < 0.05
    assert outcome is not None
    assert outcome.status == "overflow"
    assert outcome.use == "general_fallback"
    assert outcome.text == "complete general"
    assert outcome.fallback_reason == "quality_overflow"
    assert outcome.fallback_disposition == "selection_error"
    assert provider.sessions[0].finish_count == 0
    assert manager.diagnostics().frame_admission_failures == 1
    accept_release.set()
    assert manager.stop(time.monotonic() + 1)


def test_deadline_uses_general_fallback_and_suppresses_late_publication() -> None:
    finish_release = threading.Event()
    suppressed = []
    provider = FakeProvider(
        results=[QualityAdapterResult("success", "late quality")],
        finish_release=finish_release,
    )
    manager = quality_manager(
        provider,
        fast_finalize_timeout_ms=30,
        suppressed_result_callback=suppressed.append,
    )
    manager.start()
    event, frames = utterance("late", (b"\0\0" * 80,))
    manager.begin_utterance(
        SpeechStart(event.utterance_id, event.started_at_monotonic, 0)
    )
    assert manager.accept_frame(frames[0])
    manager.finalize_utterance(event)
    ticket = manager.ticket_for(event.utterance_id)
    assert ticket is not None
    assert ticket.request_q0_finish()
    assert provider.finish_started.wait(timeout=1)

    outcome = manager.select_plain_payload(event.utterance_id, "general fallback")

    assert outcome is not None
    assert outcome.status == "deadline_exceeded"
    assert outcome.use == "general_fallback"
    assert outcome.text == "general fallback"
    assert outcome.fallback_reason == "quality_deadline"
    assert outcome.fallback_disposition == "late_suppressed"
    assert not outcome.decode_duration_known
    assert manager.diagnostics().cancellation_requests == 1
    finish_release.set()
    assert wait_for(lambda: len(suppressed) == 1)
    assert manager.diagnostics().late_results_suppressed == 1
    diagnostic = suppressed[0]
    assert diagnostic.utterance_id == event.utterance_id
    assert diagnostic.status == "success"
    assert diagnostic.decode_duration_ms >= 0.0
    assert diagnostic.deadline_lateness_ms >= 0.0
    assert not hasattr(diagnostic, "text")
    assert diagnostic.provider_text_trace is not None
    assert diagnostic.provider_text_trace.raw_text == "late quality"
    assert diagnostic.provider_text_trace.published_text == "late quality"
    assert manager.ticket_for(event.utterance_id) is not None
    assert manager.ticket_for(event.utterance_id).outcome == outcome  # type: ignore[union-attr]
    assert manager.stop(time.monotonic() + 1)


def test_slow_then_overflow_then_short_quality_work_recovers() -> None:
    finish_release = threading.Event()
    suppressed = []
    provider = FakeProvider(
        results=[
            QualityAdapterResult("success", "late quality"),
            QualityAdapterResult("success", "overflow session unused"),
            QualityAdapterResult("success", "recovered quality"),
        ],
        finish_release=finish_release,
    )
    manager = quality_manager(
        provider,
        fast_finalize_timeout_ms=30,
        frame_queue_capacity=1,
        suppressed_result_callback=suppressed.append,
    )
    manager.start()

    slow_event, slow_frames = utterance("slow", (b"\x01\x00" * 80,))
    slow_ticket = manager.begin_utterance(
        SpeechStart(slow_event.utterance_id, slow_event.started_at_monotonic, 0)
    )
    assert manager.accept_frame(slow_frames[0])
    manager.finalize_utterance(slow_event)
    assert slow_ticket.request_q0_finish()
    assert provider.finish_started.wait(timeout=1)
    slow_outcome = manager.select_plain_payload("slow", "slow fallback")
    assert slow_outcome is not None
    assert slow_outcome.status == "deadline_exceeded"

    overflow_event, overflow_frames = utterance(
        "during-overrun",
        (b"\x02\x00" * 80, b"\x03\x00" * 80),
    )
    manager.begin_utterance(
        SpeechStart(
            overflow_event.utterance_id,
            overflow_event.started_at_monotonic,
            0,
        )
    )
    assert manager.accept_frame(overflow_frames[0])
    started = time.perf_counter()
    assert not manager.accept_frame(overflow_frames[1])
    assert time.perf_counter() - started < 0.05
    manager.finalize_utterance(overflow_event)
    overflow_outcome = manager.select_plain_payload(
        "during-overrun",
        "overflow fallback",
    )
    assert overflow_outcome is not None
    assert overflow_outcome.status == "overflow"
    assert overflow_outcome.text == "overflow fallback"

    finish_release.set()
    assert wait_for(lambda: len(suppressed) == 1)
    assert wait_for(lambda: len(provider.sessions) >= 2)

    recovered_event, recovered_frames = utterance(
        "recovered",
        (b"\x04\x00" * 80,),
    )
    manager.begin_utterance(
        SpeechStart(
            recovered_event.utterance_id,
            recovered_event.started_at_monotonic,
            0,
        )
    )
    assert manager.accept_frame(recovered_frames[0])
    manager.finalize_utterance(recovered_event)
    recovered = manager.select_plain_payload("recovered", "recovery fallback")

    assert recovered is not None
    assert recovered.status == "success"
    assert recovered.text == "recovered quality"
    assert manager.diagnostics().frame_admission_failures == 1
    assert manager.stop(time.monotonic() + 1)


def test_closed_discard_never_joins_a_blocked_quality_finalizer() -> None:
    finish_release = threading.Event()
    provider = FakeProvider(
        results=[QualityAdapterResult("success", "up two down three")],
        finish_release=finish_release,
    )
    manager = quality_manager(provider, fast_finalize_timeout_ms=500)
    manager.start()
    event, frames = utterance("closed", (b"\0\0" * 80,))
    manager.begin_utterance(
        SpeechStart(event.utterance_id, event.started_at_monotonic, 0)
    )
    assert manager.accept_frame(frames[0])
    manager.finalize_utterance(event)
    ticket = manager.ticket_for(event.utterance_id)
    assert ticket is not None
    assert ticket.request_q0_finish()
    assert provider.finish_started.wait(timeout=1)

    started = time.perf_counter()
    outcome = manager.discard_control_program(event.utterance_id)
    elapsed = time.perf_counter() - started

    assert elapsed < 0.05
    assert outcome is not None
    assert outcome.status == "cancelled"
    assert outcome.use == "discarded_q0"
    assert outcome.text is None
    assert manager.diagnostics().cancellation_requests == 1
    finish_release.set()
    assert manager.stop(time.monotonic() + 1)


def test_stop_publishes_terminal_state_and_quarantines_blocked_worker() -> None:
    finish_release = threading.Event()
    provider = FakeProvider(
        results=[QualityAdapterResult("success", "late")],
        finish_release=finish_release,
    )
    manager = quality_manager(provider)
    manager.start()
    event, frames = utterance("stop-blocked", (b"\0\0" * 80,))
    ticket = manager.begin_utterance(
        SpeechStart(event.utterance_id, event.started_at_monotonic, 0)
    )
    assert manager.accept_frame(frames[0])
    manager.finalize_utterance(event)
    assert ticket.request_q0_finish()
    assert provider.finish_started.wait(timeout=1)

    assert not manager.stop(time.monotonic() + 0.01)
    outcome = ticket.wait(timeout=0)

    assert outcome is not None
    assert outcome.status == "stopped"
    assert outcome.use == "general_fallback"
    assert outcome.fallback_reason == "provider_unavailable"
    assert outcome.fallback_disposition == "provider_absent"
    assert manager.diagnostics().quarantined
    finish_release.set()
    assert wait_for(lambda: manager.state == "stopped")
    assert manager.stop(time.monotonic() + 1)


def test_preselected_stop_materializes_exact_plain_fallback_once() -> None:
    event, _ = utterance("stopped-before-selection", (b"\0\0" * 80,))
    manager = quality_manager(None)
    manager.start()
    ticket = manager.begin_utterance(
        SpeechStart(event.utterance_id, event.started_at_monotonic, 0)
    )
    manager.finalize_utterance(event)
    assert ticket.stop()

    outcome = manager.select_plain_payload(
        event.utterance_id,
        "exact general fallback",
    )

    assert outcome is not None
    assert outcome.status == "stopped"
    assert outcome.use == "general_fallback"
    assert outcome.text == "exact general fallback"
    assert outcome.fallback_reason == "provider_unavailable"
    assert outcome.fallback_disposition == "provider_absent"
    repeated = manager.select_plain_payload(
        event.utterance_id,
        "different later fallback",
    )
    assert repeated is outcome
    assert repeated.text == "exact general fallback"
    assert manager.stop(time.monotonic() + 1)


@pytest.mark.parametrize(
    ("result", "finish_error", "status"),
    [
        (QualityAdapterResult("no_text"), None, "no_text"),
        (None, RuntimeError("final failed"), "provider_error"),
    ],
)
def test_no_text_and_provider_finalization_error_use_general_fallback(
    result: QualityAdapterResult | None,
    finish_error: BaseException | None,
    status: str,
) -> None:
    provider = FakeProvider(results=[result], finish_error=finish_error)
    manager = quality_manager(provider)
    manager.start()
    event, frames = utterance(status, (b"\0\0" * 80,))
    manager.begin_utterance(
        SpeechStart(event.utterance_id, event.started_at_monotonic, 0)
    )
    assert manager.accept_frame(frames[0])
    manager.finalize_utterance(event)

    outcome = manager.select_plain_payload(event.utterance_id, "general")

    assert outcome is not None
    assert outcome.status == status
    assert outcome.use == "general_fallback"
    assert outcome.text == "general"
    assert outcome.fallback_reason == (
        "quality_no_text" if status == "no_text" else "quality_error"
    )
    assert outcome.fallback_disposition == "selection_error"
    assert manager.stop(time.monotonic() + 1)


def test_provider_startup_error_is_per_utterance_and_does_not_stop_manager() -> None:
    provider = FakeProvider(start_error=RuntimeError("start failed"))
    manager = quality_manager(provider)
    manager.start()
    event, frames = utterance("start-error", (b"\0\0" * 80,))
    manager.begin_utterance(
        SpeechStart(event.utterance_id, event.started_at_monotonic, 0)
    )
    assert manager.accept_frame(frames[0])
    manager.finalize_utterance(event)

    outcome = manager.select_plain_payload(event.utterance_id, "general")

    assert outcome is not None
    assert outcome.status == "provider_error"
    assert outcome.text == "general"
    assert manager.state == "running"
    assert manager.stop(time.monotonic() + 1)


def test_one_provider_creates_isolated_sequential_sessions_and_stop_is_idempotent() -> None:
    provider = FakeProvider(
        results=deque(
            (
                QualityAdapterResult("success", "first quality"),
                QualityAdapterResult("success", "second quality"),
            )
        )
    )
    manager = quality_manager(provider)
    manager.start()
    outcomes = []
    for sample_value, utterance_id in enumerate(("first", "second"), start=1):
        event, frames = utterance(
            utterance_id,
            (bytes((sample_value, 0)) * 80,),
        )
        manager.begin_utterance(
            SpeechStart(utterance_id, event.started_at_monotonic, 0)
        )
        assert manager.accept_frame(frames[0])
        manager.finalize_utterance(event)
        outcomes.append(manager.select_plain_payload(utterance_id, "general"))
        manager.release_ticket(utterance_id)

    assert [value.text for value in outcomes if value is not None] == [
        "first quality",
        "second quality",
    ]
    assert len(provider.sessions) == 2
    assert provider.sessions[0] is not provider.sessions[1]
    assert provider.sessions[0].accepted != provider.sessions[1].accepted
    deadline = time.monotonic() + 1
    assert manager.stop(deadline)
    assert manager.stop(deadline)
    assert provider.close_count == 1


def test_quality_text_is_recased_before_publication() -> None:
    provider = FakeProvider(
        results=[QualityAdapterResult("success", "  i   won on monday  ")]
    )
    manager = quality_manager(provider, casing_repair=_casing_repair())
    manager.start()
    event, frames = utterance("recased", (b"\x01\x00" * 80,))

    manager.begin_utterance(
        SpeechStart(event.utterance_id, event.started_at_monotonic, 0)
    )
    for frame in frames:
        assert manager.accept_frame(frame)
    manager.finalize_utterance(event)
    outcome = manager.select_plain_payload(event.utterance_id, "i won on monday")

    assert outcome is not None
    assert outcome.status == "success"
    assert outcome.text == "I won on Monday"
    trace = outcome.provider_text_trace
    assert trace is not None
    assert trace.raw_text == "  i   won on monday  "
    assert trace.canonical_text == "i won on monday"
    assert trace.published_text == "I won on Monday"
    assert tuple(
        (repair.token_index, repair.before, repair.after)
        for repair in trace.casing_repairs
    ) == ((0, "i", "I"), (3, "monday", "Monday"))
    assert manager.diagnostics().casing_repairs == 2
    assert manager.stop(time.monotonic() + 1)


def test_a_cased_quality_provider_is_never_recased() -> None:
    provider = FakeProvider(
        results=[QualityAdapterResult("success", "i won on monday")],
        emits_cased_text=True,
    )
    manager = quality_manager(provider, casing_repair=_casing_repair())
    manager.start()
    event, frames = utterance("cased", (b"\x01\x00" * 80,))

    manager.begin_utterance(
        SpeechStart(event.utterance_id, event.started_at_monotonic, 0)
    )
    for frame in frames:
        assert manager.accept_frame(frame)
    manager.finalize_utterance(event)
    outcome = manager.select_plain_payload(event.utterance_id, "fallback")

    assert outcome is not None
    assert outcome.text == "i won on monday"
    assert outcome.provider_text_trace is not None
    assert outcome.provider_text_trace.raw_text == "i won on monday"
    assert outcome.provider_text_trace.canonical_text == "i won on monday"
    assert outcome.provider_text_trace.published_text == "i won on monday"
    assert outcome.provider_text_trace.casing_repairs == ()
    assert manager.diagnostics().casing_repairs == 0
    assert manager.stop(time.monotonic() + 1)


def test_q0_handshake_stamps_are_ordered_on_the_ticket_clock() -> None:
    clock = FakeClock(10.0)
    ticket = QualityRecognitionTicket(
        "stamped",
        "whole_utterance",
        FakeProvider(results=[]).info,
        created_monotonic=clock(),
        monotonic=clock,
    )
    assert ticket.publish_endpoint(clock.now + 5.0, 160)

    clock.now = 11.0
    assert ticket.request_q0_finish()
    clock.now = 11.5
    # A repeated request keeps the first stamp: routing asked once.
    assert ticket.request_q0_finish()
    clock.now = 12.0
    assert ticket.wait_for_q0_finish_request()
    ticket.record_finish_started(clock())
    assert ticket.record_adapter_result(
        QualityAdapterResult("success", "quality words"),
        completed_monotonic=13.0,
        decode_duration_ms=250.0,
        casing_repair_ms=0.5,
    )
    clock.now = 14.0
    outcome = ticket.select_plain_payload("general words")

    assert outcome.finish_requested_monotonic == 11.0
    assert outcome.finish_started_monotonic == 12.0
    assert outcome.completed_monotonic == 13.0
    assert outcome.decode_duration_ms == 250.0
    assert outcome.casing_repair_ms == 0.5


def test_q0_discarded_before_any_request_has_no_handshake_stamps() -> None:
    clock = FakeClock(10.0)
    ticket = QualityRecognitionTicket(
        "discarded",
        "whole_utterance",
        FakeProvider(results=[]).info,
        created_monotonic=clock(),
        monotonic=clock,
    )
    assert ticket.publish_endpoint(clock.now + 5.0, 160)

    outcome = ticket.discard("discarded_q0", detail="closed command")

    assert outcome.use == "discarded_q0"
    assert outcome.finish_requested_monotonic is None
    assert outcome.finish_started_monotonic is None
    assert outcome.casing_repair_ms is None


def test_worker_records_request_pickup_result_order_and_provider_device() -> None:
    provider = FakeProvider(
        results=[QualityAdapterResult("success", "  i   won on monday  ")],
        device="cuda",
        compute_type="float16",
    )
    manager = quality_manager(provider, casing_repair=_casing_repair())
    manager.start()
    event, frames = utterance("handshake", (b"\x01\x00" * 80,))

    manager.begin_utterance(
        SpeechStart(event.utterance_id, event.started_at_monotonic, 0)
    )
    for frame in frames:
        assert manager.accept_frame(frame)
    manager.finalize_utterance(event)
    outcome = manager.select_plain_payload(event.utterance_id, "fallback")

    assert outcome is not None
    assert outcome.status == "success"
    requested = outcome.finish_requested_monotonic
    started = outcome.finish_started_monotonic
    completed = outcome.completed_monotonic
    assert requested is not None and started is not None and completed is not None
    assert requested <= started <= completed
    assert outcome.casing_repair_ms is not None and outcome.casing_repair_ms >= 0
    assert (outcome.device, outcome.compute_type) == ("cuda", "float16")
    assert manager.stop(time.monotonic() + 1)


def _casing_repair() -> CasingRepair:
    return CasingRepair(
        casing_lexicon_from_data(
            {
                "schema_version": 1,
                "locale": "en-US",
                "entries": {"i": "I", "monday": "Monday"},
            }
        )
    )


def quality_manager(
    provider: FakeProvider | None,
    **kwargs: object,
) -> QualityRecognitionManager:
    return QualityRecognitionManager(
        provider,
        RecognizerProfile(),
        **kwargs,  # type: ignore[arg-type]
    )


def utterance(
    utterance_id: str,
    pcm_frames: tuple[bytes, ...],
) -> tuple[SpeechEnd, tuple[SpeechFrame, ...]]:
    audio_format = AudioFormat(16000, 1, 2)
    started = time.monotonic()
    frames = tuple(
        SpeechFrame(
            utterance_id,
            AudioChunk(pcm, audio_format, started, sequence),
            True,
        )
        for sequence, pcm in enumerate(pcm_frames)
    )
    return (
        SpeechEnd(
            utterance_id,
            started,
            started + 0.001,
            b"".join(pcm_frames),
            audio_format,
            "end_silence",
        ),
        frames,
    )


def wait_for(predicate: object, timeout: float = 1.0) -> bool:
    assert callable(predicate)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return bool(predicate())


class FakeClock:
    """A manually advanced monotonic clock for single-threaded ticket tests."""

    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class FakeProvider:
    def __init__(
        self,
        *,
        transport: Literal["local", "remote"] = "local",
        supports_streaming: bool = True,
        results: list[QualityAdapterResult | None]
        | deque[QualityAdapterResult | None]
        | None = None,
        start_error: BaseException | None = None,
        finish_error: BaseException | None = None,
        accept_release: threading.Event | None = None,
        finish_release: threading.Event | None = None,
        emits_cased_text: bool = False,
        device: str | None = None,
        compute_type: str | None = None,
    ) -> None:
        self.info = QualityProviderInfo(
            "fake",
            "fake-model",
            transport,
            supports_streaming,
            True,
            True,
            emits_cased_text=emits_cased_text,
            device=device,
            compute_type=compute_type,
        )
        self.results = deque(results or [QualityAdapterResult("success", "quality")])
        self.start_error = start_error
        self.finish_error = finish_error
        self.accept_release = accept_release
        self.finish_release = finish_release
        self.accept_started = threading.Event()
        self.finish_started = threading.Event()
        self.starts: list[tuple[str, QualityPurpose, int, RecognizerProfile]] = []
        self.sessions: list[FakeSession] = []
        self.close_count = 0

    def start_session(
        self,
        *,
        utterance_id: str,
        purpose: QualityPurpose,
        profile: RecognizerProfile,
        origin_sample: int,
    ) -> FakeSession:
        self.starts.append((utterance_id, purpose, origin_sample, profile))
        if self.start_error is not None:
            raise self.start_error
        result = self.results.popleft()
        session = FakeSession(
            f"{utterance_id}:q{len(self.sessions) + 1}",
            result,
            finish_error=self.finish_error,
            accept_release=self.accept_release,
            finish_release=self.finish_release,
            accept_started=self.accept_started,
            finish_started=self.finish_started,
        )
        self.sessions.append(session)
        return session

    def close(self) -> None:
        self.close_count += 1


class FakeSession:
    def __init__(
        self,
        session_id: str,
        result: QualityAdapterResult | None,
        *,
        finish_error: BaseException | None,
        accept_release: threading.Event | None,
        finish_release: threading.Event | None,
        accept_started: threading.Event,
        finish_started: threading.Event,
    ) -> None:
        self.session_id = session_id
        self.result = result
        self.finish_error = finish_error
        self.accept_release = accept_release
        self.finish_release = finish_release
        self.accept_started = accept_started
        self.finish_started = finish_started
        self.accepted: list[bytes] = []
        self.finish_count = 0
        self.cancel_count = 0
        self.close_count = 0

    def accept_audio(self, pcm: bytes) -> None:
        self.accept_started.set()
        if self.accept_release is not None:
            assert self.accept_release.wait(timeout=2)
        self.accepted.append(pcm)

    def finish(self) -> QualityAdapterResult:
        self.finish_count += 1
        self.finish_started.set()
        if self.finish_release is not None:
            assert self.finish_release.wait(timeout=2)
        if self.finish_error is not None:
            raise self.finish_error
        assert self.result is not None
        return self.result

    def cancel(self) -> None:
        self.cancel_count += 1

    def close(self) -> None:
        self.close_count += 1
