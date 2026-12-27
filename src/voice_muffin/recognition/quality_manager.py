# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import math
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Literal, TypeAlias, TypeVar

from voice_muffin.audio.spans import (
    CanonicalAudioLease,
    CanonicalUtteranceAudio,
    SampleSpan,
)
from voice_muffin.core.events import AudioFormat, SpeechEnd, SpeechFrame, SpeechStart
from voice_muffin.recognition.casing import CasingRepair, emits_caseless_text
from voice_muffin.recognition.model import (
    RecognitionCasingRepair,
    RecognitionTextTrace,
    RecognizerProfile,
    is_canonical_recognition_text,
)
from voice_muffin.recognition.quality import (
    PayloadFallbackDisposition,
    PayloadFallbackReason,
    QualityAdapterResult,
    QualityAdapterStatus,
    QualityProviderInfo,
    QualityPurpose,
    QualityRecognitionOutcome,
    QualityRecognitionProvider,
    QualityRecognitionSession,
    QualityStatus,
    QualityUse,
    validate_payload_fallback_pair,
)

if TYPE_CHECKING:
    from voice_muffin.commands.model import DeclaredPayload, ProgramExecutionIdentity
    from voice_muffin.recognition.payload import PayloadSelection


ReplayChunkSource: TypeAlias = Literal["replay", "live"]
_ProviderOperation: TypeAlias = Literal[
    "start_session",
    "accept_audio",
    "finish",
    "cancel",
    "close",
]
ReplayFailureReason: TypeAlias = Literal[
    "format_change",
    "gap",
    "overlap",
    "duplicate",
    "stale_utterance",
    "stale_generation",
    "invalid_boundary",
    "already_finished",
]
_R = TypeVar("_R")


class ReplayInvariantError(ValueError):
    """A gap/duplication/staleness failure in one replay-to-live cursor."""

    def __init__(self, reason: ReplayFailureReason, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason


@dataclass(frozen=True)
class ReplayAudioChunk:
    utterance_id: str
    generation: int
    format: AudioFormat
    span: SampleSpan
    pcm: bytes
    source: ReplayChunkSource

    def __post_init__(self) -> None:
        if not self.utterance_id:
            raise ValueError("replay chunk utterance_id must not be empty")
        if not isinstance(self.generation, int) or isinstance(self.generation, bool):
            raise TypeError("replay chunk generation must be an integer")
        if self.generation < 0:
            raise ValueError("replay chunk generation must be non-negative")
        if not isinstance(self.pcm, bytes):
            raise TypeError("replay chunk PCM must be immutable bytes")
        frame_bytes = self.format.channels * self.format.sample_width_bytes
        if frame_bytes <= 0 or len(self.pcm) != self.span.sample_count * frame_bytes:
            raise ValueError("replay chunk PCM does not match its canonical sample span")


@dataclass(frozen=True)
class ReplayToLiveDiagnostics:
    utterance_id: str
    generation: int
    replay_start_sample: int
    handoff_sample: int | None
    next_expected_sample: int
    replayed_sample_count: int
    live_sample_count: int
    failed_reason: ReplayFailureReason | None
    finished: bool


class ReplayToLiveCursor:
    """One canonical cursor shared by replay and subsequent live publication."""

    def __init__(
        self,
        utterance_id: str,
        generation: int,
        audio_format: AudioFormat,
        replay_start_sample: int,
    ) -> None:
        if not isinstance(utterance_id, str) or not utterance_id:
            raise ValueError("replay cursor utterance_id must not be empty")
        if not isinstance(generation, int) or isinstance(generation, bool):
            raise TypeError("replay cursor generation must be an integer")
        if generation < 0:
            raise ValueError("replay cursor generation must be non-negative")
        if not isinstance(audio_format, AudioFormat):
            raise TypeError("replay cursor format must be an AudioFormat")
        if (
            not isinstance(replay_start_sample, int)
            or isinstance(replay_start_sample, bool)
        ):
            raise TypeError("replay_start_sample must be an integer")
        if replay_start_sample < 0:
            raise ValueError("replay_start_sample must be non-negative")
        self.utterance_id = utterance_id
        self.generation = generation
        self.format = audio_format
        self.replay_start_sample = replay_start_sample
        self._lock = threading.Lock()
        self._handoff_sample: int | None = None
        self._next_expected_sample = replay_start_sample
        self._replayed_sample_count = 0
        self._live_sample_count = 0
        self._failed_reason: ReplayFailureReason | None = None
        self._finished = False
        self._replay_published = False
        self._pending_replay: tuple[ReplayAudioChunk, ...] = ()
        self._pending_live: list[ReplayAudioChunk] = []
        self._replay_drained = False
        self._live_drained_count = 0

    def snapshot_replay(
        self,
        audio: CanonicalAudioLease | CanonicalUtteranceAudio,
        replay_through_sample: int,
        max_chunk_samples: int,
    ) -> tuple[ReplayAudioChunk, ...]:
        """Capture one exclusive handoff and cover its replay range exactly once."""

        if not isinstance(audio, CanonicalAudioLease | CanonicalUtteranceAudio):
            raise TypeError("replay audio must be canonical audio or a canonical lease")
        if not isinstance(replay_through_sample, int) or isinstance(
            replay_through_sample, bool
        ):
            raise TypeError("replay_through_sample must be an integer")
        if not isinstance(max_chunk_samples, int) or isinstance(max_chunk_samples, bool):
            raise TypeError("max_chunk_samples must be an integer")
        if max_chunk_samples <= 0:
            raise ValueError("max_chunk_samples must be positive")

        with self._lock:
            self._require_open()
            self._validate_identity(audio.utterance_id, audio.format, self.generation)
            if self._handoff_sample is not None:
                self._fail("duplicate", "replay snapshot was already published")
            if (
                replay_through_sample <= self.replay_start_sample
                or replay_through_sample > audio.sample_count
            ):
                self._fail(
                    "invalid_boundary",
                    "replay handoff is outside the canonical audio range",
                )
            self._handoff_sample = replay_through_sample
            self._next_expected_sample = replay_through_sample

        span = SampleSpan(self.replay_start_sample, replay_through_sample)
        chunks: list[ReplayAudioChunk] = []
        cursor = span.start_sample
        try:
            for pcm in audio.iter_chunks(span, max_chunk_samples):
                frame_bytes = audio.format.channels * audio.format.sample_width_bytes
                sample_count = len(pcm) // frame_bytes
                end = cursor + sample_count
                chunks.append(
                    ReplayAudioChunk(
                        self.utterance_id,
                        self.generation,
                        self.format,
                        SampleSpan(cursor, end),
                        pcm,
                        "replay",
                    )
                )
                cursor = end
        except Exception:
            with self._lock:
                self._failed_reason = self._failed_reason or "invalid_boundary"
            raise
        if cursor != replay_through_sample:
            with self._lock:
                self._fail("invalid_boundary", "replay chunks did not reach the handoff")
        with self._lock:
            self._require_open()
            self._replayed_sample_count = span.sample_count
            self._pending_replay = tuple(chunks)
            self._replay_published = True
            return self._pending_replay

    def accept_live(
        self,
        *,
        utterance_id: str,
        generation: int,
        audio_format: AudioFormat,
        start_sample: int,
        pcm: bytes,
    ) -> ReplayAudioChunk:
        """Accept only the exact next live range after the captured handoff."""

        if not isinstance(pcm, bytes):
            raise TypeError("live PCM must be immutable bytes")
        with self._lock:
            self._require_open()
            self._validate_identity(utterance_id, audio_format, generation)
            if not isinstance(start_sample, int) or isinstance(start_sample, bool):
                self._fail("invalid_boundary", "live start sample is not an integer")
            if start_sample < 0:
                self._fail("invalid_boundary", "live start sample is negative")
            frame_bytes = self.format.channels * self.format.sample_width_bytes
            if frame_bytes <= 0 or not pcm or len(pcm) % frame_bytes:
                self._fail(
                    "format_change",
                    "live PCM is empty or not aligned to the frozen audio format",
                )
            sample_count = len(pcm) // frame_bytes
            if self._handoff_sample is None:
                self._fail("invalid_boundary", "live audio arrived before replay snapshot")
            expected = self._next_expected_sample
            end_sample = start_sample + sample_count
            if start_sample > expected:
                self._fail("gap", f"live audio starts at {start_sample}, expected {expected}")
            if start_sample < expected:
                reason: ReplayFailureReason = (
                    "duplicate" if end_sample <= expected else "overlap"
                )
                self._fail(
                    reason,
                    f"live audio starts at {start_sample}, before cursor {expected}",
                )
            span = SampleSpan(start_sample, end_sample)
            self._next_expected_sample = end_sample
            self._live_sample_count += sample_count
            chunk = ReplayAudioChunk(
                utterance_id,
                generation,
                audio_format,
                span,
                pcm,
                "live",
            )
            self._pending_live.append(chunk)
            return chunk

    def drain_pending(self) -> tuple[ReplayAudioChunk, ...]:
        """Drain owner-worker audio in replay-before-live order."""

        with self._lock:
            self._require_open()
            if not self._replay_published:
                return ()
            replay = () if self._replay_drained else self._pending_replay
            live = tuple(self._pending_live[self._live_drained_count :])
            self._replay_drained = True
            self._live_drained_count = len(self._pending_live)
            return (*replay, *live)

    def finish(self) -> ReplayToLiveDiagnostics:
        with self._lock:
            self._require_open()
            if self._handoff_sample is None or not self._replay_published:
                self._fail("invalid_boundary", "cannot finish before replay snapshot")
            self._finished = True
            return self._diagnostics_locked()

    def cancel(self, reason: ReplayFailureReason = "already_finished") -> None:
        with self._lock:
            if not self._finished:
                self._failed_reason = self._failed_reason or reason
                self._finished = True

    def diagnostics(self) -> ReplayToLiveDiagnostics:
        with self._lock:
            return self._diagnostics_locked()

    def _validate_identity(
        self,
        utterance_id: str,
        audio_format: AudioFormat,
        generation: int,
    ) -> None:
        if utterance_id != self.utterance_id:
            self._fail("stale_utterance", "audio belongs to another utterance")
        if generation != self.generation:
            self._fail("stale_generation", "audio belongs to another decoder generation")
        if audio_format != self.format:
            self._fail("format_change", "audio format changed at replay/live handoff")

    def _require_open(self) -> None:
        if self._failed_reason is not None:
            raise ReplayInvariantError(
                self._failed_reason,
                f"replay cursor already failed: {self._failed_reason}",
            )
        if self._finished:
            raise ReplayInvariantError("already_finished", "replay cursor is finished")

    def _fail(self, reason: ReplayFailureReason, detail: str) -> None:
        self._failed_reason = self._failed_reason or reason
        self._finished = True
        raise ReplayInvariantError(reason, detail)

    def _diagnostics_locked(self) -> ReplayToLiveDiagnostics:
        return ReplayToLiveDiagnostics(
            self.utterance_id,
            self.generation,
            self.replay_start_sample,
            self._handoff_sample,
            self._next_expected_sample,
            self._replayed_sample_count,
            self._live_sample_count,
            self._failed_reason,
            self._finished,
        )


@dataclass(frozen=True)
class SuppressedQualityResult:
    """A provider completion observed after its authoritative outcome was frozen."""

    utterance_id: str
    quality_session_id: str | None
    provider_id: str | None
    model_id: str | None
    purpose: QualityPurpose
    status: QualityAdapterStatus
    completed_monotonic: float
    decode_duration_ms: float
    deadline_lateness_ms: float
    detail: str | None = None
    provider_text_trace: RecognitionTextTrace | None = None


@dataclass(frozen=True)
class QualityRecognitionDiagnostics:
    enabled: bool
    eager_permitted: bool
    policy_status: QualityStatus | None
    provider_id: str | None
    model_id: str | None
    transport: str | None
    queue_capacity: int
    queue_high_water_mark: int
    pending_frames: int
    accepted_frames: int
    frame_admission_failures: int
    producer_delay_ms_max: float
    late_results_suppressed: int
    cancellation_requests: int
    provider_sessions_started: int
    payload_sessions_started: int
    payload_replayed_samples: int
    payload_live_samples: int
    payload_handoff_sample: int | None
    quarantined: bool
    worker_error: str | None
    casing_repairs: int = 0


class QualityRecognitionTicket:
    """One Q0 result plus its later Vosk-authorized disposition."""

    def __init__(
        self,
        utterance_id: str,
        purpose: QualityPurpose,
        provider_info: QualityProviderInfo | None,
        *,
        created_monotonic: float,
        generation: int = 0,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if not utterance_id:
            raise ValueError("quality ticket utterance_id must not be empty")
        self.utterance_id = utterance_id
        self.purpose = purpose
        self.provider_info = provider_info
        self.created_monotonic = created_monotonic
        if not isinstance(generation, int) or isinstance(generation, bool):
            raise TypeError("quality ticket generation must be an integer")
        if generation < 0:
            raise ValueError("quality ticket generation must be non-negative")
        self.generation = generation
        self._monotonic = monotonic
        self._condition = threading.Condition()
        self._deadline_monotonic: float | None = None
        self._canonical_audio_span: SampleSpan | None = None
        self._quality_session_id: str | None = None
        self._started_monotonic: float | None = None
        self._raw_status: QualityStatus | None = None
        self._raw_text: str | None = None
        self._provider_text_trace: RecognitionTextTrace | None = None
        self._raw_completed_monotonic: float | None = None
        self._decode_duration_ms = 0.0
        self._raw_detail: str | None = None
        self._raw_fallback_reason: PayloadFallbackReason | None = None
        self._raw_fallback_disposition: PayloadFallbackDisposition | None = None
        self._replayed_sample_count = 0
        self._live_sample_count = 0
        self._handoff_sample: int | None = None
        self._q0_finish_requested = False
        # Timing-ledger stamps; first write wins and all are under the condition.
        self._finish_requested_monotonic: float | None = None
        self._finish_started_monotonic: float | None = None
        self._casing_repair_ms: float | None = None
        self._outcome: QualityRecognitionOutcome | None = None

    @property
    def deadline_monotonic(self) -> float | None:
        with self._condition:
            return self._deadline_monotonic

    @property
    def canonical_audio_span(self) -> SampleSpan | None:
        with self._condition:
            return self._canonical_audio_span

    @property
    def outcome(self) -> QualityRecognitionOutcome | None:
        with self._condition:
            return self._outcome

    @property
    def done(self) -> bool:
        return self.outcome is not None

    @property
    def provider_result_ready(self) -> bool:
        with self._condition:
            return self._raw_status is not None

    def publish_endpoint(self, deadline_monotonic: float, sample_count: int) -> bool:
        _validate_deadline(deadline_monotonic)
        if not isinstance(sample_count, int) or isinstance(sample_count, bool):
            raise TypeError("quality endpoint sample_count must be an integer")
        if sample_count < 0:
            raise ValueError("quality endpoint sample_count must be non-negative")
        span = None if sample_count == 0 else SampleSpan(0, sample_count)
        return self.publish_audio_span(deadline_monotonic, span)

    def publish_audio_span(
        self,
        deadline_monotonic: float,
        span: SampleSpan | None,
    ) -> bool:
        """Publish the one absolute deadline and canonical decoder input span."""

        _validate_deadline(deadline_monotonic)
        if span is not None and not isinstance(span, SampleSpan):
            raise TypeError("quality audio span must be a SampleSpan or None")
        with self._condition:
            if self._deadline_monotonic is not None:
                return (
                    self._deadline_monotonic == deadline_monotonic
                    and self._canonical_audio_span == span
                )
            self._deadline_monotonic = deadline_monotonic
            self._canonical_audio_span = span
            self._condition.notify_all()
            return True

    def record_audio_handoff(
        self,
        *,
        replayed_sample_count: int,
        live_sample_count: int,
        handoff_sample: int,
    ) -> None:
        for name, value in (
            ("replayed_sample_count", replayed_sample_count),
            ("live_sample_count", live_sample_count),
            ("handoff_sample", handoff_sample),
        ):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"quality {name} must be an integer")
            if value < 0:
                raise ValueError(f"quality {name} must be non-negative")
        with self._condition:
            self._replayed_sample_count = replayed_sample_count
            self._live_sample_count = live_sample_count
            self._handoff_sample = handoff_sample

    def request_q0_finish(self) -> bool:
        """Permit Q0 finalization when routing needs the whole phrase."""

        if self.purpose != "whole_utterance":
            raise RuntimeError("only Q0 can request whole-utterance finalization")
        with self._condition:
            deadline = self._deadline_monotonic
            if (
                self._outcome is not None
                or self._raw_status is not None
                or (deadline is not None and self._monotonic() >= deadline)
            ):
                return False
            self._q0_finish_requested = True
            if self._finish_requested_monotonic is None:
                self._finish_requested_monotonic = self._monotonic()
            self._condition.notify_all()
            return True

    def wait_for_q0_finish_request(self) -> bool:
        """Wait only until routing chooses Q0, discards it, or its deadline expires."""

        if self.purpose != "whole_utterance":
            raise RuntimeError("only Q0 can await whole-utterance finalization")
        with self._condition:
            deadline = self._deadline_monotonic
            if deadline is None:
                raise RuntimeError("quality deadline has not been published")
            while (
                not self._q0_finish_requested
                and self._outcome is None
                and self._raw_status is None
            ):
                remaining = deadline - self._monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(timeout=remaining)
            return (
                self._q0_finish_requested
                and self._outcome is None
                and self._raw_status is None
                and self._monotonic() < deadline
            )

    def record_finish_started(self, started_monotonic: float) -> None:
        """Stamp when the worker began the provider's terminal finish()."""

        _validate_deadline(started_monotonic)
        with self._condition:
            if self._finish_started_monotonic is None:
                self._finish_started_monotonic = started_monotonic

    def record_session_started(
        self,
        session_id: str,
        started_monotonic: float,
    ) -> bool:
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("quality session_id must not be empty")
        _validate_deadline(started_monotonic)
        with self._condition:
            if self._outcome is not None or self._quality_session_id is not None:
                return False
            self._quality_session_id = session_id
            self._started_monotonic = started_monotonic
            self._condition.notify_all()
            return True

    def record_adapter_result(
        self,
        result: QualityAdapterResult,
        *,
        completed_monotonic: float,
        decode_duration_ms: float,
        casing_repair_ms: float | None = None,
    ) -> bool:
        status: QualityStatus = result.status
        return self.record_failure_or_result(
            status,
            text=result.text or None,
            provider_text_trace=result.text_trace,
            detail=result.detail,
            completed_monotonic=completed_monotonic,
            decode_duration_ms=decode_duration_ms,
            casing_repair_ms=casing_repair_ms,
        )

    def record_failure_or_result(
        self,
        status: QualityStatus,
        *,
        text: str | None = None,
        provider_text_trace: RecognitionTextTrace | None = None,
        detail: str | None = None,
        fallback_reason: PayloadFallbackReason | None = None,
        fallback_disposition: PayloadFallbackDisposition | None = None,
        completed_monotonic: float | None = None,
        decode_duration_ms: float = 0.0,
        casing_repair_ms: float | None = None,
    ) -> bool:
        if status not in {
            "success",
            "no_text",
            "disabled",
            "not_permitted",
            "overflow",
            "deadline_exceeded",
            "cancelled",
            "provider_error",
            "stopped",
        }:
            raise ValueError(f"unsupported quality status: {status!r}")
        if status == "success" and not isinstance(text, str):
            raise ValueError("successful quality result needs text")
        if status != "success" and text is not None:
            raise ValueError("failed quality result cannot expose text")
        if provider_text_trace is not None and (
            status != "success"
            or not isinstance(provider_text_trace, RecognitionTextTrace)
            or provider_text_trace.redacted
            or text != provider_text_trace.published_text
        ):
            raise ValueError(
                "quality provider trace must match a successful provider result"
            )
        _validate_duration(decode_duration_ms)
        if casing_repair_ms is not None:
            _validate_duration(casing_repair_ms)
        if completed_monotonic is not None:
            _validate_deadline(completed_monotonic)
        if text is not None and not is_canonical_recognition_text(text):
            raise ValueError(
                "quality ticket text must be nonempty canonical recognition text"
            )
        if fallback_reason is None and fallback_disposition is not None:
            raise ValueError(
                "quality fallback disposition requires a fallback reason"
            )
        if fallback_reason is not None and fallback_disposition is None:
            fallback_disposition = _payload_fallback_disposition(fallback_reason)
        validate_payload_fallback_pair(
            fallback_reason,
            fallback_disposition,
        )
        selected_text = text
        with self._condition:
            if self._outcome is not None or self._raw_status is not None:
                return False
            self._raw_status = status
            self._raw_text = selected_text
            self._provider_text_trace = provider_text_trace
            self._raw_completed_monotonic = completed_monotonic
            self._decode_duration_ms = float(decode_duration_ms)
            if casing_repair_ms is not None:
                self._casing_repair_ms = float(casing_repair_ms)
            self._raw_detail = detail
            self._raw_fallback_reason = fallback_reason
            self._raw_fallback_disposition = fallback_disposition
            self._condition.notify_all()
            return True

    def select_plain_payload(
        self,
        general_fallback_text: str | None,
    ) -> QualityRecognitionOutcome:
        return self._select_whole_utterance(general_fallback_text, "fast_plain_payload")

    def select_whole_utterance(
        self,
        general_fallback_text: str | None,
    ) -> QualityRecognitionOutcome:
        return self._select_whole_utterance(general_fallback_text, "whole_utterance_candidate")

    def _select_whole_utterance(
        self,
        general_fallback_text: str | None,
        successful_use: Literal["fast_plain_payload", "whole_utterance_candidate"],
    ) -> QualityRecognitionOutcome:
        # Both APIs share one terminal selection; routing never extends the Q0 deadline.
        fallback = _validate_optional_canonical_text(general_fallback_text)
        self.request_q0_finish()
        with self._condition:
            if self._outcome is not None:
                self._materialize_general_fallback(fallback)
                return self._outcome
            deadline = self._deadline_monotonic
            if deadline is None:
                raise RuntimeError("quality deadline has not been published")

            while self._raw_status is None and self._outcome is None:
                remaining = deadline - self._monotonic()
                if remaining <= 0:
                    break
                self._condition.wait(timeout=remaining)
            if self._outcome is not None:
                return self._outcome

            completed = self._raw_completed_monotonic
            timely_success = (
                self._raw_status == "success"
                and self._raw_text is not None
                and completed is not None
                and completed <= deadline
            )
            if timely_success:
                status: QualityStatus = "success"
                use: QualityUse = successful_use
                text = self._raw_text
                detail = self._raw_detail
                fallback_reason: PayloadFallbackReason | None = None
                fallback_disposition: PayloadFallbackDisposition | None = None
            else:
                use = "general_fallback"
                text = fallback
                if self._raw_status is None or (
                    self._raw_status == "success"
                    and (completed is None or completed > deadline)
                ):
                    status = "deadline_exceeded"
                    detail = "quality result was unavailable at the SpeechEnd deadline"
                    completed = self._monotonic()
                else:
                    status = self._raw_status
                    detail = self._raw_detail
                fallback_reason = (
                    self._raw_fallback_reason
                    or _payload_fallback_reason(status)
                )
                fallback_disposition = (
                    self._raw_fallback_disposition
                    or _payload_fallback_disposition(fallback_reason)
                )
            self._outcome = self._make_outcome(
                status=status,
                use=use,
                text=text,
                completed_monotonic=completed,
                detail=detail,
                fallback_reason=fallback_reason,
                fallback_disposition=fallback_disposition,
            )
            self._condition.notify_all()
            return self._outcome

    def select_explicit_payload(
        self,
        general_fallback_text: str,
        *,
        allow_general_fallback: bool = True,
    ) -> QualityRecognitionOutcome:
        fallback = _validate_optional_canonical_text(general_fallback_text)
        if fallback is None:
            raise ValueError("an explicit payload requires nonempty fallback text")
        if not isinstance(allow_general_fallback, bool):
            raise TypeError("allow_general_fallback must be a boolean")
        with self._condition:
            if self._outcome is not None:
                if (
                    not allow_general_fallback
                    and self._outcome.use != "timely_quality_payload"
                ):
                    self._outcome = _as_quality_required_unavailable(
                        self._outcome
                    )
                elif allow_general_fallback:
                    self._materialize_general_fallback(fallback)
                return self._outcome
            deadline = self._deadline_monotonic
            if deadline is None:
                raise RuntimeError("quality deadline has not been published")

            while self._raw_status is None and self._outcome is None:
                remaining = deadline - self._monotonic()
                if remaining <= 0:
                    break
                self._condition.wait(timeout=remaining)
            if self._outcome is not None:
                return self._outcome

            completed = self._raw_completed_monotonic
            timely_success = (
                self._raw_status == "success"
                and self._raw_text is not None
                and completed is not None
                and completed <= deadline
            )
            if timely_success:
                status: QualityStatus = "success"
                use: QualityUse = "timely_quality_payload"
                text = self._raw_text
                detail = self._raw_detail
                fallback_reason: PayloadFallbackReason | None = None
                fallback_disposition: PayloadFallbackDisposition | None = None
            else:
                use = (
                    "general_fallback"
                    if allow_general_fallback
                    else "quality_required_unavailable"
                )
                text = fallback if allow_general_fallback else None
                if self._raw_status is None or (
                    self._raw_status == "success"
                    and (completed is None or completed > deadline)
                ):
                    status = "deadline_exceeded"
                    detail = "quality payload was unavailable at its absolute deadline"
                    fallback_reason = "quality_deadline"
                    fallback_disposition = "late_suppressed"
                    completed = self._monotonic()
                else:
                    status = self._raw_status
                    detail = self._raw_detail
                    fallback_reason = self._raw_fallback_reason or _payload_fallback_reason(
                        status
                    )
                    fallback_disposition = (
                        self._raw_fallback_disposition
                        or _payload_fallback_disposition(fallback_reason)
                    )
            self._outcome = self._make_outcome(
                status=status,
                use=use,
                text=text,
                completed_monotonic=completed,
                detail=detail,
                fallback_reason=fallback_reason,
                fallback_disposition=fallback_disposition,
            )
            self._condition.notify_all()
            return self._outcome

    def _materialize_general_fallback(self, fallback: str | None) -> None:
        """Bind a pre-existing failure disposition to its selected fallback."""

        outcome = self._outcome
        if outcome is None or outcome.use != "general_fallback":
            return
        reason = outcome.fallback_reason or _payload_fallback_reason(
            outcome.status
        )
        disposition = (
            outcome.fallback_disposition
            or _payload_fallback_disposition(reason)
        )
        selected_text = outcome.text
        if selected_text is None and fallback is not None:
            selected_text = fallback
        if (
            selected_text == outcome.text
            and reason == outcome.fallback_reason
            and disposition == outcome.fallback_disposition
        ):
            return
        self._outcome = replace(
            outcome,
            text=selected_text,
            fallback_reason=reason,
            fallback_disposition=disposition,
        )

    def discard(
        self,
        use: Literal[
            "discarded_q0",
            "discarded_because_payload",
            "general_fallback",
        ],
        *,
        detail: str,
    ) -> QualityRecognitionOutcome:
        now = self._monotonic()
        with self._condition:
            if self._outcome is not None:
                return self._outcome
            status = (
                self._raw_status
                if self._raw_status is not None and self._raw_status != "success"
                else "cancelled"
            )
            completed = self._raw_completed_monotonic or now
            selected_detail = self._raw_detail if status != "cancelled" else detail
            self._outcome = self._make_outcome(
                status=status,
                use=use,
                text=None,
                completed_monotonic=completed,
                detail=selected_detail,
            )
            self._condition.notify_all()
            return self._outcome

    def stop(
        self,
        detail: str = "quality recognition manager stopped",
        *,
        quality_required: bool = False,
        status: Literal["stopped", "cancelled"] = "stopped",
    ) -> bool:
        with self._condition:
            if self._outcome is not None:
                if (
                    quality_required
                    and self._outcome.use != "timely_quality_payload"
                ):
                    self._outcome = _as_quality_required_unavailable(
                        self._outcome
                    )
                return False
            self._outcome = self._make_outcome(
                status=status,
                use=(
                    "quality_required_unavailable"
                    if quality_required
                    else "general_fallback"
                ),
                text=None,
                completed_monotonic=self._monotonic(),
                detail=detail,
                fallback_reason=(
                    "cancelled"
                    if status == "cancelled"
                    else "provider_unavailable"
                ),
                fallback_disposition=(
                    "cancelled_before_selection"
                    if status == "cancelled"
                    else "provider_absent"
                ),
            )
            self._condition.notify_all()
            return True

    def wait(self, timeout: float | None = None) -> QualityRecognitionOutcome | None:
        if timeout is not None and timeout < 0:
            raise ValueError("quality ticket wait timeout must be non-negative")
        with self._condition:
            if self._outcome is None:
                self._condition.wait_for(lambda: self._outcome is not None, timeout)
            return self._outcome

    def _make_outcome(
        self,
        *,
        status: QualityStatus,
        use: QualityUse,
        text: str | None,
        completed_monotonic: float | None,
        detail: str | None,
        fallback_reason: PayloadFallbackReason | None = None,
        fallback_disposition: PayloadFallbackDisposition | None = None,
    ) -> QualityRecognitionOutcome:
        provider = self.provider_info
        return QualityRecognitionOutcome(
            utterance_id=self.utterance_id,
            quality_session_id=self._quality_session_id,
            provider_id=None if provider is None else provider.provider_id,
            model_id=None if provider is None else provider.model_id,
            purpose=self.purpose,
            status=status,
            canonical_audio_span=self._canonical_audio_span,
            text=text,
            use=use,
            started_monotonic=self._started_monotonic,
            completed_monotonic=completed_monotonic,
            decode_duration_ms=self._decode_duration_ms,
            decode_duration_known=self._raw_status is not None,
            detail=detail,
            generation=self.generation,
            replayed_sample_count=self._replayed_sample_count,
            live_sample_count=self._live_sample_count,
            handoff_sample=self._handoff_sample,
            fallback_reason=fallback_reason,
            fallback_disposition=fallback_disposition,
            provider_text_trace=self._provider_text_trace,
            finish_requested_monotonic=self._finish_requested_monotonic,
            finish_started_monotonic=self._finish_started_monotonic,
            casing_repair_ms=self._casing_repair_ms,
            device=None if provider is None else provider.device,
            compute_type=None if provider is None else provider.compute_type,
        )


@dataclass(frozen=True)
class ExplicitPayloadRecognitionHandle:
    """One started Qpayload whose authoritative text has not been selected yet."""

    utterance_id: str
    ticket: QualityRecognitionTicket
    declared_payload: DeclaredPayload
    identity: ProgramExecutionIdentity

    def __post_init__(self) -> None:
        from voice_muffin.commands.model import ProgramExecutionIdentity as IdentityType

        if not self.utterance_id:
            raise ValueError("explicit-payload handle utterance id must not be empty")
        if self.ticket.utterance_id != self.utterance_id:
            raise ValueError("explicit-payload ticket belongs to another utterance")
        if not isinstance(self.identity, IdentityType):
            raise TypeError("explicit-payload identity must be a program identity")
        if self.identity.utterance_id != self.utterance_id:
            raise ValueError("explicit-payload identity belongs to another utterance")


@dataclass(frozen=True)
class _Start:
    ticket: QualityRecognitionTicket


@dataclass(frozen=True)
class _Frame:
    ticket: QualityRecognitionTicket
    event: SpeechFrame


@dataclass(frozen=True)
class _Finish:
    ticket: QualityRecognitionTicket


@dataclass(frozen=True)
class _Cancel:
    ticket: QualityRecognitionTicket


@dataclass(frozen=True)
class _PayloadReplay:
    ticket: QualityRecognitionTicket
    audio: CanonicalAudioLease
    generation: int
    max_chunk_samples: int


@dataclass(frozen=True)
class _Stop:
    pass


_STOP = _Stop()
_Message: TypeAlias = _Start | _Frame | _Finish | _Cancel | _PayloadReplay | _Stop


@dataclass
class _Admission:
    ticket: QualityRecognitionTicket
    eager: bool
    policy_status: QualityStatus | None
    policy_detail: str | None
    admitted_frames: int = 0
    admitted_samples: int = 0
    terminal_enqueued: bool = False
    poisoned: QualityStatus | None = None
    payload_generation: int = 0
    payload_ticket: QualityRecognitionTicket | None = None


@dataclass
class _WorkerSession:
    ticket: QualityRecognitionTicket
    session: QualityRecognitionSession
    decode_duration_ms: float = 0.0


_ManagerState: TypeAlias = Literal["new", "running", "stopping", "stopped"]


class QualityRecognitionManager:
    """Best-effort, nonblocking Q0 scheduler isolated from immediate lanes."""

    def __init__(
        self,
        provider: QualityRecognitionProvider | None,
        profile: RecognizerProfile,
        *,
        enabled: bool = True,
        eager_local: bool = True,
        eager_remote: bool = False,
        remote_audio_consent: bool = False,
        fast_finalize_timeout_ms: int = 750,
        payload_finalize_timeout_ms: int = 1000,
        payload_lead_in_ms: int = 80,
        payload_replay_chunk_ms: int = 100,
        frame_queue_capacity: int = 64,
        unavailable_detail: str | None = None,
        casing_repair: CasingRepair | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        perf_counter: Callable[[], float] = time.perf_counter,
        thread_factory: Callable[..., threading.Thread] = threading.Thread,
        suppressed_result_callback: Callable[[SuppressedQualityResult], None]
        | None = None,
    ) -> None:
        _validate_positive_int(fast_finalize_timeout_ms, "fast_finalize_timeout_ms")
        _validate_positive_int(
            payload_finalize_timeout_ms,
            "payload_finalize_timeout_ms",
        )
        _validate_positive_int(payload_lead_in_ms, "payload_lead_in_ms")
        _validate_positive_int(payload_replay_chunk_ms, "payload_replay_chunk_ms")
        if payload_finalize_timeout_ms > 10_000:
            raise ValueError("quality payload_finalize_timeout_ms exceeds 10000 ms")
        if payload_lead_in_ms > 150:
            raise ValueError("quality payload_lead_in_ms exceeds 150 ms")
        if payload_replay_chunk_ms > 1_000:
            raise ValueError("quality payload_replay_chunk_ms exceeds 1000 ms")
        _validate_positive_int(frame_queue_capacity, "frame_queue_capacity")
        for name, value in (
            ("enabled", enabled),
            ("eager_local", eager_local),
            ("eager_remote", eager_remote),
            ("remote_audio_consent", remote_audio_consent),
        ):
            if not isinstance(value, bool):
                raise TypeError(f"quality {name} must be a boolean")
        if profile.source != "general":
            raise ValueError("the quality audio profile must be unconstrained/general")
        if casing_repair is not None and not isinstance(casing_repair, CasingRepair):
            raise TypeError("casing_repair must be a CasingRepair")

        provider_info = None if provider is None else provider.info
        policy_status: QualityStatus | None = None
        policy_detail: str | None = None
        eager_permitted = False
        if not enabled:
            policy_status = "disabled"
            policy_detail = "quality recognition is disabled by configuration"
        elif provider is None:
            policy_status = "disabled"
            policy_detail = unavailable_detail or "quality provider is unavailable"
        elif provider_info is not None and not provider_info.supports_streaming:
            policy_status = "not_permitted"
            policy_detail = "quality provider does not support eager streaming"
        elif provider_info is not None and provider_info.transport == "local":
            eager_permitted = eager_local
            if not eager_permitted:
                policy_status = "not_permitted"
                policy_detail = "eager local quality recognition is disabled"
        else:
            eager_permitted = eager_remote and remote_audio_consent
            if not eager_permitted:
                policy_status = "not_permitted"
                policy_detail = (
                    "eager remote quality requires both eager_remote and explicit "
                    "remote_audio_consent"
                )

        self.provider = provider
        self.profile = profile
        self.enabled = enabled
        self.eager_local = eager_local
        self.eager_remote = eager_remote
        self.remote_audio_consent = remote_audio_consent
        self.fast_finalize_timeout_ms = fast_finalize_timeout_ms
        self.payload_finalize_timeout_ms = payload_finalize_timeout_ms
        self.payload_lead_in_ms = payload_lead_in_ms
        self.payload_replay_chunk_ms = payload_replay_chunk_ms
        self.frame_queue_capacity = frame_queue_capacity
        self._provider_info = provider_info
        # A provider that restores case itself must never be recased again.
        self._casing_repair = (
            casing_repair if emits_caseless_text(provider_info) else None
        )
        self._policy_status = policy_status
        self._policy_detail = policy_detail
        self._eager_permitted = eager_permitted
        self._monotonic = monotonic
        self._perf_counter = perf_counter
        self._thread_factory = thread_factory
        self._suppressed_result_callback = suppressed_result_callback

        # The semaphore bounds data only; terminal control always has a reliable
        # FIFO path and stays ordered after every admitted frame.
        self._messages: queue.Queue[_Message] = queue.Queue()
        self._frame_slots = threading.BoundedSemaphore(frame_queue_capacity)
        self._condition = threading.Condition()
        self._state: _ManagerState = "new"
        self._accepting = False
        self._thread: threading.Thread | None = None
        self._admissions: dict[str, _Admission] = {}
        self._active_utterance_id: str | None = None
        self._pending_frames = 0
        self._queue_high_water_mark = 0
        self._accepted_frames = 0
        self._frame_admission_failures = 0
        self._producer_delay_ms_max = 0.0
        self._late_results_suppressed = 0
        self._cancellation_requests = 0
        self._provider_sessions_started = 0
        self._payload_sessions_started = 0
        self._payload_replayed_samples = 0
        self._payload_live_samples = 0
        self._payload_handoff_sample: int | None = None
        self._casing_repairs = 0
        self._provider_call: tuple[
            str,
            QualityPurpose,
            int,
            _ProviderOperation,
        ] | None = None
        self._quarantined = False
        self._worker_error: str | None = None

    @property
    def state(self) -> _ManagerState:
        with self._condition:
            return self._state

    @property
    def eager_permitted(self) -> bool:
        return self._eager_permitted

    def set_suppressed_result_callback(
        self,
        callback: Callable[[SuppressedQualityResult], None] | None,
    ) -> None:
        """Set the diagnostic-only sink for eventual suppressed completions."""

        with self._condition:
            self._suppressed_result_callback = callback

    def retire_failed_decoder(self, fallback: QualityRecognitionProvider | None) -> None:
        """Route future admissions to the warm provider. Never replay an older ticket."""
        with self._condition:
            if self._state in ("stopping", "stopped"):
                retired = fallback
            else:
                retired = self.provider
                self.provider = fallback
                self._provider_info = fallback.info if fallback else None
                if fallback is None:
                    self._eager_permitted = False
                    self._policy_status = "disabled"
                    self._policy_detail = "CUDA decoder unavailable"
        # Only the disposable session factory is retired. The environment owns its model.
        if retired is not None:
            retired.close()

    def diagnostics(self) -> QualityRecognitionDiagnostics:
        with self._condition:
            provider = self._provider_info
            return QualityRecognitionDiagnostics(
                enabled=self.enabled,
                eager_permitted=self._eager_permitted,
                policy_status=self._policy_status,
                provider_id=None if provider is None else provider.provider_id,
                model_id=None if provider is None else provider.model_id,
                transport=None if provider is None else provider.transport,
                queue_capacity=self.frame_queue_capacity,
                queue_high_water_mark=self._queue_high_water_mark,
                pending_frames=self._pending_frames,
                accepted_frames=self._accepted_frames,
                frame_admission_failures=self._frame_admission_failures,
                producer_delay_ms_max=self._producer_delay_ms_max,
                late_results_suppressed=self._late_results_suppressed,
                cancellation_requests=self._cancellation_requests,
                provider_sessions_started=self._provider_sessions_started,
                payload_sessions_started=self._payload_sessions_started,
                payload_replayed_samples=self._payload_replayed_samples,
                payload_live_samples=self._payload_live_samples,
                payload_handoff_sample=self._payload_handoff_sample,
                quarantined=self._quarantined,
                worker_error=self._worker_error,
                casing_repairs=self._casing_repairs,
            )

    def start(self) -> None:
        with self._condition:
            if self._state == "running":
                return
            if self._state != "new":
                raise RuntimeError("quality recognition manager is one-shot")
            thread = self._thread_factory(
                target=self._run_worker,
                name="voice-muffin-quality",
                daemon=True,
            )
            self._thread = thread
            self._state = "running"
            self._accepting = True
        try:
            thread.start()
        except BaseException:
            provider = self.provider
            if provider is not None:
                try:
                    provider.close()
                except Exception as exc:
                    with self._condition:
                        self._worker_error = (
                            f"provider close failed after worker startup failure: "
                            f"{_exception_detail(exc)}"
                        )
                        self._quarantined = True
            with self._condition:
                self._state = "stopped"
                self._accepting = False
                self._condition.notify_all()
            raise

    def begin_utterance(self, event: SpeechStart) -> QualityRecognitionTicket:
        cancel_previous: QualityRecognitionTicket | None = None
        with self._condition:
            # Sample provider and policy together across an unexpected decoder exit.
            ticket = QualityRecognitionTicket(
                event.utterance_id,
                "whole_utterance",
                self._provider_info,
                created_monotonic=event.timestamp_monotonic,
                monotonic=self._monotonic,
            )
            running = self._accepting
            policy_status = self._policy_status
            policy_detail = self._policy_detail
            eager = running and self._eager_permitted
            if not running:
                policy_status = "stopped"
                policy_detail = "quality admission is closed"
            previous_id = self._active_utterance_id
            if previous_id is not None:
                previous = self._admissions.get(previous_id)
                if previous is not None and not previous.ticket.done:
                    previous.poisoned = "cancelled"
                    previous.terminal_enqueued = True
                    cancel_previous = previous.ticket
            admission = _Admission(
                ticket,
                eager=eager,
                policy_status=policy_status,
                policy_detail=policy_detail,
            )
            self._admissions[event.utterance_id] = admission
            self._active_utterance_id = event.utterance_id if running else None
            if eager:
                self._messages.put_nowait(_Start(ticket))
        if cancel_previous is not None:
            cancel_previous.discard(
                "general_fallback",
                detail=f"superseded by utterance {event.utterance_id}",
            )
            self._enqueue_cancel(cancel_previous)
        return ticket

    handle_speech_start = begin_utterance

    def accept_frame(self, event: SpeechFrame) -> bool:
        cancel: QualityRecognitionTicket | None = None
        with self._condition:
            admission = self._admissions.get(event.utterance_id)
            frame_age_ms = max(
                0.0,
                (self._monotonic() - event.chunk.timestamp_monotonic) * 1000.0,
            )
            self._producer_delay_ms_max = max(
                self._producer_delay_ms_max,
                frame_age_ms,
            )
            if (
                not self._accepting
                or admission is None
                or not admission.eager
                or self._active_utterance_id != event.utterance_id
                or admission.poisoned is not None
                or admission.terminal_enqueued
                or admission.ticket.done
            ):
                return False

            pcm = event.chunk.pcm
            frame_bytes = self.profile.channels * self.profile.sample_width_bytes
            format_matches = (
                event.chunk.format.sample_rate == self.profile.sample_rate
                and event.chunk.format.channels == self.profile.channels
                and event.chunk.format.sample_width_bytes
                == self.profile.sample_width_bytes
                and isinstance(pcm, bytes)
                and len(pcm) % frame_bytes == 0
            )
            if not format_matches:
                admission.poisoned = "provider_error"
                admission.terminal_enqueued = True
                admission.ticket.record_failure_or_result(
                    "provider_error",
                    detail="quality frame format does not match the frozen profile",
                    completed_monotonic=self._monotonic(),
                )
                cancel = admission.ticket
            elif not self._frame_slots.acquire(blocking=False):
                admission.poisoned = "overflow"
                admission.terminal_enqueued = True
                admission.ticket.record_failure_or_result(
                    "overflow",
                    detail="quality frame queue capacity exceeded",
                    completed_monotonic=self._monotonic(),
                )
                self._frame_admission_failures += 1
                cancel = admission.ticket
            else:
                admission.admitted_frames += 1
                admission.admitted_samples += len(pcm) // frame_bytes
                self._pending_frames += 1
                self._accepted_frames += 1
                self._queue_high_water_mark = max(
                    self._queue_high_water_mark,
                    self._pending_frames,
                )
                self._messages.put_nowait(_Frame(admission.ticket, event))
                return True
        if cancel is not None:
            self._enqueue_cancel(cancel)
        return False

    handle_speech_frame = accept_frame

    def finalize_utterance(self, event: SpeechEnd) -> QualityRecognitionTicket:
        sample_count = _canonical_sample_count(event)
        deadline = (
            event.ended_at_monotonic + self.fast_finalize_timeout_ms / 1000.0
        )
        cancel: QualityRecognitionTicket | None = None
        finish: QualityRecognitionTicket | None = None
        with self._condition:
            admission = self._admissions.get(event.utterance_id)
            if self._active_utterance_id == event.utterance_id:
                self._active_utterance_id = None
            if admission is None:
                ticket = QualityRecognitionTicket(
                    event.utterance_id,
                    "whole_utterance",
                    self._provider_info,
                    created_monotonic=event.started_at_monotonic,
                    monotonic=self._monotonic,
                )
                self._admissions[event.utterance_id] = _Admission(
                    ticket,
                    eager=False,
                    policy_status="provider_error",
                    policy_detail="SpeechEnd arrived without SpeechStart",
                    terminal_enqueued=True,
                )
                ticket.publish_endpoint(deadline, sample_count)
                ticket.record_failure_or_result(
                    "provider_error",
                    detail="SpeechEnd arrived without a Q0 SpeechStart",
                    completed_monotonic=self._monotonic(),
                )
                return ticket

            ticket = admission.ticket
            ticket.publish_endpoint(deadline, sample_count)
            if not admission.eager:
                admission.terminal_enqueued = True
                ticket.record_failure_or_result(
                    admission.policy_status or "disabled",
                    detail=admission.policy_detail,
                )
            elif sample_count == 0:
                admission.poisoned = "provider_error"
                admission.terminal_enqueued = True
                ticket.record_failure_or_result(
                    "provider_error",
                    detail="quality endpoint audio is empty or not sample aligned",
                    completed_monotonic=self._monotonic(),
                )
                cancel = ticket
            elif admission.poisoned is not None:
                admission.terminal_enqueued = True
            elif admission.admitted_samples != sample_count:
                admission.poisoned = "overflow"
                admission.terminal_enqueued = True
                ticket.record_failure_or_result(
                    "overflow",
                    detail=(
                        "quality frame coverage differs from canonical endpoint audio "
                        f"({admission.admitted_samples} != {sample_count} samples)"
                    ),
                    completed_monotonic=self._monotonic(),
                )
                cancel = ticket
            else:
                admission.terminal_enqueued = True
                finish = ticket
        if cancel is not None:
            self._enqueue_cancel(cancel)
        if finish is not None:
            self._messages.put_nowait(_Finish(finish))
        return ticket

    handle_speech_end = finalize_utterance

    def select_plain_payload(
        self,
        utterance_id: str,
        general_fallback_text: str | None,
    ) -> QualityRecognitionOutcome | None:
        return self._select_whole_utterance(utterance_id, general_fallback_text, plain=True)

    def select_whole_utterance(
        self,
        utterance_id: str,
        general_fallback_text: str | None,
    ) -> QualityRecognitionOutcome | None:
        return self._select_whole_utterance(utterance_id, general_fallback_text, plain=False)

    def _select_whole_utterance(
        self,
        utterance_id: str,
        general_fallback_text: str | None,
        *,
        plain: bool,
    ) -> QualityRecognitionOutcome | None:
        # Keep worker cancellation identical for plain text and command-fallback selection.
        ticket = self.ticket_for(utterance_id)
        if ticket is None:
            return None
        outcome = (
            ticket.select_plain_payload(general_fallback_text)
            if plain
            else ticket.select_whole_utterance(general_fallback_text)
        )
        request_cancel = False
        if outcome.status == "deadline_exceeded":
            with self._condition:
                admission = self._admissions.get(utterance_id)
                if admission is not None and admission.poisoned is None:
                    admission.poisoned = "deadline_exceeded"
                    request_cancel = admission.eager
        if request_cancel:
            self._enqueue_cancel(ticket)
        return outcome

    def discard_control_program(
        self,
        utterance_id: str,
    ) -> QualityRecognitionOutcome | None:
        return self._discard(
            utterance_id,
            "discarded_q0",
            "Q0 is not authoritative for a closed/control route",
        )

    def discard_explicit_payload(
        self,
        utterance_id: str,
    ) -> QualityRecognitionOutcome | None:
        return self._discard(
            utterance_id,
            "discarded_because_payload",
            "Q0 is terminally discarded before prefix-free Qpayload admission",
        )

    def begin_explicit_payload(
        self,
        utterance_id: str,
        declared_payload: DeclaredPayload,
        audio: CanonicalAudioLease | None,
        *,
        identity: ProgramExecutionIdentity,
        ended_at_monotonic: float,
        boundary_reason: PayloadFallbackReason | None = None,
        boundary_detail: str | None = None,
    ) -> ExplicitPayloadRecognitionHandle:
        """Discard Q0 and start replay without waiting for Qpayload text.

        Ownership of ``audio`` transfers to the quality worker when replay is
        admitted.  Every immediate-fallback branch releases it before return.
        """

        from voice_muffin.commands.model import (
            DeclaredPayload as DeclaredPayloadType,
        )
        from voice_muffin.commands.model import (
            ProgramExecutionIdentity as IdentityType,
        )
        if not isinstance(declared_payload, DeclaredPayloadType):
            raise TypeError("declared_payload must be a DeclaredPayload")
        if not isinstance(identity, IdentityType):
            raise TypeError("identity must be a ProgramExecutionIdentity")
        if identity.utterance_id != utterance_id:
            raise ValueError("payload identity belongs to another utterance")
        if declared_payload.owner == "plain":
            raise ValueError("explicit payload selection cannot consume a plain payload")
        _validate_deadline(ended_at_monotonic)
        if boundary_reason is not None and boundary_reason not in {
            "timing_unavailable",
            "invalid_boundary",
        }:
            raise ValueError("boundary_reason must describe a boundary failure")

        q0_outcome = None
        q0_ticket = self.ticket_for(utterance_id)
        if q0_ticket is not None:
            q0_outcome = q0_ticket.outcome
        if q0_outcome is None:
            q0_outcome = self.discard_explicit_payload(utterance_id)

        deadline = (
            ended_at_monotonic + self.payload_finalize_timeout_ms / 1000.0
        )
        now = self._monotonic()
        span = declared_payload.recognizer_input_span
        immediate_reason: PayloadFallbackReason | None = boundary_reason
        immediate_detail = boundary_detail
        immediate_status: QualityStatus = "cancelled"
        immediate_disposition: PayloadFallbackDisposition | None = (
            None
            if boundary_reason is None
            else _payload_fallback_disposition(boundary_reason)
        )

        with self._condition:
            admission = self._admissions.get(utterance_id)
            # Payload replay belongs to the original admission even after a decoder exit.
            provider = admission.ticket.provider_info if admission else self._provider_info
            if admission is None:
                if immediate_reason is None:
                    if not self._accepting or self._state != "running":
                        immediate_reason = "provider_unavailable"
                        immediate_status = "stopped"
                        immediate_disposition = "provider_absent"
                    elif (
                        not self.enabled
                        or provider is None
                        or not provider.supports_replay
                        or (
                            provider.transport == "remote"
                            and not self.remote_audio_consent
                        )
                    ):
                        immediate_reason = "provider_unavailable"
                        immediate_status = (
                            "disabled"
                            if not self.enabled or provider is None
                            else "not_permitted"
                        )
                        immediate_disposition = "provider_absent"
                    else:
                        immediate_reason = "q0_not_releasable"
                        immediate_status = "cancelled"
                        immediate_disposition = "ticket_unavailable"
                immediate_detail = immediate_detail or (
                    "quality admission is unavailable for this utterance"
                )
                generation = 1
                ticket = QualityRecognitionTicket(
                    utterance_id,
                    "explicit_payload",
                    provider,
                    created_monotonic=ended_at_monotonic,
                    generation=generation,
                    monotonic=self._monotonic,
                )
            else:
                admission.payload_generation += 1
                generation = admission.payload_generation
                ticket = QualityRecognitionTicket(
                    utterance_id,
                    "explicit_payload",
                    provider,
                    created_monotonic=ended_at_monotonic,
                    generation=generation,
                    monotonic=self._monotonic,
                )
                admission.payload_ticket = ticket

                if immediate_reason is None and (
                    span is None
                    or declared_payload.payload_word_span is None
                    or declared_payload.boundary_status
                    in {"not_computed", "timing_unavailable", "invalid_boundary"}
                ):
                    immediate_reason = "invalid_boundary"
                    immediate_detail = "payload boundary was not validated"
                    immediate_disposition = "boundary_unavailable"
                if immediate_reason is None and now >= deadline:
                    immediate_reason = "quality_deadline"
                    immediate_detail = (
                        "routing reached Qpayload after its absolute deadline"
                    )
                    immediate_status = "deadline_exceeded"
                    immediate_disposition = "late_suppressed"
                if immediate_reason is None and (
                    not self._accepting or self._state != "running"
                ):
                    immediate_reason = "provider_unavailable"
                    immediate_detail = "quality payload admission is closed"
                    immediate_status = "stopped"
                    immediate_disposition = "provider_absent"
                if immediate_reason is None and (
                    not self.enabled
                    or provider is None
                    or not provider.supports_replay
                    or (
                        provider.transport == "remote"
                        and not self.remote_audio_consent
                    )
                ):
                    immediate_reason = "provider_unavailable"
                    immediate_detail = _payload_provider_unavailable_detail(
                        self.enabled,
                        provider,
                        self.remote_audio_consent,
                    )
                    immediate_status = (
                        "disabled" if not self.enabled or provider is None else "not_permitted"
                    )
                    immediate_disposition = "provider_absent"
                provider_call = self._provider_call
                if (
                    immediate_reason is None
                    and provider_call is not None
                    and not _same_q0_call_can_drain(provider_call, utterance_id)
                ):
                    immediate_reason = "q0_not_releasable"
                    immediate_detail = (
                        "the resident provider decoder is inside a "
                        f"nonblocking-unsafe {provider_call[3]} call"
                    )
                    immediate_disposition = "decoder_busy"
                if immediate_reason is None and self._quarantined:
                    immediate_reason = "q0_not_releasable"
                    immediate_detail = "the resident provider decoder is quarantined"
                    immediate_disposition = "quarantined"
                if immediate_reason is None and (
                    (
                        self._active_utterance_id is not None
                        and self._active_utterance_id != utterance_id
                    )
                    or any(
                        other_id != utterance_id
                        and other.eager
                        and not other.ticket.done
                        for other_id, other in self._admissions.items()
                    )
                ):
                    immediate_reason = "q0_not_releasable"
                    immediate_detail = (
                        "another utterance owns or is awaiting the resident decoder"
                    )
                    immediate_disposition = "decoder_busy"
                if immediate_reason is None and (
                    q0_outcome is None
                    or q0_outcome.use != "discarded_because_payload"
                ):
                    immediate_reason = "cancelled"
                    immediate_detail = "Q0 disposition was not terminal before restart"
                    immediate_disposition = "cancelled_before_selection"

        ticket.publish_audio_span(deadline, span)
        if immediate_reason is None:
            if audio is None:
                immediate_reason = "invalid_boundary"
                immediate_detail = "canonical replay audio is unavailable"
                immediate_disposition = "boundary_unavailable"
            elif (
                audio.utterance_id != utterance_id
                or audio.format.sample_rate != self.profile.sample_rate
                or audio.format.channels != self.profile.channels
                or audio.format.sample_width_bytes != self.profile.sample_width_bytes
                or span is None
                or span.end_sample > audio.sample_count
            ):
                immediate_reason = "invalid_boundary"
                immediate_detail = "canonical replay lease does not match the payload span"
                immediate_disposition = "boundary_unavailable"

        if immediate_reason is not None:
            if audio is not None:
                audio.release("quality_payload_fallback")
            ticket.record_failure_or_result(
                immediate_status,
                detail=immediate_detail or immediate_reason,
                fallback_reason=immediate_reason,
                fallback_disposition=(
                    immediate_disposition
                    or _payload_fallback_disposition(immediate_reason)
                ),
                completed_monotonic=now,
            )
        else:
            assert audio is not None
            max_chunk_samples = _milliseconds_to_samples(
                self.payload_replay_chunk_ms,
                self.profile.sample_rate,
            )
            self._messages.put_nowait(
                _PayloadReplay(ticket, audio, generation, max_chunk_samples)
            )

        return ExplicitPayloadRecognitionHandle(
            utterance_id=utterance_id,
            ticket=ticket,
            declared_payload=declared_payload,
            identity=identity,
        )

    def finish_explicit_payload(
        self,
        handle: ExplicitPayloadRecognitionHandle,
    ) -> PayloadSelection:
        """Select timely Qpayload or the exact fallback under its frozen deadline."""

        from voice_muffin.recognition.payload import (
            PayloadRecognition,
            UnavailablePayload,
        )

        if not isinstance(handle, ExplicitPayloadRecognitionHandle):
            raise TypeError("handle must be an ExplicitPayloadRecognitionHandle")
        ticket = handle.ticket
        declared_payload = handle.declared_payload
        outcome = ticket.select_explicit_payload(
            declared_payload.fallback_text,
            allow_general_fallback=(
                declared_payload.text_policy == "general_fallback_allowed"
            ),
        )
        if outcome.status == "deadline_exceeded":
            with self._condition:
                self._cancellation_requests += 1
        if (
            declared_payload.text_policy == "quality_required"
            and outcome.use != "timely_quality_payload"
        ):
            outcome = _as_quality_required_unavailable(outcome)
            return UnavailablePayload(
                declared_payload=declared_payload,
                fallback_reason=outcome.fallback_reason or "quality_error",
                quality_outcome=outcome,
                fallback_disposition=(
                    outcome.fallback_disposition or "selection_error"
                ),
            )
        text = declared_payload.fallback_text if outcome.text is None else outcome.text
        source: Literal["quality", "general_fallback"] = (
            "quality" if outcome.use == "timely_quality_payload" else "general_fallback"
        )
        fallback_reason = outcome.fallback_reason
        return PayloadRecognition(
            text=text,
            source=source,
            quality_outcome=outcome,
            declared_payload=declared_payload,
            identity=handle.identity,
            fallback_reason=fallback_reason,
            fallback_disposition=(
                None
                if fallback_reason is None
                else outcome.fallback_disposition
            ),
        )

    def cancel_explicit_payload(
        self,
        handle: ExplicitPayloadRecognitionHandle,
        *,
        detail: str = "explicit payload was cancelled before consumer handoff",
    ) -> QualityRecognitionOutcome:
        """Terminally discard a started Qpayload without selecting any text."""

        if not isinstance(handle, ExplicitPayloadRecognitionHandle):
            raise TypeError("handle must be an ExplicitPayloadRecognitionHandle")
        ticket = handle.ticket
        stopped = ticket.stop(
            detail,
            quality_required=(
                handle.declared_payload.text_policy == "quality_required"
            ),
            status="cancelled",
        )
        if stopped:
            self._enqueue_cancel(ticket)
        outcome = ticket.outcome
        assert outcome is not None
        if (
            handle.declared_payload.text_policy == "quality_required"
            and outcome.use != "timely_quality_payload"
        ):
            outcome = _as_quality_required_unavailable(outcome)
        return outcome

    def select_explicit_payload(
        self,
        utterance_id: str,
        declared_payload: DeclaredPayload,
        audio: CanonicalAudioLease | None,
        *,
        identity: ProgramExecutionIdentity,
        ended_at_monotonic: float,
        boundary_reason: PayloadFallbackReason | None = None,
        boundary_detail: str | None = None,
    ) -> PayloadSelection:
        """Compatibility wrapper that starts and immediately selects Qpayload."""

        handle = self.begin_explicit_payload(
            utterance_id,
            declared_payload,
            audio,
            identity=identity,
            ended_at_monotonic=ended_at_monotonic,
            boundary_reason=boundary_reason,
            boundary_detail=boundary_detail,
        )
        return self.finish_explicit_payload(handle)

    def discard_unroutable(
        self,
        utterance_id: str,
        *,
        detail: str = "no immediate plain-payload candidate was available",
    ) -> QualityRecognitionOutcome | None:
        return self._discard(utterance_id, "general_fallback", detail)

    def abort_utterance(
        self,
        utterance_id: str,
        *,
        detail: str = "quality utterance aborted",
    ) -> bool:
        return self._discard(utterance_id, "general_fallback", detail) is not None

    def ticket_for(self, utterance_id: str) -> QualityRecognitionTicket | None:
        with self._condition:
            admission = self._admissions.get(utterance_id)
            return None if admission is None else admission.ticket

    def release_ticket(self, utterance_id: str) -> None:
        with self._condition:
            admission = self._admissions.get(utterance_id)
            if (
                admission is None
                or not admission.ticket.done
                or (
                    admission.payload_ticket is not None
                    and not admission.payload_ticket.done
                )
            ):
                return
            self._admissions.pop(utterance_id, None)

    def stop(self, deadline_monotonic: float | None = None) -> bool:
        deadline = (
            self._monotonic() + 2.0
            if deadline_monotonic is None
            else deadline_monotonic
        )
        _validate_deadline(deadline)
        with self._condition:
            if self._state == "stopped":
                return True
            if self._state == "new":
                self._state = "stopped"
                self._accepting = False
                provider = self.provider
                self._condition.notify_all()
            else:
                provider = None
                if self._state == "running":
                    self._state = "stopping"
                    self._accepting = False
                    tickets = tuple(
                        ticket
                        for admission in self._admissions.values()
                        for ticket in (
                            admission.ticket,
                            admission.payload_ticket,
                        )
                        if ticket is not None
                    )
                    for ticket in tickets:
                        ticket.stop()
                        self._messages.put_nowait(_Cancel(ticket))
                    self._messages.put_nowait(_STOP)
                thread = self._thread
                self._condition.notify_all()
        if provider is not None:
            try:
                provider.close()
            except Exception as exc:
                with self._condition:
                    self._worker_error = f"provider close failed: {_exception_detail(exc)}"
                    self._quarantined = True
            return True

        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=max(0.0, deadline - self._monotonic()))
        alive = thread is not None and thread.is_alive()
        with self._condition:
            if alive:
                self._quarantined = True
                if self._worker_error is None:
                    self._worker_error = "quality worker exceeded the teardown deadline"
            else:
                self._state = "stopped"
            self._condition.notify_all()
        return not alive

    def join(self, timeout: float | None = None) -> None:
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)

    def _discard(
        self,
        utterance_id: str,
        use: Literal[
            "discarded_q0",
            "discarded_because_payload",
            "general_fallback",
        ],
        detail: str,
    ) -> QualityRecognitionOutcome | None:
        with self._condition:
            admission = self._admissions.get(utterance_id)
            if admission is None:
                return None
            admission.poisoned = admission.poisoned or "cancelled"
            admission.terminal_enqueued = True
            eager = admission.eager
            ticket = admission.ticket
            provider = self._provider_info
        if provider is not None and provider.transport == "remote":
            detail = f"{detail}; remote audio may already have been transmitted"
        outcome = ticket.discard(use, detail=detail)
        if eager:
            self._enqueue_cancel(ticket)
        return outcome

    def _enqueue_cancel(self, ticket: QualityRecognitionTicket) -> None:
        with self._condition:
            self._cancellation_requests += 1
        self._messages.put_nowait(_Cancel(ticket))

    def _run_worker(self) -> None:
        sessions: dict[str, _WorkerSession] = {}
        try:
            while True:
                message = self._messages.get()
                if isinstance(message, _Stop):
                    break
                if isinstance(message, _Start):
                    ticket = message.ticket
                    current = self.provider
                    if current is None or ticket.provider_info != current.info:
                        ticket.record_failure_or_result(
                            "disabled",
                            detail="quality provider is unavailable",
                        )
                        continue
                    started = self._monotonic()
                    timer = self._perf_counter()
                    try:
                        session = self._invoke_provider(
                            ticket,
                            partial(
                                current.start_session,
                                utterance_id=ticket.utterance_id,
                                purpose=ticket.purpose,
                                profile=self.profile,
                                origin_sample=0,
                            ),
                            operation="start_session",
                        )
                        session_id = session.session_id
                        if not ticket.record_session_started(
                            session_id,
                            started,
                        ):
                            self._cancel_and_close(session, ticket)
                            continue
                        sessions[ticket.utterance_id] = _WorkerSession(
                            ticket,
                            session,
                            _elapsed_ms(timer, self._perf_counter()),
                        )
                        with self._condition:
                            self._provider_sessions_started += 1
                    except Exception as exc:
                        ticket.record_failure_or_result(
                            "provider_error",
                            detail=f"quality session startup failed: {_exception_detail(exc)}",
                            completed_monotonic=self._monotonic(),
                            decode_duration_ms=_elapsed_ms(timer, self._perf_counter()),
                        )
                    continue
                if isinstance(message, _Frame):
                    worker = sessions.get(message.ticket.utterance_id)
                    timer = self._perf_counter()
                    try:
                        if worker is not None and message.ticket.done:
                            sessions.pop(message.ticket.utterance_id, None)
                            self._cancel_and_close(worker.session, worker.ticket)
                        elif worker is not None:
                            self._invoke_provider(
                                worker.ticket,
                                partial(
                                    worker.session.accept_audio,
                                    message.event.chunk.pcm,
                                ),
                                operation="accept_audio",
                            )
                            worker.decode_duration_ms += _elapsed_ms(
                                timer,
                                self._perf_counter(),
                            )
                    except Exception as exc:
                        if worker is not None:
                            worker.decode_duration_ms += _elapsed_ms(
                                timer,
                                self._perf_counter(),
                            )
                            self._fail_worker_session(
                                sessions,
                                worker,
                                f"quality audio decode failed: {_exception_detail(exc)}",
                            )
                    finally:
                        self._release_frame_slot()
                    continue
                if isinstance(message, _Finish):
                    worker = sessions.pop(message.ticket.utterance_id, None)
                    if worker is None:
                        continue
                    if message.ticket.done:
                        self._cancel_and_close(worker.session, worker.ticket)
                        continue
                    if not message.ticket.wait_for_q0_finish_request():
                        if (
                            not message.ticket.done
                            and not message.ticket.provider_result_ready
                        ):
                            message.ticket.record_failure_or_result(
                                "deadline_exceeded",
                                detail=(
                                    "routing did not select Q0 before its absolute "
                                    "finalization deadline"
                                ),
                                completed_monotonic=self._monotonic(),
                            )
                        self._cancel_and_close(worker.session, worker.ticket)
                        continue
                    message.ticket.record_finish_started(self._monotonic())
                    timer = self._perf_counter()
                    try:
                        provider_result = self._invoke_provider(
                            worker.ticket,
                            worker.session.finish,
                            operation="finish",
                        )
                        finished = self._perf_counter()
                        worker.decode_duration_ms += _elapsed_ms(timer, finished)
                        # Casing repair is timed apart from decode; after this
                        # point a failure charges only the time since `timer`.
                        timer = finished
                        result = self._repair_casing(provider_result)
                        timer = self._perf_counter()
                        casing_repair_ms = _elapsed_ms(finished, timer)
                        completed = self._monotonic()
                        accepted = message.ticket.record_adapter_result(
                            result,
                            completed_monotonic=completed,
                            decode_duration_ms=worker.decode_duration_ms,
                            casing_repair_ms=casing_repair_ms,
                        )
                        if not accepted:
                            self._record_suppressed_result(
                                message.ticket,
                                status=result.status,
                                completed_monotonic=completed,
                                decode_duration_ms=worker.decode_duration_ms,
                                detail=result.detail,
                                provider_text_trace=result.text_trace,
                            )
                    except Exception as exc:
                        worker.decode_duration_ms += _elapsed_ms(
                            timer,
                            self._perf_counter(),
                        )
                        completed = self._monotonic()
                        detail = f"quality finalization failed: {_exception_detail(exc)}"
                        accepted = message.ticket.record_failure_or_result(
                            "provider_error",
                            detail=detail,
                            completed_monotonic=completed,
                            decode_duration_ms=worker.decode_duration_ms,
                        )
                        if not accepted:
                            self._record_suppressed_result(
                                message.ticket,
                                status="provider_error",
                                completed_monotonic=completed,
                                decode_duration_ms=worker.decode_duration_ms,
                                detail=detail,
                            )
                    finally:
                        self._close_session(worker.session, worker.ticket)
                    continue
                if isinstance(message, _PayloadReplay):
                    current = self.provider
                    if current is not None and current.info != message.ticket.provider_info:
                        current = None
                    self._run_payload_replay(message, sessions, current)
                    continue
                worker = sessions.pop(message.ticket.utterance_id, None)
                if worker is not None:
                    self._cancel_and_close(worker.session, worker.ticket)
        except BaseException as exc:
            with self._condition:
                self._worker_error = f"quality worker failed: {_exception_detail(exc)}"
                self._quarantined = True
            for worker in tuple(sessions.values()):
                worker.ticket.record_failure_or_result(
                    "provider_error",
                    detail=self._worker_error,
                    completed_monotonic=self._monotonic(),
                    decode_duration_ms=worker.decode_duration_ms,
                )
        finally:
            for worker in tuple(sessions.values()):
                self._cancel_and_close(worker.session, worker.ticket)
            with self._condition:
                remaining_tickets = tuple(
                    ticket
                    for admission in self._admissions.values()
                    for ticket in (admission.ticket, admission.payload_ticket)
                    if ticket is not None
                )
            for ticket in remaining_tickets:
                ticket.stop("quality worker stopped before route disposition")
            provider = self.provider
            if provider is not None:
                try:
                    provider.close()
                except Exception as exc:
                    with self._condition:
                        self._worker_error = (
                            f"provider close failed: {_exception_detail(exc)}"
                        )
                        self._quarantined = True
            with self._condition:
                self._accepting = False
                self._state = "stopped"
                self._condition.notify_all()

    def _fail_worker_session(
        self,
        sessions: dict[str, _WorkerSession],
        worker: _WorkerSession,
        detail: str,
    ) -> None:
        sessions.pop(worker.ticket.utterance_id, None)
        worker.ticket.record_failure_or_result(
            "provider_error",
            detail=detail,
            completed_monotonic=self._monotonic(),
            decode_duration_ms=worker.decode_duration_ms,
        )
        self._cancel_and_close(worker.session, worker.ticket)

    def _run_payload_replay(
        self,
        message: _PayloadReplay,
        sessions: dict[str, _WorkerSession],
        provider: QualityRecognitionProvider | None,
    ) -> None:
        ticket = message.ticket
        session: QualityRecognitionSession | None = None
        decode_duration_ms = 0.0
        try:
            if ticket.done:
                return
            if not self._payload_request_current(ticket):
                ticket.record_failure_or_result(
                    "cancelled",
                    detail="payload decoder generation became stale before replay",
                    fallback_reason="cancelled",
                    completed_monotonic=self._monotonic(),
                )
                return
            q0_worker = sessions.pop(ticket.utterance_id, None)
            if q0_worker is not None and not self._cancel_and_close(
                q0_worker.session, q0_worker.ticket
            ):
                ticket.record_failure_or_result(
                    "cancelled",
                    detail="Q0 decoder could not be released cleanly",
                    fallback_reason="q0_not_releasable",
                    fallback_disposition="quarantined",
                    completed_monotonic=self._monotonic(),
                )
                return
            if sessions:
                ticket.record_failure_or_result(
                    "cancelled",
                    detail="another decoder still owns the resident quality provider",
                    fallback_reason="q0_not_releasable",
                    fallback_disposition="decoder_busy",
                    completed_monotonic=self._monotonic(),
                )
                return
            if provider is None:
                ticket.record_failure_or_result(
                    "disabled",
                    detail="quality provider is unavailable",
                    fallback_reason="provider_unavailable",
                    completed_monotonic=self._monotonic(),
                )
                return
            span = ticket.canonical_audio_span
            if span is None:
                ticket.record_failure_or_result(
                    "cancelled",
                    detail="Qpayload has no validated canonical input span",
                    fallback_reason="invalid_boundary",
                    completed_monotonic=self._monotonic(),
                )
                return

            started = self._monotonic()
            timer = self._perf_counter()
            session = self._invoke_provider(
                ticket,
                lambda: provider.start_session(
                    utterance_id=ticket.utterance_id,
                    purpose="explicit_payload",
                    profile=self.profile,
                    origin_sample=span.start_sample,
                ),
                operation="start_session",
            )
            decode_duration_ms += _elapsed_ms(timer, self._perf_counter())
            if not ticket.record_session_started(session.session_id, started):
                self._cancel_and_close(session, ticket)
                session = None
                return
            with self._condition:
                self._provider_sessions_started += 1
                self._payload_sessions_started += 1
            if not self._payload_request_current(ticket):
                ticket.record_failure_or_result(
                    "cancelled",
                    detail="payload decoder generation became stale during startup",
                    fallback_reason="cancelled",
                    completed_monotonic=self._monotonic(),
                    decode_duration_ms=decode_duration_ms,
                )
                self._cancel_and_close(session, ticket)
                session = None
                return

            cursor = ReplayToLiveCursor(
                ticket.utterance_id,
                message.generation,
                message.audio.format,
                span.start_sample,
            )
            cursor.snapshot_replay(
                message.audio,
                message.audio.sample_count,
                message.max_chunk_samples,
            )
            chunks = cursor.drain_pending()
            replay_diagnostics = cursor.diagnostics()
            handoff = replay_diagnostics.handoff_sample
            assert handoff is not None
            ticket.record_audio_handoff(
                replayed_sample_count=replay_diagnostics.replayed_sample_count,
                live_sample_count=replay_diagnostics.live_sample_count,
                handoff_sample=handoff,
            )
            with self._condition:
                self._payload_replayed_samples += (
                    replay_diagnostics.replayed_sample_count
                )
                self._payload_live_samples += replay_diagnostics.live_sample_count
                self._payload_handoff_sample = handoff

            active_session = session
            for chunk in chunks:
                if ticket.done:
                    self._cancel_and_close(active_session, ticket)
                    session = None
                    return
                if not self._payload_request_current(ticket):
                    ticket.record_failure_or_result(
                        "cancelled",
                        detail="payload decoder generation became stale during replay",
                        fallback_reason="cancelled",
                        completed_monotonic=self._monotonic(),
                        decode_duration_ms=decode_duration_ms,
                    )
                    self._cancel_and_close(active_session, ticket)
                    session = None
                    return
                timer = self._perf_counter()
                self._invoke_provider(
                    ticket,
                    partial(active_session.accept_audio, chunk.pcm),
                    operation="accept_audio",
                )
                decode_duration_ms += _elapsed_ms(timer, self._perf_counter())
            cursor.finish()

            if ticket.done:
                self._cancel_and_close(active_session, ticket)
                session = None
                return
            if not self._payload_request_current(ticket):
                ticket.record_failure_or_result(
                    "cancelled",
                    detail="payload decoder generation became stale before finalization",
                    fallback_reason="cancelled",
                    completed_monotonic=self._monotonic(),
                    decode_duration_ms=decode_duration_ms,
                )
                self._cancel_and_close(active_session, ticket)
                session = None
                return
            ticket.record_finish_started(self._monotonic())
            timer = self._perf_counter()
            provider_result = self._invoke_provider(
                ticket,
                active_session.finish,
                operation="finish",
            )
            finished = self._perf_counter()
            decode_duration_ms += _elapsed_ms(timer, finished)
            result = self._repair_casing(provider_result)
            casing_repair_ms = _elapsed_ms(finished, self._perf_counter())
            completed = self._monotonic()
            if ticket.done:
                self._record_suppressed_result(
                    ticket,
                    status=result.status,
                    completed_monotonic=completed,
                    decode_duration_ms=decode_duration_ms,
                    detail=result.detail,
                    provider_text_trace=result.text_trace,
                )
            elif not self._payload_request_current(ticket):
                ticket.record_failure_or_result(
                    "cancelled",
                    detail="stale payload decoder result was discarded",
                    fallback_reason="cancelled",
                    completed_monotonic=completed,
                    decode_duration_ms=decode_duration_ms,
                )
            else:
                accepted = ticket.record_adapter_result(
                    result,
                    completed_monotonic=completed,
                    decode_duration_ms=decode_duration_ms,
                    casing_repair_ms=casing_repair_ms,
                )
                if not accepted:
                    self._record_suppressed_result(
                        ticket,
                        status=result.status,
                        completed_monotonic=completed,
                        decode_duration_ms=decode_duration_ms,
                        detail=result.detail,
                        provider_text_trace=result.text_trace,
                    )
        except ReplayInvariantError as exc:
            ticket.record_failure_or_result(
                "cancelled",
                detail=f"payload replay invariant failed ({exc.reason}): {exc}",
                fallback_reason="cancelled",
                completed_monotonic=self._monotonic(),
                decode_duration_ms=decode_duration_ms,
            )
            if session is not None:
                self._cancel_and_close(session, ticket)
                session = None
        except OverflowError as exc:
            ticket.record_failure_or_result(
                "overflow",
                detail=f"quality payload overflow: {_exception_detail(exc)}",
                fallback_reason="quality_overflow",
                completed_monotonic=self._monotonic(),
                decode_duration_ms=decode_duration_ms,
            )
            if session is not None:
                self._cancel_and_close(session, ticket)
                session = None
        except Exception as exc:
            completed = self._monotonic()
            detail = f"quality payload decode failed: {_exception_detail(exc)}"
            accepted = ticket.record_failure_or_result(
                "provider_error",
                detail=detail,
                fallback_reason="quality_error",
                completed_monotonic=completed,
                decode_duration_ms=decode_duration_ms,
            )
            if not accepted:
                self._record_suppressed_result(
                    ticket,
                    status="provider_error",
                    completed_monotonic=completed,
                    decode_duration_ms=decode_duration_ms,
                    detail=detail,
                )
            if session is not None:
                self._cancel_and_close(session, ticket)
                session = None
        finally:
            if session is not None:
                self._close_session(session, ticket)
            message.audio.release("quality_payload_complete")

    def _payload_request_current(self, ticket: QualityRecognitionTicket) -> bool:
        with self._condition:
            admission = self._admissions.get(ticket.utterance_id)
            return (
                admission is not None
                and admission.payload_ticket is ticket
                and admission.payload_generation == ticket.generation
                and self._state in {"running", "stopping"}
            )

    def _repair_casing(self, result: QualityAdapterResult) -> QualityAdapterResult:
        """Capture all provider text stages while restoring intrinsic casing."""

        repair = self._casing_repair
        if result.status != "success" or not result.text:
            return result
        provider_trace = result.text_trace
        if provider_trace is not None and repair is None:
            # A cased provider owns its transform trace and bypasses intrinsic
            # repair; rebuilding it would erase provider evidence or reject it.
            return result
        canonical_text = result.text
        if repair is None:
            published_text = canonical_text
            repairs: tuple[RecognitionCasingRepair, ...] = ()
        else:
            repaired = repair.repair(canonical_text)
            published_text = repaired.text
            repairs = repaired.repairs
            if repaired.repaired_tokens:
                with self._condition:
                    self._casing_repairs += repaired.repaired_tokens
        if provider_trace is None:
            trace = RecognitionTextTrace(
                raw_text=result.raw_text or canonical_text,
                canonical_text=canonical_text,
                published_text=published_text,
                casing_repairs=repairs,
            )
        else:
            combined_repairs = tuple(
                sorted(
                    (*provider_trace.casing_repairs, *repairs),
                    key=lambda value: value.token_index,
                )
            )
            trace = RecognitionTextTrace(
                raw_text=provider_trace.raw_text,
                canonical_text=provider_trace.canonical_text,
                published_text=published_text,
                casing_repairs=combined_repairs,
                transforms=provider_trace.transforms,
                positional_case_candidate=(
                    provider_trace.positional_case_candidate
                ),
            )
        return replace(
            result,
            text=published_text,
            text_trace=trace,
        )

    def _invoke_provider(
        self,
        ticket: QualityRecognitionTicket,
        action: Callable[[], _R],
        *,
        operation: _ProviderOperation,
    ) -> _R:
        with self._condition:
            if self._provider_call is not None:
                raise RuntimeError("quality provider call ownership overlapped")
            self._provider_call = (
                ticket.utterance_id,
                ticket.purpose,
                ticket.generation,
                operation,
            )
            self._condition.notify_all()
        try:
            return action()
        finally:
            with self._condition:
                self._provider_call = None
                self._condition.notify_all()

    def _cancel_and_close(
        self,
        session: QualityRecognitionSession,
        ticket: QualityRecognitionTicket,
    ) -> bool:
        cancelled = True
        try:
            self._invoke_provider(ticket, session.cancel, operation="cancel")
        except Exception as exc:
            cancelled = False
            with self._condition:
                self._worker_error = f"quality cancel failed: {_exception_detail(exc)}"
                self._quarantined = True
        return self._close_session(session, ticket) and cancelled

    def _close_session(
        self,
        session: QualityRecognitionSession,
        ticket: QualityRecognitionTicket,
    ) -> bool:
        try:
            self._invoke_provider(ticket, session.close, operation="close")
        except Exception as exc:
            with self._condition:
                self._worker_error = f"quality session close failed: {_exception_detail(exc)}"
                self._quarantined = True
            return False
        return True

    def _record_suppressed_result(
        self,
        ticket: QualityRecognitionTicket,
        *,
        status: QualityAdapterStatus,
        completed_monotonic: float,
        decode_duration_ms: float,
        detail: str | None,
        provider_text_trace: RecognitionTextTrace | None = None,
    ) -> None:
        outcome = ticket.outcome
        deadline = ticket.deadline_monotonic
        with self._condition:
            self._late_results_suppressed += 1
            callback = self._suppressed_result_callback
        if (
            callback is None
            or outcome is None
            or outcome.status != "deadline_exceeded"
            or deadline is None
        ):
            return
        provider = ticket.provider_info
        diagnostic = SuppressedQualityResult(
            utterance_id=ticket.utterance_id,
            quality_session_id=outcome.quality_session_id,
            provider_id=None if provider is None else provider.provider_id,
            model_id=None if provider is None else provider.model_id,
            purpose=ticket.purpose,
            status=status,
            completed_monotonic=completed_monotonic,
            decode_duration_ms=decode_duration_ms,
            deadline_lateness_ms=max(
                0.0,
                (completed_monotonic - deadline) * 1000.0,
            ),
            detail=detail,
            provider_text_trace=provider_text_trace,
        )
        try:
            callback(diagnostic)
        except Exception:  # noqa: S110 -- diagnostic callbacks are isolated by contract.
            # Diagnostics must never change provider/session behavior.
            pass

    def _release_frame_slot(self) -> None:
        with self._condition:
            self._pending_frames -= 1
            if self._pending_frames < 0:
                raise RuntimeError("quality frame admission accounting underflow")
            self._condition.notify_all()
        self._frame_slots.release()


def _same_q0_call_can_drain(
    provider_call: tuple[str, QualityPurpose, int, _ProviderOperation],
    utterance_id: str,
) -> bool:
    """Return whether the worker can finish this Q0 call and honor discard next."""

    call_utterance_id, purpose, _generation, operation = provider_call
    return (
        call_utterance_id == utterance_id
        and purpose == "whole_utterance"
        and operation in {"start_session", "accept_audio", "cancel", "close"}
    )


def _canonical_sample_count(event: SpeechEnd) -> int:
    frame_bytes = event.format.channels * event.format.sample_width_bytes
    if frame_bytes <= 0 or len(event.pcm) % frame_bytes:
        return 0
    return len(event.pcm) // frame_bytes


def _validate_optional_canonical_text(text: str | None) -> str | None:
    if text is None:
        return None
    if not isinstance(text, str):
        raise TypeError("general fallback text must be a string or None")
    if not is_canonical_recognition_text(text):
        raise ValueError(
            "general fallback text must be nonempty canonical recognition text"
        )
    return text


def _as_quality_required_unavailable(
    outcome: QualityRecognitionOutcome,
) -> QualityRecognitionOutcome:
    if outcome.use == "quality_required_unavailable":
        return outcome
    if outcome.use == "timely_quality_payload":
        raise ValueError("timely quality text is not an unavailable payload")
    fallback_reason = (
        outcome.fallback_reason or _payload_fallback_reason(outcome.status)
    )
    return replace(
        outcome,
        text=None,
        use="quality_required_unavailable",
        fallback_reason=fallback_reason,
        fallback_disposition=(
            outcome.fallback_disposition
            or _payload_fallback_disposition(fallback_reason)
        ),
    )


def _payload_fallback_reason(status: QualityStatus) -> PayloadFallbackReason:
    if status == "overflow":
        return "quality_overflow"
    if status == "no_text":
        return "quality_no_text"
    if status == "deadline_exceeded":
        return "quality_deadline"
    if status == "provider_error":
        return "quality_error"
    if status in {"disabled", "not_permitted", "stopped"}:
        return "provider_unavailable"
    return "cancelled"


def _payload_fallback_disposition(
    reason: PayloadFallbackReason,
) -> PayloadFallbackDisposition:
    if reason in {"timing_unavailable", "invalid_boundary"}:
        return "boundary_unavailable"
    if reason == "provider_unavailable":
        return "provider_absent"
    if reason == "q0_not_releasable":
        return "ticket_unavailable"
    if reason == "quality_deadline":
        return "late_suppressed"
    if reason == "cancelled":
        return "cancelled_before_selection"
    return "selection_error"


def _payload_provider_unavailable_detail(
    enabled: bool,
    provider: QualityProviderInfo | None,
    remote_audio_consent: bool,
) -> str:
    if not enabled:
        return "quality recognition is disabled by configuration"
    if provider is None:
        return "quality provider is unavailable"
    if not provider.supports_replay:
        return "quality provider does not support canonical replay"
    if provider.transport == "remote" and not remote_audio_consent:
        return "remote payload audio requires explicit consent"
    return "quality payload provider is unavailable"


def _milliseconds_to_samples(milliseconds: int, sample_rate: int) -> int:
    return max(1, (milliseconds * sample_rate + 500) // 1000)


def _validate_positive_int(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"quality {name} must be an integer")
    if value <= 0:
        raise ValueError(f"quality {name} must be positive")


def _validate_deadline(value: float) -> None:
    if (
        not isinstance(value, int | float)
        or isinstance(value, bool)
        or not math.isfinite(float(value))
    ):
        raise ValueError("quality deadline/timestamp must be finite")


def _validate_duration(value: float) -> None:
    _validate_deadline(value)
    if value < 0:
        raise ValueError("quality decode duration must be non-negative")


def _elapsed_ms(started: float, completed: float) -> float:
    return max(0.0, (completed - started) * 1000.0)


def _exception_detail(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


__all__ = [
    "QualityRecognitionDiagnostics",
    "QualityRecognitionManager",
    "QualityRecognitionTicket",
    "ReplayAudioChunk",
    "ReplayFailureReason",
    "ReplayInvariantError",
    "ReplayToLiveCursor",
    "ReplayToLiveDiagnostics",
    "SuppressedQualityResult",
]
