# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Self

from voice_muffin.core.events import AudioFormat

if TYPE_CHECKING:
    from types import TracebackType

    from voice_muffin.core.events import SpeechEnd


@dataclass(frozen=True)
class SampleSpan:
    """A nonempty half-open range of sample frames."""

    start_sample: int
    end_sample: int

    def __post_init__(self) -> None:
        for name in ("start_sample", "end_sample"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
        if self.start_sample < 0:
            raise ValueError("start_sample must be non-negative")
        if self.end_sample <= self.start_sample:
            raise ValueError("a sample span must be nonempty and ordered")

    @property
    def sample_count(self) -> int:
        return self.end_sample - self.start_sample


@dataclass(frozen=True)
class CanonicalUtteranceAudio:
    """One immutable endpoint PCM buffer on an utterance-relative timeline."""

    utterance_id: str
    format: AudioFormat
    pcm: bytes
    sample_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.utterance_id, str):
            raise TypeError("utterance_id must be a string")
        if not self.utterance_id:
            raise ValueError("utterance_id must not be empty")
        if not isinstance(self.format, AudioFormat):
            raise TypeError("format must be an AudioFormat")
        _validate_audio_format(self.format)
        if not isinstance(self.pcm, bytes):
            raise TypeError("canonical PCM must be immutable bytes")
        if not isinstance(self.sample_count, int) or isinstance(self.sample_count, bool):
            raise TypeError("sample_count must be an integer")
        if self.sample_count < 0:
            raise ValueError("sample_count must be non-negative")

        frame_bytes = self.bytes_per_sample_frame
        if len(self.pcm) % frame_bytes:
            raise ValueError("canonical PCM length is not sample-frame aligned")
        actual_count = len(self.pcm) // frame_bytes
        if self.sample_count != actual_count:
            raise ValueError(
                "sample_count does not match the canonical PCM byte length"
            )

    @classmethod
    def from_speech_end(cls, event: SpeechEnd) -> CanonicalUtteranceAudio:
        frame_bytes = event.format.channels * event.format.sample_width_bytes
        if frame_bytes <= 0 or len(event.pcm) % frame_bytes:
            raise ValueError("SpeechEnd PCM is not sample-frame aligned")
        return cls(
            utterance_id=event.utterance_id,
            format=event.format,
            pcm=event.pcm,
            sample_count=len(event.pcm) // frame_bytes,
        )

    @property
    def bytes_per_sample_frame(self) -> int:
        return self.format.channels * self.format.sample_width_bytes

    def validate_span(self, span: SampleSpan) -> None:
        if not isinstance(span, SampleSpan):
            raise TypeError("span must be a SampleSpan")
        if span.end_sample > self.sample_count:
            raise ValueError("sample span extends beyond canonical audio")

    def slice(self, span: SampleSpan) -> bytes:
        """Return an immutable, sample-aligned bounded PCM slice."""

        self.validate_span(span)
        frame_bytes = self.bytes_per_sample_frame
        return self.pcm[
            span.start_sample * frame_bytes : span.end_sample * frame_bytes
        ]

    def iter_chunks(self, span: SampleSpan, max_samples: int) -> Iterator[bytes]:
        """Iterate a span exactly once in bounded sample-aligned chunks."""

        self.validate_span(span)
        _validate_max_samples(max_samples)

        def chunks() -> Iterator[bytes]:
            cursor = span.start_sample
            while cursor < span.end_sample:
                end = min(span.end_sample, cursor + max_samples)
                yield self.slice(SampleSpan(cursor, end))
                cursor = end

        return chunks()


@dataclass(frozen=True)
class CanonicalAudioStoreDiagnostics:
    retained_utterance_count: int
    active_lease_count: int
    replay_request_count: int
    requested_sample_count: int
    released_utterance_count: int
    release_reasons: tuple[tuple[str, int], ...]


@dataclass
class _StoredAudio:
    audio: CanonicalUtteranceAudio
    retained: bool = True
    lease_ids: set[int] = field(default_factory=set)


class CanonicalAudioLease:
    """An idempotently releasable, utterance-bound view of retained PCM."""

    def __init__(
        self,
        store: CanonicalAudioStore,
        lease_id: int,
        utterance_id: str,
        audio_format: AudioFormat,
        sample_count: int,
    ) -> None:
        self._store = store
        self._lease_id = lease_id
        self._utterance_id = utterance_id
        self._format = audio_format
        self._sample_count = sample_count
        self._released = False

    @property
    def lease_id(self) -> int:
        return self._lease_id

    @property
    def utterance_id(self) -> str:
        return self._utterance_id

    @property
    def format(self) -> AudioFormat:
        return self._format

    @property
    def sample_count(self) -> int:
        return self._sample_count

    @property
    def released(self) -> bool:
        with self._store._lock:
            return self._released

    @property
    def pcm(self) -> bytes:
        """Return the immutable canonical buffer while this lease is active."""

        return self._store._whole_pcm(self)

    def slice(self, span: SampleSpan) -> bytes:
        return self._store._slice(self, span, count_request=True)

    def iter_chunks(self, span: SampleSpan, max_samples: int) -> Iterator[bytes]:
        _validate_max_samples(max_samples)
        self._store._begin_replay(self, span)

        def chunks() -> Iterator[bytes]:
            cursor = span.start_sample
            while cursor < span.end_sample:
                end = min(span.end_sample, cursor + max_samples)
                yield self._store._slice(
                    self,
                    SampleSpan(cursor, end),
                    count_request=False,
                )
                cursor = end

        return chunks()

    def release(self, reason: str = "consumer_released") -> bool:
        return self._store._release_lease(self, reason)

    def __enter__(self) -> Self:
        self._store._require_active(self)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc_value, traceback
        self.release()


class CanonicalAudioStore:
    """Own bounded canonical audio until producers and all consumers release it."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: dict[str, _StoredAudio] = {}
        self._leases: dict[int, str] = {}
        self._next_lease_id = 1
        self._replay_request_count = 0
        self._requested_sample_count = 0
        self._released_utterance_count = 0
        self._release_reasons: Counter[str] = Counter()

    def retain(self, audio: CanonicalUtteranceAudio) -> bool:
        if not isinstance(audio, CanonicalUtteranceAudio):
            raise TypeError("audio must be CanonicalUtteranceAudio")
        with self._lock:
            current = self._entries.get(audio.utterance_id)
            if current is not None:
                if current.retained and current.audio is audio:
                    return False
                raise ValueError(
                    f"canonical audio is already retained for {audio.utterance_id!r}"
                )
            self._entries[audio.utterance_id] = _StoredAudio(audio)
            return True

    def retain_speech_end(self, event: SpeechEnd) -> bool:
        return self.retain(CanonicalUtteranceAudio.from_speech_end(event))

    def try_retain_speech_end(self, event: SpeechEnd) -> bool:
        """Retain valid canonical PCM, or degrade without changing recognition."""

        try:
            audio = CanonicalUtteranceAudio.from_speech_end(event)
        except (TypeError, ValueError):
            return False
        return self.retain(audio)

    def lease(
        self,
        utterance_id: str,
        *,
        expected_format: AudioFormat | None = None,
    ) -> CanonicalAudioLease:
        if not isinstance(utterance_id, str):
            raise TypeError("utterance_id must be a string")
        with self._lock:
            entry = self._entries.get(utterance_id)
            if entry is None or not entry.retained:
                raise KeyError(f"canonical audio is not retained for {utterance_id!r}")
            if expected_format is not None and entry.audio.format != expected_format:
                raise ValueError("canonical audio format does not match the lease request")
            lease_id = self._next_lease_id
            self._next_lease_id += 1
            entry.lease_ids.add(lease_id)
            self._leases[lease_id] = utterance_id
            return CanonicalAudioLease(
                self,
                lease_id,
                utterance_id,
                entry.audio.format,
                entry.audio.sample_count,
            )

    def release_retained(self, utterance_id: str, reason: str) -> bool:
        _validate_release_reason(reason)
        with self._lock:
            entry = self._entries.get(utterance_id)
            if entry is None or not entry.retained:
                return False
            entry.retained = False
            self._released_utterance_count += 1
            self._release_reasons[reason] += 1
            if not entry.lease_ids:
                del self._entries[utterance_id]
            return True

    def diagnostics(self) -> CanonicalAudioStoreDiagnostics:
        with self._lock:
            return CanonicalAudioStoreDiagnostics(
                retained_utterance_count=sum(
                    entry.retained for entry in self._entries.values()
                ),
                active_lease_count=len(self._leases),
                replay_request_count=self._replay_request_count,
                requested_sample_count=self._requested_sample_count,
                released_utterance_count=self._released_utterance_count,
                release_reasons=tuple(sorted(self._release_reasons.items())),
            )

    def _require_active(self, lease: CanonicalAudioLease) -> _StoredAudio:
        with self._lock:
            utterance_id = self._leases.get(lease.lease_id)
            entry = self._entries.get(lease.utterance_id)
            if (
                lease._released
                or utterance_id != lease.utterance_id
                or entry is None
                or lease.lease_id not in entry.lease_ids
            ):
                raise RuntimeError("canonical audio lease has been released")
            return entry

    def _whole_pcm(self, lease: CanonicalAudioLease) -> bytes:
        with self._lock:
            return self._require_active(lease).audio.pcm

    def _begin_replay(self, lease: CanonicalAudioLease, span: SampleSpan) -> None:
        with self._lock:
            entry = self._require_active(lease)
            entry.audio.validate_span(span)
            self._replay_request_count += 1
            self._requested_sample_count += span.sample_count

    def _slice(
        self,
        lease: CanonicalAudioLease,
        span: SampleSpan,
        *,
        count_request: bool,
    ) -> bytes:
        with self._lock:
            entry = self._require_active(lease)
            entry.audio.validate_span(span)
            audio = entry.audio
            if count_request:
                self._replay_request_count += 1
                self._requested_sample_count += span.sample_count
        return audio.slice(span)

    def _release_lease(self, lease: CanonicalAudioLease, reason: str) -> bool:
        _validate_release_reason(reason)
        with self._lock:
            if lease._released:
                return False
            utterance_id = self._leases.get(lease.lease_id)
            entry = self._entries.get(lease.utterance_id)
            if (
                utterance_id != lease.utterance_id
                or entry is None
                or lease.lease_id not in entry.lease_ids
            ):
                raise RuntimeError("canonical audio lease registry is inconsistent")
            entry.lease_ids.remove(lease.lease_id)
            del self._leases[lease.lease_id]
            lease._released = True
            self._release_reasons[reason] += 1
            if not entry.retained and not entry.lease_ids:
                del self._entries[lease.utterance_id]
            return True


def _validate_audio_format(audio_format: AudioFormat) -> None:
    for name in ("sample_rate", "channels", "sample_width_bytes"):
        value = getattr(audio_format, name)
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"audio format {name} must be an integer")
        if value <= 0:
            raise ValueError(f"audio format {name} must be positive")
    if not isinstance(audio_format.sample_format, str):
        raise TypeError("audio sample_format must be a string")
    if not audio_format.sample_format:
        raise ValueError("audio sample_format must not be empty")


def _validate_max_samples(max_samples: int) -> None:
    if not isinstance(max_samples, int) or isinstance(max_samples, bool):
        raise TypeError("max_samples must be an integer")
    if max_samples <= 0:
        raise ValueError("max_samples must be positive")


def _validate_release_reason(reason: str) -> None:
    if not isinstance(reason, str):
        raise TypeError("release reason must be a string")
    if not reason or len(reason) > 80:
        raise ValueError("release reason must contain 1 to 80 characters")


__all__ = [
    "CanonicalAudioLease",
    "CanonicalAudioStore",
    "CanonicalAudioStoreDiagnostics",
    "CanonicalUtteranceAudio",
    "SampleSpan",
]
