# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class AudioFormat:
    sample_rate: int
    channels: int
    sample_width_bytes: int
    sample_format: str = "pcm_s16le"

    @property
    def bytes_per_second(self) -> int:
        return self.sample_rate * self.channels * self.sample_width_bytes

    def bytes_for_ms(self, ms: int) -> int:
        return int(self.bytes_per_second * ms / 1000)


@dataclass(frozen=True)
class AudioChunk:
    pcm: bytes
    format: AudioFormat
    timestamp_monotonic: float
    sequence: int
    status: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class SpeechStart:
    utterance_id: str
    timestamp_monotonic: float
    pre_roll_ms: int


@dataclass(frozen=True)
class SpeechFrame:
    utterance_id: str
    chunk: AudioChunk
    is_speech: bool
    is_pre_roll: bool = False


@dataclass(frozen=True)
class HangoverStarted:
    """A trailing-silence run began while an utterance was still active."""

    utterance_id: str
    timestamp_monotonic: float


SpeechEndReason = Literal["end_silence", "max_utterance", "manual_stop"]


@dataclass(frozen=True)
class SpeechEnd:
    utterance_id: str
    started_at_monotonic: float
    ended_at_monotonic: float
    pcm: bytes
    format: AudioFormat
    reason: SpeechEndReason
