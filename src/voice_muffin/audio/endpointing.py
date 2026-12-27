# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from collections import deque
from typing import Protocol

import webrtcvad

from voice_muffin.core.events import (
    AudioChunk,
    AudioFormat,
    HangoverStarted,
    SpeechEnd,
    SpeechFrame,
    SpeechStart,
)

EndpointEvent = SpeechStart | SpeechFrame | HangoverStarted | SpeechEnd


class VadLike(Protocol):
    def is_speech(self, pcm: bytes, sample_rate: int) -> bool: ...


class EndpointDetector:
    def __init__(
        self,
        sample_rate: int = 16000,
        frame_ms: int = 20,
        vad_aggressiveness: int = 2,
        pre_roll_ms: int = 400,
        min_speech_ms: int = 160,
        end_silence_ms: int = 600,
        max_utterance_ms: int = 30000,
        vad: VadLike | None = None,
        channels: int = 1,
        sample_width_bytes: int = 2,
        sample_format: str = "pcm_s16le",
    ) -> None:
        if frame_ms not in {10, 20, 30}:
            raise ValueError("WebRTC VAD frame_ms must be 10, 20, or 30")
        if channels != 1 or sample_width_bytes != 2:
            raise ValueError("WebRTC VAD endpointing requires mono 16-bit PCM")

        self.sample_rate = sample_rate
        self.format = AudioFormat(
            sample_rate,
            channels,
            sample_width_bytes,
            sample_format,
        )
        self.frame_ms = frame_ms
        self.bytes_per_frame = (
            int(sample_rate * frame_ms / 1000)
            * channels
            * sample_width_bytes
        )
        self.vad = vad if vad is not None else webrtcvad.Vad(vad_aggressiveness)

        self.pre_roll_frames = max(1, pre_roll_ms // frame_ms)
        self.min_speech_frames = max(1, min_speech_ms // frame_ms)
        self.end_silence_frames = max(1, end_silence_ms // frame_ms)
        self.max_utterance_frames = max(1, max_utterance_ms // frame_ms)

        self.pre_roll: deque[tuple[AudioChunk, bool]] = deque(maxlen=self.pre_roll_frames)
        self.in_speech = False
        self.utterance_id: str | None = None
        self.utterance_chunks: list[AudioChunk] = []
        self.speech_run_frames = 0
        self.trailing_silence_frames = 0
        self.utterance_counter = 0

    def accept(self, chunk: AudioChunk) -> list[EndpointEvent]:
        if len(chunk.pcm) != self.bytes_per_frame:
            raise ValueError(
                f"Expected {self.bytes_per_frame} bytes per frame, got {len(chunk.pcm)}"
            )
        if chunk.format != self.format:
            raise ValueError(
                f"Expected frozen audio format {self.format!r}, got {chunk.format!r}"
            )

        events: list[EndpointEvent] = []
        is_speech = self.vad.is_speech(chunk.pcm, self.sample_rate)

        if not self.in_speech:
            self.pre_roll.append((chunk, is_speech))

            if is_speech:
                self.speech_run_frames += 1
            else:
                self.speech_run_frames = 0

            if self.speech_run_frames >= self.min_speech_frames:
                self.in_speech = True
                self.utterance_id = self._next_utterance_id()
                self.utterance_chunks = [pre_chunk for pre_chunk, _ in self.pre_roll]
                self.trailing_silence_frames = 0

                events.append(
                    SpeechStart(
                        utterance_id=self.utterance_id,
                        timestamp_monotonic=chunk.timestamp_monotonic,
                        pre_roll_ms=self.pre_roll_frames * self.frame_ms,
                    )
                )

                for pre_chunk, pre_is_speech in self.pre_roll:
                    events.append(
                        SpeechFrame(
                            utterance_id=self.utterance_id,
                            chunk=pre_chunk,
                            is_speech=pre_is_speech,
                            is_pre_roll=True,
                        )
                    )

            return events

        assert self.utterance_id is not None

        self.utterance_chunks.append(chunk)
        events.append(
            SpeechFrame(
                utterance_id=self.utterance_id,
                chunk=chunk,
                is_speech=is_speech,
                is_pre_roll=False,
            )
        )

        if is_speech:
            self.trailing_silence_frames = 0
        else:
            if self.trailing_silence_frames == 0:
                events.append(
                    HangoverStarted(
                        utterance_id=self.utterance_id,
                        timestamp_monotonic=chunk.timestamp_monotonic,
                    )
                )
            self.trailing_silence_frames += 1

        if self.trailing_silence_frames >= self.end_silence_frames:
            events.append(self._finish(reason="end_silence"))
        elif len(self.utterance_chunks) >= self.max_utterance_frames:
            events.append(self._finish(reason="max_utterance"))

        return events

    def finish(self, reason: str = "manual_stop") -> SpeechEnd | None:
        if not self.in_speech or not self.utterance_chunks:
            self._reset_pending_speech()
            return None
        if reason not in {"end_silence", "max_utterance", "manual_stop"}:
            raise ValueError(f"Unsupported SpeechEnd reason: {reason}")
        return self._finish(reason=reason)  # type: ignore[arg-type]

    def _finish(self, reason: str) -> SpeechEnd:
        assert self.utterance_id is not None
        assert self.utterance_chunks

        pcm = b"".join(chunk.pcm for chunk in self.utterance_chunks)
        started = self.utterance_chunks[0].timestamp_monotonic
        ended = self.utterance_chunks[-1].timestamp_monotonic
        audio_format = self.utterance_chunks[0].format

        event = SpeechEnd(
            utterance_id=self.utterance_id,
            started_at_monotonic=started,
            ended_at_monotonic=ended,
            pcm=pcm,
            format=audio_format,
            reason=reason,  # type: ignore[arg-type]
        )

        self.in_speech = False
        self.utterance_id = None
        self.utterance_chunks = []
        self._reset_pending_speech()

        return event

    def _reset_pending_speech(self) -> None:
        self.speech_run_frames = 0
        self.trailing_silence_frames = 0
        self.pre_roll.clear()

    def _next_utterance_id(self) -> str:
        self.utterance_counter += 1
        return f"utt_{self.utterance_counter:04d}"
