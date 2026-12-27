# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from pathlib import Path

from voice_muffin.audio.endpointing import EndpointDetector, EndpointEvent
from voice_muffin.audio.wav_io import read_wav, split_pcm_frames
from voice_muffin.core.events import AudioChunk, AudioFormat

SUPPORTED_FORMAT = AudioFormat(sample_rate=16000, channels=1, sample_width_bytes=2)


def validate_replay_format(audio_format: AudioFormat) -> None:
    if (
        audio_format.sample_rate != SUPPORTED_FORMAT.sample_rate
        or audio_format.channels != SUPPORTED_FORMAT.channels
        or audio_format.sample_width_bytes != SUPPORTED_FORMAT.sample_width_bytes
    ):
        raise ValueError("Unsupported WAV format. Expected 16000 Hz, mono, 16-bit PCM.")


def replay_wav(path: str | Path, detector: EndpointDetector, frame_ms: int = 20) -> list[EndpointEvent]:
    pcm, audio_format = read_wav(path)
    validate_replay_format(audio_format)

    events: list[EndpointEvent] = []
    for sequence, frame in enumerate(split_pcm_frames(pcm, audio_format, frame_ms), start=1):
        chunk = AudioChunk(
            pcm=frame,
            format=audio_format,
            timestamp_monotonic=(sequence - 1) * frame_ms / 1000,
            sequence=sequence,
        )
        events.extend(detector.accept(chunk))

    final_event = detector.finish(reason="manual_stop")
    if final_event is not None:
        events.append(final_event)

    return events

