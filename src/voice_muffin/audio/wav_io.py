# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import wave
from pathlib import Path

from voice_muffin.core.events import AudioFormat


def write_wav(path: str | Path, pcm: bytes, audio_format: AudioFormat) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with wave.open(str(output_path), "wb") as wav_file:
        wav_file.setnchannels(audio_format.channels)
        wav_file.setsampwidth(audio_format.sample_width_bytes)
        wav_file.setframerate(audio_format.sample_rate)
        wav_file.writeframes(pcm)


def read_wav(path: str | Path) -> tuple[bytes, AudioFormat]:
    input_path = Path(path)

    with wave.open(str(input_path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width_bytes = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        pcm = wav_file.readframes(wav_file.getnframes())

    return pcm, AudioFormat(
        sample_rate=sample_rate,
        channels=channels,
        sample_width_bytes=sample_width_bytes,
        sample_format="pcm_s16le",
    )


def split_pcm_frames(pcm: bytes, audio_format: AudioFormat, frame_ms: int) -> list[bytes]:
    frame_bytes = audio_format.bytes_for_ms(frame_ms)
    if frame_bytes <= 0:
        raise ValueError("frame_ms must produce at least one byte per frame")

    usable_len = len(pcm) - (len(pcm) % frame_bytes)
    return [pcm[index : index + frame_bytes] for index in range(0, usable_len, frame_bytes)]

