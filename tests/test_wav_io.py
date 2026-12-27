# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from pathlib import Path

from voice_muffin.audio.wav_io import read_wav, split_pcm_frames, write_wav
from voice_muffin.core.events import AudioFormat


def test_wav_roundtrip(tmp_path: Path) -> None:
    audio_format = AudioFormat(sample_rate=16000, channels=1, sample_width_bytes=2)
    pcm = b"\x00\x00" * 16000
    path = tmp_path / "test.wav"

    write_wav(path, pcm, audio_format)
    loaded_pcm, loaded_format = read_wav(path)

    assert loaded_pcm == pcm
    assert loaded_format.sample_rate == 16000
    assert loaded_format.channels == 1
    assert loaded_format.sample_width_bytes == 2


def test_one_second_16khz_mono_int16_is_32000_bytes() -> None:
    audio_format = AudioFormat(sample_rate=16000, channels=1, sample_width_bytes=2)
    pcm = b"\x00\x00" * 16000

    assert len(pcm) == audio_format.bytes_per_second
    assert len(pcm) == 32000


def test_split_pcm_frames() -> None:
    audio_format = AudioFormat(sample_rate=16000, channels=1, sample_width_bytes=2)
    pcm = b"\x00\x00" * 16000

    frames = split_pcm_frames(pcm, audio_format, frame_ms=20)

    assert len(frames) == 50
    assert all(len(frame) == 640 for frame in frames)

