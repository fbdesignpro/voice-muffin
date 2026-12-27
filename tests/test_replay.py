# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

import json
from pathlib import Path

import pytest

from voice_muffin.audio.endpointing import EndpointDetector
from voice_muffin.audio.replay import replay_wav, validate_replay_format
from voice_muffin.audio.wav_io import write_wav
from voice_muffin.core.config import EndpointingConfig, load_config_text
from voice_muffin.core.events import AudioFormat, HangoverStarted
from voice_muffin.devtools.output import UtteranceDebugWriter


class FakeVad:
    def __init__(self, decisions: list[bool]) -> None:
        self.decisions = decisions
        self.index = 0

    def is_speech(self, pcm: bytes, sample_rate: int) -> bool:
        value = self.decisions[self.index]
        self.index += 1
        return value


def test_replay_wav_processes_supported_stream(tmp_path: Path) -> None:
    audio_format = AudioFormat(sample_rate=16000, channels=1, sample_width_bytes=2)
    wav_path = tmp_path / "stream.wav"
    write_wav(wav_path, b"\x00\x00" * 320 * 5, audio_format)
    detector = EndpointDetector(vad=FakeVad([False] * 5))

    events = replay_wav(wav_path, detector)

    assert events == []


def test_validate_replay_format_rejects_unsupported_wav_format() -> None:
    audio_format = AudioFormat(sample_rate=44100, channels=2, sample_width_bytes=2)

    with pytest.raises(ValueError, match="Unsupported WAV format"):
        validate_replay_format(audio_format)


def test_replay_preserves_hangover_notifications(tmp_path: Path) -> None:
    audio_format = AudioFormat(sample_rate=16000, channels=1, sample_width_bytes=2)
    wav_path = tmp_path / "hangover.wav"
    write_wav(wav_path, b"\x00\x00" * 320 * 5, audio_format)
    detector = EndpointDetector(
        min_speech_ms=20,
        end_silence_ms=1000,
        pre_roll_ms=20,
        vad=FakeVad([True, False, True, False, True]),
    )

    events = replay_wav(wav_path, detector)

    assert [
        event.timestamp_monotonic for event in events if isinstance(event, HangoverStarted)
    ] == [
        0.02,
        0.06,
    ]


def test_omitting_event_logging_skips_the_event_file(tmp_path: Path) -> None:
    config = load_config_text("[debug]\n")
    assert not config.debug.save_event_log
    writer = UtteranceDebugWriter(tmp_path, config.audio.to_audio_format(), config.endpointing)
    writer.handle(HangoverStarted("utt_0007", 12.5))
    assert not (tmp_path / "events.jsonl").exists()


def test_debug_writer_serializes_hangover_notification(tmp_path: Path) -> None:
    audio_format = AudioFormat(sample_rate=16000, channels=1, sample_width_bytes=2)
    writer = UtteranceDebugWriter(
        run_dir=tmp_path,
        audio_format=audio_format,
        endpointing=EndpointingConfig(),
        save_utterance_wavs=False,
        save_event_log=True,
    )

    writer.handle(HangoverStarted("utt_0007", 12.5))

    row = json.loads((tmp_path / "events.jsonl").read_text(encoding="utf-8"))
    assert row == {
        "type": "hangover_started",
        "utterance_id": "utt_0007",
        "t": 12.5,
    }
