# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from voice_muffin.audio.wav_io import write_wav
from voice_muffin.core.config import AudioConfig, DebugConfig, EndpointingConfig
from voice_muffin.core.events import (
    AudioFormat,
    HangoverStarted,
    SpeechEnd,
    SpeechFrame,
    SpeechStart,
)

EndpointDebugEvent = SpeechStart | SpeechFrame | HangoverStarted | SpeechEnd


def make_run_dir(base_dir: str | Path, suffix: str) -> Path:
    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = Path(base_dir) / f"{timestamp}_{suffix}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def write_json(path: str | Path, data: dict[str, Any]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def append_jsonl(path: str | Path, data: dict[str, Any]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(data, separators=(",", ":")) + "\n")


def audio_manifest(audio: AudioConfig) -> dict[str, Any]:
    return {
        "sample_rate": audio.sample_rate,
        "channels": audio.channels,
        "sample_width_bytes": audio.sample_width_bytes,
        "sample_format": audio.sample_format,
        "block_ms": audio.block_ms,
        "expected_chunk_bytes": audio.to_audio_format().bytes_for_ms(audio.block_ms),
    }


def endpointing_manifest(endpointing: EndpointingConfig) -> dict[str, Any]:
    return asdict(endpointing)


def output_manifest(debug: DebugConfig) -> dict[str, bool]:
    return {
        "save_stream_wav": debug.save_stream_wav,
        "save_utterance_wavs": debug.save_utterance_wavs,
        "save_event_log": debug.save_event_log,
        "allow_sensitive_transcript_text": (
            debug.allow_sensitive_transcript_text
        ),
        "allow_sensitive_audio_persistence": (
            debug.allow_sensitive_audio_persistence
        ),
    }


def validate_file_prefix(file_prefix: str) -> str:
    if "/" in file_prefix or "\\" in file_prefix or "\0" in file_prefix:
        # Prefixes label benchmark cohorts; path components would let a
        # recording escape the run's dedicated utterances directory.
        raise ValueError("file_prefix must be a literal file-name prefix")
    return file_prefix


class UtteranceDebugWriter:
    def __init__(
        self,
        run_dir: Path,
        audio_format: AudioFormat,
        endpointing: EndpointingConfig,
        save_utterance_wavs: bool = False,
        save_event_log: bool = DebugConfig.save_event_log,
        allow_sensitive_audio_persistence: bool = False,
        file_prefix: str = "",
    ) -> None:
        if (
            save_utterance_wavs
            and not allow_sensitive_audio_persistence
        ):
            raise ValueError(
                "utterance WAV saving requires the sensitive-audio grant"
            )
        self.run_dir = run_dir
        self.audio_format = audio_format
        self.endpointing = endpointing
        self.save_utterance_wavs = save_utterance_wavs
        self.save_event_log = save_event_log
        self.file_prefix = validate_file_prefix(file_prefix)
        self.events_path = run_dir / "events.jsonl"
        self.utterances_dir = run_dir / "utterances"
        self.utterances_dir.mkdir(parents=True, exist_ok=True)
        self.frame_counts: dict[str, dict[str, int]] = defaultdict(
            lambda: {
                "speech_frames": 0,
                "non_speech_frames": 0,
                "silence_frames_at_end": 0,
            }
        )

    def handle(self, event: EndpointDebugEvent) -> None:
        if isinstance(event, SpeechStart):
            self._write_event(
                {
                    "type": "speech_start",
                    "utterance_id": event.utterance_id,
                    "t": event.timestamp_monotonic,
                    "pre_roll_ms": event.pre_roll_ms,
                }
            )
            return

        if isinstance(event, SpeechFrame):
            counts = self.frame_counts[event.utterance_id]
            if event.is_speech:
                counts["speech_frames"] += 1
                counts["silence_frames_at_end"] = 0
            else:
                counts["non_speech_frames"] += 1
                counts["silence_frames_at_end"] += 1

            self._write_event(
                {
                    "type": "speech_frame",
                    "utterance_id": event.utterance_id,
                    "seq": event.chunk.sequence,
                    "t": event.chunk.timestamp_monotonic,
                    "is_speech": event.is_speech,
                    "is_pre_roll": event.is_pre_roll,
                }
            )
            return

        if isinstance(event, HangoverStarted):
            self._write_event(
                {
                    "type": "hangover_started",
                    "utterance_id": event.utterance_id,
                    "t": event.timestamp_monotonic,
                }
            )
            return

        if isinstance(event, SpeechEnd):
            wav_name = f"{self.file_prefix}{event.utterance_id}.wav"
            json_name = f"{self.file_prefix}{event.utterance_id}.json"
            wav_path = self.utterances_dir / wav_name
            json_path = self.utterances_dir / json_name
            relative_wav = f"utterances/{wav_name}"
            duration_ms = int(len(event.pcm) / event.format.bytes_per_second * 1000)

            if self.save_utterance_wavs:
                write_wav(wav_path, event.pcm, event.format)

            counts = self.frame_counts[event.utterance_id]
            write_json(
                json_path,
                {
                    "utterance_id": event.utterance_id,
                    "wav": wav_name if self.save_utterance_wavs else None,
                    "started_at_monotonic": event.started_at_monotonic,
                    "ended_at_monotonic": event.ended_at_monotonic,
                    "duration_ms": duration_ms,
                    "reason": event.reason,
                    "vad": counts,
                    "audio": {
                        "sample_rate": event.format.sample_rate,
                        "channels": event.format.channels,
                        "sample_width_bytes": event.format.sample_width_bytes,
                    },
                },
            )

            self._write_event(
                {
                    "type": "speech_end",
                    "utterance_id": event.utterance_id,
                    "t": event.ended_at_monotonic,
                    "duration_ms": duration_ms,
                    "reason": event.reason,
                    "wav": relative_wav if self.save_utterance_wavs else None,
                }
            )

    def _write_event(self, data: dict[str, Any]) -> None:
        if self.save_event_log:
            append_jsonl(self.events_path, data)
