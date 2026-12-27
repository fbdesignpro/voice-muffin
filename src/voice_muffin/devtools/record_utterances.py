# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import typer

from voice_muffin.audio.capture import AudioCaptureService
from voice_muffin.audio.endpointing import EndpointDetector
from voice_muffin.core.config import DEFAULT_CONFIG_PATH, EndpointingConfig, load_config
from voice_muffin.devtools.output import (
    UtteranceDebugWriter,
    audio_manifest,
    endpointing_manifest,
    make_run_dir,
    output_manifest,
    validate_file_prefix,
    write_json,
)


def main(
    seconds: float | None = typer.Option(
        None,
        "--seconds",
        min=0.1,
        help="Optional recording duration. Omit to record until Ctrl+C.",
    ),
    vad: int | None = typer.Option(None, "--vad", min=0, max=3, help="WebRTC VAD level."),
    end_silence_ms: int | None = typer.Option(
        None,
        "--end-silence-ms",
        min=20,
        help="Trailing silence needed to end an utterance.",
    ),
    pre_roll_ms: int | None = typer.Option(
        None,
        "--pre-roll-ms",
        min=0,
        help="Audio retained before detected speech start.",
    ),
    config_path: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", help="TOML config path."),
    file_prefix: str = typer.Option(
        "",
        "--file-prefix",
        help="Literal prefix for every saved utterance WAV and JSON file name.",
    ),
) -> None:
    try:
        validate_file_prefix(file_prefix)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--file-prefix") from exc
    config = load_config(config_path)
    audio = config.audio
    endpointing = EndpointingConfig(
        vad_aggressiveness=vad
        if vad is not None
        else config.endpointing.vad_aggressiveness,
        pre_roll_ms=pre_roll_ms if pre_roll_ms is not None else config.endpointing.pre_roll_ms,
        min_speech_ms=config.endpointing.min_speech_ms,
        end_silence_ms=end_silence_ms
        if end_silence_ms is not None
        else config.endpointing.end_silence_ms,
        max_utterance_ms=config.endpointing.max_utterance_ms,
    )

    run_dir = make_run_dir(config.debug.base_dir, "utterances")
    write_json(
        run_dir / "manifest.json",
        {
            "kind": "utterance_recording",
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "audio": audio_manifest(audio),
            "endpointing": endpointing_manifest(endpointing),
            "outputs": output_manifest(config.debug),
            "file_prefix": file_prefix,
        },
    )

    detector = EndpointDetector(
        sample_rate=audio.sample_rate,
        frame_ms=audio.block_ms,
        vad_aggressiveness=endpointing.vad_aggressiveness,
        pre_roll_ms=endpointing.pre_roll_ms,
        min_speech_ms=endpointing.min_speech_ms,
        end_silence_ms=endpointing.end_silence_ms,
        max_utterance_ms=endpointing.max_utterance_ms,
    )
    writer = UtteranceDebugWriter(
        run_dir=run_dir,
        audio_format=audio.to_audio_format(),
        endpointing=endpointing,
        save_utterance_wavs=config.debug.save_utterance_wavs,
        save_event_log=config.debug.save_event_log,
        allow_sensitive_audio_persistence=(
            config.debug.allow_sensitive_audio_persistence
        ),
        file_prefix=file_prefix,
    )
    capture = AudioCaptureService(
        sample_rate=audio.sample_rate,
        block_ms=audio.block_ms,
        channels=audio.channels,
        queue_max_chunks=audio.queue_max_chunks,
    )

    expected_chunk_bytes = audio.to_audio_format().bytes_for_ms(audio.block_ms)
    deadline = time.monotonic() + seconds if seconds is not None else None

    try:
        capture.start()
        while deadline is None or time.monotonic() < deadline:
            chunk = capture.read_chunk(timeout=0.1)
            if chunk is None:
                continue
            if len(chunk.pcm) != expected_chunk_bytes:
                print(
                    f"Warning: chunk {chunk.sequence} has {len(chunk.pcm)} bytes; "
                    f"expected {expected_chunk_bytes}. Skipping."
                )
                continue
            for event in detector.accept(chunk):
                writer.handle(event)
    except KeyboardInterrupt:
        print("Stopping recording.")
    finally:
        capture.stop()
        final_event = detector.finish(reason="manual_stop")
        if final_event is not None:
            writer.handle(final_event)

    print(f"Wrote {run_dir}")
    if capture.dropped_chunks:
        print(f"Warning: dropped {capture.dropped_chunks} chunks.")


if __name__ == "__main__":
    typer.run(main)
