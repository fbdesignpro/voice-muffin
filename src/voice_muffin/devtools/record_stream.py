# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import typer

from voice_muffin.audio.capture import AudioCaptureService
from voice_muffin.audio.wav_io import write_wav
from voice_muffin.core.config import DEFAULT_CONFIG_PATH, load_config
from voice_muffin.devtools.output import make_run_dir, write_json


def main(
    seconds: float = typer.Option(10.0, "--seconds", min=0.1, help="Recording duration."),
    config_path: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", help="TOML config path."),
) -> None:
    config = load_config(config_path)
    if not config.debug.save_stream_wav:
        raise typer.BadParameter(
            "stream WAV persistence requires debug.save_stream_wav=true and "
            "debug.allow_sensitive_audio_persistence=true",
            param_hint="--config",
        )
    audio = config.audio
    audio_format = audio.to_audio_format()
    expected_chunk_bytes = audio_format.bytes_for_ms(audio.block_ms)
    run_dir = make_run_dir(config.debug.base_dir, "stream")
    stream_path = run_dir / "stream.wav"
    manifest_path = run_dir / "manifest.json"

    pcm = bytearray()
    chunks_written = 0
    chunk_size_warnings = 0
    deadline = time.monotonic() + seconds

    capture = AudioCaptureService(
        sample_rate=audio.sample_rate,
        block_ms=audio.block_ms,
        channels=audio.channels,
        queue_max_chunks=audio.queue_max_chunks,
    )

    try:
        capture.start()
        while time.monotonic() < deadline:
            chunk = capture.read_chunk(timeout=0.1)
            if chunk is None:
                continue
            if len(chunk.pcm) != expected_chunk_bytes:
                chunk_size_warnings += 1
                print(
                    f"Warning: chunk {chunk.sequence} has {len(chunk.pcm)} bytes; "
                    f"expected {expected_chunk_bytes}."
                )
            pcm.extend(chunk.pcm)
            chunks_written += 1
    finally:
        capture.stop()

    write_wav(stream_path, bytes(pcm), audio_format)
    write_json(
        manifest_path,
        {
            "kind": "stream_recording",
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "sample_rate": audio.sample_rate,
            "channels": audio.channels,
            "sample_width_bytes": audio.sample_width_bytes,
            "sample_format": audio.sample_format,
            "block_ms": audio.block_ms,
            "expected_chunk_bytes": expected_chunk_bytes,
            "duration_seconds": seconds,
            "chunks_written": chunks_written,
            "dropped_chunks": capture.dropped_chunks,
            "chunk_size_warnings": chunk_size_warnings,
            "wav": "stream.wav",
        },
    )

    print(f"Wrote {stream_path}")
    print(f"Wrote {manifest_path}")
    if capture.dropped_chunks:
        print(f"Warning: dropped {capture.dropped_chunks} chunks.")


if __name__ == "__main__":
    typer.run(main)
