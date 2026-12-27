# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import typer

from voice_muffin.audio.endpointing import EndpointDetector
from voice_muffin.audio.replay import replay_wav
from voice_muffin.audio.wav_io import read_wav
from voice_muffin.core.config import DEFAULT_CONFIG_PATH, EndpointingConfig, load_config
from voice_muffin.devtools.output import (
    UtteranceDebugWriter,
    audio_manifest,
    endpointing_manifest,
    make_run_dir,
    output_manifest,
    write_json,
)


def main(
    source_wav: Path = typer.Argument(..., exists=True, file_okay=True, dir_okay=False),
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
) -> None:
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

    run_dir = make_run_dir(config.debug.base_dir, "replay")
    write_json(
        run_dir / "source.json",
        {
            "source_wav": str(source_wav),
            "replay_mode": "offline_endpointing",
            "note": "No STT, no command interpretation",
        },
    )
    write_json(
        run_dir / "manifest.json",
        {
            "kind": "replay",
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "audio": audio_manifest(audio),
            "endpointing": endpointing_manifest(endpointing),
            "outputs": output_manifest(config.debug),
        },
    )

    _, source_format = read_wav(source_wav)
    detector = EndpointDetector(
        sample_rate=source_format.sample_rate,
        frame_ms=audio.block_ms,
        vad_aggressiveness=endpointing.vad_aggressiveness,
        pre_roll_ms=endpointing.pre_roll_ms,
        min_speech_ms=endpointing.min_speech_ms,
        end_silence_ms=endpointing.end_silence_ms,
        max_utterance_ms=endpointing.max_utterance_ms,
    )
    writer = UtteranceDebugWriter(
        run_dir=run_dir,
        audio_format=source_format,
        endpointing=endpointing,
        save_utterance_wavs=config.debug.save_utterance_wavs,
        save_event_log=config.debug.save_event_log,
        allow_sensitive_audio_persistence=(
            config.debug.allow_sensitive_audio_persistence
        ),
    )

    for event in replay_wav(source_wav, detector, frame_ms=audio.block_ms):
        writer.handle(event)

    print(f"Wrote {run_dir}")


if __name__ == "__main__":
    typer.run(main)
