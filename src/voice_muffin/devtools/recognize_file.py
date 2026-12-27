# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
from pathlib import Path

import typer

from voice_muffin.audio.wav_io import read_wav, split_pcm_frames
from voice_muffin.core.config import DEFAULT_CONFIG_PATH, load_config
from voice_muffin.devtools.vosk_eval import (
    create_recognizer,
    decode_result,
    print_result,
    require_project_wav_format,
)


def main(
    wav_path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    config_path: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", help="TOML config path."),
    frame_ms: int = typer.Option(20, "--frame-ms", min=10, help="Recognition chunk size."),
    partials: bool = typer.Option(False, "--partials", help="Print partial hypotheses."),
    words: bool = typer.Option(False, "--words", help="Include word timing data in JSON output."),
    json_output: bool = typer.Option(False, "--json", help="Print raw JSONL-style results."),
) -> None:
    config = load_config(config_path)
    pcm, audio_format = read_wav(wav_path)
    require_project_wav_format(audio_format, config.audio.to_audio_format())

    recognizer = create_recognizer(config, audio_format.sample_rate, words=words)
    frames = split_pcm_frames(pcm, audio_format, frame_ms)
    segment_texts: list[str] = []

    for frame in frames:
        if recognizer.AcceptWaveform(frame):
            result = decode_result(recognizer.Result())
            text = str(result.get("text", "")).strip()
            if text:
                segment_texts.append(text)
            print_result("result", result, json_output)
        elif partials:
            partial = decode_result(recognizer.PartialResult())
            print_result("partial", partial, json_output)

    final = decode_result(recognizer.FinalResult())
    final_text = str(final.get("text", "")).strip()
    if final_text:
        segment_texts.append(final_text)

    if json_output:
        typer.echo(json.dumps({"type": "final", **final}, ensure_ascii=False))
        typer.echo(
            json.dumps(
                {"type": "summary", "text": " ".join(segment_texts).strip()},
                ensure_ascii=False,
            )
        )
        return

    print_result("final", final, json_output=False)
    typer.echo(f"[summary] {' '.join(segment_texts).strip()}")


if __name__ == "__main__":
    typer.run(main)

