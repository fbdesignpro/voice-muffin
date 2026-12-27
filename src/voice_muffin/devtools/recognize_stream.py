# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import time
from pathlib import Path

import typer

from voice_muffin.audio.capture import AudioCaptureService
from voice_muffin.core.config import DEFAULT_CONFIG_PATH, load_config
from voice_muffin.devtools.vosk_eval import create_recognizer, decode_result, print_result


def main(
    seconds: float | None = typer.Option(None, "--seconds", min=0.1, help="Stop after N seconds."),
    config_path: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", help="TOML config path."),
    partials: bool = typer.Option(True, "--partials/--no-partials", help="Print partial text."),
    words: bool = typer.Option(False, "--words", help="Include word timing data in JSON output."),
    json_output: bool = typer.Option(False, "--json", help="Print raw JSONL-style results."),
) -> None:
    config = load_config(config_path)
    audio = config.audio
    recognizer = create_recognizer(config, audio.sample_rate, words=words)
    capture = AudioCaptureService(
        sample_rate=audio.sample_rate,
        block_ms=audio.block_ms,
        channels=audio.channels,
        queue_max_chunks=audio.queue_max_chunks,
    )
    deadline = None if seconds is None else time.monotonic() + seconds
    last_partial = ""
    result_texts: list[str] = []

    if not json_output:
        typer.echo("Listening. Press Ctrl+C to stop.")

    try:
        capture.start()
        while deadline is None or time.monotonic() < deadline:
            chunk = capture.read_chunk(timeout=0.1)
            if chunk is None:
                continue

            if recognizer.AcceptWaveform(chunk.pcm):
                result = decode_result(recognizer.Result())
                text = str(result.get("text", "")).strip()
                if text:
                    result_texts.append(text)
                print_result("result", result, json_output)
                last_partial = ""
            elif partials:
                partial = decode_result(recognizer.PartialResult())
                partial_text = str(partial.get("partial", "")).strip()
                if partial_text and partial_text != last_partial:
                    print_result("partial", partial, json_output)
                    last_partial = partial_text
    except KeyboardInterrupt:
        pass
    finally:
        capture.stop()

    final = decode_result(recognizer.FinalResult())
    final_text = str(final.get("text", "")).strip()
    if final_text:
        result_texts.append(final_text)

    if json_output:
        typer.echo(json.dumps({"type": "final", **final}, ensure_ascii=False))
        typer.echo(
            json.dumps(
                {"type": "summary", "text": " ".join(result_texts).strip()},
                ensure_ascii=False,
            )
        )
        return

    print_result("final", final, json_output=False)
    typer.echo(f"[summary] {' '.join(result_texts).strip()}")


if __name__ == "__main__":
    typer.run(main)

