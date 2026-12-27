# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import typer

from voice_muffin.core.config import AppConfig
from voice_muffin.core.events import AudioFormat
from voice_muffin.recognition.vosk import load_vosk_model


def require_project_wav_format(audio_format: AudioFormat, expected: AudioFormat) -> None:
    if (
        audio_format.sample_rate == expected.sample_rate
        and audio_format.channels == expected.channels
        and audio_format.sample_width_bytes == expected.sample_width_bytes
    ):
        return

    typer.echo(
        "Unsupported WAV format. "
        f"Expected {expected.sample_rate} Hz, {expected.channels} channel, "
        f"{expected.sample_width_bytes * 8}-bit PCM; got "
        f"{audio_format.sample_rate} Hz, {audio_format.channels} channel, "
        f"{audio_format.sample_width_bytes * 8}-bit PCM.",
        err=True,
    )
    raise typer.Exit(1)


def load_model(config: AppConfig, *, quiet: bool = True) -> Any:
    try:
        return load_vosk_model(config, quiet=quiet)
    except (FileNotFoundError, RuntimeError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc


def make_recognizer(
    model: Any,
    sample_rate: int,
    *,
    grammar: Sequence[str] | None = None,
    words: bool = False,
) -> Any:
    try:
        from vosk import KaldiRecognizer
    except ImportError as exc:
        typer.echo(f"Vosk package import failed: {exc}", err=True)
        raise typer.Exit(1) from exc

    if grammar is None:
        recognizer = KaldiRecognizer(model, sample_rate)
    else:
        recognizer = KaldiRecognizer(model, sample_rate, json.dumps(list(grammar)))
    recognizer.SetWords(words)
    recognizer.SetPartialWords(words)
    return recognizer


def create_recognizer(
    config: AppConfig,
    sample_rate: int,
    words: bool,
    *,
    grammar: Sequence[str] | None = None,
) -> Any:
    model = load_model(config)
    return make_recognizer(model, sample_rate, grammar=grammar, words=words)


def decode_result(raw_json: str) -> dict[str, Any]:
    value = json.loads(raw_json)
    if not isinstance(value, dict):
        raise ValueError(  # noqa: TRY004 -- validates an external JSON schema
            f"Expected Vosk result object, got {type(value).__name__}"
        )
    return value


def print_result(result_type: str, result: dict[str, Any], json_output: bool) -> None:
    if json_output:
        typer.echo(json.dumps({"type": result_type, **result}, ensure_ascii=False))
        return

    text = result.get("text") or result.get("partial")
    if text:
        typer.echo(f"[{result_type}] {text}")
