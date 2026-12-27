# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import importlib
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from muffin_whisper.engine import (
    QUALITY_BANNED_CHARACTERS,
    _validated_banned_characters,
    build_suppress_token_ids,
    production_decode_options,
    tokenizer_id_to_text,
)
from voice_muffin.core.quality_models import whisper_model_missing_components

COMMAND_BANNED_CHARACTERS = QUALITY_BANNED_CHARACTERS | frozenset("0123456789")

_FETCH_COMMAND = (
    r".\.venv\Scripts\python.exe -m "
    "voice_muffin.devtools.fetch_whisper_model"
)


@dataclass(frozen=True, slots=True)
class BannedCharacterGuardResult:
    text: str
    removed_characters: tuple[str, ...]

    @property
    def changed(self) -> bool:
        return bool(self.removed_characters)


def guard_banned_characters(
    text: str,
    banned_characters: Collection[str],
) -> BannedCharacterGuardResult:
    """Strip banned characters while retaining their exact occurrence order."""

    banned = _validated_banned_characters(banned_characters)
    removed = tuple(char for char in text if char in banned)
    if not removed:
        return BannedCharacterGuardResult(text, ())
    return BannedCharacterGuardResult(
        "".join(char for char in text if char not in banned),
        removed,
    )


def preflight_whisper_model(model_dir: str | Path) -> Path:
    """Verify the local files that prevent faster-whisper network fallbacks."""

    path = Path(model_dir).expanduser().resolve()
    missing = whisper_model_missing_components(path)
    if missing:
        detail = ", ".join(missing)
        raise FileNotFoundError(
            f"Whisper model directory is missing or incomplete ({path}; missing: {detail}). "
            f"Fetch a complete local model with `{_FETCH_COMMAND} <name>`."
        )
    return path


def load_faster_whisper() -> Any:
    """Import the optional provider only when a Whisper-specific path is used."""

    try:
        return importlib.import_module("faster_whisper")
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed; install the 'whisper' extra with "
            "`python -m pip install -e .[whisper]`"
        ) from exc


__all__ = [
    "COMMAND_BANNED_CHARACTERS",
    "QUALITY_BANNED_CHARACTERS",
    "BannedCharacterGuardResult",
    "build_suppress_token_ids",
    "guard_banned_characters",
    "load_faster_whisper",
    "preflight_whisper_model",
    "production_decode_options",
    "tokenizer_id_to_text",
    "whisper_model_missing_components",
]
