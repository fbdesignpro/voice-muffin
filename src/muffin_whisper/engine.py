# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import importlib
from collections.abc import Collection, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any


def local_model(module: Any, path: Path, device: str, compute: str, threads: int,
                index: int | None = None) -> Any:
    constructor = getattr(module, "WhisperModel", None)
    if not callable(constructor):
        raise TypeError("faster_whisper does not expose WhisperModel")
    if not path.is_dir():
        raise FileNotFoundError(path)
    return constructor(str(path), device=device, compute_type=compute, cpu_threads=threads,
                       local_files_only=True, **({} if index is None else {"device_index": index}))


WHISPER_QUALITY_INITIAL_PROMPT = (
    "This is clear English dictation with punctuation spoken as words and "
    "numbers written naturally"
)


QUALITY_BANNED_CHARACTERS = frozenset(
    {
        ",",
        ".",
        "?",
        "!",
        ";",
        ":",
        "…",
        "—",
        "–",
        "-",
        "(",
        ")",
        "[",
        "]",
        "{",
        "}",
        '"',
        "“",
        "”",
        "‘",
        "’",
        "«",
        "»",
        "/",
        "\\",
        "*",
        "#",
        "%",
        "$",
        "&",
        "+",
        "=",
        "_",
        "~",
        "@",
        "^",
        "|",
        "<",
        ">",
    }
)
def build_suppress_token_ids(
    id_to_text: Mapping[int, str],
    first_control_token_id: int,
    banned_characters: Collection[str],
) -> tuple[int, ...]:
    """Return ordinary-text token ids whose decoded text contains a banned character."""

    if (
        isinstance(first_control_token_id, bool)
        or not isinstance(first_control_token_id, int)
        or first_control_token_id < 0
    ):
        raise ValueError("first_control_token_id must be a non-negative integer")
    banned = _validated_banned_characters(banned_characters)
    vocabulary: list[tuple[int, str]] = []
    for token_id, text in id_to_text.items():
        if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
            raise ValueError("token ids must be non-negative integers")
        if not isinstance(text, str):
            raise TypeError("decoded token text must be a string")
        vocabulary.append((token_id, text))
    return _build_suppress_token_ids_cached(
        tuple(sorted(vocabulary)),
        first_control_token_id,
        tuple(sorted(banned)),
    )


@lru_cache(maxsize=16)
def _build_suppress_token_ids_cached(
    vocabulary: tuple[tuple[int, str], ...],
    first_control_token_id: int,
    banned_characters: tuple[str, ...],
) -> tuple[int, ...]:
    banned = frozenset(banned_characters)
    # Control ids contain punctuation in spellings such as <|endoftext|>, but
    # suppressing them can prevent decode termination and must never happen.
    return tuple(
        token_id
        for token_id, text in vocabulary
        if token_id < first_control_token_id and any(char in banned for char in text)
    )


def tokenizer_id_to_text(tokenizer: Any) -> tuple[dict[int, str], int]:
    """Decode a Hugging Face tokenizer vocabulary for the pure suppression scan."""

    get_vocab = getattr(tokenizer, "get_vocab", None)
    token_to_id = getattr(tokenizer, "token_to_id", None)
    decode = getattr(tokenizer, "decode", None)
    if not callable(get_vocab) or not callable(token_to_id) or not callable(decode):
        raise TypeError("Whisper tokenizer lacks get_vocab, token_to_id, or decode")

    first_control_token_id = token_to_id("<|endoftext|>")
    if isinstance(first_control_token_id, bool) or not isinstance(first_control_token_id, int):
        raise TypeError("Whisper tokenizer does not define an integer <|endoftext|> id")

    raw_vocabulary = get_vocab()
    if not isinstance(raw_vocabulary, dict):
        raise TypeError("Whisper tokenizer get_vocab() did not return a dictionary")
    decoded: dict[int, str] = {}
    for token, token_id in raw_vocabulary.items():
        if not isinstance(token, str) or not isinstance(token_id, int) or isinstance(token_id, bool):
            raise TypeError("Whisper tokenizer vocabulary has an invalid entry")
        if token_id in decoded:
            continue
        try:
            text = decode([token_id], skip_special_tokens=False)
        except TypeError:
            text = decode([token_id])
        if not isinstance(text, str):
            raise TypeError("Whisper tokenizer decode() did not return text")
        decoded[token_id] = text
    return decoded, first_control_token_id


def production_decode_options(
    *,
    beam_size: int,
    suppress_token_ids: Collection[int] = (),
    hotwords: str | None = None,
    initial_prompt: str | None = None,
) -> dict[str, Any]:
    """Assemble the decode options shared by benchmarks and production providers."""

    if beam_size <= 0:
        raise ValueError("beam_size must be positive")
    token_ids: set[int] = set()
    for token_id in suppress_token_ids:
        if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
            raise ValueError("suppress token ids must be non-negative integers")
        token_ids.add(token_id)
    options: dict[str, Any] = {
        "language": "en",
        "task": "transcribe",
        "condition_on_previous_text": False,
        "without_timestamps": True,
        "vad_filter": False,
        "beam_size": beam_size,
        # -1 asks faster-whisper to retain its default non-speech suppression.
        "suppress_tokens": [-1, *sorted(token_ids)],
    }
    if hotwords is not None:
        options["hotwords"] = hotwords
    if initial_prompt is not None:
        options["initial_prompt"] = initial_prompt
    return options


def _validated_banned_characters(characters: Collection[str]) -> frozenset[str]:
    values = frozenset(characters)
    if any(not isinstance(char, str) or len(char) != 1 for char in values):
        raise ValueError("banned characters must contain one-character strings")
    return values


def suppression(model: object) -> tuple[int, ...]:
    """Scan one loaded model tokenizer for every punctuation-bearing text token."""

    tokenizer = getattr(model, "hf_tokenizer", None)
    if tokenizer is None:
        raise RuntimeError("loaded Whisper model does not expose its local tokenizer")
    id_to_text, first_control_token_id = tokenizer_id_to_text(tokenizer)
    return build_suppress_token_ids(
        id_to_text,
        first_control_token_id,
        QUALITY_BANNED_CHARACTERS,
    )


def transcribe_text(
    model: object,
    waveform: object,
    decode_options: dict[str, Any],
) -> str:
    transcribe = getattr(model, "transcribe", None)
    if not callable(transcribe):
        raise TypeError("Whisper quality model does not expose transcribe")
    segments, _info = transcribe(waveform, **decode_options)
    parts: list[str] = []
    for segment in segments:
        text = getattr(segment, "text", None)
        if not isinstance(text, str):
            raise TypeError("faster-whisper returned a segment without text")
        parts.append(text)
    return "".join(parts)


def waveform(pcm: bytes) -> object:
    """Convert exact mono s16le bytes to the waveform faster-whisper expects."""

    if len(pcm) % 2:
        raise ValueError("Whisper quality PCM length must be divisible by two")
    numpy = importlib.import_module("numpy")
    samples = numpy.frombuffer(pcm, dtype="<i2").astype(numpy.float32)
    return samples / 32768.0
