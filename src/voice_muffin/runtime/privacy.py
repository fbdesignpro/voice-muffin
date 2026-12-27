# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import dataclass

from voice_muffin.context.model import ContextSnapshot
from voice_muffin.core.config import SensitiveDebugPolicy


@dataclass(frozen=True)
class TranscriptMetadata:
    """Non-reversible transcript evidence safe for ordinary diagnostics."""

    length: int
    character_classes: tuple[str, ...]


def transcript_metadata(text: str | None) -> TranscriptMetadata:
    if text is None:
        return TranscriptMetadata(0, ())
    if not isinstance(text, str):
        raise TypeError("transcript metadata input must be a string or None")
    classes: list[str] = []
    if any(value.isalpha() for value in text):
        classes.append("letters")
    if any(value.isdigit() for value in text):
        classes.append("digits")
    if any(value.isspace() for value in text):
        classes.append("whitespace")
    if any(not value.isalnum() and not value.isspace() for value in text):
        classes.append("punctuation_or_symbol")
    return TranscriptMetadata(len(text), tuple(classes))


def transcript_for_debug(
    text: str | None,
    policy: SensitiveDebugPolicy,
    snapshot: ContextSnapshot | None,
) -> str | None:
    """Retain local diagnostic text unless the user explicitly disables it.

    Observe-only: password focus no longer suppresses text
    (see AGENTS.md core design decision).
    """

    if text is None:
        return None
    if not policy.allow_sensitive_transcript_text:
        return ""
    # Missing application context does not erase text already supplied by a
    # recognizer or executor. It is independent evidence, especially on failures.
    return text


def stable_exception_code(exc: BaseException) -> str:
    """Map an exception to a bounded non-message diagnostic code."""

    return type(exc).__name__


__all__ = [
    "TranscriptMetadata",
    "stable_exception_code",
    "transcript_for_debug",
    "transcript_metadata",
]
