# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import unicodedata
from collections.abc import Iterable

CARET_ESTIMATOR_ID = "unicode_crlf_v1"


def estimated_caret_boundaries(text: str) -> tuple[int, ...]:
    """Return deterministic raw boundaries for the M14C caret-stop estimator."""

    boundaries = [0]
    index = 0
    while index < len(text):
        if text.startswith("\r\n", index):
            index += 2
        else:
            index = _consume_joined_unit(text, index)
        boundaries.append(index)
    return tuple(boundaries)


def estimated_caret_positions(
    text: str,
    raw_offsets: Iterable[int],
) -> tuple[int, ...] | None:
    """Map raw offsets to estimator positions, rejecting split-unit boundaries."""

    offsets = tuple(raw_offsets)
    if any(offset < 0 or offset > len(text) for offset in offsets):
        return None
    positions = {
        boundary: position
        for position, boundary in enumerate(estimated_caret_boundaries(text))
    }
    if any(offset not in positions for offset in offsets):
        return None
    return tuple(positions[offset] for offset in offsets)


def estimated_caret_units(text: str) -> int:
    return len(estimated_caret_boundaries(text)) - 1


def _consume_joined_unit(text: str, start: int) -> int:
    index = start + 1
    index = _consume_extensions(text, index)
    while index < len(text) and text[index] == "\u200d" and index + 1 < len(text):
        index += 2
        index = _consume_extensions(text, index)
    return index


def _consume_extensions(text: str, start: int) -> int:
    index = start
    while index < len(text) and _is_extension(text[index]):
        index += 1
    return index


def _is_extension(character: str) -> bool:
    codepoint = ord(character)
    return (
        unicodedata.combining(character) != 0
        or unicodedata.category(character).startswith("M")
        or 0xFE00 <= codepoint <= 0xFE0F
        or 0xE0100 <= codepoint <= 0xE01EF
    )


__all__ = [
    "CARET_ESTIMATOR_ID",
    "estimated_caret_boundaries",
    "estimated_caret_positions",
    "estimated_caret_units",
]
