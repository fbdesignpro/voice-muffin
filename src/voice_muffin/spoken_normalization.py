# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from collections.abc import Sequence


def normalize_utterance(text: str | Sequence[str]) -> tuple[str, ...]:
    """Canonical token normalization shared by commands and directives."""

    parts: Sequence[str]
    if isinstance(text, str):
        parts = text.split()
    else:
        parts = text
    return tuple(part.casefold() for part in parts if part)


__all__ = ["normalize_utterance"]
