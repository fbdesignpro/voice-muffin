# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Exact spoken letters shared by spelling, key chords, and future grid labels."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from types import MappingProxyType

from voice_muffin.spoken_normalization import normalize_utterance

# Keep the existing model-supported NATO spellings, notably "juliet" and "x ray".
SPOKEN_LETTER_ALIASES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "a": ("a", "alpha"),
        "b": ("b", "bravo"),
        # General ASR commonly renders the spoken letter C as the word "see".
        "c": ("c", "charlie", "see"),
        "d": ("d", "delta"),
        "e": ("e", "echo"),
        "f": ("f", "foxtrot"),
        "g": ("g", "golf"),
        "h": ("h", "hotel"),
        "i": ("i", "india"),
        "j": ("j", "juliet"),
        "k": ("k", "kilo"),
        "l": ("l", "lima"),
        "m": ("m", "mike"),
        "n": ("n", "november"),
        "o": ("o", "oscar"),
        "p": ("p", "papa"),
        "q": ("q", "quebec"),
        "r": ("r", "romeo"),
        "s": ("s", "sierra"),
        "t": ("t", "tango"),
        "u": ("u", "uniform"),
        "v": ("v", "victor"),
        "w": ("w", "whiskey"),
        "x": ("x", "x ray"),
        "y": ("y", "yankee"),
        "z": ("z", "zulu"),
    }
)

_LETTER_PATTERNS = {
    normalize_utterance(phrase): letter
    for letter, aliases in SPOKEN_LETTER_ALIASES.items()
    for phrase in aliases
}
_MAX_LETTER_TOKENS = max(len(pattern) for pattern in _LETTER_PATTERNS)


def parse_spoken_letter(tokens: Sequence[str] | str) -> tuple[str, int] | None:
    """Return one leading lowercase letter and its consumed normalized token count."""
    normalized = normalize_utterance(tokens)
    # Longest matching makes "x ray" one letter instead of leaving "ray" behind.
    for size in range(min(len(normalized), _MAX_LETTER_TOKENS), 0, -1):
        letter = _LETTER_PATTERNS.get(normalized[:size])
        if letter is not None:
            return letter, size
    return None


def spoken_letter_vocabulary(
    allowed_letters: Collection[str] | None = None,
) -> tuple[str, ...]:
    """Return recognition words for all letters or a subset of lowercase letters."""
    return tuple(
        sorted(
            {
                token
                for pattern, letter in _LETTER_PATTERNS.items()
                if allowed_letters is None or letter in allowed_letters
                for token in pattern
            }
        )
    )


__all__ = [
    "SPOKEN_LETTER_ALIASES",
    "parse_spoken_letter",
    "spoken_letter_vocabulary",
]
