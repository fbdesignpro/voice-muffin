# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Grid-symbol labels for the correction chooser's column view (M132D).

One utterance names any number of labels, each a single Grid symbol, and may
end in "done". It is accepted whole or not at all (C96-C98).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, TypeAlias

from voice_muffin.commands.model import CommandSpec
from voice_muffin.commands.numbers import render_int_tokens
from voice_muffin.core.grid import GRID_DIGITS, GRID_LETTERS
from voice_muffin.number_parsing import NumberCatalog, load_default_number_catalog
from voice_muffin.recognition.correction_numbers import (
    CORRECTION_CANCEL_PHRASES,
    CORRECTION_PREFIXES,
)
from voice_muffin.recognition.grid import GRID_DIGIT_REPAIRS, GRID_LETTER_NAMES
from voice_muffin.recognition.model import canonicalize_recognition_text
from voice_muffin.recognition.overlay_controls import microphone_control_phrases
from voice_muffin.spoken_letters import parse_spoken_letter

CorrectionUtteranceDisposition: TypeAlias = Literal[
    "picks", "done", "cancel", "mic_control", "unknown", "unavailable", "stale"
]
CORRECTION_DONE_WORD = "done"


@dataclass(frozen=True)
class CorrectionUtterance:
    disposition: CorrectionUtteranceDisposition
    labels: tuple[str, ...] = ()  # in spoken order
    done: bool = False
    control_phrase: str | None = None
    # Why an utterance was refused: unknown_word, unassigned_label or words_after_done.
    reason: str = ""


def _digit_words(catalog: NumberCatalog) -> dict[str, str]:
    """Each Grid digit's spoken word ("one" -> "1"); compound numbers are never labels."""
    words: dict[str, str] = {}
    for digit in GRID_DIGITS:
        tokens = render_int_tokens(int(digit), catalog=catalog)
        if len(tokens) == 1:
            words[tokens[0]] = digit
    return words


def build_correction_label_grammar(
    specs: Iterable[CommandSpec], *, catalog: NumberCatalog | None = None,
) -> tuple[str, ...]:
    """Bias the modal lane toward Grid symbols, "done", cancellation and mic controls.

    Only the canonical symbol words: the repair spellings mostly sound like
    their symbol and add nothing, and the others add confusions, such as "on"
    (read as 1) beside "done" (C101). A control phrase may still bring one in
    ("to" in "go to sleep").
    """
    selected = catalog or load_default_number_catalog()
    controls = microphone_control_phrases(specs)
    return tuple(dict.fromkeys((
        *(letter.lower() for letter in GRID_LETTERS),
        *_digit_words(selected),
        CORRECTION_DONE_WORD,
        *sorted(CORRECTION_PREFIXES), *sorted(CORRECTION_CANCEL_PHRASES), "[unk]",
        *(word for phrase in sorted(controls) for word in phrase.split()),
    )))


def _symbol(token: str, digits: dict[str, str]) -> str | None:
    """One token as one Grid symbol, read as Grid reads its labels, or None."""
    digit = digits.get(GRID_DIGIT_REPAIRS.get(token, token))
    if digit is not None:
        return digit
    if len(token) == 1 and token in GRID_DIGITS:
        return token
    letter = GRID_LETTER_NAMES.get(token)
    if letter is None and len(token) == 1:
        # As Grid: only a one-character token is a letter, so "charlie" is not.
        parsed = parse_spoken_letter((token,))
        letter = None if parsed is None else parsed[0].upper()
    return letter if letter is not None and letter in GRID_LETTERS else None


def resolve_correction_utterance(
    text: str | None, *, labels: tuple[str, ...],
    microphone_controls: frozenset[str] = frozenset(),
    contains_unknown: bool = False,
    route_current: bool = True,
    catalog: NumberCatalog | None = None,
) -> CorrectionUtterance:
    """Labels in spoken order and an optional final "done"; anything else refuses the whole utterance.

    Availability is membership in `labels`, never visibility: a label scrolled
    out of view is still accepted (C98, C108).
    """
    if not route_current:
        return CorrectionUtterance("stale")
    if text is None or contains_unknown:
        return CorrectionUtterance("unknown", reason="unknown_word")
    normalized = canonicalize_recognition_text(text)
    tokens = normalized.split()
    if not tokens or "[unk]" in tokens:
        return CorrectionUtterance("unknown", reason="unknown_word")
    if normalized in CORRECTION_CANCEL_PHRASES:
        return CorrectionUtterance("cancel")
    if normalized in microphone_controls:
        return CorrectionUtterance("mic_control", control_phrase=normalized)
    if tokens[0] in CORRECTION_PREFIXES:
        tokens = tokens[1:]
    if not tokens:
        return CorrectionUtterance("unknown", reason="unknown_word")
    digits = _digit_words(catalog or load_default_number_catalog())
    symbols: list[str] = []
    done = False
    for token in tokens:
        if done:
            return CorrectionUtterance("unknown", reason="words_after_done")
        if token == CORRECTION_DONE_WORD:
            done = True
            continue
        symbol = _symbol(token, digits)
        if symbol is None:
            return CorrectionUtterance("unknown", reason="unknown_word")
        symbols.append(symbol)
    if any(symbol not in labels for symbol in symbols):
        return CorrectionUtterance("unavailable", tuple(symbols), done, reason="unassigned_label")
    if not symbols:
        return CorrectionUtterance("done", done=True)
    return CorrectionUtterance("picks", tuple(symbols), done)
