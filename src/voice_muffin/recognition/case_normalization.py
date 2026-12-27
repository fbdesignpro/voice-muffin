# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from voice_muffin.recognition.casing import CasingLexicon
from voice_muffin.recognition.model import (
    RecognitionCasingRepair,
    RecognitionPositionalCaseCandidate,
    is_canonical_recognition_text,
)


def analyze_positional_case(
    text: str,
    lexicon: CasingLexicon,
) -> tuple[
    str,
    tuple[RecognitionCasingRepair, ...],
    RecognitionPositionalCaseCandidate | None,
]:
    """Separate intrinsic first-token casing from a positional case candidate."""

    if not isinstance(lexicon, CasingLexicon):
        raise TypeError("positional case normalization requires a casing lexicon")
    if text == "":
        return "", (), None
    if not is_canonical_recognition_text(text):
        raise ValueError("positional case normalization requires canonical text")

    first, separator, remainder = text.partition(" ")
    display = lexicon.display_form(first)
    if display is not None:
        if display == first:
            return text, (), None
        published = display + (separator + remainder if separator else "")
        return published, (RecognitionCasingRepair(0, first, display),), None

    first_cased = next(
        (
            index
            for index, character in enumerate(first)
            if character.lower() != character.upper()
        ),
        None,
    )
    if first_cased is None or not first[first_cased].isupper():
        return text, (), None
    # A later capital carries intrinsic acronym or mixed-case evidence; only
    # an ordinary Title Case shape is ambiguous with Whisper's segment start.
    if any(
        character.isupper()
        for character in first[first_cased + 1 :]
        if character.lower() != character.upper()
    ):
        return text, (), None
    continuation = (
        first[:first_cased]
        + first[first_cased].lower()
        + first[first_cased + 1 :]
    )
    # Some Unicode lowercase mappings expand; those cannot retain plan offsets.
    if len(continuation) != len(first):
        return text, (), None
    return (
        text,
        (),
        RecognitionPositionalCaseCandidate(0, first, continuation),
    )


__all__ = ["analyze_positional_case"]
