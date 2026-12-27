# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Complete-phrase grammar and decisions for the correction chooser."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, TypeAlias

from voice_muffin.commands.model import CommandSpec
from voice_muffin.commands.numbers import spoken_integer_vocabulary
from voice_muffin.number_parsing import NumberCatalog, load_default_number_catalog
from voice_muffin.recognition.model import canonicalize_recognition_text
from voice_muffin.recognition.overlay_controls import microphone_control_phrases
from voice_muffin.recognition.show_numbers import resolve_complete_spoken_integer

CorrectionDisposition: TypeAlias = Literal[
    "choice", "cancel", "mic_control", "unknown", "unavailable", "stale"
]
CORRECTION_PREFIXES = frozenset({"choose", "pick", "number"})
# "escape" mirrors the global Escape command, which the modal lane would otherwise swallow.
CORRECTION_CANCEL_PHRASES = frozenset({"cancel", "escape"})


@dataclass(frozen=True)
class CorrectionNumberResolution:
    disposition: CorrectionDisposition
    label: str | None = None
    choice_index: int | None = None
    control_phrase: str | None = None


def build_correction_number_grammar(
    specs: Iterable[CommandSpec], *, maximum: int,
    catalog: NumberCatalog | None = None,
) -> tuple[str, ...]:
    """Bias one modal lane toward labels, cancellation, and mic controls."""
    if type(maximum) is not int or maximum <= 0:
        raise ValueError("correction maximum label must be positive")
    selected = catalog or load_default_number_catalog()
    number_words = spoken_integer_vocabulary(selected, minimum=1, maximum=maximum)
    controls = microphone_control_phrases(specs)
    return tuple(dict.fromkeys((
        *(word for word in number_words if word not in selected.year_zero_words),
        *sorted(CORRECTION_PREFIXES), *sorted(CORRECTION_CANCEL_PHRASES), "[unk]",
        *(word for phrase in sorted(controls) for word in phrase.split()),
    )))


def resolve_correction_number(
    text: str | None, *, labels: tuple[str, ...],
    microphone_controls: frozenset[str] = frozenset(),
    contains_unknown: bool = False,
    route_current: bool = True,
    catalog: NumberCatalog | None = None,
) -> CorrectionNumberResolution:
    """Only a complete allowed transcript can authorize one offered label."""
    if not route_current:
        return CorrectionNumberResolution("stale")
    if text is None or contains_unknown:
        return CorrectionNumberResolution("unknown")
    normalized = canonicalize_recognition_text(text)
    tokens = tuple(normalized.split())
    if not tokens or "[unk]" in tokens:
        return CorrectionNumberResolution("unknown")
    if normalized in CORRECTION_CANCEL_PHRASES:
        return CorrectionNumberResolution("cancel")
    if normalized in microphone_controls:
        return CorrectionNumberResolution("mic_control", control_phrase=normalized)
    if tokens[0] in CORRECTION_PREFIXES:
        tokens = tokens[1:]
    if not tokens:
        return CorrectionNumberResolution("unknown")
    number = resolve_complete_spoken_integer(
        tokens, allow_homophones=True, catalog=catalog,
    )
    if number is None:
        return CorrectionNumberResolution("unknown")
    # The numbered list's labels are the decimal strings of its row numbers (C128).
    label = str(number)
    try:
        index = labels.index(label)
    except ValueError:
        return CorrectionNumberResolution("unavailable", label=label)
    return CorrectionNumberResolution("choice", label=label, choice_index=index)
