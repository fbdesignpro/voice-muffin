# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The small control vocabulary shared by modal recognition and execution.

Every phrase comes from the effective command specs, so renaming or disabling
a Grid, Show or microphone command in the Commands window changes what the
modal lanes admit too, never just ordinary recognition.
"""

from __future__ import annotations

from collections.abc import Iterable

from voice_muffin.commands.model import (
    CommandSpec,
    SetGridModeStep,
    SetMicStateStep,
    SetShowModeStep,
)
from voice_muffin.commands.pattern import PatternValidationError, literal_phrases


def _closed_phrases(spec: CommandSpec) -> tuple[str, ...]:
    phrases: list[str] = []
    for pattern in spec.spoken_patterns:
        try:
            phrases.extend(literal_phrases(pattern, spec.slots))
        except PatternValidationError:
            continue
    return tuple(phrases)


def _is_modal_control(spec: CommandSpec, kinds: tuple[type, ...]) -> bool:
    # A control applies everywhere, alone: a condition or a variant would make
    # the modal lane run it where ordinary recognition would not.
    return (
        len(spec.steps) == 1
        and isinstance(spec.steps[0], kinds)
        and not spec.conditions
        and spec.variant_group is None
    )


def mode_control_phrases(specs: Iterable[CommandSpec]) -> frozenset[str]:
    """Grid and Show mode phrases, which keep working inside those modes."""

    return frozenset(
        phrase for spec in specs
        if _is_modal_control(spec, (SetGridModeStep, SetShowModeStep))
        for phrase in _closed_phrases(spec)
    )


def show_off_phrases(specs: Iterable[CommandSpec]) -> frozenset[str]:
    """The phrases that turn Show off from inside Show."""

    return frozenset(
        phrase for spec in specs
        if _is_modal_control(spec, (SetShowModeStep,))
        and isinstance(spec.steps[0], SetShowModeStep)
        and spec.steps[0].mode == "off"
        for phrase in _closed_phrases(spec)
    )


def microphone_control_phrases(specs: Iterable[CommandSpec]) -> frozenset[str]:
    """Authored microphone phrases without admitting overlay controls."""

    return frozenset(
        phrase for spec in specs
        if _is_modal_control(spec, (SetMicStateStep,))
        for phrase in _closed_phrases(spec)
    )


def overlay_control_phrases(specs: Iterable[CommandSpec]) -> frozenset[str]:
    """Keep exact overlay and microphone controls available without general dictation."""

    selected = tuple(specs)
    return mode_control_phrases(selected) | microphone_control_phrases(selected)


def overlay_grammar_words(
    grammar: Iterable[str], specs: Iterable[CommandSpec],
) -> tuple[str, ...]:
    """Add only modal controls, never the ordinary command or dictation vocabulary."""
    return tuple(sorted(set(grammar) | {
        word for phrase in overlay_control_phrases(specs) for word in phrase.split()
    }))
