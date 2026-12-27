# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The reviewed keyboard, wheel, and clipboard commands for sticky overlays."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from typing import Literal

from voice_muffin.commands.model import CommandSpec, KeyStep, MouseWheelStep
from voice_muffin.number_parsing import NumberCatalog
from voice_muffin.recognition.grammar import grammar_words_for_specs

StickyOverlayRoute = Literal["grid_sticky", "show_sticky"]

_ARROWS = frozenset(f"core.navigation.{key}" for key in ("up", "down", "left", "right"))
_NAVIGATION_IDS = _ARROWS | {
    "core.navigation.switch", "core.navigation.swap", "core.navigation.reswap",
    "core.navigation.home", "core.navigation.end",
    "core.navigation.page_up", "core.navigation.page_down",
    "core.navigation.wheel_up", "core.navigation.wheel_down",
    "core.navigation.wheel_up_full", "core.navigation.wheel_down_full",
    "core.navigation.scroll_up", "core.navigation.scroll_down",
    "core.navigation.scroll_up_full", "core.navigation.scroll_down_full",
    "core.editing.tab", "core.editing.shift_tab", "core.editing.copy", "core.editing.paste",
}


def is_overlay_navigation_id(spec_id: str) -> bool:
    """Whether a command is one of the reviewed sticky-overlay navigation commands."""

    return spec_id in _NAVIGATION_IDS


def overlay_navigation_specs(
    specs: Iterable[CommandSpec], route: StickyOverlayRoute,
) -> tuple[CommandSpec, ...]:
    """Limit the modal resolver to the authored, closed navigation actions."""
    selected: list[CommandSpec] = []
    for spec in specs:
        if (
            spec.id not in _NAVIGATION_IDS
            or spec.listens_when not in {"awake", "always"}
            or any(slot.type != "integer" for slot in spec.slots.values())
            or len(spec.steps) != 1
            or not isinstance(spec.steps[0], (KeyStep, MouseWheelStep))
        ):
            continue
        if spec.id in _ARROWS:
            # Bare directions are Grid refinement; change only the modal view.
            patterns = tuple(f"press {phrase}" for phrase in spec.spoken_patterns)
            right_alias = spec.id == "core.navigation.right" and "right [<n>]" in spec.spoken_patterns
            if right_alias:
                # The bounded decoders can emit "write" for "right".
                patterns = (*patterns, "press write [<n>]")
            if route == "show_sticky":
                patterns = (*spec.spoken_patterns, *patterns)
                if right_alias:
                    patterns = (*patterns, "write [<n>]")
            spec = replace(spec, spoken_patterns=patterns)
        selected.append(spec)
    return tuple(selected)


def overlay_navigation_grammar(
    base: Iterable[str], specs: Iterable[CommandSpec], route: StickyOverlayRoute,
    catalog: NumberCatalog,
) -> tuple[str, ...]:
    words = grammar_words_for_specs(
        overlay_navigation_specs(specs, route), directive_specs=(), number_catalog=catalog,
    )
    return tuple(sorted(set(base).union(words)))
