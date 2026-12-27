# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Closed, whole-utterance mouse-grid parsing and recognition arbitration."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import cache
from itertools import pairwise, product
from typing import Literal, cast

from voice_muffin.commands.model import ModifierName, MouseButton
from voice_muffin.commands.numbers import render_int_tokens
from voice_muffin.core.grid import (
    GRID_DIGITS,
    GRID_DIRECTIONS,
    GRID_LETTERS,
    GridDirection,
    grid_label_index,
)
from voice_muffin.number_parsing import NumberCatalog, load_default_number_catalog
from voice_muffin.recognition.overlay_actions import (
    OVERLAY_ACTION_VOCABULARY,
    PointerAction,
    parse_pointer_prefix,
    parse_standalone_pointer_action,
)
from voice_muffin.spoken_letters import parse_spoken_letter

# These are normal letter names/ASR spellings, not an alternate phonetic alphabet.
GRID_LETTER_NAMES = {
    # "aitch"/"aych" are the ordinary written spellings ASR emits for H.
    "see": "C", "eff": "F", "aitch": "H", "aych": "H", "jay": "J", "kay": "K",
    "ell": "L", "el": "L", "tee": "T", "tea": "T", "you": "U",
    "ewe": "U", "ex": "X", "why": "Y",
}
# Grid excludes zero, so this label-specific repair subset intentionally omits "o".
# It also omits "ate"/"eight" because 8 is not in the alphabet; repairing toward a
# digit the grid cannot address would only turn a miss into a wrong reading.
# Constrained ASR can emit "on" when the speaker says "one".
GRID_DIGIT_REPAIRS = {
    "won": "one", "on": "one", "to": "two", "too": "two", "tree": "three",
    "for": "four", "fore": "four",
}


@dataclass(frozen=True)
class GridAction:
    label: str
    kind: Literal["click", "move"] = "click"
    button: MouseButton = "left"
    click_count: int = 1
    modifiers: tuple[ModifierName, ...] = ()

    def __post_init__(self) -> None:
        if grid_label_index(self.label) is None:
            raise ValueError("grid actions require a complete three-symbol label")
        # The pointer rules live with the shared overlay parser so Grid and Show
        # cannot drift; only the label is Grid's own concern.
        PointerAction(self.kind, self.button, self.click_count, self.modifiers)


@dataclass(frozen=True)
class GridParse:
    action: GridAction | None
    reason: str
    intended_grid: bool = False


@dataclass(frozen=True)
class GridInteraction:
    """One fully parsed modal Grid utterance, before lifetime policy is applied."""

    directions: tuple[GridDirection, ...] = ()
    action: GridAction | None = None
    pointer_action: PointerAction | None = None
    reason: str = "unknown_or_unbounded"
    intended_grid: bool = False


@dataclass(frozen=True)
class GridResolution:
    disposition: Literal["action", "pointer", "shift", "control", "dismiss", "reject"]
    reason: str
    action: GridAction | None = None
    control: str | None = None
    directions: tuple[GridDirection, ...] = ()
    pointer_action: PointerAction | None = None

    @property
    def direction(self) -> GridDirection | None:
        """Retain the single-shift convenience used by diagnostics and callers."""

        return self.directions[0] if len(self.directions) == 1 else None


def _tokens(text: str) -> tuple[str, ...]:
    normalized = unicodedata.normalize("NFKC", text).casefold().strip()
    normalized = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", normalized)
    tokens: list[str] = []
    for token in normalized.split():
        if re.fullmatch(r"[a-z0-9]+", token) and any(c.isdigit() for c in token):
            for part in re.findall(r"[a-z]+|[0-9]+", token):
                if all(c.upper() in GRID_LETTERS for c in part):
                    tokens.extend(part)
                else:
                    tokens.append(part)
        else:
            # Never reinterpret a normal word such as "box" as three letters.
            tokens.append(token)
    return tuple(tokens)


def _grid_direction(token: str) -> GridDirection | None:
    # Constrained ASR commonly writes the spoken direction "right" as "write".
    candidate = "right" if token == "write" else token
    return cast(GridDirection, candidate) if candidate in GRID_DIRECTIONS else None


def parse_grid_directions(text: str) -> tuple[GridDirection, ...]:
    """Return a complete direction-only utterance, including repeated directions."""

    tokens = _tokens(text)
    parsed = tuple(_grid_direction(token) for token in tokens)
    if not tokens or any(direction is None for direction in parsed):
        return ()
    return tuple(direction for direction in parsed if direction is not None)


def parse_grid_direction(text: str) -> GridDirection | None:
    """Return one complete direction while preserving the legacy helper surface."""

    directions = parse_grid_directions(text)
    return directions[0] if len(directions) == 1 else None


class GridCodeParser:
    def __init__(self, catalog: NumberCatalog | None = None) -> None:
        selected = catalog or load_default_number_catalog()
        self.numeric: dict[tuple[str, ...], str] = {}
        for length in (1, 2, 3):
            for chars in product(GRID_DIGITS, repeat=length):
                digits = "".join(chars)
                self.numeric[(digits,)] = digits
                for mask in range(1 << (length - 1)):
                    cuts = [0, *(i for i in range(1, length) if mask & (1 << (i - 1))), length]
                    words = tuple(
                        word
                        for start, end in pairwise(cuts)
                        for word in render_int_tokens(int(digits[start:end]), catalog=selected)
                    )
                    self.numeric[words] = digits
                    if "hundred" in words:
                        index = words.index("hundred") + 1
                        self.numeric[(*words[:index], selected.connector, *words[index:])] = digits
        self.max_numeric_tokens = max(map(len, self.numeric))

    def grammar(self) -> tuple[str, ...]:
        words = {c.lower() for c in GRID_LETTERS}
        words.update(word for phrase in self.numeric for word in phrase if not word.isdigit())
        words.update(OVERLAY_ACTION_VOCABULARY | {"grid", "show", "on", "off", "[unk]"})
        words.update(GRID_DIRECTIONS)
        return tuple(sorted(words))

    def parse(self, text: str, *, allow_repairs: bool = True) -> GridParse:
        """Resolve all complete parses; accept only one semantic three-symbol action."""
        tokens = _tokens(text)
        if not tokens or len(tokens) > 24 or "[unk]" in tokens:
            return GridParse(None, "unknown_or_unbounded")
        prefix = parse_pointer_prefix(tokens)
        if prefix.action is None:
            assert prefix.reason is not None
            return GridParse(None, prefix.reason, True)
        pointer = prefix.action
        explicit = prefix.explicit
        body = prefix.body
        repaired = tuple(GRID_DIGIT_REPAIRS.get(t, t) if allow_repairs else t for t in body)
        matches: set[str] = set()
        longest_prefix = 0

        @cache
        def visit(position: int, label: str) -> None:
            nonlocal longest_prefix
            longest_prefix = max(longest_prefix, len(label))
            if len(label) > 3:
                return
            if position == len(body):
                if len(label) == 3 and grid_label_index(label) is not None:
                    matches.add(label)
                return
            token = body[position]
            letter = None
            if len(token) == 1:
                parsed = parse_spoken_letter((token,))
                letter = None if parsed is None else parsed[0].upper()
            if allow_repairs:
                letter = GRID_LETTER_NAMES.get(token, letter)
            if letter is not None and letter in GRID_LETTERS:
                visit(position + 1, label + letter)
            for end in range(position + 1, min(len(body), position + self.max_numeric_tokens) + 1):
                digits = self.numeric.get(repaired[position:end])
                if digits is not None:
                    visit(end, label + digits)

        visit(0, "")
        if len(matches) != 1:
            # A prose continuation after a short homophone ("for example") is
            # dictation, but a complete address followed by extra words is rejected.
            vocabulary = set(self.grammar()) | GRID_LETTER_NAMES.keys() | GRID_DIGIT_REPAIRS.keys()
            # Adding shift words to ASR must not turn unrelated sticky commands
            # such as 'up two' into malformed cell addresses.
            vocabulary.difference_update(set(GRID_DIRECTIONS) - OVERLAY_ACTION_VOCABULARY)
            code_like = bool(body) and all(
                token in vocabulary or token.isdigit() or len(token) == 1 for token in body
            )
            return GridParse(None, "ambiguous_code" if matches else "invalid_code",
                             explicit or code_like or longest_prefix >= 3)
        return GridParse(
            GridAction(matches.pop(), pointer.kind, pointer.button, pointer.click_count, pointer.modifiers),
            "complete_code", True,
        )

    def parse_interaction(
        self,
        text: str,
        *,
        allow_repairs: bool = True,
    ) -> GridInteraction:
        """Parse ordered shifts followed by an optional target or current-pointer click."""

        tokens = _tokens(text)
        if not tokens or len(tokens) > 24 or "[unk]" in tokens:
            return GridInteraction(reason="unknown_or_unbounded")

        directions: list[GridDirection] = []
        offset = 0
        while offset < len(tokens):
            direction = _grid_direction(tokens[offset])
            if direction is None:
                break
            # "right click" and "left click" explicitly select a button; without
            # "click", the same words are shifts before the optional target.
            if (
                direction in {"left", "right"}
                and tuple(tokens[offset + 1:offset + 2]) == ("click",)
            ):
                break
            directions.append(direction)
            offset += 1

        body = tokens[offset:]
        if not body:
            if directions:
                return GridInteraction(
                    tuple(directions),
                    reason="complete_directions",
                    intended_grid=True,
                )
            return GridInteraction(reason="unknown_or_unbounded")

        pointer_action = parse_standalone_pointer_action(body)
        if pointer_action is not None:
            return GridInteraction(
                tuple(directions),
                pointer_action=pointer_action,
                reason="complete_pointer_action",
                intended_grid=True,
            )

        parsed = self.parse(" ".join(body), allow_repairs=allow_repairs)
        if parsed.action is not None:
            return GridInteraction(
                tuple(directions),
                action=parsed.action,
                reason="complete_code",
                intended_grid=True,
            )
        return GridInteraction(
            tuple(directions),
            reason=parsed.reason,
            intended_grid=bool(directions) or parsed.intended_grid,
        )


def resolve_grid_utterance(
    parser: GridCodeParser,
    *,
    sticky: bool,
    constrained_text: str | None,
    general_text: str | None,
    controls: frozenset[str] = frozenset(),
) -> GridResolution:
    """Resolve one Grid utterance; `controls` are the effective mode-control phrases."""

    # Both lifetimes are exclusively modal. General ASR is accepted in the
    # signature for compatibility with probes, but never influences execution.
    _ = general_text
    control = " ".join(_tokens(constrained_text or ""))
    if control in controls:
        return GridResolution("control", "overlay_control", control=control)
    interaction = parser.parse_interaction(constrained_text or "", allow_repairs=True)
    if interaction.action is not None:
        return GridResolution(
            "action",
            interaction.reason,
            action=interaction.action,
            directions=interaction.directions,
        )
    if interaction.pointer_action is not None:
        return GridResolution(
            "pointer",
            interaction.reason,
            directions=interaction.directions,
            pointer_action=interaction.pointer_action,
        )
    if interaction.directions and interaction.reason == "complete_directions":
        return GridResolution(
            "shift",
            interaction.reason,
            directions=interaction.directions,
        )
    return GridResolution("reject" if sticky else "dismiss", interaction.reason)
