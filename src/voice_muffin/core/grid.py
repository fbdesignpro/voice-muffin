# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Deterministic monitor-local grid geometry, independent of accessibility."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import Literal, TypeAlias

from voice_muffin.context.model import Rect

# Confusable symbols are excluded in pairs. A label carries no redundancy, so a
# misread glyph cannot be repaired from context; when two symbols look alike in
# isolation, dropping only one still leaves the survivor easy to misread as the
# absent partner and mis-speak. Excluded pairs:
#   B / 8  - the same stacked double-bowl silhouette at overlay sizes.
#   A / R  - the same closed bowl over a diagonal leg.
#   O / 0  - round-glyph ambiguity.
# M is out on its own because its internal strokes crowd at small overlay sizes,
# and 6 remains out as well. C/T/U stay distinct in the supplied font.
# E was dropped for a recognition reason rather than a visual one: dictation
# missed the spoken letter E too often, so H takes the slot vacated by 8 and the
# alphabet keeps its 17-symbol capacity.
GRID_LETTERS = "CFHJKLTUXY"
GRID_DIGITS = "1234579"
GRID_ALPHABET = GRID_LETTERS + GRID_DIGITS
GRID_LABEL_LENGTH = 3
GRID_ALPHABET_BASE = len(GRID_ALPHABET)
# This combination is intentionally never drawn or accepted as an address.
GRID_EXCLUDED_LABELS = frozenset({"KKK"})
GRID_CAPACITY = len(GRID_ALPHABET) ** GRID_LABEL_LENGTH - len(GRID_EXCLUDED_LABELS)
GRID_RENDER_VERSION = "grid-v15"
GRID_FONT_SIZE_PX = 16
GRID_FONT_FILE = "fonts/ProggyTiny.ttf"
GRID_FONT_FAMILY = "ProggyTinyTT"
GRID_LABEL_TEXT_COLOR = 0xFFFFFF
GRID_LABEL_BACKGROUND_COLOR = 0xB00000
GRID_LABEL_BACKGROUND_ALPHA = 180
GRID_CACHE_BYTES = 128 * 1024 * 1024
GridDirection = Literal["up", "down", "left", "right"]
GRID_DIRECTIONS: tuple[GridDirection, ...] = ("up", "down", "left", "right")
FontScaleMultiplier: TypeAlias = int | float
FontScaleMultipliers: TypeAlias = tuple[tuple[int, FontScaleMultiplier], ...]
DEFAULT_FONT_SCALE_MULTIPLIERS: FontScaleMultipliers = (
    (100, 1),
    (150, 2),
    (250, 3),
    (350, 4),
    (450, 5),
)


def normalize_font_scale_multipliers(
    value: object,
    *,
    field: str = "font_scale_multipliers",
) -> FontScaleMultipliers:
    """Normalize a TOML threshold table into sorted percentage/multiplier pairs."""

    if isinstance(value, Mapping):
        entries = tuple(value.items())
    elif isinstance(value, (list, tuple)):
        entries = tuple(value)
    else:
        raise TypeError(f"{field} must be a table of display percentages to numbers")
    if not entries:
        raise ValueError(f"{field} must not be empty")

    normalized: list[tuple[int, FontScaleMultiplier]] = []
    for entry in entries:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise TypeError(f"{field} entries must be percentage/multiplier pairs")
        raw_percent, multiplier = entry
        if isinstance(raw_percent, str):
            if not raw_percent.isascii() or not raw_percent.isdecimal():
                raise ValueError(f"{field} display percentages must be positive integers")
            percent = int(raw_percent)
        elif type(raw_percent) is int:
            percent = raw_percent
        else:
            raise TypeError(f"{field} display percentages must be integers")
        if percent <= 0:
            raise ValueError(f"{field} display percentages must be positive")
        if not isinstance(multiplier, int | float) or isinstance(multiplier, bool):
            raise TypeError(f"{field} multipliers must be numbers")
        if multiplier <= 0 or (
            isinstance(multiplier, float) and not math.isfinite(multiplier)
        ):
            raise ValueError(f"{field} multipliers must be positive and finite")
        normalized.append((percent, multiplier))

    normalized.sort()
    if len({percent for percent, _multiplier in normalized}) != len(normalized):
        raise ValueError(f"{field} display percentages must be unique")
    return tuple(normalized)


def pixel_font_scale(
    dpi: int,
    multipliers: FontScaleMultipliers = DEFAULT_FONT_SCALE_MULTIPLIERS,
) -> FontScaleMultiplier:
    """Select the configured font multiplier for a monitor DPI."""

    if type(dpi) is not int or dpi <= 0:
        raise ValueError("pixel font DPI must be a positive integer")
    steps = normalize_font_scale_multipliers(multipliers)
    selected = steps[0][1]
    # Threshold comparisons stay integral so custom DPI values have deterministic edges.
    for display_percent, multiplier in steps:
        if dpi * 100 < display_percent * 96:
            break
        selected = multiplier
    return selected


def _raw_grid_label(index: int) -> str:
    high, low = divmod(index, GRID_ALPHABET_BASE)
    first, middle = divmod(high, GRID_ALPHABET_BASE)
    return GRID_ALPHABET[first] + GRID_ALPHABET[middle] + GRID_ALPHABET[low]


def _raw_grid_label_index(label: str) -> int:
    value = 0
    for char in label:
        value = value * GRID_ALPHABET_BASE + GRID_ALPHABET.index(char)
    return value


_GRID_EXCLUDED_RAW_INDICES = tuple(
    sorted(_raw_grid_label_index(label) for label in GRID_EXCLUDED_LABELS)
)


def grid_label(index: int) -> str:
    """Encode one dense row-major address while skipping excluded labels."""
    if type(index) is not int or not 0 <= index < GRID_CAPACITY:
        raise ValueError(f"grid label index must be between 0 and {GRID_CAPACITY - 1}")
    raw_index = index
    for excluded_index in _GRID_EXCLUDED_RAW_INDICES:
        if raw_index >= excluded_index:
            raw_index += 1
    return _raw_grid_label(raw_index)


def grid_label_index(label: str) -> int | None:
    if (
        len(label) != GRID_LABEL_LENGTH
        or label in GRID_EXCLUDED_LABELS
        or any(c not in GRID_ALPHABET for c in label)
    ):
        return None
    raw_index = _raw_grid_label_index(label)
    return raw_index - sum(
        excluded_index < raw_index
        for excluded_index in _GRID_EXCLUDED_RAW_INDICES
    )


@dataclass(frozen=True)
class GridDisplay:
    monitor_id: str
    bounds: Rect
    dpi: int

    def __post_init__(self) -> None:
        if not self.monitor_id or type(self.dpi) is not int or self.dpi <= 0:
            raise ValueError("grid display requires a monitor identity and positive DPI")
        if self.bounds.width <= 0 or self.bounds.height <= 0:
            raise ValueError("grid display must have positive dimensions")


@dataclass(frozen=True)
class GridCell:
    label: str
    bounds: Rect

    @property
    def center(self) -> tuple[int, int]:
        return (
            self.bounds.x + self.bounds.width // 2,
            self.bounds.y + self.bounds.height // 2,
        )


@dataclass(frozen=True)
class GridLayout:
    width: int
    height: int
    dpi: int
    cell_size_px: int
    columns: int
    rows: int
    cells: tuple[GridCell, ...]
    offset_x_px: int = 0
    offset_y_px: int = 0

    def __post_init__(self) -> None:
        if type(self.offset_x_px) is not int or type(self.offset_y_px) is not int:
            raise ValueError("grid offsets must be integer physical pixels")

    @property
    def effective_cell_size_dip(self) -> float:
        return self.cell_size_px * 96 / self.dpi

    def cell(self, label: str) -> GridCell | None:
        index = grid_label_index(label)
        # Canonical addresses stay dense even when translated edge cells disappear.
        return None if index is None or index >= len(self.cells) else self._positioned(self.cells[index])

    @cached_property
    def visible_cells(self) -> tuple[GridCell, ...]:
        """Share the exact translated, selectable points with every painter."""
        return tuple(positioned for cell in self.cells if (positioned := self._positioned(cell)) is not None)

    def _positioned(self, cell: GridCell) -> GridCell | None:
        """Clip by target center, never by a label's independently fitted backing."""
        x, y = cell.center
        if not (0 <= x + self.offset_x_px < self.width and 0 <= y + self.offset_y_px < self.height):
            return None
        if self.offset_x_px == self.offset_y_px == 0:
            return cell
        bounds = cell.bounds
        return GridCell(cell.label, Rect(bounds.x + self.offset_x_px, bounds.y + self.offset_y_px,
                                         bounds.width, bounds.height))


@dataclass(frozen=True)
class GridSnapshot:
    """Fresh input authority over reusable local geometry and pixels."""

    epoch: int
    display: GridDisplay
    layout: GridLayout

    def __post_init__(self) -> None:
        if type(self.epoch) is not int or self.epoch < 0:
            raise ValueError("grid snapshot epoch must be non-negative")
        if (self.layout.width, self.layout.height, self.layout.dpi) != (
            self.display.bounds.width, self.display.bounds.height, self.display.dpi,
        ):
            raise ValueError("grid snapshot geometry must match its monitor")

    def point(self, label: str) -> tuple[int, int] | None:
        cell = self.layout.cell(label)
        if cell is None:
            return None
        x, y = cell.center
        return x + self.display.bounds.x, y + self.display.bounds.y


def _axis_count(length: int, side: int, minimum: int) -> int:
    full, remainder = divmod(length, side)
    return max(1, full + int(remainder >= minimum))


def _axis_intervals(length: int, side: int, minimum: int) -> tuple[tuple[int, int], ...]:
    count = _axis_count(length, side, minimum)
    # A narrow trailing strip belongs to the preceding cell, never to a hidden label.
    return tuple(
        (index * side, length - index * side if index == count - 1 else side)
        for index in range(count)
    )


def build_grid_layout(
    width: int,
    height: int,
    dpi: int,
    cell_size_dip: int,
    *,
    minimum_width_px: int | None = None,
    minimum_height_px: int | None = None,
) -> GridLayout:
    """Find the smallest readable square side that fits the finite address space."""
    for value in (width, height, dpi, cell_size_dip):
        if type(value) is not int or value <= 0:
            raise ValueError("grid dimensions, DPI and density must be positive integers")
    minimum_width = (24 * dpi + 95) // 96 if minimum_width_px is None else minimum_width_px
    minimum_height = (16 * dpi + 95) // 96 if minimum_height_px is None else minimum_height_px
    if any(type(value) is not int or value <= 0 for value in (minimum_width, minimum_height)):
        raise ValueError("grid label extents must be positive")
    if width < minimum_width or height < minimum_height:
        raise ValueError("grid_display_too_small")
    initial = max((cell_size_dip * dpi + 48) // 96, minimum_width, minimum_height)
    low, high = initial, max(initial, width, height)
    while low < high:
        middle = (low + high) // 2
        count = _axis_count(width, middle, minimum_width) * _axis_count(
            height, middle, minimum_height
        )
        if count <= GRID_CAPACITY:
            high = middle
        else:
            low = middle + 1
    columns = _axis_intervals(width, low, minimum_width)
    rows = _axis_intervals(height, low, minimum_height)
    cells = tuple(
        GridCell(grid_label(row * len(columns) + column), Rect(x, y, w, h))
        for row, (y, h) in enumerate(rows)
        for column, (x, w) in enumerate(columns)
    )
    return GridLayout(width, height, dpi, low, len(columns), len(rows), cells)
