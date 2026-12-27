# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Offset label placement without changing the grid's input coordinates."""

from __future__ import annotations

from voice_muffin.context.model import Rect
from voice_muffin.core.grid import GridLayout


def _overlaps(first: Rect, second: Rect) -> bool:
    return (first.x < second.x + second.width and second.x < first.x + first.width
            and first.y < second.y + second.height and second.y < first.y + first.height)


class _Occupied:
    """A small spatial index keeps dense-grid placement local to nearby cells."""

    def __init__(self, side: int) -> None:
        self.side = side
        self.buckets: dict[tuple[int, int], set[Rect]] = {}

    def _keys(self, rect: Rect) -> tuple[tuple[int, int], ...]:
        return tuple((x, y)
                     for y in range(rect.y // self.side, (rect.y + rect.height - 1) // self.side + 1)
                     for x in range(rect.x // self.side, (rect.x + rect.width - 1) // self.side + 1))

    def add(self, rect: Rect) -> None:
        for key in self._keys(rect):
            self.buckets.setdefault(key, set()).add(rect)

    def nearby(self, rect: Rect) -> set[Rect]:
        return {item for key in self._keys(rect) for item in self.buckets.get(key, ())}

    def intersects(self, rect: Rect) -> bool:
        return any(_overlaps(rect, other) for other in self.nearby(rect))


def place_grid_labels(
    layout: GridLayout, extents: tuple[tuple[int, int], ...], *, gap: int, hotspot_radius: int,
) -> tuple[Rect, ...]:
    """Prefer bottom-right; fit edge labels without covering any click hotspot."""
    cells = layout.visible_cells
    if len(extents) != len(cells) or gap < 1 or hotspot_radius < 1:
        raise ValueError("grid label extents and positive spacing are required")
    occupied = _Occupied(layout.cell_size_px)
    for cell in cells:
        cx, cy = cell.center
        occupied.add(Rect(cx - hotspot_radius, cy - hotspot_radius,
                          hotspot_radius * 2 + 1, hotspot_radius * 2 + 1))
    placed: dict[int, Rect] = {}
    # Reserve clipped edge labels first so ordinary cells can use the spare
    # space around them, rather than trapping the final corner behind its peers.
    order = sorted(range(len(cells)), key=lambda i: (
        -max(0, cells[i].center[0] + gap + extents[i][0] - layout.width)
        -max(0, cells[i].center[1] + gap + extents[i][1] - layout.height), i,
    ))
    for index in order:
        cell, (width, height) = cells[index], extents[index]
        if width <= 0 or height <= 0 or width > layout.width or height > layout.height:
            raise ValueError("grid label does not fit the display")
        cx, cy = cell.center
        preferred = Rect(cx + gap, cy + gap, width, height)
        clamped = Rect(min(preferred.x, layout.width - width),
                       min(preferred.y, layout.height - height), width, height)
        selected: Rect | None
        if not occupied.intersects(clamped):
            selected = clamped
        else:
            # Clamping both axes at a corner can hide the target. Search nearby
            # free edges instead; never move a click point or omit its label.
            reach = layout.cell_size_px
            neighbors = occupied.nearby(Rect(cx - reach, cy - reach,
                                             2 * reach + width, 2 * reach + height))
            xs = {clamped.x, cx - gap - width}
            ys = {clamped.y, cy - gap - height}
            for other in neighbors:
                xs.update((other.x - width, other.x + other.width))
                ys.update((other.y - height, other.y + other.height))
            candidates = sorted(
                ((x, y) for x in xs for y in ys
                 if max(0, cx - reach) <= x <= min(layout.width - width, cx + reach)
                 and max(0, cy - reach) <= y <= min(layout.height - height, cy + reach)),
                key=lambda point: ((point[0] - preferred.x) ** 2 + (point[1] - preferred.y) ** 2,
                                   point[1], point[0]),
            )
            selected = next((Rect(x, y, width, height) for x, y in candidates
                             if not occupied.intersects(Rect(x, y, width, height))), None)
            if selected is None:
                raise ValueError("grid_labels_too_dense")
        placed[index] = selected
        # Separate adjacent code backings even when edge placement needs to shift.
        occupied.add(Rect(selected.x - 1, selected.y - 1, width + 2, height + 2))
    return tuple(placed[i] for i in range(len(cells)))
