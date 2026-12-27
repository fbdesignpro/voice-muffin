# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The cards' outline and corners, blended into bitmaps that GDI painted."""

from __future__ import annotations

import ctypes

from voice_muffin.context.model import Rect
from voice_muffin.platform.windows.card_frame import CardShape, card_edges, round_card_corners

_EDGE = (10, 20, 30, 255)
_FACE = b"\xf0\xf1\xf2\xff"


def _painted(width: int, height: int, rect: Rect, shape: CardShape, behind: tuple[int, int, int, int]):
    pixels = bytearray(bytes(behind) * (width * height))

    def fill(area: Rect, color: bytes) -> None:
        for y in range(max(0, area.y), min(height, area.y + area.height)):
            start = (y * width + area.x) * 4
            pixels[start:start + area.width * 4] = color * area.width

    fill(rect, _FACE)
    for edge in card_edges(rect, shape):
        fill(edge, bytes(_EDGE))
    buffer = (ctypes.c_ubyte * len(pixels)).from_buffer(pixels)
    round_card_corners(
        ctypes.addressof(buffer), (width, height, width * 4), rect, shape, edge=_EDGE, behind=behind,
    )
    return lambda x, y: tuple(pixels[(y * width + x) * 4:(y * width + x) * 4 + 4])


def test_a_popup_card_is_transparent_outside_its_corners_and_opaque_inside() -> None:
    rect = Rect(0, 0, 80, 60)
    shape = CardShape.fitted(rect, 144, radius=10, stroke=2, shadow=3)
    assert (shape.radius, shape.stroke, shape.shadow) == (15, 3, 4)
    at = _painted(80, 60, rect, shape, (0, 0, 0, 0))
    # Beside the arcs, and in the notches the offset shadow leaves, nothing is painted.
    for x, y in ((0, 0), (79, 0), (0, 59), (79, 59)):
        assert at(x, y) == (0, 0, 0, 0)
    assert at(40, 1) == at(1, 30) == _EDGE
    assert at(40, 59) == at(79, 30) == _EDGE  # the shadow thickens the far sides
    assert at(40, 30) == at(shape.radius, shape.radius) == tuple(_FACE)
    # Premultiplied: no channel may exceed its pixel's alpha.
    for y in range(60):
        for x in range(80):
            *channels, alpha = at(x, y)
            assert max(channels) <= alpha


def test_a_card_blends_into_what_lies_behind_it() -> None:
    rect = Rect(10, 10, 60, 60)
    shape = CardShape.fitted(rect, 96, radius=14, stroke=2, shadow=3)
    at = _painted(100, 100, rect, shape, (0, 0, 0, 115))
    assert at(10, 10) == at(5, 5) == (0, 0, 0, 115)
    assert at(40, 40) == tuple(_FACE)


def test_corners_never_overlap_nor_leave_the_bitmap() -> None:
    # A one-line notice is shorter than two full corners.
    low = CardShape.fitted(Rect(0, 0, 200, 24), 96, radius=20, stroke=2, shadow=3)
    assert 2 * (low.radius + low.shadow) <= 24
    # A panel taller than its screen keeps its visible corners and writes no others.
    rect = Rect(5, 5, 60, 500)
    shape = CardShape.fitted(rect, 96, radius=10, stroke=2, shadow=3)
    at = _painted(80, 40, rect, shape, (0, 0, 0, 115))
    assert at(5, 5) == (0, 0, 0, 115)
    assert at(30, 39) == tuple(_FACE)


def test_a_flat_tile_only_has_its_corners_rounded() -> None:
    rect = Rect(0, 0, 40, 40)
    shape = CardShape.fitted(rect, 96, radius=9, stroke=0, shadow=0)
    assert (shape.stroke, shape.shadow) == (0, 0)
    pixels = bytearray(_FACE * 1600)
    buffer = (ctypes.c_ubyte * len(pixels)).from_buffer(pixels)
    behind = (200, 200, 200, 255)
    round_card_corners(ctypes.addressof(buffer), (40, 40, 160), rect, shape,
                       edge=(*_FACE[:3], 255), behind=behind)
    assert tuple(pixels[:4]) == behind
    assert bytes(pixels[(20 * 40 + 1) * 4:][:4]) == _FACE
