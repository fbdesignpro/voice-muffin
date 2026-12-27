# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The GUI cards' outline, offset shadow and round corners, for pop-ups painted with GDI.

GDI paints neither alpha nor antialiased curves. The straight edges are left to
the caller's own fills (``card_edges``); only the four small corners are blended here,
so a hover repaint stays as cheap as it was.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import lru_cache

from PIL import Image, ImageChops, ImageDraw

from voice_muffin.context.model import Rect

# A pixel in the DIB's own byte order: blue, green, red, premultiplied alpha.
Pixel = tuple[int, int, int, int]
_SUPERSAMPLE = 4


@dataclass(frozen=True)
class CardShape:
    """One card's measures in pixels; the shadow lies inside the card's own rectangle."""

    radius: int
    stroke: int
    shadow: int

    @classmethod
    def fitted(cls, rect: Rect, dpi: int, *, radius: float, stroke: float, shadow: float) -> CardShape:
        def scale(dip: float) -> int:
            return max(1, round(dip * dpi / 96)) if dip else 0

        offset = scale(shadow)
        # The corner blocks, each a radius and the shadow wide, must not overlap.
        limit = min(rect.width, rect.height) // 2 - offset
        return cls(max(0, min(scale(radius), limit)), scale(stroke), offset)


def card_edges(rect: Rect, shape: CardShape) -> tuple[Rect, ...]:
    """The straight outline; the shadow thickens its right and bottom sides."""

    thin, thick = shape.stroke, shape.stroke + shape.shadow
    return (
        Rect(rect.x, rect.y, rect.width, thin),
        Rect(rect.x, rect.y, thin, rect.height),
        Rect(rect.x, rect.y + rect.height - thick, rect.width, thick),
        Rect(rect.x + rect.width - thick, rect.y, thick, rect.height),
    )


@lru_cache(maxsize=32)
def _corner_masks(shape: CardShape) -> tuple[tuple[Image.Image, Image.Image], ...]:
    """Coverage of the outline with its shadow, and of the content, in each corner block.

    In reading order: top left, top right, bottom left, bottom right.
    """

    block = shape.radius + shape.shadow
    size = 2 * block
    unit = _SUPERSAMPLE

    def rounded(left: int, right: int, radius: int) -> Image.Image:
        mask = Image.new("L", (size * unit, size * unit))
        ImageDraw.Draw(mask).rounded_rectangle(
            (left * unit, left * unit, right * unit - 1, right * unit - 1),
            max(0, radius) * unit, fill=255,
        )
        return mask.resize((size, size), Image.Resampling.BOX)

    face = size - shape.shadow
    outline = ImageChops.lighter(
        rounded(0, face, shape.radius), rounded(shape.shadow, size, shape.radius),
    )
    content = rounded(shape.stroke, face - shape.stroke, shape.radius - shape.stroke)
    boxes = [(x, y, x + block, y + block) for y in (0, block) for x in (0, block)]
    return tuple((outline.crop(box), content.crop(box)) for box in boxes)


def round_card_corners(
    bits: int, frame: tuple[int, int, int], rect: Rect, shape: CardShape, *, edge: Pixel, behind: Pixel,
) -> None:
    """Blend the corners of an already painted card into ``behind``, in place.

    ``frame`` is the top-down 32-bit bitmap's width, height and stride. A corner
    outside it, as of a panel taller than its screen, is left alone.
    """

    width, height, stride = frame
    block = shape.radius + shape.shadow
    if not shape.radius:
        return
    size = (block, block)
    corners = [
        (x, y) for y in (rect.y, rect.y + rect.height - block)
        for x in (rect.x, rect.x + rect.width - block)
    ]
    for (left, top), (outline, content) in zip(corners, _corner_masks(shape), strict=True):
        if left < 0 or top < 0 or left + block > width or top + block > height:
            continue
        rows = [bits + (top + row) * stride + left * 4 for row in range(block)]
        painted = Image.frombytes(
            "RGBA", size, b"".join(ctypes.string_at(row, block * 4) for row in rows),
        )
        around = Image.composite(Image.new("RGBA", size, edge), Image.new("RGBA", size, behind), outline)
        blended = Image.composite(painted, around, content).tobytes()
        for number, row in enumerate(rows):
            ctypes.memmove(row, blended[number * block * 4 : (number + 1) * block * 4], block * 4)


__all__ = ["CardShape", "Pixel", "card_edges", "round_card_corners"]
