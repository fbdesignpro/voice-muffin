# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Private file-backed font rasterization with correct translucent BGRA tiles."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, distribution
from math import ceil
from pathlib import Path

from PIL import Image, ImageFont

from voice_muffin.core.grid import (
    GRID_ALPHABET,
    GRID_FONT_FILE,
    grid_label_index,
    pixel_font_scale,
)
from voice_muffin.core.overlay_colors import LABEL_COLORS
from voice_muffin.platform.grid import GridStyle


def locate_grid_font(filename: str = GRID_FONT_FILE) -> Path:
    """Find the supplied font in a checkout, installed wheel, or portable bundle."""
    relative = Path(filename)
    candidates: tuple[Path, ...]
    if getattr(sys, "frozen", False):
        # A launched shortcut's working directory must not override bundle assets.
        candidates = (Path(sys.executable).resolve().parent / relative,)
    else:
        candidates = (Path(__file__).resolve().parents[3] / relative, relative)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    if not getattr(sys, "frozen", False):
        try:
            installed = distribution("voice-muffin")
        except PackageNotFoundError:
            installed = None
        if installed is not None:
            for entry in installed.files or ():
                if entry.parts[-len(relative.parts):] == relative.parts:
                    candidate = Path(str(installed.locate_file(entry)))
                    if candidate.is_file():
                        return candidate.resolve()
    raise FileNotFoundError(f"grid_font_not_found: {filename}")


def _palette(style: GridStyle) -> tuple[bytes, ...]:
    """Composite opaque glyph coverage over the background in premultiplied BGRA."""
    if not 0 <= style.background_alpha <= 255:
        raise ValueError("grid background alpha must be between 0 and 255")
    colors = LABEL_COLORS[style.label_style]
    ink, fill = style.foreground, style.background
    if colors.background is not None:
        ink, fill = colors.foreground, colors.background
    foreground = tuple((ink >> shift) & 255 for shift in (0, 8, 16))
    background = tuple((((fill >> shift) & 255) * style.background_alpha + 127) // 255
                       for shift in (0, 8, 16))
    return tuple(bytes((
        *((fg * coverage + bg * (255 - coverage) + 127) // 255
          for fg, bg in zip(foreground, background, strict=True)),
        coverage + (style.background_alpha * (255 - coverage) + 127) // 255,
    )) for coverage in range(256))


@dataclass(frozen=True)
class GridTextTiles:
    """Keep only seventeen glyph tiles per font/style, not thousands of label images."""

    glyphs: dict[str, bytes]
    glyph_width: int
    glyph_height: int
    padding: int
    background: bytes
    family: str
    face: str
    outline: bytes = b""

    @property
    def extent(self) -> tuple[int, int]:
        return 3 * self.glyph_width + 2 * self.padding, self.glyph_height + 2 * self.padding

    def rows(self, label: str) -> tuple[bytes, ...]:
        """Join three fixed-width glyph strips without rerasterizing their text."""
        if grid_label_index(label) is None:
            raise ValueError("grid text needs a complete three-symbol label")
        width, _height = self.extent
        # Keep the one-pixel border outside the glyphs.
        edge = self.outline
        inset = 1 if edge else 0
        gap = self.padding - inset
        side = self.background * gap
        empty = edge + self.background * (width - 2 * inset) + edge
        border = (edge * width,) if edge else ()
        glyphs = tuple(self.glyphs[char] for char in label)
        stride = self.glyph_width * 4
        return (
            *border, *(empty for _ in range(gap)),
            *(edge + side + b"".join(glyph[y * stride:(y + 1) * stride] for glyph in glyphs) + side + edge
              for y in range(self.glyph_height)),
            *(empty for _ in range(gap)), *border,
        )


class GridTextRasterizer:
    def __init__(self) -> None:
        self._key: tuple[int, GridStyle] | None = None
        self._tiles: GridTextTiles | None = None

    def prepare(self, dpi: int, style: GridStyle) -> GridTextTiles:
        """Load the exact regular font file; never substitute a system font or bold it."""
        key = (dpi, style)
        if self._key == key and self._tiles is not None:
            return self._tiles
        if dpi <= 0 or style.font_size_px <= 0 or style.font_weight != 400:
            raise ValueError("grid requires positive font size/DPI and regular font weight")
        # The configured size is at 100% scaling. Keep that raster as the source
        # so every monitor starts from the same hinted pixel-font shape.
        font = ImageFont.truetype(
            str(locate_grid_font(style.font_file)), style.font_size_px,
            layout_engine=ImageFont.Layout.BASIC,
        )
        family, face = font.getname()
        if family != style.font_family or face != "Regular":
            raise ValueError(f"grid_font_mismatch: expected {style.font_family!r} Regular, got {family!r} {face!r}")
        masks = {char: font.getmask2(char, "L") for char in GRID_ALPHABET}
        # Hinting rounds this pixel font's advances/ink boxes differently at
        # sizes such as 13/17 px. Pad to a common cell without stretching glyphs.
        left = min(0, *(offset[0] for _mask, offset in masks.values()))
        top = min(offset[1] for _mask, offset in masks.values())
        right = max(*(offset[0] + mask.size[0] for mask, offset in masks.values()),
                    *(ceil(font.getlength(char)) for char in GRID_ALPHABET))
        bottom = max(offset[1] + mask.size[1] for mask, offset in masks.values())
        width, height = right - left, bottom - top
        if width <= 0 or height <= 0 or any(not all(mask.size) for mask, _offset in masks.values()):
            raise ValueError("grid_font_unsupported_metrics")
        # Duplicate source pixels at whole-number magnifications. Fractional
        # magnifications use coverage filtering to avoid uneven hard-edged strokes.
        monitor_scale = pixel_font_scale(dpi, style.font_scale_multipliers)
        scaled_width = max(1, round(width * monitor_scale))
        scaled_height = max(1, round(height * monitor_scale))
        resampling = (
            Image.Resampling.NEAREST
            if float(monitor_scale).is_integer()
            else Image.Resampling.BILINEAR
        )
        palette = _palette(style)
        glyphs: dict[str, bytes] = {}
        for char, (mask, (x, y)) in masks.items():
            glyph = Image.new("L", (width, height))
            glyph.paste(Image.frombytes("L", mask.size, bytes(mask)), (x - left, y - top))
            # Filter the coverage mask before premultiplied color compositing;
            # bilinear interpolation of already-composited tiles would bleed red.
            if glyph.size != (scaled_width, scaled_height):
                glyph = glyph.resize((scaled_width, scaled_height), resampling)
            glyphs[char] = b"".join(palette[value] for value in glyph.tobytes())
        padding = max(0, (style.text_padding_dip * dpi + 48) // 96)
        outline = LABEL_COLORS[style.label_style].outline
        edge = b"" if outline is None else outline.to_bytes(3, "little") + b"\xff"
        if edge:
            padding = max(2, padding)
        self._tiles = GridTextTiles(
            glyphs, scaled_width, scaled_height, padding, palette[0], family, face, edge
        )
        self._key = key
        return self._tiles

    def clear(self) -> None:
        self._tiles = self._key = None
