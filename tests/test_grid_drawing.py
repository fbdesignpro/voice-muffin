# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

import ctypes
from dataclasses import replace

import pytest

from voice_muffin.core.grid import build_grid_layout
from voice_muffin.platform.grid import GridStyle
from voice_muffin.platform.grid_labels import place_grid_labels
from voice_muffin.platform.grid_text import GridTextRasterizer
from voice_muffin.platform.windows.grid import CtypesGridBindings


class RasterCalls:
    """Exercise the native DIB painter without real windows or input on any OS."""

    def __init__(self):
        self.buffer = None
        self.width = 0
        self.deleted_objects = []
        self.deleted_dcs = []

    def CreateCompatibleDC(self, _device):
        return 1

    def SelectObject(self, _dc, _object):
        return 3

    def CreateDIBSection(self, _dc, info, _usage, bits, _section, _offset):
        self.width = info._obj.bmiHeader.biWidth
        size = self.width * -info._obj.bmiHeader.biHeight * 4
        self.buffer = (ctypes.c_ubyte * size)()
        bits._obj.value = ctypes.addressof(self.buffer)
        return 2

    def DeleteObject(self, handle):
        self.deleted_objects.append(handle)
        return 1

    def DeleteDC(self, handle):
        self.deleted_dcs.append(handle)
        return 1


@pytest.mark.parametrize("dpi", [96, 144, 192])
@pytest.mark.parametrize("font_size_px", [16, 32])
def test_native_painter_preserves_translucent_text_tiles_and_open_purple_hotspots(dpi, font_size_px):
    calls = RasterCalls()
    native = object.__new__(CtypesGridBindings)
    native._gdi32 = native._user32 = calls
    native._resident_frame = None
    native._text = GridTextRasterizer()
    style = GridStyle(font_size_px=font_size_px, foreground=0xFFFFFF,
                      background=0xB00000, background_alpha=180, hotspot=0xD000FF,
                      hotspot_radius_dip=2, label_gap_dip=3)
    tiles = native._text.prepare(dpi, style)
    gap = max(1, (style.label_gap_dip * dpi + 48) // 96)
    radius = max(1, (style.hotspot_radius_dip * dpi + 48) // 96)
    minimum_width = max(tiles.extent[0], 2 * tiles.extent[1]) + 2 * gap
    minimum_height = tiles.extent[1] + 2 * gap
    side = max(32 * dpi // 96, minimum_width, minimum_height)
    layout = build_grid_layout(
        side * 3,
        side * 3,
        dpi,
        32,
        minimum_width_px=minimum_width,
        minimum_height_px=minimum_height,
    )
    frame = native.rasterize(layout, style)
    try:
        labels = place_grid_labels(layout, (tiles.extent,) * len(layout.cells), gap=gap, hotspot_radius=radius)
        x, y = layout.cells[0].center
        assert (labels[0].x, labels[0].y) == (x + gap, y + gap)
        def pixel(x, y):
            return tuple(ctypes.string_at(frame.bits + (y * layout.width + x) * 4, 4))
        assert all(pixel(x, 0) == (0, 0, 0, 0) for x in range(layout.width))
        assert all(pixel(0, y) == (0, 0, 0, 0) for y in range(layout.height))
        for cell in layout.cells:
            x, y = cell.center
            assert pixel(x, y) == (0, 0, 0, 0)
            assert pixel(x - 1, y) == (0xFF, 0, 0xD0, 0xFF)
            assert pixel(x, y + 1) == (0xFF, 0, 0xD0, 0xFF)
            assert pixel(x - radius, y) == (0xFF, 0, 0xD0, 0xFF)
            assert pixel(x, y + radius) == (0xFF, 0, 0xD0, 0xFF)
        for cell, bounds in zip(layout.cells, labels, strict=True):
            for row, data in enumerate(tiles.rows(cell.label)):
                start = frame.bits + ((bounds.y + row) * layout.width + bounds.x) * 4
                assert ctypes.string_at(start, len(data)) == data
            assert pixel(bounds.x, bounds.y) == (0, 0, 124, 180)
    finally:
        native.release(frame)
    assert calls.deleted_objects == [2]
    assert calls.deleted_dcs == [1]


class GuardedRasterCalls(RasterCalls):
    """Canaries detect writes beyond the native image without opening a window."""

    def CreateDIBSection(self, _dc, info, _usage, bits, _section, _offset):
        handle = super().CreateDIBSection(_dc, info, _usage, bits, _section, _offset)
        self.buffer = (ctypes.c_ubyte * (len(self.buffer) + 32))()
        ctypes.memset(ctypes.addressof(self.buffer), 0xA5, len(self.buffer))
        bits._obj.value = ctypes.addressof(self.buffer) + 16
        return handle


@pytest.mark.parametrize("dpi", [96, 144, 192])
@pytest.mark.parametrize("font_size", [16, 24, 32])
@pytest.mark.parametrize("offset_kind", ["top_left", "bottom_right", "clip_positive", "clip_negative"])
def test_shifted_native_pixels_match_visible_targets_without_scanline_wrap(dpi, font_size, offset_kind):
    calls = GuardedRasterCalls()
    native = object.__new__(CtypesGridBindings)
    native._gdi32 = native._user32 = calls
    native._resident_frame = None
    native._text = GridTextRasterizer()
    style = GridStyle(font_size_px=font_size, hotspot=0xC020E0, label_gap_dip=3, hotspot_radius_dip=2)
    tiles = native._text.prepare(dpi, style)
    gap = max(1, (style.label_gap_dip * dpi + 48) // 96)
    radius = max(1, (style.hotspot_radius_dip * dpi + 48) // 96)
    side = 32 * dpi // 96
    base = build_grid_layout(side * 3, side * 3, dpi, 32,
                             minimum_width_px=max(tiles.extent[0], 2 * tiles.extent[1]) + 2 * gap,
                             minimum_height_px=tiles.extent[1] + 2 * gap)
    first, last = base.cells[0].center, base.cells[-1].center
    dx, dy = ((-first[0], -first[1]) if offset_kind == "top_left" else
              (base.width - 1 - last[0], base.height - 1 - last[1]) if offset_kind == "bottom_right" else
              (base.width - last[0], base.height - last[1]) if offset_kind == "clip_positive" else
              (-first[0] - 1, -first[1] - 1))
    layout = replace(base, offset_x_px=dx, offset_y_px=dy)
    frame = native.rasterize(layout, style)
    try:
        cells = layout.visible_cells
        labels = place_grid_labels(layout, (tiles.extent,) * len(cells), gap=gap, hotspot_radius=radius)
        expected = bytearray(layout.width * layout.height * 4)
        for cell, bounds in zip(cells, labels, strict=True):
            assert 0 <= bounds.x <= layout.width - bounds.width
            assert 0 <= bounds.y <= layout.height - bounds.height
            for row, data in enumerate(tiles.rows(cell.label)):
                start = ((bounds.y + row) * layout.width + bounds.x) * 4
                expected[start:start + len(data)] = data
        color = bytes((style.hotspot & 255, (style.hotspot >> 8) & 255, (style.hotspot >> 16) & 255, 255))
        for cell in cells:
            cx, cy = cell.center
            for delta in range(-radius, radius + 1):
                if delta == 0:
                    continue
                for x, y in ((cx + delta, cy), (cx, cy + delta)):
                    if 0 <= x < layout.width and 0 <= y < layout.height:
                        start = (y * layout.width + x) * 4
                        expected[start:start + 4] = color
            assert expected[(cy * layout.width + cx) * 4:(cy * layout.width + cx) * 4 + 4] == bytes(4)
        assert ctypes.string_at(frame.bits, len(expected)) == expected
        assert bytes(calls.buffer[:16]) == bytes([0xA5]) * 16
        assert bytes(calls.buffer[-16:]) == bytes([0xA5]) * 16
        if offset_kind.startswith("clip"):
            assert len(cells) < len(base.cells)
    finally:
        native.release(frame)
