# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from dataclasses import replace
from pathlib import Path, PurePosixPath

import pytest

from voice_muffin.core.grid import GRID_ALPHABET, GRID_FONT_FAMILY, GRID_FONT_FILE
from voice_muffin.platform import grid_text
from voice_muffin.platform.grid import GridStyle
from voice_muffin.platform.grid_text import GridTextRasterizer, _palette, locate_grid_font


@pytest.mark.parametrize("dpi,extent", [(96, (20, 9)), (120, (20, 9)), (144, (40, 18)),
                                       (168, (40, 18)), (192, (40, 18))])
def test_supplied_tiny_font_is_regular_monospace_and_covers_every_grid_symbol(dpi, extent):
    rasterizer = GridTextRasterizer()
    tiles = rasterizer.prepare(dpi, GridStyle())
    assert (tiles.family, tiles.face) == (GRID_FONT_FAMILY, "Regular")
    assert tiles.extent == extent
    assert set(tiles.glyphs) == set(GRID_ALPHABET)
    assert len(set(tiles.glyphs.values())) == len(GRID_ALPHABET)
    assert all(len(glyph) == tiles.glyph_width * tiles.glyph_height * 4 for glyph in tiles.glyphs.values())
    assert rasterizer.prepare(dpi, GridStyle()) is tiles
    rows = tiles.rows("C12")
    assert len(rows) == extent[1]
    assert all(len(row) == extent[0] * 4 for row in rows)
    assert rows[0] == tiles.background * extent[0]
    rasterizer.clear()
    assert rasterizer.prepare(dpi, GridStyle()) is not tiles


def test_translucent_red_and_opaque_white_are_composited_in_premultiplied_bgra():
    palette = _palette(GridStyle())
    assert palette[0] == bytes((0, 0, 124, 180))
    assert palette[128] == bytes((128, 128, 190, 218))
    assert palette[255] == bytes((255, 255, 255, 255))
    assert all(max(pixel[:3]) <= pixel[3] for pixel in palette)
    # Read the actual glyph output too: background transparency must not wash out text.
    glyph = GridTextRasterizer().prepare(96, GridStyle()).glyphs["C"]
    pixels = {glyph[index:index + 4] for index in range(0, len(glyph), 4)}
    assert palette[0] in pixels
    assert palette[255] in pixels


@pytest.mark.parametrize("font_size_px", [16, 32, 48])
@pytest.mark.parametrize("dpi,monitor_scale", [
    (96, 1), (120, 1), (143, 1), (144, 2), (168, 2), (192, 2),
    (239, 2), (240, 3), (288, 3), (384, 4),
])
def test_pixel_glyphs_use_integer_monitor_scaling_without_blurring(
    font_size_px, dpi, monitor_scale,
):
    rasterizer = GridTextRasterizer()
    style = GridStyle(font_size_px=font_size_px)
    reference = rasterizer.prepare(96, style)
    scale = font_size_px // 16
    assert (reference.glyph_width, reference.glyph_height) == (6 * scale, 7 * scale)
    tiles = rasterizer.prepare(dpi, style)
    assert tiles.glyph_width == reference.glyph_width * monitor_scale
    assert tiles.glyph_height == reference.glyph_height * monitor_scale
    assert len(set(tiles.glyphs.values())) == len(GRID_ALPHABET)
    for char, glyph in reference.glyphs.items():
        stride = reference.glyph_width * 4
        scaled = b"".join(
            b"".join(
                glyph[index:index + 4] * monitor_scale
                for index in range(row, row + stride, 4)
            ) * monitor_scale
            for row in range(0, len(glyph), stride)
        )
        assert tiles.glyphs[char] == scaled
    pixels = {glyph[index:index + 4] for glyph in tiles.glyphs.values()
              for index in range(0, len(glyph), 4)}
    assert pixels == {tiles.background, bytes((255, 255, 255, 255))}
    assert rasterizer.prepare(96, style) == reference


def test_configured_threshold_can_keep_150_percent_at_native_size():
    rasterizer = GridTextRasterizer()
    style = replace(
        GridStyle(),
        font_scale_multipliers=((100, 1), (175, 2)),
    )
    native = rasterizer.prepare(96, style)

    assert rasterizer.prepare(144, style).glyphs == native.glyphs
    assert rasterizer.prepare(168, style).glyph_width == native.glyph_width * 2


def test_fractional_multiplier_uses_bilinear_coverage_with_rounded_cell_size():
    rasterizer = GridTextRasterizer()
    style = replace(GridStyle(), font_scale_multipliers=((100, 1.25),))

    tiles = rasterizer.prepare(96, style)

    assert (tiles.glyph_width, tiles.glyph_height) == (8, 9)
    pixels = {
        glyph[index:index + 4]
        for glyph in tiles.glyphs.values()
        for index in range(0, len(glyph), 4)
    }
    endpoints = {tiles.background, bytes((255, 255, 255, 255))}
    assert endpoints < pixels
    assert pixels <= set(_palette(style))


def test_150_percent_fractional_scale_smooths_the_native_grid_mask():
    style = replace(
        GridStyle(),
        font_scale_multipliers=((100, 1), (150, 1.5)),
    )

    tiles = GridTextRasterizer().prepare(144, style)
    pixels = {
        glyph[index:index + 4]
        for glyph in tiles.glyphs.values()
        for index in range(0, len(glyph), 4)
    }

    assert (tiles.glyph_width, tiles.glyph_height) == (9, 10)
    assert len(pixels) > 2


@pytest.mark.parametrize("dpi,font_size_px", [(96, 32), (192, 16)])
def test_doubled_font_or_monitor_scale_is_an_exact_twofold_copy_of_native_font(dpi, font_size_px):
    rasterizer = GridTextRasterizer()
    tiny = rasterizer.prepare(96, GridStyle(font_size_px=16))
    large = rasterizer.prepare(dpi, GridStyle(font_size_px=font_size_px))
    for char, glyph in tiny.glyphs.items():
        # Duplicate whole BGRA pixels and rows, without any interpolated shades.
        stride = tiny.glyph_width * 4
        doubled = b"".join(
            b"".join(glyph[index:index + 4] * 2 for index in range(row, row + stride, 4)) * 2
            for row in range(0, len(glyph), stride)
        )
        assert large.glyphs[char] == doubled


def test_custom_font_sizes_use_fixed_cells_without_clipping_or_stretching_glyphs():
    rasterizer = GridTextRasterizer()
    # Non-native Proggy Tiny sizes expose differing ink bounds despite a common advance.
    for font_size_px in range(6, 49):
        tiles = rasterizer.prepare(144, GridStyle(font_size_px=font_size_px))
        assert tiles.glyph_width > 0 and tiles.glyph_height > 0
        assert len(set(tiles.glyphs.values())) == len(GRID_ALPHABET)
        assert all(len(glyph) == tiles.glyph_width * tiles.glyph_height * 4
                   for glyph in tiles.glyphs.values())
        width, height = tiles.extent
        rows = tiles.rows("CF1")
        assert len(rows) == height
        assert all(len(row) == width * 4 for row in rows)


@pytest.mark.parametrize("alpha", [0, 64, 180, 255])
def test_background_opacity_never_changes_solid_text_opacity(alpha):
    palette = _palette(replace(GridStyle(), background_alpha=alpha))
    assert palette[0][3] == alpha
    assert palette[255] == bytes((255, 255, 255, 255))
    assert all(max(pixel[:3]) <= pixel[3] for pixel in palette)


def test_font_or_style_change_invalidates_glyph_tiles():
    rasterizer = GridTextRasterizer()
    original = rasterizer.prepare(96, GridStyle())
    larger = rasterizer.prepare(96, GridStyle(font_size_px=32))
    assert larger is not original
    assert (larger.glyph_width, larger.glyph_height) == (12, 14)
    translucent = rasterizer.prepare(96, replace(GridStyle(), background_alpha=100))
    assert translucent is not original
    assert translucent.background[3] == 100
    with pytest.raises(ValueError, match="grid_font_mismatch"):
        rasterizer.prepare(96, replace(GridStyle(), font_family="not the requested font"))
    with pytest.raises(ValueError, match="regular font weight"):
        rasterizer.prepare(96, replace(GridStyle(), font_weight=700))
    with pytest.raises(FileNotFoundError, match="grid_font_not_found"):
        rasterizer.prepare(96, replace(GridStyle(), font_file="fonts/missing-font.ttf"))


def test_font_discovery_does_not_depend_on_the_current_working_directory(tmp_path, monkeypatch):
    # CI uses a wheel's installed copy, so require the supplied bytes, not a checkout path.
    expected = (Path(__file__).resolve().parents[1] / GRID_FONT_FILE).read_bytes()
    monkeypatch.chdir(tmp_path)
    font = locate_grid_font()
    assert font.is_absolute()
    assert font.read_bytes() == expected


def test_frozen_font_is_loaded_beside_the_executable_not_from_cwd(tmp_path, monkeypatch):
    bundle = tmp_path / "portable app with spaces"
    font = bundle / GRID_FONT_FILE
    font.parent.mkdir(parents=True)
    font.write_bytes(b"fixture")
    monkeypatch.setattr(grid_text.sys, "frozen", True, raising=False)
    monkeypatch.setattr(grid_text.sys, "executable", str(bundle / "VoiceMuffin.exe"))
    monkeypatch.chdir(tmp_path)
    assert locate_grid_font() == font
    with pytest.raises(FileNotFoundError, match="grid_font_not_found"):
        locate_grid_font("fonts/absent.ttf")


def test_installed_font_uses_the_wheel_data_manifest(tmp_path, monkeypatch):
    font = tmp_path / "prefix" / GRID_FONT_FILE
    font.parent.mkdir(parents=True)
    font.write_bytes(b"fixture")
    entry = PurePosixPath("../../../" + GRID_FONT_FILE)
    class Distribution:
        files = (PurePosixPath("voice_muffin/platform/grid_text.py"), entry)

        def locate_file(self, path):
            assert path == entry
            return font
    monkeypatch.setattr(grid_text, "__file__", str(tmp_path / "site-packages/voice_muffin/platform/grid_text.py"))
    monkeypatch.setattr(grid_text, "distribution", lambda _name: Distribution())
    monkeypatch.chdir(tmp_path)
    assert locate_grid_font() == font
