# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from dataclasses import replace

import pytest

from voice_muffin.context.model import Rect
from voice_muffin.core.grid import GridDisplay, GridSnapshot, build_grid_layout
from voice_muffin.platform.grid import GridStyle
from voice_muffin.platform.grid_labels import _Occupied, place_grid_labels
from voice_muffin.platform.grid_text import GridTextRasterizer


def test_explicit_style_offsets_labels_without_moving_the_click_point():
    style = GridStyle(font_size_px=16, font_weight=400, label_gap_dip=3,
                      hotspot_radius_dip=2, hotspot=0xD000FF)
    layout = build_grid_layout(1920, 1080, 96, 32)
    snapshot = GridSnapshot(1, GridDisplay("left", Rect(-1920, -100, 1920, 1080), 96), layout)
    extent = GridTextRasterizer().prepare(96, style).extent
    labels = place_grid_labels(layout, (extent,) * len(layout.cells),
                               gap=style.label_gap_dip, hotspot_radius=style.hotspot_radius_dip)
    assert layout.cells[0].center == (16, 16)
    assert snapshot.point("CCC") == (-1904, -84)
    assert labels[0] == Rect(19, 19, 20, 9)


@pytest.mark.parametrize("dpi", [96, 120, 144, 168, 192])
@pytest.mark.parametrize("dip", [1, 24, 32, 48])
@pytest.mark.parametrize("font_size_px", [16, 32])
def test_labels_fit_edges_without_overlaps_or_covering_any_hotspot(dpi, dip, font_size_px):
    style = GridStyle(font_size_px=font_size_px)
    extent = GridTextRasterizer().prepare(dpi, style).extent
    gap = max(1, (style.label_gap_dip * dpi + 48) // 96)
    radius = max(1, (style.hotspot_radius_dip * dpi + 48) // 96)
    minimum_width = max(extent[0], 2 * extent[1]) + 2 * gap
    minimum_height = extent[1] + 2 * gap
    # Include exact cell multiples, narrow edge strips, and mixed-DPI dimensions.
    for width, height in ((1920, 1080), (3840, 2160), (1917, 1075), (1279, 719)):
        layout = build_grid_layout(width, height, dpi, dip, minimum_width_px=minimum_width,
                                   minimum_height_px=minimum_height)
        labels = place_grid_labels(layout, (extent,) * len(layout.cells), gap=gap, hotspot_radius=radius)
        assert len(labels) == len(layout.cells)
        occupied = _Occupied(layout.cell_size_px)
        for cell in layout.cells:
            cx, cy = cell.center
            occupied.add(Rect(cx - radius, cy - radius, 2 * radius + 1, 2 * radius + 1))
        for label in labels:
            assert 0 <= label.x <= width - label.width
            assert 0 <= label.y <= height - label.height
            assert not occupied.intersects(label)
            occupied.add(label)


def test_corner_placement_is_deterministic_and_never_changes_geometry():
    layout = build_grid_layout(1917, 1075, 96, 32, minimum_width_px=28, minimum_height_px=16)
    before = tuple(cell.center for cell in layout.cells)
    extents = ((15, 12),) * len(layout.cells)
    first = place_grid_labels(layout, extents, gap=2, hotspot_radius=1)
    assert first == place_grid_labels(layout, extents, gap=2, hotspot_radius=1)
    assert before == tuple(cell.center for cell in layout.cells)
    x, y = layout.cells[-1].center
    assert not (first[-1].x <= x < first[-1].x + first[-1].width
                and first[-1].y <= y < first[-1].y + first[-1].height)


@pytest.mark.parametrize("gap,radius", [(0, 1), (1, 0), (-1, 1), (1, -1)])
def test_invalid_label_spacing_is_rejected(gap, radius):
    layout = build_grid_layout(64, 64, 96, 32)
    with pytest.raises(ValueError):
        place_grid_labels(layout, ((15, 12),) * len(layout.cells), gap=gap, hotspot_radius=radius)


@pytest.mark.parametrize("dpi", [96, 120, 144, 168, 192])
@pytest.mark.parametrize("font_size", [16, 24, 32])
@pytest.mark.parametrize("offset_kind", ["top_left", "bottom_right", "clipped"])
def test_shifted_labels_stay_visible_and_clear_of_all_shifted_hotspots(dpi, font_size, offset_kind):
    style = GridStyle(font_size_px=font_size, label_gap_dip=3, hotspot_radius_dip=2)
    extent = GridTextRasterizer().prepare(dpi, style).extent
    gap = max(1, (style.label_gap_dip * dpi + 48) // 96)
    radius = max(1, (style.hotspot_radius_dip * dpi + 48) // 96)
    base = build_grid_layout(511, 319, dpi, 32,
                             minimum_width_px=max(extent[0], 2 * extent[1]) + 2 * gap,
                             minimum_height_px=extent[1] + 2 * gap)
    first, last = base.cells[0].center, base.cells[-1].center
    dx, dy = ((-first[0], -first[1]) if offset_kind == "top_left" else
              (base.width - 1 - last[0], base.height - 1 - last[1]) if offset_kind == "bottom_right" else
              (-base.cell_size_px + 1, base.cell_size_px - 1))
    layout = replace(base, offset_x_px=dx, offset_y_px=dy)
    labels = place_grid_labels(layout, (extent,) * len(layout.visible_cells), gap=gap, hotspot_radius=radius)
    assert len(labels) == len(layout.visible_cells)
    occupied = _Occupied(layout.cell_size_px)
    for cell in layout.visible_cells:
        x, y = cell.center
        occupied.add(Rect(x - radius, y - radius, 2 * radius + 1, 2 * radius + 1))
    for label in labels:
        assert 0 <= label.x <= layout.width - label.width
        assert 0 <= label.y <= layout.height - label.height
        assert not occupied.intersects(label)
        occupied.add(label)
