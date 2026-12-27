# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The GUI palettes must keep content and controls legible in either appearance."""

from __future__ import annotations

import pytest

from voice_muffin.gui import theme
from voice_muffin.gui.cards import rounded_face
from voice_muffin.gui.log_card import SECTION_HEADER_COLORS, TONE_COLORS


def _luminance(color: str) -> float:
    # WCAG sRGB relative luminance, not a brightness average.
    rgb = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return sum(c * w for c, w in zip(linear, (0.2126, 0.7152, 0.0722), strict=True))


def _contrast(first: str, second: str) -> float:
    low, high = sorted((_luminance(first), _luminance(second)))
    return (high + 0.05) / (low + 0.05)


@pytest.mark.parametrize("mode", [0, 1], ids=["light", "dark"])
def test_readable_text_in_both_appearances(mode: int) -> None:
    # WCAG AA small-text contrast; test roles rather than exact authored colors.
    pairs = [
        (theme.INK, theme.SURFACE),
        (theme.INK, theme.PAPER),
        (theme.INK, theme.BUTTER),
        (theme.INK, theme.PEACH),
        (theme.INK, theme.TAN),
        (theme.INK, theme.TABLE_BAND),
        (theme.INK, theme.FIELD),
        (theme.INK, theme.FIELD_EDGE),
        (theme.INK, theme.MENU_HOVER),
        (theme.DIM, theme.SURFACE),
        (theme.DIM, theme.PAPER),
        (theme.DIM, theme.FIELD),
        (theme.ACCENT_TEXT, theme.ACCENT),
        (theme.ACCENT_TEXT, theme.ACCENT_HOVER),
        (theme.CAPTION_TEXT, theme.CAPTION),
        (theme.STATUS_TEXT, theme.STATUS_BG),
        (theme.DANGER_TEXT, theme.DANGER),
        (theme.DANGER_TEXT, theme.DANGER_HOVER),
        (theme.DANGER_TEXT, theme.WARNING),
        (theme.DANGER_TEXT, theme.WARNING_HOVER),
        (theme.WARNING, theme.PAPER),
        (theme.WARNING, theme.TABLE_BAND),
        (theme.DANGER, theme.SURFACE),
        (theme.DANGER, theme.PAPER),
        (theme.DANGER, theme.TABLE_BAND),
    ]
    for text, surface in pairs:
        assert _contrast(text[mode], surface[mode]) >= 4.5, (text, surface)
    for color in (*TONE_COLORS.values(), *SECTION_HEADER_COLORS.values()):
        assert _contrast(color if isinstance(color, str) else color[mode], theme.SURFACE[mode]) >= 4.5


@pytest.mark.parametrize("mode", [0, 1], ids=["light", "dark"])
def test_interactive_edges_and_scroll_thumbs_have_visible_contrast(mode: int) -> None:
    # Unlike decorative panel rules, these shapes communicate interactive targets.
    meter = theme.meter_options()
    for foreground, background in [
        (meter["progress_color"], meter["fg_color"]),
        (theme.CONTROL_EDGE, theme.SURFACE),
        (theme.CONTROL_EDGE, theme.FIELD),
        (theme.SCROLL_COLOR, theme.PAPER),
        (theme.SCROLL_COLOR, theme.SURFACE),
    ]:
        assert _contrast(foreground[mode], background[mode]) >= 3


@pytest.mark.parametrize("size,shadow", [((65, 32), 2), ((120, 48), 3)])
def test_native_label_and_pill_fill_share_a_centre_despite_the_shadow(
    size: tuple[int, int], shadow: int,
) -> None:
    width, height = size
    face = rounded_face(size, "#ffffff", "#000000", radius=height // 2,
                        stroke=2, shadow=shadow, centered=True)
    # Only the bright face carries text. The dark shadow extends below and right.
    fill = face.getchannel("R").point(lambda value: 255 if value > 127 else 0).getbbox()
    assert fill is not None
    left, top, right, bottom = fill
    assert left + right == width and top + bottom == height
    assert face.getpixel((width // 2, height - 1))[3] > 0


def test_stretched_panel_fill_matches_opaque_native_children() -> None:
    # A resampling fringe in the stretched row would put a seam around every label.
    from PIL import ImageColor

    for width, height in ((180, 200), (1100, 360)):
        face = rounded_face((width, height), "#fefcf0", "#221100",
                            radius=16, stroke=2, shadow=3, band="#99eebb", band_height=30)
        assert face.size == (width, height)
        assert face.getpixel((width // 2, 15)) == ImageColor.getcolor("#99eebb", "RGBA")
        assert face.getpixel((width // 2, height // 2)) == ImageColor.getcolor("#fefcf0", "RGBA")


def test_dark_mode_uses_layered_charcoal_and_subdued_decoration() -> None:
    paper, surface, field, ink = (
        _luminance(color[1]) for color in (theme.PAPER, theme.SURFACE, theme.FIELD, theme.INK)
    )
    # Preserve the requested dark-mode hierarchy instead of inverting light mode.
    assert 0 < paper < surface < field < ink < 1
    assert _luminance(theme.STATUS_BG[1]) < ink
    assert _luminance(theme.PANEL_EDGE[1]) < _luminance(theme.CONTROL_EDGE[1]) < ink
