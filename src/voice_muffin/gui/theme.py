# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The butter palette and rounded CTk styling shared by every window.

Cream cards with dark brown outlines over dotted butter paper, gold for
selection and rollover, tan and butter for title bands, and copper for live
levels. Every colour is a CustomTkinter ``(light, dark)`` pair. The dark
variant uses charcoal layers and soft foregrounds rather than a literal
inversion of the light palette. All values here are authored preferences.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any, TypeAlias

if TYPE_CHECKING:
    import customtkinter as ctk

Color: TypeAlias = tuple[str, str]

PAPER: Color = ("#FFEDC0", "#171717")
PAPER_DOT: Color = ("#EDCE8C", "#292929")
# Cards, and everything that lies directly on one.
SURFACE: Color = ("#FFFBF2", "#242424")
INK: Color = ("#35221A", "#D6D6D6")
DIM: Color = ("#69584C", "#A6A6A6")
DISABLED: Color = ("#917F70", "#686868")
# Decorative boundaries can recede; interactive outlines need stronger contrast.
PANEL_EDGE: Color = (INK[0], "#505050")
CONTROL_EDGE: Color = (INK[0], "#858585")
SCROLL_COLOR: Color = ("#917F70", "#858585")
# Title bands. The status band stays dark instead of filling a large area with light ink.
STATUS_BG: Color = (INK[0], "#363636")
STATUS_TEXT: Color = (SURFACE[0], "#D6D6D6")
BUTTER: Color = ("#FFE19B", "#524027")
TAN: Color = ("#EAC6A2", "#4B382B")
PEACH: Color = ("#FFBE99", "#553728")
# The fill of level and progress meters.
COPPER: Color = ("#C37032", "#FFA85A")
# Track behind sliders and meters, and the face of drop-down menus.
FIELD: Color = ("#F3EADD", "#303030")
FIELD_EDGE: Color = ("#DFD1BD", "#414141")
# The outline that marks a list or table as one box on a card.
LIST_EDGE: Color = ("#BFA181", "#5A5A5A")
# Inside a text table: hairlines that group without boxing, a stronger rule
# between its sections, and a faint band behind alternate rows to guide the eye.
TABLE_RULE: Color = FIELD_EDGE
SECTION_RULE: Color = ("#BFA181", "#756555")
TABLE_BAND: Color = ("#FBF2E1", "#2B2B2B")
ACCENT: Color = ("#FFD06A", "#F1BD62")
ACCENT_TEXT: Color = (INK[0], "#211B12")
# The chosen one of several tiles, where solid gold would drown the artwork.
ACCENT_SOFT: Color = BUTTER
FEEDBACK_FILL: Color = ("#FFF0C2", "#443822")
DANGER: Color = ("#D90000", "#DF8B84")
DANGER_TEXT: Color = ("#FFFFFF", "#221817")
# A filled button keeps its text colour on rollover, so its rollover is a
# deeper shade of its own fill rather than a different colour.
ACCENT_HOVER: Color = ("#F2B544", "#D9A64D")
DANGER_HOVER: Color = ("#A80000", "#CC7972")
# Attention remains distinct from the gold selection accent.
WARNING: Color = ("#A64B09", "#E8A66D")
WARNING_HOVER: Color = ("#8A3D05", "#D1905A")
# Outcomes and categories in text on a card.
SUCCESS: Color = ("#2F6B35", "#88C99C")
INFO: Color = ("#2B5C8F", "#A0BDE6")
# Native drop-down menus keep one text colour, so dark mode cannot use the
# accent rollover without putting light text on it; the same applies to arrows.
MENU_HOVER: Color = (ACCENT[0], "#515151")
CHECKBOX_HOVER: Color = ("#805332", "#887565")
# The caption strip is reversed, cream on the outlines' brown, and keeps that brown
# in dark mode, where it sets the strip apart from the charcoal cards.
CAPTION: Color = (INK[0], INK[0])
CAPTION_TEXT: Color = (SURFACE[0], "#F3E6D8")
CAPTION_EDGE: Color = (INK[0], PANEL_EDGE[1])

# The paper's dot spacing and the margins and gutters between cards, logical pixels.
DOT_STEP = 16
OUTER_PAD = 12
GUTTER = 12
ISLAND_PAD = 14
BORDER = 1
CARD_RADIUS = 14
CARD_STROKE = 2
CARD_SHADOW = 3
# How far a rectangular widget must stay inside a card for the rounded corners,
# their outline and the shadow to show around it.
CARD_INSET = 7
PILL_STROKE = 1.5
PILL_SHADOW = 2
# Entries, menus, text boxes and lists: rounded, but not as much as a card.
FIELD_RADIUS = 9
# Room between neighbouring tabs, so each reads as its own target.
TAB_GAP = 2
# Every scroll thumb: a thin bar, never shorter than a grabbable length.
SCROLL_THUMB = 4
SCROLL_THUMB_MIN = 24


def display_font(size: int) -> ctk.CTkFont:
    """The site's display face on Windows, retaining CTk's fallback elsewhere."""

    import customtkinter as ctk

    if sys.platform == "win32":
        return ctk.CTkFont(family="Segoe UI Black", size=size)
    return ctk.CTkFont(size=size, weight="bold")


def checkbox_options() -> dict[str, Any]:
    """Rounded ink checkbox that warms up on rollover."""

    return {
        "corner_radius": 5, "border_width": 2, "checkbox_width": 18, "checkbox_height": 18,
        "bg_color": SURFACE, "fg_color": INK, "hover_color": CHECKBOX_HOVER,
        "border_color": CONTROL_EDGE, "checkmark_color": SURFACE, "text_color": INK,
        "text_color_disabled": DISABLED,
    }


def radio_options() -> dict[str, Any]:
    """Radio buttons as large and as dark as the check boxes beside them."""

    return {
        "radiobutton_width": 18, "radiobutton_height": 18, "border_width_unchecked": 2,
        "border_width_checked": 5, "fg_color": INK, "hover_color": CHECKBOX_HOVER,
        "border_color": CONTROL_EDGE, "text_color": INK, "text_color_disabled": DISABLED,
    }


def meter_options() -> dict[str, Any]:
    """Outlined level meter; the copper fill is the page's live colour splash."""

    return {
        "corner_radius": 6, "border_width": 1, "height": 12, "bg_color": SURFACE,
        "fg_color": FIELD, "border_color": CONTROL_EDGE, "progress_color": COPPER,
    }


def option_menu_options() -> dict[str, Any]:
    return {
        "corner_radius": FIELD_RADIUS, "bg_color": SURFACE, "fg_color": FIELD,
        "button_color": FIELD_EDGE, "button_hover_color": MENU_HOVER, "text_color": INK,
        # Still readable on the field: a disabled menu names the choice in force.
        "text_color_disabled": ("#76685D", "#A6A6A6"),
        "dropdown_fg_color": SURFACE, "dropdown_hover_color": MENU_HOVER,
        "dropdown_text_color": INK,
    }


def scrollbar_options(track: Color, gutter: int = OUTER_PAD) -> dict[str, Any]:
    """A thin LayoutScrollbar filling a ``gutter``-wide column.

    The thumb is SCROLL_THUMB wide and centred, on a track painted ``track``,
    and disappears while everything fits.
    """

    spacing = max(1, (gutter - SCROLL_THUMB) // 2)
    return {
        # CTk insets the thumb by its corner radius; an equal border spacing
        # leaves no inner radius, so the thin thumb keeps its full width.
        "corner_radius": spacing, "border_spacing": spacing,
        "width": SCROLL_THUMB + 2 * spacing, "minimum_pixel_length": SCROLL_THUMB_MIN,
        "fg_color": track, "button_color": SCROLL_COLOR, "button_hover_color": INK,
        "autohide": True,
    }


def install_ctk_theme() -> None:
    """Make every CTk widget wear this palette by default; explicit options still win.

    CTk reads its theme when each widget is created, so this must run before the
    first window. Running it again changes nothing.
    """

    import customtkinter as ctk

    def pair(color: Color) -> list[str]:
        return list(color)

    def plain(options: dict[str, Any], *without: str) -> dict[str, Any]:
        return {key: pair(value) if isinstance(value, tuple) else value
                for key, value in options.items() if key not in {*without, "bg_color"}}

    menu = option_menu_options()
    text_field = {"corner_radius": FIELD_RADIUS, "border_width": BORDER, "fg_color": pair(SURFACE),
                  "border_color": pair(CONTROL_EDGE), "text_color": pair(INK)}
    theme = ctk.ThemeManager.theme
    updates: dict[str, dict[str, Any]] = {
        "CTk": {"fg_color": pair(PAPER)},
        "CTkToplevel": {"fg_color": pair(PAPER)},
        "CTkFrame": {"corner_radius": 0, "border_width": 0, "fg_color": pair(SURFACE),
                     "top_fg_color": pair(SURFACE), "border_color": pair(PANEL_EDGE)},
        "CTkButton": {"corner_radius": FIELD_RADIUS, "border_width": BORDER,
                      "fg_color": pair(SURFACE), "hover_color": pair(MENU_HOVER),
                      "text_color": pair(INK), "border_color": pair(CONTROL_EDGE),
                      "text_color_disabled": pair(DISABLED)},
        "CTkLabel": {"text_color": pair(INK)},
        "CTkEntry": {**text_field, "placeholder_text_color": pair(DIM)},
        "CTkCheckBox": plain(checkbox_options(), "checkbox_width", "checkbox_height"),
        "CTkRadioButton": {"fg_color": pair(INK), "border_color": pair(CONTROL_EDGE),
                           "hover_color": pair(CHECKBOX_HOVER), "text_color": pair(INK),
                           "text_color_disabled": pair(DISABLED)},
        "CTkProgressBar": plain(meter_options(), "height"),
        "CTkOptionMenu": {key: value for key, value in plain(menu).items()
                          if not key.startswith("dropdown_")},
        "CTkScrollbar": {"corner_radius": 0, "button_color": pair(SCROLL_COLOR),
                         "button_hover_color": pair(INK)},
        "CTkTextbox": {**text_field, "scrollbar_button_color": pair(SCROLL_COLOR),
                       "scrollbar_button_hover_color": pair(INK)},
        "CTkScrollableFrame": {"label_fg_color": pair(FIELD)},
        "DropdownMenu": {key: pair(menu[f"dropdown_{key}"])
                         for key in ("fg_color", "hover_color", "text_color")},
    }
    for widget, values in updates.items():
        theme.setdefault(widget, {}).update(values)
