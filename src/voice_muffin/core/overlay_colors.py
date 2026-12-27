# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared color choices for the independently configured Grid and Show labels."""

from dataclasses import dataclass


@dataclass(frozen=True)
class LabelColors:
    title: str
    background: int | None
    foreground: int = 0xFFFFFF
    outline: int | None = None


# Default keeps the authored Grid colors and Show artwork, including custom PNGs.
LABEL_COLORS = {
    "default": LabelColors("Default", None),
    "black": LabelColors("Black", 0x000000),
    "white_outline": LabelColors("White outline", 0xFFFFFF, 0x000000, 0x000000),
    "dark_purple": LabelColors("Dark purple", 0x36075A),
}


def validate_label_style(value: str, section: str) -> None:
    if not isinstance(value, str) or value not in LABEL_COLORS:
        raise ValueError(f"{section}.label_style must be one of {', '.join(LABEL_COLORS)}")
