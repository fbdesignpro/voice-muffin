# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Bundled GUI typography, independent of the native overlay fonts."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .assets import locate_gui_asset

if TYPE_CHECKING:
    import customtkinter as ctk

# Inter without its TrueType hinting, under its own family name; see
# devtools/prepare_fonts.py. GDI's hinted Inter stretches small capitals,
# and an installed Inter would win over a private font of the same name.
GUI_FONT_FAMILY = "Inter VM"
_MEDIUM_FAMILY = "Inter VM Medium"
_HEADING_FAMILY = "Inter VM SemiBold"


@dataclass(frozen=True)
class GuiFontFace:
    filename: Path
    family: str
    weight: int
    bold: bool = False
    italic: bool = False


# Tk accepts only normal/bold. Inter's static medium and semibold faces expose
# separate legacy family names, so we can request those real weights directly.
GUI_FONT_FACES = (
    GuiFontFace(Path("fonts/InterVM-Regular.ttf"), GUI_FONT_FAMILY, 400),
    GuiFontFace(Path("fonts/InterVM-Medium.ttf"), _MEDIUM_FAMILY, 500),
    GuiFontFace(Path("fonts/InterVM-SemiBold.ttf"), _HEADING_FAMILY, 600),
    GuiFontFace(Path("fonts/InterVM-Bold.ttf"), GUI_FONT_FAMILY, 700, bold=True),
    GuiFontFace(Path("fonts/InterVM-Italic.ttf"), GUI_FONT_FAMILY, 400, italic=True),
    GuiFontFace(Path("fonts/InterVM-BoldItalic.ttf"), GUI_FONT_FAMILY, 700, bold=True, italic=True),
)
GUI_FONT_ASSETS = (
    *(face.filename for face in GUI_FONT_FACES),
    Path("fonts/Inter-LICENSE.txt"),
    Path("fonts/Inter-SOURCE.txt"),
)


def locate_gui_font_asset(relative: Path) -> Path:
    """Resolve the shipped asset in a checkout, installed wheel, or portable bundle."""
    if relative not in GUI_FONT_ASSETS:
        raise ValueError(f"unknown GUI font asset: {relative}")
    path = locate_gui_asset(relative)
    if path is None:
        raise FileNotFoundError(f"gui_font_asset_not_found: {relative.as_posix()}")
    return path


def register_and_verify_gui_fonts() -> list[dict[str, object]]:
    """Register every face before verifying GDI's physical weight selection."""
    from voice_muffin.platform.windows.gui_fonts import register_gui_font, selected_gui_font

    paths = [locate_gui_font_asset(face.filename) for face in GUI_FONT_FACES]
    for path in paths:
        register_gui_font(path)

    evidence: list[dict[str, object]] = []
    for face, path in zip(GUI_FONT_FACES, paths, strict=True):
        family, weight, italic = selected_gui_font(face.family, bold=face.bold, italic=face.italic)
        if (
            family.casefold() != face.family.casefold()
            or weight != face.weight
            or italic != face.italic
        ):
            raise RuntimeError(
                f"gui_font_mismatch: asset={path} expected={face.family!r}/{face.weight} "
                f"italic={face.italic} actual={family!r}/{weight} italic={italic}"
            )
        evidence.append({
            "asset": str(path), "family": family, "weight": weight, "italic": italic,
        })
    return evidence


def initialize_gui_fonts(root: Any) -> list[dict[str, object]]:
    """Set Inter before building widgets, only after the platform and Tk select it."""
    import tkinter.font

    import customtkinter as ctk

    # Native private-font registration is implemented for the Windows GUI first.
    # Other platforms retain their CTk font without installing anything globally.
    if sys.platform != "win32":
        return []
    evidence = register_and_verify_gui_fonts()
    for face in GUI_FONT_FACES:
        font = tkinter.font.Font(
            root=root, family=face.family, size=-16,
            weight="bold" if face.bold else "normal",
            slant="italic" if face.italic else "roman",
        )
        actual = str(font.actual("family"))
        if actual.casefold() != face.family.casefold():
            raise RuntimeError(
                f"gui_font_tk_mismatch: asset={face.filename} "
                f"expected={face.family!r} actual={actual!r}"
            )
    ctk.ThemeManager.theme["CTkFont"]["family"] = GUI_FONT_FAMILY
    return evidence


def heading_font(size: int) -> ctk.CTkFont:
    """Use a true semibold for prominent text; retain bold on the fallback theme."""
    import customtkinter as ctk

    if ctk.ThemeManager.theme["CTkFont"]["family"] == GUI_FONT_FAMILY:
        return ctk.CTkFont(family=_HEADING_FAMILY, size=size, weight="normal")
    return ctk.CTkFont(size=size, weight="bold")


# Inter's capitals and lowercase as fractions of its em: 1490 and 1118 of 2048 units.
_CAP_HEIGHT = 1490 / 2048
_X_HEIGHT = 1118 / 2048
# A letter height rounded up by less than this does not read as stretched.
_STRETCH_TOLERANCE = 1.01


def unstretched_pixel_size(size: float, scaling: float) -> int:
    """The pixel size near ``size * scaling`` at which GDI draws Inter no taller than it is.

    GDI smooths text only horizontally, so capitals and the x-height snap to whole
    pixels while widths stay true: where either rounds up, small text looks
    vertically stretched (Ctrl+Alt+M at 14 px has an 8 px x-height for 7.6).
    """

    ideal = size * scaling

    def stretch(pixels: int) -> float:
        return max(round(ratio * pixels) / (ratio * pixels) for ratio in (_CAP_HEIGHT, _X_HEIGHT))

    # Unstretched sizes all rank alike, so the nearest of them wins.
    candidates = range(max(1, math.floor(ideal) - 1), math.ceil(ideal) + 2)
    return min(candidates, key=lambda pixels: (max(stretch(pixels), _STRETCH_TOLERANCE), abs(pixels - ideal)))


def medium_font() -> ctk.CTkFont:
    """Use real medium for navigation without changing its logical font size."""
    import customtkinter as ctk

    if ctk.ThemeManager.theme["CTkFont"]["family"] == GUI_FONT_FAMILY:
        return ctk.CTkFont(family=_MEDIUM_FAMILY, weight="normal")
    return ctk.CTkFont()
