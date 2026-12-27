# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared artwork and data files for the GUI."""

from __future__ import annotations

import sys
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from PIL import Image

# The browser resolves the mascot relative to the offline HTML page.
REFERENCE_SHEET_PATH = Path("manual/reference-sheet.html")
REFERENCE_SHEET_ASSETS = (REFERENCE_SHEET_PATH, REFERENCE_SHEET_PATH.parent / "assets/muffin.png")


def locate_gui_asset(relative: Path) -> Path | None:
    """Resolve a shipped file in a portable bundle, checkout, or installed wheel."""
    if getattr(sys, "frozen", False):
        candidate = Path(sys.executable).resolve().parent / relative
        return candidate.resolve() if candidate.is_file() else None
    module = Path(__file__).resolve()
    for root in (module.parents[2], module.parents[3]):
        candidate = root / relative
        if candidate.is_file():
            return candidate.resolve()
    # Wheel data_files can live outside site-packages, under the install prefix.
    try:
        installed = distribution("voice-muffin")
    except PackageNotFoundError:
        return None
    for entry in installed.files or ():
        if entry.parts[-len(relative.parts):] == relative.parts:
            candidate = Path(str(installed.locate_file(entry)))
            if candidate.is_file():
                return candidate.resolve()
    return None


def application_icon_path() -> Path:
    # The Windows installer also uses this icon, next to the executable.
    relative = (Path("VoiceMuffin.ico") if getattr(sys, "frozen", False)
                else Path("packaging/windows/VoiceMuffin.ico"))
    path = locate_gui_asset(relative)
    if path is None:
        raise FileNotFoundError(f"gui_icon_not_found: {relative.as_posix()}")
    return path


def muffin_image(size: int) -> Image.Image:
    """Scale the largest icon frame to the widget's physical pixel size."""
    from PIL import Image

    with Image.open(application_icon_path()) as icon:
        return icon.convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)


def set_window_icon(window: Any) -> None:
    if sys.platform == "win32":
        # CTk schedules its own icon on each window unless iconbitmap is called.
        window.iconbitmap(str(application_icon_path()))
    else:
        from PIL import ImageTk

        window.iconphoto(False, ImageTk.PhotoImage(muffin_image(128), master=window))
