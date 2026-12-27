# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

from voice_muffin.devtools.build_release import _FONT_FILES
from voice_muffin.gui import fonts


def test_shipped_font_faces_match_their_release_provenance() -> None:
    source = fonts.locate_gui_font_asset(Path("fonts/Inter-SOURCE.txt")).read_text(
        encoding="utf-8"
    )
    for face in fonts.GUI_FONT_FACES:
        path = fonts.locate_gui_font_asset(face.filename)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert (
            f"Imported filename: {face.filename.as_posix()}\n"
            f"Imported byte size: {path.stat().st_size}\n"
            f"Imported SHA-256: {digest}"
        ) in source
    assert fonts.locate_gui_font_asset(Path("fonts/Inter-LICENSE.txt")).is_file()
    assert set(fonts.GUI_FONT_ASSETS) <= set(_FONT_FILES)


def test_shipped_font_faces_carry_no_truetype_hinting() -> None:
    # GDI follows Inter's hinting by rounding small capitals up (13 px text got
    # 11 px capitals), which made labels look stretched on 100% displays.
    for face in fonts.GUI_FONT_FACES:
        data = fonts.locate_gui_font_asset(face.filename).read_bytes()
        count = int.from_bytes(data[4:6], "big")
        tables = {data[12 + 16 * index:16 + 16 * index] for index in range(count)}
        assert tables.isdisjoint({b"fpgm", b"prep", b"cvt "}), face.filename


def test_letter_height_proportions_are_the_shipped_fonts_own() -> None:
    data = fonts.locate_gui_font_asset(fonts.GUI_FONT_FACES[0].filename).read_bytes()
    count = int.from_bytes(data[4:6], "big")
    offsets = {
        data[12 + 16 * index:16 + 16 * index]: int.from_bytes(data[20 + 16 * index:24 + 16 * index], "big")
        for index in range(count)
    }
    units = int.from_bytes(data[offsets[b"head"] + 18:offsets[b"head"] + 20], "big")
    os2 = offsets[b"OS/2"]
    assert int.from_bytes(data[os2 + 86:os2 + 88], "big") / units == fonts._X_HEIGHT
    assert int.from_bytes(data[os2 + 88:os2 + 90], "big") / units == fonts._CAP_HEIGHT


@pytest.mark.parametrize("scaling", [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0])
def test_small_text_gets_a_pixel_size_gdi_does_not_draw_taller(scaling: float) -> None:
    # GDI draws capitals and the x-height in whole pixels (measured on Windows:
    # Inter VM at 14 px has an 8 px x-height where the font's shape gives 7.6).
    def stretch(pixels: int) -> float:
        return max(round(ratio * pixels) / (ratio * pixels) for ratio in (fonts._CAP_HEIGHT, fonts._X_HEIGHT))

    for size in range(8, 15):
        ideal = size * scaling
        pixels = fonts.unstretched_pixel_size(size, scaling)
        assert abs(pixels - ideal) <= 2
        # Never taller than plain rounding draws it; some small sizes have no better.
        assert stretch(pixels) <= max(stretch(round(ideal)), 1.01), (size, pixels)
    # The measured cases: 13.5 px rounded to 14, and 9 px with 7 px capitals for 6.5.
    assert stretch(fonts.unstretched_pixel_size(9, scaling)) <= 1.01


def test_frozen_font_lookup_is_relative_to_executable_not_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    relative = fonts.GUI_FONT_FACES[0].filename
    bundle = tmp_path / "bundle"
    packaged = bundle / relative
    packaged.parent.mkdir(parents=True)
    packaged.write_bytes(b"packaged")
    elsewhere = tmp_path / "elsewhere"
    unrelated_file = elsewhere / relative
    unrelated_file.parent.mkdir(parents=True)
    unrelated_file.write_bytes(b"unrelated")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(bundle / "VoiceMuffin.exe"))
    monkeypatch.chdir(elsewhere)
    assert fonts.locate_gui_font_asset(relative) == packaged.resolve()
    packaged.unlink()
    with pytest.raises(FileNotFoundError, match="gui_font_asset_not_found"):
        fonts.locate_gui_font_asset(relative)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows native font registration")
def test_windows_selects_the_shipped_real_font_weights() -> None:
    evidence = fonts.register_and_verify_gui_fonts()
    assert [(item["family"], item["weight"], item["italic"]) for item in evidence] == [
        (face.family, face.weight, face.italic) for face in fonts.GUI_FONT_FACES
    ]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows native font registration")
def test_gui_font_is_inherited_by_tk_and_customtkinter_widgets() -> None:
    # The separate interpreter avoids leaking Tk and CTk font state into other tests.
    probe = """
import customtkinter as ctk
from tkinter import TclError, font
from voice_muffin.gui.fonts import (
    GUI_FONT_FAMILY, heading_font, initialize_gui_fonts, medium_font,
)
from voice_muffin.gui.manager.widgets import native_font
from voice_muffin.gui.plain_widgets import PlainLabel, RichText

try:
    root = ctk.CTk()
except TclError as exc:
    print("TK_SKIP:", exc)
    raise SystemExit(0)
root.withdraw()
try:
    assert initialize_gui_fonts(root)
    default = ctk.CTkFont()
    assert default.actual("family") == GUI_FONT_FAMILY
    assert ctk.CTkFont(weight="bold").actual("family") == GUI_FONT_FAMILY
    assert ctk.CTkButton(root, text="Example").cget("font").actual("family") == GUI_FONT_FAMILY
    assert PlainLabel(root, text="Example").cget("font").actual("family") == GUI_FONT_FAMILY
    assert RichText(root).font(13)[0] == GUI_FONT_FAMILY
    assert native_font(1.25, size=14) == (GUI_FONT_FAMILY, -round(14 * 1.25))
    heading = heading_font(17)
    assert heading.actual("family") == "Inter VM SemiBold"
    assert heading.cget("size") == 17
    assert medium_font().actual("family") == "Inter VM Medium"
    for scale in (1, 1.25, 1.5, 2):
        scaled = heading.create_scaled_tuple(scale)
        assert scaled[1] == round(-17 * scale)
        assert font.Font(root, font=scaled).actual("family") == "Inter VM SemiBold"
finally:
    root.destroy()
"""
    completed = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, timeout=60, check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    if completed.stdout.startswith("TK_SKIP:"):
        pytest.skip(completed.stdout)
