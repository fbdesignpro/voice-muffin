# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Process-private Windows fonts and verification of the selected physical face."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from functools import cache
from pathlib import Path
from typing import Any

_FR_PRIVATE = 0x10
_DEFAULT_CHARSET = 1
_OS2_TABLE = int.from_bytes(b"OS/2", "little")


@cache
def _gdi() -> Any:
    win_dll = getattr(ctypes, "WinDLL", None)
    if win_dll is None:
        raise OSError("gui_font_registration_unavailable")
    gdi = win_dll("gdi32", use_last_error=True)
    gdi.AddFontResourceExW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.LPVOID]
    gdi.AddFontResourceExW.restype = ctypes.c_int
    gdi.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi.CreateCompatibleDC.restype = wintypes.HDC
    gdi.CreateFontW.argtypes = [ctypes.c_int] * 5 + [wintypes.DWORD] * 8 + [wintypes.LPCWSTR]
    gdi.CreateFontW.restype = wintypes.HFONT
    gdi.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi.SelectObject.restype = wintypes.HGDIOBJ
    gdi.GetTextFaceW.argtypes = [wintypes.HDC, ctypes.c_int, wintypes.LPWSTR]
    gdi.GetTextFaceW.restype = ctypes.c_int
    gdi.GetFontData.argtypes = [
        wintypes.HDC, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
    ]
    gdi.GetFontData.restype = wintypes.DWORD
    gdi.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi.DeleteDC.argtypes = [wintypes.HDC]
    return gdi


@cache
def register_gui_font(path: Path) -> None:
    # Tk needs to enumerate the faces. Keep them private, but not FR_NOT_ENUM.
    # Registration lasts until process exit, including across rebuilt Tk windows.
    if _gdi().AddFontResourceExW(str(path), _FR_PRIVATE, None) <= 0:
        raise OSError(f"gui_font_registration_failed: {path}")


def selected_gui_font(family: str, *, bold: bool, italic: bool) -> tuple[str, int, bool]:
    """Return GDI's selected family and the underlying font file's real style."""
    gdi = _gdi()
    dc = gdi.CreateCompatibleDC(None)
    if not dc:
        raise OSError("gui_font_create_dc_failed")
    font = None
    previous = None
    try:
        font = gdi.CreateFontW(
            -16, 0, 0, 0, 700 if bold else 400, int(italic), 0, 0,
            _DEFAULT_CHARSET, 0, 0, 0, 0, family,
        )
        if not font:
            raise OSError(f"gui_font_create_failed: {family}")
        previous = gdi.SelectObject(dc, font)
        if not previous:
            raise OSError(f"gui_font_select_failed: {family}")
        face = ctypes.create_unicode_buffer(128)
        if not gdi.GetTextFaceW(dc, len(face), face):
            raise OSError(f"gui_font_face_query_failed: {family}")
        # GetTextMetrics reports simulated bold as bold; the OpenType OS/2
        # usWeightClass and fsSelection identify the actual selected font.
        table = ctypes.create_string_buffer(64)
        if gdi.GetFontData(dc, _OS2_TABLE, 0, table, len(table)) != len(table):
            raise OSError(f"gui_font_style_query_failed: {family}")
        weight = int.from_bytes(table.raw[4:6], "big")
        italic_selected = bool(int.from_bytes(table.raw[62:64], "big") & 1)
        return face.value, weight, italic_selected
    finally:
        if previous:
            gdi.SelectObject(dc, previous)
        if font:
            gdi.DeleteObject(font)
        gdi.DeleteDC(dc)
