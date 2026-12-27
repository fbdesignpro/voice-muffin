# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Small ctypes-owned Uniscribe adapter for chooser prose."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from typing import Any

from voice_muffin.platform.correction_text import (
    Utf16IndexMap,
    build_utf16_index_map,
    grapheme_boundaries,
)

SSA_CLIP = 0x0004
SSA_FIT = 0x0008
SSA_FALLBACK = 0x0020
SSA_BREAK = 0x0040
SSA_GLYPHS = 0x0080
UNISCRIBE_CHOOSER_FLAGS = SSA_GLYPHS | SSA_FALLBACK | SSA_BREAK


@dataclass(frozen=True)
class ScriptSize:
    width: int
    height: int


class UniscribeAnalysis:
    """One retained SCRIPT_STRING_ANALYSIS, freed on its creating UI thread."""

    def __init__(
        self,
        api: UniscribeApi,
        handle: ctypes.c_void_p,
        text: str,
        index_map: Utf16IndexMap,
    ) -> None:
        self._api = api
        self._handle = handle
        self.text = text
        self.index_map = index_map
        self._closed = False

    @property
    def size(self) -> ScriptSize:
        self._ensure_open()
        pointer = self._api.script_string_p_size(self._handle)
        if not pointer:
            raise OSError("ScriptString_pSize returned no metrics")
        value = pointer.contents
        return ScriptSize(max(0, int(value.cx)), max(0, int(value.cy)))

    @property
    def fitted_utf16_units(self) -> int | None:
        self._ensure_open()
        pointer = self._api.script_string_pc_out_chars(self._handle)
        return None if not pointer else max(0, int(pointer.contents.value))

    @property
    def log_attributes(self) -> tuple[int, ...]:
        self._ensure_open()
        length = self.index_map.python_to_utf16[-1]
        if length == 0:
            return ()
        pointer = self._api.script_string_p_log_attr(self._handle)
        if not pointer:
            return ()
        return tuple(int(pointer[index]) for index in range(length))

    def draw(
        self,
        hdc: int,
        x: int,
        y: int,
        *,
        clip_rect: wintypes.RECT | None = None,
        selection_utf16: tuple[int, int] | None = None,
    ) -> None:
        self._ensure_open()
        if selection_utf16 is None:
            selection_start = selection_end = 0
        else:
            selection_start, selection_end = selection_utf16
        result = self._api.script_string_out(
            self._handle,
            x,
            y,
            0,
            None if clip_rect is None else ctypes.byref(clip_rect),
            selection_start,
            selection_end,
            False,
        )
        _check_hresult(result, "ScriptStringOut")

    def x_for_utf16(self, offset: int, *, trailing: bool = False) -> int:
        self._ensure_open()
        maximum = self.index_map.python_to_utf16[-1]
        if type(offset) is not int or not 0 <= offset <= maximum:
            raise ValueError("Uniscribe character position is outside the line")
        x = ctypes.c_int()
        result = self._api.script_string_cp_to_x(
            self._handle,
            offset,
            bool(trailing),
            ctypes.byref(x),
        )
        _check_hresult(result, "ScriptStringCPtoX")
        return int(x.value)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        handle = ctypes.c_void_p(self._handle.value)
        self._handle = ctypes.c_void_p()
        result = self._api.script_string_free(ctypes.byref(handle))
        _check_hresult(result, "ScriptStringFree")

    def _ensure_open(self) -> None:
        if self._closed or not self._handle.value:
            raise RuntimeError("Uniscribe analysis is closed")


@dataclass(frozen=True)
class ShapedLine:
    python_span: tuple[int, int]
    utf16_span: tuple[int, int]
    analysis: UniscribeAnalysis | None
    size: ScriptSize


@dataclass(frozen=True)
class ShapedParagraph:
    text: str
    lines: tuple[ShapedLine, ...]

    def close(self) -> None:
        failure: Exception | None = None
        for line in self.lines:
            if line.analysis is not None:
                try:
                    line.analysis.close()
                except Exception as error:  # noqa: BLE001
                    if failure is None:
                        failure = error
        if failure is not None:
            raise failure


class UniscribeApi:
    """Configured usp10 exports, injectable for deterministic tests."""

    def __init__(self, library: Any | None = None) -> None:
        if library is None:
            win_dll = getattr(ctypes, "WinDLL", None)
            if win_dll is None:
                raise OSError("ctypes.WinDLL is unavailable on this platform")
            library = win_dll("usp10", use_last_error=True)
        self.script_string_analyse = library.ScriptStringAnalyse
        self.script_string_out = library.ScriptStringOut
        self.script_string_p_size = library.ScriptString_pSize
        self.script_string_p_log_attr = library.ScriptString_pLogAttr
        self.script_string_pc_out_chars = library.ScriptString_pcOutChars
        self.script_string_cp_to_x = library.ScriptStringCPtoX
        self.script_string_free = library.ScriptStringFree
        self._configure()

    def _configure(self) -> None:
        self.script_string_analyse.argtypes = (
            wintypes.HDC,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.DWORD,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )
        self.script_string_analyse.restype = ctypes.c_long
        self.script_string_out.argtypes = (
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.UINT,
            wintypes.LPRECT,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.BOOL,
        )
        self.script_string_out.restype = ctypes.c_long
        self.script_string_p_size.argtypes = (ctypes.c_void_p,)
        self.script_string_p_size.restype = ctypes.POINTER(wintypes.SIZE)
        self.script_string_p_log_attr.argtypes = (ctypes.c_void_p,)
        self.script_string_p_log_attr.restype = ctypes.POINTER(ctypes.c_ubyte)
        self.script_string_pc_out_chars.argtypes = (ctypes.c_void_p,)
        self.script_string_pc_out_chars.restype = ctypes.POINTER(ctypes.c_int)
        self.script_string_cp_to_x.argtypes = (
            ctypes.c_void_p,
            ctypes.c_int,
            wintypes.BOOL,
            ctypes.POINTER(ctypes.c_int),
        )
        self.script_string_cp_to_x.restype = ctypes.c_long
        self.script_string_free.argtypes = (ctypes.POINTER(ctypes.c_void_p),)
        self.script_string_free.restype = ctypes.c_long


class UniscribeTextShaper:
    def __init__(self, api: UniscribeApi | None = None) -> None:
        self._api = api or UniscribeApi()

    def analyse(
        self,
        hdc: int,
        text: str,
        *,
        requested_width: int = 0,
        flags: int = UNISCRIBE_CHOOSER_FLAGS,
    ) -> UniscribeAnalysis:
        if not isinstance(text, str) or not text:
            raise ValueError("Uniscribe analysis requires nonempty text")
        if type(requested_width) is not int or requested_width < 0:
            raise ValueError("Uniscribe requested width must be non-negative")
        index_map = build_utf16_index_map(text)
        utf16_units = index_map.python_to_utf16[-1]
        buffer = ctypes.create_unicode_buffer(text)
        handle = ctypes.c_void_p()
        result = self._api.script_string_analyse(
            hdc,
            ctypes.cast(buffer, ctypes.c_void_p),
            utf16_units,
            0,
            -1,
            flags,
            requested_width,
            None,
            None,
            None,
            None,
            None,
            ctypes.byref(handle),
        )
        try:
            _check_hresult(result, "ScriptStringAnalyse")
        except BaseException:
            if handle.value:
                self._api.script_string_free(ctypes.byref(handle))
            raise
        if not handle.value:
            raise OSError("ScriptStringAnalyse returned no analysis")
        return UniscribeAnalysis(self._api, handle, text, index_map)

    def wrap(self, hdc: int, text: str, max_width: int) -> ShapedParagraph:
        """Shape complete grapheme-safe lines; no suffix is silently clipped."""

        if type(max_width) is not int or max_width <= 0:
            raise ValueError("Uniscribe wrap width must be positive")
        if not text:
            return ShapedParagraph(text, (ShapedLine((0, 0), (0, 0), None, ScriptSize(0, 0)),))
        whole = self.analyse(hdc, text)
        try:
            legal_breaks = _legal_python_breaks(whole)
        finally:
            whole.close()
        boundaries = grapheme_boundaries(text)
        index_map = build_utf16_index_map(text)
        lines: list[ShapedLine] = []
        start = 0
        try:
            while start < len(text):
                remaining = text[start:]
                full = self.analyse(hdc, remaining)
                if full.size.width <= max_width:
                    end = len(text)
                    analysis = full
                else:
                    full.close()
                    candidates = tuple(boundary for boundary in boundaries if boundary > start)
                    fitting = self._largest_fitting_boundary(
                        hdc,
                        text,
                        start,
                        candidates,
                        max_width,
                    )
                    if fitting is None:
                        raise ValueError("cluster_exceeds_viewport")
                    preferred = tuple(
                        boundary
                        for boundary in legal_breaks
                        if start < boundary <= fitting
                    )
                    end = preferred[-1] if preferred else fitting
                    analysis = self.analyse(hdc, text[start:end])
                lines.append(
                    ShapedLine(
                        (start, end),
                        (index_map.to_utf16(start), index_map.to_utf16(end)),
                        analysis,
                        analysis.size,
                    )
                )
                start = end
        except BaseException:
            for line in lines:
                if line.analysis is not None:
                    line.analysis.close()
            raise
        return ShapedParagraph(text, tuple(lines))

    def _largest_fitting_boundary(
        self,
        hdc: int,
        text: str,
        start: int,
        candidates: tuple[int, ...],
        max_width: int,
    ) -> int | None:
        low, high = 0, len(candidates) - 1
        best: int | None = None
        while low <= high:
            middle = (low + high) // 2
            end = candidates[middle]
            trial = self.analyse(hdc, text[start:end])
            try:
                fits = trial.size.width <= max_width
            finally:
                trial.close()
            if fits:
                best = end
                low = middle + 1
            else:
                high = middle - 1
        return best


def _legal_python_breaks(analysis: UniscribeAnalysis) -> tuple[int, ...]:
    """Intersect native character stops/soft breaks with grapheme boundaries."""

    boundaries = set(grapheme_boundaries(analysis.text))
    result: list[int] = []
    attributes_by_unit = analysis.log_attributes
    for utf16_offset in range(1, len(attributes_by_unit)):
        attributes = attributes_by_unit[utf16_offset]
        # SCRIPT_LOGATTR bit fields: soft break 0x01, whitespace 0x02,
        # character stop 0x04. Each entry describes the boundary before its unit.
        if not attributes & 0x04 or not attributes & 0x03:
            continue
        try:
            python_offset = analysis.index_map.to_python(utf16_offset)
        except ValueError:
            continue
        if python_offset in boundaries:
            result.append(python_offset)
    return tuple(result)


def _check_hresult(value: object, operation: str) -> None:
    raw = getattr(value, "value", value)
    if not isinstance(raw, int):
        raise TypeError(f"{operation} returned a non-integer HRESULT")
    result = ctypes.c_int32(raw).value
    if result < 0:
        raise OSError(f"{operation} failed with HRESULT 0x{result & 0xFFFFFFFF:08X}")


__all__ = [
    "SSA_BREAK",
    "SSA_CLIP",
    "SSA_FALLBACK",
    "SSA_FIT",
    "SSA_GLYPHS",
    "UNISCRIBE_CHOOSER_FLAGS",
    "ScriptSize",
    "ShapedLine",
    "ShapedParagraph",
    "UniscribeAnalysis",
    "UniscribeApi",
    "UniscribeTextShaper",
]
