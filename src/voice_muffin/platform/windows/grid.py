# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Monitor-DPI discovery and full-frame GDI grid drawing; no desktop capture."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass

from voice_muffin.context.model import Rect
from voice_muffin.core.grid import GridDisplay, GridLayout
from voice_muffin.platform.grid import GridStyle
from voice_muffin.platform.grid_labels import place_grid_labels
from voice_muffin.platform.grid_text import GridTextRasterizer
from voice_muffin.platform.windows.layered_window import (
    _BITMAPINFO,
    _BITMAPINFOHEADER,
    _BLENDFUNCTION,
    _POINT,
    _SIZE,
    _WINFUNCTYPE,
    LayeredWindowHost,
    _handle_value,
    _win_error,
)


class _MONITORINFOEX(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD),
                ("szDevice", wintypes.WCHAR * 32)]


_MONITORENUMPROC = _WINFUNCTYPE(wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC,
                              ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)


@dataclass
class _NativeFrame:
    dc: int
    bitmap: int
    previous_bitmap: int
    bits: int
    width: int
    height: int


class CtypesGridBindings(LayeredWindowHost):
    def __init__(self) -> None:
        win_dll = getattr(ctypes, "WinDLL", None)
        if win_dll is None:
            raise OSError("Windows grid rendering is unavailable")
        super().__init__(win_dll("user32", use_last_error=True),
                         win_dll("gdi32", use_last_error=True), win_dll,
                         title="Voice Muffin Grid")
        self._probe = LayeredWindowHost(self._user32, self._gdi32, win_dll,
                                        title="Voice Muffin Grid DPI Probe")
        self._resident_frame: _NativeFrame | None = None
        self._text = GridTextRasterizer()
        self._get_style = getattr(self._user32, "GetWindowLongPtrW", self._user32.GetWindowLongW)
        self._set_style = getattr(self._user32, "SetWindowLongPtrW", self._user32.SetWindowLongW)
        self._get_style.argtypes = (wintypes.HWND, ctypes.c_int)
        self._get_style.restype = ctypes.c_ssize_t
        self._set_style.argtypes = (wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t)
        self._set_style.restype = ctypes.c_ssize_t
        self._user32.GetForegroundWindow.restype = wintypes.HWND
        self._user32.MonitorFromWindow.argtypes = (wintypes.HWND, wintypes.DWORD)
        self._user32.MonitorFromWindow.restype = wintypes.HMONITOR
        self._user32.GetMonitorInfoW.argtypes = (wintypes.HMONITOR, ctypes.POINTER(_MONITORINFOEX))
        self._user32.GetMonitorInfoW.restype = wintypes.BOOL
        self._user32.EnumDisplayMonitors.argtypes = (wintypes.HDC, wintypes.LPRECT,
                                                   _MONITORENUMPROC, wintypes.LPARAM)
        self._user32.EnumDisplayMonitors.restype = wintypes.BOOL
        self._user32.GetDpiForWindow.argtypes = (wintypes.HWND,)
        self._user32.GetDpiForWindow.restype = wintypes.UINT

    def initialize(self) -> None:
        self.initialize_window()
        self._probe.initialize_window()
        if self._dpi_context is None:
            raise OSError("grid requires per-monitor-v2 DPI awareness")

    def _monitor_info(self, monitor: int) -> _MONITORINFOEX:
        info = _MONITORINFOEX()
        info.cbSize = ctypes.sizeof(info)
        if not self._user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
            raise _win_error()
        return info

    def foreground_monitor_id(self) -> str:
        monitor = self._user32.MonitorFromWindow(self._user32.GetForegroundWindow(), 2)
        return str(self._monitor_info(monitor).szDevice)

    def displays(self) -> tuple[GridDisplay, ...]:
        """Read effective DPI from our hidden PMv2 window, never a foreign app."""
        handles: list[int] = []
        def remember(monitor: int, dc: int, rect: object, data: int) -> bool:
            handles.append(monitor)
            return True
        callback = _MONITORENUMPROC(remember)
        if not self._user32.EnumDisplayMonitors(0, None, callback, 0):
            raise _win_error()
        probe = self._probe._require_surface().window_handle
        displays: list[GridDisplay] = []
        for handle in handles:
            info = self._monitor_info(handle)
            rect = info.rcMonitor
            # A separate hidden probe avoids moving the visible overlay during checks.
            if not self._user32.SetWindowPos(probe, 0, rect.left, rect.top, 8, 8, 0x14):
                raise _win_error()
            dpi = int(self._user32.GetDpiForWindow(probe))
            if dpi <= 0:
                raise OSError("grid monitor DPI unavailable")
            displays.append(GridDisplay(str(info.szDevice), Rect(
                rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top,
            ), dpi))
        return tuple(displays)

    def measure(self, display: GridDisplay, style: GridStyle) -> tuple[int, int]:
        width, height = self._text.prepare(display.dpi, style).extent
        padding = 2 * max(1, (style.label_gap_dip * display.dpi + 48) // 96)
        # Offset labels need room above/below a hotspot at clipped edges.
        # An integer font jump may enlarge the nominal pitch near a scale boundary.
        return max(width, 2 * height) + padding, height + padding

    def rasterize(self, layout: GridLayout, style: GridStyle) -> object:
        """Draw once into a retained top-down premultiplied BGRA DIB."""
        dc = _handle_value(self._gdi32.CreateCompatibleDC(0))
        if not dc:
            raise _win_error()
        frame = _NativeFrame(dc, 0, 0, 0, layout.width, layout.height)
        try:
            info = _BITMAPINFO()
            info.bmiHeader = _BITMAPINFOHEADER(
                ctypes.sizeof(_BITMAPINFOHEADER), layout.width, -layout.height,
                1, 32, 0, 0, 0, 0, 0, 0,
            )
            bits = ctypes.c_void_p()
            frame.bitmap = _handle_value(self._gdi32.CreateDIBSection(dc, ctypes.byref(info), 0,
                                                                      ctypes.byref(bits), 0, 0))
            if not frame.bitmap or not bits.value:
                raise _win_error()
            frame.bits = bits.value
            frame.previous_bitmap = _handle_value(self._gdi32.SelectObject(dc, frame.bitmap))
            size = layout.width * layout.height * 4
            # Cell boundaries stay transparent; only labels and hotspots are painted.
            ctypes.memset(frame.bits, 0, size)
            pixels = memoryview((ctypes.c_ubyte * size).from_address(frame.bits)).cast("B")
            stride = layout.width * 4
            tiles = self._text.prepare(layout.dpi, style)
            gap = max(1, (style.label_gap_dip * layout.dpi + 48) // 96)
            radius = max(1, (style.hotspot_radius_dip * layout.dpi + 48) // 96)
            cells = layout.visible_cells
            extents = (tiles.extent,) * len(cells)
            label_bounds = place_grid_labels(layout, extents, gap=gap, hotspot_radius=radius)
            for cell, bounds in zip(cells, label_bounds, strict=True):
                # Glyph tiles already contain premultiplied alpha: the red backing
                # stays translucent while full-coverage text remains opaque.
                for row, data in enumerate(tiles.rows(cell.label)):
                    ctypes.memmove(frame.bits + (bounds.y + row) * stride + bounds.x * 4,
                                   data, len(data))
            color = style.hotspot
            hotspot = bytes((color & 255, (color >> 8) & 255, (color >> 16) & 255, 255))
            for cell in cells:
                cx, cy = cell.center
                # An open crosshair marks the exact click point while keeping
                # the target pixel itself transparent, including at high DPI.
                for offset in range(-radius, radius + 1):
                    if offset:
                        for x, y in ((cx + offset, cy), (cx, cy + offset)):
                            # Shifted centers can sit on an edge; never wrap a
                            # crosshair arm into another scanline or outside the DIB.
                            if not (0 <= x < layout.width and 0 <= y < layout.height):
                                continue
                            start = y * stride + x * 4
                            pixels[start:start + 4] = hotspot
            return frame
        except BaseException:
            self.release(frame)
            raise

    def present(self, frame: object, display: GridDisplay, *, upload: bool, visible: bool) -> None:
        assert isinstance(frame, _NativeFrame)
        hwnd = self._require_surface().window_handle
        bounds = display.bounds
        if upload:
            destination, source = _POINT(bounds.x, bounds.y), _POINT(0, 0)
            size = _SIZE(frame.width, frame.height)
            blend = _BLENDFUNCTION(0, 0, 255, 1)
            if not self._user32.UpdateLayeredWindow(hwnd, 0, ctypes.byref(destination), ctypes.byref(size),
                                                    frame.dc, ctypes.byref(source), 0, ctypes.byref(blend), 2):
                raise _win_error()
            self._resident_frame = frame
        # Resident reuse only changes placement/visibility; no upload or DIB allocation.
        flags = 0x10 | (0x40 if visible else 0)
        if not self._user32.SetWindowPos(hwnd, wintypes.HWND(-1), bounds.x, bounds.y,
                                         bounds.width, bounds.height, flags):
            raise _win_error()
        if not visible:
            self.hide()

    def release(self, frame: object) -> None:
        assert isinstance(frame, _NativeFrame)
        try:
            if self._resident_frame is frame:
                self.hide()
                hwnd = self._require_surface().window_handle
                style = self._get_style(hwnd, -20)
                # Evict Windows' resident backing as well as our DIB, particularly
                # for oversized frames. Reset layering while the window is hidden.
                if not self._set_style(hwnd, -20, style & ~0x00080000):
                    raise _win_error()
                if not self._set_style(hwnd, -20, style):
                    raise _win_error()
                self._resident_frame = None
        finally:
            if frame.previous_bitmap:
                self._gdi32.SelectObject(frame.dc, frame.previous_bitmap)
            if frame.bitmap:
                self._gdi32.DeleteObject(frame.bitmap)
            if frame.dc:
                self._gdi32.DeleteDC(frame.dc)

    def destroy(self) -> None:
        self._text.clear()
        self._probe.destroy()
        super().destroy()
