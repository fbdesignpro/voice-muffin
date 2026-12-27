# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Where a window can be put: the usable part of a monitor, and sizes that fit it."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any

from customtkinter.windows.widgets.scaling import ScalingTracker

# A title bar and borders, in logical pixels: Tk's height is the client area's.
_FRAME_HEIGHT = 40
_MONITOR_DEFAULTTONEAREST = 2


@dataclass(frozen=True)
class WorkArea:
    """A monitor without its taskbar, in physical pixels, and its scaling."""

    left: int
    top: int
    width: int
    height: int
    scaling: float = 1.0

    @property
    def room(self) -> tuple[int, int]:
        """The largest client area that fits, in logical pixels."""

        return int(self.width / self.scaling), int(self.height / self.scaling) - _FRAME_HEIGHT


def work_area(window: Any) -> WorkArea:
    """The work area of the monitor that shows most of `window`."""

    return _monitor(window) or _whole_screen(window)


def work_area_at(x: int, y: int, window: Any) -> WorkArea:
    """The work area of the monitor nearest to a point, for a window not there yet."""

    return _monitor(window, (x, y)) or _whole_screen(window)


def _whole_screen(window: Any) -> WorkArea:
    return WorkArea(
        0, 0, window.winfo_screenwidth(), window.winfo_screenheight(),
        ScalingTracker.get_window_scaling(window),
    )


def _monitor(window: Any, point: tuple[int, int] | None = None) -> WorkArea | None:
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class MonitorInfo(ctypes.Structure):
        _fields_ = (
            ("size", wintypes.DWORD),
            ("monitor", wintypes.RECT),
            ("work", wintypes.RECT),
            ("flags", wintypes.DWORD),
        )

    # Private instances: prototypes set on the shared `ctypes.windll` would
    # change them for every other caller in the process.
    user32, shcore = ctypes.WinDLL("user32"), ctypes.WinDLL("shcore")
    user32.MonitorFromWindow.argtypes = (wintypes.HWND, wintypes.DWORD)
    user32.MonitorFromWindow.restype = wintypes.HMONITOR
    user32.MonitorFromPoint.argtypes = (wintypes.POINT, wintypes.DWORD)
    user32.MonitorFromPoint.restype = wintypes.HMONITOR
    user32.GetMonitorInfoW.argtypes = (wintypes.HMONITOR, ctypes.POINTER(MonitorInfo))
    user32.GetMonitorInfoW.restype = wintypes.BOOL
    shcore.GetDpiForMonitor.argtypes = (
        wintypes.HMONITOR, ctypes.c_int,
        ctypes.POINTER(wintypes.UINT), ctypes.POINTER(wintypes.UINT),
    )
    monitor = (
        user32.MonitorFromWindow(window.winfo_id(), _MONITOR_DEFAULTTONEAREST)
        if point is None
        else user32.MonitorFromPoint(wintypes.POINT(*point), _MONITOR_DEFAULTTONEAREST)
    )
    info = MonitorInfo(size=ctypes.sizeof(MonitorInfo))
    if not user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
        return None
    # The monitor's own scaling, not the window's: a window that is about to move
    # there still has the scaling of the monitor it was created on.
    scaling = float(ScalingTracker.window_scaling)
    x_dpi, y_dpi = wintypes.UINT(), wintypes.UINT()
    if not ScalingTracker.deactivate_automatic_dpi_awareness and not shcore.GetDpiForMonitor(
        monitor, 0, ctypes.byref(x_dpi), ctypes.byref(y_dpi)
    ):
        scaling *= x_dpi.value / 96
    work = info.work
    return WorkArea(
        work.left, work.top, work.right - work.left, work.bottom - work.top, scaling
    )


def minimum_size(standard: tuple[int, int], area: WorkArea) -> tuple[int, int]:
    """The standard size, or as much of it as the monitor has room for."""

    width, height = area.room
    return min(standard[0], width), min(standard[1], height)


def fitted_geometry(width: int, height: int, area: WorkArea) -> str:
    """A CTk geometry no larger than the work area, centered in it.

    CTk takes the size in logical pixels and the position in physical ones.
    """

    width, height = minimum_size((width, height), area)
    x = area.left + (area.width - round(width * area.scaling)) // 2
    y = area.top + (area.height - round((height + _FRAME_HEIGHT) * area.scaling)) // 2
    return f"{width}x{height}+{x}+{y}"


def kept_geometry(width: int, height: int, x: int, y: int, area: WorkArea) -> str:
    """A CTk geometry at a place of its own, moved only as far as full view requires."""

    width, height = minimum_size((width, height), area)
    right = area.left + area.width - round(width * area.scaling)
    bottom = area.top + area.height - round((height + _FRAME_HEIGHT) * area.scaling)
    return (
        f"{width}x{height}"
        f"+{max(area.left, min(x, right))}+{max(area.top, min(y, bottom))}"
    )


__all__ = [
    "WorkArea",
    "fitted_geometry",
    "kept_geometry",
    "minimum_size",
    "work_area",
    "work_area_at",
]
