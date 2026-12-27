# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Give the main window a caption drawn by Tk while Windows keeps the frame.

WM_NCCALCSIZE hands the native caption's rows to the client area, where Tk
paints a title strip. Hit testing then gives the strip back to Windows as the
caption, so moving, snapping, double-click maximize, the right-click system
menu and top-edge resizing all stay native, as do the side borders, taskbar
button and Alt+Tab. Only the strip's own caption buttons are left to Tk.

The window procedures here change Python state or call Win32 only. Calling Tk
from inside one would reenter Tcl without Tkinter's saved thread state.
"""

from __future__ import annotations

import ctypes
import threading
from ctypes import wintypes
from typing import Any

WM_NCDESTROY = 0x0082
WM_NCCALCSIZE = 0x0083
WM_NCHITTEST = 0x0084
WM_NCMOUSEMOVE = 0x00A0
WM_MOUSEMOVE = 0x0200
HTTRANSPARENT = -1
HTCLIENT = 1
HTCAPTION = 2
HTTOP = 12
HTTOPLEFT = 13
HTTOPRIGHT = 14
_GA_ROOT = 2
_GWL_STYLE = -16
_WS_THICKFRAME = 0x00040000
_SM_CYSIZEFRAME = 33
_SM_CXPADDEDBORDER = 92
# SWP_NOSIZE | SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED | SWP_NOOWNERZORDER
_SWP_FRAME_CHANGED = 0x0001 | 0x0002 | 0x0004 | 0x0010 | 0x0020 | 0x0200
_DWMWA_WINDOW_CORNER_PREFERENCE = 33
_DWMWCP_DEFAULT = 0
_DWMWCP_DONOTROUND = 1
# Subclass roles, added to the frame's subclass id.
_WRAPPER, _ROOT, _STRIP = 0, 1, 2
_SUBCLASSPROC = getattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE)(
    ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM,
    wintypes.LPARAM, ctypes.c_size_t, ctypes.c_size_t,
)
# Windows does not retain Python callback references; a frame stays referenced
# while any window still carries its subclass.
_LIVE_FRAMES: set[CustomFrame] = set()


def _screen_point(lp: int) -> tuple[int, int]:
    # Hit-test coordinates are signed: monitors left of or above the primary are negative.
    return ctypes.c_short(lp & 0xFFFF).value, ctypes.c_short((lp >> 16) & 0xFFFF).value


class CustomFrame:
    """Moves one Tk toplevel's caption into its client area.

    ``attach`` subclasses the decorated window, Tk's window for the toplevel,
    and the title strip, which must sit at the toplevel's top edge.
    ``buttons_width`` is how many physical pixels at the strip's right end
    belong to Tk-drawn caption buttons.
    """

    def __init__(self, *, user32: Any = None, comctl32: Any = None, dwmapi: Any = None) -> None:
        self._thread = threading.get_ident()
        if user32 is None or comctl32 is None or dwmapi is None:
            loader = getattr(ctypes, "WinDLL")  # noqa: B009 -- absent on non-Windows hosts.
            user32 = loader("user32", use_last_error=True)
            comctl32 = loader("comctl32", use_last_error=True)
            dwmapi = loader("dwmapi", use_last_error=True)
        self._user32 = user32
        self._comctl32 = comctl32
        self._dwmapi = dwmapi
        hwnd, uint, wp, lp = wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
        user32.GetAncestor.argtypes = (hwnd, uint)
        user32.GetAncestor.restype = hwnd
        user32.GetWindowRect.argtypes = (hwnd, ctypes.POINTER(wintypes.RECT))
        user32.ScreenToClient.argtypes = (hwnd, ctypes.POINTER(wintypes.POINT))
        user32.IsZoomed.argtypes = (hwnd,)
        user32.GetWindowLongW.argtypes = (hwnd, ctypes.c_int)
        user32.GetWindowLongW.restype = wintypes.LONG
        user32.GetDpiForWindow.argtypes = (hwnd,)
        user32.GetDpiForWindow.restype = uint
        user32.GetSystemMetricsForDpi.argtypes = (ctypes.c_int, uint)
        user32.PostMessageW.argtypes = (hwnd, uint, wp, lp)
        user32.PostMessageW.restype = wintypes.BOOL
        user32.SetWindowPos.argtypes = (
            hwnd, hwnd, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, uint,
        )
        user32.RegisterWindowMessageW.argtypes = (wintypes.LPCWSTR,)
        user32.RegisterWindowMessageW.restype = uint
        comctl32.SetWindowSubclass.argtypes = (hwnd, _SUBCLASSPROC, ctypes.c_size_t, ctypes.c_size_t)
        comctl32.SetWindowSubclass.restype = wintypes.BOOL
        comctl32.RemoveWindowSubclass.argtypes = (hwnd, _SUBCLASSPROC, ctypes.c_size_t)
        comctl32.RemoveWindowSubclass.restype = wintypes.BOOL
        comctl32.DefSubclassProc.argtypes = (hwnd, uint, wp, lp)
        comctl32.DefSubclassProc.restype = ctypes.c_ssize_t
        dwmapi.DwmSetWindowAttribute.argtypes = (hwnd, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD)
        self._callback = _SUBCLASSPROC(self._dispatch)
        self._subclass_id = id(self)
        # The frame change is posted and run inside Tk's event loop, never synchronously.
        self._apply_message = int(user32.RegisterWindowMessageW("VoiceMuffin.CustomFrame.Apply"))
        self._handles: dict[int, int] = {}
        self.wrapper = 0
        self.root = 0
        self.strip = 0
        self.enabled = False
        # Whether Windows has made the last posted frame change.
        self.applied = False
        self.buttons_width = 0
        self.error: BaseException | None = None

    def _assert_thread(self) -> None:
        if threading.get_ident() != self._thread:
            raise RuntimeError("custom frame must run on its owning Tk thread")

    def attach(self, tk_handle: int, strip_handle: int) -> bool:
        """Subclass the three windows and post the frame change.

        Returns False while Tk has not created the decorated window yet.
        """
        self._assert_thread()
        wrapper = int(self._user32.GetAncestor(tk_handle, _GA_ROOT) or 0)
        if not wrapper or wrapper == tk_handle:
            return False
        handles = (wrapper, tk_handle, strip_handle)
        if self.enabled and handles == (self.wrapper, self.root, self.strip):
            return True
        for role, hwnd in enumerate(handles):
            old = self._handles.get(role)
            if old == hwnd:
                continue
            if old is not None:
                self._comctl32.RemoveWindowSubclass(old, self._callback, self._subclass_id + role)
                del self._handles[role]
            if not self._comctl32.SetWindowSubclass(hwnd, self._callback, self._subclass_id + role, 0):
                raise OSError("SetWindowSubclass failed for the custom frame")
            self._handles[role] = hwnd
            _LIVE_FRAMES.add(self)
        self.wrapper, self.root, self.strip = handles
        self.enabled = True
        self._set_corners(_DWMWCP_DONOTROUND)
        self._post_apply()
        return True

    def disable(self) -> None:
        """Bring the native caption back; the subclasses stay, passing everything on."""
        self._assert_thread()
        if not self.enabled:
            return
        self.enabled = False
        self._set_corners(_DWMWCP_DEFAULT)
        self._post_apply()

    def _set_corners(self, preference: int) -> None:
        # Square corners match the islands. Windows 10 has no rounded corners
        # and rejects the attribute, which is harmless.
        value = ctypes.c_int(preference)
        self._dwmapi.DwmSetWindowAttribute(
            self.wrapper, _DWMWA_WINDOW_CORNER_PREFERENCE, ctypes.byref(value), ctypes.sizeof(value),
        )

    def _post_apply(self) -> None:
        self.applied = False
        if self.wrapper and not self._user32.PostMessageW(self.wrapper, self._apply_message, 0, 0):
            raise OSError("could not post the custom frame change")

    def _frame_thickness(self) -> int:
        dpi = self._user32.GetDpiForWindow(self.wrapper)
        return int(self._user32.GetSystemMetricsForDpi(_SM_CYSIZEFRAME, dpi)) + int(
            self._user32.GetSystemMetricsForDpi(_SM_CXPADDEDBORDER, dpi)
        )

    def _top_band(self) -> int:
        """Physical rows at the strip's top that resize the window; none when maximized."""
        # The synthetic top edge must follow Tk's current resize policy too.
        if not self._user32.GetWindowLongW(self.wrapper, _GWL_STYLE) & _WS_THICKFRAME:
            return 0
        return 0 if self._user32.IsZoomed(self.wrapper) else self._frame_thickness()

    def _strip_rect(self) -> wintypes.RECT:
        rect = wintypes.RECT()
        self._user32.GetWindowRect(self.strip, ctypes.byref(rect))
        return rect

    def _dispatch(self, hwnd: int, message: int, wp: int, lp: int,
                  subclass_id: int, data: int) -> int:
        """Answer frame and hit-test messages; forward everything else."""
        role = subclass_id - self._subclass_id
        try:
            if message == WM_NCDESTROY:
                self._comctl32.RemoveWindowSubclass(hwnd, self._callback, subclass_id)
                if self._handles.get(role) == hwnd:
                    del self._handles[role]
                if role == _WRAPPER:
                    self.enabled = False
                if not self._handles:
                    _LIVE_FRAMES.discard(self)
            elif role == _WRAPPER and message == self._apply_message:
                self._user32.SetWindowPos(hwnd, None, 0, 0, 0, 0, _SWP_FRAME_CHANGED)
                self.applied = True
                return 0
            elif self.enabled:
                if role == _WRAPPER and message == WM_NCCALCSIZE and wp:
                    return self._calc_size(hwnd, message, wp, lp)
                if message == WM_NCHITTEST:
                    return self._hit_test(role, hwnd, message, wp, lp)
                if role == _WRAPPER and message == WM_NCMOUSEMOVE:
                    self._report_pointer(lp)
        except BaseException as exc:  # noqa: BLE001 -- never unwind into Windows.
            self.error = exc
        try:
            return int(self._comctl32.DefSubclassProc(hwnd, message, wp, lp))
        except BaseException as exc:  # noqa: BLE001 -- native callback boundary.
            self.error = exc
            return 0

    def _calc_size(self, hwnd: int, message: int, wp: int, lp: int) -> int:
        # The first rectangle of NCCALCSIZE_PARAMS becomes the client area.
        # Windows keeps the side and bottom borders; the caption and top
        # border become client rows.
        rect = wintypes.RECT.from_address(lp)
        top = rect.top
        result = int(self._comctl32.DefSubclassProc(hwnd, message, wp, lp))
        try:
            # A maximized window hangs its frame off the screen's edges; without
            # the offset the strip's top rows would be off screen.
            rect.top = top + (self._frame_thickness() if self._user32.IsZoomed(hwnd) else 0)
        except BaseException as exc:  # noqa: BLE001 -- the default result still stands.
            self.error = exc
        return result

    def _hit_test(self, role: int, hwnd: int, message: int, wp: int, lp: int) -> int:
        x, y = _screen_point(lp)
        strip = self._strip_rect()
        inside = strip.left <= x < strip.right and strip.top <= y < strip.bottom
        band = self._top_band() if inside else 0
        if role == _ROOT:
            # Tk's toplevel window lies under the strip; let the test reach the frame.
            return HTTRANSPARENT if inside else int(self._comctl32.DefSubclassProc(hwnd, message, wp, lp))
        if role == _STRIP:
            if inside and (y < strip.top + band or x < strip.right - self.buttons_width):
                return HTTRANSPARENT
            return int(self._comctl32.DefSubclassProc(hwnd, message, wp, lp))
        result = int(self._comctl32.DefSubclassProc(hwnd, message, wp, lp))
        if result != HTCLIENT or not inside:
            return result
        if y < strip.top + band:
            if x < strip.left + band:
                return HTTOPLEFT
            if x >= strip.right - band:
                return HTTOPRIGHT
            return HTTOP
        return HTCAPTION

    def _report_pointer(self, lp: int) -> None:
        # Over the caption Windows sends Tk no pointer motion, so a caption
        # button would keep its rollover until Tk's slow pointer poll notices.
        # A posted move over the strip lets Tk see the pointer leave at once.
        x, y = _screen_point(lp)
        strip = self._strip_rect()
        if not (strip.left <= x < strip.right and strip.top <= y < strip.bottom):
            return
        point = wintypes.POINT(x, y)
        self._user32.ScreenToClient(self.strip, ctypes.byref(point))
        packed = (point.y & 0xFFFF) << 16 | (point.x & 0xFFFF)
        self._user32.PostMessageW(self.strip, WM_MOUSEMOVE, 0, packed)
