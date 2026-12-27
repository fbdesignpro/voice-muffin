# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import ctypes
import os
from collections.abc import Callable
from ctypes import wintypes
from dataclasses import dataclass
from typing import Any, cast

from voice_muffin.context.model import Rect

_WS_EX_LAYERED = 0x00080000
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_NOACTIVATE = 0x08000000
_WS_EX_TOPMOST = 0x00000008
_WS_EX_TOOLWINDOW = 0x00000080
_WS_POPUP = 0x80000000
SHOW_HINT_WINDOW_EX_STYLE = (
    _WS_EX_LAYERED
    | _WS_EX_TRANSPARENT
    | _WS_EX_NOACTIVATE
    | _WS_EX_TOPMOST
    | _WS_EX_TOOLWINDOW
)
CORRECTION_CHOOSER_WINDOW_EX_STYLE = (
    _WS_EX_LAYERED
    | _WS_EX_NOACTIVATE
    | _WS_EX_TOPMOST
    | _WS_EX_TOOLWINDOW
)

_WM_DESTROY = 0x0002
_WM_CLOSE = 0x0010
_WM_ERASEBKGND = 0x0014
_WM_MOUSEACTIVATE = 0x0021
_WM_LBUTTONDOWN = 0x0201
_WM_LBUTTONUP = 0x0202
_WM_NCHITTEST = 0x0084
_WM_QUIT = 0x0012
_HTTRANSPARENT = -1
_HTCLIENT = 1
_MA_NOACTIVATE = 3
_PM_REMOVE = 0x0001
_SW_HIDE = 0
_SWP_NOSIZE = 0x0001
_SWP_NOMOVE = 0x0002
_SWP_NOACTIVATE = 0x0010
_SWP_SHOWWINDOW = 0x0040
_HWND_TOPMOST = -1
_SM_XVIRTUALSCREEN = 76
_SM_YVIRTUALSCREEN = 77
_SM_CXVIRTUALSCREEN = 78
_SM_CYVIRTUALSCREEN = 79
_MONITOR_DEFAULTTONEAREST = 2
_MDT_EFFECTIVE_DPI = 0
_PER_MONITOR_AWARE_V2 = -4
_BI_RGB = 0
_DIB_RGB_COLORS = 0
_AC_SRC_OVER = 0
_AC_SRC_ALPHA = 1
_ULW_ALPHA = 0x00000002
_TRANSPARENT = 1
_DT_CENTER = 0x00000001
_DT_VCENTER = 0x00000004
_DT_SINGLELINE = 0x00000020
_FW_NORMAL = 400
_DEFAULT_CHARSET = 1
_OUT_DEFAULT_PRECIS = 0
_CLIP_DEFAULT_PRECIS = 0
_NONANTIALIASED_QUALITY = 3
_FIXED_PITCH = 1
_FF_MODERN = 48
_IDC_ARROW = 32512

_WINFUNCTYPE = getattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE)
_LRESULT = ctypes.c_ssize_t
_WNDPROC = _WINFUNCTYPE(
    _LRESULT,
    wintypes.HWND,
    wintypes.UINT,
    wintypes.WPARAM,
    wintypes.LPARAM,
)


def _last_error_code() -> int:
    """Read Win32's thread-local error without exposing platform-only ctypes APIs."""

    getter = getattr(ctypes, "get_last_error", None)
    return int(getter()) if getter is not None else 0


def _win_error(error_code: int | None = None) -> OSError:
    """Build the native Windows exception through a Linux-importable seam."""

    selected = _last_error_code() if error_code is None else error_code
    factory = getattr(ctypes, "WinError", None)
    if factory is None:
        return OSError(selected, f"Win32 operation failed with error {selected}")
    return cast(OSError, factory(selected))


class _POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


class _SIZE(ctypes.Structure):
    _fields_ = [("cx", wintypes.LONG), ("cy", wintypes.LONG)]


class _BLENDFUNCTION(ctypes.Structure):
    _fields_ = [
        ("BlendOp", ctypes.c_ubyte),
        ("BlendFlags", ctypes.c_ubyte),
        ("SourceConstantAlpha", ctypes.c_ubyte),
        ("AlphaFormat", ctypes.c_ubyte),
    ]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class _RGBQUAD(ctypes.Structure):
    _fields_ = [
        ("rgbBlue", ctypes.c_ubyte),
        ("rgbGreen", ctypes.c_ubyte),
        ("rgbRed", ctypes.c_ubyte),
        ("rgbReserved", ctypes.c_ubyte),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", _RGBQUAD * 1)]


class _WNDCLASSW(ctypes.Structure):
    _fields_ = [
        ("style", wintypes.UINT),
        ("lpfnWndProc", ctypes.c_void_p),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wintypes.HINSTANCE),
        ("hIcon", wintypes.HICON),
        ("hCursor", wintypes.HANDLE),
        ("hbrBackground", wintypes.HBRUSH),
        ("lpszMenuName", wintypes.LPCWSTR),
        ("lpszClassName", wintypes.LPCWSTR),
    ]


class _MSG(ctypes.Structure):
    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("message", wintypes.UINT),
        ("wParam", wintypes.WPARAM),
        ("lParam", wintypes.LPARAM),
        ("time", wintypes.DWORD),
        ("pt", _POINT),
    ]


@dataclass(frozen=True)
class RendererSurface:
    window_handle: int
    virtual_screen: Rect


class LayeredWindowHost:
    """Shared click-through, no-activate PMv2 window and message-pump ownership."""

    def __init__(
        self,
        user32: Any,
        gdi32: Any,
        win_dll: Any,
        *,
        shcore: Any = None,
        title: str,
        interactive: bool = False,
        initial_bounds: Rect | None = None,
        message_handler: Callable[[int, int, int, int], int | None] | None = None,
    ) -> None:
        self._user32 = user32
        self._gdi32 = gdi32
        self._win_dll = win_dll
        self._shcore = shcore
        self._title = title
        self._interactive = interactive
        self._initial_bounds = initial_bounds
        self._message_handler = message_handler
        self._surface: RendererSurface | None = None
        self._class_name = f"VoiceMuffinOverlay_{os.getpid()}_{id(self):x}"
        self._instance = 0
        self._wndproc: Any | None = None
        self._dpi_context: int | None = None
        self._configure_ctypes()

    def _configure_ctypes(self) -> None:
        """Declare pointer-sized handles explicitly; ctypes defaults truncate them."""

        user32 = self._user32
        gdi32 = self._gdi32
        user32.RegisterClassW.argtypes = (ctypes.POINTER(_WNDCLASSW),)
        user32.RegisterClassW.restype = wintypes.ATOM
        user32.UnregisterClassW.argtypes = (wintypes.LPCWSTR, wintypes.HINSTANCE)
        user32.UnregisterClassW.restype = wintypes.BOOL
        user32.CreateWindowExW.argtypes = (
            wintypes.DWORD,
            wintypes.LPCWSTR,
            wintypes.LPCWSTR,
            wintypes.DWORD,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.HWND,
            wintypes.HMENU,
            wintypes.HINSTANCE,
            ctypes.c_void_p,
        )
        user32.CreateWindowExW.restype = wintypes.HWND
        user32.DestroyWindow.argtypes = (wintypes.HWND,)
        user32.DestroyWindow.restype = wintypes.BOOL
        user32.DefWindowProcW.argtypes = (
            wintypes.HWND,
            wintypes.UINT,
            wintypes.WPARAM,
            wintypes.LPARAM,
        )
        user32.DefWindowProcW.restype = _LRESULT
        user32.GetSystemMetrics.argtypes = (ctypes.c_int,)
        user32.GetSystemMetrics.restype = ctypes.c_int
        user32.GetDC.argtypes = (wintypes.HWND,)
        user32.GetDC.restype = wintypes.HDC
        user32.ReleaseDC.argtypes = (wintypes.HWND, wintypes.HDC)
        user32.ReleaseDC.restype = ctypes.c_int
        user32.UpdateLayeredWindow.argtypes = (
            wintypes.HWND,
            wintypes.HDC,
            ctypes.POINTER(_POINT),
            ctypes.POINTER(_SIZE),
            wintypes.HDC,
            ctypes.POINTER(_POINT),
            wintypes.COLORREF,
            ctypes.POINTER(_BLENDFUNCTION),
            wintypes.DWORD,
        )
        user32.UpdateLayeredWindow.restype = wintypes.BOOL
        user32.SetWindowPos.argtypes = (
            wintypes.HWND,
            wintypes.HWND,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.UINT,
        )
        user32.SetWindowPos.restype = wintypes.BOOL
        user32.ShowWindow.argtypes = (wintypes.HWND, ctypes.c_int)
        user32.ShowWindow.restype = wintypes.BOOL
        user32.PeekMessageW.argtypes = (
            ctypes.POINTER(_MSG),
            wintypes.HWND,
            wintypes.UINT,
            wintypes.UINT,
            wintypes.UINT,
        )
        user32.PeekMessageW.restype = wintypes.BOOL
        user32.TranslateMessage.argtypes = (ctypes.POINTER(_MSG),)
        user32.TranslateMessage.restype = wintypes.BOOL
        user32.DispatchMessageW.argtypes = (ctypes.POINTER(_MSG),)
        user32.DispatchMessageW.restype = _LRESULT
        user32.PostMessageW.argtypes = (
            wintypes.HWND,
            wintypes.UINT,
            wintypes.WPARAM,
            wintypes.LPARAM,
        )
        user32.PostMessageW.restype = wintypes.BOOL
        user32.PostQuitMessage.argtypes = (ctypes.c_int,)
        user32.PostQuitMessage.restype = None
        user32.DrawTextW.argtypes = (
            wintypes.HDC,
            wintypes.LPCWSTR,
            ctypes.c_int,
            wintypes.LPRECT,
            wintypes.UINT,
        )
        user32.DrawTextW.restype = ctypes.c_int
        user32.MonitorFromPoint.argtypes = (_POINT, wintypes.DWORD)
        user32.MonitorFromPoint.restype = wintypes.HMONITOR
        user32.LoadCursorW.argtypes = (wintypes.HINSTANCE, ctypes.c_void_p)
        user32.LoadCursorW.restype = wintypes.HANDLE

        gdi32.CreateCompatibleDC.argtypes = (wintypes.HDC,)
        gdi32.CreateCompatibleDC.restype = wintypes.HDC
        gdi32.CreateDIBSection.argtypes = (
            wintypes.HDC,
            ctypes.POINTER(_BITMAPINFO),
            wintypes.UINT,
            ctypes.POINTER(ctypes.c_void_p),
            wintypes.HANDLE,
            wintypes.DWORD,
        )
        gdi32.CreateDIBSection.restype = wintypes.HBITMAP
        gdi32.SelectObject.argtypes = (wintypes.HDC, wintypes.HGDIOBJ)
        gdi32.SelectObject.restype = wintypes.HGDIOBJ
        gdi32.SetBkMode.argtypes = (wintypes.HDC, ctypes.c_int)
        gdi32.SetBkMode.restype = ctypes.c_int
        gdi32.SetTextColor.argtypes = (wintypes.HDC, wintypes.COLORREF)
        gdi32.SetTextColor.restype = wintypes.COLORREF
        gdi32.GetTextExtentPoint32W.argtypes = (
            wintypes.HDC,
            wintypes.LPCWSTR,
            ctypes.c_int,
            ctypes.POINTER(_SIZE),
        )
        gdi32.GetTextExtentPoint32W.restype = wintypes.BOOL
        gdi32.GetTextFaceW.argtypes = (
            wintypes.HDC,
            ctypes.c_int,
            wintypes.LPWSTR,
        )
        gdi32.GetTextFaceW.restype = ctypes.c_int
        gdi32.DeleteObject.argtypes = (wintypes.HGDIOBJ,)
        gdi32.DeleteObject.restype = wintypes.BOOL
        gdi32.DeleteDC.argtypes = (wintypes.HDC,)
        gdi32.DeleteDC.restype = wintypes.BOOL
        gdi32.CreateFontW.argtypes = (
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.LPCWSTR,
        )
        gdi32.CreateFontW.restype = wintypes.HFONT
        if self._shcore is not None:
            self._shcore.GetDpiForMonitor.argtypes = (
                wintypes.HMONITOR,
                ctypes.c_int,
                ctypes.POINTER(wintypes.UINT),
                ctypes.POINTER(wintypes.UINT),
            )
            self._shcore.GetDpiForMonitor.restype = ctypes.c_long

    def initialize_window(self) -> RendererSurface:
        setter = getattr(self._user32, "SetThreadDpiAwarenessContext", None)
        if setter is not None:
            setter.restype = ctypes.c_void_p
            previous = setter(ctypes.c_void_p(_PER_MONITOR_AWARE_V2))
            if previous:
                self._dpi_context = _handle_value(previous)

        kernel32 = self._win_dll("kernel32", use_last_error=True)
        kernel32.GetModuleHandleW.restype = ctypes.c_void_p
        self._instance = _handle_value(kernel32.GetModuleHandleW(None))
        self._wndproc = _WNDPROC(self._window_proc)
        # A null class cursor leaves the pointer in its prior shape (often the
        # busy/app-starting cursor) while hovering an interactive overlay.
        cursor = _handle_value(
            self._user32.LoadCursorW(None, ctypes.c_void_p(_IDC_ARROW))
        )
        window_class = _WNDCLASSW(
            0,
            ctypes.cast(self._wndproc, ctypes.c_void_p),
            0,
            0,
            self._instance,
            0,
            cursor,
            0,
            None,
            self._class_name,
        )
        if not self._user32.RegisterClassW(ctypes.byref(window_class)):
            raise _win_error()
        virtual = self._virtual_screen()
        initial = self._initial_bounds or virtual
        if initial.width <= 0 or initial.height <= 0:
            self._user32.UnregisterClassW(self._class_name, self._instance)
            raise ValueError("layered window initial bounds must be positive")
        self._user32.CreateWindowExW.restype = ctypes.c_void_p
        hwnd = _handle_value(
            self._user32.CreateWindowExW(
                (
                    CORRECTION_CHOOSER_WINDOW_EX_STYLE
                    if self._interactive
                    else SHOW_HINT_WINDOW_EX_STYLE
                ),
                self._class_name,
                self._title,
                _WS_POPUP,
                initial.x,
                initial.y,
                initial.width,
                initial.height,
                0,
                0,
                self._instance,
                None,
            )
        )
        if not hwnd:
            error = _last_error_code()
            self._user32.UnregisterClassW(self._class_name, self._instance)
            raise _win_error(error)
        self._surface = RendererSurface(hwnd, virtual)
        return self._surface

    def hide(self) -> None:
        surface = self._surface
        if surface is not None:
            self._user32.ShowWindow(surface.window_handle, _SW_HIDE)

    def pump_messages(self) -> bool:
        message = _MSG()
        while self._user32.PeekMessageW(
            ctypes.byref(message),
            0,
            0,
            0,
            _PM_REMOVE,
        ):
            if message.message == _WM_QUIT:
                return False
            self._user32.TranslateMessage(ctypes.byref(message))
            self._user32.DispatchMessageW(ctypes.byref(message))
        return True

    def request_stop(self) -> None:
        surface = self._surface
        if surface is not None:
            self._user32.PostMessageW(surface.window_handle, _WM_CLOSE, 0, 0)

    def destroy(self) -> None:
        surface = self._surface
        self._surface = None
        if surface is not None:
            self._user32.ShowWindow(surface.window_handle, _SW_HIDE)
            self._user32.DestroyWindow(surface.window_handle)
        if self._instance:
            self._user32.UnregisterClassW(self._class_name, self._instance)
            self._instance = 0
        if self._dpi_context is not None:
            setter = getattr(self._user32, "SetThreadDpiAwarenessContext", None)
            if setter is not None:
                setter(ctypes.c_void_p(self._dpi_context))
        self._dpi_context = None

    def _window_proc(
        self,
        hwnd: int,
        message: int,
        wparam: int,
        lparam: int,
    ) -> int:
        if message == _WM_NCHITTEST:
            return _HTCLIENT if self._interactive else _HTTRANSPARENT
        if message == _WM_MOUSEACTIVATE and self._interactive:
            # Deliver the click while explicitly declining keyboard activation.
            return _MA_NOACTIVATE
        if self._message_handler is not None:
            handled = self._message_handler(hwnd, message, wparam, lparam)
            if handled is not None:
                return handled
        if message == _WM_ERASEBKGND:
            return 1
        if message == _WM_CLOSE:
            self._user32.DestroyWindow(hwnd)
            return 0
        if message == _WM_DESTROY:
            self._user32.PostQuitMessage(0)
            return 0
        self._user32.DefWindowProcW.restype = _LRESULT
        return int(self._user32.DefWindowProcW(hwnd, message, wparam, lparam))

    def _virtual_screen(self) -> Rect:
        values = (
            int(self._user32.GetSystemMetrics(_SM_XVIRTUALSCREEN)),
            int(self._user32.GetSystemMetrics(_SM_YVIRTUALSCREEN)),
            int(self._user32.GetSystemMetrics(_SM_CXVIRTUALSCREEN)),
            int(self._user32.GetSystemMetrics(_SM_CYVIRTUALSCREEN)),
        )
        if values[2] <= 0 or values[3] <= 0:
            raise OSError("virtual screen bounds are unavailable")
        return Rect(*values)

    def _require_surface(self) -> RendererSurface:
        if self._surface is None:
            raise RuntimeError("Show hint window is not initialized")
        return self._surface

def _handle_value(value: object) -> int:
    raw = getattr(value, "value", value)
    if raw is None:
        return 0
    if isinstance(raw, int):
        return raw
    return int(cast(Any, raw))
