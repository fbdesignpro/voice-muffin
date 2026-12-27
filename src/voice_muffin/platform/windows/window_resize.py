# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Observe the main window's native move/size loop without calling Tk."""

from __future__ import annotations

import ctypes
import threading
from collections.abc import Callable
from ctypes import wintypes
from typing import Any

WM_ENTERSIZEMOVE = 0x0231
WM_EXITSIZEMOVE = 0x0232
WM_NCDESTROY = 0x0082
_GA_ROOT = 2
_SUBCLASSPROC = getattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE)(
    ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM,
    wintypes.LPARAM, ctypes.c_size_t, ctypes.c_size_t,
)
# Windows does not retain Python callback references. A failed detach must
# keep the observer alive until the window is destroyed or detach succeeds.
_LIVE_OBSERVERS: set[WindowResizeObserver] = set()


class WindowResizeObserver:
    def __init__(
        self, on_begin: Callable[[], None], on_end: Callable[[], None], *,
        user32: Any = None, comctl32: Any = None,
    ) -> None:
        self._thread = threading.get_ident()
        self._begin = on_begin
        self._end = on_end
        self.hwnd = 0
        self.enabled = False
        self.error: BaseException | None = None
        if user32 is None or comctl32 is None:
            loader = getattr(ctypes, "WinDLL")  # noqa: B009 -- absent on non-Windows hosts.
            user32 = loader("user32", use_last_error=True)
            comctl32 = loader("comctl32", use_last_error=True)
        self._user32 = user32
        self._comctl32 = comctl32
        user32.GetAncestor.argtypes = (wintypes.HWND, wintypes.UINT)
        user32.GetAncestor.restype = wintypes.HWND
        comctl32.SetWindowSubclass.argtypes = (
            wintypes.HWND, _SUBCLASSPROC, ctypes.c_size_t, ctypes.c_size_t,
        )
        comctl32.SetWindowSubclass.restype = wintypes.BOOL
        comctl32.RemoveWindowSubclass.argtypes = (
            wintypes.HWND, _SUBCLASSPROC, ctypes.c_size_t,
        )
        comctl32.RemoveWindowSubclass.restype = wintypes.BOOL
        comctl32.DefSubclassProc.argtypes = (
            wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
        )
        comctl32.DefSubclassProc.restype = ctypes.c_ssize_t
        self._callback = _SUBCLASSPROC(self._dispatch)
        self._subclass_id = id(self)

    def _assert_thread(self) -> None:
        if threading.get_ident() != self._thread:
            raise RuntimeError("window resize observer must run on its owning Tk thread")

    def attach(self, tk_handle: int) -> None:
        """Resolve Tk's child HWND to the decorated window and attach once."""
        self._assert_thread()
        hwnd = int(self._user32.GetAncestor(tk_handle, _GA_ROOT) or 0)
        if not hwnd:
            raise OSError("resize observer could not find the outer window")
        if hwnd == self.hwnd:
            return
        self.close()
        if not self._comctl32.SetWindowSubclass(hwnd, self._callback, self._subclass_id, 0):
            raise OSError("SetWindowSubclass failed for the resize observer")
        self.hwnd = hwnd
        self.enabled = True
        _LIVE_OBSERVERS.add(self)

    def close(self) -> None:
        self._assert_thread()
        self.enabled = False
        self._end()
        if self.hwnd:
            if not self._comctl32.RemoveWindowSubclass(
                self.hwnd, self._callback, self._subclass_id,
            ):
                raise OSError("RemoveWindowSubclass failed for the resize observer")
            self.hwnd = 0
        _LIVE_OBSERVERS.discard(self)

    def _dispatch(self, hwnd: int, message: int, wp: int, lp: int,
                  subclass_id: int, data: int) -> int:
        """Only change Python state here; forward every message even after failures."""
        try:
            if message == WM_ENTERSIZEMOVE and self.enabled:
                self._begin()
            elif message == WM_EXITSIZEMOVE and self.enabled:
                self._end()
            elif message == WM_NCDESTROY:
                self._comctl32.RemoveWindowSubclass(hwnd, self._callback, self._subclass_id)
                self.hwnd = 0
                self._end()
                # Keep the callback referenced until close(), outside this call.
        except BaseException as exc:  # noqa: BLE001 -- never unwind into Windows.
            self.error = exc
        try:
            return int(self._comctl32.DefSubclassProc(hwnd, message, wp, lp))
        except BaseException as exc:  # noqa: BLE001 -- native callback boundary.
            self.error = exc
            return 0
