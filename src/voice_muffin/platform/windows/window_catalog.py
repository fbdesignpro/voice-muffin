# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import ctypes
import ntpath
import os
from ctypes import wintypes
from dataclasses import dataclass
from typing import Any, Protocol

from voice_muffin.context.model import Rect, WindowCatalog, WindowInfo, WindowRef

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_GWL_EXSTYLE = -20
_WS_EX_TOOLWINDOW = 0x00000080
_DWMWA_CLOAKED = 14
_MONITOR_DEFAULTTONEAREST = 2
_GA_ROOT = 2
_SM_XVIRTUALSCREEN = 76
_SM_YVIRTUALSCREEN = 77
_SM_CXVIRTUALSCREEN = 78
_SM_CYVIRTUALSCREEN = 79
_WM_GETTEXT = 0x000D
_SMTO_ABORTIFHUNG = 0x0002
_SMTO_ERRORONEXIT = 0x0020
_TITLE_CAPACITY = 32_768
_SAME_PROCESS_TITLE_TIMEOUT_MS = 50
_MAX_DIAGNOSTIC_ERRORS = 32

_WINFUNCTYPE = getattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE)
_ULONG_PTR = ctypes.c_ulonglong if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_ulong


class _MONITORINFOEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
        ("szDevice", wintypes.WCHAR * 32),
    ]


@dataclass(frozen=True)
class ProcessMetadata:
    create_time: int = 0
    image_path: str | None = None
    error: str = ""
    permission_denied: bool = False


@dataclass(frozen=True)
class WindowCatalogCapture:
    catalog: WindowCatalog
    enumeration_succeeded: bool
    unavailable_fields: tuple[str, ...] = ()
    permission_denied_fields: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


class NativeWindowBindings(Protocol):
    """Small Win32 seam used to test resource ownership without a desktop."""

    def foreground_window(self) -> int: ...

    def enumerate_windows(self) -> tuple[int, ...]: ...

    def window_process_id(self, hwnd: int) -> int: ...

    def window_title_cached(self, hwnd: int) -> str: ...

    def window_title_bounded(self, hwnd: int, timeout_ms: int) -> str: ...

    def is_window_visible(self, hwnd: int) -> bool: ...

    def is_window_cloaked(self, hwnd: int) -> bool: ...

    def is_tool_window(self, hwnd: int) -> bool: ...

    def is_window_minimized(self, hwnd: int) -> bool: ...

    def window_bounds(self, hwnd: int) -> tuple[int, int, int, int] | None: ...

    def virtual_screen_bounds(self) -> tuple[int, int, int, int] | None: ...

    def root_window(self, hwnd: int) -> int: ...

    def window_from_point(self, x: int, y: int) -> int: ...

    def monitor_id(self, hwnd: int) -> str | None: ...

    def open_process(self, pid: int) -> int: ...

    def process_create_time(self, handle: int) -> int: ...

    def process_image_path(self, handle: int) -> str | None: ...

    def close_handle(self, handle: int) -> None: ...

    def last_error(self) -> int: ...


class WindowApi(Protocol):
    def foreground_window(self) -> int: ...

    def enumerate_windows(self) -> tuple[int, ...]: ...

    def window_process_id(self, hwnd: int) -> int: ...

    def window_title(self, hwnd: int, pid: int) -> str: ...

    def is_window_visible(self, hwnd: int) -> bool: ...

    def is_window_cloaked(self, hwnd: int) -> bool: ...

    def is_tool_window(self, hwnd: int) -> bool: ...

    def is_window_minimized(self, hwnd: int) -> bool: ...

    def window_bounds(self, hwnd: int) -> Rect | None: ...

    def virtual_screen_bounds(self) -> Rect | None: ...

    def root_window(self, hwnd: int) -> int: ...

    def window_from_point(self, x: int, y: int) -> int: ...

    def monitor_id(self, hwnd: int) -> str | None: ...

    def process_create_time(self, pid: int) -> int: ...

    def process_metadata(self, pid: int) -> ProcessMetadata: ...


class CtypesWindowApi:
    """Pure-ctypes implementation of the Win32 calls used by M7 capture."""

    def __init__(
        self,
        bindings: NativeWindowBindings | None = None,
        *,
        current_process_id: int | None = None,
    ) -> None:
        self._bindings = bindings or _CtypesBindings()
        self._current_process_id = os.getpid() if current_process_id is None else current_process_id

    def foreground_window(self) -> int:
        return self._bindings.foreground_window()

    def enumerate_windows(self) -> tuple[int, ...]:
        return self._bindings.enumerate_windows()

    def window_process_id(self, hwnd: int) -> int:
        return self._bindings.window_process_id(hwnd)

    def window_title(self, hwnd: int, pid: int) -> str:
        if pid == self._current_process_id:
            return self._bindings.window_title_bounded(
                hwnd,
                _SAME_PROCESS_TITLE_TIMEOUT_MS,
            )
        return self._bindings.window_title_cached(hwnd)

    def is_window_visible(self, hwnd: int) -> bool:
        return self._bindings.is_window_visible(hwnd)

    def is_window_cloaked(self, hwnd: int) -> bool:
        return self._bindings.is_window_cloaked(hwnd)

    def is_tool_window(self, hwnd: int) -> bool:
        return self._bindings.is_tool_window(hwnd)

    def is_window_minimized(self, hwnd: int) -> bool:
        return self._bindings.is_window_minimized(hwnd)

    def window_bounds(self, hwnd: int) -> Rect | None:
        bounds = self._bindings.window_bounds(hwnd)
        if bounds is None:
            return None
        left, top, right, bottom = bounds
        return Rect(
            x=left,
            y=top,
            width=max(0, right - left),
            height=max(0, bottom - top),
        )

    def virtual_screen_bounds(self) -> Rect | None:
        bounds = self._bindings.virtual_screen_bounds()
        if bounds is None:
            return None
        left, top, right, bottom = bounds
        if right <= left or bottom <= top:
            return None
        return Rect(left, top, right - left, bottom - top)

    def root_window(self, hwnd: int) -> int:
        return self._bindings.root_window(hwnd)

    def window_from_point(self, x: int, y: int) -> int:
        return self._bindings.window_from_point(x, y)

    def monitor_id(self, hwnd: int) -> str | None:
        return self._bindings.monitor_id(hwnd)

    def process_create_time(self, pid: int) -> int:
        if pid <= 0:
            return 0
        handle = self._bindings.open_process(pid)
        if not handle:
            return 0
        try:
            try:
                return self._bindings.process_create_time(handle)
            except Exception:
                return 0
        finally:
            try:
                self._bindings.close_handle(handle)
            except Exception:  # noqa: S110 -- handle cleanup cannot change capture results.
                pass

    def process_metadata(self, pid: int) -> ProcessMetadata:
        if pid <= 0:
            return ProcessMetadata(error="window process id is unavailable")

        handle = self._bindings.open_process(pid)
        if not handle:
            error = self._bindings.last_error()
            return ProcessMetadata(
                error=f"OpenProcess({pid}) failed with WinError {error}",
                permission_denied=error == 5,
            )

        create_time = 0
        image_path: str | None = None
        errors: list[str] = []
        permission_denied = False
        try:
            try:
                create_time = self._bindings.process_create_time(handle)
            except Exception as exc:
                errors.append(_exception_details("GetProcessTimes", exc))
                permission_denied = permission_denied or _is_access_denied(exc)
            try:
                image_path = self._bindings.process_image_path(handle)
            except Exception as exc:
                errors.append(_exception_details("QueryFullProcessImageNameW", exc))
                permission_denied = permission_denied or _is_access_denied(exc)
        finally:
            try:
                self._bindings.close_handle(handle)
            except Exception as exc:
                errors.append(_exception_details("CloseHandle", exc))

        return ProcessMetadata(
            create_time=create_time,
            image_path=image_path,
            error="; ".join(errors),
            permission_denied=permission_denied,
        )


class WindowCatalogReader:
    def __init__(self, api: WindowApi | None = None) -> None:
        self._api = api or _default_window_api()

    def read_foreground_stamp(self) -> WindowRef | None:
        try:
            hwnd = self._api.foreground_window()
            if hwnd <= 0:
                return None
            pid = self._api.window_process_id(hwnd)
            if pid <= 0:
                return None
            return make_window_ref(hwnd, pid, self._api.process_create_time(pid))
        except Exception:
            return None

    def read_foreground_process_id(self) -> int | None:
        """Two Win32 calls; lets the M123 sampler skip Voice Muffin's own window."""

        try:
            hwnd = self._api.foreground_window()
            if hwnd <= 0:
                return None
            pid = self._api.window_process_id(hwnd)
        except Exception:
            return None
        return pid if pid > 0 else None

    def capture(self, foreground_hwnd: int | None) -> WindowCatalogCapture:
        errors: list[str] = []
        unavailable: list[str] = ["windows.previous_active_windows"]
        permission_denied: list[str] = []

        if foreground_hwnd is None:
            try:
                foreground_hwnd = self._api.foreground_window() or None
            except Exception as exc:
                _append_error(errors, _exception_details("GetForegroundWindow", exc))

        try:
            enumerated = list(self._api.enumerate_windows())
            enumeration_succeeded = True
        except Exception as exc:
            enumerated = []
            enumeration_succeeded = False
            _append_error(errors, _exception_details("EnumWindows", exc))

        if (
            foreground_hwnd is not None
            and foreground_hwnd > 0
            and foreground_hwnd not in enumerated
        ):
            enumerated.append(foreground_hwnd)

        seen: set[int] = set()
        windows: list[WindowInfo] = []
        for z_order, hwnd in enumerate(enumerated):
            if hwnd <= 0 or hwnd in seen:
                continue
            seen.add(hwnd)
            is_foreground = hwnd == foreground_hwnd
            info = self._capture_window(
                hwnd,
                z_order,
                is_foreground=is_foreground,
                errors=errors,
                unavailable=unavailable,
                permission_denied=permission_denied,
            )
            if info is not None:
                windows.append(info)

        return WindowCatalogCapture(
            catalog=WindowCatalog(windows=tuple(windows)),
            enumeration_succeeded=enumeration_succeeded,
            unavailable_fields=tuple(dict.fromkeys(unavailable)),
            permission_denied_fields=tuple(dict.fromkeys(permission_denied)),
            errors=tuple(errors),
        )

    def _capture_window(
        self,
        hwnd: int,
        z_order: int,
        *,
        is_foreground: bool,
        errors: list[str],
        unavailable: list[str],
        permission_denied: list[str],
    ) -> WindowInfo | None:
        pid = _safe_window_value(
            lambda: self._api.window_process_id(hwnd),
            0,
            errors,
            hwnd,
            "process id",
        )
        visible = _safe_window_value(
            lambda: self._api.is_window_visible(hwnd),
            False,
            errors,
            hwnd,
            "visibility",
        )
        cloaked = _safe_window_value(
            lambda: self._api.is_window_cloaked(hwnd),
            True,
            errors,
            hwnd,
            "cloaking",
        )
        tool_window = _safe_window_value(
            lambda: self._api.is_tool_window(hwnd),
            True,
            errors,
            hwnd,
            "extended style",
        )
        title = _safe_window_value(
            lambda: self._api.window_title(hwnd, pid),
            "",
            errors,
            hwnd,
            "title",
        )

        if not is_foreground and (not visible or cloaked or tool_window or not title):
            return None

        metadata = _safe_window_value(
            lambda: self._api.process_metadata(pid),
            ProcessMetadata(error="process metadata capture failed"),
            errors,
            hwnd,
            "process metadata",
        )
        if metadata.error:
            _append_error(errors, f"window {hwnd} process metadata: {metadata.error}")
            unavailable.append("windows.process_metadata")
        if metadata.permission_denied:
            permission_denied.append("windows.process_metadata")

        image_path = metadata.image_path
        app_name = _app_name(image_path)
        minimized = _safe_window_value(
            lambda: self._api.is_window_minimized(hwnd),
            False,
            errors,
            hwnd,
            "minimized state",
        )
        bounds = _safe_window_value(
            lambda: self._api.window_bounds(hwnd),
            None,
            errors,
            hwnd,
            "bounds",
        )
        display_id = _safe_window_value(
            lambda: self._api.monitor_id(hwnd),
            None,
            errors,
            hwnd,
            "monitor",
        )

        return WindowInfo(
            ref=make_window_ref(hwnd, pid, metadata.create_time),
            title=title,
            app_name=app_name,
            app_id=image_path,
            process_id=pid or None,
            is_active=is_foreground,
            is_visible=visible,
            is_minimized=minimized,
            z_order=z_order,
            bounds=bounds,
            display_id=display_id,
        )


def make_window_ref(hwnd: int, pid: int, process_create_time: int) -> WindowRef:
    return WindowRef(
        backend="windows",
        opaque_id=f"{hwnd}:{pid}:{process_create_time}",
    )


def parse_window_ref(ref: WindowRef) -> tuple[int, int, int] | None:
    if ref.backend != "windows":
        return None
    parts = ref.opaque_id.split(":")
    if len(parts) != 3:
        return None
    try:
        hwnd, pid, process_create_time = (int(part, 10) for part in parts)
    except ValueError:
        return None
    if hwnd <= 0 or pid <= 0 or process_create_time < 0:
        return None
    return hwnd, pid, process_create_time


def _default_window_api() -> WindowApi:
    try:
        return CtypesWindowApi()
    except Exception as exc:
        return _UnavailableWindowApi(_exception_details("Win32 initialization", exc))


class _UnavailableWindowApi:
    def __init__(self, details: str) -> None:
        self._details = details

    def foreground_window(self) -> int:
        return 0

    def enumerate_windows(self) -> tuple[int, ...]:
        raise OSError(self._details)

    def window_process_id(self, hwnd: int) -> int:
        del hwnd
        return 0

    def window_title(self, hwnd: int, pid: int) -> str:
        del hwnd, pid
        return ""

    def is_window_visible(self, hwnd: int) -> bool:
        del hwnd
        return False

    def is_window_cloaked(self, hwnd: int) -> bool:
        del hwnd
        return False

    def is_tool_window(self, hwnd: int) -> bool:
        del hwnd
        return False

    def is_window_minimized(self, hwnd: int) -> bool:
        del hwnd
        return False

    def window_bounds(self, hwnd: int) -> Rect | None:
        del hwnd
        return None

    def virtual_screen_bounds(self) -> Rect | None:
        return None

    def root_window(self, hwnd: int) -> int:
        del hwnd
        return 0

    def window_from_point(self, x: int, y: int) -> int:
        del x, y
        return 0

    def monitor_id(self, hwnd: int) -> str | None:
        del hwnd
        return None

    def process_metadata(self, pid: int) -> ProcessMetadata:
        del pid
        return ProcessMetadata(error=self._details)

    def process_create_time(self, pid: int) -> int:
        del pid
        return 0


class _CtypesBindings:
    def __init__(self) -> None:
        win_dll = getattr(ctypes, "WinDLL", None)
        if win_dll is None:
            raise OSError("ctypes.WinDLL is unavailable on this platform")

        self._user32 = win_dll("user32", use_last_error=True)
        self._kernel32 = win_dll("kernel32", use_last_error=True)
        try:
            self._dwmapi = win_dll("dwmapi", use_last_error=True)
        except OSError:
            self._dwmapi = None
        self._get_last_error = getattr(ctypes, "get_last_error", lambda: 0)
        self._set_last_error = getattr(ctypes, "set_last_error", lambda error: None)
        self._configure_functions()

    def _configure_functions(self) -> None:
        self._enum_callback_type = _WINFUNCTYPE(
            wintypes.BOOL,
            wintypes.HWND,
            wintypes.LPARAM,
        )
        self._user32.EnumWindows.argtypes = (
            self._enum_callback_type,
            wintypes.LPARAM,
        )
        self._user32.EnumWindows.restype = wintypes.BOOL
        self._user32.GetForegroundWindow.argtypes = ()
        self._user32.GetForegroundWindow.restype = wintypes.HWND
        self._user32.GetWindowThreadProcessId.argtypes = (
            wintypes.HWND,
            ctypes.POINTER(wintypes.DWORD),
        )
        self._user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        self._user32.IsWindowVisible.argtypes = (wintypes.HWND,)
        self._user32.IsWindowVisible.restype = wintypes.BOOL
        self._user32.IsIconic.argtypes = (wintypes.HWND,)
        self._user32.IsIconic.restype = wintypes.BOOL
        self._user32.GetWindowRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
        self._user32.GetWindowRect.restype = wintypes.BOOL
        self._user32.GetSystemMetrics.argtypes = (ctypes.c_int,)
        self._user32.GetSystemMetrics.restype = ctypes.c_int
        self._user32.GetAncestor.argtypes = (wintypes.HWND, wintypes.UINT)
        self._user32.GetAncestor.restype = wintypes.HWND
        self._user32.WindowFromPoint.argtypes = (wintypes.POINT,)
        self._user32.WindowFromPoint.restype = wintypes.HWND
        self._user32.GetWindowTextLengthW.argtypes = (wintypes.HWND,)
        self._user32.GetWindowTextLengthW.restype = ctypes.c_int
        self._user32.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
        self._user32.GetWindowTextW.restype = ctypes.c_int
        self._user32.SendMessageTimeoutW.argtypes = (
            wintypes.HWND,
            wintypes.UINT,
            wintypes.WPARAM,
            wintypes.LPARAM,
            wintypes.UINT,
            wintypes.UINT,
            ctypes.POINTER(_ULONG_PTR),
        )
        self._user32.SendMessageTimeoutW.restype = wintypes.LPARAM
        self._user32.MonitorFromWindow.argtypes = (wintypes.HWND, wintypes.DWORD)
        self._user32.MonitorFromWindow.restype = wintypes.HMONITOR
        self._user32.GetMonitorInfoW.argtypes = (wintypes.HMONITOR, ctypes.c_void_p)
        self._user32.GetMonitorInfoW.restype = wintypes.BOOL

        get_window_long = getattr(self._user32, "GetWindowLongPtrW", None)
        if get_window_long is None:
            get_window_long = self._user32.GetWindowLongW
        get_window_long.argtypes = (wintypes.HWND, ctypes.c_int)
        get_window_long.restype = ctypes.c_ssize_t
        self._get_window_long = get_window_long

        self._kernel32.OpenProcess.argtypes = (
            wintypes.DWORD,
            wintypes.BOOL,
            wintypes.DWORD,
        )
        self._kernel32.OpenProcess.restype = wintypes.HANDLE
        self._kernel32.GetProcessTimes.argtypes = (
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
        )
        self._kernel32.GetProcessTimes.restype = wintypes.BOOL
        self._kernel32.QueryFullProcessImageNameW.argtypes = (
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.LPWSTR,
            ctypes.POINTER(wintypes.DWORD),
        )
        self._kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
        self._kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        self._kernel32.CloseHandle.restype = wintypes.BOOL

        if self._dwmapi is not None:
            self._dwmapi.DwmGetWindowAttribute.argtypes = (
                wintypes.HWND,
                wintypes.DWORD,
                ctypes.c_void_p,
                wintypes.DWORD,
            )
            self._dwmapi.DwmGetWindowAttribute.restype = ctypes.c_long

    def foreground_window(self) -> int:
        return _handle_value(self._user32.GetForegroundWindow())

    def enumerate_windows(self) -> tuple[int, ...]:
        handles: list[int] = []

        @self._enum_callback_type
        def callback(hwnd: Any, lparam: int) -> bool:
            del lparam
            handles.append(_handle_value(hwnd))
            return True

        self._set_last_error(0)
        succeeded = self._user32.EnumWindows(callback, 0)
        error = self.last_error()
        if not succeeded and error:
            raise _win_error("EnumWindows", error)
        return tuple(handles)

    def window_process_id(self, hwnd: int) -> int:
        pid = wintypes.DWORD()
        self._user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return int(pid.value)

    def window_title_cached(self, hwnd: int) -> str:
        length = max(0, int(self._user32.GetWindowTextLengthW(hwnd)))
        capacity = min(_TITLE_CAPACITY, length + 1)
        if capacity <= 1:
            return ""
        buffer = ctypes.create_unicode_buffer(capacity)
        copied = int(self._user32.GetWindowTextW(hwnd, buffer, capacity))
        return buffer.value[: max(0, copied)]

    def window_title_bounded(self, hwnd: int, timeout_ms: int) -> str:
        buffer = ctypes.create_unicode_buffer(_TITLE_CAPACITY)
        result = _ULONG_PTR()
        buffer_address = ctypes.cast(buffer, ctypes.c_void_p).value or 0
        succeeded = self._user32.SendMessageTimeoutW(
            hwnd,
            _WM_GETTEXT,
            _TITLE_CAPACITY,
            buffer_address,
            _SMTO_ABORTIFHUNG | _SMTO_ERRORONEXIT,
            timeout_ms,
            ctypes.byref(result),
        )
        return buffer.value if succeeded else ""

    def is_window_visible(self, hwnd: int) -> bool:
        return bool(self._user32.IsWindowVisible(hwnd))

    def is_window_cloaked(self, hwnd: int) -> bool:
        if self._dwmapi is None:
            return False
        cloaked = wintypes.DWORD()
        result = self._dwmapi.DwmGetWindowAttribute(
            hwnd,
            _DWMWA_CLOAKED,
            ctypes.byref(cloaked),
            ctypes.sizeof(cloaked),
        )
        return result == 0 and bool(cloaked.value)

    def is_tool_window(self, hwnd: int) -> bool:
        return bool(int(self._get_window_long(hwnd, _GWL_EXSTYLE)) & _WS_EX_TOOLWINDOW)

    def is_window_minimized(self, hwnd: int) -> bool:
        return bool(self._user32.IsIconic(hwnd))

    def window_bounds(self, hwnd: int) -> tuple[int, int, int, int] | None:
        rect = wintypes.RECT()
        if not self._user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return None
        return int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)

    def virtual_screen_bounds(self) -> tuple[int, int, int, int] | None:
        left = int(self._user32.GetSystemMetrics(_SM_XVIRTUALSCREEN))
        top = int(self._user32.GetSystemMetrics(_SM_YVIRTUALSCREEN))
        width = int(self._user32.GetSystemMetrics(_SM_CXVIRTUALSCREEN))
        height = int(self._user32.GetSystemMetrics(_SM_CYVIRTUALSCREEN))
        if width <= 0 or height <= 0:
            return None
        return left, top, left + width, top + height

    def root_window(self, hwnd: int) -> int:
        return _handle_value(self._user32.GetAncestor(hwnd, _GA_ROOT)) or hwnd

    def window_from_point(self, x: int, y: int) -> int:
        return _handle_value(self._user32.WindowFromPoint(wintypes.POINT(x, y)))

    def monitor_id(self, hwnd: int) -> str | None:
        monitor = self._user32.MonitorFromWindow(hwnd, _MONITOR_DEFAULTTONEAREST)
        if not monitor:
            return None
        info = _MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(info)
        if not self._user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
            return None
        return str(info.szDevice)

    def open_process(self, pid: int) -> int:
        return _handle_value(
            self._kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        )

    def process_create_time(self, handle: int) -> int:
        creation = wintypes.FILETIME()
        exit_time = wintypes.FILETIME()
        kernel = wintypes.FILETIME()
        user = wintypes.FILETIME()
        if not self._kernel32.GetProcessTimes(
            handle,
            ctypes.byref(creation),
            ctypes.byref(exit_time),
            ctypes.byref(kernel),
            ctypes.byref(user),
        ):
            raise _win_error("GetProcessTimes", self.last_error())
        return (int(creation.dwHighDateTime) << 32) | int(creation.dwLowDateTime)

    def process_image_path(self, handle: int) -> str | None:
        buffer = ctypes.create_unicode_buffer(_TITLE_CAPACITY)
        size = wintypes.DWORD(_TITLE_CAPACITY)
        if not self._kernel32.QueryFullProcessImageNameW(
            handle,
            0,
            buffer,
            ctypes.byref(size),
        ):
            raise _win_error("QueryFullProcessImageNameW", self.last_error())
        return buffer.value[: int(size.value)] or None

    def close_handle(self, handle: int) -> None:
        if not self._kernel32.CloseHandle(handle):
            raise _win_error("CloseHandle", self.last_error())

    def last_error(self) -> int:
        return int(self._get_last_error())


def _safe_window_value(
    getter: Any,
    default: Any,
    errors: list[str],
    hwnd: int,
    field: str,
) -> Any:
    try:
        return getter()
    except Exception as exc:
        _append_error(errors, f"window {hwnd} {field}: {type(exc).__name__}: {exc}")
        return default


def _app_name(image_path: str | None) -> str:
    if not image_path:
        return ""
    filename = ntpath.basename(image_path)
    stem, _ = ntpath.splitext(filename)
    return stem.casefold()


def _append_error(errors: list[str], value: str) -> None:
    if value not in errors and len(errors) < _MAX_DIAGNOSTIC_ERRORS:
        errors.append(value)


def _handle_value(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, int):
        return value
    return int(value.value or 0)


def _win_error(operation: str, error: int) -> OSError:
    return OSError(error, f"{operation} failed with WinError {error}")


def _exception_details(operation: str, exc: BaseException) -> str:
    return f"{operation}: {type(exc).__name__}: {exc}"


def _is_access_denied(exc: BaseException) -> bool:
    if not isinstance(exc, OSError):
        return False
    winerror = getattr(exc, "winerror", None)
    return (exc.errno if winerror is None else winerror) == 5


__all__ = [
    "CtypesWindowApi",
    "NativeWindowBindings",
    "ProcessMetadata",
    "WindowApi",
    "WindowCatalogCapture",
    "WindowCatalogReader",
    "make_window_ref",
    "parse_window_ref",
]
