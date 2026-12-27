# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import ctypes
import threading
from collections.abc import Callable
from ctypes import wintypes
from typing import Any, Protocol, cast

from voice_muffin.core.config import HotkeyBinding
from voice_muffin.platform.hotkeys import HotkeyDiagnostics, HotkeyStatus

WM_QUIT = 0x0012
WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

_HOTKEY_IDENTIFIER = 0x4D02
_START_TIMEOUT_SECONDS = 1.0
_STOP_TIMEOUT_SECONDS = 1.0
_PM_NOREMOVE = 0x0000


class _NativeHotkeyApi(Protocol):
    def current_thread_id(self) -> int: ...

    def initialize_message_queue(self) -> None: ...

    def register_hotkey(
        self,
        identifier: int,
        modifiers: int,
        virtual_key: int,
    ) -> bool: ...

    def get_message(self) -> tuple[int, int] | None: ...

    def unregister_hotkey(self, identifier: int) -> bool: ...

    def post_quit(self, thread_id: int) -> bool: ...

    def last_error(self) -> int: ...


class _CtypesHotkeyApi:
    def __init__(self) -> None:
        loader = cast(Any, getattr(ctypes, "WinDLL"))  # noqa: B009
        self._user32 = loader("user32", use_last_error=True)
        self._kernel32 = loader("kernel32", use_last_error=True)

        self._register = self._user32.RegisterHotKey
        self._register.argtypes = [
            wintypes.HWND,
            ctypes.c_int,
            wintypes.UINT,
            wintypes.UINT,
        ]
        self._register.restype = wintypes.BOOL

        self._unregister = self._user32.UnregisterHotKey
        self._unregister.argtypes = [wintypes.HWND, ctypes.c_int]
        self._unregister.restype = wintypes.BOOL

        self._get_message = self._user32.GetMessageW
        self._get_message.argtypes = [
            ctypes.POINTER(wintypes.MSG),
            wintypes.HWND,
            wintypes.UINT,
            wintypes.UINT,
        ]
        self._get_message.restype = wintypes.BOOL

        self._peek_message = self._user32.PeekMessageW
        self._peek_message.argtypes = [
            ctypes.POINTER(wintypes.MSG),
            wintypes.HWND,
            wintypes.UINT,
            wintypes.UINT,
            wintypes.UINT,
        ]
        self._peek_message.restype = wintypes.BOOL

        self._post_thread_message = self._user32.PostThreadMessageW
        self._post_thread_message.argtypes = [
            wintypes.DWORD,
            wintypes.UINT,
            wintypes.WPARAM,
            wintypes.LPARAM,
        ]
        self._post_thread_message.restype = wintypes.BOOL

        self._get_current_thread_id = self._kernel32.GetCurrentThreadId
        self._get_current_thread_id.argtypes = []
        self._get_current_thread_id.restype = wintypes.DWORD

    def current_thread_id(self) -> int:
        return int(self._get_current_thread_id())

    def initialize_message_queue(self) -> None:
        message = wintypes.MSG()
        self._peek_message(
            ctypes.byref(message),
            None,
            0,
            0,
            _PM_NOREMOVE,
        )

    def register_hotkey(
        self,
        identifier: int,
        modifiers: int,
        virtual_key: int,
    ) -> bool:
        return bool(self._register(None, identifier, modifiers, virtual_key))

    def get_message(self) -> tuple[int, int] | None:
        message = wintypes.MSG()
        result = int(self._get_message(ctypes.byref(message), None, 0, 0))
        if result == -1:
            raise OSError(self.last_error(), "GetMessageW failed")
        if result == 0:
            return None
        return int(message.message), int(message.wParam)

    def unregister_hotkey(self, identifier: int) -> bool:
        return bool(self._unregister(None, identifier))

    def post_quit(self, thread_id: int) -> bool:
        return bool(self._post_thread_message(thread_id, WM_QUIT, 0, 0))

    def last_error(self) -> int:
        getter = cast(
            Callable[[], int],
            getattr(ctypes, "get_last_error"),  # noqa: B009
        )
        return getter()


class WindowsHotkeyListener:
    """Own one RegisterHotKey registration and its dedicated message loop."""

    def __init__(
        self,
        binding: HotkeyBinding,
        callback: Callable[[], None],
        *,
        native: _NativeHotkeyApi | None = None,
        thread_factory: Callable[..., threading.Thread] = threading.Thread,
        start_timeout_seconds: float = _START_TIMEOUT_SECONDS,
        stop_timeout_seconds: float = _STOP_TIMEOUT_SECONDS,
    ) -> None:
        if start_timeout_seconds <= 0:
            raise ValueError("hotkey start timeout must be positive")
        if stop_timeout_seconds <= 0:
            raise ValueError("hotkey stop timeout must be positive")
        self._binding = binding
        self._callback = callback
        self._native_seed = native
        self._native: _NativeHotkeyApi | None = None
        self._thread_factory = thread_factory
        self._start_timeout_seconds = start_timeout_seconds
        self._stop_timeout_seconds = stop_timeout_seconds
        self._condition = threading.Condition()
        self._ready = threading.Event()
        self._stop_requested = threading.Event()
        self._thread: threading.Thread | None = None
        self._thread_started = False
        self._thread_id: int | None = None
        self._start_claimed = False
        self._stop_claimed = False
        self._registered = False
        self._status: HotkeyStatus = "stopped"
        self._detail: str | None = None

    def start(self) -> None:
        owns_start = False
        with self._condition:
            if not self._start_claimed:
                self._start_claimed = True
                owns_start = True

        if owns_start:
            try:
                native = self._native_seed or _CtypesHotkeyApi()
                thread = self._thread_factory(
                    target=self._run,
                    name="voice-muffin-hotkey",
                    daemon=True,
                )
                with self._condition:
                    self._native = native
                    self._thread = thread
                    thread.start()
                    self._thread_started = True
            except Exception as exc:  # noqa: BLE001 -- listener startup degrades.
                self._publish_failure("start_failed", _exception_detail(exc))

        if self._ready.wait(timeout=self._start_timeout_seconds):
            return

        self._stop_requested.set()
        with self._condition:
            self._status = "start_failed"
            self._detail = "hotkey listener startup timed out"
            timeout_native = self._native
            thread_id = self._thread_id
            timeout_thread = self._thread
            timeout_thread_started = self._thread_started
            self._ready.set()
            self._condition.notify_all()
        if timeout_native is not None and thread_id is not None:
            try:
                timeout_native.post_quit(thread_id)
            except Exception:  # noqa: BLE001, S110 -- best-effort timeout wakeup.
                pass
        if (
            timeout_thread is not None
            and timeout_thread_started
            and timeout_thread is not threading.current_thread()
        ):
            timeout_thread.join(timeout=self._stop_timeout_seconds)

    def stop(self) -> None:
        owns_stop = False
        with self._condition:
            if self._stop_claimed:
                thread = self._thread
                thread_started = self._thread_started
                native = None
                thread_id = None
            else:
                self._stop_claimed = True
                owns_stop = True
                if not self._start_claimed:
                    self._start_claimed = True
                    self._ready.set()
                thread = self._thread
                thread_started = self._thread_started
                native = self._native
                thread_id = self._thread_id
            self._stop_requested.set()

        if owns_stop and native is not None and thread_id is not None:
            try:
                native.post_quit(thread_id)
            except Exception:  # noqa: BLE001, S110 -- best-effort wakeup.
                pass
        if (
            thread is not None
            and thread_started
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=self._stop_timeout_seconds)

        with self._condition:
            if thread is not None and thread.is_alive():
                self._status = "message_loop_failed"
                self._detail = "hotkey listener did not stop before its deadline"
            elif self._status == "registered":
                self._status = "stopped"
                self._detail = None
            self._condition.notify_all()

    def diagnostics(self) -> HotkeyDiagnostics:
        with self._condition:
            return HotkeyDiagnostics(
                status=self._status,
                binding=self._binding,
                detail=self._detail,
            )

    def _run(self) -> None:
        native = self._native
        assert native is not None
        registered = False
        try:
            # RegisterHotKey and GetMessage own a separate queue because the
            # existing native hooks pump has a distinct invalidation authority.
            thread_id = native.current_thread_id()
            native.initialize_message_queue()
            with self._condition:
                self._thread_id = thread_id
            if self._stop_requested.is_set():
                self._publish_stopped()
                return

            if not native.register_hotkey(
                _HOTKEY_IDENTIFIER,
                _modifier_mask(self._binding),
                _virtual_key(self._binding.key),
            ):
                self._publish_failure(
                    "registration_failed",
                    _native_failure_detail("RegisterHotKey", native),
                )
                return
            registered = True
            if self._stop_requested.is_set():
                return
            with self._condition:
                self._registered = True
                self._status = "registered"
                self._detail = None
                self._ready.set()
                self._condition.notify_all()

            while not self._stop_requested.is_set():
                message = native.get_message()
                if message is None:
                    if self._stop_requested.is_set():
                        break
                    self._publish_failure(
                        "message_loop_failed",
                        "hotkey message loop exited without a stop request",
                    )
                    return
                message_id, wparam = message
                if message_id != WM_HOTKEY or wparam != _HOTKEY_IDENTIFIER:
                    continue
                try:
                    self._callback()
                except Exception as exc:  # noqa: BLE001 -- callback is isolated.
                    with self._condition:
                        self._detail = f"callback failed: {_exception_detail(exc)}"
                        self._condition.notify_all()
        except Exception as exc:  # noqa: BLE001 -- message-loop boundary.
            status: HotkeyStatus = (
                "message_loop_failed" if registered else "start_failed"
            )
            self._publish_failure(status, _exception_detail(exc))
        finally:
            if registered:
                try:
                    native.unregister_hotkey(_HOTKEY_IDENTIFIER)
                except Exception:  # noqa: BLE001, S110 -- teardown is best effort.
                    pass
            with self._condition:
                self._registered = False
                if self._stop_requested.is_set() and self._status == "registered":
                    self._status = "stopped"
                    self._detail = None
                self._ready.set()
                self._condition.notify_all()

    def _publish_failure(self, status: HotkeyStatus, detail: str) -> None:
        with self._condition:
            self._status = status
            self._detail = detail
            self._ready.set()
            self._condition.notify_all()

    def _publish_stopped(self) -> None:
        with self._condition:
            self._status = "stopped"
            self._detail = None
            self._ready.set()
            self._condition.notify_all()


def _modifier_mask(binding: HotkeyBinding) -> int:
    values = {
        "alt": MOD_ALT,
        "ctrl": MOD_CONTROL,
        "shift": MOD_SHIFT,
        "win": MOD_WIN,
    }
    mask = MOD_NOREPEAT
    for modifier in binding.modifiers:
        mask |= values[modifier]
    return mask


def _virtual_key(key: str) -> int:
    if len(key) == 1:
        return ord(key.upper())
    return 0x70 + int(key[1:]) - 1


def _native_failure_detail(action: str, native: _NativeHotkeyApi) -> str:
    error = native.last_error()
    return f"{action} failed with Win32 error {error}"


def _exception_detail(exc: BaseException) -> str:
    detail = " ".join(str(exc).split())
    return type(exc).__name__ if not detail else f"{type(exc).__name__}: {detail}"


__all__ = [
    "MOD_NOREPEAT",
    "WM_HOTKEY",
    "WM_QUIT",
    "WindowsHotkeyListener",
]
