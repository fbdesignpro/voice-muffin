# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Windows caret-anchor chain with bounded apartment-owned UIA workers."""

from __future__ import annotations

import ctypes
import importlib
import math
import queue
import threading
import time
import unicodedata
from collections.abc import Callable, Iterable
from ctypes import wintypes
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeAlias, cast

from voice_muffin.context.model import ElementRef, Rect, WindowRef
from voice_muffin.platform.caret_geometry import (
    CARET_ANCHOR_SOURCES,
    AnchorAttempt,
    CaretAnchor,
    CaretAnchorDiagnostics,
    CaretAnchorObservation,
    CaretAnchorSource,
)
from voice_muffin.platform.windows.uia import (
    ComtypesLoader,
    RawOle32,
    encode_element_ref,
    normalize_runtime_id,
    release_uia_pointers,
    split_caret_range_result,
)
from voice_muffin.platform.windows.window_catalog import (
    CtypesWindowApi,
    make_window_ref,
    parse_window_ref,
)

_TEXT_PATTERN_RANGE_ENDPOINT_START = 0
_TEXT_PATTERN_RANGE_ENDPOINT_END = 1
_TEXT_UNIT_CHARACTER = 0
_S_OK = 0
_S_FALSE = 1
_GA_ROOT = 2
_PER_MONITOR_AWARE_V2 = -4
_SM_XVIRTUALSCREEN = 76
_SM_YVIRTUALSCREEN = 77
_SM_CXVIRTUALSCREEN = 78
_SM_CYVIRTUALSCREEN = 79
_MAX_DETAIL = 512

MonotonicClock: TypeAlias = Callable[[], float]
UiaSource: TypeAlias = Literal["text_pattern2", "text_selection", "focused_element"]


class _GUITHREADINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("hwndActive", wintypes.HWND),
        ("hwndFocus", wintypes.HWND),
        ("hwndCapture", wintypes.HWND),
        ("hwndMenuOwner", wintypes.HWND),
        ("hwndMoveSize", wintypes.HWND),
        ("hwndCaret", wintypes.HWND),
        ("rcCaret", wintypes.RECT),
    ]


@dataclass(frozen=True)
class NativeForeground:
    hwnd: int
    window_ref: WindowRef
    rect: Rect

    def __post_init__(self) -> None:
        if type(self.hwnd) is not int or self.hwnd <= 0:
            raise ValueError("foreground HWND must be positive")
        if not isinstance(self.window_ref, WindowRef):
            raise TypeError("foreground identity must be a WindowRef")
        _validate_positive_rect(self.rect, "foreground")


@dataclass(frozen=True)
class NativeGuiThreadInfo:
    hwnd_focus: int = 0
    hwnd_caret: int = 0
    caret_rect: Rect | None = None


@dataclass(frozen=True)
class UiaAnchorResult:
    """Apartment-free result published by one worker attempt."""

    status: Literal["available", "unavailable", "invalid", "timeout"]
    reason: str
    rect: Rect | None = None
    element_ref: ElementRef | None = None
    detail: str = ""
    last_operation: str = ""
    completed_calls: int = 0

    def __post_init__(self) -> None:
        if self.status not in {"available", "unavailable", "invalid", "timeout"}:
            raise ValueError(f"unsupported UIA anchor status: {self.status!r}")
        if not self.reason:
            raise ValueError("UIA anchor result reason must not be empty")
        if self.status == "available" and self.rect is None:
            raise ValueError("available UIA result requires a rectangle")
        if self.rect is not None:
            _validate_positive_rect(self.rect, "UIA anchor")
        if type(self.completed_calls) is not int or self.completed_calls < 0:
            raise ValueError("UIA completed call count must be non-negative")


class CaretNativeBindings(Protocol):
    def capture_foreground(self) -> NativeForeground | None: ...

    def gui_thread_info(self, foreground_hwnd: int) -> NativeGuiThreadInfo | None: ...

    def caret_rect_to_physical(self, hwnd: int, rect: Rect) -> Rect | None: ...

    def window_rect(self, hwnd: int) -> Rect | None: ...

    def root_window(self, hwnd: int) -> int: ...

    def is_window(self, hwnd: int) -> bool: ...

    def is_window_visible(self, hwnd: int) -> bool: ...

    def virtual_screen(self) -> Rect | None: ...


class CaretUiaSession(Protocol):
    def attempt(
        self,
        source: UiaSource,
        foreground: NativeForeground,
        deadline_monotonic: float,
    ) -> UiaAnchorResult: ...

    def close(self) -> None: ...


CaretUiaSessionFactory: TypeAlias = Callable[[int], CaretUiaSession]


@dataclass
class _WorkerRequest:
    source: UiaSource
    foreground: NativeForeground
    deadline_monotonic: float
    done: threading.Event
    result: UiaAnchorResult | None = None
    abandoned: bool = False


class _ProviderWorker:
    """One MTA owns all pointers it creates; its queue never grows past one."""

    def __init__(
        self,
        generation: int,
        factory: CaretUiaSessionFactory,
        *,
        thread_factory: Callable[..., threading.Thread],
    ) -> None:
        self.generation = generation
        self._factory = factory
        self._commands: queue.Queue[_WorkerRequest | None] = queue.Queue(maxsize=1)
        self._current: _WorkerRequest | None = None
        self._lock = threading.Lock()
        self._retired = False
        self._thread = thread_factory(
            target=self._run,
            name=f"voice-muffin-caret-uia-{generation}",
            # A permanently wedged third-party COM call must not keep process exit alive.
            daemon=True,
        )
        self._thread.start()

    @property
    def current(self) -> _WorkerRequest | None:
        with self._lock:
            return self._current

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def submit(self, request: _WorkerRequest) -> bool:
        with self._lock:
            if self._retired or self._current is not None:
                return False
            self._current = request
        try:
            self._commands.put_nowait(request)
        except queue.Full:
            with self._lock:
                self._current = None
            return False
        return True

    def clear_completed(self, request: _WorkerRequest) -> None:
        with self._lock:
            if self._current is request and request.done.is_set():
                self._current = None

    def retire(self) -> None:
        with self._lock:
            self._retired = True
            current = self._current
        if current is None or current.done.is_set():
            try:
                self._commands.put_nowait(None)
            except queue.Full:
                pass

    def stop(self) -> None:
        self.retire()

    def join(self, timeout: float) -> None:
        self._thread.join(timeout=max(0.0, timeout))

    def _run(self) -> None:
        session: CaretUiaSession | None = None
        try:
            try:
                session = self._factory(self.generation)
            except Exception as error:  # noqa: BLE001
                session_error = _exception_detail("uia_worker_initialize", error)
            else:
                session_error = ""
            while True:
                request = self._commands.get()
                if request is None:
                    return
                try:
                    if session is None:
                        request.result = UiaAnchorResult(
                            "unavailable",
                            "worker_initialization_failed",
                            detail=session_error,
                        )
                    else:
                        request.result = session.attempt(
                            request.source,
                            request.foreground,
                            request.deadline_monotonic,
                        )
                except Exception as error:  # noqa: BLE001
                    request.result = UiaAnchorResult(
                        "unavailable",
                        "provider_exception",
                        detail=_exception_detail(request.source, error),
                    )
                finally:
                    request.done.set()
                with self._lock:
                    retired = self._retired
                if retired:
                    return
                # The provider clears the completed request after consuming/discarding it.
        finally:
            if session is not None:
                try:
                    session.close()
                # Cleanup failure cannot be returned after a retired worker exits.
                except Exception:  # noqa: BLE001, S110
                    pass


class WindowsCaretAnchorProvider:
    """Ordered anchor chain with one bounded UIA worker replacement."""

    def __init__(
        self,
        *,
        attempt_timeout_ms: int = 150,
        native: CaretNativeBindings | None = None,
        uia_session_factory: CaretUiaSessionFactory | None = None,
        monotonic: MonotonicClock = time.monotonic,
        thread_factory: Callable[..., threading.Thread] = threading.Thread,
    ) -> None:
        if type(attempt_timeout_ms) is not int or attempt_timeout_ms <= 0:
            raise ValueError("caret attempt timeout must be a positive integer")
        self._budget_ms = attempt_timeout_ms
        self._monotonic = monotonic
        self._native = native or CtypesCaretNativeBindings()
        self._session_factory = uia_session_factory or _default_uia_session_factory(
            self._native,
            monotonic,
        )
        self._thread_factory = thread_factory
        self._lock = threading.RLock()
        self._observe_lock = threading.Lock()
        self._active = self._new_worker(1)
        self._retired: list[_ProviderWorker] = []
        self._replacements = 0
        self._late_results = 0
        self._observations = 0
        self._stopped = False
        self._last_error = ""

    def observe(
        self,
        expected_window: WindowRef | None = None,
    ) -> CaretAnchorObservation:
        with self._observe_lock:
            return self._observe(expected_window)

    def _observe(
        self,
        expected_window: WindowRef | None,
    ) -> CaretAnchorObservation:
        started = self._monotonic()
        with self._lock:
            self._observations += 1
            stopped = self._stopped
        if stopped:
            return self._finish_unavailable(
                started,
                None,
                "provider_stopped",
            )
        self._refresh_workers()
        try:
            foreground = self._native.capture_foreground()
        except Exception as error:  # noqa: BLE001
            self._record_error(_exception_detail("foreground_capture", error))
            foreground = None
        if foreground is None:
            return self._finish_unavailable(started, None, "foreground_unavailable")
        if expected_window is not None and not _same_window(
            expected_window,
            foreground.window_ref,
        ):
            mismatch_attempts = tuple(
                AnchorAttempt(
                    source,
                    "skipped",
                    "expected_window_mismatch",
                    budget_ms=self._budget_ms,
                )
                for source in CARET_ANCHOR_SOURCES
            )
            return CaretAnchorObservation(
                "target_changed",
                None,
                foreground.window_ref,
                None,
                mismatch_attempts,
                max(0.0, self._monotonic()),
                _elapsed_ms(started, self._monotonic()),
            )

        attempts: list[AnchorAttempt] = []
        accepted: CaretAnchor | None = None
        element_ref: ElementRef | None = None
        for source in CARET_ANCHOR_SOURCES:
            if accepted is not None:
                attempts.append(
                    AnchorAttempt(
                        source,
                        "skipped",
                        "preceding_source_accepted",
                        budget_ms=self._budget_ms,
                    )
                )
                continue
            if source in {"text_pattern2", "text_selection", "focused_element"}:
                attempt, rect, found_element = self._attempt_uia(
                    cast(UiaSource, source),
                    foreground,
                )
            else:
                attempt, rect = self._attempt_native(source, foreground)
                found_element = None
            attempts.append(attempt)
            if rect is not None and attempt.status == "accepted":
                accepted = CaretAnchor(rect, source)
                element_ref = found_element

        try:
            final_foreground = self._native.capture_foreground()
        except Exception as error:  # noqa: BLE001
            self._record_error(_exception_detail("foreground_recheck", error))
            final_foreground = None
        now = self._monotonic()
        if final_foreground is None or not _same_window(
            foreground.window_ref,
            final_foreground.window_ref,
        ):
            return CaretAnchorObservation(
                "target_changed",
                None,
                foreground.window_ref,
                element_ref,
                tuple(attempts),
                max(0.0, now),
                _elapsed_ms(started, now),
            )
        status: Literal["available", "unavailable"] = (
            "available" if accepted is not None else "unavailable"
        )
        return CaretAnchorObservation(
            status,
            accepted,
            foreground.window_ref,
            element_ref,
            tuple(attempts),
            max(0.0, now),
            _elapsed_ms(started, now),
        )

    def diagnostics(self) -> CaretAnchorDiagnostics:
        with self._lock:
            workers = (self._active, *self._retired)
            return CaretAnchorDiagnostics(
                True,
                stopped=self._stopped,
                worker_generation=self._active.generation,
                worker_replacements=self._replacements,
                busy_workers=sum(
                    worker.current is not None and not worker.current.done.is_set()
                    for worker in workers
                ),
                late_results_discarded=self._late_results,
                observations=self._observations,
                last_error=self._last_error,
            )

    def stop(self, deadline_monotonic: float) -> bool:
        if (
            not isinstance(deadline_monotonic, int | float)
            or isinstance(deadline_monotonic, bool)
            or math.isnan(deadline_monotonic)
        ):
            raise TypeError("caret provider stop deadline must be numeric")
        with self._lock:
            if self._stopped:
                workers = (self._active, *self._retired)
            else:
                self._stopped = True
                workers = (self._active, *self._retired)
                for worker in workers:
                    worker.stop()
        all_stopped = True
        for worker in workers:
            remaining = max(0.0, deadline_monotonic - self._monotonic())
            current = worker.current
            if remaining > 0 and (current is None or current.done.is_set()):
                worker.join(remaining)
            if worker.alive:
                # Never synchronously join an in-flight provider call beyond the deadline.
                all_stopped = False
        return all_stopped

    def _attempt_uia(
        self,
        source: UiaSource,
        foreground: NativeForeground,
    ) -> tuple[AnchorAttempt, Rect | None, ElementRef | None]:
        started = self._monotonic()
        with self._lock:
            worker = self._active
            current = worker.current
            replacements_exhausted = self._replacements >= 1
        if current is not None and not current.done.is_set():
            reason = (
                "worker_replacement_exhausted"
                if replacements_exhausted
                else "provider_busy"
            )
            return (
                AnchorAttempt(
                    source,
                    "skipped",
                    reason,
                    elapsed_ms=_elapsed_ms(started, self._monotonic()),
                    budget_ms=self._budget_ms,
                    last_operation=current.source,
                    worker_generation=worker.generation,
                ),
                None,
                None,
            )
        request = _WorkerRequest(
            source,
            foreground,
            started + self._budget_ms / 1000.0,
            threading.Event(),
        )
        if not worker.submit(request):
            return (
                AnchorAttempt(
                    source,
                    "skipped",
                    "provider_busy",
                    elapsed_ms=_elapsed_ms(started, self._monotonic()),
                    budget_ms=self._budget_ms,
                    worker_generation=worker.generation,
                ),
                None,
                None,
            )
        remaining = max(0.0, request.deadline_monotonic - self._monotonic())
        completed = request.done.wait(remaining)
        now = self._monotonic()
        if not completed:
            request.abandoned = True
            return (
                AnchorAttempt(
                    source,
                    "timeout",
                    "provider_call_in_flight",
                    elapsed_ms=_elapsed_ms(started, now),
                    budget_ms=self._budget_ms,
                    last_operation=source,
                    worker_generation=worker.generation,
                ),
                None,
                None,
            )
        worker.clear_completed(request)
        result = request.result or UiaAnchorResult(
            "unavailable",
            "provider_returned_no_result",
        )
        status = "accepted" if result.status == "available" else result.status
        return (
            AnchorAttempt(
                source,
                status,
                result.reason,
                elapsed_ms=_elapsed_ms(started, now),
                budget_ms=self._budget_ms,
                detail=_bounded(result.detail),
                last_operation=result.last_operation,
                completed_calls=result.completed_calls,
                worker_generation=worker.generation,
            ),
            result.rect,
            result.element_ref,
        )

    def _attempt_native(
        self,
        source: CaretAnchorSource,
        foreground: NativeForeground,
    ) -> tuple[AnchorAttempt, Rect | None]:
        started = self._monotonic()
        status: Literal["accepted", "unavailable", "invalid"] = "unavailable"
        reason = "native_source_unavailable"
        detail = ""
        rect: Rect | None = None
        last_operation = ""
        calls = 0
        try:
            if source == "gui_thread":
                last_operation = "GetGUIThreadInfo"
                info = self._native.gui_thread_info(foreground.hwnd)
                calls += 1
                if info is None or info.hwnd_caret <= 0 or info.caret_rect is None:
                    reason = "native_caret_unavailable"
                elif not _native_owner_matches(
                    self._native,
                    info.hwnd_caret,
                    foreground.hwnd,
                ):
                    calls += 2
                    status, reason = "invalid", "owner_mismatch"
                else:
                    calls += 2
                    last_operation = "LogicalToPhysicalPointForPerMonitorDPI"
                    rect = self._native.caret_rect_to_physical(
                        info.hwnd_caret,
                        info.caret_rect,
                    )
                    calls += 1
                    if rect is None:
                        status, reason = "invalid", "coordinate_conversion_failed"
                    else:
                        rect = _usable_rect(rect, self._native.virtual_screen())
                        calls += 1
                        if rect is None:
                            status, reason = "invalid", "offscreen_geometry"
                        else:
                            status, reason = "accepted", "native_caret"
            elif source == "focused_window":
                last_operation = "GetGUIThreadInfo"
                info = self._native.gui_thread_info(foreground.hwnd)
                calls += 1
                hwnd = 0 if info is None else info.hwnd_focus
                if hwnd <= 0 or not self._native.is_window(hwnd):
                    calls += int(hwnd > 0)
                    reason = "focused_window_unavailable"
                elif not _native_owner_matches(
                    self._native,
                    hwnd,
                    foreground.hwnd,
                ):
                    calls += 2
                    status, reason = "invalid", "owner_mismatch"
                elif not self._native.is_window_visible(hwnd):
                    calls += 3
                    status, reason = "invalid", "focused_window_not_visible"
                else:
                    calls += 3
                    last_operation = "GetWindowRect"
                    bounds = self._native.window_rect(hwnd)
                    calls += 1
                    bounds = None if bounds is None else _usable_rect(
                        bounds,
                        self._native.virtual_screen(),
                    )
                    calls += 1
                    if bounds is None:
                        status, reason = "invalid", "focused_window_bounds_invalid"
                    else:
                        rect = _lower_left_anchor(bounds)
                        status, reason = "accepted", "focused_window_bounds"
            elif source == "foreground_window":
                last_operation = "GetWindowRect"
                bounds = self._native.window_rect(foreground.hwnd)
                calls += 1
                bounds = None if bounds is None else _usable_rect(
                    bounds,
                    self._native.virtual_screen(),
                )
                calls += 1
                if bounds is None:
                    status, reason = "invalid", "foreground_window_bounds_invalid"
                else:
                    rect = Rect(
                        bounds.x + bounds.width // 2,
                        bounds.y + bounds.height // 2,
                        1,
                        1,
                    )
                    status, reason = "accepted", "foreground_window_center"
            else:
                status, reason = "invalid", "unsupported_native_source"
        except Exception as error:  # noqa: BLE001
            status, reason = "unavailable", "native_exception"
            detail = _exception_detail(source, error)
        return (
            AnchorAttempt(
                source,
                status,
                reason,
                elapsed_ms=_elapsed_ms(started, self._monotonic()),
                budget_ms=self._budget_ms,
                detail=detail,
                last_operation=last_operation,
                completed_calls=calls,
            ),
            rect,
        )

    def _refresh_workers(self) -> None:
        with self._lock:
            for retired in self._retired:
                request = retired.current
                if request is not None and request.done.is_set():
                    retired.clear_completed(request)
                    if request.abandoned:
                        self._late_results += 1
            current = self._active.current
            if current is None:
                return
            if current.done.is_set():
                self._active.clear_completed(current)
                if current.abandoned:
                    self._late_results += 1
                return
            if not current.abandoned or self._replacements >= 1:
                return
            retired = self._active
            retired.retire()
            self._retired.append(retired)
            self._replacements += 1
            self._active = self._new_worker(retired.generation + 1)

    def _new_worker(self, generation: int) -> _ProviderWorker:
        return _ProviderWorker(
            generation,
            self._session_factory,
            thread_factory=self._thread_factory,
        )

    def _finish_unavailable(
        self,
        started: float,
        window_ref: WindowRef | None,
        reason: str,
    ) -> CaretAnchorObservation:
        attempts = tuple(
            AnchorAttempt(
                source,
                "skipped",
                reason,
                budget_ms=self._budget_ms,
            )
            for source in CARET_ANCHOR_SOURCES
        )
        now = self._monotonic()
        return CaretAnchorObservation(
            "unavailable",
            None,
            window_ref,
            None,
            attempts,
            max(0.0, now),
            _elapsed_ms(started, now),
        )

    def _record_error(self, detail: str) -> None:
        with self._lock:
            self._last_error = _bounded(detail)


class CtypesCaretNativeBindings:
    """Physical-pixel Win32 reads used by native fallback sources."""

    def __init__(self, user32: Any | None = None) -> None:
        win_dll = getattr(ctypes, "WinDLL", None)
        if user32 is None:
            if win_dll is None:
                raise OSError("ctypes.WinDLL is unavailable on this platform")
            user32 = win_dll("user32", use_last_error=True)
        self._user32 = user32
        self._window_api = CtypesWindowApi()
        self._configure()

    def _configure(self) -> None:
        user32 = self._user32
        user32.GetForegroundWindow.argtypes = ()
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.GetWindowThreadProcessId.argtypes = (
            wintypes.HWND,
            ctypes.POINTER(wintypes.DWORD),
        )
        user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        user32.GetGUIThreadInfo.argtypes = (
            wintypes.DWORD,
            ctypes.POINTER(_GUITHREADINFO),
        )
        user32.GetGUIThreadInfo.restype = wintypes.BOOL
        user32.GetWindowRect.argtypes = (wintypes.HWND, wintypes.LPRECT)
        user32.GetWindowRect.restype = wintypes.BOOL
        user32.GetAncestor.argtypes = (wintypes.HWND, wintypes.UINT)
        user32.GetAncestor.restype = wintypes.HWND
        user32.IsWindow.argtypes = (wintypes.HWND,)
        user32.IsWindow.restype = wintypes.BOOL
        user32.IsWindowVisible.argtypes = (wintypes.HWND,)
        user32.IsWindowVisible.restype = wintypes.BOOL
        user32.ClientToScreen.argtypes = (wintypes.HWND, wintypes.LPPOINT)
        user32.ClientToScreen.restype = wintypes.BOOL
        user32.GetSystemMetrics.argtypes = (ctypes.c_int,)
        user32.GetSystemMetrics.restype = ctypes.c_int
        get_context = getattr(user32, "GetWindowDpiAwarenessContext", None)
        if get_context is not None:
            get_context.argtypes = (wintypes.HWND,)
            get_context.restype = ctypes.c_void_p
        set_context = getattr(user32, "SetThreadDpiAwarenessContext", None)
        if set_context is not None:
            set_context.argtypes = (ctypes.c_void_p,)
            set_context.restype = ctypes.c_void_p
        logical_to_physical = getattr(
            user32,
            "LogicalToPhysicalPointForPerMonitorDPI",
            None,
        )
        if logical_to_physical is not None:
            logical_to_physical.argtypes = (wintypes.HWND, wintypes.LPPOINT)
            logical_to_physical.restype = wintypes.BOOL

    def capture_foreground(self) -> NativeForeground | None:
        hwnd = _handle(self._user32.GetForegroundWindow())
        if hwnd <= 0:
            return None
        pid = self._window_api.window_process_id(hwnd)
        if pid <= 0:
            return None
        rect = self.window_rect(hwnd)
        if rect is None:
            return None
        return NativeForeground(
            hwnd,
            make_window_ref(hwnd, pid, self._window_api.process_create_time(pid)),
            rect,
        )

    def gui_thread_info(self, foreground_hwnd: int) -> NativeGuiThreadInfo | None:
        process_id = wintypes.DWORD()
        thread_id = int(
            self._user32.GetWindowThreadProcessId(
                foreground_hwnd,
                ctypes.byref(process_id),
            )
        )
        if thread_id <= 0:
            return None
        info = _GUITHREADINFO()
        info.cbSize = ctypes.sizeof(info)
        if not self._user32.GetGUIThreadInfo(thread_id, ctypes.byref(info)):
            return None
        caret = info.rcCaret
        rect = Rect(
            int(caret.left),
            int(caret.top),
            int(caret.right - caret.left),
            int(caret.bottom - caret.top),
        )
        return NativeGuiThreadInfo(
            _handle(info.hwndFocus),
            _handle(info.hwndCaret),
            rect,
        )

    def caret_rect_to_physical(self, hwnd: int, rect: Rect) -> Rect | None:
        if hwnd <= 0 or rect.width < 0 or rect.height <= 0:
            return None
        get_context = getattr(self._user32, "GetWindowDpiAwarenessContext", None)
        set_context = getattr(self._user32, "SetThreadDpiAwarenessContext", None)
        logical_to_physical = getattr(
            self._user32,
            "LogicalToPhysicalPointForPerMonitorDPI",
            None,
        )
        if logical_to_physical is None:
            return None
        if get_context is None or set_context is None:
            return None
        target_context = get_context(hwnd)
        if not target_context:
            return None
        previous = set_context(target_context)
        if not previous:
            return None
        try:
            first = wintypes.POINT(rect.x, rect.y)
            second = wintypes.POINT(rect.x + rect.width, rect.y + rect.height)
            if not self._user32.ClientToScreen(hwnd, ctypes.byref(first)):
                return None
            if not self._user32.ClientToScreen(hwnd, ctypes.byref(second)):
                return None
            if not logical_to_physical(hwnd, ctypes.byref(first)):
                return None
            if not logical_to_physical(hwnd, ctypes.byref(second)):
                return None
            width = int(second.x - first.x)
            height = int(second.y - first.y)
            if height <= 0 or width < 0:
                return None
            return Rect(int(first.x), int(first.y), max(1, width), height)
        finally:
            if previous and set_context is not None:
                set_context(previous)

    def window_rect(self, hwnd: int) -> Rect | None:
        value = wintypes.RECT()
        if hwnd <= 0:
            return None
        setter = getattr(self._user32, "SetThreadDpiAwarenessContext", None)
        if setter is None:
            return None
        previous = setter(ctypes.c_void_p(_PER_MONITOR_AWARE_V2))
        if not previous:
            return None
        try:
            if not self._user32.GetWindowRect(hwnd, ctypes.byref(value)):
                return None
        finally:
            # GetWindowRect is interpreted once in a PMv2 thread context.
            if previous and setter is not None:
                setter(previous)
        width = int(value.right - value.left)
        height = int(value.bottom - value.top)
        if width <= 0 or height <= 0:
            return None
        return Rect(int(value.left), int(value.top), width, height)

    def root_window(self, hwnd: int) -> int:
        return _handle(self._user32.GetAncestor(hwnd, _GA_ROOT)) if hwnd > 0 else 0

    def is_window(self, hwnd: int) -> bool:
        return bool(hwnd > 0 and self._user32.IsWindow(hwnd))

    def is_window_visible(self, hwnd: int) -> bool:
        return bool(hwnd > 0 and self._user32.IsWindowVisible(hwnd))

    def virtual_screen(self) -> Rect | None:
        rect = Rect(
            int(self._user32.GetSystemMetrics(_SM_XVIRTUALSCREEN)),
            int(self._user32.GetSystemMetrics(_SM_YVIRTUALSCREEN)),
            int(self._user32.GetSystemMetrics(_SM_CXVIRTUALSCREEN)),
            int(self._user32.GetSystemMetrics(_SM_CYVIRTUALSCREEN)),
        )
        return rect if rect.width > 0 and rect.height > 0 else None


@dataclass(frozen=True)
class _CaretUiaDefinitions:
    create_automation: Callable[[], Any]
    text_pattern_id: int
    text_pattern_interface: type[Any]
    text_pattern2_id: int | None
    text_pattern2_interface: type[Any] | None


class ComtypesCaretUiaSession:
    """One worker-thread COM apartment and its UIA automation object."""

    def __init__(
        self,
        definitions: _CaretUiaDefinitions,
        native: CaretNativeBindings,
        *,
        monotonic: MonotonicClock,
        ole32: RawOle32 | None = None,
    ) -> None:
        self._definitions = definitions
        self._native = native
        self._monotonic = monotonic
        self._ole32 = ole32 or RawOle32()
        result = self._ole32.co_initialize_mta()
        if result not in {_S_OK, _S_FALSE}:
            raise OSError(f"uia_mta_initialization_failed: hresult=0x{result:08X}")
        self._initialized = True
        try:
            self._automation = definitions.create_automation()
        except BaseException:
            self._ole32.co_uninitialize()
            self._initialized = False
            raise

    def attempt(
        self,
        source: UiaSource,
        foreground: NativeForeground,
        deadline_monotonic: float,
    ) -> UiaAnchorResult:
        invoke = _AttemptInvoker(
            self._automation,
            deadline_monotonic,
            self._monotonic,
        )
        owned: list[Any] = []
        try:
            focused = _own(
                owned,
                invoke.call("GetFocusedElement", self._automation.GetFocusedElement),
            )
            if focused is None:
                return invoke.result("unavailable", "focused_element_unavailable")
            element_ref, owner_matches = self._element_ref(
                invoke,
                focused,
                foreground,
            )
            if not owner_matches:
                return invoke.result("invalid", "owner_mismatch")
            if source == "focused_element":
                raw = invoke.call(
                    "CurrentBoundingRectangle",
                    lambda: focused.CurrentBoundingRectangle,
                )
                rect = parse_uia_bounding_rect(raw)
                rect = None if rect is None else _usable_rect(
                    rect,
                    self._native.virtual_screen(),
                )
                if rect is None:
                    return invoke.result("invalid", "focused_element_bounds_invalid")
                return invoke.result(
                    "available",
                    "focused_element_bounds",
                    rect=_lower_left_anchor(rect),
                    element_ref=element_ref,
                )
            if source == "text_pattern2":
                if (
                    self._definitions.text_pattern2_id is None
                    or self._definitions.text_pattern2_interface is None
                ):
                    return invoke.result("unavailable", "text_pattern2_definitions_unavailable")
                pattern = self._pattern(
                    invoke,
                    owned,
                    focused,
                    self._definitions.text_pattern2_id,
                    self._definitions.text_pattern2_interface,
                )
                if pattern is None:
                    return invoke.result("unavailable", "pattern_unavailable")
                raw = invoke.call("GetCaretRange", pattern.GetCaretRange)
                active, text_range = split_caret_range_result(raw)
                if text_range is None:
                    return invoke.result("invalid", "caret_range_missing")
                if not bool(active):
                    return invoke.result("unavailable", "caret_inactive")
                text_range = _own(owned, text_range)
                rect, reason = self._range_anchor(
                    invoke,
                    owned,
                    text_range,
                    collapse_selection=False,
                )
            else:
                pattern = self._pattern(
                    invoke,
                    owned,
                    focused,
                    self._definitions.text_pattern_id,
                    self._definitions.text_pattern_interface,
                )
                if pattern is None:
                    return invoke.result("unavailable", "pattern_unavailable")
                ranges = _own(owned, invoke.call("GetSelection", pattern.GetSelection))
                if ranges is None:
                    return invoke.result("invalid", "selection_ranges_missing")
                length = invoke.call("selection.Length", lambda: ranges.Length)
                if type(length) is not int or length < 1:
                    return invoke.result("unavailable", "selection_empty")
                text_range = _own(
                    owned,
                    invoke.call("selection.GetElement", lambda: ranges.GetElement(0)),
                )
                if text_range is None:
                    return invoke.result("invalid", "selection_range_missing")
                rect, reason = self._range_anchor(
                    invoke,
                    owned,
                    text_range,
                    collapse_selection=True,
                )
            if rect is None:
                return invoke.result("invalid", reason)
            rect = _usable_rect(rect, self._native.virtual_screen())
            if rect is None:
                return invoke.result("invalid", "offscreen_geometry")
            return invoke.result(
                "available",
                reason,
                rect=rect,
                element_ref=element_ref,
            )
        except _AttemptBudgetExpired as error:
            return invoke.result("timeout", "attempt_budget_exhausted", detail=str(error))
        except Exception as error:  # noqa: BLE001
            return invoke.result(
                "unavailable",
                "provider_exception",
                detail=_exception_detail(invoke.last_operation or source, error),
            )
        finally:
            release_uia_pointers(owned)

    def close(self) -> None:
        automation = getattr(self, "_automation", None)
        self._automation = None
        del automation
        if self._initialized:
            self._initialized = False
            self._ole32.co_uninitialize()

    def _pattern(
        self,
        invoke: _AttemptInvoker,
        owned: list[Any],
        focused: Any,
        pattern_id: int,
        interface: type[Any],
    ) -> Any | None:
        raw = invoke.call(
            "GetCurrentPatternAs",
            lambda: focused.GetCurrentPatternAs(pattern_id, interface._iid_),
        )
        address = getattr(raw, "value", raw)
        if not isinstance(address, int) or isinstance(address, bool) or address <= 0:
            return None
        pattern = ctypes.cast(ctypes.c_void_p(address), ctypes.POINTER(interface))
        return _own(owned, pattern)

    def _element_ref(
        self,
        invoke: _AttemptInvoker,
        focused: Any,
        foreground: NativeForeground,
    ) -> tuple[ElementRef | None, bool]:
        try:
            hwnd = int(
                invoke.call(
                    "CurrentNativeWindowHandle",
                    lambda: focused.CurrentNativeWindowHandle,
                )
                or 0
            )
            if hwnd > 0 and not _native_owner_matches(
                self._native,
                hwnd,
                foreground.hwnd,
            ):
                return None, False
            runtime_id = normalize_runtime_id(
                invoke.call("GetRuntimeId", focused.GetRuntimeId)
            )
        except Exception:  # noqa: BLE001
            return None, True
        encoded = encode_element_ref(foreground.window_ref.opaque_id, runtime_id)
        return (
            None if encoded is None else ElementRef("windows", encoded),
            True,
        )

    def _range_anchor(
        self,
        invoke: _AttemptInvoker,
        owned: list[Any],
        source_range: Any,
        *,
        collapse_selection: bool,
    ) -> tuple[Rect | None, str]:
        clone = _own(owned, invoke.call("Clone", source_range.Clone))
        if clone is None:
            return None, "range_clone_missing"
        comparison = invoke.call(
            "CompareEndpoints",
            lambda: clone.CompareEndpoints(
                _TEXT_PATTERN_RANGE_ENDPOINT_START,
                clone,
                _TEXT_PATTERN_RANGE_ENDPOINT_END,
            ),
        )
        collapsed = comparison == 0
        approximation = False
        if collapse_selection and not collapsed:
            invoke.call(
                "MoveEndpointByRange",
                lambda: clone.MoveEndpointByRange(
                    _TEXT_PATTERN_RANGE_ENDPOINT_END,
                    clone,
                    _TEXT_PATTERN_RANGE_ENDPOINT_START,
                ),
            )
            collapsed = True
            approximation = True
        rectangles = parse_uia_rectangles(
            invoke.call("GetBoundingRectangles", clone.GetBoundingRectangles)
        )
        if collapsed and rectangles:
            return _caret_rect(rectangles[0]), (
                "selection_start_approximation" if approximation else "collapsed_range"
            )

        expanded = _own(owned, invoke.call("Clone", clone.Clone))
        if expanded is None:
            return None, "range_expansion_clone_missing"
        moved = invoke.call(
            "MoveEndpointByUnit",
            lambda: expanded.MoveEndpointByUnit(
                _TEXT_PATTERN_RANGE_ENDPOINT_END,
                _TEXT_UNIT_CHARACTER,
                1,
            ),
        )
        if isinstance(moved, int) and moved > 0:
            rectangles = parse_uia_rectangles(
                invoke.call(
                    "GetBoundingRectangles",
                    expanded.GetBoundingRectangles,
                )
            )
            if rectangles:
                direction = self._range_direction(invoke, expanded)
                if direction == "ltr":
                    return _leading_edge(rectangles[0]), "expanded_following_character"
                if direction == "rtl":
                    return _trailing_edge(rectangles[0]), "expanded_following_character_rtl"

        preceding = _own(owned, invoke.call("Clone", clone.Clone))
        if preceding is None:
            return None, "preceding_character_clone_missing"
        moved = invoke.call(
            "MoveEndpointByUnit",
            lambda: preceding.MoveEndpointByUnit(
                _TEXT_PATTERN_RANGE_ENDPOINT_START,
                _TEXT_UNIT_CHARACTER,
                -1,
            ),
        )
        if isinstance(moved, int) and moved < 0:
            rectangles = parse_uia_rectangles(
                invoke.call(
                    "GetBoundingRectangles",
                    preceding.GetBoundingRectangles,
                )
            )
            if len(rectangles) == 1:
                direction = self._range_direction(invoke, preceding)
                if direction == "ltr":
                    return (
                        _trailing_edge(rectangles[0]),
                        "preceding_character_trailing_edge",
                    )
                if direction == "rtl":
                    return (
                        _leading_edge(rectangles[0]),
                        "preceding_character_trailing_edge_rtl",
                    )
        return None, "range_geometry_unavailable"

    def _range_direction(
        self,
        invoke: _AttemptInvoker,
        text_range: Any,
    ) -> Literal["ltr", "rtl"] | None:
        get_text = getattr(text_range, "GetText", None)
        if not callable(get_text):
            return None
        text = invoke.call("GetText", lambda: get_text(-1))
        if not isinstance(text, str):
            return None
        directions = {
            "rtl" if unicodedata.bidirectional(character) in {"R", "AL"} else "ltr"
            for character in text
            if unicodedata.bidirectional(character) in {"L", "R", "AL"}
        }
        if len(directions) != 1:
            return None
        return cast(Literal["ltr", "rtl"], directions.pop())


class _AttemptBudgetExpired(RuntimeError):
    pass


class _AttemptInvoker:
    def __init__(
        self,
        automation: Any,
        deadline: float,
        monotonic: MonotonicClock,
    ) -> None:
        self._automation = automation
        self._deadline = deadline
        self._monotonic = monotonic
        self.completed_calls = 0
        self.last_operation = ""

    def call(self, operation: str, callback: Callable[[], Any]) -> Any:
        self.last_operation = operation
        remaining_ms = math.floor((self._deadline - self._monotonic()) * 1000)
        if remaining_ms < 1:
            raise _AttemptBudgetExpired(f"deadline before {operation}")
        self._automation.ConnectionTimeout = remaining_ms
        self._automation.TransactionTimeout = remaining_ms
        if self._monotonic() >= self._deadline:
            raise _AttemptBudgetExpired(f"deadline before {operation}")
        value = callback()
        self.completed_calls += 1
        if self._monotonic() >= self._deadline:
            raise _AttemptBudgetExpired(f"deadline after {operation}")
        return value

    def result(
        self,
        status: Literal["available", "unavailable", "invalid", "timeout"],
        reason: str,
        *,
        rect: Rect | None = None,
        element_ref: ElementRef | None = None,
        detail: str = "",
    ) -> UiaAnchorResult:
        return UiaAnchorResult(
            status,
            reason,
            rect,
            element_ref,
            _bounded(detail),
            self.last_operation,
            self.completed_calls,
        )


def parse_uia_rectangles(value: object) -> tuple[Rect, ...]:
    """Parse complete UIA left/top/width/height groups and round outwards."""

    if value is None or isinstance(value, str | bytes) or not isinstance(value, Iterable):
        return ()
    try:
        parts = tuple(float(item) for item in value)
    except (TypeError, ValueError, OverflowError):
        return ()
    if not parts or len(parts) % 4:
        return ()
    rectangles: list[Rect] = []
    for index in range(0, len(parts), 4):
        left, top, width, height = parts[index : index + 4]
        if not all(math.isfinite(item) for item in (left, top, width, height)):
            return ()
        if width < 0 or height <= 0:
            return ()
        right = left + width
        bottom = top + height
        x = math.floor(left)
        y = math.floor(top)
        rectangles.append(
            Rect(
                x,
                y,
                max(1, math.ceil(right) - x),
                max(1, math.ceil(bottom) - y),
            )
        )
    return tuple(rectangles)


def parse_uia_bounding_rect(value: object) -> Rect | None:
    """Normalize a UIA bounding rectangle object or four-value sequence."""

    names = ("left", "top", "right", "bottom")
    if all(hasattr(value, name) for name in names):
        try:
            left, top, right, bottom = (
                float(getattr(value, name)) for name in names
            )
        except (TypeError, ValueError, OverflowError):
            return None
        return _outward_rect(left, top, right - left, bottom - top)
    if isinstance(value, str | bytes) or not isinstance(value, Iterable):
        return None
    try:
        parts = tuple(float(item) for item in value)
    except (TypeError, ValueError, OverflowError):
        return None
    if len(parts) != 4:
        return None
    left, top, width, height = parts
    # UIA array-shaped values are always x/y/width/height; only named records use edges.
    return _outward_rect(left, top, width, height)


def _outward_rect(left: float, top: float, width: float, height: float) -> Rect | None:
    if not all(math.isfinite(item) for item in (left, top, width, height)):
        return None
    if width < 0 or height <= 0:
        return None
    x, y = math.floor(left), math.floor(top)
    return Rect(
        x,
        y,
        max(1, math.ceil(left + width) - x),
        max(1, math.ceil(top + height) - y),
    )


def _default_uia_session_factory(
    native: CaretNativeBindings,
    monotonic: MonotonicClock,
) -> CaretUiaSessionFactory:
    preload = ComtypesLoader().preload()
    if not preload.available or preload.definitions is None:
        diagnostic = preload.diagnostic or "uia_preload_unavailable"

        def unavailable(_generation: int) -> CaretUiaSession:
            raise OSError(diagnostic)

        return unavailable
    client = importlib.import_module("comtypes.client")
    module = importlib.import_module("comtypes.gen.UIAutomationClient")

    def create_automation() -> Any:
        return client.CreateObject(
            module.CUIAutomation8,
            interface=module.IUIAutomation2,
        )

    text2_id = getattr(module, "UIA_TextPattern2Id", None)
    text2_interface = getattr(module, "IUIAutomationTextPattern2", None)
    definitions = _CaretUiaDefinitions(
        create_automation,
        int(module.UIA_TextPatternId),
        module.IUIAutomationTextPattern,
        int(text2_id) if isinstance(text2_id, int) else None,
        text2_interface,
    )

    def create(_generation: int) -> CaretUiaSession:
        return ComtypesCaretUiaSession(
            definitions,
            native,
            monotonic=monotonic,
        )

    return create


def _usable_rect(rect: Rect, virtual: Rect | None) -> Rect | None:
    if rect.width <= 0 or rect.height <= 0:
        return None
    if virtual is None:
        return rect
    if (
        rect.x + rect.width <= virtual.x
        or rect.y + rect.height <= virtual.y
        or rect.x >= virtual.x + virtual.width
        or rect.y >= virtual.y + virtual.height
    ):
        return None
    return rect


def _lower_left_anchor(rect: Rect) -> Rect:
    return Rect(
        rect.x + min(1, rect.width - 1),
        rect.y + max(0, rect.height - 2),
        1,
        1,
    )


def _caret_rect(rect: Rect) -> Rect:
    return Rect(rect.x, rect.y, max(1, rect.width), rect.height)


def _leading_edge(rect: Rect) -> Rect:
    return Rect(rect.x, rect.y, 1, rect.height)


def _trailing_edge(rect: Rect) -> Rect:
    return Rect(rect.x + max(0, rect.width - 1), rect.y, 1, rect.height)


def _same_window(expected: WindowRef, current: WindowRef) -> bool:
    if expected == current:
        return True
    left, right = parse_window_ref(expected), parse_window_ref(current)
    if left is None or right is None or left[:2] != right[:2]:
        return False
    return left[2] == 0 or right[2] == 0 or left[2] == right[2]


def _native_owner_matches(
    native: CaretNativeBindings,
    child_hwnd: int,
    foreground_hwnd: int,
) -> bool:
    """Require two live root handles; equal zeroes are not ownership evidence."""

    child_root = native.root_window(child_hwnd)
    foreground_root = native.root_window(foreground_hwnd)
    return child_root > 0 and foreground_root > 0 and child_root == foreground_root


def _own(owned: list[Any], value: Any) -> Any:
    if value is not None:
        owned.append(value)
    return value


def _validate_positive_rect(rect: Rect, label: str) -> None:
    if not isinstance(rect, Rect) or rect.width <= 0 or rect.height <= 0:
        raise ValueError(f"{label} rectangle must have positive dimensions")


def _elapsed_ms(started: float, now: float) -> float:
    return max(0.0, (now - started) * 1000.0)


def _bounded(value: str) -> str:
    return " ".join(str(value).split())[:_MAX_DETAIL]


def _exception_detail(operation: str, error: BaseException) -> str:
    return _bounded(f"{operation}:{type(error).__name__}:{error}")


def _handle(value: object) -> int:
    raw = getattr(value, "value", value)
    if raw is None:
        return 0
    if not isinstance(raw, int):
        raise TypeError("native window handle must be integer-like")
    return raw


__all__ = [
    "CaretNativeBindings",
    "CaretUiaSession",
    "CaretUiaSessionFactory",
    "ComtypesCaretUiaSession",
    "CtypesCaretNativeBindings",
    "NativeForeground",
    "NativeGuiThreadInfo",
    "UiaAnchorResult",
    "WindowsCaretAnchorProvider",
    "parse_uia_bounding_rect",
    "parse_uia_rectangles",
]
