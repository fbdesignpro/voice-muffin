# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import importlib
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType
from typing import Protocol, cast

from voice_muffin.context.generation import NativePointerEvent, NativePointerSnapshot

NATIVE_HOOK_STARTUP_TIMEOUT_MS = 1000
_DEFAULT_STOP_TIMEOUT_MS = 1000


class _NativeHooks(Protocol):
    READY_OK: int
    READY_TIMEOUT: int
    READY_STOPPED: int
    READY_FOREGROUND_HOOK_FAILED: int
    READY_KEYBOARD_HOOK_FAILED: int
    READY_MOUSE_HOOK_FAILED: int
    READY_PUMP_EXITED: int
    PumpBusyError: type[RuntimeError]

    def create_pump(self, marker: int) -> object: ...
    def create_stats_pump(self, marker: int) -> object: ...
    def set_context(self, handle: object, enabled: bool, marker: int) -> int: ...
    def physical_snapshot(self, handle: object) -> dict[str, object]: ...

    def run_pump(self, handle: object) -> None: ...

    def wait_ready(self, handle: object, timeout_ms: int) -> int: ...

    def stop(self, handle: object) -> None: ...

    def is_running(self, handle: object) -> bool: ...

    def generation(self, handle: object) -> int: ...

    def counts(self, handle: object) -> dict[str, int]: ...

    def pointer_snapshot(self, handle: object) -> dict[str, object]: ...


ThreadFactory = Callable[..., threading.Thread]
MonotonicClock = Callable[[], float]


@dataclass(frozen=True)
class HookDiagnostics:
    status: str
    running: bool
    thread_alive: bool
    counts: dict[str, int]


@dataclass(frozen=True)
class HookStartResult:
    source: WindowsInvalidationSource | None
    status: str


class _PumpRunner:
    def __init__(self, native: _NativeHooks, handle: object) -> None:
        self.native = native
        self.handle = handle
        self.exception: BaseException | None = None
        self.exited = threading.Event()

    def __call__(self) -> None:
        try:
            self.native.run_pump(self.handle)
        except BaseException as error:
            self.exception = error
        finally:
            self.exited.set()


class WindowsInvalidationSource:
    """Bounded Python owner for one opaque native hook-pump run."""

    def __init__(
        self,
        native: _NativeHooks,
        handle: object,
        runner: _PumpRunner,
        thread: threading.Thread,
        *,
        monotonic: MonotonicClock,
        startup_status: str,
    ) -> None:
        self._native = native
        self._handle = handle
        self._runner = runner
        self._thread = thread
        self._monotonic = monotonic
        self._startup_status = startup_status
        self._stop_condition = threading.Condition()
        self._stop_claimed = False
        self._stop_finished = False
        self._stop_deadline: float | None = None

    @classmethod
    def try_start(
        cls,
        marker: int,
        *,
        native: _NativeHooks | None = None,
        monotonic: MonotonicClock = time.monotonic,
        thread_factory: ThreadFactory = threading.Thread,
        keyboard_only: bool = False,
    ) -> HookStartResult:
        loaded = native or _load_native()
        if loaded is None:
            return HookStartResult(None, "native_extension_unavailable")

        startup_deadline = monotonic() + NATIVE_HOOK_STARTUP_TIMEOUT_MS / 1000
        try:
            handle = (
                loaded.create_stats_pump(marker) if keyboard_only else loaded.create_pump(marker)
            )
        except loaded.PumpBusyError:
            return HookStartResult(None, "pump_busy")
        except Exception as error:
            return HookStartResult(None, _failure_status("create_failed", error))

        runner = _PumpRunner(loaded, handle)
        thread: threading.Thread | None = None
        thread_started = False
        ownership_transferred = False
        stop_requested = False

        def request_stop_once() -> None:
            nonlocal stop_requested
            if stop_requested:
                return
            stop_requested = True
            try:
                loaded.stop(handle)
            except Exception:  # noqa: S110 -- failed-start cleanup is best effort.
                pass

        def finish_failed_start(status: str) -> HookStartResult:
            request_stop_once()
            if thread_started and thread is not None and thread is not threading.current_thread():
                thread.join(timeout=_remaining_seconds(startup_deadline, monotonic))
            return HookStartResult(None, status)

        try:
            try:
                thread = thread_factory(
                    target=runner,
                    name="voice-muffin-hooks",
                    daemon=True,
                )
            except Exception as error:
                return finish_failed_start(_failure_status("thread_create_failed", error))

            try:
                thread.start()
                thread_started = True
            except Exception as error:
                return finish_failed_start(_failure_status("thread_start_failed", error))

            remaining_ms = _remaining_whole_milliseconds(startup_deadline, monotonic)
            if remaining_ms == 0:
                return finish_failed_start("startup_timeout")

            try:
                ready_status = loaded.wait_ready(handle, remaining_ms)
            except Exception as error:
                return finish_failed_start(_failure_status("readiness_wait_failed", error))

            sampled_at = monotonic()
            if ready_status == loaded.READY_TIMEOUT or sampled_at > startup_deadline:
                return finish_failed_start("startup_timeout")
            if ready_status != loaded.READY_OK:
                return finish_failed_start(_readiness_name(loaded, ready_status))

            try:
                native_running = loaded.is_running(handle)
            except Exception as error:
                return finish_failed_start(_failure_status("running_check_failed", error))
            if not native_running or not thread.is_alive():
                return finish_failed_start("unexpected_pump_exit")

            source = cls(
                loaded,
                handle,
                runner,
                thread,
                monotonic=monotonic,
                startup_status="ready",
            )
            ownership_transferred = True
            return HookStartResult(source, "ready")
        finally:
            if not ownership_transferred:
                request_stop_once()

    @property
    def startup_status(self) -> str:
        return self._startup_status

    def generation(self) -> int:
        return self._native.generation(self._handle)

    def counts(self) -> dict[str, int]:
        return dict(self._native.counts(self._handle))

    def pointer_snapshot(self) -> NativePointerSnapshot:
        raw = self._native.pointer_snapshot(self._handle)
        counts = raw["counts"]
        events = raw["events"]
        if not isinstance(counts, dict) or not isinstance(events, tuple):
            raise TypeError("native pointer snapshot has an invalid shape")
        return NativePointerSnapshot(
            source_id=cast(int, raw["source_id"]),
            sequence=cast(int, raw["sequence"]),
            overflow=cast(int, raw["overflow"]),
            counts={str(key): int(value) for key, value in counts.items()},
            events=tuple(NativePointerEvent(*event) for event in events),
        )

    def is_running(self) -> bool:
        with self._stop_condition:
            if self._stop_claimed:
                return False
        try:
            return self._thread.is_alive() and self._native.is_running(self._handle)
        except Exception:
            return False

    def diagnostics(self) -> HookDiagnostics:
        try:
            counts = self.counts()
        except Exception:
            counts = {}
        return HookDiagnostics(
            status=self._startup_status,
            running=self.is_running(),
            thread_alive=self._thread.is_alive(),
            counts=counts,
        )

    def stop(self, deadline_monotonic: float | None = None) -> None:
        owns_stop = False
        with self._stop_condition:
            if self._stop_finished:
                return
            if not self._stop_claimed:
                self._stop_claimed = True
                self._stop_deadline = (
                    deadline_monotonic
                    if deadline_monotonic is not None
                    else self._monotonic() + _DEFAULT_STOP_TIMEOUT_MS / 1000
                )
                owns_stop = True
            shared_deadline = self._stop_deadline
            assert shared_deadline is not None

        if not owns_stop:
            with self._stop_condition:
                while not self._stop_finished:
                    remaining = shared_deadline - self._monotonic()
                    if remaining <= 0:
                        return
                    self._stop_condition.wait(timeout=remaining)
            return

        try:
            try:
                self._native.stop(self._handle)
            finally:
                if self._thread is not threading.current_thread():
                    self._thread.join(
                        timeout=max(0.0, shared_deadline - self._monotonic())
                    )
        finally:
            with self._stop_condition:
                self._stop_finished = True
                self._stop_condition.notify_all()


def _load_native() -> _NativeHooks | None:
    try:
        module = importlib.import_module("voice_muffin.platform.windows._hooks_native")
    except (ImportError, OSError):
        return None
    return cast(_NativeHooks, cast(ModuleType, module))


def _remaining_whole_milliseconds(deadline: float, monotonic: MonotonicClock) -> int:
    remaining_ms = int((deadline - monotonic()) * 1000)
    return remaining_ms if remaining_ms >= 1 else 0


def _remaining_seconds(deadline: float, monotonic: MonotonicClock) -> float:
    return max(0.0, deadline - monotonic())


def _failure_status(prefix: str, error: BaseException) -> str:
    details = " ".join(str(error).split())[:160]
    if not details:
        return f"{prefix}:{type(error).__name__}"
    return f"{prefix}:{type(error).__name__}:{details}"


def _readiness_name(native: _NativeHooks, status: int) -> str:
    names = {
        native.READY_STOPPED: "ready_stopped",
        native.READY_FOREGROUND_HOOK_FAILED: "foreground_hook_failed",
        native.READY_KEYBOARD_HOOK_FAILED: "keyboard_hook_failed",
        native.READY_MOUSE_HOOK_FAILED: "mouse_hook_failed",
        native.READY_PUMP_EXITED: "pump_exited_before_ready",
    }
    return names.get(status, f"unknown_readiness_status:{status}")


__all__ = [
    "NATIVE_HOOK_STARTUP_TIMEOUT_MS",
    "HookDiagnostics",
    "HookStartResult",
    "WindowsInvalidationSource",
]
