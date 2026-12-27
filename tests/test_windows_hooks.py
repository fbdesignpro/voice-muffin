# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

import pytest

from voice_muffin.platform.windows import hooks
from voice_muffin.platform.windows.hooks import WindowsInvalidationSource


@dataclass
class FakeHandle:
    marker: int
    ready_status: int | None
    ready: threading.Event = field(default_factory=threading.Event)
    stop_event: threading.Event = field(default_factory=threading.Event)
    running: bool = False
    generation_value: int = 0
    count_values: dict[str, int] = field(default_factory=dict)
    stop_calls: int = 0


class FakeNative:
    READY_OK = 1
    READY_TIMEOUT = 2
    READY_STOPPED = 3
    READY_FOREGROUND_HOOK_FAILED = 4
    READY_KEYBOARD_HOOK_FAILED = 5
    READY_MOUSE_HOOK_FAILED = 6
    READY_PUMP_EXITED = 7

    class PumpBusyError(RuntimeError):
        pass

    def __init__(
        self,
        ready_status: int | None = READY_OK,
        *,
        busy: bool = False,
        exit_after_ready: bool = False,
    ) -> None:
        self.ready_status = ready_status
        self.busy = busy
        self.exit_after_ready = exit_after_ready
        self.handles: list[FakeHandle] = []
        self.wait_timeouts: list[int] = []

    def create_pump(self, marker: int) -> FakeHandle:
        if self.busy:
            raise self.PumpBusyError("busy")
        handle = FakeHandle(marker, self.ready_status)
        self.handles.append(handle)
        return handle

    def run_pump(self, handle: FakeHandle) -> None:
        status = handle.ready_status
        if status is not None:
            handle.running = status == self.READY_OK
            handle.ready.set()
        if self.exit_after_ready or status not in {None, self.READY_OK}:
            handle.running = False
            return
        handle.stop_event.wait(timeout=2)
        handle.running = False

    def wait_ready(self, handle: FakeHandle, timeout_ms: int) -> int:
        self.wait_timeouts.append(timeout_ms)
        if not handle.ready.wait(timeout=timeout_ms / 1000):
            return self.READY_TIMEOUT
        assert handle.ready_status is not None
        return handle.ready_status

    def stop(self, handle: FakeHandle) -> None:
        handle.stop_calls += 1
        handle.running = False
        handle.stop_event.set()

    def is_running(self, handle: FakeHandle) -> bool:
        return handle.running

    def generation(self, handle: FakeHandle) -> int:
        return handle.generation_value

    def counts(self, handle: FakeHandle) -> dict[str, int]:
        return dict(handle.count_values)


class StartFailThread:
    def start(self) -> None:
        raise RuntimeError("thread start failed")

    def join(self, timeout: float | None = None) -> None:
        del timeout

    def is_alive(self) -> bool:
        return False


def test_missing_native_extension_disables_source(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hooks, "_load_native", lambda: None)

    result = WindowsInvalidationSource.try_start(123)

    assert result.source is None
    assert result.status == "native_extension_unavailable"


def test_successful_wrapper_exposes_run_state_counts_and_bounded_idempotent_stop() -> None:
    native = FakeNative()
    result = WindowsInvalidationSource.try_start(123, native=native)
    source = result.source
    assert source is not None
    handle = native.handles[0]
    handle.generation_value = 4
    handle.count_values = {"keyboard": 4}

    assert result.status == "ready"
    assert source.is_running()
    assert source.generation() == 4
    assert source.counts() == {"keyboard": 4}

    source.stop(time.monotonic() + 1)
    source.stop(time.monotonic() + 1)

    assert handle.stop_calls == 1
    assert not source.is_running()
    assert source.diagnostics().counts == {"keyboard": 4}


@pytest.mark.parametrize(
    ("status", "name"),
    [
        (FakeNative.READY_STOPPED, "ready_stopped"),
        (FakeNative.READY_FOREGROUND_HOOK_FAILED, "foreground_hook_failed"),
        (FakeNative.READY_KEYBOARD_HOOK_FAILED, "keyboard_hook_failed"),
        (FakeNative.READY_MOUSE_HOOK_FAILED, "mouse_hook_failed"),
        (FakeNative.READY_PUMP_EXITED, "pump_exited_before_ready"),
    ],
)
def test_named_native_startup_failures_disable_speculation_and_stop_once(
    status: int,
    name: str,
) -> None:
    native = FakeNative(status)

    result = WindowsInvalidationSource.try_start(321, native=native)

    assert result == hooks.HookStartResult(None, name)
    assert native.handles[0].stop_calls == 1


def test_readiness_timeout_uses_one_budget_and_requests_stop_once() -> None:
    native = FakeNative(None)

    started = time.monotonic()
    result = WindowsInvalidationSource.try_start(
        456,
        native=native,
        monotonic=lambda: 10.0,
    )
    elapsed = time.monotonic() - started

    assert result == hooks.HookStartResult(None, "startup_timeout")
    assert native.wait_timeouts == [hooks.NATIVE_HOOK_STARTUP_TIMEOUT_MS]
    assert native.handles[0].stop_calls == 1
    assert elapsed < 1.5


def test_busy_does_not_disturb_the_prior_native_run() -> None:
    native = FakeNative(busy=True)

    result = WindowsInvalidationSource.try_start(789, native=native)

    assert result == hooks.HookStartResult(None, "pump_busy")
    assert native.handles == []


def test_python_thread_start_failure_stops_unclaimed_handle_once() -> None:
    native = FakeNative()

    result = WindowsInvalidationSource.try_start(
        987,
        native=native,
        thread_factory=lambda **kwargs: StartFailThread(),  # type: ignore[arg-type]
    )

    assert result.source is None
    assert result.status.startswith("thread_start_failed:RuntimeError")
    assert native.handles[0].stop_calls == 1


def test_ready_publication_is_rejected_when_wrapper_thread_already_exited() -> None:
    native = FakeNative(exit_after_ready=True)

    result = WindowsInvalidationSource.try_start(654, native=native)

    assert result == hooks.HookStartResult(None, "unexpected_pump_exit")
    assert native.handles[0].stop_calls == 1


def test_concurrent_stops_share_one_deadline_and_one_native_stop() -> None:
    native = FakeNative()
    result = WindowsInvalidationSource.try_start(741, native=native)
    source = result.source
    assert source is not None
    deadline = time.monotonic() + 0.5
    barrier = threading.Barrier(3)
    failures: list[BaseException] = []

    def stop() -> None:
        barrier.wait()
        try:
            source.stop(deadline)
        except BaseException as error:
            failures.append(error)

    threads = [threading.Thread(target=stop) for _ in range(2)]
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        thread.join(timeout=1)

    assert failures == []
    assert native.handles[0].stop_calls == 1


def test_wrapper_accepts_readiness_at_exact_absolute_deadline() -> None:
    class BoundaryClock:
        def __init__(self) -> None:
            self.now = 10.0

        def __call__(self) -> float:
            return self.now

    class BoundaryNative(FakeNative):
        def wait_ready(self, handle: FakeHandle, timeout_ms: int) -> int:
            status = super().wait_ready(handle, timeout_ms)
            clock.now = 11.0
            return status

    clock = BoundaryClock()
    native = BoundaryNative()

    result = WindowsInvalidationSource.try_start(852, native=native, monotonic=clock)

    assert result.source is not None
    result.source.stop(11.0)


def test_fake_native_protocol_remains_structurally_usable() -> None:
    """Keep fake method signatures aligned with the private wrapper protocol."""

    native: Any = FakeNative()
    result = WindowsInvalidationSource.try_start(963, native=native)
    assert result.source is not None
    result.source.stop(time.monotonic() + 1)
