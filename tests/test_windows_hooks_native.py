# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import importlib
import importlib.util
import threading
from types import ModuleType
from typing import Any

import pytest

from voice_muffin.context.generation import EnvironmentGenerationCounter

_NATIVE_NAME = "voice_muffin.platform.windows._hooks_native"
pytestmark = [
    pytest.mark.skipif(importlib.util.find_spec(_NATIVE_NAME) is None, reason="native module absent"),
    pytest.mark.timeout(5),
]


def _native() -> Any:
    return importlib.import_module(_NATIVE_NAME)


def _start_fake(
    native: ModuleType,
    marker: int,
    *,
    failure_step: int = 0,
    pause_step: int = 0,
) -> tuple[object, threading.Thread]:
    handle = native._test_create_pump(marker, failure_step, pause_step)  # type: ignore[attr-defined]
    thread = threading.Thread(target=native.run_pump, args=(handle,), daemon=True)  # type: ignore[attr-defined]
    thread.start()
    return handle, thread


def _stop_fake(native: ModuleType, handle: object, thread: threading.Thread) -> None:
    native.stop(handle)  # type: ignore[attr-defined]
    thread.join(timeout=1)
    assert not thread.is_alive()


def test_native_exports_and_marker_validation() -> None:
    native = _native()

    assert issubclass(native.PumpBusyError, RuntimeError)
    assert len(
        {
            native.READY_OK,
            native.READY_TIMEOUT,
            native.READY_STOPPED,
            native.READY_FOREGROUND_HOOK_FAILED,
            native.READY_KEYBOARD_HOOK_FAILED,
            native.READY_MOUSE_HOOK_FAILED,
            native.READY_PUMP_EXITED,
        }
    ) == 7
    with pytest.raises(ValueError):
        native.create_pump(0)


def test_fake_callback_seam_classifies_events_and_filters_only_matching_marker() -> None:
    native = _native()
    marker = 0xCAFE
    handle, thread = _start_fake(native, marker)
    try:
        assert native.wait_ready(handle, 1000) == native.READY_OK
        for event, event_marker in (
            (native._TEST_FOREGROUND, 0),
            (native._TEST_KEY_DOWN, 0),
            (native._TEST_KEY_UP, 0),
            (native._TEST_MOUSE_BUTTON_DOWN, 0),
            (native._TEST_MOUSE_WHEEL, 0),
            (native._TEST_MOUSE_MOVE, 0),
            (native._TEST_MOUSE_DRAG, 0),
            (native._TEST_KEY_DOWN, marker),
            (native._TEST_MOUSE_BUTTON_DOWN, marker),
            (native._TEST_MOUSE_WHEEL, marker),
        ):
            native._test_emit(handle, event, event_marker)

        assert native.generation(handle) == 4
        assert native.counts(handle) == {
            "foreground": 1,
            "keyboard": 1,
            "mouse_button": 1,
            "mouse_wheel": 1,
        }
    finally:
        _stop_fake(native, handle, thread)


def test_negative_hook_codes_propagate_call_next_without_dereferencing_payload() -> None:
    native = _native()
    handle, thread = _start_fake(native, 41)
    try:
        assert native.wait_ready(handle, 1000) == native.READY_OK
        before = (native.generation(handle), native.counts(handle))

        assert native._test_negative_keyboard(1) == native._TEST_CALL_NEXT_RESULT
        assert native._test_negative_mouse(1) == native._TEST_CALL_NEXT_RESULT

        assert (native.generation(handle), native.counts(handle)) == before
    finally:
        _stop_fake(native, handle, thread)


@pytest.mark.parametrize(
    ("failure_step", "expected_status"),
    [
        (1, "READY_FOREGROUND_HOOK_FAILED"),
        (2, "READY_KEYBOARD_HOOK_FAILED"),
        (3, "READY_MOUSE_HOOK_FAILED"),
    ],
)
def test_each_hook_install_failure_is_named_and_cleans_partial_hooks(
    failure_step: int,
    expected_status: str,
) -> None:
    native = _native()
    handle, thread = _start_fake(native, 100 + failure_step, failure_step=failure_step)
    thread.join(timeout=1)

    assert not thread.is_alive()
    assert native.wait_ready(handle, 1000) == getattr(native, expected_status)
    assert not native.is_running(handle)
    assert native._test_installed_mask(handle) == 0


def test_readiness_timeout_is_local_and_later_ready_status_is_retained() -> None:
    native = _native()
    handle, thread = _start_fake(native, 200, pause_step=4)
    try:
        assert native._test_wait_paused(handle, 1000)
        assert native.wait_ready(handle, 1) == native.READY_TIMEOUT
        native._test_release(handle)
        assert native.wait_ready(handle, 1000) == native.READY_OK
        assert native.is_running(handle)
    finally:
        _stop_fake(native, handle, thread)


@pytest.mark.parametrize("pause_step", [1, 2, 3, 4])
def test_stop_during_each_install_boundary_is_bounded_and_idempotent(pause_step: int) -> None:
    native = _native()
    handle, thread = _start_fake(native, 300 + pause_step, pause_step=pause_step)
    assert native._test_wait_paused(handle, 1000)

    native.stop(handle)
    native.stop(handle)
    thread.join(timeout=1)

    assert not thread.is_alive()
    assert native.wait_ready(handle, 1000) == native.READY_STOPPED
    assert native._test_installed_mask(handle) == 0
    assert native._test_stop_count(handle) == 1


def test_stop_before_runner_claim_publishes_stopped_and_releases_busy_slot() -> None:
    native = _native()
    first = native._test_create_pump(400)

    native.stop(first)
    native.stop(first)

    assert native.wait_ready(first, 0) == native.READY_STOPPED
    assert native._test_stop_count(first) == 1
    second = native._test_create_pump(401)
    native.stop(second)
    assert native.wait_ready(second, 0) == native.READY_STOPPED


def test_concurrent_creators_admit_exactly_one_handle() -> None:
    native = _native()
    barrier = threading.Barrier(3)
    handles: list[object] = []
    failures: list[BaseException] = []

    def create(marker: int) -> None:
        barrier.wait()
        try:
            handles.append(native._test_create_pump(marker))
        except BaseException as error:
            failures.append(error)

    threads = [threading.Thread(target=create, args=(marker,)) for marker in (500, 501)]
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        thread.join(timeout=1)

    assert len(handles) == 1
    assert len(failures) == 1
    assert isinstance(failures[0], native.PumpBusyError)
    native.stop(handles[0])


def test_blocking_native_exports_release_the_gil() -> None:
    native = _native()
    handle, thread = _start_fake(native, 600, pause_step=4)
    assert native._test_wait_paused(handle, 1000)

    releaser = threading.Timer(0.05, native._test_release, args=(handle,))
    releaser.start()
    try:
        # The timer cannot enter Python if wait_ready retains the GIL.
        assert native.wait_ready(handle, 1000) == native.READY_OK
        assert thread.is_alive()
    finally:
        releaser.cancel()
        _stop_fake(native, handle, thread)


def test_old_handle_counts_remain_isolated_after_a_new_run_starts() -> None:
    native = _native()
    old, old_thread = _start_fake(native, 700)
    assert native.wait_ready(old, 1000) == native.READY_OK
    native._test_emit(old, native._TEST_KEY_DOWN, 0)
    _stop_fake(native, old, old_thread)
    old_counts = native.counts(old)

    new, new_thread = _start_fake(native, 701)
    try:
        assert native.wait_ready(new, 1000) == native.READY_OK
        native._test_emit(new, native._TEST_MOUSE_WHEEL, 0)
        assert native.counts(old) == old_counts
        assert native.counts(new)["mouse_wheel"] == 1
        assert native.counts(new)["keyboard"] == 0
    finally:
        _stop_fake(native, new, new_thread)


def test_counted_native_event_updates_the_attached_shared_generation_counter() -> None:
    native = _native()
    handle, thread = _start_fake(native, 800)

    class Source:
        def generation(self) -> int:
            return native.generation(handle)

        def counts(self) -> dict[str, int]:
            return native.counts(handle)

        def is_running(self) -> bool:
            return native.is_running(handle)

    try:
        assert native.wait_ready(handle, 1000) == native.READY_OK
        counter = EnvironmentGenerationCounter()
        counter.attach(Source())
        captured_generation = counter.generation()

        native._test_emit(handle, native._TEST_FOREGROUND, 0)

        assert counter.generation() == captured_generation + 1
        assert counter.counts()["foreground"] == 1
    finally:
        _stop_fake(native, handle, thread)
