# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass

import pytest

from voice_muffin.commands.model import (
    ActionPlan,
    ActionPreconditions,
    OpSetWindowState,
    WindowStateAction,
)
from voice_muffin.context.model import WindowRef
from voice_muffin.core.config import ActionsConfig, ContextConfig
from voice_muffin.platform.base import WindowRefComparison
from voice_muffin.platform.windows.executor import WindowsBackend
from voice_muffin.platform.windows.uia import UnavailableUiaCapture
from voice_muffin.platform.windows.window_catalog import make_window_ref
from voice_muffin.platform.windows.window_state import (
    SW_MAXIMIZE,
    SW_MINIMIZE,
    SW_RESTORE,
    WindowStateController,
)


@dataclass
class FakeWindow:
    pid: int
    iconic: bool = False
    zoomed: bool = False
    alive: bool = True


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.waits: list[float] = []
        self.on_wait: Callable[[], None] | None = None
        self.cancel_on_wait = False

    def __call__(self) -> float:
        return self.now

    def wait(self, cancel: threading.Event | None, seconds: float) -> bool:
        assert seconds > 0
        self.waits.append(seconds)
        self.now += seconds
        if self.on_wait is not None:
            callback, self.on_wait = self.on_wait, None
            callback()
        if self.cancel_on_wait and cancel is not None:
            cancel.set()
        return cancel is not None and cancel.is_set()


class FakeWindowStateApi:
    def __init__(self) -> None:
        self.windows: dict[int, FakeWindow] = {}
        self.process_times: dict[int, int] = {}
        self.foreground = 0
        self.show_result = True
        self.show_error: BaseException | None = None
        self.show_calls: list[tuple[int, int]] = []
        self.on_show: Callable[[int, int], None] | None = None
        self.after_zoomed_read: Callable[[], None] | None = None
        self.zoomed_reads = 0
        self.fail_zoomed_on: set[int] = set()

    def add_window(
        self,
        hwnd: int,
        pid: int,
        create_time: int,
        *,
        iconic: bool = False,
        zoomed: bool = False,
    ) -> None:
        self.windows[hwnd] = FakeWindow(pid=pid, iconic=iconic, zoomed=zoomed)
        self.process_times[pid] = create_time

    def is_window(self, hwnd: int) -> bool:
        window = self.windows.get(hwnd)
        return window is not None and window.alive

    def window_process_id(self, hwnd: int) -> int:
        window = self.windows.get(hwnd)
        return window.pid if window is not None and window.alive else 0

    def process_create_time(self, pid: int) -> int:
        return self.process_times.get(pid, 0)

    def root_owner(self, hwnd: int) -> int:
        return hwnd if self.is_window(hwnd) else 0

    def is_iconic(self, hwnd: int) -> bool:
        window = self.windows.get(hwnd)
        if window is None or not window.alive:
            raise OSError("window disappeared")
        return window.iconic

    def is_zoomed(self, hwnd: int) -> bool:
        self.zoomed_reads += 1
        if self.zoomed_reads in self.fail_zoomed_on:
            raise OSError("zoom state unavailable")
        window = self.windows.get(hwnd)
        if window is None or not window.alive:
            raise OSError("window disappeared")
        value = window.zoomed
        if self.after_zoomed_read is not None:
            callback, self.after_zoomed_read = self.after_zoomed_read, None
            callback()
        return value

    def show_window_async(self, hwnd: int, command: int) -> bool:
        self.show_calls.append((hwnd, command))
        if self.on_show is not None:
            self.on_show(hwnd, command)
        if self.show_error is not None:
            raise self.show_error
        return self.show_result

    def set_foreground_window(self, hwnd: int) -> bool:
        self.foreground = hwnd
        return True

    def foreground_window(self) -> int:
        return self.foreground


@pytest.mark.parametrize(
    ("state", "initial_iconic", "initial_zoomed", "command"),
    [
        ("maximize", False, False, SW_MAXIMIZE),
        ("minimize", False, False, SW_MINIMIZE),
        ("restore", False, True, SW_RESTORE),
    ],
)
def test_each_window_state_request_waits_for_observed_confirmation(
    state: WindowStateAction,
    initial_iconic: bool,
    initial_zoomed: bool,
    command: int,
) -> None:
    api, expected = _api_with_target(
        iconic=initial_iconic,
        zoomed=initial_zoomed,
    )
    clock = FakeClock()
    clock.on_wait = lambda: _apply_state(api.windows[10], state)
    if state == "minimize":
        clock.on_wait = lambda: (_apply_state(api.windows[10], state), setattr(api, "foreground", 0))

    outcome = _controller(api, clock).set_state(
        expected,
        state,
        timeout_ms=80,
    )

    assert outcome.status == "success"
    assert outcome.effect_started
    assert outcome.effect_confirmed
    assert api.show_calls == [(10, command)]
    assert "window_state_result=requested_state_confirmed" in outcome.details
    assert f"requested_state={state}" in outcome.details
    assert "request_result=previously_visible" in outcome.details
    assert "confirmation_polls=2" in outcome.details
    assert "possible_late_change=false" in outcome.details


@pytest.mark.parametrize(
    ("state", "iconic", "zoomed"),
    [
        ("maximize", False, True),
        ("minimize", True, False),
        ("restore", False, False),
    ],
)
def test_already_satisfied_window_state_is_a_successful_zero_effect_noop(
    state: WindowStateAction,
    iconic: bool,
    zoomed: bool,
) -> None:
    api, expected = _api_with_target(iconic=iconic, zoomed=zoomed)
    clock = FakeClock()

    outcome = _controller(api, clock).set_state(
        expected,
        state,
        timeout_ms=80,
    )

    assert outcome.status == "success"
    assert not outcome.effect_started
    assert not outcome.effect_confirmed
    assert api.show_calls == []
    assert "window_state_result=already_in_requested_state" in outcome.details
    assert "request_result=not_needed" in outcome.details
    assert "confirmation_polls=0" in outcome.details


def test_false_show_result_is_previous_visibility_evidence_not_refusal() -> None:
    api, expected = _api_with_target()
    api.show_result = False
    api.on_show = lambda hwnd, command: _apply_state(api.windows[hwnd], "maximize")
    clock = FakeClock()

    outcome = _controller(api, clock).set_state(
        expected,
        "maximize",
        timeout_ms=80,
    )

    assert outcome.status == "success"
    assert outcome.effect_started
    assert outcome.effect_confirmed
    assert "request_result=previously_hidden" in outcome.details
    assert "window_state_result=requested_state_confirmed" in outcome.details


@pytest.mark.parametrize(
    "failure",
    ["dead", "reused_pid", "reused_process", "wrong_foreground"],
)
def test_invalid_or_nonforeground_target_fails_before_any_effect(failure: str) -> None:
    api, expected = _api_with_target()
    if failure == "dead":
        api.windows[10].alive = False
    elif failure == "reused_pid":
        api.windows[10].pid = 2
        api.process_times[2] = 200
    elif failure == "reused_process":
        api.process_times[1] = 200
    else:
        api.add_window(20, 2, 200)
        api.foreground = 20
    clock = FakeClock()

    outcome = _controller(api, clock).set_state(
        expected,
        "maximize",
        timeout_ms=80,
    )

    assert outcome.status == (
        "precondition_failed" if failure == "wrong_foreground" else "target_disappeared"
    )
    assert not outcome.effect_started
    assert api.show_calls == []


def test_foreground_race_is_rechecked_immediately_before_request() -> None:
    api, expected = _api_with_target()
    api.add_window(20, 2, 200)
    api.after_zoomed_read = lambda: setattr(api, "foreground", 20)
    clock = FakeClock()

    outcome = _controller(api, clock).set_state(
        expected,
        "maximize",
        timeout_ms=80,
    )

    assert outcome.status == "precondition_failed"
    assert not outcome.effect_started
    assert api.show_calls == []
    assert "window_state_result=active_window_changed_before_request" in outcome.details


def test_cancellation_before_and_after_request_preserves_effect_boundary() -> None:
    before_api, expected = _api_with_target()
    before_cancel = threading.Event()
    before_cancel.set()
    before = _controller(before_api, FakeClock()).set_state(
        expected,
        "maximize",
        timeout_ms=80,
        cancel=before_cancel,
    )

    after_api, expected = _api_with_target()
    after_cancel = threading.Event()
    after_clock = FakeClock()
    after_clock.cancel_on_wait = True
    after = _controller(after_api, after_clock).set_state(
        expected,
        "maximize",
        timeout_ms=80,
        cancel=after_cancel,
    )

    assert before.status == "interrupted"
    assert not before.effect_started
    assert before_api.show_calls == []
    assert after.status == "interrupted"
    assert after.effect_started
    assert not after.effect_confirmed
    assert after_api.show_calls == [(10, SW_MAXIMIZE)]
    assert "possible_late_change=true" in after.details


def test_unconfirmed_async_request_times_out_with_late_change_evidence() -> None:
    api, expected = _api_with_target()
    clock = FakeClock()

    outcome = _controller(api, clock).set_state(
        expected,
        "maximize",
        timeout_ms=40,
    )

    assert outcome.status == "permission_denied"
    assert outcome.effect_started
    assert not outcome.effect_confirmed
    assert clock.waits == [0.02, 0.02]
    assert "window_state_result=state_not_confirmed_before_deadline" in outcome.details
    assert "possible_late_change=true" in outcome.details


@pytest.mark.parametrize("failure_phase", ["before_effect", "after_effect"])
def test_state_query_failures_report_the_correct_effect_boundary(
    failure_phase: str,
) -> None:
    api, expected = _api_with_target()
    api.fail_zoomed_on = {1 if failure_phase == "before_effect" else 2}
    clock = FakeClock()

    outcome = _controller(api, clock).set_state(
        expected,
        "maximize",
        timeout_ms=80,
    )

    assert outcome.status == "error"
    assert outcome.effect_started is (failure_phase == "after_effect")
    assert not outcome.effect_confirmed
    assert len(api.show_calls) == int(failure_phase == "after_effect")
    assert "zoom state unavailable" in outcome.details


def test_target_identity_change_during_confirmation_is_detected() -> None:
    api, expected = _api_with_target()
    clock = FakeClock()

    def reuse_target() -> None:
        api.windows[10].pid = 2
        api.process_times[2] = 200

    clock.on_wait = reuse_target

    outcome = _controller(api, clock).set_state(
        expected,
        "maximize",
        timeout_ms=80,
    )

    assert outcome.status == "target_disappeared"
    assert outcome.effect_started
    assert not outcome.effect_confirmed
    assert "window_state_result=target_changed_during_confirmation" in outcome.details
    assert "possible_late_change=true" in outcome.details


def test_backend_advertises_and_dispatches_confirmed_window_state_operation() -> None:
    api, expected = _api_with_target()
    api.on_show = lambda hwnd, command: _apply_state(api.windows[hwnd], "maximize")
    clock = FakeClock()
    backend = _backend(api, expected, clock)
    plan = ActionPlan(
        plan_id="window-state",
        ops=(OpSetWindowState("maximize"),),
        source_utterance_id="utt",
        risk="medium",
        preconditions=ActionPreconditions(expected_active_window=expected),
    )

    result = backend.execute(plan)

    assert backend.info().capabilities.can_set_window_state
    assert result.status == "success"
    assert result.executed_ops == result.total_ops == 1
    assert api.show_calls == [(10, SW_MAXIMIZE)]
    assert "requested_state=maximize" in result.details


def test_backend_reports_zero_effects_when_requested_state_is_already_observed() -> None:
    api, expected = _api_with_target(zoomed=True)
    clock = FakeClock()
    backend = _backend(api, expected, clock)
    plan = ActionPlan(
        plan_id="window-state-noop",
        ops=(OpSetWindowState("maximize"),),
        source_utterance_id="utt",
        risk="medium",
        preconditions=ActionPreconditions(expected_active_window=expected),
    )

    result = backend.execute(plan)

    assert result.status == "success"
    assert result.executed_ops == 0
    assert result.total_ops == 1
    assert api.show_calls == []
    assert "window_state_result=already_in_requested_state" in result.details
    assert "effect_boundary_crossed=false" in result.details


def test_backend_does_not_count_an_unconfirmed_posted_request_as_an_effect() -> None:
    api, expected = _api_with_target()
    clock = FakeClock()
    backend = _backend(api, expected, clock)
    plan = ActionPlan(
        plan_id="window-state-timeout",
        ops=(OpSetWindowState("maximize"),),
        source_utterance_id="utt",
        risk="medium",
        preconditions=ActionPreconditions(expected_active_window=expected),
    )

    result = backend.execute(plan)

    assert result.status == "permission_denied"
    assert result.executed_ops == 0
    assert result.total_ops == 1
    assert "effect_boundary_crossed=true" in result.details
    assert "possible_late_change=true" in result.details


class _FakeKeyboard:
    available = True
    held_modifiers: frozenset[str] = frozenset()

    def bind_input_marker(self, marker: int) -> None:
        self.marker = marker

    def tap_chord(self, *args: object, **kwargs: object) -> None:
        del args, kwargs


class _ForegroundProvider:
    def __init__(self, ref: WindowRef) -> None:
        self.ref = ref

    def read_foreground_stamp(self) -> WindowRef:
        return self.ref


def _api_with_target(
    *,
    iconic: bool = False,
    zoomed: bool = False,
) -> tuple[FakeWindowStateApi, WindowRef]:
    api = FakeWindowStateApi()
    api.add_window(10, 1, 100, iconic=iconic, zoomed=zoomed)
    api.foreground = 10
    return api, make_window_ref(10, 1, 100)


def _backend(
    api: FakeWindowStateApi,
    expected: WindowRef,
    clock: FakeClock,
) -> WindowsBackend:
    return WindowsBackend(
        keyboard=_FakeKeyboard(),  # type: ignore[arg-type]
        context_config=ContextConfig(),
        actions_config=ActionsConfig(activation_confirm_ms=80),
        window_catalog=_ForegroundProvider(expected),  # type: ignore[arg-type]
        monotonic=clock,
        activation_api=api,
        activation_wait=clock.wait,
        uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
    )


def _controller(
    api: FakeWindowStateApi,
    clock: FakeClock,
) -> WindowStateController:
    return WindowStateController(
        api,
        _compare_refs,
        monotonic=clock,
        wait=clock.wait,
    )


def _compare_refs(expected: WindowRef, current: WindowRef) -> WindowRefComparison:
    matches = expected == current
    return WindowRefComparison(
        matches=matches,
        strength="full" if matches else "none",
        compared_components=("hwnd", "pid", "process_create_time"),
        details="window references match" if matches else "window references differ",
    )


def _apply_state(window: FakeWindow, state: WindowStateAction) -> None:
    if state == "maximize":
        window.iconic = False
        window.zoomed = True
    elif state == "minimize":
        window.iconic = True
    else:
        window.iconic = False
        window.zoomed = False
