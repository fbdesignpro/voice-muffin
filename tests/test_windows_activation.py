# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest

from voice_muffin.commands.model import (
    ActionPlan,
    ActionPreconditions,
    Chord,
    OpActivateWindow,
    OpKeyTap,
    OpMouseClick,
    OpSelectText,
    OpText,
    ResolvedTextTarget,
    ResolvedWindowTarget,
)
from voice_muffin.context.model import ElementRef, WindowRef
from voice_muffin.core.config import ActionsConfig, ContextConfig
from voice_muffin.platform.windows.activation import ACTIVATION_CONFIRM_POLL_SECONDS
from voice_muffin.platform.windows.executor import WindowsBackend
from voice_muffin.platform.windows.keyboard import (
    INPUT_KEYBOARD,
    KEYEVENTF_KEYUP,
    VK_MENU,
    KeyboardController,
)
from voice_muffin.platform.windows.uia import UnavailableUiaCapture
from voice_muffin.platform.windows.window_catalog import make_window_ref


@dataclass
class FakeWindow:
    pid: int
    root: int
    iconic: bool = False
    zoomed: bool = False
    alive: bool = True


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.waits: list[float] = []
        self.cancel_on_wait = False

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def wait(self, cancel: threading.Event | None, seconds: float) -> bool:
        assert seconds > 0
        self.waits.append(seconds)
        self.advance(seconds)
        if self.cancel_on_wait and cancel is not None:
            cancel.set()
        return cancel is not None and cancel.is_set()


SetHook = Callable[["FakeActivationApi", int, int, bool], None]
ShowHook = Callable[["FakeActivationApi", int], None]


class FakeActivationApi:
    def __init__(self) -> None:
        self.windows: dict[int, FakeWindow] = {}
        self.process_times: dict[int, int] = {}
        self.foreground = 0
        self.set_results: list[bool] = [True]
        self.restore_result = True
        self.on_set: SetHook | None = None
        self.on_show: ShowHook | None = None
        self.trace: list[str] = []
        self.set_calls = 0

    def add_window(
        self,
        hwnd: int,
        pid: int,
        create_time: int,
        *,
        root: int | None = None,
        iconic: bool = False,
    ) -> None:
        self.windows[hwnd] = FakeWindow(
            pid=pid,
            root=hwnd if root is None else root,
            iconic=iconic,
        )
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
        window = self.windows.get(hwnd)
        return window.root if window is not None and window.alive else 0

    def is_iconic(self, hwnd: int) -> bool:
        window = self.windows.get(hwnd)
        return bool(window is not None and window.alive and window.iconic)

    def is_zoomed(self, hwnd: int) -> bool:
        window = self.windows.get(hwnd)
        return bool(window is not None and window.alive and window.zoomed)

    def show_window_async(self, hwnd: int, command: int) -> bool:
        assert command == 9
        self.trace.append(f"show:{hwnd}")
        if self.on_show is not None:
            self.on_show(self, hwnd)
        return self.restore_result

    def set_foreground_window(self, hwnd: int) -> bool:
        self.set_calls += 1
        self.trace.append(f"set:{hwnd}:{self.set_calls}")
        result = self.set_results.pop(0) if self.set_results else False
        if self.on_set is not None:
            self.on_set(self, self.set_calls, hwnd, result)
        return result

    def foreground_window(self) -> int:
        self.trace.append("foreground")
        return self.foreground


class ScriptedSendInput:
    def __init__(
        self,
        inserted: list[int],
        *,
        on_call: Callable[[int], None] | None = None,
    ) -> None:
        self.inserted = inserted
        self.on_call = on_call
        self.batches: list[tuple[tuple[int, int, int], ...]] = []

    def __call__(self, count: int, records: object, size: int) -> int:
        del size
        values: Any = records
        batch: list[tuple[int, int, int]] = []
        for index in range(count):
            record = values[index]
            assert record.type == INPUT_KEYBOARD
            batch.append(
                (
                    int(record.union.ki.wVk),
                    int(record.union.ki.dwFlags),
                    int(record.union.ki.dwExtraInfo),
                )
            )
        self.batches.append(tuple(batch))
        if self.on_call is not None:
            self.on_call(len(self.batches))
        if not self.inserted:
            raise AssertionError("unexpected SendInput call")
        return self.inserted.pop(0)


class AdvancingKeyboard:
    def __init__(self, clock: FakeClock, advance_seconds: float) -> None:
        self.clock = clock
        self.advance_seconds = advance_seconds
        self.held_modifiers: frozenset[str] = frozenset()
        self.tap_calls = 0

    def bind_input_marker(self, marker: int) -> None:
        self.marker = marker

    def tap_chord(
        self,
        chord: Chord,
        repeat: int = 1,
        interval_ms: int = 0,
        cancel: threading.Event | None = None,
    ) -> None:
        del repeat, interval_ms, cancel
        assert chord == Chord(key="alt")
        self.tap_calls += 1
        self.clock.advance(self.advance_seconds)

    def modifier_up(self, mod: object) -> None:
        del mod


@pytest.mark.parametrize(
    "actual_identity",
    [
        None,
        (2, 100),
        (1, 101),
    ],
    ids=["dead", "pid-reuse", "creation-time-reuse"],
)
def test_dead_or_reused_target_fails_before_any_effect(
    actual_identity: tuple[int, int] | None,
) -> None:
    api = FakeActivationApi()
    if actual_identity is not None:
        pid, create_time = actual_identity
        api.add_window(10, pid, create_time)
    clock = FakeClock()
    backend = _backend(api, clock)

    result = backend.execute(_activation_plan(_window_target(10, 1, 100)))

    assert backend.info().capabilities.can_activate_window
    assert result.status == "target_disappeared"
    assert result.executed_ops == 0
    assert result.total_ops == 1
    assert not any(item.startswith(("show:", "set:")) for item in api.trace)


def test_unreliable_target_root_fails_before_any_effect() -> None:
    api = FakeActivationApi()
    api.add_window(10, 1, 100, root=99)
    clock = FakeClock()
    backend = _backend(api, clock)

    result = backend.execute(_activation_plan(_window_target(10, 1, 100)))

    assert result.status == "target_disappeared"
    assert result.executed_ops == 0
    assert "target root HWND is no longer valid" in result.details
    assert not any(item.startswith(("show:", "set:")) for item in api.trace)


@pytest.mark.parametrize(
    ("target_hwnd", "foreground_hwnd", "owned_window_observed"),
    [
        (10, 10, False),
        (10, 11, True),
        (11, 12, True),
    ],
    ids=["exact-target", "owned-dialog", "sibling-owned-dialog"],
)
def test_confirmation_accepts_matching_root_owner(
    target_hwnd: int,
    foreground_hwnd: int,
    owned_window_observed: bool,
) -> None:
    api = FakeActivationApi()
    api.add_window(10, 1, 100)
    api.add_window(11, 1, 100, root=10)
    api.add_window(12, 1, 100, root=10)
    api.on_set = lambda current, call, hwnd, accepted: setattr(
        current,
        "foreground",
        foreground_hwnd,
    )
    clock = FakeClock()
    backend = _backend(api, clock)

    result = backend.execute(
        _activation_plan(_window_target(target_hwnd, 1, 100))
    )

    assert result.status == "success"
    assert result.executed_ops == result.total_ops == 1
    assert "confirmation_scope=root_owner" in result.details
    assert (
        f"owned_window_observed={str(owned_window_observed).lower()}"
        in result.details
    )
    assert (
        "foreground_hwnd_matches_target="
        f"{str(not owned_window_observed).lower()}"
    ) in result.details
    assert "does not prove the final focused child" in result.details


def test_unrelated_foreground_root_times_out_without_poison() -> None:
    api = FakeActivationApi()
    api.add_window(10, 1, 100)
    api.add_window(20, 2, 200)
    api.foreground = 20
    clock = FakeClock()
    backend = _backend(api, clock, timeout_ms=55)

    result = backend.execute(_activation_plan(_window_target(10, 1, 100)))

    assert result.status == "permission_denied"
    assert result.executed_ops == 1
    assert backend.poison_record is None
    assert clock.waits
    assert all(0 < wait <= ACTIVATION_CONFIRM_POLL_SECONDS for wait in clock.waits)
    assert "foreground_root_comparison_strengths=none" in result.details


def test_restore_request_revalidates_identity_before_foreground_attempt() -> None:
    api = FakeActivationApi()
    api.add_window(10, 1, 100, iconic=True)
    api.on_show = lambda current, hwnd: current.process_times.__setitem__(1, 101)
    clock = FakeClock()
    backend = _backend(api, clock)

    result = backend.execute(_activation_plan(_window_target(10, 1, 100)))

    assert result.status == "target_disappeared"
    assert result.executed_ops == 1
    assert api.trace == ["show:10"]
    assert "target_changed_before_foreground_attempt" in result.details
    assert "possible_late_restore=true" in result.details


def test_restore_request_revalidates_retained_root_relationship() -> None:
    api = FakeActivationApi()
    api.add_window(10, 1, 100)
    api.add_window(11, 1, 100, root=10, iconic=True)
    api.add_window(20, 2, 200)
    api.on_show = lambda current, hwnd: setattr(current.windows[hwnd], "root", 20)
    clock = FakeClock()
    backend = _backend(api, clock)

    result = backend.execute(_activation_plan(_window_target(11, 1, 100)))

    assert result.status == "target_disappeared"
    assert result.executed_ops == 1
    assert api.set_calls == 0
    assert "target root identity mismatch" in result.details


@pytest.mark.parametrize("mutation", ["close", "reuse", "root-change"])
def test_target_or_root_change_during_confirmation_is_partial_disappearance(
    mutation: str,
) -> None:
    api = FakeActivationApi()
    api.add_window(10, 1, 100)
    api.add_window(20, 2, 200)

    def mutate(current: FakeActivationApi, call: int, hwnd: int, accepted: bool) -> None:
        del call, accepted
        current.foreground = hwnd
        if mutation == "close":
            current.windows[hwnd].alive = False
        elif mutation == "reuse":
            current.windows[hwnd].pid = 2
        else:
            current.windows[hwnd].root = 20

    api.on_set = mutate
    clock = FakeClock()
    backend = _backend(api, clock)

    result = backend.execute(_activation_plan(_window_target(10, 1, 100)))

    assert result.status == "target_disappeared"
    assert result.executed_ops == 1
    assert backend.poison_record is None
    assert "target_changed_during_confirmation" in result.details


def test_minimized_target_requires_observed_restore_not_only_foreground_match() -> None:
    api = FakeActivationApi()
    api.add_window(10, 1, 100, iconic=True)
    api.on_set = lambda current, call, hwnd, accepted: setattr(
        current,
        "foreground",
        hwnd,
    )
    clock = FakeClock()
    backend = _backend(api, clock, timeout_ms=45)

    result = backend.execute(_activation_plan(_window_target(10, 1, 100)))

    assert result.status == "permission_denied"
    assert result.executed_ops == 1
    assert "restore_call=previously_visible" in result.details
    assert "possible_late_restore=true" in result.details
    assert "posted restore request may still be applied" in result.details


def test_minimized_target_succeeds_after_restore_and_root_confirmation() -> None:
    api = FakeActivationApi()
    api.add_window(10, 1, 100, iconic=True)
    api.restore_result = False
    api.on_show = lambda current, hwnd: setattr(current.windows[hwnd], "iconic", False)
    api.on_set = lambda current, call, hwnd, accepted: setattr(
        current,
        "foreground",
        hwnd,
    )
    clock = FakeClock()
    backend = _backend(api, clock)

    result = backend.execute(_activation_plan(_window_target(10, 1, 100)))

    assert result.status == "success"
    assert result.executed_ops == 1
    assert "foreground_root_and_restore_confirmed" in result.details
    assert "restore_call=previously_hidden" in result.details
    assert "possible_late_restore=false" in result.details


def test_refusal_uses_one_marked_alt_fallback_and_one_retry() -> None:
    api = FakeActivationApi()
    api.add_window(10, 1, 100)
    api.set_results = [False, True]
    api.on_set = lambda current, call, hwnd, accepted: (
        setattr(current, "foreground", hwnd) if call == 2 else None
    )
    script = ScriptedSendInput([2])
    keyboard = _keyboard(script)
    clock = FakeClock()
    backend = _backend(api, clock, keyboard=keyboard)

    result = backend.execute(_activation_plan(_window_target(10, 1, 100)))

    assert result.status == "success"
    assert result.executed_ops == 1
    assert api.set_calls == 2
    assert len(script.batches) == 1
    down, up = script.batches[0]
    assert down[0] == up[0] == VK_MENU
    assert not down[1] & KEYEVENTF_KEYUP
    assert up[1] & KEYEVENTF_KEYUP
    assert down[2] == up[2] == backend.input_marker
    assert "fallback_used=true" in result.details
    assert "requested_records=2; inserted_records=2" in result.details


def test_zero_alt_records_is_neutral_and_retry_can_still_confirm() -> None:
    api = FakeActivationApi()
    api.add_window(10, 1, 100)
    api.set_results = [False, True]
    api.on_set = lambda current, call, hwnd, accepted: (
        setattr(current, "foreground", hwnd) if call == 2 else None
    )
    script = ScriptedSendInput([0])
    clock = FakeClock()
    backend = _backend(api, clock, keyboard=_keyboard(script))

    result = backend.execute(_activation_plan(_window_target(10, 1, 100)))

    assert result.status == "success"
    assert len(script.batches) == 1
    assert "inserted_records=0" in result.details
    assert "cleanup_required=false" in result.details
    assert backend.poison_record is None


def test_confirmed_alt_cleanup_keeps_later_platform_input_enabled() -> None:
    api = FakeActivationApi()
    api.add_window(10, 1, 100)
    api.add_window(20, 2, 200)
    api.foreground = 20
    api.set_results = [False, False]
    script = ScriptedSendInput([1, 1, 2])
    clock = FakeClock()
    backend = _backend(api, clock, keyboard=_keyboard(script), timeout_ms=45)

    activation = backend.execute(_activation_plan(_window_target(10, 1, 100)))
    later = backend.execute(_simple_plan(OpText("x")))

    assert activation.status == "permission_denied"
    assert activation.executed_ops == 1
    assert "inserted_records=1" in activation.details
    assert "cleanup_inserted_records=1" in activation.details
    assert "cleanup_confirmed=true" in activation.details
    assert later.status == "success"
    assert backend.poison_record is None
    assert len(script.batches) == 3


def test_unconfirmed_alt_cleanup_poisons_every_later_platform_plan() -> None:
    api = FakeActivationApi()
    api.add_window(10, 1, 100)
    api.set_results = [False]
    script = ScriptedSendInput([1, 0])
    clock = FakeClock()
    backend = _backend(api, clock, keyboard=_keyboard(script))

    first = backend.execute(_activation_plan(_window_target(10, 1, 100)))
    later_plans = (
        _simple_plan(OpKeyTap(Chord(key="a"))),
        _simple_plan(OpMouseClick("left")),
        _simple_plan(OpText("x")),
        _activation_plan(_window_target(10, 1, 100)),
        _selection_plan(),
    )
    later = [backend.execute(plan) for plan in later_plans]

    assert first.status == "error"
    assert first.executed_ops == 1
    assert "poison_state=input_cleanup_uncertain" in first.details
    assert "physically press and release ALT" in first.details
    assert "fully exit Voice Muffin" in first.details
    assert "Restart alone does not prove" in first.details
    assert backend.poison_record is not None
    assert backend.poison_record.cause == "input_cleanup_uncertain"
    assert all(result.status == "error" for result in later)
    assert all(result.executed_ops == 0 for result in later)
    assert all(
        result.details.startswith(
            "platform_execution_poisoned:input_cleanup_uncertain"
        )
        for result in later
    )
    assert len(script.batches) == 2
    assert api.set_calls == 1


def test_cancellation_during_confirmation_poll_is_interruptible_without_poison() -> None:
    api = FakeActivationApi()
    api.add_window(10, 1, 100)
    api.add_window(20, 2, 200)
    api.foreground = 20
    clock = FakeClock()
    clock.cancel_on_wait = True
    cancel = threading.Event()
    script = ScriptedSendInput([2])
    backend = _backend(api, clock, keyboard=_keyboard(script))

    result = backend.execute(
        _activation_plan(_window_target(10, 1, 100)),
        cancel=cancel,
    )
    later = backend.execute(_simple_plan(OpText("x")))

    assert result.status == "interrupted"
    assert result.executed_ops == 1
    assert later.status == "success"
    assert backend.poison_record is None
    assert len(clock.waits) == 1
    assert 0 < clock.waits[0] <= ACTIVATION_CONFIRM_POLL_SECONDS


def test_restore_fallback_and_retry_share_one_absolute_deadline() -> None:
    api = FakeActivationApi()
    api.add_window(10, 1, 100, iconic=True)
    clock = FakeClock()
    api.on_show = lambda current, hwnd: clock.advance(0.04)

    def advance_set(
        current: FakeActivationApi,
        call: int,
        hwnd: int,
        accepted: bool,
    ) -> None:
        del current, call, hwnd, accepted
        clock.advance(0.04)

    api.on_set = advance_set
    api.set_results = [False]
    keyboard = AdvancingKeyboard(clock, 0.03)
    backend = _backend(
        api,
        clock,
        keyboard=keyboard,
        timeout_ms=100,
    )

    result = backend.execute(_activation_plan(_window_target(10, 1, 100)))

    assert result.status == "permission_denied"
    assert result.executed_ops == 1
    assert "activation_deadline_before_foreground_retry" in result.details
    assert api.set_calls == 1
    assert keyboard.tap_calls == 1
    assert clock.waits == []


@pytest.mark.parametrize(
    ("trip", "expected_status"),
    [
        ("deadline", "permission_denied"),
        ("cancel", "interrupted"),
    ],
)
def test_required_alt_cleanup_runs_once_even_after_deadline_or_cancellation(
    trip: str,
    expected_status: str,
) -> None:
    api = FakeActivationApi()
    api.add_window(10, 1, 100)
    api.set_results = [False]
    clock = FakeClock()
    cancel = threading.Event()

    def after_send(call: int) -> None:
        if call != 1:
            return
        if trip == "deadline":
            clock.advance(0.02)
        else:
            cancel.set()

    script = ScriptedSendInput([1, 1], on_call=after_send)
    if trip == "deadline":
        api.on_set = lambda current, call, hwnd, accepted: clock.advance(0.09)
    backend = _backend(
        api,
        clock,
        keyboard=_keyboard(script),
        timeout_ms=100,
    )

    result = backend.execute(
        _activation_plan(_window_target(10, 1, 100)),
        cancel=cancel,
    )

    assert result.status == expected_status
    assert result.executed_ops == 1
    assert len(script.batches) == 2
    assert "cleanup_inserted_records=1" in result.details
    assert api.set_calls == 1
    assert backend.poison_record is None


def _backend(
    api: FakeActivationApi,
    clock: FakeClock,
    *,
    keyboard: KeyboardController | AdvancingKeyboard | None = None,
    timeout_ms: int = 80,
) -> WindowsBackend:
    return WindowsBackend(
        keyboard=keyboard,  # type: ignore[arg-type]
        context_config=ContextConfig(),
        actions_config=ActionsConfig(activation_confirm_ms=timeout_ms),
        monotonic=clock,
        activation_api=api,
        activation_wait=clock.wait,
        uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
    )


def _keyboard(script: ScriptedSendInput) -> KeyboardController:
    return KeyboardController(
        marker=1,
        send_input=script,
        get_last_error=lambda: 5,
    )


def _window_target(hwnd: int, pid: int, create_time: int) -> ResolvedWindowTarget:
    return ResolvedWindowTarget(
        ref=make_window_ref(hwnd, pid, create_time),
        title=f"Window {hwnd}",
        app_name="test",
        score=10,
        spoken_tokens=("test",),
    )


def _activation_plan(target: ResolvedWindowTarget) -> ActionPlan:
    return ActionPlan(
        plan_id="activate",
        ops=(OpActivateWindow(target),),
        source_utterance_id="utterance",
        risk="medium",
    )


def _simple_plan(op: OpKeyTap | OpMouseClick | OpText) -> ActionPlan:
    return ActionPlan(
        plan_id="input",
        ops=(op,),
        source_utterance_id="utterance",
        risk="low",
    )


def _selection_plan() -> ActionPlan:
    target = ResolvedTextTarget(
        text="target",
        source="document",
        start_offset=0,
        end_offset=6,
        context_before="",
        context_after="",
        occurrence_index=0,
        total_occurrences=1,
        focus_ref=ElementRef("test", "editor"),
    )
    return ActionPlan(
        plan_id="select",
        ops=(OpSelectText(target),),
        source_utterance_id="utterance",
        risk="medium",
        preconditions=ActionPreconditions(
            expected_active_window=WindowRef("test", "window")
        ),
    )
