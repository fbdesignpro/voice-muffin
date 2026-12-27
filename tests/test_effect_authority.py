# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

import threading

import pytest

from voice_muffin.commands.model import (
    ActionPlan,
    MouseWheelDirection,
    OpMouseWheel,
    OpSleep,
    OpText,
)
from voice_muffin.core.config import ContextConfig
from voice_muffin.platform.effects import EffectAuthority
from voice_muffin.platform.windows.executor import WindowsBackend
from voice_muffin.platform.windows.uia import UnavailableUiaCapture


@pytest.mark.concurrency
def test_concurrent_direct_execution_has_non_overlapping_effect_traces() -> None:
    keyboard = _BlockingKeyboard()
    backend = _backend(keyboard)
    results: list[object] = []

    first = threading.Thread(target=lambda: results.append(backend.execute(_text_plan("one"))))
    first.start()
    assert keyboard.first_entered.wait(timeout=1)

    second_started = threading.Event()

    def execute_second() -> None:
        second_started.set()
        results.append(backend.execute(_text_plan("two")))

    second = threading.Thread(target=execute_second)
    second.start()
    assert second_started.wait(timeout=1)
    assert not keyboard.second_entered.wait(timeout=0.1)

    keyboard.release_first.set()
    first.join(timeout=1)
    second.join(timeout=1)

    assert not first.is_alive()
    assert not second.is_alive()
    assert keyboard.trace == [
        "start:one",
        "end:one",
        "start:two",
        "end:two",
    ]
    assert [result.status for result in results] == ["success", "success"]


@pytest.mark.concurrency
def test_poison_is_published_before_the_next_waiter_is_admitted() -> None:
    keyboard = _BlockingKeyboard(fail_first=True)
    backend = _backend(keyboard)
    results: dict[str, object] = {}

    first = threading.Thread(
        target=lambda: results.__setitem__("first", backend.execute(_text_plan("one")))
    )
    first.start()
    assert keyboard.first_entered.wait(timeout=1)

    second = threading.Thread(
        target=lambda: results.__setitem__("second", backend.execute(_text_plan("two")))
    )
    second.start()
    keyboard.release_first.set()
    first.join(timeout=1)
    second.join(timeout=1)

    first_result = results["first"]
    second_result = results["second"]
    assert first_result.status == "error"
    assert second_result.status == "error"
    assert second_result.details.startswith(
        "platform_execution_poisoned:backend_effect_boundary_breach"
    )
    assert second_result.executed_ops == 0
    assert keyboard.calls == 1
    assert backend.poison_record is not None
    assert backend.poison_record.cause == "backend_effect_boundary_breach"


@pytest.mark.concurrency
def test_cancellation_while_waiting_for_authority_returns_with_zero_effects() -> None:
    keyboard = _BlockingKeyboard()
    backend = _backend(keyboard)

    first = threading.Thread(target=lambda: backend.execute(_text_plan("one")))
    first.start()
    assert keyboard.first_entered.wait(timeout=1)

    cancel = threading.Event()
    result: list[object] = []
    second = threading.Thread(
        target=lambda: result.append(backend.execute(_text_plan("two"), cancel=cancel))
    )
    second.start()
    timer = threading.Timer(0.01, cancel.set)
    timer.start()
    second.join(timeout=0.5)
    timer.cancel()

    assert not second.is_alive()
    assert result[0].status == "interrupted"
    assert result[0].executed_ops == 0
    assert keyboard.calls == 1

    keyboard.release_first.set()
    first.join(timeout=1)


def test_poison_is_first_cause_wins_and_non_effect_work_remains_available() -> None:
    authority = EffectAuthority()
    first = authority.publish_poison("semantic_worker_abandoned", "first")
    second = authority.publish_poison("input_cleanup_uncertain", "second")
    backend = _backend(_BlockingKeyboard(), authority=authority)

    sleep_result = backend.execute(
        ActionPlan("sleep", (OpSleep(0),), "utt", "low")
    )
    text_result = backend.execute(_text_plan("blocked"))

    assert first is second
    assert authority.poison_record is first
    assert sleep_result.status == "success"
    assert sleep_result.total_ops == 0
    assert text_result.status == "error"
    assert text_result.details.startswith(
        "platform_execution_poisoned:semantic_worker_abandoned"
    )
    assert text_result.executed_ops == 0


@pytest.mark.concurrency
@pytest.mark.parametrize("cancel_waiter", [False, True])
def test_wheel_input_uses_shared_authority_and_can_cancel_while_waiting(
    cancel_waiter: bool,
) -> None:
    keyboard = _BlockingKeyboard()
    backend = _backend(keyboard)
    wheel_plan = ActionPlan("wheel", (OpMouseWheel("down", 4),), "wheel-utt", "low")
    results: dict[str, object] = {}
    cancel = threading.Event()
    first = threading.Thread(
        target=lambda: results.__setitem__("first", backend.execute(_text_plan("one")))
    )
    second = threading.Thread(
        target=lambda: results.__setitem__("wheel", backend.execute(wheel_plan, cancel=cancel))
    )
    first.start()
    try:
        assert keyboard.first_entered.wait(timeout=1)
        second.start()
        assert not keyboard.second_entered.wait(timeout=0.1)
        if cancel_waiter:
            cancel.set()
            second.join(timeout=1)
            assert not second.is_alive()
        else:
            keyboard.release_first.set()
            second.join(timeout=1)
    finally:
        keyboard.release_first.set()
        first.join(timeout=2)
        if second.ident is not None:
            second.join(timeout=2)

    assert not first.is_alive() and not second.is_alive()
    assert results["first"].status == "success"
    if cancel_waiter:
        assert results["wheel"].status == "interrupted"
        assert results["wheel"].executed_ops == 0
        assert keyboard.trace == ["start:one", "end:one"]
    else:
        assert results["wheel"].status == "success"
        assert results["wheel"].total_ops == 1
        assert keyboard.trace == ["start:one", "end:one", "start:down:4", "end:down:4"]


class _BlockingKeyboard:
    def __init__(self, *, fail_first: bool = False) -> None:
        self.fail_first = fail_first
        self.first_entered = threading.Event()
        self.second_entered = threading.Event()
        self.release_first = threading.Event()
        self.trace: list[str] = []
        self.calls = 0
        self.held_modifiers: frozenset[str] = frozenset()
        self._lock = threading.Lock()

    def bind_input_marker(self, marker: int) -> None:
        self.marker = marker

    def type_text(self, text: str) -> None:
        with self._lock:
            self.calls += 1
            call = self.calls
        self.trace.append(f"start:{text}")
        if call == 1:
            self.first_entered.set()
            assert self.release_first.wait(timeout=2)
            if self.fail_first:
                raise RuntimeError("effect boundary lost")
        else:
            self.second_entered.set()
        self.trace.append(f"end:{text}")

    def modifier_up(self, mod: object) -> None:
        del mod

    def wheel_mouse(
        self, direction: MouseWheelDirection, notches: int, **pacing: object
    ) -> None:
        del pacing
        self.type_text(f"{direction}:{notches}")


def _backend(
    keyboard: _BlockingKeyboard,
    *,
    authority: EffectAuthority | None = None,
) -> WindowsBackend:
    return WindowsBackend(
        keyboard=keyboard,  # type: ignore[arg-type]
        context_config=ContextConfig(),
        uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
        effect_authority=authority,
    )


def _text_plan(text: str) -> ActionPlan:
    return ActionPlan(
        plan_id=text,
        ops=(OpText(text),),
        source_utterance_id="utt",
        risk="low",
    )
