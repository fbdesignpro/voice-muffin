# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import pytest

from voice_muffin.commands.model import (
    MAX_MOUSE_WHEEL_NOTCHES,
    ActionPlan,
    ActionPreconditions,
    Chord,
    MouseWheelDirection,
    OpKeyTap,
    OpModifierDown,
    OpMouseClickAt,
    OpMouseWheel,
    OpSleep,
    OpText,
)
from voice_muffin.context.model import WindowRef
from voice_muffin.core.config import ActionsConfig, ContextConfig
from voice_muffin.platform.base import (
    EffectEvidence,
    ExecutionInterrupted,
    WindowRefComparison,
)
from voice_muffin.platform.windows.executor import WindowsBackend
from voice_muffin.platform.windows.hooks import HookStartResult
from voice_muffin.platform.windows.keyboard import (
    INPUT_KEYBOARD,
    INPUT_MOUSE,
    KeyboardController,
    MouseWheelTargeting,
    SendInputError,
    normalize_virtual_screen_point,
)
from voice_muffin.platform.windows.uia import UnavailableUiaCapture


@dataclass(frozen=True)
class InputSnapshot:
    kind: int
    flags: int
    marker: int
    virtual_key: int = 0
    scan_code: int = 0
    dx: int = 0
    dy: int = 0
    mouse_data: int = 0


class ScriptedSendInput:
    def __init__(self, inserted: list[int]) -> None:
        self.inserted = inserted
        self.batches: list[tuple[InputSnapshot, ...]] = []

    def __call__(self, count: int, records: object, size: int) -> int:
        del size
        values: Any = records
        batch: list[InputSnapshot] = []
        for index in range(count):
            record = values[index]
            if record.type == INPUT_KEYBOARD:
                batch.append(
                    InputSnapshot(
                        kind=record.type,
                        flags=record.union.ki.dwFlags,
                        marker=record.union.ki.dwExtraInfo,
                        virtual_key=record.union.ki.wVk,
                        scan_code=record.union.ki.wScan,
                    )
                )
            elif record.type == INPUT_MOUSE:
                batch.append(
                    InputSnapshot(
                        kind=record.type,
                        flags=record.union.mi.dwFlags,
                        marker=record.union.mi.dwExtraInfo,
                        dx=record.union.mi.dx,
                        dy=record.union.mi.dy,
                        mouse_data=record.union.mi.mouseData,
                    )
                )
            else:
                raise AssertionError(f"unexpected input type {record.type}")
        self.batches.append(tuple(batch))
        if not self.inserted:
            raise AssertionError("unexpected SendInput call")
        return self.inserted.pop(0)


class TrackedDpiAwareness:
    def __init__(self) -> None:
        self.active = False
        self.events: list[str] = []

    def enter_per_monitor_v2(self) -> object:
        assert not self.active
        self.active = True
        self.events.append("dpi_enter")
        return self

    def restore(self, previous: object) -> None:
        assert previous is self
        assert self.active
        self.events.append("dpi_restore")
        self.active = False


def controller(script: ScriptedSendInput, marker: int = 0x1234) -> KeyboardController:
    return KeyboardController(
        marker=marker,
        send_input=script,
        get_last_error=lambda: 5,
    )


def test_every_keyboard_unicode_modifier_and_mouse_record_carries_owner_marker() -> None:
    marker = 0x1234
    script = ScriptedSendInput([2, 2, 1, 1, 2])
    keyboard = controller(script, marker)

    keyboard.tap_chord(Chord(key="a"))
    keyboard.type_text("é")
    keyboard.modifier_down("alt")
    keyboard.modifier_up("alt")
    keyboard.click_mouse("left")

    snapshots = [record for batch in script.batches for record in batch]
    assert len(snapshots) == 8
    assert {record.marker for record in snapshots} == {marker}
    assert {record.kind for record in snapshots} == {INPUT_KEYBOARD, INPUT_MOUSE}


@pytest.mark.parametrize(
    ("button", "down", "up"),
    [("left", 0x0002, 0x0004), ("right", 0x0008, 0x0010), ("middle", 0x0020, 0x0040)],
)
def test_in_place_double_click_submits_both_pairs_in_one_marked_batch(
    button: str, down: int, up: int
) -> None:
    # An indivisible batch keeps the two pairs inside the system double-click time.
    script = ScriptedSendInput([4])
    keyboard = controller(script)

    keyboard.click_mouse(button, click_count=2)  # type: ignore[arg-type]

    assert len(script.batches) == 1
    records = script.batches[0]
    assert [record.flags for record in records] == [down, up, down, up]
    assert {record.marker for record in records} == {0x1234}
    assert {record.kind for record in records} == {INPUT_MOUSE}


@pytest.mark.parametrize("count", [0, 3])
def test_in_place_click_rejects_counts_outside_one_or_two(count: int) -> None:
    keyboard = controller(ScriptedSendInput([]))

    with pytest.raises(ValueError, match="one or two"):
        keyboard.click_mouse("left", click_count=count)


class RecordingCancel(threading.Event):
    """Cancel token that records each pacing wait instead of sleeping."""

    def __init__(self) -> None:
        super().__init__()
        self.waits: list[float | None] = []

    def wait(self, timeout: float | None = None) -> bool:
        self.waits.append(timeout)
        return self.is_set()


@pytest.mark.parametrize("notches", [1, 4, MAX_MOUSE_WHEEL_NOTCHES])
@pytest.mark.parametrize(("direction", "raw_delta"), [("up", 120), ("down", 0xFFFFFF88)])
def test_wheel_paces_one_marked_notch_record_per_sendinput_call(
    notches: int, direction: MouseWheelDirection, raw_delta: int
) -> None:
    script = ScriptedSendInput([1] * notches)
    cancel = RecordingCancel()

    controller(script).wheel_mouse(direction, notches, interval_ms=7, cancel=cancel)

    # One batch of ~20+ notches overflows Windows' mouse input buffer and loses
    # notches; one summed-delta record scrolls Chromium-based apps far less.
    assert [len(batch) for batch in script.batches] == [1] * notches
    assert cancel.waits == [0.007] * (notches - 1)
    for (record,) in script.batches:
        assert record.kind == INPUT_MOUSE
        # These are Win32's wheel flag and signed +/-120 encoded in a DWORD.
        assert record.flags == 0x0800
        assert record.mouse_data == raw_delta
        assert record.marker == 0x1234
        assert (record.dx, record.dy) == (0, 0)


def test_wheel_cancelled_between_notches_sends_no_further_notch() -> None:
    cancel = RecordingCancel()

    class CancelAfterSecondNotch(ScriptedSendInput):
        def __call__(self, count: int, records: object, size: int) -> int:
            inserted = super().__call__(count, records, size)
            if len(self.batches) == 2:
                cancel.set()
            return inserted

    script = CancelAfterSecondNotch([1, 1])

    with pytest.raises(ExecutionInterrupted, match="notch 2 of 5"):
        controller(script).wheel_mouse("down", 5, interval_ms=7, cancel=cancel)

    assert len(script.batches) == 2


@pytest.mark.parametrize("notches", [0, -1, 100, True, 2.5, "2"])
def test_wheel_controller_rejects_bad_counts_without_input(notches: Any) -> None:
    script = ScriptedSendInput([])

    with pytest.raises((TypeError, ValueError)):
        controller(script).wheel_mouse("down", notches)

    assert script.batches == []


@pytest.mark.parametrize("delivered", [0, 2])
def test_rejected_wheel_notch_stops_without_retry_or_release(delivered: int) -> None:
    script = ScriptedSendInput([1] * delivered + [0])

    with pytest.raises(SendInputError) as caught:
        controller(script).wheel_mouse("down", 4)

    error = caught.value
    assert (error.result.requested, error.result.inserted) == (1, 0)
    assert error.requested_roles == ("mouse_wheel",)
    assert error.inserted_roles == ()
    assert error.cleanup_roles == ()
    assert error.cleanup_result is None
    assert error.cleanup_confirmed
    assert len(script.batches) == delivered + 1


def test_centered_wheel_moves_with_the_first_notch_then_paces_the_rest() -> None:
    dpi = TrackedDpiAwareness()

    def read_window_bounds() -> tuple[int, int, int, int]:
        assert dpi.active
        dpi.events.append("read_window_bounds")
        return -1600, 100, 0, 900

    def read_virtual_screen() -> tuple[int, int, int, int]:
        assert dpi.active
        dpi.events.append("read_virtual_screen")
        return -1920, 0, 3840, 1080

    class ScopedSendInput(ScriptedSendInput):
        def __call__(self, count: int, records: object, size: int) -> int:
            dpi.events.append("send_input" if dpi.active else "send_input_unscoped")
            return super().__call__(count, records, size)

    script = ScopedSendInput([2, 1, 1])
    cancel = RecordingCancel()
    keyboard = KeyboardController(
        marker=0x1234,
        send_input=script,
        get_last_error=lambda: 5,
        virtual_screen_reader=read_virtual_screen,
        foreground_window_bounds_reader=read_window_bounds,
        dpi_awareness=dpi,
    )

    targeting = keyboard.wheel_mouse_at_foreground_center(
        "down", 3, interval_ms=7, cancel=cancel
    )

    assert targeting == MouseWheelTargeting(True, x=-800, y=500)
    # Only the move's coordinates need the DPI scope; later notches carry none.
    assert dpi.events == [
        "dpi_enter",
        "read_window_bounds",
        "read_virtual_screen",
        "send_input",
        "dpi_restore",
        "send_input_unscoped",
        "send_input_unscoped",
    ]
    assert cancel.waits == [0.007, 0.007]
    assert [len(batch) for batch in script.batches] == [2, 1, 1]
    move, first = script.batches[0]
    expected = normalize_virtual_screen_point(
        -800,
        500,
        left=-1920,
        top=0,
        width=3840,
        height=1080,
    )
    assert (move.dx, move.dy) == expected
    assert move.flags == 0x0001 | 0x4000 | 0x8000
    wheels = [first, *(batch[0] for batch in script.batches[1:])]
    assert all(record.flags == 0x0800 for record in wheels)
    assert all(record.mouse_data == 0xFFFFFF88 for record in wheels)
    assert {record.marker for batch in script.batches for record in batch} == {0x1234}


@pytest.mark.parametrize(
    ("bounds", "reason"),
    [
        (None, "window_bounds_unavailable"),
        ((0, 0, 0, 100), "window_bounds_invalid"),
    ],
)
def test_centered_wheel_falls_back_in_place_before_input_when_bounds_are_unusable(
    bounds: tuple[int, int, int, int] | None,
    reason: str,
) -> None:
    script = ScriptedSendInput([1, 1])
    keyboard = KeyboardController(
        marker=0x1234,
        send_input=script,
        get_last_error=lambda: 5,
        foreground_window_bounds_reader=lambda: bounds,
    )

    targeting = keyboard.wheel_mouse_at_foreground_center("up", 2)

    assert targeting == MouseWheelTargeting(False, fallback_reason=reason)
    assert [len(batch) for batch in script.batches] == [1, 1]
    assert all(batch[0].flags == 0x0800 for batch in script.batches)
    assert all(batch[0].mouse_data == 120 for batch in script.batches)


def test_centered_wheel_does_not_retry_after_a_partial_move_and_wheel_batch() -> None:
    script = ScriptedSendInput([1])
    keyboard = KeyboardController(
        marker=0x1234,
        send_input=script,
        get_last_error=lambda: 5,
        virtual_screen_reader=lambda: (0, 0, 1000, 1000),
        foreground_window_bounds_reader=lambda: (100, 200, 500, 600),
    )

    with pytest.raises(SendInputError) as caught:
        keyboard.wheel_mouse_at_foreground_center("down", 3)

    error = caught.value
    assert error.requested_roles == ("mouse_move", "mouse_wheel")
    assert error.inserted_roles == ("mouse_move",)
    assert error.cleanup_roles == ()
    assert error.cleanup_result is None
    assert len(script.batches) == 1


def test_wheel_backend_preserves_held_modifiers_and_reports_only_input_delivery() -> None:
    script = ScriptedSendInput([1, 1] + [1] * 5)
    backend = _wheel_backend(script)
    backend.keyboard.modifier_down("ctrl")
    backend.keyboard.modifier_down("shift")

    result = backend.execute(_wheel_plan(5))

    assert result.status == "success"
    assert (result.executed_ops, result.total_ops) == (1, 1)
    assert result.effect_evidence is EffectEvidence.INPUT_DELIVERED
    assert backend.keyboard.held_modifiers == frozenset({"ctrl", "shift"})
    assert len(script.batches) == 7
    assert {record.marker for batch in script.batches for record in batch} == {
        backend.input_marker
    }
    assert all(record.kind == INPUT_MOUSE for batch in script.batches[2:] for record in batch)


def test_wheel_backend_paces_notches_with_the_configured_interval() -> None:
    script = ScriptedSendInput([1, 1, 1])
    backend = _wheel_backend(script, notch_interval_ms=7)
    cancel = RecordingCancel()

    result = backend.execute(_wheel_plan(3), cancel=cancel)

    assert result.status == "success"
    assert cancel.waits == [0.007, 0.007]
    assert len(script.batches) == 3


def test_wheel_backend_cancelled_between_notches_reports_interrupted() -> None:
    cancel = RecordingCancel()

    class CancelAfterFirstNotch(ScriptedSendInput):
        def __call__(self, count: int, records: object, size: int) -> int:
            cancel.set()
            return super().__call__(count, records, size)

    script = CancelAfterFirstNotch([1])
    backend = _wheel_backend(script, notch_interval_ms=7)

    result = backend.execute(_wheel_plan(4), cancel=cancel)

    assert result.status == "interrupted"
    # The started wheel operation counts as executed; its later notches were never sent.
    assert (result.executed_ops, result.total_ops) == (1, 1)
    assert len(script.batches) == 1


def test_centered_wheel_backend_reports_move_coordinates_and_preserves_modifiers() -> None:
    script = ScriptedSendInput([1, 1, 2, 1, 1])
    keyboard = KeyboardController(
        marker=0x1234,
        send_input=script,
        get_last_error=lambda: 5,
        virtual_screen_reader=lambda: (0, 0, 1000, 800),
        foreground_window_bounds_reader=lambda: (100, 100, 700, 500),
    )
    backend = WindowsBackend(
        keyboard=keyboard,
        context_config=ContextConfig(),
        actions_config=ActionsConfig(wheel_notch_interval_ms=0),
        uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
        hook_source_factory=lambda marker: HookStartResult(None, "test_disabled"),
    )
    backend.keyboard.modifier_down("ctrl")
    backend.keyboard.modifier_down("shift")

    result = backend.execute(_wheel_plan(3, pointer_target="active_window_center"))

    assert result.status == "success"
    assert (result.executed_ops, result.total_ops) == (1, 1)
    assert result.effect_evidence is EffectEvidence.INPUT_DELIVERED
    assert "pointer_target=active_window_center" in result.details
    assert "pointer_move=moved" in result.details
    assert "pointer_x=400; pointer_y=300" in result.details
    assert "fallback=not_used" in result.details
    assert backend.keyboard.held_modifiers == frozenset({"ctrl", "shift"})


def test_centered_wheel_backend_reports_wheel_in_place_fallback() -> None:
    script = ScriptedSendInput([1, 1, 1])
    keyboard = KeyboardController(
        marker=0x1234,
        send_input=script,
        get_last_error=lambda: 5,
        foreground_window_bounds_reader=lambda: None,
    )
    backend = WindowsBackend(
        keyboard=keyboard,
        context_config=ContextConfig(),
        actions_config=ActionsConfig(wheel_notch_interval_ms=0),
        uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
        hook_source_factory=lambda marker: HookStartResult(None, "test_disabled"),
    )

    result = backend.execute(_wheel_plan(3, pointer_target="active_window_center"))

    assert result.status == "success"
    assert result.effect_evidence is EffectEvidence.INPUT_DELIVERED
    assert "pointer_move=skipped" in result.details
    assert "fallback=wheel_in_place" in result.details
    assert "fallback_reason=window_bounds_unavailable" in result.details
    assert [len(batch) for batch in script.batches] == [1, 1, 1]


def test_wheel_backend_surfaces_sendinput_failures_without_fallback() -> None:
    script = ScriptedSendInput([0])
    backend = _wheel_backend(script)

    result = backend.execute(_wheel_plan(4))

    assert result.status == "error"
    # Effect totals count admitted operations; record diagnostics report the accepted prefix.
    assert (result.executed_ops, result.total_ops) == (1, 1)
    assert result.effect_evidence is not EffectEvidence.INPUT_DELIVERED
    assert "requested_records=1" in result.details
    assert "inserted_records=0" in result.details
    assert "cleanup_required=false" in result.details
    assert backend.poison_record is None
    assert len(script.batches) == 1


@pytest.mark.parametrize("cancel_during_preflight", [False, True])
def test_wheel_cancellation_before_submission_sends_no_input(
    monkeypatch: pytest.MonkeyPatch, cancel_during_preflight: bool
) -> None:
    script = ScriptedSendInput([])
    backend = _wheel_backend(script)
    cancel = threading.Event()
    expected = WindowRef("fixture", "active")
    if cancel_during_preflight:
        def read_foreground() -> WindowRef:
            cancel.set()
            return expected

        monkeypatch.setattr(backend, "read_foreground_stamp", read_foreground)
        monkeypatch.setattr(
            backend, "compare_window_refs", lambda old, new: WindowRefComparison(True, "strong")
        )
    else:
        cancel.set()

    result = backend.execute(_wheel_plan(5, expected=expected), cancel=cancel)

    assert result.status == "interrupted"
    assert (result.executed_ops, result.total_ops) == (0, 1)
    assert script.batches == []


@pytest.mark.parametrize("foreground_missing", [False, True])
def test_wheel_foreground_preflight_failure_sends_no_input(
    monkeypatch: pytest.MonkeyPatch, foreground_missing: bool
) -> None:
    script = ScriptedSendInput([])
    backend = _wheel_backend(script)
    monkeypatch.setattr(
        backend, "read_foreground_stamp",
        lambda: None if foreground_missing else WindowRef("fixture", "other"),
    )
    monkeypatch.setattr(
        backend, "compare_window_refs", lambda old, new: WindowRefComparison(False, "strong")
    )

    result = backend.execute(_wheel_plan(5, expected=WindowRef("fixture", "active")))

    assert result.status == "precondition_failed"
    assert (result.executed_ops, result.total_ops) == (0, 1)
    assert script.batches == []


def _wheel_backend(script: ScriptedSendInput, *, notch_interval_ms: int = 0) -> WindowsBackend:
    return WindowsBackend(
        keyboard=controller(script),
        context_config=ContextConfig(),
        actions_config=ActionsConfig(wheel_notch_interval_ms=notch_interval_ms),
        uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
        hook_source_factory=lambda marker: HookStartResult(None, "test_disabled"),
    )


def _wheel_plan(
    notches: int,
    *,
    expected: WindowRef | None = None,
    pointer_target: str = "current",
) -> ActionPlan:
    return ActionPlan(
        plan_id="wheel",
        ops=(OpMouseWheel("down", notches, pointer_target),),  # type: ignore[arg-type]
        source_utterance_id="wheel-utterance", risk="low",
        preconditions=ActionPreconditions(expected_active_window=expected),
    )


def test_coordinate_click_submits_absolute_move_down_up_with_one_marker() -> None:
    marker = 0x1234
    script = ScriptedSendInput([3])
    keyboard = KeyboardController(
        marker=marker,
        send_input=script,
        get_last_error=lambda: 5,
        virtual_screen_reader=lambda: (-1920, 0, 3840, 1080),
    )

    keyboard.click_mouse_at(-1920, 1079)

    assert len(script.batches) == 1
    move, down, up = script.batches[0]
    assert (move.dx, move.dy) == (0, 65535)
    assert move.flags == 0x0001 | 0x4000 | 0x8000
    assert (down.flags, up.flags) == (0x0002, 0x0004)
    assert {move.marker, down.marker, up.marker} == {marker}


def test_coordinate_click_keeps_physical_dpi_scope_through_send_input() -> None:
    dpi = TrackedDpiAwareness()

    def read_bounds() -> tuple[int, int, int, int]:
        assert dpi.active
        dpi.events.append("read_bounds")
        return (-2048, 0, 5888, 2160)

    class ScopedSendInput(ScriptedSendInput):
        def __call__(self, count: int, records: object, size: int) -> int:
            assert dpi.active
            dpi.events.append("send_input")
            return super().__call__(count, records, size)

    script = ScopedSendInput([3])
    keyboard = KeyboardController(
        marker=0x1234,
        send_input=script,
        get_last_error=lambda: 5,
        virtual_screen_reader=read_bounds,
        dpi_awareness=dpi,
    )

    keyboard.click_mouse_at(1000, 1000)

    assert dpi.events == ["dpi_enter", "read_bounds", "send_input", "dpi_restore"]
    assert not dpi.active


@pytest.mark.parametrize(
    ("inserted", "cleanup_requested"),
    [(0, False), (1, False), (2, True)],
)
def test_coordinate_click_neutralizes_only_an_inserted_button_down(
    inserted: int,
    cleanup_requested: bool,
) -> None:
    script = ScriptedSendInput([inserted] + ([1] if cleanup_requested else []))
    keyboard = KeyboardController(
        marker=0x1234,
        send_input=script,
        get_last_error=lambda: 5,
        virtual_screen_reader=lambda: (0, 0, 100, 100),
    )

    with pytest.raises(SendInputError) as caught:
        keyboard.click_mouse_at(50, 50)

    error = caught.value
    assert error.result.inserted == inserted
    assert error.inserted_roles == ("mouse_move", "mouse_down", "mouse_up")[:inserted]
    assert bool(error.cleanup_roles) is cleanup_requested
    assert error.cleanup_confirmed
    if cleanup_requested:
        assert script.batches[1][0].flags == 0x0004


def test_selection_mutations_use_marked_windows_input() -> None:
    marker = 0x1234
    script = ScriptedSendInput([2, 2])
    backend = WindowsBackend(
        keyboard=controller(script, marker),
        context_config=ContextConfig(),
        uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
    )

    replaced = backend.replace_selection_text("x")
    deleted = backend.delete_selection()

    assert replaced.status == "success"
    assert replaced.effect_evidence is EffectEvidence.INPUT_DELIVERED
    assert deleted.status == "success"
    assert deleted.effect_evidence is EffectEvidence.INPUT_DELIVERED
    snapshots = [record for batch in script.batches for record in batch]
    assert len(snapshots) == 4
    assert backend.input_marker != 0
    assert {record.marker for record in snapshots} == {backend.input_marker}


def test_windows_rejects_empty_selection_replacement_before_input() -> None:
    script = ScriptedSendInput([])
    backend = WindowsBackend(
        keyboard=controller(script),
        context_config=ContextConfig(),
        uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
    )

    with pytest.raises(ValueError, match="nonempty"):
        backend.replace_selection_text("")

    assert script.batches == []


def test_two_backends_own_distinct_nonzero_markers_and_inject_them_everywhere() -> None:
    observed_hook_markers: list[int] = []

    def hook_factory(marker: int) -> HookStartResult:
        observed_hook_markers.append(marker)
        return HookStartResult(None, "test_disabled")

    first_keyboard = KeyboardController(marker=1)
    second_keyboard = KeyboardController(marker=2)
    first = WindowsBackend(
        keyboard=first_keyboard,
        context_config=ContextConfig(),
        uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
        hook_source_factory=hook_factory,
    )
    second = WindowsBackend(
        keyboard=second_keyboard,
        context_config=ContextConfig(),
        uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
        hook_source_factory=hook_factory,
    )

    assert first.input_marker != 0
    assert second.input_marker != 0
    assert first.input_marker != second.input_marker
    assert first_keyboard.input_marker == first.input_marker
    assert second_keyboard.input_marker == second.input_marker
    assert first.info().supports_invalidation_hooks
    first.start_invalidation_source()
    second.start_invalidation_source()
    assert observed_hook_markers == [first.input_marker, second.input_marker]


@pytest.mark.parametrize(
    "action",
    [
        lambda keyboard: keyboard.tap_chord(Chord(key="a")),
        lambda keyboard: keyboard.type_text("x"),
        lambda keyboard: keyboard.click_mouse("left"),
    ],
    ids=["keyboard", "unicode", "mouse"],
)
@pytest.mark.parametrize("inserted", [0, 1])
def test_partial_pair_preserves_exact_prefix_and_confirms_required_cleanup(
    action: Any,
    inserted: int,
) -> None:
    script = ScriptedSendInput([inserted] + ([1] if inserted else []))
    keyboard = controller(script)

    with pytest.raises(SendInputError) as caught:
        action(keyboard)

    error = caught.value
    assert error.result.requested == 2
    assert error.result.inserted == inserted
    assert len(error.inserted_roles) == inserted
    assert error.cleanup_confirmed
    if inserted:
        assert error.cleanup_result is not None
        assert error.cleanup_result.requested == 1
        assert error.cleanup_result.inserted == 1
        assert len(script.batches) == 2
    else:
        assert error.cleanup_result is None
        assert len(script.batches) == 1


@pytest.mark.parametrize(
    "action",
    [
        lambda keyboard: keyboard.tap_chord(Chord(key="a")),
        lambda keyboard: keyboard.type_text("x"),
        lambda keyboard: keyboard.click_mouse("middle"),
    ],
    ids=["keyboard", "unicode", "mouse"],
)
def test_partial_pair_reports_unconfirmed_neutralizing_cleanup(action: Any) -> None:
    script = ScriptedSendInput([1, 0])
    keyboard = controller(script)

    with pytest.raises(SendInputError) as caught:
        action(keyboard)

    error = caught.value
    assert error.result.inserted == 1
    assert error.cleanup_result is not None
    assert error.cleanup_result.inserted == 0
    assert not error.cleanup_confirmed


@pytest.mark.parametrize("modifier", ["ctrl", "alt"])
@pytest.mark.parametrize("cleanup_inserted", [0, 1])
def test_failed_modifier_release_retries_and_reports_cleanup_confirmation(
    modifier: Any,
    cleanup_inserted: int,
) -> None:
    script = ScriptedSendInput([1, 0, cleanup_inserted])
    keyboard = controller(script)
    keyboard.modifier_down(modifier)

    with pytest.raises(SendInputError) as caught:
        keyboard.modifier_up(modifier)

    error = caught.value
    assert error.result == error.result.__class__(requested=1, inserted=0, error_code=5)
    assert error.cleanup_result is not None
    assert error.cleanup_result.inserted == cleanup_inserted
    assert error.cleanup_confirmed is bool(cleanup_inserted)
    expected_held = frozenset() if cleanup_inserted else frozenset({modifier})
    assert keyboard.held_modifiers == expected_held


def test_input_marker_cannot_be_rebound_after_input_starts() -> None:
    script = ScriptedSendInput([2])
    keyboard = controller(script)
    keyboard.tap_chord(Chord(key="a"))

    with pytest.raises(RuntimeError, match="after input has started"):
        keyboard.bind_input_marker(99)


def test_partial_sendinput_counts_the_plan_operation_once_and_keeps_record_diagnostics() -> None:
    script = ScriptedSendInput([1, 1])
    keyboard = controller(script)
    backend = WindowsBackend(
        keyboard=keyboard,
        context_config=ContextConfig(),
        uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
        hook_source_factory=lambda marker: HookStartResult(None, "test_disabled"),
    )
    plan = ActionPlan(
        plan_id="partial",
        ops=(OpKeyTap(Chord(key="a")),),
        source_utterance_id="utterance",
        risk="low",
    )

    result = backend.execute(plan)

    assert result.status == "error"
    assert result.executed_ops == 1
    assert result.total_ops == 1
    assert "inserted 1 of 2 records" in result.details
    assert "cleanup inserted 1 of 1 records" in result.details


def test_coordinate_click_executes_under_backend_authority_without_window_guard() -> None:
    script = ScriptedSendInput([3])
    keyboard = KeyboardController(
        marker=0x1234,
        send_input=script,
        get_last_error=lambda: 5,
        virtual_screen_reader=lambda: (-100, -100, 200, 200),
    )
    backend = WindowsBackend(
        keyboard=keyboard,
        context_config=ContextConfig(),
        uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
    )
    plan = ActionPlan(
        plan_id="show-click",
        ops=(OpMouseClickAt(-50, 75),),
        source_utterance_id="utterance",
        risk="low",
    )

    result = backend.execute(plan)

    assert result.status == "success"
    assert (result.executed_ops, result.total_ops) == (1, 1)
    assert result.effect_evidence is EffectEvidence.INPUT_DELIVERED


def test_uncertain_coordinate_click_cleanup_poisons_later_effects() -> None:
    script = ScriptedSendInput([2, 0])
    keyboard = KeyboardController(
        marker=0x1234,
        send_input=script,
        get_last_error=lambda: 5,
        virtual_screen_reader=lambda: (0, 0, 100, 100),
    )
    backend = WindowsBackend(
        keyboard=keyboard,
        context_config=ContextConfig(),
        uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
    )
    plan = ActionPlan(
        plan_id="show-click",
        ops=(OpMouseClickAt(10, 10),),
        source_utterance_id="utterance",
        risk="low",
    )

    first = backend.execute(plan)
    second = backend.execute(plan)

    assert first.status == "error"
    assert first.executed_ops == 1
    assert backend.poison_record is not None
    assert backend.poison_record.cause == "input_cleanup_uncertain"
    assert second.executed_ops == 0
    assert len(script.batches) == 2


def test_unconfirmed_input_cleanup_poisons_later_platform_execution() -> None:
    script = ScriptedSendInput([1, 0])
    keyboard = controller(script)
    backend = WindowsBackend(
        keyboard=keyboard,
        context_config=ContextConfig(),
        uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
        hook_source_factory=lambda marker: HookStartResult(None, "test_disabled"),
    )
    plan = ActionPlan(
        plan_id="partial",
        ops=(OpKeyTap(Chord(key="a")),),
        source_utterance_id="utterance",
        risk="low",
    )

    first = backend.execute(plan)
    later = backend.execute(plan)

    assert first.status == "error"
    assert backend.poison_record is not None
    assert backend.poison_record.cause == "input_cleanup_uncertain"
    assert later.status == "error"
    assert later.details.startswith(
        "platform_execution_poisoned:input_cleanup_uncertain"
    )
    assert later.executed_ops == 0
    assert "Restore or verify neutral keyboard and mouse state manually" in first.details
    assert "fully exit Voice Muffin" in first.details
    assert "Restart alone does not prove" in first.details
    assert len(script.batches) == 2


@pytest.mark.parametrize("cleanup_inserted", [0, 1])
def test_interruption_modifier_cleanup_only_poisons_when_neutralization_is_uncertain(
    cleanup_inserted: int,
) -> None:
    script = ScriptedSendInput(
        [1, 0, cleanup_inserted] + ([2] if cleanup_inserted else [])
    )
    keyboard = controller(script)
    backend = WindowsBackend(
        keyboard=keyboard,
        context_config=ContextConfig(),
        uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
        hook_source_factory=lambda marker: HookStartResult(None, "test_disabled"),
    )
    cancel = threading.Event()
    plan = ActionPlan(
        plan_id="interrupt-cleanup",
        ops=(OpModifierDown("alt"), OpSleep(5000)),
        source_utterance_id="utterance",
        risk="low",
    )
    timer = threading.Timer(0.01, cancel.set)
    timer.start()
    try:
        interrupted = backend.execute(plan, cancel=cancel)
    finally:
        timer.cancel()

    later = backend.execute(
        ActionPlan(
            plan_id="later",
            ops=(OpText("x"),),
            source_utterance_id="utterance",
            risk="low",
        )
    )

    assert interrupted.status == "interrupted"
    assert interrupted.executed_ops == 1
    assert interrupted.total_ops == 1
    assert "cleanup_requested_records=1" in interrupted.details
    assert f"cleanup_inserted_records={cleanup_inserted}" in interrupted.details
    if cleanup_inserted:
        assert backend.poison_record is None
        assert keyboard.held_modifiers == frozenset()
        assert "poison_state=none" in interrupted.details
        assert later.status == "success"
        assert len(script.batches) == 4
    else:
        assert backend.poison_record is not None
        assert backend.poison_record.cause == "input_cleanup_uncertain"
        assert keyboard.held_modifiers == frozenset({"alt"})
        assert "poison_state=input_cleanup_uncertain" in interrupted.details
        assert "physically press and release ALT" in interrupted.details
        assert later.status == "error"
        assert later.executed_ops == 0
        assert len(script.batches) == 3
