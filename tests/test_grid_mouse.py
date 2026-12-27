# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

import pytest

from tests.test_windows_input_marker import ScriptedSendInput, TrackedDpiAwareness
from voice_muffin.commands.model import (
    ActionPlan,
    ActionPreconditions,
    OpMouseClickAt,
    OpMouseMoveAt,
)
from voice_muffin.commands.plan_validation import validate_action_plan
from voice_muffin.context.model import WindowRef
from voice_muffin.platform.windows.keyboard import (
    INPUT_KEYBOARD,
    KeyboardController,
    SendInputError,
)


def _keyboard(script, *, held=()):
    return KeyboardController(
        marker=0x1234, send_input=script, get_last_error=lambda: 5,
        virtual_screen_reader=lambda: (-1920, -100, 5760, 2260),
        dpi_awareness=TrackedDpiAwareness(),
        key_state_reader=lambda vk: 0x8000 if vk in held else 0,
    )


def test_double_click_and_requested_modifiers_form_one_marked_batch():
    script = ScriptedSendInput([11])
    keyboard = _keyboard(script)
    keyboard.click_mouse_at(-1800, 0, click_count=2, modifiers=("ctrl", "alt", "shift"))
    assert len(script.batches) == 1
    records = script.batches[0]
    assert records[0].flags == 0xC001
    assert [r.virtual_key for r in records[1:4]] == [0x11, 0x12, 0x10]
    assert [r.flags for r in records[4:8]] == [2, 4, 2, 4]
    assert [r.virtual_key for r in records[8:]] == [0x10, 0x12, 0x11]
    assert [r.flags for r in records[8:]] == [2, 2, 2]
    assert {r.marker for r in records} == {0x1234}
    assert keyboard.held_modifiers == frozenset()


def test_modifiers_already_held_physically_or_by_voice_are_not_released():
    script = ScriptedSendInput([1, 5])
    keyboard = _keyboard(script, held=(0x11,))
    keyboard.modifier_down("alt")
    keyboard.click_mouse_at(10, 10, modifiers=("ctrl", "alt", "shift"))
    records = script.batches[1]
    assert [r.virtual_key for r in records if r.kind == INPUT_KEYBOARD] == [0x10, 0x10]
    assert keyboard.held_modifiers == frozenset({"alt"})


@pytest.mark.parametrize("inserted", range(11))
def test_every_partial_double_click_prefix_only_releases_inserted_downs(inserted):
    # Prefix roles: move, ctrl/alt/shift down, two click pairs, shift/alt/ctrl up.
    roles = [("move", 0), ("key", 0x11), ("key", 0x12), ("key", 0x10),
             ("mouse", 1), ("mouse", -1), ("mouse", 1), ("mouse", -1),
             ("up", 0x10), ("up", 0x12), ("up", 0x11)]
    held = set()
    for kind, value in roles[:inserted]:
        if kind == "key":
            held.add(("key", value))
        elif kind == "up":
            held.discard(("key", value))
        elif kind == "mouse" and value == 1:
            held.add(("mouse", 1))
        elif kind == "mouse":
            held.discard(("mouse", 1))
    script = ScriptedSendInput([inserted] + ([len(held)] if held else []))
    keyboard = _keyboard(script)
    with pytest.raises(SendInputError) as error:
        keyboard.click_mouse_at(0, 0, click_count=2, modifiers=("ctrl", "alt", "shift"))
    assert error.value.cleanup_confirmed
    assert error.value.result.inserted == inserted
    assert len(script.batches) == (2 if held else 1)
    if held:
        assert len(script.batches[1]) == len(held)
        assert {r.marker for r in script.batches[1]} == {0x1234}


def test_move_has_no_button_or_modifier_records():
    script = ScriptedSendInput([1])
    keyboard = _keyboard(script)
    keyboard.move_mouse_at(-1920, -100)
    assert len(script.batches[0]) == 1
    assert script.batches[0][0].flags == 0xC001


def test_coordinate_plans_require_one_atomic_operation_and_no_focus_guard():
    op = OpMouseMoveAt(0, 0)
    plan = ActionPlan("grid", (op,), "test", "low")
    assert validate_action_plan(plan) is None
    guarded = ActionPlan("grid", (op,), "test", "low", ActionPreconditions(
        expected_active_window=WindowRef("windows", "1:2:3")))
    assert validate_action_plan(guarded) == "invalid_semantic_plan"
    assert validate_action_plan(ActionPlan("grid", (op, OpMouseClickAt(0, 0)), "test", "low")) == "invalid_semantic_plan"
