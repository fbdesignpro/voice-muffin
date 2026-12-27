# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from collections.abc import Iterable

import pytest

from voice_muffin.commands.model import (
    ActionPlan,
    Chord,
    OpKeyTap,
    OpModifierDown,
)
from voice_muffin.core.config import ContextConfig
from voice_muffin.platform.windows.executor import WindowsBackend
from voice_muffin.platform.windows.keyboard import (
    _MODIFIER_VKS,
    INPUT,
    KEYEVENTF_KEYUP,
    KeyboardController,
    SendInputError,
    SendInputResult,
)


def _failing_send_input(fail_vk: int, *, fail_on_up: bool = False):
    """SendInput stand-in that rejects one virtual key press (or release)."""

    calls: list[tuple[int, ...]] = []

    def send_input(count: int, records: object, size: int) -> int:
        del size
        array = tuple(records)  # type: ignore[call-overload]
        calls.append(tuple(int(record.union.ki.wVk) for record in array))
        first = array[0]
        is_up = bool(int(first.union.ki.dwFlags) & KEYEVENTF_KEYUP)
        if int(first.union.ki.wVk) == fail_vk and is_up == fail_on_up:
            return 0
        return count

    return send_input, calls


def test_failed_second_chord_modifier_releases_the_first() -> None:
    send_input, calls = _failing_send_input(_MODIFIER_VKS["shift"])
    keyboard = KeyboardController(marker=1, send_input=send_input)

    with pytest.raises(SendInputError):
        keyboard.tap_chord(Chord(key="a", mods=frozenset({"ctrl", "shift"})))

    # ctrl down, shift down (rejected), ctrl up from the chord cleanup.
    assert calls == [
        (_MODIFIER_VKS["ctrl"],),
        (_MODIFIER_VKS["shift"],),
        (_MODIFIER_VKS["ctrl"],),
    ]
    assert keyboard.held_modifiers == frozenset()


def test_chord_cleanup_keeps_modifiers_held_before_the_chord() -> None:
    keyboard = KeyboardController(marker=1, send_input=lambda count, records, size: count)
    keyboard.modifier_down("ctrl")

    keyboard.tap_chord(Chord(key="a", mods=frozenset({"ctrl", "shift"})))

    assert keyboard.held_modifiers == frozenset({"ctrl"})


def test_chord_release_continues_past_one_failed_key_up() -> None:
    send_input, _ = _failing_send_input(_MODIFIER_VKS["shift"], fail_on_up=True)
    keyboard = KeyboardController(marker=1, send_input=send_input)

    with pytest.raises(SendInputError):
        keyboard.tap_chord(Chord(key="a", mods=frozenset({"ctrl", "shift"})))

    # shift's key-up failed and its cleanup retry also failed, so shift stays
    # recorded, but ctrl must still have been released rather than stranded.
    assert keyboard.held_modifiers == frozenset({"shift"})


class _TapFailsKeyboard(KeyboardController):
    """Records batches; every non-modifier tap raises a confirmed-cleanup SendInputError."""

    def __init__(self) -> None:
        super().__init__()
        self.batches: list[int] = []

    def _send_input(self, inputs: Iterable[INPUT]) -> None:  # type: ignore[override]
        records = tuple(inputs)
        self.batches.append(len(records))
        if len(records) == 2:
            raise SendInputError(SendInputResult(2, 0, 5), ("a_down", "a_up"))


def test_send_input_error_releases_modifiers_held_by_the_plan() -> None:
    keyboard = _TapFailsKeyboard()
    backend = WindowsBackend(keyboard=keyboard, context_config=ContextConfig())
    plan = ActionPlan(
        plan_id="utt-1:test.hold",
        ops=(OpModifierDown("ctrl"), OpKeyTap(Chord(key="a"))),
        source_utterance_id="utt-1",
        risk="low",
    )

    result = backend.execute(plan)

    assert result.status == "error"
    assert result.details.startswith("SendInputError:")
    assert "poison_state=none" in result.details
    assert keyboard.held_modifiers == frozenset()
    assert backend.read_modifier_state().held == frozenset()
