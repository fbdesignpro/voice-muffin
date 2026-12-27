# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
import time
from collections.abc import Iterable

import pytest

from voice_muffin.commands.model import (
    ActionPlan,
    Chord,
    OpKeyTap,
    OpModifierDown,
    OpSleep,
)
from voice_muffin.core.config import ContextConfig
from voice_muffin.platform.base import ExecutionInterrupted
from voice_muffin.platform.windows.executor import WindowsBackend
from voice_muffin.platform.windows.keyboard import INPUT, KeyboardController


class RecordingKeyboard(KeyboardController):
    """KeyboardController with SendInput replaced by a batch recorder."""

    def __init__(self) -> None:
        super().__init__()
        self.batches: list[int] = []

    def _send_input(self, inputs: Iterable[INPUT]) -> None:
        self.batches.append(len(tuple(inputs)))


def test_tap_chord_preset_cancel_stops_after_first_tap_and_releases_modifiers() -> None:
    keyboard = RecordingKeyboard()
    cancel = threading.Event()
    cancel.set()

    with pytest.raises(ExecutionInterrupted):
        keyboard.tap_chord(
            Chord(key="a", mods=frozenset({"ctrl"})), repeat=5, interval_ms=10, cancel=cancel
        )

    # ctrl down, one tap (down+up), ctrl up from the finally-release
    assert keyboard.batches == [1, 2, 1]
    assert keyboard.held_modifiers == frozenset()


def test_tap_chord_zero_interval_checks_cancel_each_iteration() -> None:
    cancel = threading.Event()

    class TripwireKeyboard(RecordingKeyboard):
        def _tap_vk(self, vk: int) -> None:
            super()._tap_vk(vk)
            if len(self.batches) == 2:
                cancel.set()

    keyboard = TripwireKeyboard()

    with pytest.raises(ExecutionInterrupted):
        keyboard.tap_chord(Chord(key="a"), repeat=5, interval_ms=0, cancel=cancel)

    assert len(keyboard.batches) == 2


def test_tap_chord_without_cancel_still_sleeps_between_repeats() -> None:
    keyboard = RecordingKeyboard()

    keyboard.tap_chord(Chord(key="a"), repeat=3, interval_ms=1)

    assert len(keyboard.batches) == 3


def test_windows_backend_preset_cancel_executes_nothing() -> None:
    keyboard = RecordingKeyboard()
    backend = WindowsBackend(keyboard=keyboard, context_config=ContextConfig())
    cancel = threading.Event()
    cancel.set()
    plan = ActionPlan(
        plan_id="utt-1:nav.step",
        ops=(OpKeyTap(Chord(key="a")),),
        source_utterance_id="utt-1",
        risk="low",
    )

    result = backend.execute(plan, cancel=cancel)

    assert result.status == "interrupted"
    assert result.details == "interrupted after 0 of 1 ops"
    assert keyboard.batches == []


def test_windows_backend_interrupts_sleep_and_releases_held_modifiers() -> None:
    keyboard = RecordingKeyboard()
    backend = WindowsBackend(keyboard=keyboard, context_config=ContextConfig())
    cancel = threading.Event()
    plan = ActionPlan(
        plan_id="utt-1:test.hold",
        ops=(OpModifierDown("ctrl"), OpSleep(5000), OpKeyTap(Chord(key="a"))),
        source_utterance_id="utt-1",
        risk="low",
    )
    timer = threading.Timer(0.05, cancel.set)
    started = time.perf_counter()
    timer.start()
    try:
        result = backend.execute(plan, cancel=cancel)
    finally:
        timer.cancel()
    elapsed = time.perf_counter() - started

    assert result.status == "interrupted"
    assert result.details == "interrupted after 1 of 3 ops"
    assert elapsed < 2
    assert keyboard.held_modifiers == frozenset()


def test_windows_backend_interrupts_mid_repeat() -> None:
    keyboard = RecordingKeyboard()
    backend = WindowsBackend(keyboard=keyboard, context_config=ContextConfig())
    cancel = threading.Event()
    plan = ActionPlan(
        plan_id="utt-1:nav.step",
        ops=(OpKeyTap(Chord(key="a"), repeat=50, interval_ms=50),),
        source_utterance_id="utt-1",
        risk="low",
    )
    timer = threading.Timer(0.08, cancel.set)
    started = time.perf_counter()
    timer.start()
    try:
        result = backend.execute(plan, cancel=cancel)
    finally:
        timer.cancel()
    elapsed = time.perf_counter() - started

    assert result.status == "interrupted"
    assert result.details == "interrupted after 1 of 1 ops"
    assert 1 <= len(keyboard.batches) < 50
    assert elapsed < 2


def test_windows_backend_without_cancel_completes() -> None:
    keyboard = RecordingKeyboard()
    backend = WindowsBackend(keyboard=keyboard, context_config=ContextConfig())
    plan = ActionPlan(
        plan_id="utt-1:nav.step",
        ops=(OpKeyTap(Chord(key="a"), repeat=2, interval_ms=1), OpSleep(1)),
        source_utterance_id="utt-1",
        risk="low",
    )

    result = backend.execute(plan)

    assert result.status == "success"
    assert len(keyboard.batches) == 2
