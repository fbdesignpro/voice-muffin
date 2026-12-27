# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading

import pytest

from voice_muffin.context.generation import EnvironmentGenerationCounter
from voice_muffin.runtime.coordinator import InteractionCoordinator


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def test_two_attempted_transactions_cannot_overlap() -> None:
    counter = EnvironmentGenerationCounter()
    coordinator = InteractionCoordinator(counter)
    first_entered = threading.Event()
    release_first = threading.Event()
    second_attempted = threading.Event()
    second_entered = threading.Event()
    active_ids: list[str] = []

    def first() -> None:
        with coordinator.resolve_utterance("first"):
            active = coordinator.diagnostics().active_transaction
            assert active is not None
            active_ids.append(active.utterance_id)
            first_entered.set()
            assert release_first.wait(timeout=2)

    def second() -> None:
        assert first_entered.wait(timeout=2)
        second_attempted.set()
        with coordinator.resolve_utterance("second"):
            active = coordinator.diagnostics().active_transaction
            assert active is not None
            active_ids.append(active.utterance_id)
            second_entered.set()

    first_thread = threading.Thread(target=first)
    second_thread = threading.Thread(target=second)
    first_thread.start()
    second_thread.start()

    assert first_entered.wait(timeout=1)
    assert second_attempted.wait(timeout=1)
    assert not second_entered.wait(timeout=0.05)
    assert coordinator.diagnostics().is_active

    release_first.set()
    first_thread.join(timeout=1)
    second_thread.join(timeout=1)

    assert not first_thread.is_alive()
    assert not second_thread.is_alive()
    assert active_ids == ["first", "second"]
    assert counter.generation() == 2
    assert not coordinator.diagnostics().is_active


def test_exception_releases_lock_and_bumps_generation() -> None:
    counter = EnvironmentGenerationCounter()
    coordinator = InteractionCoordinator(counter)

    with pytest.raises(InjectedFailure), coordinator.resolve_utterance("failed"):
        raise InjectedFailure

    assert counter.generation() == 1
    assert counter.counts() == {"utterance_transaction": 1}
    assert not coordinator.diagnostics().is_active

    with coordinator.resolve_utterance("next"):
        assert coordinator.diagnostics().active_transaction is not None

    assert counter.generation() == 2


def test_transaction_timing_and_activity_diagnostics() -> None:
    counter = EnvironmentGenerationCounter()
    clock = FakeClock(10.0)
    coordinator = InteractionCoordinator(counter, monotonic=clock)

    initial = coordinator.diagnostics()
    assert not initial.is_active
    assert initial.active_transaction is None
    assert initial.last_transaction is None

    with coordinator.resolve_utterance("utterance-1"):
        active = coordinator.diagnostics()
        assert active.is_active
        assert active.active_transaction is not None
        assert active.active_transaction.utterance_id == "utterance-1"
        assert active.active_transaction.started_monotonic == 10.0
        assert active.active_transaction.ended_monotonic is None
        assert active.active_transaction.duration_ms is None
        clock.now = 10.125

    completed = coordinator.diagnostics()
    assert not completed.is_active
    assert completed.active_transaction is None
    assert completed.last_transaction is not None
    assert completed.last_transaction.utterance_id == "utterance-1"
    assert completed.last_transaction.started_monotonic == 10.0
    assert completed.last_transaction.ended_monotonic == 10.125
    assert completed.last_transaction.duration_ms == pytest.approx(125.0)


def test_capture_spanning_transaction_becomes_generation_stale() -> None:
    counter = EnvironmentGenerationCounter()
    coordinator = InteractionCoordinator(counter)
    capture_started = threading.Event()
    transaction_completed = threading.Event()
    observed_generations: list[int] = []

    def capture() -> None:
        observed_generations.append(counter.generation())
        capture_started.set()
        assert transaction_completed.wait(timeout=2)
        observed_generations.append(counter.generation())

    capture_thread = threading.Thread(target=capture)
    capture_thread.start()
    assert capture_started.wait(timeout=1)

    with coordinator.resolve_utterance("utterance"):
        pass
    transaction_completed.set()
    capture_thread.join(timeout=1)

    assert not capture_thread.is_alive()
    assert observed_generations == [0, 1]


class InjectedFailure(RuntimeError):
    pass
