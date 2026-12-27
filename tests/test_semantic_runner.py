# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
from collections.abc import Callable

import pytest

from voice_muffin.platform.base import EffectEvidence, ExecutionResult
from voice_muffin.platform.windows.semantic_runner import SemanticOpRunner


class _Clock:
    def __init__(self) -> None:
        self.value = 0.0
        self.lock = threading.Lock()

    def __call__(self) -> float:
        with self.lock:
            return self.value

    def advance(self, seconds: float) -> None:
        with self.lock:
            self.value += seconds


class _StartFailure:
    def start(self) -> None:
        raise RuntimeError("start failed")


class _InlineThread:
    def __init__(self, target: Callable[[], None]) -> None:
        self.target = target

    def start(self) -> None:
        self.target()


class _SequenceClock:
    def __init__(self, *values: float) -> None:
        self.values = list(values)

    def __call__(self) -> float:
        if len(self.values) > 1:
            return self.values.pop(0)
        return self.values[0]


def _success() -> ExecutionResult:
    return ExecutionResult(
        "success",
        "provider acknowledged",
        executed_ops=1,
        total_ops=1,
        effect_evidence=EffectEvidence.PROVIDER_ACKNOWLEDGED,
    )


def test_cancellation_before_construction_creates_no_worker() -> None:
    constructed = False

    def factory(target: Callable[[], None]) -> _StartFailure:
        nonlocal constructed
        del target
        constructed = True
        return _StartFailure()

    cancel = threading.Event()
    cancel.set()
    runner = SemanticOpRunner(thread_factory=factory)

    result = runner.run(lambda deadline, event, boundary: _success(), timeout_ms=10, cancel=cancel)

    assert not constructed
    assert result.result.status == "interrupted"
    assert result.result.executed_ops == 0
    assert result.poison_cause is None


def test_worker_start_failure_is_zero_effect_and_not_poisoned() -> None:
    runner = SemanticOpRunner(thread_factory=lambda target: _StartFailure())

    outcome = runner.run(lambda deadline, event, boundary: _success(), timeout_ms=10)

    assert outcome.result.status == "error"
    assert outcome.result.details.startswith("semantic_worker_start_failed")
    assert outcome.result.executed_ops == 0
    assert outcome.poison_cause is None


def test_timely_success_preserves_provider_acknowledgement() -> None:
    runner = SemanticOpRunner()

    outcome = runner.run(lambda deadline, event, boundary: _success(), timeout_ms=1000)

    assert outcome.result.status == "success"
    assert outcome.result.executed_ops == 1
    assert outcome.result.effect_evidence is EffectEvidence.PROVIDER_ACKNOWLEDGED
    assert outcome.poison_cause is None


def test_completion_exactly_at_deadline_is_timely() -> None:
    runner = SemanticOpRunner(
        monotonic=_SequenceClock(0.0, 0.1, 0.1),
        thread_factory=_InlineThread,
    )

    outcome = runner.run(lambda deadline, event, boundary: _success(), timeout_ms=100)

    assert outcome.result.status == "success"
    assert outcome.result.executed_ops == 1
    assert outcome.poison_cause is None


def test_late_terminal_publication_reports_deadline_with_exact_count_without_poison() -> None:
    runner = SemanticOpRunner(
        monotonic=_SequenceClock(0.0, 0.101, 0.101),
        thread_factory=_InlineThread,
    )

    outcome = runner.run(lambda deadline, event, boundary: _success(), timeout_ms=100)

    assert outcome.result.status == "error"
    assert outcome.result.details.startswith("semantic_deadline_exceeded_after_terminal")
    assert outcome.result.executed_ops == 1
    assert outcome.result.effect_evidence is EffectEvidence.PROVIDER_ACKNOWLEDGED
    assert outcome.poison_cause is None


def test_terminal_publication_predates_later_cancellation_observation() -> None:
    cancel = threading.Event()
    runner = SemanticOpRunner(thread_factory=_InlineThread)

    def work(
        deadline: float,
        worker_cancel: threading.Event,
        mark_effect_boundary: Callable[[], None],
    ) -> ExecutionResult:
        del deadline, worker_cancel, mark_effect_boundary
        cancel.set()
        return _success()

    outcome = runner.run(work, timeout_ms=1000, cancel=cancel)

    assert outcome.result.status == "success"
    assert outcome.result.executed_ops == 1
    assert outcome.poison_cause is None


def test_unhandled_error_after_effect_boundary_is_indeterminate_without_poison() -> None:
    runner = SemanticOpRunner()

    def work(
        deadline: float,
        cancel: threading.Event,
        mark_effect_boundary: Callable[[], None],
    ) -> ExecutionResult:
        del deadline, cancel
        mark_effect_boundary()
        raise RuntimeError("provider changed selection and raised")

    outcome = runner.run(work, timeout_ms=1000)

    assert outcome.result.status == "error"
    assert outcome.result.details.startswith("semantic_select_indeterminate")
    assert outcome.result.executed_ops == 1
    assert outcome.result.effect_evidence is EffectEvidence.INDETERMINATE
    assert outcome.poison_cause is None


@pytest.mark.concurrency
def test_cancellation_abandons_without_grace_and_ignores_late_publication() -> None:
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    worker_done = threading.Event()
    cancel = threading.Event()

    def work(
        deadline: float,
        worker_cancel: threading.Event,
        mark_effect_boundary: Callable[[], None],
    ) -> ExecutionResult:
        del deadline, worker_cancel, mark_effect_boundary
        entered.set()
        assert release.wait(timeout=1)
        finished.set()
        return _success()

    def wait_for_publication(event: threading.Event, timeout: float) -> bool:
        del event, timeout
        assert entered.wait(timeout=1)
        cancel.set()
        return False

    def thread_factory(target: Callable[[], None]) -> threading.Thread:
        def wrapped() -> None:
            try:
                target()
            finally:
                worker_done.set()

        return threading.Thread(target=wrapped, daemon=True)

    runner = SemanticOpRunner(
        thread_factory=thread_factory,
        wait_for_publication=wait_for_publication,
    )
    outcome = runner.run(work, timeout_ms=1000, cancel=cancel)

    assert outcome.result.status == "interrupted"
    assert outcome.result.details == "semantic_effect_boundary_unknown"
    assert outcome.result.executed_ops == 1
    assert outcome.result.effect_evidence is EffectEvidence.INDETERMINATE
    assert outcome.poison_cause == "semantic_worker_abandoned"

    release.set()
    assert finished.wait(timeout=1)
    assert worker_done.wait(timeout=1)
    assert runner.ignored_late_publications == 1


@pytest.mark.concurrency
def test_deadline_abandonment_is_deterministic_with_injected_clock() -> None:
    clock = _Clock()
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def work(
        deadline: float,
        cancel: threading.Event,
        mark_effect_boundary: Callable[[], None],
    ) -> ExecutionResult:
        del deadline, cancel, mark_effect_boundary
        entered.set()
        assert release.wait(timeout=1)
        finished.set()
        return _success()

    def advance_deadline(event: threading.Event, timeout: float) -> bool:
        del event, timeout
        assert entered.wait(timeout=1)
        clock.advance(1.0)
        return False

    runner = SemanticOpRunner(
        monotonic=clock,
        wait_for_publication=advance_deadline,
    )
    outcome = runner.run(work, timeout_ms=100)

    assert outcome.result.status == "error"
    assert outcome.result.details == (
        "semantic_deadline_exceeded:semantic_effect_boundary_unknown"
    )
    assert outcome.result.executed_ops == 1
    assert outcome.poison_cause == "semantic_worker_abandoned"
    release.set()
    assert finished.wait(timeout=1)


@pytest.mark.concurrency
def test_second_active_worker_is_an_authority_breach() -> None:
    entered = threading.Event()
    release = threading.Event()
    first_outcome: list[object] = []
    runner = SemanticOpRunner()

    def blocking_work(
        deadline: float,
        cancel: threading.Event,
        mark_effect_boundary: Callable[[], None],
    ) -> ExecutionResult:
        del deadline, cancel, mark_effect_boundary
        entered.set()
        assert release.wait(timeout=1)
        return _success()

    first = threading.Thread(
        target=lambda: first_outcome.append(runner.run(blocking_work, timeout_ms=1000))
    )
    first.start()
    assert entered.wait(timeout=1)

    second = runner.run(lambda deadline, event, boundary: _success(), timeout_ms=1000)

    assert second.result.status == "internal_error"
    assert second.result.details == "backend_effect_boundary_breach"
    assert second.result.executed_ops == 0
    assert second.poison_cause == "backend_effect_boundary_breach"
    release.set()
    first.join(timeout=1)
    assert not first.is_alive()
    assert first_outcome
