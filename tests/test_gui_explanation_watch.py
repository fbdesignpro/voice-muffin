# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable

from voice_muffin.gui.explanation_watch import ExplanationWatchManager
from voice_muffin.gui.presenter import (
    ExplanationUpdatedMsg,
    ExplanationWatchWarningMsg,
    GuiMessage,
)
from voice_muffin.runtime.events import UtteranceOutcome
from voice_muffin.runtime.explanation import (
    ExplanationCollectorDiagnostics,
    UtteranceExplanation,
)


def test_blocked_initial_watcher_does_not_delay_newer_utterance() -> None:
    collector = _BlockedFirstCollector()
    messages: queue.Queue[GuiMessage] = queue.Queue()
    manager = _manager(collector, messages.put)

    manager.on_runtime_event(_outcome("slow"))
    assert collector.slow_entered.wait(timeout=1.0)
    manager.on_runtime_event(_outcome("fast"))

    message = _wait_for_update(messages, "fast")
    assert message.record.utterance_id == "fast"
    collector.release_slow.set()
    manager.stop(timeout=1.0)


def test_manager_retains_at_most_ten_independent_watchers() -> None:
    collector = _BlockingCollector()
    messages: queue.Queue[GuiMessage] = queue.Queue()
    manager = _manager(collector, messages.put)

    for index in range(11):
        manager.on_runtime_event(_outcome(f"utterance-{index}"))

    assert manager.retained_count == 10
    collector.release.set()
    manager.stop(timeout=1.0)


def test_initial_wait_is_two_seconds_and_timeout_warns() -> None:
    collector = _InitialTimeoutCollector()
    messages: list[GuiMessage] = []
    manager = _manager(collector, messages.append)

    manager.on_runtime_event(_outcome("initial-timeout"))
    _wait_until(lambda: bool(messages))

    assert collector.initial_timeouts == [2.0]
    warning = messages[-1]
    assert isinstance(warning, ExplanationWatchWarningMsg)
    assert "Timed out after 2s" in warning.text
    manager.stop()


def test_revision_budget_is_absolute_thirty_seconds() -> None:
    clock = _Clock()
    collector = _AdvancingCollector(clock)
    messages: list[GuiMessage] = []
    manager = _manager(collector, messages.append, monotonic=clock)

    manager.on_runtime_event(_outcome("budget"))
    _wait_until(lambda: manager.active_count == 0)

    assert collector.initial_timeouts == [2.0]
    assert collector.revision_timeouts
    assert all(timeout <= 0.25 for timeout in collector.revision_timeouts)
    assert sum(collector.revision_timeouts) == 30.0
    updates = [item for item in messages if isinstance(item, ExplanationUpdatedMsg)]
    assert [item.record.revision for item in updates] == [1, 2, 3]
    manager.stop()


def test_gui_and_concise_forms_are_built_from_the_same_revision() -> None:
    snapshot = _snapshot("same-revision", revision=7)
    collector = _OneSnapshotCollector(snapshot)
    messages: queue.Queue[GuiMessage] = queue.Queue()
    manager = _manager(collector, messages.put)

    manager.on_runtime_event(_outcome("same-revision"))
    update = _wait_for_update(messages, "same-revision")

    assert update.record.revision == 7
    assert update.record.explanation == snapshot.to_gui()
    assert update.record.concise_text == snapshot.render_concise()
    collector.release.set()
    manager.stop(timeout=1.0)


def test_collector_eviction_freezes_card_and_emits_warning() -> None:
    collector = _EvictingCollector()
    messages: list[GuiMessage] = []
    manager = _manager(collector, messages.append)

    manager.on_runtime_event(_outcome("evicted"))
    _wait_until(
        lambda: any(isinstance(item, ExplanationWatchWarningMsg) for item in messages)
    )

    updates = [item for item in messages if isinstance(item, ExplanationUpdatedMsg)]
    warnings = [
        item for item in messages if isinstance(item, ExplanationWatchWarningMsg)
    ]
    assert [item.record.revision for item in updates] == [1]
    assert "frozen at its last complete revision" in warnings[-1].text
    manager.stop()


def test_final_stopped_snapshot_publishes_late_teardown_revision() -> None:
    collector = _StoppedSnapshotCollector()
    messages: list[GuiMessage] = []
    manager = _manager(collector, messages.append)
    manager.on_runtime_event(_outcome("teardown"))
    _wait_until(
        lambda: any(isinstance(item, ExplanationUpdatedMsg) for item in messages)
    )

    collector.current = _snapshot("teardown", revision=4)
    manager.finalize_stopped()
    manager.stop(timeout=1.0)

    updates = [item for item in messages if isinstance(item, ExplanationUpdatedMsg)]
    assert [item.record.revision for item in updates] == [1, 4]


def test_shutdown_undrained_diagnostic_is_visible() -> None:
    collector = _StoppedSnapshotCollector(undrained=3)
    messages: list[GuiMessage] = []
    manager = _manager(collector, messages.append)

    diagnostics = manager.surface_diagnostics()

    assert diagnostics.shutdown_undrained_events == 3
    warning = messages[-1]
    assert isinstance(warning, ExplanationWatchWarningMsg)
    assert "abandoned 3 event(s)" in warning.text


def test_no_text_outcomes_never_schedule_watchers() -> None:
    collector = _InitialTimeoutCollector()
    manager = _manager(collector, lambda message: None)

    manager.on_runtime_event(_outcome("zero", text="", text_length=0))
    manager.on_runtime_event(_outcome("spaces", text="   ", text_length=3))

    assert manager.retained_count == 0
    assert collector.initial_timeouts == []


def _manager(
    collector: object,
    destination: Callable[[GuiMessage], None],
    *,
    monotonic: Callable[[], float] = time.monotonic,
) -> ExplanationWatchManager:
    ordinal = 0

    def next_ordinal() -> int:
        nonlocal ordinal
        ordinal += 1
        return ordinal

    return ExplanationWatchManager(
        collector,  # type: ignore[arg-type]
        destination,
        session_generation=1,
        next_ordinal=next_ordinal,
        monotonic=monotonic,
    )


def _outcome(
    utterance_id: str,
    *,
    text: str = "recognized text",
    text_length: int | None = None,
) -> UtteranceOutcome:
    return UtteranceOutcome(
        utterance_id=utterance_id,
        text=text,
        status="success",
        snapshot_id="snapshot",
        text_length=len(text) if text_length is None else text_length,
    )


def _snapshot(utterance_id: str, *, revision: int = 1) -> UtteranceExplanation:
    return UtteranceExplanation(
        utterance_id=utterance_id,
        entries=(),
        terminal_status="success",
        terminal_stage=None,
        primary_failure_reason=None,
        secondary_failure_reason=None,
        gap_layers=(),
        truncated=False,
        projection_errors=0,
        terminal_text="recognized text",
        terminal_text_length=15,
        revision=revision,
    )


def _wait_for_update(
    messages: queue.Queue[GuiMessage],
    utterance_id: str,
) -> ExplanationUpdatedMsg:
    deadline = time.monotonic() + 1.0
    while True:
        message = messages.get(timeout=max(0.0, deadline - time.monotonic()))
        if (
            isinstance(message, ExplanationUpdatedMsg)
            and message.record.utterance_id == utterance_id
        ):
            return message


def _wait_until(predicate: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 1.0
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("timed out waiting for watcher state")
        time.sleep(0.001)


class _CollectorBase:
    def __init__(self) -> None:
        self.initial_timeouts: list[float] = []

    def get(self, utterance_id: str) -> UtteranceExplanation | None:
        del utterance_id
        return None

    def flush(self, timeout: float = 1.0) -> bool:
        del timeout
        return True

    def diagnostics(self) -> ExplanationCollectorDiagnostics:
        return ExplanationCollectorDiagnostics()


class _BlockedFirstCollector(_CollectorBase):
    def __init__(self) -> None:
        super().__init__()
        self.slow_entered = threading.Event()
        self.release_slow = threading.Event()
        self.release_revisions = threading.Event()

    def wait_for_finalized(
        self, utterance_id: str, timeout: float = 1.0
    ) -> UtteranceExplanation | None:
        self.initial_timeouts.append(timeout)
        if utterance_id == "slow":
            self.slow_entered.set()
            self.release_slow.wait(timeout=1.0)
        return _snapshot(utterance_id)

    def wait_for_revision(
        self, utterance_id: str, after_revision: int, timeout: float = 1.0
    ) -> None:
        del utterance_id, after_revision
        self.release_revisions.wait(timeout=min(timeout, 0.01))

    def get(self, utterance_id: str) -> UtteranceExplanation:
        return _snapshot(utterance_id)


class _BlockingCollector(_CollectorBase):
    def __init__(self) -> None:
        super().__init__()
        self.release = threading.Event()

    def wait_for_finalized(
        self, utterance_id: str, timeout: float = 1.0
    ) -> UtteranceExplanation:
        self.initial_timeouts.append(timeout)
        self.release.wait(timeout=1.0)
        return _snapshot(utterance_id)

    def wait_for_revision(
        self, utterance_id: str, after_revision: int, timeout: float = 1.0
    ) -> None:
        del utterance_id, after_revision
        self.release.wait(timeout=min(timeout, 0.01))

    def get(self, utterance_id: str) -> UtteranceExplanation:
        return _snapshot(utterance_id)


class _InitialTimeoutCollector(_CollectorBase):
    def wait_for_finalized(
        self, utterance_id: str, timeout: float = 1.0
    ) -> None:
        del utterance_id
        self.initial_timeouts.append(timeout)

    def wait_for_revision(
        self, utterance_id: str, after_revision: int, timeout: float = 1.0
    ) -> None:
        del utterance_id, after_revision, timeout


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


class _AdvancingCollector(_CollectorBase):
    def __init__(self, clock: _Clock) -> None:
        super().__init__()
        self.clock = clock
        self.revision_timeouts: list[float] = []
        self.current = _snapshot("budget")
        self.calls = 0

    def wait_for_finalized(
        self, utterance_id: str, timeout: float = 1.0
    ) -> UtteranceExplanation:
        del utterance_id
        self.initial_timeouts.append(timeout)
        return self.current

    def wait_for_revision(
        self, utterance_id: str, after_revision: int, timeout: float = 1.0
    ) -> UtteranceExplanation | None:
        del utterance_id, after_revision
        self.revision_timeouts.append(timeout)
        self.clock.advance(timeout)
        self.calls += 1
        if self.calls in {1, 40}:
            self.current = _snapshot("budget", revision=2 if self.calls == 1 else 3)
            return self.current
        return None

    def get(self, utterance_id: str) -> UtteranceExplanation:
        del utterance_id
        return self.current


class _OneSnapshotCollector(_CollectorBase):
    def __init__(self, snapshot: UtteranceExplanation) -> None:
        super().__init__()
        self.snapshot = snapshot
        self.release = threading.Event()

    def wait_for_finalized(
        self, utterance_id: str, timeout: float = 1.0
    ) -> UtteranceExplanation:
        del utterance_id
        self.initial_timeouts.append(timeout)
        return self.snapshot

    def wait_for_revision(
        self, utterance_id: str, after_revision: int, timeout: float = 1.0
    ) -> None:
        del utterance_id, after_revision
        self.release.wait(timeout=min(timeout, 0.01))

    def get(self, utterance_id: str) -> UtteranceExplanation:
        del utterance_id
        return self.snapshot


class _EvictingCollector(_CollectorBase):
    def wait_for_finalized(
        self, utterance_id: str, timeout: float = 1.0
    ) -> UtteranceExplanation:
        self.initial_timeouts.append(timeout)
        return _snapshot(utterance_id)

    def wait_for_revision(
        self, utterance_id: str, after_revision: int, timeout: float = 1.0
    ) -> None:
        del utterance_id, after_revision, timeout


class _StoppedSnapshotCollector(_OneSnapshotCollector):
    def __init__(self, *, undrained: int = 0) -> None:
        self.current = _snapshot("teardown")
        super().__init__(self.current)
        self.undrained = undrained

    def wait_for_finalized(
        self, utterance_id: str, timeout: float = 1.0
    ) -> UtteranceExplanation:
        del utterance_id
        self.initial_timeouts.append(timeout)
        return self.current

    def get(self, utterance_id: str) -> UtteranceExplanation:
        del utterance_id
        return self.current

    def diagnostics(self) -> ExplanationCollectorDiagnostics:
        return ExplanationCollectorDiagnostics(
            shutdown_undrained_events=self.undrained
        )
