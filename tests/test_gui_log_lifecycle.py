# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue
import time
from types import SimpleNamespace
from typing import cast

from voice_muffin.gui.explanation_watch import ExplanationWatchManager
from voice_muffin.gui.presenter import ExplanationUpdatedMsg, GuiMessage
from voice_muffin.gui.workers import GuiWorkers, SessionEventForwarder
from voice_muffin.runtime.bootstrap import (
    EnvironmentOptions,
    SessionBundle,
    SessionOptions,
)
from voice_muffin.runtime.events import MicStateChanged, RuntimeEvent, UtteranceOutcome
from voice_muffin.runtime.explanation import ExplanationCollector
from voice_muffin.runtime.session import SessionStopResult


def test_stop_lifecycle_has_fence_settle_stop_drain_snapshot_order() -> None:
    calls: list[str] = []
    workers = GuiWorkers(
        queue.Queue(),
        EnvironmentOptions(),
        SessionOptions(),
    )
    session = _OrderedSession(calls)
    bundle = cast(SessionBundle, SimpleNamespace(session=session))
    forwarder = _OrderedForwarder(calls)
    manager = _OrderedManager(calls)

    workers._stop_bundle(
        bundle,
        forwarder,  # type: ignore[arg-type]
        manager,  # type: ignore[arg-type]
    )

    assert calls == [
        "forwarder.barrier",
        "collector/worker.settle",
        "session.stop",
        "forwarder.drain_stop",
        "collector.final_snapshots",
        "collector.diagnostics",
        "watchers.stop",
    ]


def test_last_queued_outcome_survives_stop_and_late_teardown_revision() -> None:
    messages: queue.Queue[GuiMessage] = queue.Queue()
    runtime_events: queue.Queue[RuntimeEvent] = queue.Queue()
    collector = ExplanationCollector(retention_count=20)
    collector.start()
    outcome = UtteranceOutcome(
        utterance_id="last-queued",
        text="the final recognition",
        status="success",
        snapshot_id="snapshot-last",
        text_length=21,
    )
    # Match CommandSession._emit ordering: public event first, collector submit next.
    runtime_events.put(outcome)
    assert collector.submit(outcome)
    ordinal = 0

    def next_ordinal() -> int:
        nonlocal ordinal
        ordinal += 1
        return ordinal

    manager = ExplanationWatchManager(
        collector,
        messages.put,
        session_generation=1,
        next_ordinal=next_ordinal,
    )
    forwarder = SessionEventForwarder(
        runtime_events,
        messages.put,
        event_observer=manager.on_runtime_event,
        poll_seconds=0.01,
    )
    forwarder.start()
    session = _CollectorStoppingSession(collector, runtime_events)
    bundle = cast(SessionBundle, SimpleNamespace(session=session))
    workers = GuiWorkers(
        messages,
        EnvironmentOptions(),
        SessionOptions(),
    )

    workers._stop_bundle(bundle, forwarder, manager)

    updates = _drain_updates(messages)
    assert updates
    assert updates[-1].record.utterance_id == "last-queued"
    assert updates[-1].record.terminal_transcript == "the final recognition"
    assert updates[-1].record.revision >= 2
    assert session.collector_was_non_accepting_after_stop


class _OrderedSession:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls
        self.worker_errors: tuple[str, ...] = ()

    def stop(self) -> SessionStopResult:
        self.calls.append("session.stop")
        now = time.monotonic()
        return SessionStopResult(now + 1.0, now)


class _OrderedForwarder:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def barrier(self, *, timeout: float) -> bool:
        assert timeout <= 0.5
        self.calls.append("forwarder.barrier")
        return True

    def stop(self) -> bool:
        self.calls.append("forwarder.drain_stop")
        return True


class _OrderedManager:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def settle(self, timeout: float) -> bool:
        assert timeout <= 0.5
        self.calls.append("collector/worker.settle")
        return True

    def finalize_stopped(self) -> None:
        self.calls.append("collector.final_snapshots")

    def surface_diagnostics(self) -> None:
        self.calls.append("collector.diagnostics")

    def stop(self, timeout: float) -> tuple[str, ...]:
        assert timeout == 0.5
        self.calls.append("watchers.stop")
        return ()


class _CollectorStoppingSession:
    def __init__(
        self,
        collector: ExplanationCollector,
        runtime_events: queue.Queue[RuntimeEvent],
    ) -> None:
        self.collector = collector
        self.runtime_events = runtime_events
        self.worker_errors: tuple[str, ...] = ()
        self.collector_was_non_accepting_after_stop = False

    def stop(self) -> SessionStopResult:
        late = MicStateChanged(
            "awake",
            "asleep",
            "last-queued",
            origin="api",
        )
        self.runtime_events.put(late)
        assert self.collector.submit(late)
        assert self.collector.shutdown(timeout=1.0)
        diagnostics_before = self.collector.diagnostics()
        rejected = self.collector.submit(late)
        diagnostics_after = self.collector.diagnostics()
        self.collector_was_non_accepting_after_stop = (
            not rejected
            and diagnostics_after.events_submitted
            == diagnostics_before.events_submitted
        )
        now = time.monotonic()
        return SessionStopResult(now + 1.0, now)


def _drain_updates(
    messages: queue.Queue[GuiMessage],
) -> list[ExplanationUpdatedMsg]:
    updates: list[ExplanationUpdatedMsg] = []
    while True:
        try:
            message = messages.get_nowait()
        except queue.Empty:
            return updates
        if isinstance(message, ExplanationUpdatedMsg):
            updates.append(message)
