# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Independent, bounded explanation revision watchers for the GUI."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from voice_muffin.runtime.events import RuntimeEvent, UtteranceOutcome
from voice_muffin.runtime.explanation import (
    ExplanationCollectorDiagnostics,
    UtteranceExplanation,
)

from .logs import LOG_CARD_LIMIT, build_gui_log_record, outcome_is_meaningful
from .presenter import (
    ExplanationUpdatedMsg,
    ExplanationWatchWarningMsg,
    GuiMessage,
)

INITIAL_FINALIZATION_SECONDS = 2.0
REVISION_SLICE_SECONDS = 0.25
LATE_REVISION_BUDGET_SECONDS = 30.0
WATCHER_STOP_SECONDS = 0.5


class ExplanationSource(Protocol):
    def wait_for_finalized(
        self,
        utterance_id: str,
        timeout: float = 1.0,
    ) -> UtteranceExplanation | None: ...

    def wait_for_revision(
        self,
        utterance_id: str,
        after_revision: int,
        timeout: float = 1.0,
    ) -> UtteranceExplanation | None: ...

    def get(self, utterance_id: str) -> UtteranceExplanation | None: ...

    def flush(self, timeout: float = 1.0) -> bool: ...

    def diagnostics(self) -> ExplanationCollectorDiagnostics: ...


class WatchThreadFactory(Protocol):
    def __call__(
        self,
        *,
        target: Callable[[], None],
        name: str,
        daemon: bool = False,
    ) -> threading.Thread: ...


@dataclass
class _WatchEntry:
    utterance_id: str
    ordinal: int
    cancel: threading.Event
    thread: threading.Thread | None = None
    last_revision: int = -1


class ExplanationWatchManager:
    """Own at most one independent late-revision watch per retained card."""

    def __init__(
        self,
        collector: ExplanationSource,
        destination: Callable[[GuiMessage], None],
        *,
        session_generation: int,
        next_ordinal: Callable[[], int],
        thread_factory: WatchThreadFactory = threading.Thread,
        monotonic: Callable[[], float] = time.monotonic,
        initial_timeout: float = INITIAL_FINALIZATION_SECONDS,
        revision_slice: float = REVISION_SLICE_SECONDS,
        revision_budget: float = LATE_REVISION_BUDGET_SECONDS,
        card_limit: int = LOG_CARD_LIMIT,
    ) -> None:
        if session_generation <= 0:
            raise ValueError("session_generation must be positive")
        if initial_timeout <= 0 or revision_slice <= 0 or revision_budget <= 0:
            raise ValueError("explanation watch durations must be positive")
        if card_limit <= 0:
            raise ValueError("card_limit must be positive")
        self._collector = collector
        self._destination = destination
        self._session_generation = session_generation
        self._next_ordinal = next_ordinal
        self._thread_factory = thread_factory
        self._monotonic = monotonic
        self._initial_timeout = initial_timeout
        self._revision_slice = revision_slice
        self._revision_budget = revision_budget
        self._card_limit = card_limit

        self._lock = threading.RLock()
        self._entries: OrderedDict[str, _WatchEntry] = OrderedDict()
        self._seen_utterance_ids: set[str] = set()
        self._warning_keys: set[tuple[str, str]] = set()
        self._stopping = False

    @property
    def retained_count(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def active_count(self) -> int:
        with self._lock:
            return sum(
                entry.thread is not None and entry.thread.is_alive()
                for entry in self._entries.values()
            )

    def on_runtime_event(self, event: RuntimeEvent) -> None:
        if not isinstance(event, UtteranceOutcome) or not _meaningful_outcome(event):
            return
        self._admit(event.utterance_id)

    def settle(self, timeout: float) -> bool:
        """Flush collector work accepted before the forwarder barrier."""

        if timeout < 0:
            raise ValueError("settle timeout must be non-negative")
        settled = self._collector.flush(timeout)
        if not settled:
            self._warn(
                "pre_stop_flush",
                "*",
                "Explanation collector did not settle before engine stop; "
                "the newest card may be partial.",
            )
        return settled

    def finalize_stopped(self) -> None:
        """Publish final readable snapshots after the collector has stopped."""

        with self._lock:
            self._stopping = True
            entries = tuple(self._entries.values())
            for entry in entries:
                entry.cancel.set()
        for entry in entries:
            snapshot = self._collector.get(entry.utterance_id)
            if snapshot is None or not snapshot.finalized:
                self._warn(
                    "missing_terminal_snapshot",
                    entry.utterance_id,
                    "Final explanation snapshot is missing for utterance "
                    f"{entry.utterance_id!r}; the Logs card was frozen at its "
                    "last complete revision.",
                )
                continue
            self._publish(entry, snapshot, allow_stopping=True)

    def surface_diagnostics(self) -> ExplanationCollectorDiagnostics:
        diagnostics = self._collector.diagnostics()
        if diagnostics.shutdown_undrained_events:
            self._warn(
                "shutdown_undrained",
                "*",
                "Explanation collector abandoned "
                f"{diagnostics.shutdown_undrained_events} event(s) during shutdown; "
                "one or more Logs cards may be incomplete.",
            )
        return diagnostics

    def stop(self, timeout: float = WATCHER_STOP_SECONDS) -> tuple[str, ...]:
        if timeout < 0:
            raise ValueError("watcher stop timeout must be non-negative")
        with self._lock:
            self._stopping = True
            entries = tuple(self._entries.values())
            for entry in entries:
                entry.cancel.set()
        deadline = self._monotonic() + timeout
        unresolved: list[str] = []
        for entry in entries:
            thread = entry.thread
            if thread is None or thread is threading.current_thread():
                continue
            thread.join(timeout=max(0.0, deadline - self._monotonic()))
            if thread.is_alive():
                unresolved.append(entry.utterance_id)
        if unresolved:
            joined = ", ".join(repr(value) for value in unresolved)
            self._warn(
                "watchers_unresolved",
                "*",
                f"Explanation watchers did not stop in time: {joined}.",
            )
        return tuple(unresolved)

    def _admit(self, utterance_id: str) -> None:
        retired: _WatchEntry | None = None
        with self._lock:
            if self._stopping or utterance_id in self._seen_utterance_ids:
                return
            self._seen_utterance_ids.add(utterance_id)
            if len(self._entries) >= self._card_limit:
                _, retired = self._entries.popitem(last=False)
                retired.cancel.set()
            entry = _WatchEntry(
                utterance_id=utterance_id,
                ordinal=self._next_ordinal(),
                cancel=threading.Event(),
            )
            self._entries[utterance_id] = entry
            thread = self._thread_factory(
                target=lambda: self._run_watch(entry),
                name=f"voice-muffin-explanation-{entry.ordinal}",
                daemon=True,
            )
            entry.thread = thread
        # Cancellation is observed within one 250 ms revision slice. The retained
        # set is already capped, so a retired utterance can never publish again.
        del retired
        try:
            thread.start()
        except BaseException:
            with self._lock:
                if self._entries.get(utterance_id) is entry:
                    del self._entries[utterance_id]
            self._warn(
                "watcher_start",
                utterance_id,
                f"Could not start the explanation watcher for {utterance_id!r}.",
            )
            raise

    def _run_watch(self, entry: _WatchEntry) -> None:
        snapshot = self._collector.wait_for_finalized(
            entry.utterance_id,
            timeout=self._initial_timeout,
        )
        if entry.cancel.is_set() or not self._is_retained(entry):
            return
        if snapshot is None or not snapshot.finalized:
            with self._lock:
                if self._entries.get(entry.utterance_id) is entry:
                    del self._entries[entry.utterance_id]
                stopping = self._stopping
            if not stopping:
                self._warn(
                    "initial_timeout",
                    entry.utterance_id,
                    "Timed out after "
                    f"{self._initial_timeout:g}s waiting for the initial finalized "
                    f"explanation for {entry.utterance_id!r}.",
                )
            return
        self._publish(entry, snapshot)
        deadline = self._monotonic() + self._revision_budget
        revision = snapshot.revision
        while not entry.cancel.is_set() and self._is_retained(entry):
            remaining = deadline - self._monotonic()
            if remaining <= 0:
                return
            newer = self._collector.wait_for_revision(
                entry.utterance_id,
                revision,
                timeout=min(self._revision_slice, remaining),
            )
            if newer is not None:
                revision = max(revision, newer.revision)
                if newer.finalized:
                    self._publish(entry, newer)
                continue
            if entry.cancel.is_set() or not self._is_retained(entry):
                return
            if self._collector.get(entry.utterance_id) is None:
                self._warn(
                    "collector_eviction",
                    entry.utterance_id,
                    "Explanation collector evicted utterance "
                    f"{entry.utterance_id!r} while its card was still visible; "
                    "the card was frozen at its last complete revision.",
                )
                return

    def _publish(
        self,
        entry: _WatchEntry,
        snapshot: UtteranceExplanation,
        *,
        allow_stopping: bool = False,
    ) -> bool:
        record = build_gui_log_record(
            snapshot,
            session_generation=self._session_generation,
            ordinal=entry.ordinal,
        )
        with self._lock:
            if self._entries.get(entry.utterance_id) is not entry:
                return False
            if self._stopping and not allow_stopping:
                return False
            if snapshot.revision <= entry.last_revision:
                return False
            entry.last_revision = snapshot.revision
        self._destination(ExplanationUpdatedMsg(record))
        return True

    def _is_retained(self, entry: _WatchEntry) -> bool:
        with self._lock:
            return self._entries.get(entry.utterance_id) is entry

    def _warn(
        self,
        kind: str,
        utterance_id: str,
        text: str,
    ) -> None:
        key = (kind, utterance_id)
        with self._lock:
            if key in self._warning_keys:
                return
            self._warning_keys.add(key)
        self._destination(ExplanationWatchWarningMsg(text))


def _meaningful_outcome(event: UtteranceOutcome) -> bool:
    return outcome_is_meaningful(
        text=event.text,
        text_length=event.text_length,
        status=event.status,
        primary_failure_reason=event.primary_failure_reason,
    )


__all__ = [
    "INITIAL_FINALIZATION_SECONDS",
    "LATE_REVISION_BUDGET_SECONDS",
    "REVISION_SLICE_SECONDS",
    "WATCHER_STOP_SECONDS",
    "ExplanationSource",
    "ExplanationWatchManager",
    "WatchThreadFactory",
]
