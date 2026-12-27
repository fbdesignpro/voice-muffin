# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""App-owned keyboard monitoring with independently retired session views."""

from __future__ import annotations

import threading
from dataclasses import dataclass, replace
from datetime import date
from typing import cast

from voice_muffin.context.generation import NativePointerSnapshot
from voice_muffin.platform.windows.hooks import (
    HookDiagnostics,
    HookStartResult,
    WindowsInvalidationSource,
    _readiness_name,
)
from voice_muffin.platform.windows.input_marker import generate_input_marker


@dataclass(frozen=True)
class PhysicalKeySnapshot:
    by_day: dict[date, int]
    status: str


class _SessionInputView(WindowsInvalidationSource):
    """A session owns its view, never the application keyboard hook."""

    def __init__(self, owner: WindowsInputMonitor, source: WindowsInvalidationSource) -> None:
        self.owner = owner
        self.source = source
        self._baseline = source.counts()
        self._base_generation = source.generation()
        self._base_pointer = source.pointer_snapshot().sequence
        self._frozen: NativePointerSnapshot | None = None
        self._frozen_generation = 0

    @property
    def startup_status(self) -> str:
        return "ready"

    def generation(self) -> int:
        with self.owner._lock:
            if self._frozen is not None:
                return self._frozen_generation
            return self.source.generation() - self._base_generation

    def counts(self) -> dict[str, int]:
        with self.owner._lock:
            if self._frozen is not None:
                return dict(self._frozen.counts)
            return self._relative(self.source.counts())

    def _relative(self, counts: dict[str, int]) -> dict[str, int]:
        return {key: value - self._baseline.get(key, 0) for key, value in counts.items()}

    def pointer_snapshot(self) -> NativePointerSnapshot:
        with self.owner._lock:
            if self._frozen is not None:
                return self._frozen
            raw = self.source.pointer_snapshot()
            return replace(raw, counts=self._relative(raw.counts), events=tuple(
                event for event in raw.events if event.sequence > self._base_pointer
            ))

    def is_running(self) -> bool:
        with self.owner._lock:
            return self._frozen is None and self.source.is_running()

    def diagnostics(self) -> HookDiagnostics:
        return HookDiagnostics(
            status=self.startup_status, running=self.is_running(),
            thread_alive=self.source.diagnostics().thread_alive, counts=self.counts(),
        )

    def stop(self, deadline_monotonic: float | None = None) -> None:
        with self.owner._lock:
            if self._frozen is not None:
                return
            # Freeze old evidence before a replacement session changes the marker.
            self._frozen_generation = self.generation()
            self._frozen = self.pointer_snapshot()
            self.owner._release(self)


class WindowsInputMonitor:
    """Keep only the keyboard hook alive when no session needs context channels."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._source: WindowsInvalidationSource | None = None
        self._view: _SessionInputView | None = None
        self._marker = generate_input_marker()
        self.status = "not_started"

    def start(self) -> None:
        with self._lock:
            if self._source is not None:
                return
            result = WindowsInvalidationSource.try_start(self._marker, keyboard_only=True)
            self._source, self.status = result.source, result.status

    def acquire(self, marker: int) -> HookStartResult:
        with self._lock:
            source = self._source
            if source is None:
                # Monitoring failure must not remove normal session functionality.
                return WindowsInvalidationSource.try_start(marker)
            if self._view is not None:
                return HookStartResult(None, "context_view_busy")
            status = source._native.set_context(source._handle, True, marker)
            if status != source._native.READY_OK:
                return HookStartResult(None, _readiness_name(source._native, status))
            self._view = _SessionInputView(self, source)
            return HookStartResult(self._view, "ready")

    def _release(self, view: _SessionInputView) -> None:
        if self._view is view:
            source = self._source
            if source is not None:
                source._native.set_context(source._handle, False, self._marker)
            self._view = None

    def sample(self) -> PhysicalKeySnapshot:
        with self._lock:
            source = self._source
            if source is None:
                return PhysicalKeySnapshot({}, self.status)
            raw = source._native.physical_snapshot(source._handle)
            counts = cast(dict[str, int], raw["by_day"])
            status = "ready" if source.is_running() else "monitor_stopped"
            if raw["overflow"]:
                status = "physical_count_overflow"
            self.status = status
            return PhysicalKeySnapshot(
                {date.fromisoformat(day): count for day, count in counts.items()}, status,
            )

    def stop(self) -> None:
        with self._lock:
            if self._view is not None:
                self._view.stop()
            if self._source is not None:
                self._source.stop()
