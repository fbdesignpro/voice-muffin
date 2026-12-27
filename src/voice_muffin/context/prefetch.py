# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
import time
from collections.abc import Iterable

from voice_muffin.context.capture_service import (
    CaptureService,
    MonotonicClock,
    PendingCapture,
    PendingCaptureOutcome,
    PendingCaptureState,
)
from voice_muffin.context.generation import EnvironmentGenerationCounter
from voice_muffin.platform.base import (
    CaptureGroup,
    CaptureRequest,
    InvalidationSource,
    PlatformBackend,
    PlatformContextSnapshot,
)


class ContextPrefetcher:
    """Own one speculative capture candidate for a one-shot session."""

    def __init__(
        self,
        capture_service: CaptureService,
        backend: PlatformBackend,
        generation: EnvironmentGenerationCounter,
        groups: Iterable[CaptureGroup],
        *,
        capture_timeout_ms: int = 400,
        max_prefetch_age_ms: int = 1500,
        invalidation_source: InvalidationSource | None = None,
        monotonic: MonotonicClock = time.monotonic,
    ) -> None:
        if capture_timeout_ms <= 0:
            raise ValueError("capture_timeout_ms must be positive")
        if max_prefetch_age_ms < 0:
            raise ValueError("max_prefetch_age_ms must be non-negative")

        self._capture_service = capture_service
        self._backend = backend
        self._generation = generation
        self._groups = frozenset(groups)
        self._capture_timeout_ms = capture_timeout_ms
        self._max_prefetch_age_ms = max_prefetch_age_ms
        self._monotonic = monotonic
        self._lock = threading.Lock()
        self._source: InvalidationSource | None = None
        self._enabled = False
        self._closed = False
        self._slot: PendingCapture | None = None

        if invalidation_source is not None:
            self.enable(invalidation_source)

    @property
    def groups(self) -> frozenset[CaptureGroup]:
        return self._groups

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled and not self._closed

    @property
    def has_candidate(self) -> bool:
        with self._lock:
            return self._slot is not None

    @property
    def pending(self) -> PendingCapture | None:
        with self._lock:
            return self._slot

    def enable(self, source: InvalidationSource) -> bool:
        """Enable speculation only for a currently running invalidation source."""

        if not source.is_running():
            raise ValueError("cannot enable prefetch with a stopped invalidation source")

        with self._lock:
            if self._closed:
                return False
            if self._enabled:
                if self._source is source:
                    return True
                raise RuntimeError("prefetcher already has an invalidation source")
            self._source = source
            self._enabled = True
            return True

    def disable(self) -> None:
        """Permanently close admission and discard the current slot."""

        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._enabled = False
            pending = self._slot
            self._slot = None
            if pending is not None:
                # The only sanctioned nested order is prefetcher -> pending.
                pending.abandon("prefetch_disabled")

    def maybe_start(self) -> PendingCapture | None:
        """Start one nonblocking speculative capture when admission permits it."""

        # Invalidation-source methods are outside the prefetch lock: a platform
        # source is user code from this class's perspective.
        with self._lock:
            source = self._source
            preliminarily_enabled = self._enabled and not self._closed
        if not preliminarily_enabled or source is None:
            return None
        try:
            if not source.is_running():
                return None
        except Exception:
            return None

        now = self._monotonic()
        with self._lock:
            if self._closed or not self._enabled or self._source is not source:
                return None

            current = self._slot
            if current is not None:
                if self._is_potential_candidate_locked(current, now):
                    return current
                current.abandon("prefetch_candidate_replaced")
                self._slot = None

            deadline = now + self._capture_timeout_ms / 1000
            request = CaptureRequest(
                reason="speculative",
                deadline_monotonic=deadline,
                groups=self._groups,
            )
            pending = self._capture_service.begin(request)
            if pending.state in {
                PendingCaptureState.ABANDONED,
                PendingCaptureState.REJECTED,
            }:
                return None
            self._slot = pending
            return pending

    def take_for_barrier(
        self,
        barrier_monotonic: float | None = None,
        *,
        required_groups: Iterable[CaptureGroup] | None = None,
    ) -> PendingCaptureOutcome | None:
        """Atomically detach and validate the candidate available at the barrier."""

        barrier = self._monotonic() if barrier_monotonic is None else barrier_monotonic
        required = self._groups if required_groups is None else frozenset(required_groups)
        with self._lock:
            pending = self._slot
            if pending is None:
                return None
            outcome = pending.take()
            self._slot = None
            source = self._source

        if outcome is None or source is None:
            return None
        if not self._valid_at_barrier(outcome, source, barrier, required):
            return None
        return outcome

    def _is_potential_candidate_locked(
        self,
        pending: PendingCapture,
        now: float,
    ) -> bool:
        state = pending.state
        if state in {PendingCaptureState.ADMITTED, PendingCaptureState.CALLING}:
            return True
        outcome = pending.peek()
        if outcome is None or outcome.platform_result is None:
            return False
        if not self._groups.issubset(outcome.request.groups):
            return False
        age_ms = (now - outcome.completed_monotonic) * 1000
        if age_ms > self._max_prefetch_age_ms:
            return False
        return _has_reliable_active_window(outcome.request, outcome.platform_result)

    def _valid_at_barrier(
        self,
        outcome: PendingCaptureOutcome,
        source: InvalidationSource,
        barrier_monotonic: float,
        required_groups: frozenset[CaptureGroup],
    ) -> bool:
        if not outcome.is_timely:
            return False
        age_ms = (barrier_monotonic - outcome.completed_monotonic) * 1000
        if age_ms > self._max_prefetch_age_ms:
            return False
        if not required_groups.issubset(outcome.request.groups):
            return False

        result = outcome.platform_result
        if result is None or not _has_reliable_active_window(outcome.request, result):
            return False

        try:
            captured = result.windows.active_window
            assert captured is not None
            current = self._backend.read_foreground_stamp()
            if current is None:
                return False
            if not self._backend.compare_window_refs(captured, current).matches:
                return False

            # These are deliberately the final samples. A deterministic source
            # may stop or increment synchronously during the foreground read.
            if not source.is_running():
                return False
            current_generation = self._generation.generation()
            return outcome.gen_start == outcome.gen_end == current_generation
        except Exception:
            return False


def _has_reliable_active_window(
    request: CaptureRequest,
    result: PlatformContextSnapshot,
) -> bool:
    return (
        CaptureGroup.WINDOWS in request.groups
        and CaptureGroup.WINDOWS in result.obtained_groups
        and result.foreground_consistent
        and result.windows.active_window is not None
        and result.windows.active_info() is not None
    )


__all__ = ["ContextPrefetcher"]
