# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import TypeAlias

from voice_muffin.context.capture_progress import (
    capture_progress_scope,
    report_capture_progress,
)
from voice_muffin.context.generation import EnvironmentGenerationCounter
from voice_muffin.platform.base import CaptureRequest, PlatformBackend, PlatformContextSnapshot

MonotonicClock: TypeAlias = Callable[[], float]
ThreadFactory: TypeAlias = Callable[..., threading.Thread]


class PendingCaptureState(StrEnum):
    ADMITTED = "admitted"
    CALLING = "calling"
    COMPLETED = "completed"
    ABANDONED = "abandoned"
    REJECTED = "rejected"


class CaptureServiceState(StrEnum):
    OPEN = "open"
    CLOSED = "closed"


@dataclass(frozen=True)
class PendingCaptureOutcome:
    """One immutable capture-worker publication.

    ``platform_result`` is absent when the backend raised. Admission rejection and
    abandonment do not manufacture an outcome; their diagnostic code remains on
    :class:`PendingCapture` instead.
    """

    request: CaptureRequest
    platform_result: PlatformContextSnapshot | None
    gen_start: int
    gen_end: int
    completed_monotonic: float
    error_code: str | None = None
    error_details: str = ""

    @property
    def is_timely(self) -> bool:
        return self.completed_monotonic <= self.request.deadline_monotonic

    @property
    def has_platform_data(self) -> bool:
        result = self.platform_result
        return result is not None and bool(result.obtained_groups)


class PendingCapture:
    """The single-consumer state for one admitted or rejected capture."""

    def __init__(
        self,
        request: CaptureRequest,
        monotonic: MonotonicClock,
        *,
        state: PendingCaptureState = PendingCaptureState.ADMITTED,
        failure_code: str | None = None,
        failure_details: str = "",
        worker_exited: bool = False,
    ) -> None:
        self.request = request
        self._monotonic = monotonic
        self._lock = threading.Lock()
        self._completion = threading.Event()
        self._worker_exited_event = threading.Event()
        self._state = state
        self._published_outcome: PendingCaptureOutcome | None = None
        self._outcome: PendingCaptureOutcome | None = None
        self._taken = False
        self._failure_code = failure_code
        self._failure_details = failure_details
        self._worker_exited = worker_exited
        self._call_started_monotonic: float | None = None
        self._last_progress_stage: str | None = None
        self._last_progress_monotonic: float | None = None

        if state in {
            PendingCaptureState.COMPLETED,
            PendingCaptureState.ABANDONED,
            PendingCaptureState.REJECTED,
        }:
            self._completion.set()
        if worker_exited:
            self._worker_exited_event.set()

    @classmethod
    def rejected(
        cls,
        request: CaptureRequest,
        monotonic: MonotonicClock,
        code: str,
        details: str = "",
    ) -> PendingCapture:
        return cls(
            request,
            monotonic,
            state=PendingCaptureState.REJECTED,
            failure_code=code,
            failure_details=details,
            worker_exited=True,
        )

    @property
    def state(self) -> PendingCaptureState:
        with self._lock:
            return self._state

    @property
    def worker_exited(self) -> bool:
        with self._lock:
            return self._worker_exited

    @property
    def taken(self) -> bool:
        with self._lock:
            return self._taken

    @property
    def failure_code(self) -> str | None:
        with self._lock:
            if self._failure_code is not None:
                return self._failure_code
            if self._published_outcome is not None:
                return self._published_outcome.error_code
            return None

    @property
    def failure_details(self) -> str:
        with self._lock:
            if self._failure_details:
                return self._failure_details
            if self._published_outcome is not None:
                return self._published_outcome.error_details
            return ""

    @property
    def completed_monotonic(self) -> float | None:
        with self._lock:
            if self._published_outcome is None:
                return None
            return self._published_outcome.completed_monotonic

    @property
    def is_signaled(self) -> bool:
        return self._completion.is_set()

    def peek(self) -> PendingCaptureOutcome | None:
        """Inspect an untaken timely completion without consuming it."""

        with self._lock:
            if (
                self._state is PendingCaptureState.COMPLETED
                and not self._taken
                and self._outcome is not None
                and self._outcome.is_timely
            ):
                return self._outcome
            return None

    def take(self) -> PendingCaptureOutcome | None:
        """Take a completed result, or abandon an incomplete capture without waiting."""

        with self._lock:
            outcome = self._take_completed_locked()
            if outcome is not None:
                return outcome
            if self._state in {
                PendingCaptureState.ADMITTED,
                PendingCaptureState.CALLING,
            }:
                self._abandon_locked("capture_abandoned")
            return None

    def wait_until(self, deadline_monotonic: float) -> PendingCaptureOutcome | None:
        """Wait against one absolute deadline and atomically take or abandon."""

        effective_deadline = min(deadline_monotonic, self.request.deadline_monotonic)
        while True:
            with self._lock:
                outcome = self._take_completed_locked(effective_deadline)
                if outcome is not None:
                    return outcome
                if self._state in {
                    PendingCaptureState.ABANDONED,
                    PendingCaptureState.REJECTED,
                    PendingCaptureState.COMPLETED,
                }:
                    return None

                remaining = effective_deadline - self._monotonic()
                if remaining <= 0:
                    self._abandon_locked("capture_timeout")
                    return None

            # The event is set only for terminal states. Rechecking the absolute
            # deadline after every wake makes clock jumps and spurious wakes safe.
            self._completion.wait(timeout=remaining)

    def abandon(self, reason: str = "capture_abandoned") -> bool:
        """Make any untaken outcome unavailable and wake waiters immediately."""

        with self._lock:
            if self._taken:
                return False
            if self._state in {
                PendingCaptureState.ADMITTED,
                PendingCaptureState.CALLING,
                PendingCaptureState.COMPLETED,
            }:
                self._abandon_locked(reason)
                return True
            return False

    def wait_worker_exited(self, timeout: float | None = None) -> bool:
        return self._worker_exited_event.wait(timeout)

    def _begin_call(self) -> bool:
        now = self._monotonic()
        with self._lock:
            if self._state is not PendingCaptureState.ADMITTED:
                return False
            self._state = PendingCaptureState.CALLING
            self._call_started_monotonic = now
            self._last_progress_stage = "backend.capture_context"
            self._last_progress_monotonic = now
            return True

    def _report_progress(self, stage: str) -> None:
        bounded = ".".join(part for part in stage.strip().split(".") if part)[:160]
        if not bounded:
            return
        recorded = self._monotonic()
        with self._lock:
            if self._worker_exited:
                return
            self._last_progress_stage = bounded
            self._last_progress_monotonic = recorded

    def _complete(self, outcome: PendingCaptureOutcome) -> bool:
        with self._lock:
            if self._state is not PendingCaptureState.CALLING:
                return False
            self._published_outcome = outcome
            if not outcome.is_timely:
                self._failure_code = "capture_timeout"
                self._failure_details = self._timeout_details_locked(
                    outcome.completed_monotonic,
                    prefix="capture completed after its absolute deadline",
                )
                self._state = PendingCaptureState.ABANDONED
                self._completion.set()
                return False
            self._outcome = outcome
            self._state = PendingCaptureState.COMPLETED
            self._completion.set()
            return True

    def _finish_start_failure(self, details: str) -> bool:
        with self._lock:
            rejected = self._state is PendingCaptureState.ADMITTED
            if rejected:
                self._state = PendingCaptureState.REJECTED
                self._failure_code = "capture_thread_start_failed"
                self._failure_details = details
                self._completion.set()
            self._worker_exited = True
            self._worker_exited_event.set()
            return rejected

    def _mark_worker_exited(self) -> None:
        with self._lock:
            self._worker_exited = True
            self._worker_exited_event.set()

    def _take_completed_locked(
        self,
        deadline_monotonic: float | None = None,
    ) -> PendingCaptureOutcome | None:
        deadline = (
            self.request.deadline_monotonic if deadline_monotonic is None else deadline_monotonic
        )
        if (
            self._state is PendingCaptureState.COMPLETED
            and not self._taken
            and self._outcome is not None
            and self._outcome.completed_monotonic <= deadline
        ):
            self._taken = True
            return self._outcome
        return None

    def _abandon_locked(self, reason: str) -> None:
        details = (
            self._timeout_details_locked(
                self._monotonic(),
                prefix="capture deadline expired",
            )
            if reason == "capture_timeout"
            else ""
        )
        self._outcome = None
        self._state = PendingCaptureState.ABANDONED
        self._failure_code = reason
        self._failure_details = details
        self._completion.set()

    def _timeout_details_locked(
        self,
        now: float,
        *,
        prefix: str,
    ) -> str:
        fields = [
            prefix,
            f"reason={self.request.reason}",
            f"attempt={self.request.attempt}",
            f"worker_state={self._state.value}",
        ]
        if self._last_progress_stage is not None:
            fields.append(f"last_stage={self._last_progress_stage}")
        if self._last_progress_monotonic is not None:
            stage_ms = max(0.0, (now - self._last_progress_monotonic) * 1000)
            fields.append(f"stage_ms={stage_ms:.1f}")
        if self._call_started_monotonic is not None:
            elapsed_ms = max(0.0, (now - self._call_started_monotonic) * 1000)
            fields.append(f"elapsed_ms={elapsed_ms:.1f}")
        return "; ".join(fields)


class CaptureService:
    """Run bounded disposable context captures without a pool or work queue."""

    def __init__(
        self,
        backend: PlatformBackend,
        generation: EnvironmentGenerationCounter,
        *,
        max_capture_threads: int = 4,
        monotonic: MonotonicClock = time.monotonic,
        thread_factory: ThreadFactory = threading.Thread,
    ) -> None:
        if max_capture_threads <= 0:
            raise ValueError("max_capture_threads must be positive")

        self._backend = backend
        self._generation = generation
        self._max_capture_threads = max_capture_threads
        self._monotonic = monotonic
        self._thread_factory = thread_factory
        self._lock = threading.Lock()
        self._state = CaptureServiceState.OPEN
        self._workers: set[PendingCapture] = set()

    @property
    def state(self) -> CaptureServiceState:
        with self._lock:
            return self._state

    @property
    def max_capture_threads(self) -> int:
        return self._max_capture_threads

    @property
    def live_worker_count(self) -> int:
        with self._lock:
            return len(self._workers)

    @property
    def live_speculative_count(self) -> int:
        with self._lock:
            return sum(pending.request.reason == "speculative" for pending in self._workers)

    @property
    def live_status_count(self) -> int:
        with self._lock:
            return sum(pending.request.reason == "status" for pending in self._workers)

    def failure_details_for(self, pending: PendingCapture) -> str:
        """Add a lock-safe snapshot of live/abandoned capture workers."""

        details = pending.failure_details
        with self._lock:
            workers = tuple(self._workers)
            maximum = self._max_capture_threads
        states = tuple(worker.state for worker in workers)
        registry = (
            f"live_workers={len(workers)}/{maximum}; "
            f"abandoned_live_workers="
            f"{sum(state is PendingCaptureState.ABANDONED for state in states)}; "
            f"calling_live_workers="
            f"{sum(state is PendingCaptureState.CALLING for state in states)}; "
            f"speculative_live_workers="
            f"{sum(worker.request.reason == 'speculative' for worker in workers)}; "
            f"status_live_workers="
            f"{sum(worker.request.reason == 'status' for worker in workers)}"
        )
        return f"{details}; {registry}" if details else registry

    def begin(self, request: CaptureRequest) -> PendingCapture:
        """Atomically admit one capture and start its dedicated daemon worker."""

        with self._lock:
            rejection = self._admission_rejection_locked(request)
            if rejection is None:
                pending = PendingCapture(request, self._monotonic)
                self._workers.add(pending)

        if rejection is not None:
            # Constructing the already-signaled rejection happens after releasing
            # the service registry lock.
            return PendingCapture.rejected(request, self._monotonic, rejection)

        try:
            worker = self._thread_factory(
                target=self._run_worker,
                args=(pending,),
                name="voice-muffin-context-capture",
                daemon=True,
            )
            worker.start()
        except Exception as error:
            # Registry removal precedes publication on the pending object, preserving
            # the service-lock -> pending-lock prohibition.
            with self._lock:
                self._workers.discard(pending)
            pending._finish_start_failure(f"{type(error).__name__}: {error}")

        return pending

    def close(self) -> None:
        """Close admission and abandon all outstanding captures without joining."""

        with self._lock:
            if self._state is CaptureServiceState.CLOSED:
                return
            self._state = CaptureServiceState.CLOSED
            outstanding = tuple(self._workers)

        for pending in outstanding:
            pending.abandon("capture_service_closed")

    def _admission_rejection_locked(self, request: CaptureRequest) -> str | None:
        if self._state is CaptureServiceState.CLOSED:
            return "capture_service_closed"

        live_count = len(self._workers)
        if live_count >= self._max_capture_threads:
            return "capture_threads_exhausted"

        if request.reason == "speculative":
            free_slots = self._max_capture_threads - live_count
            speculative_live = any(
                pending.request.reason == "speculative" for pending in self._workers
            )
            if speculative_live or free_slots < 2:
                return "speculative_slot_reserved"

        # An advisory status sample (M123) never shares the service with any
        # other worker, so it can neither delay a barrier capture nor hold a
        # slot a speculative capture would otherwise have used. A live status
        # worker still counts as a live worker for every rule above.
        if request.reason == "status" and live_count > 0:
            return "status_slot_reserved"

        return None

    def _run_worker(self, pending: PendingCapture) -> None:
        try:
            if not pending._begin_call():
                return

            gen_start = self._generation.generation()
            platform_result: PlatformContextSnapshot | None = None
            captured_error: Exception | None = None
            try:
                with capture_progress_scope(pending._report_progress):
                    report_capture_progress("backend.capture_context")
                    platform_result = self._backend.capture_context(pending.request)
            except Exception as error:
                captured_error = error
            gen_end = self._generation.generation()

            error_code = "capture_backend_error" if captured_error is not None else None
            error_details = (
                f"{type(captured_error).__name__}: {captured_error}"
                if captured_error is not None
                else ""
            )
            completed_monotonic = self._monotonic()
            outcome = PendingCaptureOutcome(
                request=pending.request,
                platform_result=platform_result,
                gen_start=gen_start,
                gen_end=gen_end,
                completed_monotonic=completed_monotonic,
                error_code=error_code,
                error_details=error_details,
            )
            pending._complete(outcome)
        finally:
            with self._lock:
                self._workers.discard(pending)
            pending._mark_worker_exited()


__all__ = [
    "CaptureService",
    "CaptureServiceState",
    "MonotonicClock",
    "PendingCapture",
    "PendingCaptureOutcome",
    "PendingCaptureState",
]
