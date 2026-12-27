# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import subprocess
import sys
import threading
from typing import Any

import pytest

from voice_muffin.context.capture_progress import report_capture_progress
from voice_muffin.context.capture_service import (
    CaptureService,
    PendingCapture,
    PendingCaptureState,
)
from voice_muffin.context.generation import EnvironmentGenerationCounter
from voice_muffin.platform.base import (
    CaptureGroup,
    CaptureReason,
    CaptureRequest,
    PlatformContextSnapshot,
)
from voice_muffin.platform.dryrun import DryRunBackend


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self._now = now
        self._lock = threading.Lock()

    def __call__(self) -> float:
        with self._lock:
            return self._now

    def set(self, now: float) -> None:
        with self._lock:
            self._now = now


class BlockingBackend(DryRunBackend):
    def __init__(self) -> None:
        super().__init__()
        self.release = threading.Event()
        self._condition = threading.Condition()
        self._started_calls = 0

    def capture_context(self, request: CaptureRequest) -> PlatformContextSnapshot:
        with self._condition:
            self._started_calls += 1
            self._condition.notify_all()
        assert self.release.wait(timeout=2)
        return super().capture_context(request)

    def wait_for_calls(self, count: int) -> bool:
        with self._condition:
            return self._condition.wait_for(lambda: self._started_calls >= count, timeout=1)


class CompletionClockBackend(DryRunBackend):
    def __init__(self, clock: FakeClock, completed_at: float) -> None:
        super().__init__()
        self.clock = clock
        self.completed_at = completed_at

    def capture_context(self, request: CaptureRequest) -> PlatformContextSnapshot:
        result = super().capture_context(request)
        self.clock.set(self.completed_at)
        return result


def request(
    reason: CaptureReason = "barrier",
    *,
    deadline: float = 10.0,
    attempt: int = 1,
) -> CaptureRequest:
    return CaptureRequest(
        reason=reason,
        deadline_monotonic=deadline,
        groups=frozenset({CaptureGroup.WINDOWS}),
        attempt=attempt,
    )


@pytest.mark.parametrize(
    ("completed_at", "accepted"),
    [(9.5, True), (10.0, True), (10.0001, False)],
)
def test_completion_deadline_boundary_is_exact(completed_at: float, accepted: bool) -> None:
    clock = FakeClock(9.0)
    backend = CompletionClockBackend(clock, completed_at)
    service = CaptureService(backend, EnvironmentGenerationCounter(), monotonic=clock)

    pending = service.begin(request(deadline=10.0))
    assert pending.wait_worker_exited(timeout=1)
    outcome = pending.wait_until(10.0)

    if accepted:
        assert outcome is not None
        assert outcome.completed_monotonic == completed_at
        assert outcome.gen_start == outcome.gen_end == 0
        assert pending.state is PendingCaptureState.COMPLETED
        assert pending.take() is None
        assert not pending.abandon()
    else:
        assert outcome is None
        assert pending.state is PendingCaptureState.ABANDONED
        assert pending.failure_code == "capture_timeout"
        assert pending.completed_monotonic == completed_at


def test_backend_exception_becomes_a_completed_failed_outcome() -> None:
    class RaisingBackend(DryRunBackend):
        def capture_context(self, request: CaptureRequest) -> PlatformContextSnapshot:
            del request
            raise RuntimeError("provider failed")

    clock = FakeClock(1.0)
    service = CaptureService(RaisingBackend(), EnvironmentGenerationCounter(), monotonic=clock)

    pending = service.begin(request(deadline=2.0))
    outcome = pending.wait_until(2.0)

    assert outcome is not None
    assert outcome.platform_result is None
    assert outcome.error_code == "capture_backend_error"
    assert "provider failed" in outcome.error_details
    assert pending.wait_worker_exited(timeout=1)


def test_timeout_retains_the_blocked_worker_stage() -> None:
    class ProgressBlockingBackend(BlockingBackend):
        def capture_context(
            self,
            request: CaptureRequest,
        ) -> PlatformContextSnapshot:
            report_capture_progress("uia.provider.focus.value_preview")
            return super().capture_context(request)

    backend = ProgressBlockingBackend()
    clock = FakeClock(1.0)
    service = CaptureService(
        backend,
        EnvironmentGenerationCounter(),
        monotonic=clock,
    )
    pending = service.begin(request(deadline=2.0))
    assert backend.wait_for_calls(1)

    clock.set(2.0)
    try:
        assert pending.wait_until(2.0) is None
        assert pending.failure_code == "capture_timeout"
        assert "reason=barrier" in pending.failure_details
        assert "attempt=1" in pending.failure_details
        assert "worker_state=calling" in pending.failure_details
        assert (
            "last_stage=uia.provider.focus.value_preview"
            in pending.failure_details
        )
        assert "stage_ms=1000.0" in pending.failure_details
        assert "elapsed_ms=1000.0" in pending.failure_details
        service_details = service.failure_details_for(pending)
        assert "live_workers=1/4" in service_details
        assert "abandoned_live_workers=1" in service_details
        assert "calling_live_workers=0" in service_details
        assert "speculative_live_workers=0" in service_details
    finally:
        backend.release.set()
        assert pending.wait_worker_exited(timeout=1)


def test_abandoned_worker_keeps_its_slot_and_reserved_barrier_slot_remains_available() -> None:
    backend = BlockingBackend()
    clock = FakeClock(1.0)
    service = CaptureService(
        backend,
        EnvironmentGenerationCounter(),
        max_capture_threads=2,
        monotonic=clock,
    )

    speculative = service.begin(request("speculative", deadline=5.0))
    assert backend.wait_for_calls(1)
    assert speculative.abandon()
    assert service.live_worker_count == 1

    repeated = service.begin(request("speculative", deadline=5.0))
    assert repeated.state is PendingCaptureState.REJECTED
    assert repeated.failure_code == "speculative_slot_reserved"

    barrier = service.begin(request(deadline=5.0))
    assert backend.wait_for_calls(2)
    assert service.live_worker_count == 2

    exhausted = service.begin(request(deadline=5.0))
    assert exhausted.state is PendingCaptureState.REJECTED
    assert exhausted.failure_code == "capture_threads_exhausted"

    backend.release.set()
    assert speculative.wait_worker_exited(timeout=1)
    assert barrier.wait_until(5.0) is not None
    assert barrier.wait_worker_exited(timeout=1)
    assert service.live_worker_count == 0


def test_speculation_requires_two_free_slots() -> None:
    backend = BlockingBackend()
    service = CaptureService(
        backend,
        EnvironmentGenerationCounter(),
        max_capture_threads=1,
        monotonic=FakeClock(),
    )

    pending = service.begin(request("speculative"))

    assert pending.state is PendingCaptureState.REJECTED
    assert pending.failure_code == "speculative_slot_reserved"
    assert backend.capture_call_count == 0


def test_status_sample_is_refused_while_any_worker_is_live() -> None:
    backend = BlockingBackend()
    service = CaptureService(
        backend,
        EnvironmentGenerationCounter(),
        max_capture_threads=4,
        monotonic=FakeClock(1.0),
    )

    speculative = service.begin(request("speculative", deadline=5.0))
    assert backend.wait_for_calls(1)
    refused = service.begin(request("status", deadline=5.0))

    assert refused.state is PendingCaptureState.REJECTED
    assert refused.failure_code == "status_slot_reserved"
    assert service.live_status_count == 0

    backend.release.set()
    assert speculative.wait_until(5.0) is not None
    assert speculative.wait_worker_exited(timeout=1)

    backend.release.clear()
    status = service.begin(request("status", deadline=5.0))
    assert status.state is not PendingCaptureState.REJECTED
    assert backend.wait_for_calls(2)
    assert service.live_status_count == 1
    # A live status worker counts for every existing rule: a fresh barrier is
    # still admitted (below the cap), a second speculative slot is not.
    barrier = service.begin(request("barrier", deadline=5.0))
    assert barrier.state is not PendingCaptureState.REJECTED
    assert "status_live_workers=1" in service.failure_details_for(refused)

    backend.release.set()
    assert status.wait_until(5.0) is not None
    assert barrier.wait_until(5.0) is not None
    assert all(item.wait_worker_exited(timeout=1) for item in (status, barrier))


def test_status_worker_is_counted_by_the_speculative_rule() -> None:
    backend = BlockingBackend()
    service = CaptureService(
        backend,
        EnvironmentGenerationCounter(),
        max_capture_threads=2,
        monotonic=FakeClock(1.0),
    )

    status = service.begin(request("status", deadline=5.0))
    assert backend.wait_for_calls(1)
    speculative = service.begin(request("speculative", deadline=5.0))

    assert speculative.state is PendingCaptureState.REJECTED
    assert speculative.failure_code == "speculative_slot_reserved"

    backend.release.set()
    assert status.wait_until(5.0) is not None
    assert status.wait_worker_exited(timeout=1)


def test_close_abandons_and_signals_a_waiter_without_joining_worker() -> None:
    backend = BlockingBackend()
    clock = FakeClock(1.0)
    service = CaptureService(backend, EnvironmentGenerationCounter(), monotonic=clock)
    pending = service.begin(request(deadline=100.0))
    assert backend.wait_for_calls(1)
    returned: list[object] = []

    waiter = threading.Thread(target=lambda: returned.append(pending.wait_until(100.0)))
    waiter.start()
    service.close()
    waiter.join(timeout=1)

    assert not waiter.is_alive()
    assert returned == [None]
    assert pending.state is PendingCaptureState.ABANDONED
    assert service.live_worker_count == 1

    rejected = service.begin(request(deadline=100.0))
    assert rejected.state is PendingCaptureState.REJECTED
    assert rejected.failure_code == "capture_service_closed"
    assert rejected.worker_exited

    backend.release.set()
    assert pending.wait_worker_exited(timeout=1)
    assert service.live_worker_count == 0


def test_thread_start_failure_rolls_back_admission() -> None:
    class FailingThread:
        def start(self) -> None:
            raise RuntimeError("cannot start")

    def thread_factory(**kwargs: Any) -> FailingThread:
        del kwargs
        return FailingThread()

    service = CaptureService(
        DryRunBackend(),
        EnvironmentGenerationCounter(),
        thread_factory=thread_factory,  # type: ignore[arg-type]
    )

    pending = service.begin(request())

    assert pending.state is PendingCaptureState.REJECTED
    assert pending.failure_code == "capture_thread_start_failed"
    assert pending.worker_exited
    assert service.live_worker_count == 0


def test_close_between_registration_and_thread_start_prevents_backend_call() -> None:
    factory_entered = threading.Event()
    release_factory = threading.Event()
    backend = DryRunBackend()

    def delayed_factory(**kwargs: Any) -> threading.Thread:
        factory_entered.set()
        assert release_factory.wait(timeout=2)
        return threading.Thread(**kwargs)

    service = CaptureService(
        backend,
        EnvironmentGenerationCounter(),
        thread_factory=delayed_factory,
    )
    returned: list[PendingCapture] = []
    begin_thread = threading.Thread(target=lambda: returned.append(service.begin(request())))
    begin_thread.start()
    assert factory_entered.wait(timeout=1)

    service.close()
    assert service.live_worker_count == 1
    release_factory.set()
    begin_thread.join(timeout=1)

    assert len(returned) == 1
    pending = returned[0]
    assert pending.wait_worker_exited(timeout=1)
    assert pending.state is PendingCaptureState.ABANDONED
    assert backend.capture_call_count == 0
    assert service.live_worker_count == 0


def test_completed_take_racing_abandon_has_exactly_one_winner() -> None:
    clock = FakeClock(1.0)
    service = CaptureService(DryRunBackend(), EnvironmentGenerationCounter(), monotonic=clock)
    pending = service.begin(request(deadline=2.0))
    assert pending.wait_worker_exited(timeout=1)
    barrier = threading.Barrier(3)
    taken: list[object] = []
    abandoned: list[bool] = []

    def take() -> None:
        barrier.wait()
        taken.append(pending.take())

    def abandon() -> None:
        barrier.wait()
        abandoned.append(pending.abandon())

    threads = [threading.Thread(target=take), threading.Thread(target=abandon)]
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        thread.join(timeout=1)

    assert (taken[0] is not None) is (not abandoned[0])
    assert pending.take() is None


def test_begin_cap_admission_is_atomic_under_concurrency() -> None:
    backend = BlockingBackend()
    service = CaptureService(
        backend,
        EnvironmentGenerationCounter(),
        max_capture_threads=3,
        monotonic=FakeClock(),
    )
    start = threading.Barrier(9)
    returned: list[PendingCapture] = []
    returned_lock = threading.Lock()

    def begin() -> None:
        start.wait()
        pending = service.begin(request())
        with returned_lock:
            returned.append(pending)

    threads = [threading.Thread(target=begin) for _ in range(8)]
    for thread in threads:
        thread.start()
    start.wait()
    assert backend.wait_for_calls(3)
    for thread in threads:
        thread.join(timeout=1)

    admitted = [item for item in returned if item.state is not PendingCaptureState.REJECTED]
    rejected = [item for item in returned if item.state is PendingCaptureState.REJECTED]
    assert len(admitted) == 3
    assert len(rejected) == 5
    assert service.live_worker_count == 3

    backend.release.set()
    assert all(item.wait_worker_exited(timeout=1) for item in admitted)


def test_daemon_capture_worker_does_not_keep_child_process_alive() -> None:
    script = """
import threading

from voice_muffin.context.capture_service import CaptureService
from voice_muffin.context.generation import EnvironmentGenerationCounter
from voice_muffin.platform.base import CaptureGroup, CaptureRequest
from voice_muffin.platform.dryrun import DryRunBackend

started = threading.Event()

class StuckBackend(DryRunBackend):
    def capture_context(self, request):
        started.set()
        threading.Event().wait()

service = CaptureService(StuckBackend(), EnvironmentGenerationCounter())
service.begin(CaptureRequest("barrier", 100.0, frozenset({CaptureGroup.WINDOWS})))
assert started.wait(timeout=1)
"""

    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        timeout=5,
    )

    assert completed.returncode == 0, completed.stderr
