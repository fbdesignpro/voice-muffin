# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
from dataclasses import replace

import pytest

from voice_muffin.context.capture_service import CaptureService, PendingCaptureState
from voice_muffin.context.generation import EnvironmentGenerationCounter
from voice_muffin.context.model import ContextQuality, WindowRef
from voice_muffin.context.prefetch import ContextPrefetcher
from voice_muffin.platform.base import CaptureGroup, CaptureRequest, PlatformContextSnapshot
from voice_muffin.platform.dryrun import DryRunBackend, FakeInvalidationSource

GROUPS = frozenset(CaptureGroup)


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
    def __init__(self, source: FakeInvalidationSource) -> None:
        super().__init__(invalidation_source=source)
        self.started = threading.Event()
        self.release = threading.Event()

    def capture_context(self, request: CaptureRequest) -> PlatformContextSnapshot:
        self.started.set()
        assert self.release.wait(timeout=2)
        return super().capture_context(request)


def stack(
    *,
    backend: DryRunBackend | None = None,
    clock: FakeClock | None = None,
    max_capture_threads: int = 4,
) -> tuple[
    DryRunBackend,
    FakeInvalidationSource,
    EnvironmentGenerationCounter,
    CaptureService,
    ContextPrefetcher,
    FakeClock,
]:
    fake_clock = clock or FakeClock(1.0)
    source = backend.invalidation_source if backend is not None else FakeInvalidationSource()
    actual_backend = backend or DryRunBackend(invalidation_source=source)
    generation = EnvironmentGenerationCounter()
    generation.attach(source)
    service = CaptureService(
        actual_backend,
        generation,
        max_capture_threads=max_capture_threads,
        monotonic=fake_clock,
    )
    prefetcher = ContextPrefetcher(
        service,
        actual_backend,
        generation,
        GROUPS,
        capture_timeout_ms=400,
        max_prefetch_age_ms=1500,
        invalidation_source=source,
        monotonic=fake_clock,
    )
    return actual_backend, source, generation, service, prefetcher, fake_clock


def test_valid_completed_candidate_is_reused_once() -> None:
    backend, _, _, _, prefetcher, clock = stack()

    pending = prefetcher.maybe_start()
    assert pending is not None
    assert pending.wait_worker_exited(timeout=1)
    candidate = prefetcher.take_for_barrier(clock())

    assert candidate is not None
    assert candidate.platform_result is not None
    assert backend.capture_call_count == 1
    assert not prefetcher.has_candidate
    assert prefetcher.take_for_barrier(clock()) is None


def test_partial_rich_candidate_with_reliable_window_is_reused() -> None:
    base = DryRunBackend()
    platform = replace(
        base.platform_context,
        focus=None,
        selection=None,
        surrounding_text=None,
        obtained_groups=frozenset({CaptureGroup.WINDOWS}),
        quality=ContextQuality(unavailable_fields=("focus", "selection", "text")),
    )
    backend = DryRunBackend(platform_context=platform)
    _, _, _, _, prefetcher, clock = stack(backend=backend)

    pending = prefetcher.maybe_start()
    assert pending is not None and pending.wait_worker_exited(timeout=1)
    candidate = prefetcher.take_for_barrier(clock())

    assert candidate is not None
    assert candidate.platform_result is not None
    assert candidate.platform_result.obtained_groups == frozenset({CaptureGroup.WINDOWS})
    assert backend.capture_call_count == 1


@pytest.mark.parametrize("invalidated_by", ["generation", "source", "foreground", "ttl"])
def test_invalid_completed_candidate_is_rejected(invalidated_by: str) -> None:
    backend, source, _, _, prefetcher, clock = stack()
    pending = prefetcher.maybe_start()
    assert pending is not None and pending.wait_worker_exited(timeout=1)

    if invalidated_by == "generation":
        source.increment("foreground")
    elif invalidated_by == "source":
        source.stop()
    elif invalidated_by == "foreground":
        backend.current_foreground_stamp = WindowRef("dryrun", "different")
    else:
        clock.set(2.5001)

    assert prefetcher.take_for_barrier(clock()) is None
    assert not prefetcher.has_candidate


def test_candidate_age_at_exact_ttl_boundary_is_reusable() -> None:
    backend, _, _, _, prefetcher, clock = stack()
    pending = prefetcher.maybe_start()
    assert pending is not None and pending.wait_worker_exited(timeout=1)
    clock.set(2.5)

    assert prefetcher.take_for_barrier(clock()) is not None
    assert backend.capture_call_count == 1


def test_repeated_hangovers_keep_one_candidate_and_aborted_hangover_does_not_discard_it() -> None:
    backend, _, _, _, prefetcher, clock = stack()

    first = prefetcher.maybe_start()
    second = prefetcher.maybe_start()

    assert first is not None
    assert second is first
    assert first.wait_worker_exited(timeout=1)
    # Speech can resume here; there is deliberately no prefetcher cancellation.
    assert prefetcher.take_for_barrier(clock()) is not None
    assert backend.capture_call_count == 1


def test_inflight_barrier_abandons_slot_but_worker_still_blocks_speculation() -> None:
    source = FakeInvalidationSource()
    backend = BlockingBackend(source)
    _, _, _, service, prefetcher, clock = stack(backend=backend, max_capture_threads=2)

    first = prefetcher.maybe_start()
    assert first is not None
    assert backend.started.wait(timeout=1)
    assert prefetcher.take_for_barrier(clock()) is None
    assert first.state is PendingCaptureState.ABANDONED
    assert not prefetcher.has_candidate
    assert service.live_worker_count == 1

    assert prefetcher.maybe_start() is None
    assert not prefetcher.has_candidate

    barrier = service.begin(
        CaptureRequest("barrier", 2.0, groups=GROUPS),
    )
    assert barrier.state is not PendingCaptureState.REJECTED
    assert service.live_worker_count == 2

    backend.release.set()
    assert first.wait_worker_exited(timeout=1)
    assert barrier.wait_until(2.0) is not None
    assert barrier.wait_worker_exited(timeout=1)

    later = prefetcher.maybe_start()
    assert later is not None
    assert later.wait_worker_exited(timeout=1)


def test_prefetch_declined_with_only_reserved_slot_free_but_barrier_is_admitted() -> None:
    source = FakeInvalidationSource()
    backend = BlockingBackend(source)
    _, _, _, service, prefetcher, _ = stack(backend=backend, max_capture_threads=3)
    diagnostic_request = CaptureRequest("diagnostic", 10.0, groups=GROUPS)

    first = service.begin(diagnostic_request)
    second = service.begin(diagnostic_request)
    assert backend.started.wait(timeout=1)
    assert service.live_worker_count == 2

    assert prefetcher.maybe_start() is None
    barrier = service.begin(CaptureRequest("barrier", 10.0, groups=GROUPS))
    assert barrier.state is not PendingCaptureState.REJECTED
    assert service.live_worker_count == 3

    backend.release.set()
    assert all(item.wait_worker_exited(timeout=1) for item in (first, second, barrier))


def test_prefetch_behaviour_is_unchanged_with_a_status_worker_present() -> None:
    source = FakeInvalidationSource()
    backend = BlockingBackend(source)
    _, _, _, service, prefetcher, clock = stack(backend=backend, max_capture_threads=4)

    status = service.begin(CaptureRequest("status", 10.0, groups=GROUPS))
    assert backend.started.wait(timeout=1)
    assert service.live_status_count == 1

    # Speculation still needs two free slots and no live speculative worker;
    # a live status worker only occupies one ordinary slot.
    pending = prefetcher.maybe_start()
    assert pending is not None
    assert pending.state is not PendingCaptureState.REJECTED
    assert service.live_worker_count == 2

    backend.release.set()
    assert status.wait_until(10.0) is not None
    # The barrier abandons a candidate that is still in flight, so the
    # speculative worker must finish before its result can be reused.
    assert all(item.wait_worker_exited(timeout=1) for item in (status, pending))
    assert prefetcher.take_for_barrier(clock()) is not None


def test_disable_is_permanent_and_nonblocking() -> None:
    source = FakeInvalidationSource()
    backend = BlockingBackend(source)
    _, _, _, service, prefetcher, _ = stack(backend=backend)
    pending = prefetcher.maybe_start()
    assert pending is not None and backend.started.wait(timeout=1)

    prefetcher.disable()
    prefetcher.disable()

    assert not prefetcher.enabled
    assert not prefetcher.has_candidate
    assert pending.state is PendingCaptureState.ABANDONED
    assert service.live_worker_count == 1
    assert prefetcher.maybe_start() is None
    assert not prefetcher.enable(source)

    backend.release.set()
    assert pending.wait_worker_exited(timeout=1)


class OrderedInvalidationSource(FakeInvalidationSource):
    def __init__(self, events: list[str]) -> None:
        super().__init__()
        self.events = events

    def is_running(self) -> bool:
        self.events.append("health")
        return super().is_running()

    def generation(self) -> int:
        self.events.append("generation")
        return super().generation()


class MutatingForegroundBackend(DryRunBackend):
    def __init__(
        self,
        source: OrderedInvalidationSource,
        events: list[str],
        mutation: str,
    ) -> None:
        super().__init__(invalidation_source=source)
        self.events = events
        self.mutation = mutation

    def read_foreground_stamp(self) -> WindowRef | None:
        self.events.append("foreground")
        if self.mutation == "increment":
            self.invalidation_source.increment("foreground")
        else:
            self.invalidation_source.stop()
        return super().read_foreground_stamp()


@pytest.mark.parametrize("mutation", ["increment", "stop"])
def test_foreground_comparison_precedes_final_source_health_and_generation_samples(
    mutation: str,
) -> None:
    events: list[str] = []
    source = OrderedInvalidationSource(events)
    backend = MutatingForegroundBackend(source, events, mutation)
    _, _, _, _, prefetcher, clock = stack(backend=backend)
    pending = prefetcher.maybe_start()
    assert pending is not None and pending.wait_worker_exited(timeout=1)
    events.clear()

    assert prefetcher.take_for_barrier(clock()) is None

    assert events[0] == "foreground"
    assert "health" in events[1:]
    if mutation == "increment":
        assert "generation" in events[1:]
