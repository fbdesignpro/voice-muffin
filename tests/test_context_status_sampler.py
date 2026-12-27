# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M123: the between-utterance status sampler under a deterministic clock."""

from __future__ import annotations

import threading
from dataclasses import replace

import pytest

from tests.m136_helpers import shipped_app_rules
from voice_muffin.context.capture_service import CaptureService
from voice_muffin.context.generation import EnvironmentGenerationCounter
from voice_muffin.context.model import WindowInfo, WindowRef
from voice_muffin.core.config import ContextStatusConfig
from voice_muffin.platform.base import CaptureGroup, CaptureRequest, PlatformContextSnapshot
from voice_muffin.platform.dryrun import DryRunBackend, FakeInvalidationSource
from voice_muffin.runtime.context_status import NO_CHAIN, ChainState
from voice_muffin.runtime.context_status_sampler import (
    BACKOFF_GROUPS,
    CallableSamplerHost,
    ContextStatusSampler,
)
from voice_muffin.runtime.events import ContextStatusChanged

GROUPS = frozenset(CaptureGroup)
OWN_PID = 4242
OTHER_WINDOW = WindowRef(backend="dryrun", opaque_id="other-window")


class FakeClock:
    def __init__(self, now: float = 100.0) -> None:
        self._now = now
        self._lock = threading.Lock()

    def __call__(self) -> float:
        with self._lock:
            return self._now

    def advance(self, seconds: float) -> float:
        with self._lock:
            self._now += seconds
            return self._now


class TimingBackend(DryRunBackend):
    """Dry-run backend whose captures report a configurable duration."""

    def __init__(self, source: FakeInvalidationSource) -> None:
        super().__init__(invalidation_source=source)
        self.duration_ms = 20.0
        self.capture_started = threading.Event()
        self.capture_release: threading.Event | None = None

    def capture_context(self, request: CaptureRequest) -> PlatformContextSnapshot:
        self.capture_started.set()
        if self.capture_release is not None:
            assert self.capture_release.wait(timeout=2)
        return replace(
            super().capture_context(request),
            capture_duration_ms=self.duration_ms,
        )


class Harness:
    def __init__(
        self,
        *,
        config: ContextStatusConfig | None = None,
        chain: ChainState = NO_CHAIN,
        max_capture_threads: int = 4,
    ) -> None:
        self.clock = FakeClock()
        self.source = FakeInvalidationSource()
        self.backend = TimingBackend(self.source)
        self.backend.current_foreground_process_id = OWN_PID + 1
        self.generation = EnvironmentGenerationCounter()
        self.generation.attach(self.source)
        self.service = CaptureService(
            self.backend,
            self.generation,
            max_capture_threads=max_capture_threads,
            monotonic=self.clock,
        )
        # A long settle keeps the timing assertions below meaningful whatever
        # the shipped settle_ms is.
        self.config = config or ContextStatusConfig(sampling=True, settle_ms=2000)
        self.events: list[ContextStatusChanged] = []
        self.hold_reasons: tuple[str, ...] = ()
        self.chain = chain
        self.host = CallableSamplerHost(
            self.events.append,
            chain_state=lambda: self.chain,
            holds=lambda: self.hold_reasons,
        )
        self.sampler = ContextStatusSampler(
            self.service,
            self.backend,
            self.generation,
            GROUPS,
            self.config,
            host=self.host,
            monotonic=self.clock,
            own_process_id=OWN_PID,
            app_rules=shipped_app_rules,
        )
        self.sampler.start(self.source, run_thread=False)

    def tick(self, advance: float = 0.0) -> bool:
        now = self.clock.advance(advance)
        return self.sampler.tick(now)

    def samples(self) -> list[ContextStatusChanged]:
        return [event for event in self.events if event.source == "status_sample"]

    def notices(self) -> list[ContextStatusChanged]:
        return [event for event in self.events if event.source == "generation"]

    def settle_and_sample(self) -> ContextStatusChanged:
        """Click, wait a full settle window, and return the resulting sample."""

        before = len(self.samples())
        self.source.increment("mouse_button")
        self.tick()
        self.tick(self.config.settle_ms / 1000)
        samples = self.samples()
        assert len(samples) == before + 1
        return samples[-1]


def test_first_tick_takes_a_heartbeat_sample_and_classifies_it() -> None:
    harness = Harness()

    assert harness.tick()

    (event,) = harness.samples()
    assert event.utterance_id == ""
    assert event.sampler is not None
    assert (event.sampler.trigger, event.sampler.backoff, event.sampler.capture) == (
        "heartbeat",
        "none",
        "captured",
    )
    assert event.sampler.settle_ms == harness.config.settle_ms
    assert (event.status.target, event.status.target_reason) == ("ok", "reliable")
    assert event.capture_groups_obtained == GROUPS
    assert (event.app_name, event.window_title, event.focus_role) == (
        "dryrun",
        "Dry Run Window",
        "edit",
    )
    assert [request.reason for request in harness.backend.capture_requests] == ["status"]


def test_settle_restarts_on_every_activity_and_fires_once_after_quiet() -> None:
    harness = Harness()
    harness.tick()  # initial heartbeat
    settle = harness.config.settle_ms / 1000

    def settle_samples() -> int:
        return sum(
            1
            for event in harness.samples()
            if event.sampler is not None and event.sampler.trigger == "settle"
        )

    harness.source.increment("keyboard")
    harness.tick()
    harness.tick(settle - 0.5)
    assert settle_samples() == 0
    harness.source.increment("mouse_button")  # restarts the timer
    harness.tick()
    harness.tick(settle - 0.5)
    assert settle_samples() == 0
    harness.tick(0.5)
    assert settle_samples() == 1
    harness.tick(0.25)
    assert settle_samples() == 1


def test_mouse_wheel_and_movement_counters_do_not_start_a_settle_window() -> None:
    harness = Harness()
    harness.tick()

    harness.source.increment("mouse_wheel")
    harness.source.increment("mouse_move")
    harness.tick()
    assert harness.sampler.diagnostics().scheduled is False
    harness.tick(harness.config.settle_ms / 1000)
    assert len(harness.samples()) == 1


def test_heartbeat_fires_at_the_configured_interval_when_quiet() -> None:
    harness = Harness(config=ContextStatusConfig(sampling=True, heartbeat_s=15))
    harness.tick()

    assert not harness.tick(14.9)
    assert harness.tick(0.1)
    assert not harness.tick(0.25)

    assert [event.sampler.trigger for event in harness.samples() if event.sampler] == [
        "heartbeat",
        "heartbeat",
    ]


@pytest.mark.parametrize("reason", ["pending", "show", "grid", "asleep"])
def test_hold_reasons_discard_the_scheduled_sample(reason: str) -> None:
    harness = Harness()
    harness.tick()
    harness.source.increment("foreground")
    harness.tick()
    assert harness.sampler.diagnostics().scheduled

    harness.hold_reasons = (reason,)
    assert not harness.tick()
    assert harness.sampler.diagnostics().holds == (reason,)
    assert not harness.sampler.diagnostics().scheduled
    assert not harness.tick(harness.config.settle_ms / 1000 + 1)
    assert not harness.tick(harness.config.heartbeat_s + 1)
    assert len(harness.samples()) == 1


def test_explicit_speech_pause_blocks_sampling_and_resume_alone_samples_nothing() -> None:
    harness = Harness()
    harness.tick()
    settle = harness.config.settle_ms / 1000

    harness.sampler.pause("speech")
    assert harness.sampler.diagnostics().paused == ("speech",)
    harness.source.increment("keyboard")
    harness.tick(settle + 1)
    harness.tick(1)
    assert len(harness.samples()) == 1
    harness.sampler.resume("speech")
    # Clearing the pause schedules nothing by itself (plain dictation); the
    # clock stays inside the heartbeat interval throughout.
    harness.tick()
    harness.tick(settle + 1)
    assert len(harness.samples()) == 1
    assert not harness.sampler.diagnostics().scheduled


def test_requested_refresh_samples_once_after_the_holds_clear() -> None:
    harness = Harness()
    harness.tick()
    settle = harness.config.settle_ms / 1000

    harness.hold_reasons = ("pending",)
    harness.tick()
    harness.sampler.request_refresh()
    assert harness.sampler.diagnostics().scheduled
    harness.tick(settle + 1)  # still held: nothing fires
    assert len(harness.samples()) == 1
    harness.hold_reasons = ()
    harness.tick()  # hold cleared: settle armed from here
    harness.tick(settle - 0.1)
    assert len(harness.samples()) == 1
    harness.tick(0.1)
    assert len(harness.samples()) == 2
    assert harness.samples()[-1].sampler is not None
    assert harness.samples()[-1].sampler.trigger == "settle"
    # One refresh per request.
    harness.tick(settle + 1)
    assert len(harness.samples()) == 2


def test_speech_pause_discards_a_pending_refresh_request() -> None:
    harness = Harness()
    harness.tick()

    harness.sampler.request_refresh()
    harness.sampler.pause("speech")
    harness.sampler.resume("speech")
    harness.tick()
    harness.tick(harness.config.settle_ms / 1000 + 1)

    assert len(harness.samples()) == 1


def test_pause_does_not_abandon_an_in_flight_capture() -> None:
    harness = Harness()
    harness.backend.capture_release = threading.Event()
    result: list[bool] = []

    def run_tick() -> None:
        result.append(harness.sampler.tick(harness.clock()))

    worker = threading.Thread(target=run_tick)
    worker.start()
    assert harness.backend.capture_started.wait(timeout=2)
    harness.sampler.pause("speech")
    harness.backend.capture_release.set()
    worker.join(timeout=2)

    assert result == [True]
    assert len(harness.samples()) == 1


def test_own_process_foreground_skips_the_sample_without_a_capture() -> None:
    harness = Harness()
    harness.backend.current_foreground_process_id = OWN_PID

    assert not harness.tick()

    assert harness.backend.capture_call_count == 0
    report = harness.sampler.diagnostics()
    assert (report.own_window_skips, report.holds) == (1, ("own_window",))
    # The skip counts as a completed sample for the heartbeat clock.
    assert not harness.tick(1)


def test_own_process_fallback_discards_a_completed_sample_when_pid_is_unreadable() -> None:
    harness = Harness()
    harness.backend.current_foreground_process_id = None
    windows = harness.backend.platform_context.windows
    active = windows.active_info()
    assert isinstance(active, WindowInfo)
    harness.backend.platform_context = replace(
        harness.backend.platform_context,
        windows=replace(
            windows,
            windows=tuple(
                replace(window, process_id=OWN_PID) if window.ref == active.ref else window
                for window in windows.windows
            ),
        ),
    )

    assert not harness.tick()

    assert harness.backend.capture_call_count == 1
    assert harness.samples() == []
    assert harness.sampler.diagnostics().own_window_skips == 1


def test_slow_window_backoff_reduces_groups_and_resets_on_foreground_change() -> None:
    config = ContextStatusConfig(sampling=True, slow_window_ms=300, backoff_reset_s=120)
    harness = Harness(config=config)
    harness.backend.duration_ms = 450.0

    slow = harness.settle_and_sample()
    assert slow.sampler is not None and slow.sampler.backoff == "none"
    assert harness.sampler.diagnostics().slow_window

    harness.backend.duration_ms = 20.0
    reduced = harness.settle_and_sample()
    assert reduced.sampler is not None and reduced.sampler.backoff == "slow_window"
    assert harness.backend.capture_requests[-1].groups == BACKOFF_GROUPS
    assert (reduced.status.text, reduced.status.text_reason) == (
        "unknown",
        "slow_window_backoff",
    )
    assert (reduced.status.target, reduced.status.target_reason) == ("ok", "reliable")

    # Going to another window clears the entry; coming back retries the full set.
    harness.backend.current_foreground_stamp = OTHER_WINDOW
    away = harness.settle_and_sample()
    assert away.sampler is not None and away.sampler.backoff == "none"
    assert harness.backend.capture_requests[-1].groups == GROUPS
    assert not harness.sampler.diagnostics().slow_window


def test_slow_window_backoff_resets_after_backoff_reset_s() -> None:
    config = ContextStatusConfig(
        sampling=True, slow_window_ms=300, backoff_reset_s=10, heartbeat_s=15
    )
    harness = Harness(config=config)
    harness.backend.duration_ms = 450.0
    harness.settle_and_sample()
    harness.backend.duration_ms = 20.0

    harness.tick(11)  # heartbeat after the reset window has passed

    assert harness.backend.capture_requests[-1].groups == GROUPS
    assert harness.samples()[-1].sampler is not None
    assert harness.samples()[-1].sampler.backoff == "none"


def test_timed_out_sample_reports_unknown_text_and_does_not_retry_in_the_window() -> None:
    config = ContextStatusConfig(sampling=True, capture_timeout_ms=50, heartbeat_s=15)
    harness = Harness(config=config)
    harness.backend.capture_release = threading.Event()
    settle = config.settle_ms / 1000

    harness.source.increment("keyboard")
    harness.tick()
    # The deadline is absolute on the fake clock; a blocked backend times out
    # after the real-time wait reaches it.
    harness.clock.advance(settle)
    advancer = threading.Timer(0.02, lambda: harness.clock.advance(1.0))
    advancer.start()
    assert harness.sampler.tick(harness.clock())
    advancer.join()

    (event,) = harness.samples()
    assert event.sampler is not None and event.sampler.capture == "timed_out"
    assert (event.status.target, event.status.target_reason) == (
        "no_target",
        "status_capture_timed_out",
    )
    assert (event.status.text, event.status.text_reason) == (
        "unknown",
        "status_capture_timed_out",
    )
    assert event.capture_duration_ms == 50.0
    assert harness.sampler.diagnostics().slow_window

    # No retry within the same settle window, even though nothing is live now.
    harness.backend.capture_release.set()
    assert not harness.tick(0.25)
    assert not harness.tick(settle)
    assert len(harness.samples()) == 1


def test_rejected_admission_retries_at_the_next_tick_without_restarting_settle() -> None:
    harness = Harness(max_capture_threads=4)
    blocking = threading.Event()
    harness.backend.capture_release = blocking
    busy = harness.service.begin(
        CaptureRequest("barrier", harness.clock() + 5, groups=GROUPS)
    )
    assert harness.backend.capture_started.wait(timeout=2)

    assert not harness.tick()
    report = harness.sampler.diagnostics()
    assert (report.rejections, report.scheduled) == (1, True)
    assert harness.service.live_status_count == 0

    blocking.set()
    assert busy.wait_until(harness.clock() + 5) is not None
    assert busy.wait_worker_exited(timeout=2)
    harness.backend.capture_release = None
    assert harness.tick(0.25)
    assert harness.samples()[-1].sampler is not None
    assert harness.samples()[-1].sampler.trigger == "heartbeat"


def test_generation_notice_is_emitted_once_per_window_even_while_held() -> None:
    harness = Harness()
    harness.tick()
    published = harness.samples()[-1]

    harness.hold_reasons = ("show",)
    harness.source.increment("mouse_button")
    assert harness.tick()
    assert not harness.tick(0.25)
    harness.source.increment("mouse_button")
    assert not harness.tick(0.25)

    (notice,) = harness.notices()
    assert notice.utterance_id == ""
    assert notice.status.environment_generation > published.status.environment_generation
    assert replace(notice.status, environment_generation=0) == replace(
        published.status, environment_generation=0
    )
    assert notice.sampler is None
    # A new sample resets the allowance.
    harness.hold_reasons = ()
    harness.sampler.request_refresh()
    harness.tick()  # hold cleared and refresh requested: settle armed
    harness.tick(harness.config.settle_ms / 1000)
    assert len(harness.samples()) == 2
    harness.source.increment("keyboard")
    assert harness.tick()
    assert len(harness.notices()) == 2


def test_foreground_change_publishes_not_sampled_at_once_and_only_once() -> None:
    harness = Harness()
    harness.tick()  # initial heartbeat sample
    harness.backend.current_foreground_stamp = OTHER_WINDOW

    harness.source.increment("foreground")
    assert harness.tick()

    pending = [event for event in harness.events if event.source == "foreground_change"]
    assert len(pending) == 1
    assert (pending[0].status.target, pending[0].status.target_reason) == (
        "no_target",
        "not_sampled_yet",
    )
    assert (pending[0].status.text, pending[0].status.text_reason) == (
        "unknown",
        "not_sampled_yet",
    )
    assert pending[0].active_window == OTHER_WINDOW
    assert pending[0].utterance_id == ""
    assert harness.backend.capture_call_count == 1  # no capture for the notice
    # Already TBD: a second foreground move publishes nothing new, and no
    # generation notice fires because the TBD status carries the generation.
    harness.source.increment("foreground")
    assert not harness.tick(0.25)
    assert harness.notices() == []
    # The settle sample replaces it, after which a move publishes TBD again.
    harness.tick(harness.config.settle_ms / 1000)
    assert harness.samples()[-1].active_window == harness.backend.platform_context.windows.active_window
    harness.source.increment("foreground")
    assert harness.tick()
    assert sum(event.source == "foreground_change" for event in harness.events) == 2


def test_no_notice_before_the_first_classified_status() -> None:
    harness = Harness()
    harness.hold_reasons = ("asleep",)
    harness.source.increment("keyboard")

    assert not harness.tick()
    assert harness.notices() == []


def test_continuity_axis_comes_from_the_host_chain_state() -> None:
    chain = ChainState(present=True, window_matches=True, counts_match=True, reason="chain_valid")
    harness = Harness(chain=chain)
    harness.backend.platform_context = replace(
        harness.backend.platform_context,
        surrounding_text=None,
    )

    harness.tick()

    (event,) = harness.samples()
    assert (event.status.continuity, event.status.continuity_reason) == ("live", "chain_valid")


def test_stop_joins_the_thread_within_the_deadline() -> None:
    source = FakeInvalidationSource()
    backend = TimingBackend(source)
    generation = EnvironmentGenerationCounter()
    generation.attach(source)
    service = CaptureService(backend, generation, monotonic=lambda: 0.0)
    events: list[ContextStatusChanged] = []
    sampler = ContextStatusSampler(
        service,
        backend,
        generation,
        GROUPS,
        ContextStatusConfig(sampling=True, poll_interval_ms=10),
        host=CallableSamplerHost(events.append),
        own_process_id=OWN_PID,
        app_rules=shipped_app_rules,
    )
    import time

    sampler.start(source)
    try:
        assert sampler.running
        assert backend.capture_started.wait(timeout=2)
    finally:
        assert sampler.stop(time.monotonic() + 2)
    assert not sampler.running
    with pytest.raises(RuntimeError, match="already stopped"):
        sampler.start(source)
