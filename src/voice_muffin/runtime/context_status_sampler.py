# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M123 between-utterance context status sampler.

One daemon thread polls the invalidation source, waits for user activity to
settle, and takes an advisory ``status`` capture that is classified and
published as ``ContextStatusChanged(source="status_sample")``. A sample is
never attached to an utterance, never substitutes for the endpoint capture,
and never becomes a prefetch candidate. All state transitions live in
:meth:`ContextStatusSampler.tick` so tests drive it with a fake clock.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import Protocol

from voice_muffin.context.app_rules import AppRuleSource, adjudicate_snapshot
from voice_muffin.context.capture_service import (
    CaptureService,
    MonotonicClock,
    PendingCaptureState,
    ThreadFactory,
)
from voice_muffin.context.generation import EnvironmentGenerationCounter
from voice_muffin.context.model import WindowRef
from voice_muffin.core.config import ContextStatusConfig
from voice_muffin.platform.base import (
    CaptureGroup,
    CaptureRequest,
    InvalidationSource,
    PlatformBackend,
    PlatformContextSnapshot,
)
from voice_muffin.runtime.context_status import (
    NO_CHAIN,
    STATUS_CAPTURE_TIMED_OUT,
    TEXT_GROUP_NOT_OBTAINED,
    TEXT_SLOW_WINDOW_BACKOFF,
    ChainState,
    classify_context_status,
    context_status_labels,
    is_not_sampled,
    not_sampled_status,
    unavailable_status,
)
from voice_muffin.runtime.events import (
    ContextStatusChanged,
    SamplerBackoff,
    SamplerDiagnostics,
    SamplerTrigger,
)

# Only these native counters restart the settle timer; mouse movement is not
# hooked by design and the wheel never changes the target (plan decision 9).
ACTIVITY_COUNTERS: tuple[str, ...] = ("foreground", "keyboard", "mouse_button")
BACKOFF_GROUPS: frozenset[CaptureGroup] = frozenset(
    {CaptureGroup.WINDOWS, CaptureGroup.FOCUS}
)
HOLD_OWN_WINDOW = "own_window"
HOLD_SPEECH = "speech"


class SamplerHost(Protocol):
    """What the sampler needs from its owner (the session or a devtool)."""

    def chain_state(self) -> ChainState: ...

    def last_status_event(self) -> ContextStatusChanged | None: ...

    def publish(self, event: ContextStatusChanged) -> None: ...

    def holds(self) -> tuple[str, ...]:
        """Active hold reasons read from live state (pending, show, grid, asleep)."""


@dataclass(frozen=True)
class SamplerReport:
    """Point-in-time diagnostics for tests and ``show_context --sample``."""

    running: bool
    paused: tuple[str, ...]
    holds: tuple[str, ...]
    scheduled: bool
    slow_window: bool
    samples: int
    timeouts: int
    rejections: int
    own_window_skips: int
    notices: int
    errors: tuple[str, ...]


class ContextStatusSampler:
    """Settle/heartbeat state machine over one advisory capture at a time."""

    def __init__(
        self,
        capture_service: CaptureService,
        backend: PlatformBackend,
        generation: EnvironmentGenerationCounter,
        groups: Iterable[CaptureGroup],
        config: ContextStatusConfig,
        *,
        host: SamplerHost,
        app_rules: AppRuleSource,
        allow_unknown_editability: bool = True,
        monotonic: MonotonicClock = time.monotonic,
        thread_factory: ThreadFactory = threading.Thread,
        own_process_id: int | None = None,
    ) -> None:
        self._capture_service = capture_service
        self._backend = backend
        self._generation = generation
        self._groups = frozenset(groups)
        self._config = config
        self._host = host
        self._app_rules = app_rules
        self._allow_unknown_editability = allow_unknown_editability
        self._monotonic = monotonic
        self._thread_factory = thread_factory
        self._own_process_id = os.getpid() if own_process_id is None else own_process_id

        self._lock = threading.Condition()
        self._source: InvalidationSource | None = None
        self._thread: threading.Thread | None = None
        self._running = False
        self._stopped = False
        self._paused: set[str] = set()
        self._last_holds: tuple[str, ...] = ()
        # Set by the session after an utterance with non-text effects; the
        # settle timer is armed once every hold has cleared.
        self._refresh_requested = False
        self._last_counts: dict[str, int] | None = None
        self._settle_deadline: float | None = None
        self._pending_trigger: SamplerTrigger | None = None
        self._last_sample_monotonic: float | None = None
        self._timed_out_in_window = False
        self._notice_sent = False
        self._slow_window: WindowRef | None = None
        self._slow_since = 0.0
        self._samples = 0
        self._timeouts = 0
        self._rejections = 0
        self._own_window_skips = 0
        self._notices = 0
        self._errors: list[str] = []

    @property
    def running(self) -> bool:
        with self._lock:
            return self._running and not self._stopped

    def start(self, source: InvalidationSource, *, run_thread: bool = True) -> None:
        """Attach the invalidation source and start the poll thread."""

        with self._lock:
            if self._stopped:
                raise RuntimeError("context status sampler was already stopped")
            if self._running:
                raise RuntimeError("context status sampler is already running")
            self._source = source
            self._running = True
            self._last_counts = self._activity_counts()
        if not run_thread:
            return
        thread = self._thread_factory(
            target=self._run,
            name="voice-muffin-context-status-sampler",
            daemon=True,
        )
        thread.start()
        with self._lock:
            self._thread = thread

    def stop(self, deadline_monotonic: float | None = None) -> bool:
        """Stop the loop and join the thread; False when the join timed out."""

        with self._lock:
            self._stopped = True
            self._running = False
            self._settle_deadline = None
            self._pending_trigger = None
            thread = self._thread
            self._lock.notify_all()
        if thread is None or thread is threading.current_thread():
            return True
        timeout = (
            None
            if deadline_monotonic is None
            else max(0.0, deadline_monotonic - self._monotonic())
        )
        thread.join(timeout=timeout)
        return not thread.is_alive()

    def pause(self, reason: str) -> None:
        """Pause and discard any scheduled sample; an in-flight capture is kept."""

        with self._lock:
            self._paused.add(reason)
            self._settle_deadline = None
            self._pending_trigger = None
            # A new utterance decides again whether a refresh is wanted.
            self._refresh_requested = False

    def request_refresh(self) -> None:
        """Sample once after the current holds clear (non-text effects happened)."""

        with self._lock:
            self._refresh_requested = True

    def resume(self, reason: str) -> None:
        with self._lock:
            self._paused.discard(reason)

    def diagnostics(self) -> SamplerReport:
        with self._lock:
            return SamplerReport(
                running=self._running and not self._stopped,
                paused=tuple(sorted(self._paused)),
                holds=self._last_holds,
                scheduled=(
                    self._settle_deadline is not None
                    or self._pending_trigger is not None
                    or self._refresh_requested
                ),
                slow_window=self._slow_window is not None,
                samples=self._samples,
                timeouts=self._timeouts,
                rejections=self._rejections,
                own_window_skips=self._own_window_skips,
                notices=self._notices,
                errors=tuple(self._errors),
            )

    def tick(self, now: float | None = None) -> bool:
        """Run one poll step; True when a sample or notice was published."""

        if now is None:
            now = self._monotonic()
        trigger: SamplerTrigger | None = None
        with self._lock:
            if not self._running or self._stopped:
                return False
            counts = self._activity_counts()
            previous_counts = self._last_counts
            activity = previous_counts is not None and counts != previous_counts
            foreground_changed = previous_counts is not None and counts.get(
                "foreground"
            ) != previous_counts.get("foreground")
            self._last_counts = counts
            holds = self._host_holds()
            if self._paused:
                holds = (*holds, *sorted(self._paused))
            self._last_holds = holds
            held = bool(holds)
            if activity:
                self._arm_settle_locked(now)
            if held:
                # A pause or hold discards the scheduled sample. Clearing a
                # hold does not by itself schedule one: plain dictation would
                # otherwise re-sample after every utterance (user choice
                # 2026-09-16); the session requests a refresh only after
                # non-text effects.
                self._settle_deadline = None
                self._pending_trigger = None
            else:
                if self._refresh_requested:
                    self._refresh_requested = False
                    self._arm_settle_locked(now)
                trigger = self._due_trigger_locked(now)
        published = False
        if foreground_changed:
            # Say "not sampled yet" at once; the settle sample fills it in.
            published = self._publish_not_sampled(now)
        published = self._maybe_notice() or published
        if held or trigger is None:
            return published
        return self._take_sample(now, trigger) or published

    # -- internals ---------------------------------------------------------

    def _run(self) -> None:
        interval = self._config.poll_interval_ms / 1000
        while True:
            with self._lock:
                if self._stopped:
                    return
                self._lock.wait(timeout=interval)
                if self._stopped:
                    return
            try:
                self.tick()
            except Exception as exc:
                # The loop must survive any host or backend failure.
                with self._lock:
                    self._errors.append(f"{type(exc).__name__}: {exc}")

    def _activity_counts(self) -> dict[str, int]:
        source = self._source
        if source is None:
            return {}
        try:
            if not source.is_running():
                return self._last_counts or {}
            counts = source.counts()
        except Exception:
            return self._last_counts or {}
        return {name: int(counts.get(name, 0)) for name in ACTIVITY_COUNTERS}

    def _host_holds(self) -> tuple[str, ...]:
        try:
            return tuple(self._host.holds())
        except Exception as exc:
            self._errors.append(f"holds: {type(exc).__name__}: {exc}")
            return ()

    def _arm_settle_locked(self, now: float) -> None:
        self._settle_deadline = now + self._config.settle_ms / 1000
        self._pending_trigger = None
        # A new settle window allows one retry after an earlier timeout.
        self._timed_out_in_window = False

    def _due_trigger_locked(self, now: float) -> SamplerTrigger | None:
        if self._pending_trigger is not None:
            return self._pending_trigger
        if self._settle_deadline is not None:
            if now < self._settle_deadline:
                return None
            if self._timed_out_in_window:
                # Decision 11: no retry within the same settle window.
                self._settle_deadline = None
                return None
            return "settle"
        last = self._last_sample_monotonic
        if last is None or now - last >= self._config.heartbeat_s:
            return "heartbeat"
        return None

    def _maybe_notice(self) -> bool:
        """Publish one generation notice per settle window while evidence is stale."""

        with self._lock:
            if self._notice_sent:
                return False
        last = self._host.last_status_event()
        # A "not sampled yet" status has nothing to mark stale.
        if last is None or is_not_sampled(last.status):
            return False
        try:
            current = self._generation.generation()
        except Exception:
            return False
        if current <= last.environment_generation:
            return False
        notice = replace(
            last,
            utterance_id="",
            source="generation",
            status=replace(last.status, environment_generation=current),
            sampler=None,
        )
        with self._lock:
            self._notice_sent = True
            self._notices += 1
        self._host.publish(notice)
        return True

    def _publish_not_sampled(self, now: float) -> bool:
        """Replace the last status when the foreground moved, unless already TBD."""

        last = self._host.last_status_event()
        if last is None or is_not_sampled(last.status):
            return False
        try:
            stamp = self._backend.read_foreground_stamp()
        except Exception:
            stamp = None
        event = ContextStatusChanged(
            utterance_id="",
            source="foreground_change",
            status=not_sampled_status(
                chain=self._host.chain_state(),
                environment_generation=self._generation.generation(),
            ),
            captured_monotonic=now,
            active_window=stamp,
        )
        self._publish(event)
        return True

    def _foreground_is_own_window(self) -> bool | None:
        """None when the backend cannot report the foreground process id."""

        reader = getattr(self._backend, "read_foreground_process_id", None)
        if not callable(reader):
            return None
        try:
            pid = reader()
        except Exception:
            return None
        if pid is None:
            return None
        return int(pid) == self._own_process_id

    def _backoff_for(self, now: float, stamp: WindowRef | None) -> bool:
        """Keep the single slow-window entry only while the foreground stays on it."""

        slow = self._slow_window
        if slow is None:
            return False
        if now - self._slow_since > self._config.backoff_reset_s:
            self._slow_window = None
            return False
        if stamp is None:
            return False
        try:
            matches = self._backend.compare_window_refs(slow, stamp).matches
        except Exception:
            matches = False
        if not matches:
            # The foreground went away; coming back retries the full group set.
            self._slow_window = None
            return False
        return True

    def _take_sample(self, now: float, trigger: SamplerTrigger) -> bool:
        with self._lock:
            self._settle_deadline = None
            self._pending_trigger = None
        own = self._foreground_is_own_window()
        if own is True:
            with self._lock:
                self._own_window_skips += 1
                self._last_holds = (HOLD_OWN_WINDOW,)
                self._last_sample_monotonic = now
            return False

        try:
            stamp = self._backend.read_foreground_stamp()
        except Exception:
            stamp = None
        with self._lock:
            backoff = self._backoff_for(now, stamp)
        groups = BACKOFF_GROUPS & self._groups if backoff else self._groups
        backoff_kind: SamplerBackoff = "slow_window" if backoff else "none"
        deadline = now + self._config.capture_timeout_ms / 1000
        pending = self._capture_service.begin(
            CaptureRequest(reason="status", deadline_monotonic=deadline, groups=groups)
        )
        if pending.state is PendingCaptureState.REJECTED:
            with self._lock:
                self._rejections += 1
                if pending.failure_code == "status_slot_reserved":
                    # Another capture is live: retry at the next tick without
                    # restarting the settle timer (decision 7 starvation).
                    self._pending_trigger = trigger
                else:
                    self._errors.append(f"admission: {pending.failure_code}")
                    self._last_sample_monotonic = now
            return False

        outcome = pending.wait_until(deadline)
        completed = self._monotonic()
        diagnostics = SamplerDiagnostics(
            trigger=trigger,
            settle_ms=self._config.settle_ms,
            backoff=backoff_kind,
        )
        chain = self._host.chain_state()
        with self._lock:
            self._last_sample_monotonic = completed
            self._samples += 1

        if outcome is None or outcome.platform_result is None:
            failure = pending.failure_code or "capture_backend_error"
            if failure != "capture_timeout":
                with self._lock:
                    self._errors.append(f"sample: {failure}")
                return False
            with self._lock:
                self._timeouts += 1
                self._timed_out_in_window = True
                if stamp is not None:
                    self._slow_window = stamp
                    self._slow_since = now
            status = unavailable_status(
                STATUS_CAPTURE_TIMED_OUT,
                chain=chain,
                environment_generation=self._generation.generation(),
            )
            event = ContextStatusChanged(
                utterance_id="",
                source="status_sample",
                status=status,
                captured_monotonic=completed,
                capture_duration_ms=float(self._config.capture_timeout_ms),
                sampler=replace(diagnostics, capture="timed_out"),
                active_window=stamp,
            )
            self._publish(event)
            return True

        platform = outcome.platform_result
        duration = platform.capture_duration_ms or max(0.0, (completed - now) * 1000)
        with self._lock:
            if duration > self._config.slow_window_ms:
                slow_ref = platform.windows.active_window or stamp
                if slow_ref is not None:
                    self._slow_window = slow_ref
                    self._slow_since = now
        if own is None and _active_process_id(platform) == self._own_process_id:
            # Fallback when the backend has no cheap foreground pid read.
            with self._lock:
                self._own_window_skips += 1
                self._last_holds = (HOLD_OWN_WINDOW,)
            return False

        # Idle samples apply the same application rules as an utterance, so the
        # Home status shows their hints (and a Sheets cell reads as editable).
        try:
            platform = adjudicate_snapshot(platform, self._app_rules())
        except Exception as exc:  # A faulty rule never stops sampling.
            with self._lock:
                self._errors.append(f"app_rules: {type(exc).__name__}: {exc}")
        status = classify_context_status(
            platform,
            chain=chain,
            source="status_sample",
            environment_generation=outcome.gen_end,
            allow_unknown_editability=self._allow_unknown_editability,
        )
        if backoff and status.text == "unknown" and status.text_reason == TEXT_GROUP_NOT_OBTAINED:
            status = replace(status, text_reason=TEXT_SLOW_WINDOW_BACKOFF)
        app_name, window_title, focus_role = context_status_labels(
            platform.windows,
            platform.focus,
        )
        event = ContextStatusChanged(
            utterance_id="",
            source="status_sample",
            status=status,
            captured_monotonic=outcome.completed_monotonic,
            capture_duration_ms=duration,
            capture_groups_obtained=platform.obtained_groups,
            app_name=app_name,
            window_title=window_title,
            focus_role=focus_role,
            hints=platform.quality.hints,
            sampler=diagnostics,
            active_window=platform.windows.active_window or stamp,
        )
        self._publish(event)
        return True

    def _publish(self, event: ContextStatusChanged) -> None:
        with self._lock:
            # New evidence resets the once-per-window notice allowance.
            self._notice_sent = False
        self._host.publish(event)


def _active_process_id(platform: PlatformContextSnapshot) -> int | None:
    active = platform.windows.active_info()
    return None if active is None else active.process_id


class CallableSamplerHost:
    """Host assembled from plain callables (devtools and tests); no chain by default."""

    def __init__(
        self,
        publish: Callable[[ContextStatusChanged], None],
        *,
        chain_state: Callable[[], ChainState] | None = None,
        holds: Callable[[], tuple[str, ...]] | None = None,
    ) -> None:
        self._publish = publish
        self._chain_state = chain_state
        self._holds = holds
        self._last: ContextStatusChanged | None = None

    def chain_state(self) -> ChainState:
        return NO_CHAIN if self._chain_state is None else self._chain_state()

    def last_status_event(self) -> ContextStatusChanged | None:
        return self._last

    def publish(self, event: ContextStatusChanged) -> None:
        if event.source != "generation":
            self._last = event
        self._publish(event)

    def holds(self) -> tuple[str, ...]:
        return () if self._holds is None else self._holds()


__all__ = [
    "ACTIVITY_COUNTERS",
    "BACKOFF_GROUPS",
    "HOLD_OWN_WINDOW",
    "HOLD_SPEECH",
    "CallableSamplerHost",
    "ContextStatusSampler",
    "SamplerHost",
    "SamplerReport",
]
