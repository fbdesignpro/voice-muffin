# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Bounded execution for the lexicon proposal (settled decision 9).

`PronunciationService.pronounce` is synchronous and a native call cannot be
cancelled, so checking elapsed time after it returns could never honor a
deadline. The proposer therefore never runs on the dictation path: one daemon
thread per runtime environment runs it, and a submitter waits for the result
for at most `proposal_deadline_ms`.

Two lifecycles, deliberately separate (M128 resolution 1):

- The thread belongs to the environment. It starts lazily on the first task
  and ends only through `close()`, which abandons it without joining, like a
  closed capture service. Sessions come and go; the thread does not.
- A session is a *binding*: `bind()` when it is built, `unbind()` in its
  teardown. A result that arrives after its submitter stopped waiting is
  reported only to the binding that submitted it, and dropped once that
  binding is gone, so an old session's proposal never reaches a new session.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace

from voice_muffin.context.capture_service import MonotonicClock, ThreadFactory
from voice_muffin.lexicon.matcher import LexiconIndex
from voice_muffin.lexicon.model import LearnedMatchEntry, LexiconSnapshot
from voice_muffin.lexicon.pronunciation_prep import (
    PreparedPronunciations,
    prepare_pronunciations,
)
from voice_muffin.lexicon.proposal import (
    LexiconProposal,
    LexiconProposalStatus,
    LexiconProposer,
    skipped_proposal,
)
from voice_muffin.lexicon.scoring import LexiconScoringContext
from voice_muffin.lexicon.sound_alikes import SoundAlikesLoadError
from voice_muffin.phonetics.pronunciation import PronunciationService
from voice_muffin.transcription.model import TextPlan

# Receives (proposal_id, elapsed_ms) for a proposal that finished too late.
LexiconDiscardCallback = Callable[[str, float], None]
ServiceSource = Callable[[], PronunciationService | None]
SnapshotSource = Callable[[], LexiconSnapshot]
# Merges one refresh pass's {key: (phones, identity)} and returns how many
# entries changed; the store publishes once for the whole pass.
LearnedRefreshSink = Callable[[Mapping[str, tuple[tuple[str, ...], str]]], int]

# Pronounced by a warm start so eSpeak's cold initialization (about 150 ms in
# the phonetics benchmark) never lands inside a dictation's deadline.
WARM_START_WORD = "hello"
# Spellings per refresh chunk. A foreground proposal submitted during a chunk
# waits for that one provider call, so a chunk must stay far inside
# `proposal_deadline_ms`; the M132 measurement is in the plan's as-built note.
LEARNED_REFRESH_CHUNK = 8
_MAX_ERRORS = 8


@dataclass(frozen=True)
class LearnedRefreshReport:
    """The most recent learned-phone refresh pass, for diagnostics."""

    visited: int = 0
    changed: int = 0
    without_phones: int = 0
    provider_calls: int = 0
    completed: bool = False
    failure: str = ""


@dataclass
class _RefreshPass:
    token: int
    # (key, heard spelling) still to pronounce, in key order.
    pending: list[tuple[str, str]]
    results: dict[str, tuple[tuple[str, ...], str]] = field(default_factory=dict)
    visited: int = 0
    without_phones: int = 0
    calls: int = 0


@dataclass
class _Job:
    proposal_id: str
    token: int
    plan: TextPlan
    snapshot: LexiconSnapshot
    contexts: tuple[LexiconScoringContext, ...]
    submitted: float
    result: tuple[LexiconProposal, ...] | None = None
    started: bool = False
    abandoned: bool = False


@dataclass
class _PreparationJob:
    token: int
    text: str
    submitted: float
    result: PreparedPronunciations | None = None
    started: bool = False
    abandoned: bool = False


class LexiconProposalWorker:
    """One running task at most, none waiting; a late result is only a discard."""

    def __init__(
        self,
        proposer: LexiconProposer,
        *,
        service_source: ServiceSource,
        snapshot_source: SnapshotSource,
        monotonic: MonotonicClock = time.monotonic,
        thread_factory: ThreadFactory = threading.Thread,
        learned_refresh_sink: LearnedRefreshSink | None = None,
    ) -> None:
        self._proposer = proposer
        self._service_source = service_source
        self._snapshot_source = snapshot_source
        self._refresh_sink = learned_refresh_sink
        # The third task kind (M132): one learned-phone refresh pass at a time,
        # owned by the binding that started it, run one chunk at a time while
        # idle. A chunk never makes the worker busy for admission.
        self._refresh: _RefreshPass | None = None
        self._chunk_running = False
        self._last_refresh: LearnedRefreshReport | None = None
        # Spellings the provider returned no phones for, per binding and
        # identity: each session spends one provider call on them, no more.
        self._no_phones: set[tuple[str, str]] = set()
        self._monotonic = monotonic
        self._thread_factory = thread_factory
        config = proposer.config
        self._deadline_s = config.proposal_deadline_ms / 1000.0
        self._stall_s = config.proposal_stall_ms / 1000.0
        self._condition = threading.Condition()
        self._thread: threading.Thread | None = None
        self._closed = False
        self._job: _Job | _PreparationJob | None = None
        # A warm start requested while busy is kept, never dropped, in one
        # coalesced slot owned by the binding that asked.
        self._pending_warm: int | None = None
        self._warming = False
        # When the task now running started; None while idle.
        self._running_since: float | None = None
        self._bindings: dict[int, LexiconDiscardCallback | None] = {}
        self._current: int | None = None
        self._next_token = 1
        self._sequence = 0
        self._warm_starts = 0
        self._errors: list[str] = []

    # -- bindings ------------------------------------------------------------

    def bind(self, on_discarded: LexiconDiscardCallback | None = None) -> int:
        """Attach one session; its first warm start is requested here."""

        if on_discarded is not None and not callable(on_discarded):
            raise TypeError("lexicon discard callback must be callable")
        with self._condition:
            token = self._next_token
            self._next_token += 1
            self._bindings[token] = on_discarded
            self._current = token
            # A new session has a new service and a new provider cache.
            self._no_phones.clear()
        self.warm_start()
        return token

    def unbind(self, token: int) -> None:
        """Detach one session; its late discards, warm start, and refresh pass go with it."""

        with self._condition:
            self._bindings.pop(token, None)
            if self._pending_warm == token:
                self._pending_warm = None
            if self._current == token:
                self._current = None
            if self._refresh is not None and self._refresh.token == token:
                self._refresh = None
            self._condition.notify_all()

    def warm_start(self) -> None:
        """Request a warm start for the current binding without ever blocking.

        Callable from the store's change callback, which holds the store lock.
        While a task runs the request waits in the coalesced slot; the worker
        services it before going idle, reading the service then, so it warms
        the current session's service rather than a stopped one's.
        """

        # Only a disabled lexicon skips this. An empty one is still warmed:
        # `correct that` prepares phones for any text (see `_run_warm_start`).
        if not self._proposer.config.enabled:
            return
        with self._condition:
            if self._closed or self._current is None:
                return
            self._pending_warm = self._current
            self._ensure_thread_locked()
            self._condition.notify_all()

    # -- submission ----------------------------------------------------------

    def submit(
        self,
        plan: TextPlan,
        snapshot: LexiconSnapshot,
        contexts: Sequence[LexiconScoringContext],
        *,
        token: int | None = None,
    ) -> tuple[LexiconProposal, ...]:
        """Return one proposal per context, waiting at most the deadline.

        The job captures its binding now (by default the current one: the
        running session), so a late discard reaches only that binding.
        """

        scoring_contexts = tuple(contexts)
        if not scoring_contexts:
            raise ValueError("a lexicon submission needs at least one scoring context")
        started = self._monotonic()
        with self._condition:
            self._sequence += 1
            proposal_id = f"lexicon:{plan.identity.utterance_id}:{self._sequence}"

            def skipped(
                status: LexiconProposalStatus, detail: str = ""
            ) -> tuple[LexiconProposal, ...]:
                elapsed = max(0.0, (self._monotonic() - started) * 1000.0)
                return tuple(
                    skipped_proposal(
                        status,
                        proposal_id=proposal_id,
                        intrinsic_text=plan.intrinsic_text,
                        scoring_context=context,
                        lexicon_generation=snapshot.generation.value,
                        elapsed_ms=elapsed,
                        detail=detail,
                    )
                    for context in scoring_contexts
                )

            if self._closed:
                return skipped("disabled", "the lexicon worker is closed")
            # Statuses decidable from the snapshot alone never reach the thread,
            # so an empty lexicon costs dictation nothing.
            early = self._proposer.short_circuit(snapshot)
            if early is not None:
                return skipped(*early)
            if self._busy_locked() or self._stalled_locked():
                if self._stalled_locked():
                    return skipped("worker_stalled")
                # Utterances are separated by at least the endpoint silence, so
                # a healthy worker is idle here; busy means the last task overran.
                return skipped("worker_busy")
            owner = self._current if token is None else token
            job = _Job(
                proposal_id=proposal_id,
                token=-1 if owner is None else owner,
                plan=plan,
                snapshot=snapshot,
                contexts=scoring_contexts,
                submitted=started,
            )
            self._job = job
            self._ensure_thread_locked()
            self._condition.notify_all()
            # The wait is the bound: nothing after a synchronous call is trusted.
            deadline = started + self._deadline_s
            while job.result is None and not self._closed:
                remaining = deadline - self._monotonic()
                if remaining <= 0:
                    break
                self._condition.wait(remaining)
            if job.result is not None:
                return job.result
            job.abandoned = True
            if self._closed:
                return skipped("disabled", "the lexicon worker is closed")
            return skipped("deadline_exceeded")

    def prepare_correction(
        self,
        text: str,
        *,
        token: int,
        deadline_ms: int,
    ) -> PreparedPronunciations:
        """Admit preparation only when idle, then bound its native wait."""
        if not isinstance(text, str) or not text:
            raise ValueError("correction preparation requires nonempty text")
        if type(deadline_ms) is not int or deadline_ms <= 0:
            raise ValueError("correction preparation deadline must be positive")
        started = self._monotonic()
        with self._condition:
            if self._closed or self._current != token or token not in self._bindings:
                return PreparedPronunciations(
                    status="provider_unavailable", detail="session binding is unavailable"
                )
            if self._busy_locked() or self._stalled_locked():
                return PreparedPronunciations(
                    status="worker_stalled" if self._stalled_locked() else "worker_busy"
                )
            job = _PreparationJob(token=token, text=text, submitted=started)
            self._job = job
            self._ensure_thread_locked()
            self._condition.notify_all()
            deadline = started + deadline_ms / 1000.0
            while job.result is None and not self._closed:
                remaining = deadline - self._monotonic()
                if remaining <= 0:
                    break
                self._condition.wait(remaining)
            if job.result is not None:
                return job.result
            job.abandoned = True
            return PreparedPronunciations(
                status="provider_unavailable" if self._closed else "deadline_exceeded",
                detail="worker closed" if self._closed else "",
            )

    def correction_index(self, snapshot: LexiconSnapshot, identity: str) -> LexiconIndex | None:
        """The warm start's `correct that` index for this snapshot and identity, if memoized.

        Read-only on the caller's thread; a miss (or an empty identity after a
        failed preparation) means the engine builds its own, as before M132.
        """

        return self._proposer.correction_index(snapshot, identity)

    # -- lifecycle -----------------------------------------------------------

    def close(self) -> None:
        """Stop for good without joining: a running native call cannot be cut short."""

        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._pending_warm = None
            self._refresh = None
            self._bindings.clear()
            self._current = None
            self._condition.notify_all()

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    @property
    def busy(self) -> bool:
        with self._condition:
            return self._busy_locked()

    @property
    def stalled(self) -> bool:
        """A task has run past `proposal_stall_ms`; it clears when the task returns."""

        with self._condition:
            return self._stalled_locked()

    @property
    def warm_starts(self) -> int:
        """Warm starts run so far, for diagnostics and tests."""

        with self._condition:
            return self._warm_starts

    @property
    def errors(self) -> tuple[str, ...]:
        """The most recent faults the thread survived, newest last."""

        with self._condition:
            return tuple(self._errors)

    @property
    def last_refresh(self) -> LearnedRefreshReport | None:
        """Counts from the most recent learned-phone refresh pass, if any ran."""

        with self._condition:
            return self._last_refresh

    @property
    def refreshing(self) -> bool:
        with self._condition:
            return self._refresh is not None

    def wait_idle(self, timeout: float) -> bool:
        """Wait until no task runs or waits, refresh chunks included; for tests and tools."""

        deadline = self._monotonic() + timeout
        with self._condition:
            while (
                self._busy_locked() or self._refresh is not None or self._chunk_running
            ) and not self._closed:
                remaining = deadline - self._monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return True

    # -- worker thread -------------------------------------------------------

    def _busy_locked(self) -> bool:
        # A pending warm start counts: it is about to run, and a submission that
        # overlapped it would pay the cold initialization inside its deadline.
        return self._job is not None or self._warming or self._pending_warm is not None

    def _stalled_locked(self) -> bool:
        return (
            self._running_since is not None
            and self._monotonic() - self._running_since > self._stall_s
        )

    def _ensure_thread_locked(self) -> None:
        if self._thread is not None or self._closed:
            return
        thread = self._thread_factory(
            target=self._run,
            name="voice-muffin-lexicon-proposal",
            daemon=True,
        )
        self._thread = thread
        thread.start()

    def _run(self) -> None:
        while True:
            with self._condition:
                while not self._closed and not self._has_task_locked():
                    self._condition.wait()
                if self._closed:
                    return
                # A waiting job runs first; a warm start requested meanwhile is
                # serviced right after it; refresh chunks run only when idle.
                job = self._job if self._job is not None and not self._job.started else None
                chunk: tuple[_RefreshPass, list[tuple[str, str]]] | None = None
                if job is not None:
                    job.started = True
                elif self._pending_warm is not None:
                    self._pending_warm = None
                    self._warming = True
                else:
                    refresh = self._refresh
                    assert refresh is not None
                    items = refresh.pending[:LEARNED_REFRESH_CHUNK]
                    del refresh.pending[:LEARNED_REFRESH_CHUNK]
                    chunk = (refresh, items)
                    self._chunk_running = True
                self._running_since = self._monotonic()
            if job is not None:
                if isinstance(job, _PreparationJob):
                    self._finish_preparation(job, self._run_preparation(job))
                else:
                    self._finish_job(job, self._run_job(job))
                continue
            if chunk is not None:
                self._run_chunk(*chunk)
                continue
            self._run_warm_start()
            with self._condition:
                self._warming = False
                self._running_since = None
                self._warm_starts += 1
                self._condition.notify_all()

    def _has_task_locked(self) -> bool:
        return (
            (self._job is not None and not self._job.started)
            or self._pending_warm is not None
            or (self._refresh is not None and bool(self._refresh.pending))
        )

    def _run_job(self, job: _Job) -> tuple[LexiconProposal, ...]:
        # Read at job start: the service belongs to whichever session is bound.
        service = self._service_source()
        try:
            return self._proposer.propose(
                job.plan,
                job.snapshot,
                job.contexts,
                service=service,
                proposal_id=job.proposal_id,
            )
        except Exception as exc:  # The thread must outlive any one proposal.
            elapsed = max(0.0, (self._monotonic() - job.submitted) * 1000.0)
            return tuple(
                skipped_proposal(
                    "provider_unavailable",
                    proposal_id=job.proposal_id,
                    intrinsic_text=job.plan.intrinsic_text,
                    scoring_context=context,
                    lexicon_generation=job.snapshot.generation.value,
                    elapsed_ms=elapsed,
                    detail=f"proposer failed: {type(exc).__name__}: {exc}",
                )
                for context in job.contexts
            )

    def _run_preparation(self, job: _PreparationJob) -> PreparedPronunciations:
        # An unbound session must never borrow a newer session's service.
        with self._condition:
            if self._current != job.token or job.token not in self._bindings:
                return PreparedPronunciations(
                    status="provider_unavailable", detail="session binding was retired"
                )
        try:
            service = self._service_source()
            if service is None:
                return PreparedPronunciations(
                    status="provider_unavailable", detail="pronunciation service unavailable"
                )
            return prepare_pronunciations(job.text, service)
        except Exception as exc:  # The shared worker survives native-provider faults.
            return PreparedPronunciations(
                status="provider_unavailable", detail=f"{type(exc).__name__}: {exc}"
            )

    def _finish_preparation(
        self, job: _PreparationJob, result: PreparedPronunciations
    ) -> None:
        with self._condition:
            job.result = result
            self._job = None
            self._running_since = None
            # A late preparation result is discarded; it cannot update an offer.
            self._condition.notify_all()

    def _finish_job(self, job: _Job, result: tuple[LexiconProposal, ...]) -> None:
        with self._condition:
            job.result = result
            self._job = None
            self._running_since = None
            callback = self._bindings.get(job.token) if job.abandoned else None
            self._condition.notify_all()
        if callback is not None:
            # Outside the lock: the session publishes an event from here. A late
            # proposal is reported, never applied to any render.
            elapsed = max(0.0, (self._monotonic() - job.submitted) * 1000.0)
            try:
                callback(job.proposal_id, elapsed)
            except Exception as exc:  # A session's reporting fault must not kill the thread.
                self._record_error("discard report", exc)

    def _run_warm_start(self) -> None:
        try:
            if not self._proposer.config.enabled:
                return
            self._warm_sound_alikes()
            snapshot = self._snapshot_source()
            usable = self._proposer.short_circuit(snapshot) is None
            # Building the index here also keeps its cost off the first dictation.
            index = self._proposer.index_for(snapshot) if usable else None
            # Only a selected, enabled entry is a phonetic route, so only its
            # phones can be out of date (M132 section 6).
            routes = tuple(
                entry
                for entry in self._proposer.learned_for(snapshot)
                if entry.was_selected and not entry.override_disabled
            ) if usable else ()
            service = self._service_source()
            if service is None:
                return
            # Always loaded, even for an empty lexicon: `correct that` prepares
            # phones for any text, and eSpeak's cold load (465-672 ms, measured
            # 2026-09-25) cannot fit its 250 ms deadline.
            service.pronounce((WARM_START_WORD,))
            if index is None or (
                not index.pronunciation_strings and all(entry.heard_phones for entry in routes)
            ):
                # Nothing is compared phonetically: no index memo or refresh is needed.
                return
            # The provider refines its identity during its first call, so
            # staleness is judged only now: an earlier check would see every
            # entry as stale under the placeholder identity.
            identity = service.provider.identity
            if not self._start_refresh(routes, identity):
                self._proposer.fill_correction_index(snapshot, identity)
        except Exception as exc:  # A failed warm start only means the next proposal is cold.
            self._record_error("warm start", exc)

    def _warm_sound_alikes(self) -> None:
        """Parse the shipped sound-alike body now, so the first `correct that` does not (M200).

        Before any pronunciation work: this source needs no provider. A body
        that fails its check is recorded here; the source then stays
        unavailable and `correct that` opens with its other sources.
        """

        shipped = self._proposer.sound_alikes
        if shipped is None or not self._proposer.config.sound_alikes.enabled:
            return
        try:
            shipped.load()
        except SoundAlikesLoadError as exc:
            self._record_error("sound-alikes", exc)

    def _start_refresh(self, routes: Sequence[LearnedMatchEntry], identity: str) -> bool:
        """Start a pass over out-of-date route entries; True while one is in progress."""

        if self._refresh_sink is None or not self._proposer.config.learning.enabled:
            # Results could not be saved, so repeating them every session is waste.
            return False
        with self._condition:
            if self._refresh is not None:
                # One pass at a time; the memo waits for it, since it could only
                # take the filtered build now.
                return True
            token = self._current
            if token is None or self._closed:
                return False
            stale = sorted(
                (entry.id, entry.heard)
                for entry in routes
                if (not entry.heard_phones or entry.phones_identity != identity)
                and (entry.heard.casefold(), identity) not in self._no_phones
            )
            if not stale:
                return False
            self._refresh = _RefreshPass(token=token, pending=stale)
            self._condition.notify_all()
            return True

    def _run_chunk(self, refresh: _RefreshPass, items: list[tuple[str, str]]) -> None:
        """Pronounce one chunk; the pass publishes once, when its last chunk returns."""

        failure = ""
        results: dict[str, tuple[tuple[str, ...], str]] = {}
        without: list[tuple[str, str]] = []
        called = False
        try:
            service = self._service_source()
            if service is None:
                failure = "pronunciation service unavailable"
            else:
                called = True
                phones = service.pronounce(tuple(heard for _, heard in items))
                # Stamped with the identity read after this call, never the one
                # the pass was scheduled under.
                identity = service.provider.identity
                for (key, heard), value in zip(items, phones, strict=True):
                    if value:
                        results[key] = (tuple(value), identity)
                    else:
                        # Unpronounceable: stays without phones and unmarked.
                        without.append((heard.casefold(), identity))
        except Exception as exc:  # A latched provider failure ends the pass unpublished.
            failure = f"{type(exc).__name__}: {exc}"
        publish: dict[str, tuple[tuple[str, ...], str]] | None = None
        try:
            with self._condition:
                # The provider call is over: a queued proposal may start now.
                self._running_since = None
                if self._refresh is refresh:
                    refresh.visited += len(items)
                    refresh.calls += int(called)
                    refresh.results.update(results)
                    refresh.without_phones += len(without)
                    self._no_phones.update(without)
                    if failure or not refresh.pending:
                        self._refresh = None
                        self._last_refresh = LearnedRefreshReport(
                            visited=refresh.visited,
                            without_phones=refresh.without_phones,
                            provider_calls=refresh.calls,
                            completed=not failure,
                            failure=failure,
                        )
                        if not failure:
                            publish = dict(refresh.results)
            if publish is None:
                return
            changed = 0
            sink = self._refresh_sink
            try:
                if publish and sink is not None:
                    # One publication for the whole pass; the store merges by key.
                    changed = sink(publish)
                if not changed:
                    # Nothing published, so no warm start follows to fill the memo.
                    snapshot = self._snapshot_source()
                    service = self._service_source()
                    if service is not None and self._proposer.short_circuit(snapshot) is None:
                        self._proposer.fill_correction_index(snapshot, service.provider.identity)
            except Exception as exc:
                self._record_error("learned refresh", exc)
            with self._condition:
                if self._last_refresh is not None:
                    self._last_refresh = replace(self._last_refresh, changed=changed)
        finally:
            # Cleared only after the pass's publication, so `wait_idle` never
            # returns between the last chunk and the store update.
            with self._condition:
                self._chunk_running = False
                self._condition.notify_all()

    def _record_error(self, stage: str, exc: Exception) -> None:
        with self._condition:
            self._errors.append(f"{stage}: {type(exc).__name__}: {exc}")
            # Bounded: diagnostics, not a log that grows with uptime.
            del self._errors[:-_MAX_ERRORS]


__all__ = [
    "LEARNED_REFRESH_CHUNK",
    "WARM_START_WORD",
    "LearnedRefreshReport",
    "LearnedRefreshSink",
    "LexiconDiscardCallback",
    "LexiconProposalWorker",
]
