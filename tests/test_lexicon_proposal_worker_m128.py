# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M128: bounded execution of the lexicon proposal (settled decision 9)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from tests.m18_helpers import render_case
from tests.model_fakes import assume_models_present
from tests.test_lexicon_matcher_m127 import lexicon_config
from tests.test_lexicon_rendering_m128 import kubernetes
from voice_muffin.core.config import load_config, load_config_text
from voice_muffin.lexicon.proposal import LexiconProposal, LexiconProposer
from voice_muffin.lexicon.proposal_worker import LexiconProposalWorker
from voice_muffin.lexicon.scoring import LexiconScoringContext
from voice_muffin.lexicon.store import LexiconStore
from voice_muffin.phonetics.config import PhoneticsConfig
from voice_muffin.phonetics.pronunciation import Phones, PronunciationService
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.runtime.bootstrap import (
    EnvironmentOptions,
    close_runtime_environment,
    compose_runtime_environment,
)
from voice_muffin.runtime.events import LexiconProposalDiscarded
from voice_muffin.runtime.session import CommandSession

CAPTURED = LexiconScoringContext.bounded("the cluster is ", "", "captured")
PLAN = render_case("deploy to cooper netties").plan
# Generous for the paths that should succeed, so a loaded machine cannot turn
# them into deadline misses; the deadline tests choose a short one.
RELAXED = {"deadline_ms": 2_000, "stall_ms": 5_000}
TIGHT = {"deadline_ms": 50, "stall_ms": 150}


class GatedProvider:
    """One phone per character; can block inside a call and fail on request."""

    identity = "gated:1"

    def __init__(self, *, cold_start: threading.Event | None = None) -> None:
        self.batches: list[tuple[str, ...]] = []
        self.entered = threading.Event()
        self.release = threading.Event()
        self.armed = False
        self.fail = False
        # A deliberately slow cold initialization, held until released.
        self.cold_start = cold_start
        self.initializing = threading.Event()
        self.initialized = False

    def pronounce(self, words: Sequence[str]) -> tuple[Phones, ...]:
        self.batches.append(tuple(words))
        if not self.initialized:
            self.initializing.set()
            if self.cold_start is not None:
                assert self.cold_start.wait(5.0)
            self.initialized = True
        if self.armed:
            self.entered.set()
            assert self.release.wait(5.0)
        if self.fail:
            raise OSError("native call failed")
        return tuple(tuple(word.replace(" ", "")) for word in words)


class CountingThreads:
    def __init__(self) -> None:
        self.threads: list[threading.Thread] = []

    def __call__(self, *args: Any, **kwargs: Any) -> threading.Thread:
        thread = threading.Thread(*args, **kwargs)
        self.threads.append(thread)
        return thread


class Session:
    """What a CommandSession does with the store and the worker, and no more."""

    def __init__(
        self,
        worker: LexiconProposalWorker,
        store: LexiconStore,
        provider: GatedProvider,
    ) -> None:
        self.worker = worker
        self.store = store
        self.provider = provider
        self.service = PronunciationService(PhoneticsConfig(), provider=provider)
        store.attach_pronunciation_service(self.service)
        self.discards: list[tuple[str, float]] = []
        self.token = worker.bind(lambda proposal, elapsed: self.discards.append((proposal, elapsed)))

    def submit(self) -> tuple[LexiconProposal, ...]:
        return self.worker.submit(PLAN, self.store.snapshot(), (CAPTURED,))

    def stop(self) -> None:
        self.worker.unbind(self.token)
        self.store.attach_pronunciation_service(None)


def store_with_vocabulary(directory: Path) -> LexiconStore:
    store = LexiconStore(data_dir=directory, locale="en-US")
    store.save_vocabulary_entry(kubernetes())
    return store


def worker_for(
    store: LexiconStore,
    *,
    deadline_ms: int,
    stall_ms: int,
    threads: Callable[..., threading.Thread] = threading.Thread,
) -> LexiconProposalWorker:
    config = lexicon_config(proposal_deadline_ms=deadline_ms, proposal_stall_ms=stall_ms)
    return LexiconProposalWorker(
        LexiconProposer(config),
        service_source=lambda: store.pronunciation_service,
        snapshot_source=store.snapshot,
        thread_factory=threads,
    )


def status(proposals: tuple[LexiconProposal, ...]) -> str:
    assert len({value.status for value in proposals}) == 1
    return proposals[0].status


def wait_until(predicate: Callable[[], bool], timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.005)
    return True


# ---------------------------------------------------------------------------
# Healthy operation and warm starts
# ---------------------------------------------------------------------------


def test_an_empty_lexicon_is_warmed_for_correction_but_dictation_skips_the_thread(
    tmp_path: Path,
) -> None:
    store = LexiconStore(data_dir=tmp_path, locale="en-US")
    threads = CountingThreads()
    worker = worker_for(store, threads=threads, **RELAXED)
    session = Session(worker, store, GatedProvider())

    # `correct that` needs phones for any text, so bind warms eSpeak even here.
    assert worker.wait_idle(5.0)
    assert worker.warm_starts == 1
    assert session.provider.batches == [("hello",)]
    # Dictation is still answered from the snapshot alone and calls nothing.
    assert status(session.submit()) == "empty"
    assert len(threads.threads) == 1
    assert session.provider.batches == [("hello",)]
    session.stop()
    worker.close()


def test_a_disabled_lexicon_never_starts_the_thread(tmp_path: Path) -> None:
    store = LexiconStore(data_dir=tmp_path, locale="en-US")
    threads = CountingThreads()
    worker = LexiconProposalWorker(
        LexiconProposer(lexicon_config(enabled=False)),
        service_source=lambda: store.pronunciation_service,
        snapshot_source=store.snapshot,
        thread_factory=threads,
    )
    session = Session(worker, store, GatedProvider())

    assert status(session.submit()) == "disabled"
    assert threads.threads == []
    assert session.provider.batches == []


def test_correction_preparation_is_bound_and_deadline_limited(tmp_path: Path) -> None:
    store = LexiconStore(data_dir=tmp_path, locale="en-US")
    worker = worker_for(store, **TIGHT)
    provider = GatedProvider()
    session = Session(worker, store, provider)
    # Let the bind-time warm start finish before arming the blocking call.
    assert worker.wait_idle(5.0)
    provider.armed = True
    try:
        invalid = worker.prepare_correction("write", token=session.token + 1, deadline_ms=50)
        assert invalid.status == "provider_unavailable"
        assert provider.batches == [("hello",)]

        timed_out = worker.prepare_correction("write", token=session.token, deadline_ms=50)
        assert timed_out.status == "deadline_exceeded"
        assert provider.entered.is_set()
        busy = worker.prepare_correction("right", token=session.token, deadline_ms=50)
        assert busy.status in {"worker_busy", "worker_stalled"}
        assert provider.batches == [("hello",), ("write",)]
    finally:
        provider.release.set()
        assert worker.wait_idle(5.0)
        session.stop()
        worker.close()


def test_the_first_warm_start_runs_at_bind_and_again_on_request(tmp_path: Path) -> None:
    store = store_with_vocabulary(tmp_path)
    worker = worker_for(store, **RELAXED)
    session = Session(worker, store, GatedProvider())

    assert worker.wait_idle(5.0)
    assert worker.warm_starts == 1
    assert session.provider.initialized

    # The session calls this after every LexiconChanged.
    worker.warm_start()
    assert worker.wait_idle(5.0)
    assert worker.warm_starts == 2
    (proposal,) = session.submit()
    assert proposal.status == "ok"
    assert [value.written for value in proposal.segments[0].applied] == ["Kubernetes"]


def test_one_submission_pronounces_once_for_both_contexts(tmp_path: Path) -> None:
    store = store_with_vocabulary(tmp_path)
    worker = worker_for(store, **RELAXED)
    session = Session(worker, store, GatedProvider())
    assert worker.wait_idle(5.0)
    before = len(session.provider.batches)

    continuity = LexiconScoringContext.bounded("we run on ", "", "continuity")
    primary, fallback = worker.submit(PLAN, store.snapshot(), (continuity, CAPTURED))

    assert (primary.status, fallback.status) == ("ok", "ok")
    assert (primary.context_source, fallback.context_source) == ("continuity", "captured")
    assert len(session.provider.batches) == before + 1


# ---------------------------------------------------------------------------
# The deadline, the queue limit, and the stall
# ---------------------------------------------------------------------------


def test_a_blocked_call_is_bounded_busy_then_stalled_then_recovers(tmp_path: Path) -> None:
    store = store_with_vocabulary(tmp_path)
    worker = worker_for(store, **TIGHT)
    session = Session(worker, store, GatedProvider())
    assert worker.wait_idle(5.0)
    session.provider.armed = True

    started = time.monotonic()
    (late,) = session.submit()
    waited = time.monotonic() - started

    # The wait is the bound: the provider is still blocked when it returns.
    assert late.status == "deadline_exceeded"
    assert session.provider.entered.is_set() and not session.provider.release.is_set()
    assert waited < 1.0
    # One running, none waiting: a second submission does not wait at all.
    started = time.monotonic()
    assert status(session.submit()) == "worker_busy"
    assert time.monotonic() - started < 0.5
    assert wait_until(lambda: worker.stalled)
    assert status(session.submit()) == "worker_stalled"
    # A stall is not a provider failure.
    assert session.service.failure is None

    session.provider.armed = False
    session.provider.release.set()
    assert worker.wait_idle(5.0)
    assert not worker.stalled
    # The late proposal is reported, never applied to anything.
    assert [value[0] for value in session.discards] == [late.proposal_id]
    assert session.discards[0][1] >= 0
    # Its pronunciations stayed in the cache, so the next utterance benefits.
    calls = len(session.provider.batches)
    (proposal,) = session.submit()
    assert proposal.status == "ok"
    assert len(session.provider.batches) == calls


def test_a_provider_exception_sets_the_latch_and_a_stall_does_not(tmp_path: Path) -> None:
    store = store_with_vocabulary(tmp_path)
    worker = worker_for(store, **RELAXED)
    session = Session(worker, store, GatedProvider())
    assert worker.wait_idle(5.0)
    session.provider.fail = True
    # No exact spelling of any entry: with phones unavailable nothing matches
    # (an exact one would still match through M132's degraded exact path).
    plan = render_case("deploy to cube and eighties").plan

    (failed,) = worker.submit(plan, store.snapshot(), (CAPTURED,))
    calls = len(session.provider.batches)
    (again,) = worker.submit(plan, store.snapshot(), (CAPTURED,))

    assert failed.status == again.status == "provider_unavailable"
    assert failed.detail == "OSError: native call failed"
    assert session.service.failure == "OSError: native call failed"
    # The latch answers without another provider attempt.
    assert len(session.provider.batches) == calls


# ---------------------------------------------------------------------------
# Session lifetimes on one environment (M128 resolution 1)
# ---------------------------------------------------------------------------


def test_a_new_session_reuses_the_thread_and_is_warmed(tmp_path: Path) -> None:
    store = store_with_vocabulary(tmp_path)
    threads = CountingThreads()
    worker = worker_for(store, threads=threads, **RELAXED)
    first = Session(worker, store, GatedProvider())
    assert worker.wait_idle(5.0)
    first.stop()

    second = Session(worker, store, GatedProvider())
    assert worker.wait_idle(5.0)

    assert len(threads.threads) == 1
    assert worker.warm_starts == 2
    assert second.provider.initialized
    assert status(second.submit()) == "ok"


def test_stop_during_a_blocked_call_keeps_one_thread_and_isolates_discards(
    tmp_path: Path,
) -> None:
    store = store_with_vocabulary(tmp_path)
    threads = CountingThreads()
    worker = worker_for(store, threads=threads, **TIGHT)
    old = Session(worker, store, GatedProvider())
    assert worker.wait_idle(5.0)
    old.provider.armed = True
    assert status(old.submit()) == "deadline_exceeded"
    old.stop()

    new = Session(worker, store, GatedProvider())

    # The one thread is still inside the old native call.
    assert status(new.submit()) == "worker_busy"
    assert wait_until(lambda: worker.stalled)
    assert status(new.submit()) == "worker_stalled"
    assert len(threads.threads) == 1

    old.provider.release.set()
    assert worker.wait_idle(5.0)
    # The old job's discard reaches neither session.
    assert old.discards == [] and new.discards == []
    # The pending warm start ran for the new session's own service.
    assert new.provider.initialized
    assert status(new.submit()) == "ok"
    assert len(threads.threads) == 1


def test_closing_the_environment_disables_submissions_without_joining(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_config_text(f'[lexicon]\ndata_dir = "{tmp_path.as_posix()}"\n')
    assume_models_present(monkeypatch)
    environment = compose_runtime_environment(config, EnvironmentOptions())
    store, worker = environment.lexicon_store, environment.lexicon_worker
    assert store is not None and worker is not None
    store.save_vocabulary_entry(kubernetes())
    session = Session(worker, store, GatedProvider())
    assert worker.wait_idle(5.0)
    session.provider.armed = True
    assert status(session.submit()) == "deadline_exceeded"

    started = time.monotonic()
    close_runtime_environment(environment)

    # The thread is still blocked in the provider; closing did not wait for it.
    assert time.monotonic() - started < 0.5
    assert session.provider.entered.is_set() and not session.provider.release.is_set()
    (proposal,) = session.submit()
    assert proposal.status == "disabled"
    session.provider.release.set()


def test_a_warm_start_requested_while_busy_runs_once_for_the_new_session(
    tmp_path: Path,
) -> None:
    store = store_with_vocabulary(tmp_path)
    worker = worker_for(store, **TIGHT)
    old = Session(worker, store, GatedProvider())
    assert worker.wait_idle(5.0)
    old.provider.armed = True
    assert status(old.submit()) == "deadline_exceeded"
    old.stop()
    warm_before = worker.warm_starts
    cold = threading.Event()
    new = Session(worker, store, GatedProvider(cold_start=cold))

    # Retained, not run: the old call still holds the thread. Repeated
    # requests coalesce into the one slot.
    worker.warm_start()
    worker.warm_start()
    assert not new.provider.initializing.is_set()
    old.provider.release.set()

    # The worker initializes the new provider before any proposal needs it.
    assert new.provider.initializing.wait(5.0)
    assert new.provider.batches == [("hello",)]
    cold.set()
    assert worker.wait_idle(5.0)
    assert worker.warm_starts == warm_before + 1

    started = time.monotonic()
    (proposal,) = new.submit()
    assert proposal.status == "ok"
    assert time.monotonic() - started < TIGHT["deadline_ms"] / 1000 + 1.0
    # The cold initialization was paid once, by the warm start.
    assert new.provider.batches[0] == ("hello",) and len(new.provider.batches) == 2


def test_unbinding_before_the_busy_call_returns_cancels_its_warm_start(
    tmp_path: Path,
) -> None:
    store = store_with_vocabulary(tmp_path)
    worker = worker_for(store, **TIGHT)
    old = Session(worker, store, GatedProvider())
    assert worker.wait_idle(5.0)
    old.provider.armed = True
    assert status(old.submit()) == "deadline_exceeded"
    old.stop()
    warm_before = worker.warm_starts
    new = Session(worker, store, GatedProvider())
    new.stop()

    old.provider.release.set()
    assert worker.wait_idle(5.0)

    assert worker.warm_starts == warm_before
    assert not new.provider.initialized


# ---------------------------------------------------------------------------
# The real session binds, forwards discards, and unbinds
# ---------------------------------------------------------------------------


def test_a_session_forwards_its_late_discards_and_unbinds_in_teardown(
    tmp_path: Path,
) -> None:
    store = store_with_vocabulary(tmp_path)
    worker = worker_for(store, **TIGHT)
    session = CommandSession(
        load_config(),
        (),
        DryRunBackend(),
        lexicon_store=store,
        lexicon_worker=worker,
    )
    provider = GatedProvider()
    # The test swaps the service's provider so the call can be held open.
    session.pronunciation_service.provider = provider
    assert worker.wait_idle(5.0)
    provider.armed = True
    (late,) = worker.submit(PLAN, store.snapshot(), (CAPTURED,))
    assert late.status == "deadline_exceeded"
    provider.release.set()
    assert worker.wait_idle(5.0)

    events = []
    while not session.events.empty():
        events.append(session.events.get_nowait())
    discarded = [value for value in events if isinstance(value, LexiconProposalDiscarded)]
    assert [value.proposal_id for value in discarded] == [late.proposal_id]
    assert discarded[0].utterance_id == ""

    session._detach_lexicon_store()
    warm_before = worker.warm_starts
    worker.warm_start()
    assert worker.wait_idle(5.0)
    # No binding is left to warm for.
    assert worker.warm_starts == warm_before
