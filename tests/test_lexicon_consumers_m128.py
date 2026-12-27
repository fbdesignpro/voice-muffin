# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M128: the consumers' lexicon pass, per-variant evidence, and its lifetime."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from tests.m18_helpers import render_case
from tests.test_command_session_m19 import DeterministicLiveBackend
from tests.test_command_session_m23a import SelectingLiveBackend
from tests.test_command_session_m23b import _last_dictation_specs, _run, _run_record_command
from tests.test_dictation_context import ContinuityInvalidationSource, LeaseChangingStore
from tests.test_lexicon_matcher_m127 import lexicon_config
from tests.test_lexicon_proposal_worker_m128 import GatedProvider
from tests.test_lexicon_rendering_m128 import kubernetes, lexicon_of
from tests.test_mixed_programs import config
from voice_muffin.context.state_store import StateStore
from voice_muffin.lexicon.model import LearnedMatchEntry
from voice_muffin.lexicon.proposal import LexiconProposal, LexiconProposer
from voice_muffin.lexicon.proposal_worker import LexiconProposalWorker
from voice_muffin.lexicon.scoring import LearnedEvidence, LexiconScoringContext
from voice_muffin.lexicon.store import LexiconStore
from voice_muffin.runtime.events import LexiconProposalDiscarded, RuntimeEvent
from voice_muffin.runtime.lexicon_context import scoring_context_for
from voice_muffin.runtime.live_mixed_text import LiveMixedTextConsumer
from voice_muffin.runtime.mixed_text import (
    MixedTextHandoff,
    MixedTextPreparationFailure,
    PreparedMixedTextApplication,
    RecordingMixedTextConsumer,
)
from voice_muffin.runtime.session import CommandSession
from voice_muffin.transcription.model import RenderBasis
from voice_muffin.transcription.renderer import replay_render

# A learned homophone that may apply only when "school" is in the sentence:
# the fixture learned source that stands in for M132.
PRINCIPAL = LearnedMatchEntry(
    id="lc_principal",
    heard="principle",
    replacement="principal",
    kind="homophone",
    evidence=LearnedEvidence(selected=5, rejected=1, sentence={"school": (5, 0)}),
)
RELAXED = {"proposal_deadline_ms": 2_000, "proposal_stall_ms": 5_000}


@dataclass
class Harness:
    session: CommandSession
    backend: DeterministicLiveBackend
    store: LexiconStore
    worker: LexiconProposalWorker
    provider: GatedProvider
    applications: list[PreparedMixedTextApplication]
    source: ContinuityInvalidationSource

    def dictate(self, utterance_id: str, text: str) -> list[RuntimeEvent]:
        _, events = _run(self.session, utterance_id, text)
        return events

    @property
    def inserted(self) -> list[str]:
        return [getattr(op, "text", "") for op in self.backend.ops if hasattr(op, "text")]

    @property
    def last(self) -> PreparedMixedTextApplication:
        return self.applications[-1]


def harness(
    directory: Path,
    *,
    vocabulary: Sequence[object] = (),
    learned: Sequence[LearnedMatchEntry] = (),
    continuity: bool = False,
    deadline: dict[str, int] | None = None,
) -> Harness:
    store = LexiconStore(data_dir=directory, locale="en-US")
    worker = LexiconProposalWorker(
        LexiconProposer(lexicon_config(**(deadline or RELAXED)), learned=learned),
        service_source=lambda: store.pronunciation_service,
        snapshot_source=store.snapshot,
    )
    backend = SelectingLiveBackend()
    source = ContinuityInvalidationSource()
    state_store: StateStore = LeaseChangingStore(source)
    if continuity:
        # No captured text, so the next dictation infers its left context
        # from the continuity chain.
        backend.invalidation_source = source
        backend.platform_context = replace(backend.platform_context, surrounding_text=None)
    app_config = config()
    consumer = LiveMixedTextConsumer(
        app_config, backend.info(), lexicon_store=store, lexicon_worker=worker
    )
    applications: list[PreparedMixedTextApplication] = []
    prepare = consumer.prepare_application

    def capture(
        handoff: MixedTextHandoff,
    ) -> PreparedMixedTextApplication | MixedTextPreparationFailure:
        prepared = prepare(handoff)
        if isinstance(prepared, PreparedMixedTextApplication):
            applications.append(prepared)
        return prepared

    consumer.prepare_application = capture  # type: ignore[method-assign]
    session = CommandSession(
        app_config,
        _last_dictation_specs(),
        backend,
        mixed_text_consumer=consumer,
        state_store=state_store,
        invalidation_source=source if continuity else None,
        lexicon_store=store,
        lexicon_worker=worker,
    )
    if continuity:
        session._publish_invalidation_source(source)
    # The store starts empty, so binding warmed nothing native; the fake
    # provider is in place before the vocabulary arrives and warms it.
    provider = GatedProvider()
    session.pronunciation_service.provider = provider
    for value in vocabulary:
        store.save_vocabulary_entry(value)  # type: ignore[arg-type]
    assert worker.wait_idle(5.0)
    return Harness(session, backend, store, worker, provider, applications, source)


def lexicon_status(basis: RenderBasis | None) -> str:
    assert basis is not None and basis.lexicon_proposal is not None
    return basis.lexicon_proposal.status


# ---------------------------------------------------------------------------
# Scoring context
# ---------------------------------------------------------------------------


def test_the_scoring_context_is_the_effective_insertion_context() -> None:
    captured = render_case(
        "hello", left_text="deploy the", left_edge="contiguous"
    ).insertion_context
    inferred = replace(captured, left_context_source="dictation_continuity")
    nothing = render_case("hello").insertion_context

    assert scoring_context_for(captured) == LexiconScoringContext(
        "deploy the", "", "captured"
    )
    assert scoring_context_for(inferred).source == "continuity"
    assert scoring_context_for(nothing) == LexiconScoringContext()


def test_surrounding_text_changes_the_context_term_and_a_learned_disposition() -> None:
    plan = render_case("principle is strict").plan
    proposer = LexiconProposer(lexicon_config(), learned=(PRINCIPAL,))
    school = LexiconScoringContext.bounded("at the school ", "", "captured")
    elsewhere = LexiconScoringContext.bounded("at the office ", "", "captured")

    with_school, without = proposer.propose(
        plan, lexicon_of(), (school, elsewhere), service=None, proposal_id="p"
    )

    (supported,) = with_school.segments[0].candidates
    (unsupported,) = without.segments[0].candidates
    assert supported.components.context > 0 == unsupported.components.context
    assert (supported.disposition, unsupported.disposition) == (
        "applied",
        "offer_only_entry",
    )


def test_no_available_context_scores_the_near_bucket_only() -> None:
    plan = render_case("we saw principle yesterday").plan
    proposer = LexiconProposer(lexicon_config(), learned=(PRINCIPAL,))

    (proposal,) = proposer.propose(
        plan, lexicon_of(), (LexiconScoringContext(),), service=None, proposal_id="p"
    )

    (candidate,) = proposal.segments[0].candidates
    assert proposal.context_source == "none"
    assert candidate.context.near == ("we", "saw", "yesterday")
    assert candidate.context.far == ()


# ---------------------------------------------------------------------------
# The live consumer and the retained evidence
# ---------------------------------------------------------------------------


def test_a_dictation_applies_and_retains_its_evidence(tmp_path: Path) -> None:
    run = harness(tmp_path, vocabulary=(kubernetes(),))

    run.dictate("dictation", "deploy to cooper netties")

    assert run.inserted == ["deploy to Kubernetes"]
    evidence = run.session.last_dictation_lexicon
    record = run.session.last_dictation
    assert evidence is not None and record is not None
    assert evidence.source_utterance_id == record.source_utterance_id == "dictation"
    assert evidence.raw_tokens == ("deploy", "to", "cooper", "netties")
    assert evidence.raw_intrinsic_text == "deploy to cooper netties"
    assert evidence.final_intrinsic_text == record.intrinsic_text == "deploy to Kubernetes"
    # The render basis of the inserted variant, retained whole: a check replay
    # of it reproduces what was inserted.
    assert evidence.render_basis is run.last.render_basis
    assert replay_render(evidence.render_basis).result == evidence.render_basis.proposal
    assert [value.entry_id for value in evidence.provenance] == ["v_kubernetes"]
    # The very object the proposal was scored with.
    proposal = evidence.render_basis.lexicon_proposal
    assert proposal is not None and evidence.scoring_context is proposal.scoring_context


def test_a_new_dictation_replaces_and_a_that_transform_drops_the_evidence(
    tmp_path: Path,
) -> None:
    run = harness(tmp_path, vocabulary=(kubernetes(),))
    run.dictate("first", "deploy to cooper netties")
    first = run.session.last_dictation_lexicon

    run.dictate("second", "cooper netties rocks")
    second = run.session.last_dictation_lexicon

    assert first is not None and second is not None
    assert second.source_utterance_id == "second" and second is not first

    # "upper that" rewrites every letter of "Kubernetes rocks".
    _run_record_command(run.session, run.backend, "upper", "upper that")  # type: ignore[arg-type]

    # The record survives the transform; the evidence's spans no longer hold.
    assert run.session.last_dictation is not None
    assert run.session.last_dictation.source_utterance_id == "upper"
    assert run.session.last_dictation.intrinsic_text == "KUBERNETES ROCKS"
    assert run.session.last_dictation_lexicon is None


def test_the_evidence_is_cleared_with_the_record(tmp_path: Path) -> None:
    run = harness(tmp_path, vocabulary=(kubernetes(),))
    run.dictate("dictation", "cooper netties")
    assert run.session.last_dictation_lexicon is not None

    run.backend._effect_authority.publish_poison("test_poison", "test")
    run.dictate("directive", "caps on")

    assert run.session.last_dictation is None
    assert run.session.last_dictation_lexicon is None


def test_a_provider_failure_inserts_the_unmodified_text(tmp_path: Path) -> None:
    run = harness(tmp_path, vocabulary=(kubernetes(),))
    run.provider.fail = True

    # Only a phonetic route could match; an exact spelling ("cooper netties")
    # would still apply through M132's degraded exact path.
    run.dictate("dictation", "deploy to cube and eighties")

    assert run.inserted == ["deploy to cube and eighties"]
    assert lexicon_status(run.last.render_basis) == "provider_unavailable"


def test_a_blocked_provider_is_bounded_and_its_late_result_only_discarded(
    tmp_path: Path,
) -> None:
    run = harness(
        tmp_path,
        vocabulary=(kubernetes(),),
        deadline={"proposal_deadline_ms": 50, "proposal_stall_ms": 5_000},
    )
    run.provider.armed = True

    started = time.monotonic()
    run.dictate("dictation", "deploy to cooper netties")
    elapsed = time.monotonic() - started

    # The dictation did not wait for the blocked native call.
    assert run.provider.entered.is_set() and not run.provider.release.is_set()
    assert elapsed < 2.0
    assert run.inserted == ["deploy to cooper netties"]
    assert lexicon_status(run.last.render_basis) == "deadline_exceeded"

    run.provider.armed = False
    run.provider.release.set()
    assert run.worker.wait_idle(5.0)
    late = [
        event
        for event in _drain(run.session)
        if isinstance(event, LexiconProposalDiscarded)
    ]
    assert len(late) == 1

    # The cache is warm now; the next dictation is proposed on its own, and
    # the late proposal changed nothing that was already inserted.
    run.dictate("next", "cooper netties")
    assert run.inserted == ["deploy to cooper netties", "Kubernetes"]
    assert lexicon_status(run.last.render_basis) == "ok"


def _drain(session: CommandSession) -> list[RuntimeEvent]:
    events: list[RuntimeEvent] = []
    while not session.events.empty():
        events.append(session.events.get_nowait())
    return events


# ---------------------------------------------------------------------------
# Continuity fallback: each variant is scored under its own context
# ---------------------------------------------------------------------------


def test_a_correction_justified_by_inferred_context_stays_in_its_variant(
    tmp_path: Path,
) -> None:
    run = harness(tmp_path, learned=(PRINCIPAL,), continuity=True)
    run.dictate("first", "the school")

    run.dictate("second", "principle is strict")

    application = run.last
    assert application.dictation_context_resolution is not None
    assert application.dictation_context_resolution.mode == "inferred_left"
    fallback = application.continuity_fallback
    assert fallback is not None
    primary = application.render_basis
    secondary = fallback.variant.render_basis
    assert primary is not None and secondary is not None
    assert primary.lexicon_proposal is not None and secondary.lexicon_proposal is not None
    # Scored once, returned per context.
    assert primary.lexicon_proposal.proposal_id == secondary.lexicon_proposal.proposal_id
    assert (
        primary.lexicon_proposal.context_source,
        secondary.lexicon_proposal.context_source,
    ) == ("continuity", "none")
    assert [value.disposition for value in primary.proposal.lexicon_decisions] == ["applied"]
    assert [value.disposition for value in secondary.proposal.lexicon_decisions] == [
        "offer_only_entry"
    ]
    assert run.inserted[-1] == " principal is strict"
    evidence = run.session.last_dictation_lexicon
    assert evidence is not None and evidence.scoring_context.source == "continuity"
    assert [value.entry_id for value in evidence.provenance] == ["lc_principal"]


def test_an_expired_lease_takes_every_record_from_the_fallback_variant(
    tmp_path: Path,
) -> None:
    run = harness(tmp_path, learned=(PRINCIPAL,), continuity=True)
    run.dictate("first", "the school")
    store = run.session.state_store
    assert isinstance(store, LeaseChangingStore)
    store.change_after_next_prepare = True

    run.dictate("second", "principle is strict")

    # Switched at _recheck_dictation_context_lease, just before execution:
    # the replacement the inferred context justified did not survive it.
    assert run.inserted[-1].strip() == "principle is strict"
    evidence = run.session.last_dictation_lexicon
    assert evidence is not None
    fallback = run.last.continuity_fallback
    assert fallback is not None
    assert evidence.render_basis is fallback.variant.render_basis
    assert evidence.scoring_context.source == "none"
    assert evidence.provenance == ()
    assert [value.disposition for value in evidence.near_misses] == ["offer_only_entry"]
    assert [value.expected_visible for value in evidence.near_misses] == ["principle"]
    # The swapped-in basis is complete: its check replay reproduces the
    # fallback proposal that was actually inserted.
    assert replay_render(evidence.render_basis).result == evidence.render_basis.proposal


def test_one_request_pronounces_once_for_both_variants(tmp_path: Path) -> None:
    run = harness(tmp_path, vocabulary=(kubernetes(),), continuity=True)
    run.dictate("first", "deploy to")
    before = len(run.provider.batches)

    run.dictate("second", "cooper netties")

    assert len(run.provider.batches) == before + 1
    fallback = run.last.continuity_fallback
    assert fallback is not None
    primary, secondary = run.last.render_basis, fallback.variant.render_basis
    assert primary is not None and secondary is not None

    def decisions(basis: RenderBasis) -> list[tuple[object, ...]]:
        return [
            (value.source_span, value.entry_id, value.disposition)
            for value in basis.proposal.lexicon_decisions
        ]

    # With no context-sensitive candidate both variants decide identically.
    assert decisions(primary) == decisions(secondary)
    assert run.inserted[-1] == " Kubernetes"


def test_a_deadline_overrun_skips_the_pass_in_both_variants(tmp_path: Path) -> None:
    run = harness(
        tmp_path,
        vocabulary=(kubernetes(),),
        continuity=True,
        deadline={"proposal_deadline_ms": 50, "proposal_stall_ms": 5_000},
    )
    run.dictate("first", "deploy to")
    run.provider.armed = True

    run.dictate("second", "cooper netties")

    fallback = run.last.continuity_fallback
    assert fallback is not None
    assert lexicon_status(run.last.render_basis) == "deadline_exceeded"
    assert lexicon_status(fallback.variant.render_basis) == "deadline_exceeded"
    assert run.inserted[-1] == " cooper netties"
    run.provider.release.set()
    assert run.worker.wait_idle(5.0)


# ---------------------------------------------------------------------------
# The recording consumer decides exactly like the live one
# ---------------------------------------------------------------------------


def test_both_consumers_make_identical_decisions(tmp_path: Path) -> None:
    live = harness(tmp_path / "live", vocabulary=(kubernetes(),))
    live.dictate("dictation", "please deploy cooper netties")

    store = LexiconStore(data_dir=tmp_path / "recording", locale="en-US")
    worker = LexiconProposalWorker(
        LexiconProposer(lexicon_config(**RELAXED)),
        service_source=lambda: store.pronunciation_service,
        snapshot_source=store.snapshot,
    )
    app_config = config()
    recorder = RecordingMixedTextConsumer(
        insertion_policy=app_config.insertion_policy,
        transcription_guidelines=app_config.transcription_guidelines,
        configuration_generation=app_config.configuration_generation,
        lexicon_store=store,
        lexicon_worker=worker,
    )
    backend = SelectingLiveBackend()
    session = CommandSession(
        app_config,
        _last_dictation_specs(),
        backend,
        mixed_text_consumer=recorder,
        lexicon_store=store,
        lexicon_worker=worker,
    )
    session.pronunciation_service.provider = GatedProvider()
    store.save_vocabulary_entry(kubernetes())
    assert worker.wait_idle(5.0)
    _run(session, "dictation", "please deploy cooper netties")

    recorded = recorder.proposal_records[-1].render_basis
    inserted = live.last.render_basis
    assert recorded is not None and inserted is not None
    assert recorded.lexicon_proposal is not None and inserted.lexicon_proposal is not None
    assert recorded.lexicon_proposal.scoring_context == inserted.lexicon_proposal.scoring_context
    assert recorded.proposal.lexicon_decisions == inserted.proposal.lexicon_decisions
    assert recorded.proposal.decision_provenance == inserted.proposal.decision_provenance


def test_a_consumer_without_a_worker_records_a_disabled_pass() -> None:
    app_config = config()
    backend = SelectingLiveBackend()
    consumer = LiveMixedTextConsumer(app_config, backend.info())
    applications: list[PreparedMixedTextApplication] = []
    prepare = consumer.prepare_application

    def capture(
        handoff: MixedTextHandoff,
    ) -> PreparedMixedTextApplication | MixedTextPreparationFailure:
        prepared = prepare(handoff)
        assert isinstance(prepared, PreparedMixedTextApplication)
        applications.append(prepared)
        return prepared

    consumer.prepare_application = capture  # type: ignore[method-assign]
    session = CommandSession(
        app_config, _last_dictation_specs(), backend, mixed_text_consumer=consumer
    )

    _run(session, "dictation", "cooper netties")

    basis = applications[-1].render_basis
    assert basis is not None
    proposal: LexiconProposal | None = basis.lexicon_proposal
    assert proposal is not None
    assert (proposal.status, proposal.detail) == ("disabled", "no lexicon store")
