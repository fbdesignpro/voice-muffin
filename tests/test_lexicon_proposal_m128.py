# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M128: the pure lexicon proposer and its proposal value."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import pytest

from tests.m18_helpers import render_case
from tests.test_lexicon_matcher_m127 import (
    FakeProvider,
    common,
    entry,
    lexicon_config,
    snapshot_of,
)
from voice_muffin.lexicon.model import (
    LexiconLoadError,
    Pronunciation,
    VocabularyEntry,
)
from voice_muffin.lexicon.proposal import (
    LexiconProposal,
    LexiconProposer,
    lexicon_intrinsic_digest,
    skipped_proposal,
)
from voice_muffin.lexicon.scoring import LexiconScoringContext
from voice_muffin.phonetics.config import PhoneticsConfig
from voice_muffin.phonetics.pronunciation import Phones, PronunciationService

CAPTURED = LexiconScoringContext.bounded("the cluster is ", "", "captured")
CONTINUITY = LexiconScoringContext.bounded("we run on ", "", "continuity")


def kubernetes() -> VocabularyEntry:
    # One phone per character, as FakeProvider pronounces heard words.
    return entry(
        "v_kubernetes",
        "Kubernetes",
        ("cooper netties", "coopernetties"),
        written_phones="kubernetes",
    )


def service_for(provider: FakeProvider) -> PronunciationService:
    return PronunciationService(PhoneticsConfig(), provider=provider)


def plan_of(text: str):
    return render_case(text).plan


def test_one_request_pronounces_once_and_scores_every_context() -> None:
    provider = FakeProvider()
    proposer = LexiconProposer(lexicon_config())
    plan = plan_of("deploy it to cooper netties")

    primary, fallback = proposer.propose(
        plan,
        snapshot_of(kubernetes()),
        (CONTINUITY, CAPTURED),
        service=service_for(provider),
        proposal_id="lexicon:test:1",
    )

    # Phone work is independent of context: one batch of distinct words.
    assert provider.batches == [("deploy", "it", "to", "cooper", "netties")]
    assert (primary.status, fallback.status) == ("ok", "ok")
    assert (primary.context_source, fallback.context_source) == ("continuity", "captured")
    assert primary.scoring_context is CONTINUITY
    assert fallback.scoring_context is CAPTURED
    assert primary.proposal_id == fallback.proposal_id == "lexicon:test:1"
    assert primary.phones_identity == "fake:1"
    applied = primary.segments[0].applied
    assert [(value.heard, value.written) for value in applied] == [
        ("cooper netties", "Kubernetes")
    ]
    # With no learned history the context term is zero, so the two contexts
    # make identical decisions; only the buckets each candidate records differ.
    def decisions(proposal: LexiconProposal) -> list[tuple[object, ...]]:
        return [
            (value.start, value.end, value.entry_id, value.disposition, value.components)
            for value in proposal.segments[0].candidates
        ]

    assert decisions(primary) == decisions(fallback)
    assert primary.segments[0].applied[0].context != fallback.segments[0].applied[0].context


def test_the_digest_identifies_the_plan_text() -> None:
    proposer = LexiconProposer(lexicon_config())
    plan = plan_of("cooper netties")
    (proposal,) = proposer.propose(
        plan,
        snapshot_of(kubernetes()),
        (CAPTURED,),
        service=service_for(FakeProvider()),
        proposal_id="lexicon:test:digest",
    )

    assert proposal.intrinsic_digest == lexicon_intrinsic_digest(plan.intrinsic_text)
    assert lexicon_intrinsic_digest("cooper netties") != lexicon_intrinsic_digest(
        "cooper nettie"
    )


def test_each_segment_is_matched_in_its_own_coordinates_with_siblings_as_context() -> None:
    provider = FakeProvider()
    proposer = LexiconProposer(lexicon_config())
    # An inline directive splits the payload into two directive segments.
    plan = plan_of("deploy on cap cooper netties")
    assert [segment.character_span for segment in plan.segments] == [(0, 9), (10, 24)]

    (proposal,) = proposer.propose(
        plan,
        snapshot_of(kubernetes()),
        (CAPTURED,),
        service=service_for(provider),
        proposal_id="lexicon:test:segments",
    )

    assert len(proposal.segments) == 2
    assert proposal.segments[0].is_empty
    (candidate,) = proposal.segments[1].applied
    # Raw-segment coordinates: the span starts at zero inside its segment.
    assert (candidate.start, candidate.end) == (0, 14)
    # The sibling segment reaches the sentence bucket as the rest of the
    # utterance; the captured text of the same sentence joins it there.
    assert set(candidate.context.sentence) >= {"deploy", "on", "cluster", "is"}


@pytest.mark.parametrize(
    ("config", "snapshot_entries", "load_error", "status"),
    [
        (lexicon_config(enabled=False), (kubernetes(),), False, "disabled"),
        (lexicon_config(), (), False, "empty"),
        (lexicon_config(), (kubernetes(),), True, "store_invalid"),
    ],
)
def test_short_circuit_statuses_skip_the_pass_for_every_context(
    config,
    snapshot_entries: tuple[VocabularyEntry, ...],
    load_error: bool,
    status: str,
) -> None:
    provider = FakeProvider()
    snapshot = snapshot_of(*snapshot_entries)
    if load_error:
        snapshot = replace(
            snapshot,
            vocabulary=(),
            load_errors=(
                LexiconLoadError(
                    "vocabulary", "vocabulary.json", "invalid", "ValueError: bad"
                ),
            ),
        )
    proposals = LexiconProposer(config).propose(
        plan_of("cooper netties"),
        snapshot,
        (CONTINUITY, CAPTURED),
        service=service_for(provider),
        proposal_id="lexicon:test:status",
    )

    assert [value.status for value in proposals] == [status, status]
    assert all(not value.segments for value in proposals)
    assert provider.batches == []
    if load_error:
        assert proposals[0].detail == "ValueError: bad"


def test_a_failed_or_missing_provider_is_provider_unavailable() -> None:
    class Broken(FakeProvider):
        def pronounce(self, words: Sequence[str]) -> tuple[Phones, ...]:
            self.batches.append(tuple(words))
            raise OSError("missing native DLL")

    proposer = LexiconProposer(lexicon_config())
    # No exact spelling of any entry, so nothing can match without phones.
    plan = plan_of("cube and eighties")
    snapshot = snapshot_of(kubernetes())
    broken = Broken()

    (failed,) = proposer.propose(
        plan, snapshot, (CAPTURED,), service=service_for(broken), proposal_id="p:1"
    )
    (missing,) = proposer.propose(
        plan, snapshot, (CAPTURED,), service=None, proposal_id="p:2"
    )

    assert (failed.status, missing.status) == ("provider_unavailable", "provider_unavailable")
    assert failed.detail == "OSError: missing native DLL"
    assert failed.intrinsic_digest == lexicon_intrinsic_digest(plan.intrinsic_text)


def test_an_unavailable_provider_still_matches_exact_spellings() -> None:
    # M132: unrelated phonetic entries must not cost an exact spelling its
    # match, so the pass degrades to exact routes instead of skipping.
    proposer = LexiconProposer(lexicon_config())
    plan = plan_of("cooper netties")

    (proposal,) = proposer.propose(
        plan, snapshot_of(kubernetes()), (CAPTURED,), service=None, proposal_id="p:3"
    )

    assert proposal.status == "ok"
    assert proposal.detail == "exact_only: no pronunciation service"
    assert proposal.phones_identity == ""
    (candidate,) = proposal.segments[0].candidates
    assert (candidate.written, candidate.p, candidate.heard_phones) == ("Kubernetes", 1.0, ())


def test_an_index_with_no_phones_never_calls_the_provider() -> None:
    # Exact spellings match without phones, so a vocabulary whose phones are
    # not generated yet still protects correctly written text.
    provider = FakeProvider()
    unpronounced = VocabularyEntry(
        id="v_kubernetes",
        written="Kubernetes",
        pronunciations=(Pronunciation("auto", "Kubernetes"),),
    )

    (proposal,) = LexiconProposer(lexicon_config()).propose(
        plan_of("deploy Kubernetes"),
        snapshot_of(unpronounced),
        (CAPTURED,),
        service=service_for(provider),
        proposal_id="lexicon:test:exact",
    )

    assert provider.batches == []
    assert proposal.status == "ok"
    (candidate,) = proposal.segments[0].applied
    assert candidate.no_op and candidate.heard == "Kubernetes"


def test_the_index_is_built_once_per_lexicon_generation() -> None:
    proposer = LexiconProposer(lexicon_config())
    first = snapshot_of(kubernetes())
    same = snapshot_of(kubernetes())
    other = snapshot_of(kubernetes(), entry("v_helm", "Helm", written_phones="helm"))

    index = proposer.index_for(first)

    assert proposer.index_for(same) is index
    assert proposer.index_for(other) is not index


def test_common_words_reach_the_scoring() -> None:
    # Identical phones to the heard "right", which is an ordinary word.
    wright = entry("v_wright", "Wright", written_phones="right")
    words = common("right")

    (proposal,) = LexiconProposer(lexicon_config(), common_words=words).propose(
        plan_of("turn right"),
        snapshot_of(wright),
        (CAPTURED,),
        service=service_for(FakeProvider()),
        proposal_id="lexicon:test:common",
    )

    (candidate,) = proposal.segments[0].candidates
    assert candidate.heard == "right"
    assert candidate.components.common_word_penalty > 0
    assert candidate.disposition == "common_word_guard"


def test_proposal_validation() -> None:
    proposal = skipped_proposal(
        "deadline_exceeded",
        proposal_id="lexicon:test:skip",
        intrinsic_text="hello",
        scoring_context=CAPTURED,
        elapsed_ms=50,
    )
    assert proposal.elapsed_ms == 50.0 and not proposal.is_ok
    with pytest.raises(ValueError, match="cannot be ok"):
        skipped_proposal(
            "ok", proposal_id="p", intrinsic_text="x", scoring_context=CAPTURED
        )
    ok = LexiconProposer(lexicon_config()).propose(
        plan_of("cooper netties"),
        snapshot_of(kubernetes()),
        (CAPTURED,),
        service=service_for(FakeProvider()),
        proposal_id="lexicon:test:ok",
    )[0]
    with pytest.raises(ValueError, match="only an ok"):
        replace(ok, status="worker_busy")
    with pytest.raises(ValueError, match="unknown lexicon proposal status"):
        replace(proposal, status="late")
    with pytest.raises(ValueError, match="elapsed_ms"):
        replace(proposal, elapsed_ms=-1.0)
    assert isinstance(ok, LexiconProposal)
