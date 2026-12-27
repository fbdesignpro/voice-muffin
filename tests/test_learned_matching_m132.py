# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M132 learned matching: selection-gated routes, the shared correction index, stopwords."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from tests.m18_helpers import render_case
from tests.test_lexicon_matcher_m127 import common, entry, lexicon_config, phones_of, snapshot_of
from voice_muffin.core.config import LexiconLearningConfig, LexiconScoringConfig
from voice_muffin.lexicon.common_words import WordList
from voice_muffin.lexicon.correction_candidates import build_correction_candidates
from voice_muffin.lexicon.learning import LearningIdentity, OfferRow, ResolvedOffer
from voice_muffin.lexicon.matcher import (
    build_lexicon_index,
    compatible_index,
    match_segment,
    phones_current,
)
from voice_muffin.lexicon.model import LearnedMatchEntry, Pronunciation
from voice_muffin.lexicon.pronunciation_prep import PreparedPronunciations
from voice_muffin.lexicon.proposal import LexiconProposer
from voice_muffin.lexicon.scoring import ContextBuckets, LearnedEvidence, LexiconScoringContext
from voice_muffin.lexicon.store import LexiconStore
from voice_muffin.transcription.homophones import HomophoneCatalog

CATALOG = HomophoneCatalog((("right", "write"),))
FIXED = datetime(2026, 9, 24, 12, 0, tzinfo=UTC)
STOP = WordList(locale="en-US", words=frozenset({"the", "a", "to"}))
_DISPOSITION_RANK = {
    "applied": 0, "near_miss": 1, "offer_only_entry": 1, "offer_only_global": 1,
    "common_word_guard": 1, "lost_overlap": 1, "below_offer": 2, "fuzzy_too_short": 3,
    "suppressed_by_learned_disable": 3,
}


def zork() -> object:
    # Ten phones; "zork" is heard with one substitution, so p = 0.9, which the
    # shipped weights score at exactly 0.5: an offer, not an application.
    return entry("v_zork", "Zorkington", ("zorkington", "abcdefghij"))


HEARD_PHONES = phones_of(zork="abcdefghiX")


def linked_zork(**changes: object) -> LearnedMatchEntry:
    base = LearnedMatchEntry(
        id="lc_zork", heard="zork", replacement="Zorkington", kind="vocabulary",
        vocabulary_id="v_zork", heard_phones=tuple("abcdefghiX"), phones_identity="fake:1",
        evidence=LearnedEvidence(rejected=1), was_selected=False,
    )
    return replace(base, **changes)  # type: ignore[arg-type]


def zork_candidate(learned: tuple[LearnedMatchEntry, ...]) -> object:
    snapshot = snapshot_of(zork())  # type: ignore[arg-type]
    result = match_segment(
        "zork", build_lexicon_index(snapshot, learned), HEARD_PHONES,
        config=lexicon_config(), common_words=common(), phones_identity="fake:1",
    )
    (candidate,) = result.candidates
    return candidate


def test_a_rejection_never_promotes_a_fuzzy_vocabulary_alternative() -> None:
    before = zork_candidate(())
    after = zork_candidate((linked_zork(),))
    assert before.score == 0.5  # type: ignore[attr-defined]
    # Evidence only: matched through the entry's own route, with the prior.
    assert after.matched_source != "learned"  # type: ignore[attr-defined]
    assert after.learned_id == "lc_zork"  # type: ignore[attr-defined]
    assert after.score <= before.score  # type: ignore[attr-defined]
    assert (
        _DISPOSITION_RANK[after.disposition]  # type: ignore[attr-defined]
        >= _DISPOSITION_RANK[before.disposition]  # type: ignore[attr-defined]
    )


def test_the_same_entry_gains_its_routes_on_first_selection() -> None:
    chosen = linked_zork(evidence=LearnedEvidence(selected=1, rejected=1), was_selected=True)
    candidate = zork_candidate((chosen,))
    assert candidate.matched_source == "learned"  # type: ignore[attr-defined]
    assert candidate.p == 1.0  # type: ignore[attr-defined]


def test_a_disabled_never_selected_entry_still_reports_its_suppression() -> None:
    disabled = linked_zork(override_disabled=True, heard_phones=(), phones_identity="")
    candidate = zork_candidate((disabled,))
    assert candidate.disposition == "suppressed_by_learned_disable"  # type: ignore[attr-defined]


def _homophone(**changes: object) -> LearnedMatchEntry:
    base = LearnedMatchEntry(
        id="lc_write", heard="write", replacement="right", kind="homophone",
        evidence=LearnedEvidence(rejected=1), was_selected=False,
    )
    return replace(base, **changes)  # type: ignore[arg-type]


def test_a_rejected_catalog_homophone_is_no_route_and_never_scores_higher() -> None:
    snapshot = snapshot_of()
    proposer = LexiconProposer(lexicon_config())
    rejected = replace(snapshot, learned=(_homophone(),))
    # Not a target: the learned-only short circuit sees nothing to match.
    assert proposer.short_circuit(rejected) == ("empty", "")
    assert build_lexicon_index(rejected).targets == ()
    kwargs = {
        "context": LexiconScoringContext(), "pronunciations": PreparedPronunciations(status="provider_unavailable"),
        "homophones": CATALOG, "config": lexicon_config(), "common_words": common("write", "right"),
    }
    neutral = build_correction_candidates("write", snapshot=snapshot, **kwargs)  # type: ignore[arg-type]
    after = build_correction_candidates("write", snapshot=rejected, **kwargs)  # type: ignore[arg-type]
    (plain,) = neutral.candidates
    (learned,) = after.candidates
    assert plain.score == 0.5
    assert learned.score <= plain.score
    assert learned.kind == "homophone"


def test_a_selected_homophone_is_a_route_again() -> None:
    selected = replace(snapshot_of(), learned=(_homophone(was_selected=True, evidence=LearnedEvidence(selected=1)),))
    assert LexiconProposer(lexicon_config()).short_circuit(selected) is None
    (target,) = build_lexicon_index(selected).targets
    assert target.entry_id == "lc_write"


def test_counting_basis_reset_keeps_chosen_routes_and_evidence_only_entries(tmp_path: Path) -> None:
    def store(stop: WordList) -> LexiconStore:
        return LexiconStore(data_dir=tmp_path, locale="en-US", config=lexicon_config(), stopwords=stop, clock=lambda: FIXED)

    first = store(STOP)
    chosen = LearningIdentity("write", (), "", "homophone", "right", "right", (0, 5), ContextBuckets(), 0)
    rejected = LearningIdentity("write", (), "", "homophone", "rite", "rite", (0, 5), ContextBuckets(), 0)
    first.apply_correction(ResolvedOffer(
        "o", "u", (OfferRow("homophone", (0, 5), (chosen,)), OfferRow("homophone", (0, 5), (rejected,))),
        "chosen", chosen_indices=(0,), mutation_success=True,
    ))
    assert first.close(5)
    reset = store(WordList(locale="en-US", words=frozenset({"other"})))
    assert reset.load_findings().reset_fields == ("stopwords",)
    routes = {entry.replacement: entry.is_route for entry in reset.snapshot().learned}
    assert routes == {"right": True, "rite": False}


# -- context-specific automatic application ------------------------------------


def _selections(
    tmp_path: Path, rounds: int, near: tuple[str, ...], *, min_context_events: int = 3,
) -> LexiconStore:
    config = lexicon_config(
        scoring=LexiconScoringConfig(
            # Explicit fixture weights: the test proves these thresholds are met,
            # not that some number of choices happens to suffice.
            apply_threshold=0.85, offer_threshold=0.35, similarity_weight=4.0,
            common_word_penalty=3.0, context_smoothing=0.5, context_min_support=2,
            context_weight_near=1.0, context_clip=3.0,
        ),
        learning=LexiconLearningConfig(homophone_min_context_events=min_context_events),
    )
    store = LexiconStore(data_dir=tmp_path, locale="en-US", config=config, stopwords=STOP, clock=lambda: FIXED)
    identity = LearningIdentity("write", (), "", "homophone", "right", "right", (2, 7), ContextBuckets(near=near), 0)
    for index in range(rounds):
        store.apply_correction(ResolvedOffer(
            f"o{index}", "u", (OfferRow("homophone", (2, 7), (identity,)),),
            "chosen", chosen_indices=(0,), mutation_success=True,
        ))
    return store


def _write_candidate(store: LexiconStore, text: str) -> object:
    result = match_segment(
        text, build_lexicon_index(store.snapshot()), {},
        config=store.config, common_words=common("i", "write", "right", "a", "note", "code"),
        stopwords=STOP.words,
    )
    return next(candidate for candidate in result.candidates if candidate.heard == "write")


def test_a_homophone_auto_applies_only_where_its_context_was_learned(tmp_path: Path) -> None:
    scoring = lexicon_config().scoring
    two = _selections(tmp_path / "two", 2, ("note",))
    held = _write_candidate(two, "I write a note")
    # Two selections: support 2 is below the three-event homophone floor.
    assert held.components.context_support < 3  # type: ignore[attr-defined]
    assert held.disposition == "offer_only_entry"  # type: ignore[attr-defined]

    three = _selections(tmp_path / "three", 3, ("note",))
    applied = _write_candidate(three, "I write a note")
    parts = applied.components  # type: ignore[attr-defined]
    assert parts.context > 0 and parts.context_support >= 3
    assert parts.common_word_penalty > 0  # "write" is ordinary, and still applies
    assert parts.score >= scoring.apply_threshold
    assert applied.disposition == "applied"  # type: ignore[attr-defined]

    elsewhere = _write_candidate(three, "I write code")
    assert elsewhere.components.context == 0  # type: ignore[attr-defined]
    assert elsewhere.disposition == "offer_only_entry"  # type: ignore[attr-defined]


def test_the_homophone_context_floor_is_the_configured_one(tmp_path: Path) -> None:
    # Lowered, two selections behind "note" suffice; raised, three no longer do.
    lowered = _selections(tmp_path / "low", 2, ("note",), min_context_events=2)
    assert _write_candidate(lowered, "I write a note").disposition == "applied"  # type: ignore[attr-defined]
    raised = _selections(tmp_path / "high", 3, ("note",), min_context_events=4)
    assert _write_candidate(raised, "I write a note").disposition == "offer_only_entry"  # type: ignore[attr-defined]


# -- the shared correction index ---------------------------------------------


def stale_entry() -> object:
    return entry("v_kube", "Kubernetes", ("cooper netties", "kupernetis"))


def test_the_memo_equals_a_synchronous_build_and_is_the_shared_index_when_current() -> None:
    kube = replace(
        stale_entry(),  # type: ignore[type-var]
        pronunciations=(Pronunciation("sounds_like", "cooper netties", tuple("kupernetis"), "fake:2"),),
    )
    snapshot = snapshot_of(kube)
    proposer = LexiconProposer(lexicon_config())
    assert proposer.correction_index(snapshot, "fake:2") is None
    memo = proposer.fill_correction_index(snapshot, "fake:2")
    # Everything already carries the live identity: the proposal index itself.
    assert memo is proposer.index_for(snapshot)
    assert proposer.correction_index(snapshot, "fake:2") is memo
    assert memo == compatible_index(snapshot, (), "fake:2")
    # A different or empty identity is a miss; the engine builds its own.
    assert proposer.correction_index(snapshot, "fake:3") is None
    assert proposer.correction_index(snapshot, "") is None


def test_stale_phones_take_the_filtered_build_and_equal_the_old_engine_result() -> None:
    kube = replace(
        stale_entry(),  # type: ignore[type-var]
        pronunciations=(Pronunciation("sounds_like", "cooper netties", tuple("kupernetis"), "fake:1"),),
    )
    snapshot = snapshot_of(kube)
    assert not phones_current(snapshot, (), "fake:2")
    proposer = LexiconProposer(lexicon_config())
    memo = proposer.fill_correction_index(snapshot, "fake:2")
    assert memo is not proposer.index_for(snapshot)
    assert memo == compatible_index(snapshot, (), "fake:2")
    assert memo.pronunciation_strings == ()
    prepared = PreparedPronunciations({"cooper": tuple("kuper"), "netties": tuple("netis")}, "fake:2")
    kwargs = {
        "snapshot": snapshot, "context": LexiconScoringContext(), "pronunciations": prepared,
        "homophones": CATALOG, "config": lexicon_config(), "common_words": common(),
    }
    assert build_correction_candidates("cooper netties", index=memo, **kwargs) == build_correction_candidates(  # type: ignore[arg-type]
        "cooper netties", **kwargs  # type: ignore[arg-type]
    )


# -- stopwords agree everywhere ----------------------------------------------


def test_stopwords_and_apostrophes_agree_between_proposals_and_correct_that() -> None:
    principal = LearnedMatchEntry(
        id="lc_principal", heard="principle", replacement="principal", kind="homophone",
        evidence=LearnedEvidence(selected=3), was_selected=True,
    )
    plan = render_case("the principle don\u2019t school").plan
    snapshot = replace(snapshot_of(), learned=(principal,))
    proposer = LexiconProposer(lexicon_config(), stopwords=frozenset({"the", "don't"}))
    captured = LexiconScoringContext.bounded("at a school. we saw ", "", "captured")
    continuity = LexiconScoringContext.bounded("the old ", "", "continuity")
    proposals = proposer.propose(plan, snapshot, (captured, continuity), service=None, proposal_id="p")
    buckets = [proposal.segments[0].candidates[0].context for proposal in proposals]
    for bucket in buckets:
        words = (*bucket.near, *bucket.sentence, *bucket.far)
        assert "the" not in words and "don't" not in words and "don\u2019t" not in words
    engine = build_correction_candidates(
        "the principle don\u2019t school", snapshot=snapshot, context=captured,
        pronunciations=PreparedPronunciations(status="provider_unavailable"),
        homophones=HomophoneCatalog((("principal", "principle"),)), config=lexicon_config(),
        common_words=common(), stopwords=frozenset({"the", "don't"}),
    )
    learned_rows = [candidate for candidate in engine.candidates if candidate.kind == "learned"]
    assert learned_rows
    assert learned_rows[0].learning[0].context == buckets[0]
