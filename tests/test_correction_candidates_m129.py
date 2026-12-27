# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Correction contracts, sources, replay casing, current controls and degradation."""

from dataclasses import replace

import pytest

from tests.m18_helpers import render_case
from tests.test_lexicon_matcher_m127 import common, entry, lexicon_config
from tests.test_lexicon_rendering_m128 import case_of, kubernetes, lexicon_of, literal, offer_only
from tests.test_render_replay_m128 import basis_of
from voice_muffin.lexicon.correction_candidates import (
    build_correction_candidates,
    case_pattern,
    correction_display,
)
from voice_muffin.lexicon.model import LearnedMatchEntry
from voice_muffin.lexicon.pronunciation_prep import PreparedPronunciations
from voice_muffin.lexicon.scoring import LexiconScoringContext
from voice_muffin.runtime.last_dictation import LastDictationLexiconEvidence
from voice_muffin.transcription.homophones import HomophoneCatalog

CATALOG = HomophoneCatalog((("right", "write"), ("principal", "principle")))
NO_PHONES = PreparedPronunciations(status="provider_unavailable")


def evidence_of(case):
    basis = basis_of(case)
    return LastDictationLexiconEvidence.from_render_basis(
        basis, source_utterance_id="m129", raw_tokens=("fixture",),
    )


def choices(text=None, *, case=None, **kwargs):
    evidence = evidence_of(case) if case else None
    defaults = {"snapshot": lexicon_of(), "context": LexiconScoringContext(), "pronunciations": NO_PHONES,
                "homophones": CATALOG, "config": lexicon_config(), "common_words": common()}
    defaults.update(kwargs)
    if evidence is not None:
        defaults.setdefault("evidence", evidence)
    return build_correction_candidates(text if text is not None else evidence.final_intrinsic_text, **defaults)


def test_text_only_homophones_keep_distinct_heard_and_context():
    result = choices("Write to the principle")
    assert result.replay_count == 0
    assert {c.resulting_text for c in result.candidates} == {"Right to the principle", "Write to the principal"}
    first, second = result.candidates
    assert (first.final_span, first.resulting_span, first.expected_visible, first.applied_text) == ((0, 5), (0, 5), "Write", "Right")
    # M132: the exact observed spelling is kept; the learned key folds it.
    assert (first.learning[0].heard, second.learning[0].heard) == ("Write", "principle")
    assert first.learning[0].heard_source == "observed"
    assert first.learning[0].context.near == ("to", "the", "principle")
    assert second.learning[0].context.near == ("write", "to", "the")
    assert all(c.applied_text_source == "case_pattern" for c in result.candidates)


@pytest.mark.parametrize(("visible", "written", "mode", "expected"), [
    ("PRINCIPLE", "principal", "normal", "PRINCIPAL"),
    ("Principle", "principal", "normal", "Principal"),
    ("principle", "Kubernetes", "normal", "Kubernetes"),
    ("PRINCIPLE", "Kubernetes", "literal", "Kubernetes"),
    ("A", "word", "normal", "Word"),
    ("iPhone", "Kubernetes", "normal", "Kubernetes"),
])
def test_case_pattern(visible, written, mode, expected):
    assert case_pattern(visible, written, mode) == expected


@pytest.mark.parametrize(("directives", "expected"), [
    (("all_caps_on",), "PRINCIPAL"), (("initial_caps_on",), "Principal"),
    (("no_caps_on",), "principal"), ((), "Principal"),
])
def test_catalog_replay_casing(directives, expected):
    result = choices(case=render_case("principle", directive_ids=directives))
    (candidate,) = result.candidates
    assert candidate.applied_text == expected
    assert candidate.applied_text_source == "replay"
    assert candidate.learning[0].heard == "principle"
    assert result.replay_count == 2


def test_retained_vocabulary_current_rename_delete_and_disable():
    old = offer_only(kubernetes())
    case = case_of("cooper netties", old)
    renamed = replace(old, written="Kube")
    result = choices(case=case, snapshot=lexicon_of(renamed))
    (candidate,) = result.candidates
    assert (candidate.applied_text, candidate.learning[0].target_id) == ("Kube", old.id)
    assert choices(case=case).candidates == ()
    disabled = LearnedMatchEntry("disable", "cooper netties", kind="vocabulary", vocabulary_id=old.id, override_disabled=True)
    assert choices(case=case, snapshot=lexicon_of(renamed), learned=(disabled,)).candidates == ()


def test_lower_replay_vs_authored_fallback_and_literal():
    for vocabulary, expected in [(offer_only(kubernetes()), "kubernetes"),
                                 (literal(offer_only(kubernetes())), "Kubernetes")]:
        result = choices(case=case_of("cooper netties", vocabulary, directive_ids=("no_caps_on",)),
                         snapshot=lexicon_of(vocabulary))
        assert result.candidates[0].applied_text == expected
    fallback = choices("cooper netties", snapshot=lexicon_of(offer_only(kubernetes())))
    assert fallback.candidates[0].applied_text == "Kubernetes"


def test_exact_learned_and_vocabulary_survive_missing_or_stale_phones():
    linked = LearnedMatchEntry("link", "cube", kind="vocabulary", vocabulary_id="v_kubernetes")
    own = LearnedMatchEntry("pair", "principle", "principal", heard_phones=("x",), phones_identity="old")
    for phones in (NO_PHONES, PreparedPronunciations({"cube": ("k",)}, "new")):
        result = choices("cube and principle", snapshot=lexicon_of(kubernetes()), learned=(linked, own),
                         pronunciations=phones, homophones=HomophoneCatalog())
        assert {c.kind for c in result.candidates} == {"vocabulary", "learned"}
        assert all(c.learning[0].heard in {"cube", "principle"} for c in result.candidates)
    assert choices("cube", learned=(linked,)).candidates == ()


def test_catalog_does_not_bypass_learned_disable_and_deduplicates_routes():
    pair = LearnedMatchEntry("pair", "principle", "principal")
    result = choices("principle", learned=(pair,))
    assert len(result.candidates) == 1
    assert "duplicate_result" in {e.reason for e in result.exclusions}
    assert choices("principle", learned=(replace(pair, override_disabled=True),)).candidates == ()


def test_mismatch_uses_text_only_sources():
    evidence = evidence_of(render_case("write"))
    result = choices("principle", evidence=evidence)
    assert result.replay_count == 0
    assert result.candidates[0].applied_text == "principal"
    assert result.exclusions[0].reason == "evidence_text_mismatch"


def test_repeated_words_deterministic_ties_and_display_keeps_replacement():
    result = choices("write write")
    assert [c.final_span for c in result.candidates] == [(0, 5), (6, 11)]
    assert result == choices("write write")
    candidate = choices("before cooper netties after", snapshot=lexicon_of(offer_only(kubernetes()))).candidates[0]
    display = correction_display(candidate, width=3)
    a, b = display.changed_span
    assert display.text[a:b] == "Kubernetes"
    assert display.source_span == candidate.resulting_span
    assert candidate.resulting_text == "before Kubernetes after"


def test_noop_untappable_and_spelling_changing_winner_near_miss_not_recovered():
    assert choices("Kubernetes", snapshot=lexicon_of(kubernetes())).candidates == ()
    result = choices("write\nprinciple")
    assert not result.candidates
    assert {e.reason for e in result.exclusions} == {"untappable"}
    winner = entry("winner", "Right", ("write", "write"), boost=2)
    loser = entry("loser", "Wright", ("write", "write"), auto_replace=False)
    case = case_of("write", winner, loser)
    result = choices(case=case, snapshot=lexicon_of(winner, loser), homophones=HomophoneCatalog())
    assert all(c.source_id != "loser" for c in result.candidates)


def test_eligible_literal_overlap_suppresses_and_adds_in_one_replay():
    winner = literal(entry("winner", "write"))
    loser = entry("loser", "right", ("write", "write"), auto_replace=False)
    case = case_of("write is here", winner, loser)
    evidence = evidence_of(case)
    assert evidence.final_intrinsic_text == "write is here"
    result = choices(case=case, snapshot=lexicon_of(winner, loser), homophones=HomophoneCatalog())
    candidate = next(c for c in result.candidates if c.source_id == "loser")
    assert (candidate.resulting_text, candidate.final_span, candidate.applied_text) == ("Right is here", (0, 5), "Right")
    assert candidate.suppressed == (evidence.provenance[0].decision_id,)
    assert result.replay_count == 3  # check, undo, combined suppress-and-add


def test_catalog_score_uses_shared_context_and_explicit_boost_without_fuzzy_penalties():
    from voice_muffin.core.config import LexiconScoringConfig
    from voice_muffin.lexicon.scoring import (
        ContextBuckets,
        LearnedEvidence,
        score_catalog_pair,
    )

    scoring = LexiconScoringConfig(context_min_support=2, context_weight_near=1,
                                   common_word_penalty=2, similarity_weight=0)
    # Evidence only (never selected), so no learned route competes with the catalog row.
    history = LearnedMatchEntry("pair", "principle", "principal", override_boost=0.5, was_selected=False,
                                evidence=LearnedEvidence(selected=3, rejected=3, near={"school": (3, 0)}))
    config = replace(lexicon_config(), scoring=scoring)
    result = choices("school principle", learned=(history,), config=config,
                     common_words=common("school", "principle"))
    expected = score_catalog_pair(buckets=ContextBuckets(near=("school",)), evidence=history.evidence,
                                  boost=0.5, scoring=scoring)
    assert expected.context > 0 and expected.boost == 0.5
    assert expected.similarity == expected.prior == expected.common_word_penalty == 0
    # No frequency list was passed, so the pair has no frequency term (M132B).
    assert (expected.frequency, expected.frequency_counts) == (0.0, None)
    assert result.candidates[0].resulting_text == "school principal"
    assert result.candidates[0].kind == "homophone"
    assert result.candidates[0].components == expected
    # Once chosen, the pair is a learned route, and that row wins even when the
    # catalog copy would score higher: catalog rows rank after every other kind.
    routed = choices("school principle", learned=(replace(history, was_selected=True),), config=config,
                     common_words=common("school", "principle"))
    assert routed.candidates[0].kind == "learned"
    assert routed.candidates[0].score < expected.score
    assert "duplicate_result" in {e.reason for e in routed.exclusions}
    neutral = choices("principle", config=replace(lexicon_config(), scoring=replace(scoring, offer_threshold=0.6)))
    # Catalog membership is independent of the fuzzy offer threshold; its own
    # bar is `chooser.min_catalog_score` (M132B, test_catalog_pairs_m132b.py).
    assert neutral.candidates[0].score < 0.6


def test_evidence_learning_preserves_recognized_spelling():
    vocabulary = offer_only(entry("target", "right", ("WRITE", "write")))
    result = choices(case=case_of("WRITE", vocabulary, directive_ids=("no_caps_on",)),
                     snapshot=lexicon_of(vocabulary), homophones=HomophoneCatalog())
    assert result.candidates[0].expected_visible == "write"
    assert result.candidates[0].learning[0].heard == "WRITE"
