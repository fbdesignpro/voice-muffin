# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The chooser's own match bar, catalog-last ranking, and neighbour suppression (2026-09-25)."""

from dataclasses import replace

from tests.test_correction_candidates_m129 import CATALOG, evidence_of
from tests.test_lexicon_matcher_m127 import common, lexicon_config
from tests.test_lexicon_rendering_m128 import case_of, lexicon_of
from voice_muffin.lexicon.correction_candidates import build_correction_candidates
from voice_muffin.lexicon.model import Pronunciation, VocabularyEntry
from voice_muffin.lexicon.pronunciation_prep import PreparedPronunciations
from voice_muffin.lexicon.scoring import LexiconScoringContext

# One phone per character, stamped with the identity the prepared phones carry,
# so the chooser's compatible index keeps the phones for fuzzy matching.
IDENTITY = "fake:1"
GRAFANA = VocabularyEntry(
    id="v_grafana", written="Grafana",
    pronunciations=(Pronunciation("auto", "Grafana", phones=tuple("grafana"), identity=IDENTITY),),
)


def prepared(text: str) -> PreparedPronunciations:
    return PreparedPronunciations({word: tuple(word) for word in text.lower().split()}, IDENTITY)


def chooser(text: str, *, min_match_score: float | None = None, **kwargs):  # type: ignore[no-untyped-def]
    config = lexicon_config()
    if min_match_score is not None:
        config = replace(config, chooser=replace(config.chooser, min_match_score=min_match_score))
    arguments = {
        "snapshot": lexicon_of(GRAFANA), "context": LexiconScoringContext(),
        "pronunciations": prepared(text), "homophones": CATALOG, "config": config,
        "common_words": common(),
    }
    arguments.update(kwargs)
    return build_correction_candidates(text, **arguments)


def test_a_one_phone_miss_on_a_short_word_is_listed_below_the_dictation_offer_bar() -> None:
    # "grafona" is one phone from the 7-phone "grafana": p = 6/7 scores about
    # 0.15, under offer_threshold (0.35) and over the chooser's own bar.
    listed = chooser("open grafona now", min_match_score=0.05)
    (row,) = listed.candidates
    assert (row.kind, row.resulting_text) == ("vocabulary", "open Grafana now")
    assert 0.05 <= row.score < lexicon_config().scoring.offer_threshold

    hidden = chooser("open grafona now", min_match_score=0.35)
    assert hidden.candidates == ()
    assert [e.reason for e in hidden.exclusions] == ["below_offer"]


def test_the_lower_of_the_two_bars_applies() -> None:
    # A chooser bar above offer_threshold never hides what dictation retained.
    config = lexicon_config()
    raised = replace(config, scoring=replace(config.scoring, offer_threshold=0.1),
                     chooser=replace(config.chooser, min_match_score=0.3))
    (row,) = chooser("open grafona now", config=raised).candidates
    assert row.source_id == "v_grafana"


def test_vocabulary_rows_rank_above_catalog_pairs_whatever_their_score() -> None:
    result = chooser("write grafona now", min_match_score=0.05)
    kinds = [(row.kind, row.resulting_text) for row in result.candidates]
    assert kinds == [("vocabulary", "write Grafana now"), ("homophone", "right grafona now")]
    vocabulary, catalog = result.candidates
    assert vocabulary.score < catalog.score

    # Switched off, every row sorts by score alone and the catalog pair leads.
    config = lexicon_config()
    by_score = chooser("write grafona now", min_match_score=0.05,
                       config=replace(config, chooser=replace(config.chooser, min_match_score=0.05,
                                                              catalog_last=False)))
    assert [row.kind for row in by_score.candidates] == ["homophone", "vocabulary"]


def test_a_weaker_neighbouring_span_of_the_same_entry_is_suppressed() -> None:
    # "grafana a" is one phone off and overlaps the exact "grafana": it would
    # list a row that swallows the next word.
    result = chooser("open grafana a lot", min_match_score=0.05)
    assert [row.resulting_text for row in result.candidates] == ["open Grafana a lot"]
    (excluded,) = [e for e in result.exclusions if e.reason == "weaker_overlap"]
    assert (excluded.source_id, excluded.final_span) == ("v_grafana", (5, 14))


def test_the_record_path_lists_the_band_through_replay_without_changing_retention() -> None:
    case = case_of("open grafona now", GRAFANA)
    evidence = evidence_of(case)
    # Dictation keeps offer_threshold: the weak match is not retained evidence.
    assert evidence.near_misses == ()
    result = chooser(evidence.final_intrinsic_text, evidence=evidence, min_match_score=0.05)
    (row,) = result.candidates
    assert (row.kind, row.source_id, row.applied_text_source) == ("vocabulary", "v_grafana", "replay")
    assert row.resulting_text == "Open Grafana now"
    assert row.learning[0].heard_source == "recognition"
