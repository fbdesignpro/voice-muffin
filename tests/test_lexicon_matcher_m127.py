# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M127: the pure phonetic matcher, its scoring formula, and the quality gate."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from voice_muffin.core.config import (
    LexiconChooserConfig,
    LexiconConfig,
    LexiconGateConfig,
    LexiconScoringConfig,
    LexiconSoundAlikesConfig,
    load_config_text,
)
from voice_muffin.devtools.benchmark_phonetics import (
    LEXICON_BENCHMARK_UTTERANCE,
    ExpectedReplacement,
    GateOutcome,
    _synthetic_learned,
    _synthetic_snapshot,
    load_gate_corpus,
    measure_gate,
    run_gate,
)
from voice_muffin.devtools.benchmark_phonetics import (
    main as benchmark_main,
)
from voice_muffin.lexicon.common_words import (
    WORD_LIST_MAX_WORD_CHARS,
    WordList,
    empty_word_list,
    parse_word_list,
)
from voice_muffin.lexicon.matcher import (
    LexiconCandidate,
    LexiconIndex,
    build_lexicon_index,
    build_span_matches,
    match_segment,
    score_span_matches,
    spelling_key,
)
from voice_muffin.lexicon.model import (
    LearnedMatchEntry,
    LexiconSnapshot,
    Pronunciation,
    VocabularyEntry,
    lexicon_generation_for,
)
from voice_muffin.lexicon.scoring import (
    LEXICON_CONTEXT_MAX_CHARS,
    ContextBuckets,
    LearnedEvidence,
    LexiconScoringContext,
    context_buckets_for,
    context_contributions,
    score_candidate,
)
from voice_muffin.lexicon.storage import vocabulary_to_data, write_json_document
from voice_muffin.phonetics.config import PhoneticsConfig
from voice_muffin.phonetics.matching import lexical_words
from voice_muffin.phonetics.pronunciation import Phones, PronunciationService

# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


def test_ordinary_matcher_sources_do_not_include_catalog_homophones() -> None:
    vocabulary = entry("v_word", "word", ("heard", "heard"))
    snapshot = LexiconSnapshot("en-US", lexicon_generation_for(locale="en-US", vocabulary=(vocabulary,), replacements=()), (vocabulary,))
    index = build_lexicon_index(snapshot, (LearnedMatchEntry("pair", "write", "right"),))
    assert {target.entry_source for target in index.targets} == {"vocabulary", "learned"}


def entry(
    entry_id: str,
    written: str,
    *sounds_like: tuple[str, str],
    boost: float = 0.0,
    auto_replace: bool = True,
    written_phones: str = "",
) -> VocabularyEntry:
    """A vocabulary entry whose phones are spelled out, so no provider is needed."""

    pronunciations = [
        Pronunciation("auto", written, phones=tuple(written_phones))
        if written_phones
        else Pronunciation("auto", written)
    ]
    pronunciations.extend(
        Pronunciation("sounds_like", spelling, phones=tuple(phones))
        for spelling, phones in sounds_like
    )
    return VocabularyEntry(
        id=entry_id,
        written=written,
        boost=boost,
        auto_replace=auto_replace,
        pronunciations=tuple(pronunciations),
    )


def snapshot_of(*entries: VocabularyEntry) -> LexiconSnapshot:
    return LexiconSnapshot(
        locale="en-US",
        generation=lexicon_generation_for(
            locale="en-US", vocabulary=entries, replacements=()
        ),
        vocabulary=entries,
    )


def index_of(
    *entries: VocabularyEntry,
    learned: Sequence[LearnedMatchEntry] = (),
) -> LexiconIndex:
    return build_lexicon_index(snapshot_of(*entries), learned)


def phones_of(**words: str) -> dict[str, Phones]:
    """Map each word to one phone per character of the given string."""

    return {word: tuple(value) for word, value in words.items()}


def common(*words: str) -> WordList:
    return WordList(locale="en-US", words=frozenset(words))


def lexicon_config(**overrides: object) -> LexiconConfig:
    # The engine tests built on this helper cover the numbered list; pinned so
    # the M132D column-view default leaves them unchanged.
    overrides.setdefault("chooser", LexiconChooserConfig(column_view=False))
    # M200's sound-alike sources likewise; their own tests switch them on.
    overrides.setdefault("sound_alikes", LexiconSoundAlikesConfig(enabled=False))
    scoring = overrides.pop("scoring", None)
    config = LexiconConfig(**overrides)  # type: ignore[arg-type]
    if scoring is not None:
        config = replace(config, scoring=scoring)
    return config


def dispositions(candidates: Sequence[LexiconCandidate]) -> dict[str, str]:
    return {value.entry_id: value.disposition for value in candidates}


class FakeProvider:
    """One phone per character; records every batch so call counts can be asserted."""

    identity = "fake:1"

    def __init__(self) -> None:
        self.batches: list[tuple[str, ...]] = []

    def pronounce(self, words: Sequence[str]) -> tuple[Phones, ...]:
        self.batches.append(tuple(words))
        return tuple(tuple(word.replace(" ", "")) for word in words)


# ---------------------------------------------------------------------------
# Scoring formula
# ---------------------------------------------------------------------------


def test_the_formula_reproduces_every_calibration_point_in_the_plan() -> None:
    # The plan states four worked values for the shipped constants. They are the
    # contract the weights were chosen against, so a drift in either the formula
    # or the defaults has to show up here.
    scoring = LexiconScoringConfig()
    words = common("write")
    assert round(score_candidate(p=1.0, scoring=scoring).score, 2) == 0.98
    assert round(score_candidate(p=0.90, scoring=scoring).score, 2) == 0.50
    penalised = score_candidate(
        p=1.0, heard_words=("write",), common_words=words, scoring=scoring
    )
    assert round(penalised.score, 2) == 0.73
    learned = score_candidate(
        p=1.0,
        heard_words=("write",),
        common_words=words,
        evidence=LearnedEvidence(selected=2, rejected=0),
        scoring=scoring,
    )
    assert round(learned.score, 2) == 0.89


def test_the_components_add_up_to_the_score_they_report() -> None:
    scoring = LexiconScoringConfig()
    parts = score_candidate(
        p=0.95,
        boost=0.5,
        heard_words=("alpha",),
        common_words=common("alpha"),
        scoring=scoring,
    )
    expected = (
        scoring.similarity_weight * parts.similarity
        + parts.prior
        + parts.context
        + parts.boost
        + parts.frequency
        - parts.common_word_penalty
    )
    assert parts.z == pytest.approx(expected)
    # The frequency term belongs to catalog pairs (M132B); a matcher score
    # never has one.
    assert (parts.frequency, parts.frequency_counts) == (0.0, None)
    assert parts.common_word_penalty == scoring.common_word_penalty
    assert parts.score_without_common_word_penalty > parts.score


def test_a_word_seen_equally_often_in_both_outcomes_cancels_itself_out() -> None:
    # The self-cancelling property is why a stop list is only needed to bound
    # storage, not to keep function words from dominating the context term.
    scoring = LexiconScoringConfig()
    evidence = LearnedEvidence(
        selected=4, rejected=4, near={"the": (4, 4)}
    )
    parts = score_candidate(
        p=1.0,
        buckets=ContextBuckets(near=("the",)),
        evidence=evidence,
        scoring=scoring,
    )
    assert parts.context == pytest.approx(0.0)


def test_a_context_word_below_the_support_floor_is_ignored() -> None:
    scoring = LexiconScoringConfig()
    evidence = LearnedEvidence(selected=3, rejected=1, near={"cluster": (1, 0)})
    assert scoring.context_min_support == 2
    parts = score_candidate(
        p=1.0,
        buckets=ContextBuckets(near=("cluster",)),
        evidence=evidence,
        scoring=scoring,
    )
    assert parts.context == 0.0


def test_the_context_term_is_clipped_in_both_directions() -> None:
    # Every word counted, so the total reaches the clip rather than the per-bucket limit.
    scoring = LexiconScoringConfig(context_top_words=64)
    supportive = {f"w{index}": (20, 0) for index in range(40)}
    parts = score_candidate(
        p=1.0,
        buckets=ContextBuckets(near=tuple(supportive)),
        evidence=LearnedEvidence(selected=20, rejected=0, near=supportive),
        scoring=scoring,
    )
    assert parts.context == pytest.approx(scoring.context_clip)
    hostile = {f"w{index}": (0, 20) for index in range(40)}
    against = score_candidate(
        p=1.0,
        buckets=ContextBuckets(near=tuple(hostile)),
        evidence=LearnedEvidence(selected=0, rejected=20, near=hostile),
        scoring=scoring,
    )
    assert against.context == pytest.approx(-scoring.context_clip)


def test_a_bucket_counts_only_its_strongest_words_for_and_against() -> None:
    # One document's words co-occur in every event there; fifteen of them must
    # not add up to fifteen votes (M132 smoke, 2026-09-25).
    scoring = LexiconScoringConfig(context_top_words=2, context_weight_far=1.0)
    far = {f"doc{index}": (3, 0) for index in range(15)}
    far.update({"strong": (6, 0), "against": (0, 6), "weak_against": (0, 3), "odd": (0, 2)})
    evidence = LearnedEvidence(selected=6, rejected=6, far=far)
    buckets = ContextBuckets(far=tuple(far))

    rows = {value.word: value for value in context_contributions(buckets, evidence, scoring)}
    counted = {word for word, value in rows.items() if value.counted}
    supporting = sorted((v for v in rows.values() if v.llr > 0), key=lambda v: (-v.llr, v.word))
    opposing = sorted((v for v in rows.values() if v.llr < 0), key=lambda v: (v.llr, v.word))
    assert counted == {v.word for v in supporting[:2]} | {v.word for v in opposing[:2]}
    assert "strong" in counted and "against" in counted and "odd" not in counted

    parts = score_candidate(p=1.0, buckets=buckets, evidence=evidence, scoring=scoring)
    assert parts.context == pytest.approx(sum(rows[word].llr for word in counted))
    unlimited = score_candidate(
        p=1.0, buckets=buckets, evidence=evidence,
        scoring=LexiconScoringConfig(context_top_words=64, context_weight_far=1.0),
    )
    assert unlimited.context > parts.context


@pytest.mark.parametrize("smoothing", [1.0, 4.0])
def test_the_prior_uses_the_configured_smoothing(smoothing: float) -> None:
    scoring = LexiconScoringConfig(prior_smoothing=smoothing)
    parts = score_candidate(
        p=1.0, evidence=LearnedEvidence(selected=3, rejected=1), scoring=scoring,
    )
    assert parts.prior == pytest.approx(math.log((3 + smoothing) / (1 + smoothing)))


def test_context_support_comes_only_from_counted_words() -> None:
    # A dropped word may carry more selected events than the counted ones; it
    # must not qualify a homophone for automatic use
    # ([lexicon.learning] homophone_min_context_events).
    scoring = LexiconScoringConfig(context_top_words=1)
    near = {"sharp": (3, 0), "busy": (5, 2)}
    evidence = LearnedEvidence(selected=5, rejected=2, near=near)
    rows = {value.word: value for value in context_contributions(ContextBuckets(near=tuple(near)), evidence, scoring)}
    assert rows["sharp"].llr > rows["busy"].llr > 0
    parts = score_candidate(p=1.0, buckets=ContextBuckets(near=tuple(near)), evidence=evidence, scoring=scoring)
    assert parts.context_support == 3


# ---------------------------------------------------------------------------
# Scoring context and buckets
# ---------------------------------------------------------------------------


def test_a_scoring_context_with_no_source_may_carry_no_text() -> None:
    assert LexiconScoringContext().is_empty
    with pytest.raises(ValueError, match="no source must carry no text"):
        LexiconScoringContext(before_text="hello", source="none")


def test_an_oversized_scoring_context_is_refused_but_bounded_keeps_the_nearest_text() -> None:
    oversized = "x" * (LEXICON_CONTEXT_MAX_CHARS + 10)
    with pytest.raises(ValueError, match="exceeds"):
        LexiconScoringContext(before_text=oversized, source="captured")
    bounded = LexiconScoringContext.bounded(
        oversized + "near", "far" + oversized, "captured"
    )
    assert len(bounded.before_text) == LEXICON_CONTEXT_MAX_CHARS
    assert bounded.before_text.endswith("near")
    assert bounded.after_text.startswith("far")


def test_bounded_accepts_the_short_context_the_live_path_actually_supplies() -> None:
    # The effective insertion context is capped at 256 characters upstream, so
    # the bound is a ceiling the live path never reaches.
    bounded = LexiconScoringContext.bounded("a short left context", "", "continuity")
    assert bounded.before_text == "a short left context"
    assert bounded.source == "continuity"


def test_buckets_split_the_utterance_by_distance_from_this_span() -> None:
    scoring = LexiconScoringConfig()
    text = "alpha beta gamma delta epsilon zeta eta"
    words = lexical_words(text)
    buckets = context_buckets_for(
        segment_words=words,
        token_start=3,
        token_end=4,
        scoring=scoring,
    )
    # near_window_tokens is 3, so three tokens either side of "delta".
    assert buckets.near == ("alpha", "beta", "gamma", "epsilon", "zeta", "eta")
    assert buckets.sentence == ()
    assert buckets.far == ()


def test_captured_text_fills_the_sentence_and_far_buckets() -> None:
    scoring = LexiconScoringConfig()
    text = "delta"
    buckets = context_buckets_for(
        segment_words=lexical_words(text),
        token_start=0,
        token_end=1,
        context=LexiconScoringContext(
            before_text="An earlier sentence entirely. This one is current",
            after_text="and continues here. Then a later one.",
            source="captured",
        ),
        scoring=scoring,
    )
    assert "current" in buckets.sentence
    assert "continues" in buckets.sentence
    assert "earlier" in buckets.far
    # A sentence beyond the caret's own is not "same sentence" on either side.
    assert "later" not in buckets.sentence


def test_other_segments_of_the_same_utterance_reach_the_sentence_bucket() -> None:
    # The matcher sees one directive segment at a time, so the utterance's other
    # segments arrive as plain neighbour text; without them the "rest of the
    # utterance" half of the sentence bucket would silently be empty.
    buckets = context_buckets_for(
        segment_words=lexical_words("delta"),
        token_start=0,
        token_end=1,
        utterance_before="promote the build",
        utterance_after="to production",
        scoring=LexiconScoringConfig(),
    )
    assert set(buckets.sentence) == {"promote", "the", "build", "to", "production"}


def test_a_repeated_context_word_counts_once() -> None:
    # Learned counts record whether a word was present in an event, so a word
    # said three times is one piece of evidence; tripling it once lifted a
    # candidate from 0.833 past the apply threshold with no new support.
    assert ContextBuckets(near=("deploy", "it", "deploy")).near == ("deploy", "it")
    evidence = LearnedEvidence(selected=6, rejected=1, near={"deploy": (5, 0)})
    index = index_of(
        entry("v_kub", "Kubernetes"),
        learned=(linked(evidence=evidence),),
    )
    once = match_segment(
        "deploy cooper netties", index, {}, config=lexicon_config()
    ).candidates[0]
    thrice = match_segment(
        "deploy deploy deploy cooper netties", index, {}, config=lexicon_config()
    ).candidates[0]
    assert once.components.context > 0
    assert thrice.components.context == pytest.approx(once.components.context)


def test_a_stop_list_removes_words_from_every_bucket() -> None:
    buckets = context_buckets_for(
        segment_words=lexical_words("alpha the beta"),
        token_start=2,
        token_end=3,
        scoring=LexiconScoringConfig(),
        stopwords=frozenset({"the"}),
    )
    assert "the" not in buckets.near


# ---------------------------------------------------------------------------
# Matching: spans, exact spellings, and barriers
# ---------------------------------------------------------------------------


def test_an_exact_spelling_matches_without_any_phones_at_all() -> None:
    # The no-phones path is what keeps the vocabulary working when the
    # pronunciation provider is unavailable.
    index = index_of(entry("v_kub", "Kubernetes", ("cooper netties", "kupnetiz")))
    result = match_segment(
        "deploy to cooper netties now", index, {}, config=lexicon_config()
    )
    applied = result.applied
    assert len(applied) == 1
    assert applied[0].heard == "cooper netties"
    assert applied[0].written == "Kubernetes"
    assert applied[0].p == 1.0
    assert applied[0].heard_phones == ()


def test_the_exact_shortcut_never_calls_the_pronunciation_provider() -> None:
    provider = FakeProvider()
    service = PronunciationService(PhoneticsConfig(), provider=provider)
    index = index_of(entry("v_kub", "Kubernetes", ("cooper netties", "kupnetiz")))
    result = match_segment(
        "cooper netties", index, {}, config=lexicon_config()
    )
    assert result.applied[0].entry_id == "v_kub"
    assert provider.batches == []
    assert service.failure is None


def test_a_span_already_written_correctly_is_a_no_op_decision() -> None:
    # A no-op still has to be a decision, so the renderer can apply the entry's
    # literal capitalization to text that already reads correctly.
    index = index_of(
        replace(
            entry("v_kub", "Kubernetes"),
            capitalization="literal",
        )
    )
    result = match_segment("we run Kubernetes here", index, {}, config=lexicon_config())
    applied = result.applied
    assert len(applied) == 1
    assert applied[0].no_op is True
    assert applied[0].capitalization == "literal"
    assert applied[0].heard == applied[0].written


def cpp_entry() -> VocabularyEntry:
    return replace(entry("v_cpp", "C++"), capitalization="literal")


def test_an_exact_spelling_keeps_its_own_punctuation() -> None:
    # Spans are lexical words, which stop at "+", so before the affixes were
    # checked an already-correct "C++" matched only its "C" and proposed
    # "C" -> "C++", which would have produced "C++++".
    result = match_segment(
        "I write C++ daily", index_of(cpp_entry()), {}, config=lexicon_config()
    )
    assert len(result.candidates) == 1
    candidate = result.candidates[0]
    assert (candidate.start, candidate.end, candidate.heard) == (8, 11, "C++")
    assert candidate.no_op is True
    assert candidate.disposition == "applied"


def test_a_bare_letter_is_not_an_exact_match_for_a_punctuated_spelling() -> None:
    # The same defect granted exact status to every standalone "c" in dictation.
    for text in ("take vitamin c daily", "plan c", "C sharp"):
        result = match_segment(text, index_of(cpp_entry()), {}, config=lexicon_config())
        assert result.candidates == (), text


def test_punctuation_outside_the_spelling_does_not_prevent_a_match() -> None:
    for text, heard in (("(C++)", "C++"), ("I use C++.", "C++"), ("C++, mostly", "C++")):
        result = match_segment(text, index_of(cpp_entry()), {}, config=lexicon_config())
        assert [value.heard for value in result.candidates] == [heard], text


def test_a_leading_affix_is_checked_as_strictly_as_a_trailing_one() -> None:
    index = index_of(replace(entry("v_dotnet", ".NET"), capitalization="literal"))
    shipped = match_segment("we ship .NET apps", index, {}, config=lexicon_config())
    assert [(value.heard, value.no_op) for value in shipped.candidates] == [(".NET", True)]
    assert match_segment(
        "the net result", index, {}, config=lexicon_config()
    ).candidates == ()


def test_internal_punctuation_must_match_for_exact_status() -> None:
    # The milestone defines exact as "case-folded spelling equals", so the
    # spoken "next js" must earn its match phonetically, not by spelling.
    index = index_of(entry("v_next", "Next.js"))
    dotted = match_segment("built with next.js", index, {}, config=lexicon_config())
    assert [(value.heard, value.written) for value in dotted.applied] == [
        ("next.js", "Next.js")
    ]
    assert match_segment(
        "built with next js", index, {}, config=lexicon_config()
    ).candidates == ()


def test_the_spelling_key_keeps_punctuation_and_drops_case_and_spacing() -> None:
    assert spelling_key("Cooper  Netties") == "cooper netties"
    assert spelling_key("C++") == "c++"
    assert spelling_key("C++") != spelling_key("C")
    assert spelling_key("can" + chr(0x2019) + "t") == "can't"


def test_a_differently_cased_span_is_a_real_change_not_a_no_op() -> None:
    index = index_of(entry("v_kub", "Kubernetes"))
    result = match_segment("we run kubernetes here", index, {}, config=lexicon_config())
    assert result.applied[0].no_op is False


def test_a_span_never_crosses_a_line_break_or_an_embedded_object() -> None:
    index = index_of(entry("v_pair", "AlphaBeta", ("alpha beta", "alphabeta")))
    for barrier in ("\n", "\u2028", "\ufffc"):
        result = match_segment(
            f"alpha{barrier}beta", index, {}, config=lexicon_config()
        )
        assert result.candidates == (), barrier


def test_a_span_never_exceeds_max_span_tokens() -> None:
    # The written form must share no token with the text, or it would match on
    # its own and hide whether the five-token span was considered.
    index = index_of(entry("v_long", "Quintet", ("one two three four five", "x")))
    config = lexicon_config(max_span_tokens=4)
    assert match_segment(
        "one two three four five", index, {}, config=config
    ).candidates == ()
    assert match_segment(
        "one two three four five", index, {}, config=lexicon_config()
    ).applied


def test_a_fuzzy_match_scores_by_normalized_phone_distance() -> None:
    index = index_of(entry("v_ten", "Target", ("target", "abcdefghij")))
    # One substitution over ten phones is a normalized similarity of exactly 0.9,
    # which the formula maps to the midpoint score of 0.5.
    result = match_segment(
        "heard", index, phones_of(heard="abcdefghix"), config=lexicon_config()
    )
    assert len(result.candidates) == 1
    candidate = result.candidates[0]
    assert candidate.p == pytest.approx(0.9)
    assert candidate.score == pytest.approx(0.5)
    assert candidate.disposition == "near_miss"


def test_a_word_without_phones_stops_fuzzy_matching_at_that_word() -> None:
    index = index_of(entry("v_ten", "Target", ("target", "abcdefghij")))
    result = match_segment(
        "silent heard",
        index,
        phones_of(heard="abcdefghij"),
        config=lexicon_config(),
    )
    # "silent" has no phones, so no span may begin there and reach across it.
    assert [value.heard for value in result.candidates] == ["heard"]


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------


def test_a_span_of_entirely_ordinary_words_is_offered_not_applied() -> None:
    index = index_of(entry("v_af", "Airflow", ("air flow", "erflo")))
    result = match_segment(
        "schedule it in air flow tonight",
        index,
        {},
        config=lexicon_config(),
        common_words=common("air", "flow", "schedule", "it", "in", "tonight"),
    )
    candidate = result.candidates[0]
    assert candidate.disposition == "common_word_guard"
    assert candidate.score == pytest.approx(0.731, abs=0.001)
    assert result.applied == ()
    assert result.offered == (candidate,)
    assert candidate.is_offered


@pytest.mark.parametrize("written", ["Go", "Rust", "Swift", "Python"])
def test_the_common_word_guard_never_removes_a_no_op_casing_decision(
    written: str,
) -> None:
    # The penalty stops ordinary words being rewritten. Text that already reads
    # correctly is not rewritten, and must stay in the applied set so M128 can
    # protect its literal capitalization.
    index = index_of(entry("v_lang", written))
    ordinary = common("we", "use", "daily", written.casefold())
    protected = match_segment(
        f"we use {written} daily", index, {}, config=lexicon_config(),
        common_words=ordinary,
    )
    assert [(value.heard, value.no_op) for value in protected.applied] == [
        (written, True)
    ]
    # The penalty is still charged and reported; only the disposition ignores it.
    assert protected.applied[0].components.common_word_penalty > 0
    # A differently cased span is a real rewrite of an ordinary word: guarded.
    rewritten = match_segment(
        f"we use {written.lower()} daily", index, {}, config=lexicon_config(),
        common_words=ordinary,
    )
    assert rewritten.applied == ()
    assert rewritten.candidates[0].disposition == "common_word_guard"


def test_a_no_op_still_honours_the_entrys_own_permission() -> None:
    index = index_of(entry("v_go", "Go", auto_replace=False))
    result = match_segment(
        "we use Go daily", index, {}, config=lexicon_config(),
        common_words=common("we", "use", "go", "daily"),
    )
    assert result.candidates[0].disposition == "offer_only_entry"


def test_a_contraction_does_not_escape_the_common_word_guard() -> None:
    # The list once held only [a-z]+ while spans keep apostrophes, so "can't"
    # read as unusual and a vocabulary entry for Kant rewrote it at 0.982.
    index = index_of(entry("v_kant", "Kant", ("kant", "kant")))
    result = match_segment(
        "I can't come",
        index,
        phones_of(i="ai", come="kum", **{"can't": "kant"}),
        config=lexicon_config(),
        common_words=common("can", "i", "come"),
    )
    candidate = next(value for value in result.candidates if value.heard == "can't")
    assert candidate.p == 1.0
    assert candidate.disposition == "common_word_guard"
    assert result.applied == ()


def test_contractions_and_possessives_are_as_ordinary_as_their_base_word() -> None:
    words = common("can", "it", "dog", "should", "does", "o'clock")
    typographic = "can" + chr(0x2019) + "t"
    for token in ("can't", typographic, "it's", "dog's", "shouldn't", "doesn't", "o'clock"):
        assert token in words, token
    assert "Kant's" not in words
    assert "isn't" not in words  # "is" is not in this list, so nothing derives it


def test_only_english_lists_derive_contractions() -> None:
    # The rules are English morphology; another locale gets exact lookup only.
    french = WordList(locale="fr-FR", words=frozenset({"aujourd", "can"}))
    assert "can't" not in french
    assert "can" in french


def test_one_unusual_word_in_the_span_disarms_the_common_word_guard() -> None:
    # The penalty is charged only when *every* heard token is ordinary, so a
    # distinctive word in the span is enough to make the match trustworthy.
    index = index_of(entry("v_gr", "Grafana", ("graf on a", "grafona")))
    result = match_segment(
        "open graf on a now",
        index,
        {},
        config=lexicon_config(),
        common_words=common("on", "a", "open", "now"),
    )
    assert result.applied[0].entry_id == "v_gr"
    assert result.applied[0].components.common_word_penalty == 0.0


def test_a_short_imperfect_match_is_refused_however_well_it_scores() -> None:
    # At the shipped minimum_similarity of 0.8 one edit over three phones can
    # never reach the cutoff (p <= 0.75), so the guard only bites once the
    # similarity floor is lowered; lower it to exercise the guard itself.
    config = lexicon_config(
        scoring=LexiconScoringConfig(minimum_similarity=0.5, offer_threshold=0.0)
    )
    index = index_of(entry("v_abd", "Abd", ("abd", "abd")))
    result = match_segment("abc", index, phones_of(abc="abc"), config=config)
    candidate = result.candidates[0]
    assert candidate.p == pytest.approx(2 / 3)
    assert candidate.disposition == "fuzzy_too_short"
    assert result.applied == ()


def test_a_perfect_short_phonetic_match_is_kept() -> None:
    # Settled decision 8 limits the phone floor to p < 1. Identical phones are
    # identical however few there are, and dropping them removed even the offer.
    index = index_of(entry("v_wu", "Wu", ("wu", "wu")))
    result = match_segment("woo", index, phones_of(woo="wu"), config=lexicon_config())
    candidate = result.candidates[0]
    assert candidate.p == 1.0
    assert candidate.heard_phones == ("w", "u")
    assert candidate.disposition == "applied"
    guarded = match_segment(
        "woo",
        index,
        phones_of(woo="wu"),
        config=lexicon_config(),
        common_words=common("woo"),
    )
    # An ordinary word still only earns an offer, through the guard meant for it.
    assert guarded.candidates[0].disposition == "common_word_guard"


def test_the_short_fuzzy_guard_does_not_touch_an_exact_spelling() -> None:
    # An exact spelling carries no phone-distance uncertainty, so the phone-count
    # floor has nothing to protect against.
    index = index_of(entry("v_ab", "AB", ("ab", "ab")))
    result = match_segment("ab", index, {}, config=lexicon_config())
    assert result.applied[0].entry_id == "v_ab"


# ---------------------------------------------------------------------------
# Permissions and thresholds
# ---------------------------------------------------------------------------


def test_an_offer_only_entry_is_never_applied() -> None:
    index = index_of(
        entry("v_kub", "Kubernetes", ("cooper netties", "kupnetiz"), auto_replace=False)
    )
    result = match_segment("cooper netties", index, {}, config=lexicon_config())
    assert dispositions(result.candidates) == {"v_kub": "offer_only_entry"}
    assert result.applied == ()


def test_the_global_switch_turns_every_candidate_into_an_offer() -> None:
    index = index_of(entry("v_kub", "Kubernetes", ("cooper netties", "kupnetiz")))
    result = match_segment(
        "cooper netties", index, {}, config=lexicon_config(auto_replace=False)
    )
    assert dispositions(result.candidates) == {"v_kub": "offer_only_global"}


def test_the_entry_reason_is_reported_ahead_of_the_global_one() -> None:
    index = index_of(
        entry("v_kub", "Kubernetes", ("cooper netties", "kupnetiz"), auto_replace=False)
    )
    result = match_segment(
        "cooper netties", index, {}, config=lexicon_config(auto_replace=False)
    )
    assert result.candidates[0].disposition == "offer_only_entry"


@pytest.mark.parametrize(
    ("boost", "expected"),
    [
        (0.0, "near_miss"),
        (2.0, "applied"),
        (-1.0, "below_offer"),
    ],
)
def test_boost_moves_a_candidate_across_each_threshold(
    boost: float, expected: str
) -> None:
    index = index_of(
        entry("v_ten", "Target", ("target", "abcdefghij"), boost=boost)
    )
    result = match_segment(
        "heard", index, phones_of(heard="abcdefghix"), config=lexicon_config()
    )
    assert result.candidates[0].disposition == expected


def test_a_boost_beyond_the_bound_is_clipped_rather_than_refused() -> None:
    vocabulary = entry("v_kub", "Kubernetes", ("cooper netties", "kupnetiz"), boost=2.0)
    learned = LearnedMatchEntry(
        id="lc_kub",
        heard="cooper netties",
        replacement="Kubernetes",
        kind="vocabulary",
        vocabulary_id="v_kub",
        override_boost=2.0,
    )
    index = index_of(vocabulary, learned=(learned,))
    result = match_segment("cooper netties", index, {}, config=lexicon_config())
    assert result.candidates[0].components.boost == 2.0


# ---------------------------------------------------------------------------
# Overlap and ties
# ---------------------------------------------------------------------------


def test_the_longer_heard_span_wins_a_tie() -> None:
    index = index_of(
        entry("v_two", "Two", ("alpha beta", "alphabeta")),
        entry("v_one", "One", ("beta", "beta")),
    )
    result = match_segment("alpha beta", index, {}, config=lexicon_config())
    assert dispositions(result.candidates) == {
        "v_two": "applied",
        "v_one": "lost_overlap",
    }


def test_an_exact_tie_on_the_same_span_is_broken_by_entry_id() -> None:
    index = index_of(
        entry("v_zulu", "Zulu", ("alpha", "alpha")),
        entry("v_alfa", "Alfa", ("alpha", "alpha")),
    )
    result = match_segment("alpha", index, {}, config=lexicon_config())
    assert dispositions(result.candidates) == {
        "v_alfa": "applied",
        "v_zulu": "lost_overlap",
    }


def test_the_leftmost_span_wins_when_score_and_length_tie() -> None:
    index = index_of(
        entry("v_pair", "Pair", ("alpha beta", "x"), boost=0.0),
        entry("v_next", "Next", ("beta gamma", "y"), boost=0.0),
    )
    result = match_segment("alpha beta gamma", index, {}, config=lexicon_config())
    assert dispositions(result.candidates) == {
        "v_pair": "applied",
        "v_next": "lost_overlap",
    }


def test_selected_replacements_never_overlap_each_other() -> None:
    index = index_of(
        entry("v_a", "A", ("alpha beta", "x")),
        entry("v_b", "B", ("gamma delta", "y")),
    )
    result = match_segment("alpha beta gamma delta", index, {}, config=lexicon_config())
    applied = result.applied
    assert len(applied) == 2
    assert applied[0].end <= applied[1].start


def test_near_misses_may_overlap_a_selected_replacement() -> None:
    # Near-misses are evidence, not edits, so the overlap rule does not touch
    # them; `correct that` needs them all.
    index = index_of(
        entry("v_exact", "Exact", ("alpha beta", "x")),
        # "bayta" rather than "beta": a respelling that appears verbatim in the
        # text would match exactly and never be a near miss at all.
        entry("v_fuzzy", "Fuzzy", ("bayta", "abcdefghij")),
    )
    result = match_segment(
        "alpha beta", index, phones_of(beta="abcdefghix"), config=lexicon_config()
    )
    assert dispositions(result.candidates) == {
        "v_exact": "applied",
        "v_fuzzy": "near_miss",
    }


# ---------------------------------------------------------------------------
# Learned entries
# ---------------------------------------------------------------------------


def linked(
    learned_id: str = "lc_link",
    *,
    heard: str = "cooper netties",
    vocabulary_id: str = "v_kub",
    phones: str = "",
    evidence: LearnedEvidence | None = None,
    disabled: bool = False,
    boost: float = 0.0,
) -> LearnedMatchEntry:
    return LearnedMatchEntry(
        id=learned_id,
        heard=heard,
        replacement="Kubernetes",
        kind="vocabulary",
        vocabulary_id=vocabulary_id,
        heard_phones=tuple(phones),
        evidence=evidence if evidence is not None else LearnedEvidence(),
        override_boost=boost,
        override_disabled=disabled,
    )


def test_a_linked_learned_entry_merges_into_one_candidate() -> None:
    # One candidate per (span, vocabulary entry): a learned route must not be
    # able to emit a competing candidate and bypass the entry's controls.
    index = index_of(
        entry("v_kub", "Kubernetes"),
        learned=(linked(evidence=LearnedEvidence(selected=3, rejected=0)),),
    )
    result = match_segment("cooper netties", index, {}, config=lexicon_config())
    assert len(result.candidates) == 1
    candidate = result.candidates[0]
    assert candidate.entry_source == "vocabulary"
    assert candidate.entry_id == "v_kub"
    assert candidate.learned_id == "lc_link"
    assert candidate.written == "Kubernetes"
    assert candidate.components.prior > 0


def test_a_linked_entry_cannot_override_the_vocabulary_entrys_permission() -> None:
    index = index_of(
        entry("v_kub", "Kubernetes", auto_replace=False),
        learned=(linked(evidence=LearnedEvidence(selected=9, rejected=0)),),
    )
    result = match_segment("cooper netties", index, {}, config=lexicon_config())
    assert result.candidates[0].disposition == "offer_only_entry"


def test_disabling_a_learned_form_leaves_the_entrys_other_forms_matching() -> None:
    index = index_of(
        entry("v_kub", "Kubernetes"),
        learned=(linked(disabled=True),),
    )
    suppressed = match_segment("cooper netties", index, {}, config=lexicon_config())
    assert suppressed.candidates[0].disposition == "suppressed_by_learned_disable"
    assert suppressed.applied == ()
    still_matching = match_segment("kubernetes", index, {}, config=lexicon_config())
    assert still_matching.applied[0].entry_id == "v_kub"


def test_an_orphaned_linked_entry_is_dropped_rather_than_guessed_at() -> None:
    index = index_of(
        entry("v_kub", "Kubernetes"),
        learned=(linked(vocabulary_id="v_missing"),),
    )
    assert match_segment("cooper netties", index, {}, config=lexicon_config()).candidates == ()


def test_learned_phones_act_as_one_more_pronunciation_of_the_entry() -> None:
    index = index_of(
        entry("v_kub", "Kubernetes"),
        learned=(linked(phones="abcdefghij"),),
    )
    result = match_segment(
        "heard", index, phones_of(heard="abcdefghix"), config=lexicon_config()
    )
    assert len(result.candidates) == 1
    assert result.candidates[0].entry_id == "v_kub"
    assert result.candidates[0].matched_source == "learned"


def homophone(
    learned_id: str = "lc_homo",
    *,
    heard: str = "principle",
    replacement: str = "principal",
    evidence: LearnedEvidence | None = None,
) -> LearnedMatchEntry:
    return LearnedMatchEntry(
        id=learned_id,
        heard=heard,
        replacement=replacement,
        kind="homophone",
        evidence=evidence if evidence is not None else LearnedEvidence(),
    )


def test_a_homophone_needs_selections_before_it_may_apply() -> None:
    index = index_of(learned=(homophone(evidence=LearnedEvidence(selected=1)),))
    result = match_segment("the principle", index, {}, config=lexicon_config())
    assert result.candidates[0].disposition == "offer_only_entry"


def test_a_homophone_with_no_supporting_context_is_only_ever_offered() -> None:
    # Selections alone must never make a homophone unconditional. Three of
    # them, with nothing in the sentence arguing for the change, scored 0.916
    # and rewrote "a matter of principle" before this rule was enforced.
    index = index_of(learned=(homophone(evidence=LearnedEvidence(selected=3)),))
    candidate = match_segment(
        "a matter of principle",
        index,
        {},
        config=lexicon_config(),
        common_words=common("a", "matter", "of", "principle"),
    ).candidates[0]
    assert candidate.components.context == 0.0
    assert candidate.score > lexicon_config().scoring.apply_threshold
    assert candidate.disposition == "offer_only_entry"


def test_a_homophone_applies_only_on_positive_context_with_enough_support() -> None:
    def disposition(selected_with_word: int) -> str:
        evidence = LearnedEvidence(
            selected=5,
            rejected=1,
            near={"investigator": (selected_with_word, 0)},
        )
        index = index_of(learned=(homophone(evidence=evidence),))
        return match_segment(
            "the principle investigator", index, {}, config=lexicon_config()
        ).candidates[0].disposition

    # Present in three selected events: a positive term with the specified
    # support, so the homophone may apply.
    assert disposition(3) == "applied"
    # Present in only two: the term is still positive, but rests on too little.
    assert disposition(2) == "offer_only_entry"


def test_context_support_counts_the_strongest_single_supporting_word() -> None:
    evidence = LearnedEvidence(
        selected=6,
        rejected=2,
        near={"investigator": (4, 0), "school": (2, 0), "ruin": (0, 2)},
    )
    parts = score_candidate(
        p=1.0,
        buckets=ContextBuckets(near=("investigator", "school", "ruin")),
        evidence=evidence,
        scoring=LexiconScoringConfig(),
    )
    # Per-word presence counts cannot be summed: one event records every word
    # around it, so the strongest single positive word is the honest bound.
    assert parts.context_support == 4


def test_a_linked_learned_form_chosen_once_is_offered_not_applied() -> None:
    # A learned route earns automatic application the same way a homophone
    # does; otherwise one choice of "cube and eighties" would rewrite it forever.
    def disposition(selected: int) -> str:
        index = index_of(
            entry("v_kub", "Kubernetes", ("cooper netties", "kupnetiz")),
            learned=(
                linked(
                    heard="cube and eighties",
                    evidence=LearnedEvidence(selected=selected),
                ),
            ),
        )
        return match_segment(
            "cube and eighties", index, {}, config=lexicon_config()
        ).candidates[0].disposition

    assert disposition(1) == "offer_only_entry"
    assert disposition(2) == "applied"


def test_learned_history_never_holds_back_the_entrys_own_forms() -> None:
    # The learned requirement applies to the learned route only: a heard form
    # the user authored applies on its own merits, history or not.
    index = index_of(
        entry("v_kub", "Kubernetes", ("cooper netties", "kupnetiz")),
        learned=(linked(heard="cooper netties", evidence=LearnedEvidence(selected=1)),),
    )
    candidate = match_segment(
        "cooper netties", index, {}, config=lexicon_config()
    ).candidates[0]
    assert candidate.learned_id == "lc_link"
    assert candidate.matched_source == "sounds_like"
    assert candidate.disposition == "applied"


def test_learned_forms_with_identical_phones_are_settled_by_evidence_not_order() -> None:
    # Similarity cannot tell these two routes apart, so choosing between them
    # before scoring let input order decide: the same data read offer-only at
    # 0.832 one way round and applied at 0.998 the other.
    trusted = linked(
        "lc_trusted",
        heard="cube and eighties",
        phones="abcdefghij",
        evidence=LearnedEvidence(selected=6, rejected=0),
    )
    doubted = linked(
        "lc_doubted",
        heard="cuban eighties",
        phones="abcdefghij",
        evidence=LearnedEvidence(selected=0, rejected=6),
    )

    def outcome(*learned: LearnedMatchEntry) -> LexiconCandidate:
        result = match_segment(
            "heard",
            index_of(entry("v_kub", "Kubernetes"), learned=learned),
            phones_of(heard="abcdefghij"),
            config=lexicon_config(),
        )
        # The routes still merge: one candidate per (span, vocabulary entry).
        assert len(result.candidates) == 1
        return result.candidates[0]

    forwards = outcome(trusted, doubted)
    assert forwards == outcome(doubted, trusted)
    assert forwards.learned_id == "lc_trusted"
    assert forwards.disposition == "applied"


def test_a_less_similar_learned_route_can_still_win_on_its_history() -> None:
    index = index_of(
        entry("v_kub", "Kubernetes", ("cooper netties", "abcdefghijklmnopqrYZ")),
        learned=(
            linked(
                heard="cube and eighties",
                phones="abcdefghijklmnopqXYZ",
                evidence=LearnedEvidence(selected=60, rejected=0),
            ),
        ),
    )
    # Two edits from the authored form, three from the learned one; neither is
    # similar enough to apply alone, but the learned route's long history is.
    candidate = match_segment(
        "heard",
        index,
        phones_of(heard="abcdefghijklmnopqrst"),
        config=lexicon_config(),
    ).candidates[0]
    assert candidate.p == pytest.approx(0.85)
    assert candidate.matched_source == "learned"
    assert candidate.disposition == "applied"


def test_an_unearned_learned_route_never_displaces_an_applicable_own_form() -> None:
    index = index_of(
        entry("v_kub", "Kubernetes", ("cooper netties", "abcdefghij")),
        learned=(
            linked(
                heard="cube and eighties",
                phones="abcdefghij",
                evidence=LearnedEvidence(selected=1, rejected=0),
            ),
        ),
    )
    # The learned route scores higher on its prior but has not earned automatic
    # application; the authored pronunciation applies on its own merits.
    candidate = match_segment(
        "heard", index, phones_of(heard="abcdefghij"), config=lexicon_config()
    ).candidates[0]
    assert candidate.matched_source == "sounds_like"
    assert candidate.disposition == "applied"


def test_a_homophone_carries_no_authored_casing_or_join_metadata() -> None:
    index = index_of(learned=(homophone(evidence=LearnedEvidence(selected=5)),))
    candidate = match_segment(
        "the principle", index, {}, config=lexicon_config()
    ).candidates[0]
    assert candidate.entry_source == "learned"
    assert candidate.learned_kind == "homophone"
    assert candidate.capitalization == "normal"
    assert (candidate.join_left, candidate.join_right) == ("policy", "policy")


# ---------------------------------------------------------------------------
# Scoring context isolation and determinism
# ---------------------------------------------------------------------------


def test_only_the_context_component_moves_when_the_scoring_context_changes() -> None:
    evidence = LearnedEvidence(
        selected=6, rejected=2, sentence={"cluster": (5, 0)}
    )
    index = index_of(
        entry("v_kub", "Kubernetes"),
        learned=(linked(evidence=evidence),),
    )
    without = match_segment(
        "cooper netties", index, {}, config=lexicon_config()
    ).candidates[0]
    with_context = match_segment(
        "cooper netties",
        index,
        {},
        context=LexiconScoringContext(before_text="the cluster", source="captured"),
        config=lexicon_config(),
    ).candidates[0]
    assert with_context.components.context > without.components.context
    for name in ("p", "similarity", "prior", "boost", "common_word_penalty"):
        assert getattr(with_context.components, name) == getattr(
            without.components, name
        ), name


def test_every_candidate_carries_its_own_context_buckets() -> None:
    # Buckets are relative to the candidate's own span, and they are present
    # even with no learned history: the first correction of a fresh entry is
    # learned from exactly these words.
    index = index_of(
        entry("v_a", "Alpha", ("aaa", "x")),
        entry("v_b", "Bravo", ("bbb", "y")),
    )
    result = match_segment(
        "aaa one two bbb",
        index,
        {},
        context=LexiconScoringContext(before_text="a prior clause", source="captured"),
        utterance_after="and a later segment",
        config=lexicon_config(),
    )
    first, second = result.candidates
    assert first.components.context == 0.0
    assert first.context.near == ("one", "two", "bbb")
    assert second.context.near == ("aaa", "one", "two")
    for candidate in result.candidates:
        assert "prior" in candidate.context.sentence
        assert "later" in candidate.context.sentence


def test_matching_the_same_inputs_twice_produces_identical_output() -> None:
    entries = (
        entry("v_kub", "Kubernetes", ("cooper netties", "kupnetiz")),
        entry("v_gr", "Grafana", ("graf on a", "grafona")),
        entry("v_ten", "Target", ("target", "abcdefghij")),
    )
    learned = (linked(evidence=LearnedEvidence(selected=2, rejected=1)),)
    text = "push cooper netties and graf on a and heard"
    phones = phones_of(heard="abcdefghix")
    first = match_segment(
        *(text, build_lexicon_index(snapshot_of(*entries), learned), phones),
        config=lexicon_config(),
    )
    second = match_segment(
        *(text, build_lexicon_index(snapshot_of(*entries), learned), phones),
        config=lexicon_config(),
    )
    assert first == second


def test_the_context_free_half_can_be_scored_under_two_contexts() -> None:
    # M128 scores one similarity pass under both the continuity guess and the
    # captured fallback, so the split has to be usable that way.
    index = index_of(
        entry("v_kub", "Kubernetes"),
        learned=(
            linked(
                evidence=LearnedEvidence(
                    # Captured text lands in the sentence bucket, not near,
                    # which is where the counts must live to be consulted.
                    selected=6,
                    rejected=1,
                    sentence={"cluster": (5, 0)},
                )
            ),
        ),
    )
    text = "cooper netties"
    config = lexicon_config()
    matches = build_span_matches(text, index, {}, config=config)
    plain = score_span_matches(matches, text, config=config)
    with_context = score_span_matches(
        matches,
        text,
        context=LexiconScoringContext(before_text="cluster", source="continuity"),
        config=config,
    )
    assert plain.candidates[0].p == with_context.candidates[0].p
    assert (
        with_context.candidates[0].components.context
        > plain.candidates[0].components.context
    )


def test_a_disabled_lexicon_matches_nothing() -> None:
    index = index_of(entry("v_kub", "Kubernetes"))
    assert match_segment(
        "kubernetes", index, {}, config=lexicon_config(enabled=False)
    ).candidates == ()


def test_phones_identity_travels_with_the_phones_it_describes() -> None:
    # A retained near-miss may be learned from long after a provider upgrade, so
    # it must record which provider produced its cached phones.
    index = index_of(entry("v_ten", "Target", ("target", "abcdefghij")))
    fuzzy = match_segment(
        "heard",
        index,
        phones_of(heard="abcdefghix"),
        config=lexicon_config(),
        phones_identity="fake:1",
    ).candidates[0]
    assert fuzzy.phones_identity == "fake:1"
    exact = match_segment(
        "target", index, {}, config=lexicon_config(), phones_identity="fake:1"
    ).candidates[0]
    assert exact.heard_phones == ()
    assert exact.phones_identity == ""


# ---------------------------------------------------------------------------
# Learned entry contract
# ---------------------------------------------------------------------------


def test_a_learned_entry_rejects_every_contradictory_shape() -> None:
    with pytest.raises(ValueError, match="needs a vocabulary id"):
        LearnedMatchEntry(id="lc_a", heard="x", kind="vocabulary")
    with pytest.raises(ValueError, match="must not be linked"):
        LearnedMatchEntry(
            id="lc_a", heard="x", replacement="y", kind="homophone", vocabulary_id="v_a"
        )
    with pytest.raises(ValueError, match="needs a replacement"):
        LearnedMatchEntry(id="lc_a", heard="x", kind="homophone")
    with pytest.raises(ValueError, match="must not claim a provider identity"):
        LearnedMatchEntry(
            id="lc_a", heard="x", replacement="y", phones_identity="fake:1"
        )
    with pytest.raises(ValueError, match="logit units"):
        LearnedMatchEntry(
            id="lc_a", heard="x", replacement="y", override_boost=9.0
        )
    with pytest.raises(ValueError, match="must be stable"):
        LearnedMatchEntry(id="LC_A", heard="x", replacement="y")


# ---------------------------------------------------------------------------
# Common words
# ---------------------------------------------------------------------------


def word_list_text(*words: str, locale: str = "en-US", version: int = 1) -> str:
    header = f"# schema_version: {version}\n# locale: {locale}\n"
    return header + "".join(f"{word}\n" for word in words)


def test_the_word_list_parser_accepts_the_shipped_format() -> None:
    parsed = parse_word_list(word_list_text("alpha", "beta"))
    assert parsed.locale == "en-US"
    assert parsed.words == frozenset({"alpha", "beta"})
    assert len(parsed) == 2
    assert "ALPHA" in parsed
    assert not parsed.is_empty


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("alpha\n", "missing its schema_version"),
        ("# schema_version: 1\nalpha\n", "missing its locale"),
        (word_list_text("alpha", "alpha"), "duplicate word"),
        (word_list_text("Alpha"), "case-folded"),
        (word_list_text("a" * (WORD_LIST_MAX_WORD_CHARS + 1)), "character bound"),
        ("\ufeff" + word_list_text("alpha"), "byte-order mark"),
        (word_list_text("alpha") + "# trailing\n", "may not follow the words"),
        (
            "# schema_version: 1\n# schema_version: 1\n# locale: en-US\nalpha\n",
            "duplicate schema_version",
        ),
        ("# schema_version: 2\n# locale: en-US\nalpha\n", "unsupported word list"),
        ("# schema_version: 1\n# locale: english\nalpha\n", "locale is invalid"),
    ],
)
def test_the_word_list_parser_refuses_every_specified_failure(
    text: str, message: str
) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        parse_word_list(text)


def test_the_word_list_digest_ignores_order_and_follows_meaning() -> None:
    first = parse_word_list(word_list_text("alpha", "beta"))
    reordered = parse_word_list(word_list_text("beta", "alpha"))
    changed = parse_word_list(word_list_text("alpha", "gamma"))
    assert first.semantic_digest == reordered.semantic_digest
    assert first.semantic_digest != changed.semantic_digest
    assert first.semantic_digest != empty_word_list().semantic_digest


def test_the_guard_never_fires_on_an_empty_run() -> None:
    # An empty span is not evidence that the words were ordinary.
    assert not common("alpha").covers_every_word(())
    assert common("alpha").covers_every_word(("Alpha",))
    assert not common("alpha").covers_every_word(("alpha", "zeta"))


# The shipped common-word list is derived from the word-frequency list since
# M132B; its loading, caching and coverage tests are in
# test_word_frequencies_m132b.py.


# ---------------------------------------------------------------------------
# Gate configuration
# ---------------------------------------------------------------------------


def test_the_gate_limits_are_configurable_and_bounds_checked() -> None:
    config = load_config_text(
        "[lexicon.gate]\nmax_false_change_rate = 0.02\n"
        "min_precision = 0.9\nmin_recall = 0.4\n"
    )
    assert config.lexicon.gate.max_false_change_rate == 0.02
    assert config.lexicon.gate.min_precision == 0.9
    assert config.lexicon.gate.min_recall == 0.4
    for field, value in (
        ("max_false_change_rate", 1.5),
        ("min_precision", -0.1),
        ("min_unchanged_sentences", 0),
    ):
        with pytest.raises((TypeError, ValueError), match=f"lexicon.gate.{field}"):
            LexiconGateConfig(**{field: value})  # type: ignore[arg-type]


def test_the_gate_limits_stay_out_of_the_configuration_generation() -> None:
    # The gate steers a developer benchmark and can never reach runtime, so
    # tuning it must not invalidate an in-flight command plan.
    base = load_config_text("")
    tuned = load_config_text("[lexicon.gate]\nmin_recall = 0.1\n")
    assert tuned.lexicon.gate.min_recall == 0.1
    assert tuned.configuration_generation == base.configuration_generation
    moved = load_config_text("[lexicon]\nmax_span_tokens = 5\n")
    assert moved.configuration_generation != base.configuration_generation


# ---------------------------------------------------------------------------
# The quality gate
# ---------------------------------------------------------------------------


def gate_candidate(start: int, end: int, entry_id: str) -> LexiconCandidate:
    index = index_of(entry(entry_id, "Written", ("heard", "x")))
    candidate = match_segment("heard", index, {}, config=lexicon_config()).candidates[0]
    return replace(candidate, start=start, end=end)


def test_the_gate_arithmetic_matches_a_corpus_with_known_answers() -> None:
    limits = LexiconGateConfig(
        min_unchanged_sentences=1, min_mixed_sentences=1
    )
    outcome = measure_gate(
        unchanged_applied=((), (), (gate_candidate(0, 5, "v_a"),), ()),
        mixed_applied=(
            (gate_candidate(0, 5, "v_a"),),
            (gate_candidate(0, 5, "v_b"),),
            (),
        ),
        mixed_expected=(
            (ExpectedReplacement(0, 5, "v_a"),),
            (ExpectedReplacement(0, 5, "v_a"),),
            (ExpectedReplacement(2, 7, "v_c"),),
        ),
        limits=limits,
    )
    assert outcome.unchanged_sentences == 4
    assert outcome.changed_sentences == 1
    assert outcome.false_change_rate == pytest.approx(0.25)
    assert outcome.expected == 3
    assert outcome.applied == 2
    assert outcome.correct == 1
    assert outcome.precision == pytest.approx(0.5)
    assert outcome.recall == pytest.approx(1 / 3)
    assert not outcome.passed


def test_the_gate_does_not_count_a_no_op_as_a_replacement() -> None:
    # An already-correct "Kubernetes" is an applied decision that changes no
    # character; one such sentence once read as a 100% false-change rate.
    no_op = replace(gate_candidate(10, 20, "v_kub"), no_op=True)
    outcome = measure_gate(
        unchanged_applied=((no_op,), ()),
        mixed_applied=((gate_candidate(0, 5, "v_a"), no_op),),
        mixed_expected=((ExpectedReplacement(0, 5, "v_a"),),),
        limits=LexiconGateConfig(min_unchanged_sentences=1, min_mixed_sentences=1),
    )
    assert outcome.changed_sentences == 0
    assert outcome.false_change_rate == 0.0
    assert outcome.applied == 1
    assert outcome.precision == 1.0
    assert outcome.passed


def test_a_gate_that_never_replaces_anything_cannot_pass() -> None:
    # The recall floor exists precisely so that doing nothing is not a pass.
    outcome = measure_gate(
        unchanged_applied=((),) * 50,
        mixed_applied=((),) * 25,
        mixed_expected=((ExpectedReplacement(0, 5, "v_a"),),) * 25,
        limits=LexiconGateConfig(),
    )
    assert outcome.false_change_rate == 0.0
    assert outcome.precision == 0.0
    assert outcome.recall == 0.0
    assert not outcome.passed
    assert any("recall" in failure for failure in outcome.failures)


def test_an_undersized_corpus_is_reported_rather_than_passed() -> None:
    outcome = measure_gate(
        unchanged_applied=((),),
        mixed_applied=((gate_candidate(0, 5, "v_a"),),),
        mixed_expected=((ExpectedReplacement(0, 5, "v_a"),),),
        limits=LexiconGateConfig(),
    )
    assert outcome.precision == 1.0
    assert not outcome.passed
    assert any("unchanged corpus has 1" in failure for failure in outcome.failures)
    assert any("mixed corpus has 1" in failure for failure in outcome.failures)


def test_a_gate_within_every_limit_passes() -> None:
    outcome = measure_gate(
        unchanged_applied=((),) * 50,
        mixed_applied=((gate_candidate(0, 5, "v_a"),),) * 25,
        mixed_expected=((ExpectedReplacement(0, 5, "v_a"),),) * 25,
        limits=LexiconGateConfig(),
    )
    assert outcome.passed
    assert outcome.failures == ()
    assert GateOutcome().passed


def write_corpus(directory: Path, *, applies: bool) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    entries = (entry("v_kub", "Kubernetes", ("cooper netties", "kupnetiz")),)
    write_json_document(
        directory / "vocabulary.json",
        vocabulary_to_data(locale="en-US", entries=entries),
    )
    unchanged = [
        {"id": f"u{index}", "text": "the meeting was moved to the afternoon"}
        for index in range(2)
    ]
    (directory / "unchanged.jsonl").write_text(
        "\n".join(json.dumps(value) for value in unchanged) + "\n", encoding="utf-8"
    )
    text = "deploy cooper netties now" if applies else "deploy nothing at all now"
    expected = (
        [{"start": 7, "end": 21, "entry_id": "v_kub"}]
        if applies
        else [{"start": 0, "end": 6, "entry_id": "v_kub"}]
    )
    (directory / "mixed.jsonl").write_text(
        json.dumps({"id": "m0", "text": text, "expected": expected}) + "\n",
        encoding="utf-8",
    )


def test_the_gate_runs_end_to_end_against_a_corpus_on_disk(tmp_path: Path) -> None:
    write_corpus(tmp_path, applies=True)
    config = load_config_text("")
    service = PronunciationService(PhoneticsConfig(), provider=FakeProvider())
    limits = LexiconGateConfig(min_unchanged_sentences=1, min_mixed_sentences=1)
    outcome, corpus = run_gate(config, tmp_path, limits, service)
    assert len(corpus.unchanged) == 2
    assert corpus.mixed[0].expected[0].entry_id == "v_kub"
    assert outcome.changed_sentences == 0
    assert outcome.correct == 1
    assert outcome.passed


def test_the_gate_exits_nonzero_when_a_limit_is_missed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A failed gate is the signal to ship [lexicon] auto_replace = false, so it
    # has to be visible to whatever ran the benchmark.
    write_corpus(tmp_path, applies=False)
    # Keep the CLI exit-code test independent of a native eSpeak installation.
    monkeypatch.setattr(
        "voice_muffin.devtools.benchmark_phonetics.PronunciationService",
        lambda config: PronunciationService(config, provider=FakeProvider()),
    )
    with pytest.raises(SystemExit) as failure:
        benchmark_main(("--gate", "--corpus", str(tmp_path)))
    assert failure.value.code == 1


def test_a_corpus_file_that_is_missing_or_malformed_is_reported(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="corpus file is missing"):
        load_gate_corpus(tmp_path)
    (tmp_path / "unchanged.jsonl").write_text("{not json}\n", encoding="utf-8")
    (tmp_path / "mixed.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_gate_corpus(tmp_path)


def test_the_lexicon_benchmark_measures_the_planned_shape() -> None:
    # A material requirement, not a preference: the plan fixes thirty-word
    # utterances against learned entries that carry phones, and M128 budgets
    # its proposal deadline from this measurement.
    assert len(lexical_words(LEXICON_BENCHMARK_UTTERANCE)) == 30
    service = PronunciationService(PhoneticsConfig(), provider=FakeProvider())
    snapshot = _synthetic_snapshot(4)
    learned = _synthetic_learned(6, snapshot, service)
    assert all(value.heard_phones for value in learned)
    assert {value.phones_identity for value in learned} == {"fake:1"}
    assert {value.kind for value in learned} == {"vocabulary", "homophone"}
    # Every learned entry adds a pronunciation the matcher has to compare.
    index = build_lexicon_index(snapshot, learned)
    assert len(index.pronunciation_strings) == len(learned)


def test_the_shipped_corpus_is_well_formed_and_its_spans_line_up() -> None:
    corpus = load_gate_corpus(Path("tests/fixtures/lexicon-corpus"))
    assert len(corpus.unchanged) >= 40
    assert len(corpus.mixed) >= 20
    for sentence in corpus.mixed:
        assert sentence.expected
        for value in sentence.expected:
            assert 0 <= value.start < value.end <= len(sentence.text)
            assert sentence.text[value.start : value.end].strip()
