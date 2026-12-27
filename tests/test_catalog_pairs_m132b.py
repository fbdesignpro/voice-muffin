# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M132B step 3: catalog pairs ranked by frequency, the catalog bar, and spelling variants."""

from __future__ import annotations

import math
import tomllib
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tests.m18_helpers import M18Case, render_case
from tests.test_command_session_m23b import _run
from tests.test_correction_candidates_m129 import choices, evidence_of
from tests.test_correction_m131 import _live_selection_session
from tests.test_lexicon_matcher_m127 import common, lexicon_config, snapshot_of
from tests.test_lexicon_rendering_m128 import case_of, kubernetes, lexicon_of
from tests.test_mixed_programs import config as app_config
from voice_muffin.core.config import (
    DEFAULT_CONFIG_PATH,
    LexiconChooserConfig,
    LexiconConfig,
    LexiconLearningConfig,
    LexiconScoringConfig,
    load_config,
    load_config_text,
)
from voice_muffin.lexicon.common_words import WordList
from voice_muffin.lexicon.correction_candidates import (
    CorrectionCandidates,
    _recognized_pair_kind,
)
from voice_muffin.lexicon.learning import (
    LearningIdentity,
    OfferRow,
    ResolvedOffer,
    correction_key,
)
from voice_muffin.lexicon.matcher import (
    LexiconCandidate,
    build_lexicon_index,
    match_segment,
)
from voice_muffin.lexicon.model import LearnedMatchEntry, LexiconSnapshot
from voice_muffin.lexicon.pronunciation_prep import PreparedPronunciations
from voice_muffin.lexicon.proposal import LexiconProposal, LexiconProposer
from voice_muffin.lexicon.scoring import (
    ContextBuckets,
    LearnedEvidence,
    LexiconScoringContext,
    catalog_frequency_term,
    score_catalog_pair,
)
from voice_muffin.lexicon.store import LexiconStore
from voice_muffin.lexicon.word_frequencies import WordFrequencies
from voice_muffin.phonetics.config import PhoneticsConfig
from voice_muffin.phonetics.pronunciation import Phones, PronunciationService
from voice_muffin.runtime.events import CorrectionOffered
from voice_muffin.runtime.explanation import project_runtime_event
from voice_muffin.runtime.session import _correction_row_source
from voice_muffin.transcription.homophones import HomophoneCatalog
from voice_muffin.transcription.model import TextPlan

# ---------------------------------------------------------------------------
# Fixtures: explicit counts and settings, so every expected score is the test's
# own arithmetic and never a shipped preference.
# ---------------------------------------------------------------------------

FIXED = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
IDENTITY = "fake:1"
COUNTS = WordFrequencies(
    "en-US",
    {"there": 3_000, "their": 600, "meet": 80_000, "meat": 9_000, "mete": 100,
     "hear": 500, "here": 500},
)
MEET = HomophoneCatalog(sets=(("meet", "meat", "mete"),))
MIXED = HomophoneCatalog(sets=(("knight", "night", "nite"),), variants=(("night", "nite"),))
EVEN = WordFrequencies("en-US", {"knight": 500, "night": 500, "nite": 500})
CHILI = HomophoneCatalog(
    sets=(("chile", "chili", "chilli", "chilly"),), variants=(("chile", "chili", "chilli"),)
)
# One pronunciation for every spelling: identical phones say nothing about
# which word was meant, which is what the variant rules are tested against.
CHILI_PHONES: Phones = tuple("tSIli")
SPELLINGS: dict[str, Phones] = dict.fromkeys(("chile", "chili", "chilli", "chilly"), CHILI_PHONES)
ORDINARY = common("chile", "chili", "chilli", "chilly", "pepper")


def fixture_config(
    *, weight: float = 1.0, cutoff: float = 0.05, catalog_last: bool = True,
    auto_replace: bool = True,
) -> LexiconConfig:
    return lexicon_config(
        auto_replace=auto_replace,
        scoring=LexiconScoringConfig(
            apply_threshold=0.85, offer_threshold=0.35, similarity_weight=4.0,
            common_word_penalty=3.0, prior_smoothing=1.0, context_smoothing=0.5,
            context_min_support=2, context_weight_near=1.0, context_clip=3.0,
            catalog_frequency_weight=weight,
        ),
        learning=LexiconLearningConfig(auto_apply_min_selected=2, homophone_min_context_events=3),
        # Numbered-list assertions: pinned against the M132D column-view default.
        chooser=LexiconChooserConfig(min_catalog_score=cutoff, catalog_last=catalog_last, column_view=False),
    )


def term(heard: str, target: str, weight: float = 1.0) -> tuple[float, tuple[int, int] | None]:
    return catalog_frequency_term(
        heard, target, COUNTS, LexiconScoringConfig(catalog_frequency_weight=weight)
    )


def engine(text: str | None = None, *, case: M18Case | None = None, **kwargs: object) -> CorrectionCandidates:
    kwargs.setdefault("config", fixture_config())
    kwargs.setdefault("frequencies", COUNTS)
    kwargs.setdefault("homophones", MEET)
    return choices(text, case=case, **kwargs)


def cutoff_exclusions(result: CorrectionCandidates) -> list[object]:
    return [value for value in result.exclusions if value.reason == "below_min_catalog_score"]


def variant(**changes: object) -> LearnedMatchEntry:
    """chili -> chilli, chosen twice, with no rejection and no context."""

    base = LearnedMatchEntry(
        id="lc_chili", heard="chili", replacement="chilli", kind="variant",
        heard_phones=CHILI_PHONES, phones_identity=IDENTITY,
        evidence=LearnedEvidence(selected=2), was_selected=True,
    )
    return replace(base, **changes)  # type: ignore[arg-type]


def learned_snapshot(*learned: LearnedMatchEntry) -> LexiconSnapshot:
    return replace(snapshot_of(), learned=learned)


def matched(
    text: str, *learned: LearnedMatchEntry, config: LexiconConfig | None = None,
) -> tuple[LexiconCandidate, ...]:
    return match_segment(
        text, build_lexicon_index(snapshot_of(), learned), SPELLINGS,
        config=config or fixture_config(), common_words=ORDINARY, phones_identity=IDENTITY,
    ).candidates


def heard(candidates: tuple[LexiconCandidate, ...], word: str) -> LexiconCandidate:
    (candidate,) = [value for value in candidates if value.heard == word]
    return candidate


class SpellingProvider:
    """The fixture pronunciations, one phone per character for any other word."""

    identity = IDENTITY

    def pronounce(self, words: tuple[str, ...]) -> tuple[Phones, ...]:
        return tuple(SPELLINGS.get(word, tuple(word.replace(" ", ""))) for word in words)


def rendered(text: str, snapshot: LexiconSnapshot) -> M18Case:
    def build(plan: TextPlan) -> LexiconProposal:
        return LexiconProposer(fixture_config(), common_words=ORDINARY).propose(
            plan, snapshot, (LexiconScoringContext(),),
            service=PronunciationService(PhoneticsConfig(), provider=SpellingProvider()),
            proposal_id="lexicon:m132b",
        )[0]

    return render_case(text, lexicon=snapshot, lexicon_proposal=build)


def store_at(path: Path) -> LexiconStore:
    return LexiconStore(
        data_dir=path, locale="en-US", config=fixture_config(),
        stopwords=WordList(locale="en-US", words=frozenset()), clock=lambda: FIXED,
    )


def offer_of(
    result: CorrectionCandidates, chosen: str, offer_id: str,
) -> ResolvedOffer:
    """The resolved offer for choosing the row that writes `chosen`."""

    index = next(
        position for position, row in enumerate(result.candidates) if row.applied_text == chosen
    )
    return ResolvedOffer(
        offer_id, "u",
        tuple(OfferRow(row.kind, row.final_span, row.learning) for row in result.candidates),
        "chosen", chosen_indices=(index,), mutation_success=True,
        prepared_phones=SPELLINGS, prepared_identity=IDENTITY,
    )


# ---------------------------------------------------------------------------
# The frequency term and the pair score (V5)
# ---------------------------------------------------------------------------


def test_a_rarer_target_scores_lower_and_the_reverse_pair_higher() -> None:
    down, down_counts = term("there", "their")
    up, up_counts = term("their", "there")
    assert down == pytest.approx(math.log(600 / 3_000))
    assert (down_counts, up_counts) == ((600, 3_000), (3_000, 600))
    assert up == pytest.approx(-down)
    scoring = LexiconScoringConfig()
    rarer = score_catalog_pair(
        buckets=ContextBuckets(), scoring=scoring, frequency=down, frequency_counts=down_counts
    )
    likelier = score_catalog_pair(
        buckets=ContextBuckets(), scoring=scoring, frequency=up, frequency_counts=up_counts
    )
    assert rarer.score < 0.5 < likelier.score
    assert (rarer.frequency, rarer.frequency_counts) == (down, (600, 3_000))
    # The weight scales the term and nothing else.
    assert term("there", "their", weight=0.25)[0] == pytest.approx(0.25 * down)


def test_an_unlisted_word_takes_the_floor_count() -> None:
    value, counts = term("meet", "zyzzyva")
    assert counts == (COUNTS.floor, 80_000)
    assert value == pytest.approx(math.log(COUNTS.floor / 80_000))
    # Lookups fold: casing never changes a count.
    assert term("Meet", "MEAT") == term("meet", "meat")


def test_equal_counts_and_a_zero_weight_are_neutral() -> None:
    value, counts = term("hear", "here")
    assert (value, counts) == (0.0, (500, 500))
    scoring = LexiconScoringConfig()
    assert score_catalog_pair(
        buckets=ContextBuckets(), scoring=scoring, frequency=value, frequency_counts=counts
    ).score == 0.5
    flat, flat_counts = term("meet", "mete", weight=0.0)
    assert flat == 0.0
    # The counts are still reported, so evidence shows what the weight ignored.
    assert flat_counts == (100, 80_000)
    # w = 0 is the flat base M129 shipped: history alone moves the score.
    history = LearnedEvidence(selected=3, rejected=3, near={"school": (3, 0)})
    parts = score_catalog_pair(
        buckets=ContextBuckets(near=("school",)), evidence=history, boost=0.5,
        scoring=scoring, frequency=flat, frequency_counts=flat_counts,
    )
    assert parts.context > 0
    assert parts.z == pytest.approx(parts.context + 0.5)


def test_frequency_context_and_boost_add_up_to_the_score_they_report() -> None:
    history = LearnedEvidence(selected=3, rejected=3, near={"school": (3, 0)})
    parts = score_catalog_pair(
        buckets=ContextBuckets(near=("school",)), evidence=history, boost=0.5,
        scoring=LexiconScoringConfig(), frequency=-1.5, frequency_counts=(1, 4),
    )
    assert parts.context > 0 and parts.context_support == 3
    assert parts.z == pytest.approx(parts.frequency + parts.context + parts.boost)
    assert parts.score == pytest.approx(1.0 / (1.0 + math.exp(-parts.z)))
    # A catalog pair has no phonetic, prior or common-word term.
    assert (parts.p, parts.similarity, parts.prior, parts.common_word_penalty) == (1.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    ("heard_word", "target"),
    [
        ("their", "they're"),
        ("they're", "their"),
        # A typographic apostrophe is the same contraction.
        ("they’re", "their"),
        ("their", "they’re"),
    ],
)
def test_a_pair_with_an_apostrophe_is_neutral(heard_word: str, target: str) -> None:
    # No contraction has a count of its own, so the floor must not stand in.
    assert term(heard_word, target) == (0.0, None)


def test_no_list_and_a_heard_phrase_are_neutral() -> None:
    assert catalog_frequency_term("meet", "mete", None, LexiconScoringConfig()) == (0.0, None)
    # A phrase has no count; the floor would hand its target a meaningless boost.
    assert term("all ready", "meet") == (0.0, None)


# ---------------------------------------------------------------------------
# The two settings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [-0.1, True, "1", math.inf])
def test_the_frequency_weight_must_be_a_non_negative_number(value: object) -> None:
    with pytest.raises((TypeError, ValueError), match="catalog_frequency_weight"):
        LexiconScoringConfig(catalog_frequency_weight=value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [-0.1, 1.5, True, math.nan])
def test_the_catalog_bar_must_be_a_score(value: object) -> None:
    with pytest.raises((TypeError, ValueError), match="min_catalog_score"):
        LexiconChooserConfig(min_catalog_score=value)  # type: ignore[arg-type]


def test_both_settings_load_from_toml_and_join_the_generation() -> None:
    base = load_config_text("")
    changed = load_config_text(
        "[lexicon.scoring]\ncatalog_frequency_weight = 0.25\n"
        "[lexicon.chooser]\nmin_catalog_score = 0.2\n"
    )
    assert changed.lexicon.scoring.catalog_frequency_weight == 0.25
    assert changed.lexicon.chooser.min_catalog_score == 0.2
    assert changed.configuration_generation != base.configuration_generation


def test_the_shipped_configuration_authors_both_settings_and_they_are_honored() -> None:
    raw = tomllib.loads(Path(DEFAULT_CONFIG_PATH).read_text(encoding="utf-8"))["lexicon"]
    shipped = load_config(DEFAULT_CONFIG_PATH).lexicon
    assert shipped.scoring.catalog_frequency_weight == raw["scoring"]["catalog_frequency_weight"]
    assert shipped.chooser.min_catalog_score == raw["chooser"]["min_catalog_score"]


# ---------------------------------------------------------------------------
# The engine: ranking, the catalog bar on both paths (V5)
# ---------------------------------------------------------------------------


def test_the_engine_ranks_a_likely_alternative_and_drops_a_rare_one() -> None:
    result = engine("we meet at noon")
    (row,) = result.candidates
    assert (row.kind, row.resulting_text, row.score_base) == (
        "homophone", "we meat at noon", "catalog_frequency",
    )
    assert row.components is not None
    assert row.components.frequency == pytest.approx(math.log(9_000 / 80_000))
    assert row.components.frequency_counts == (9_000, 80_000)
    assert row.score == pytest.approx(9_000 / 89_000)
    (dropped,) = cutoff_exclusions(result)
    # The source id is a hash, so the detail names the pair and its score.
    assert (dropped.kind, dropped.source_id, dropped.final_span) == (  # type: ignore[attr-defined]
        "homophone", MEET.target_id("mete"), (3, 7),
    )
    assert dropped.detail == f"'meet'->'mete' score={100 / 80_100:.4f}"  # type: ignore[attr-defined]
    assert result.replay_count == 0


def test_the_bar_and_the_weight_are_the_configured_ones() -> None:
    listed = engine("we meet at noon", config=fixture_config(cutoff=0.0))
    assert [row.applied_text for row in listed.candidates] == ["meat", "mete"]
    assert cutoff_exclusions(listed) == []
    # A bar between the two scores keeps neither; at the score itself it keeps the row.
    assert engine("we meet at noon", config=fixture_config(cutoff=0.2)).candidates == ()
    flat = engine("we meet at noon", config=fixture_config(weight=0.0))
    assert {row.score for row in flat.candidates} == {0.5}
    assert len(flat.candidates) == 2
    # Without a list every pair is neutral, exactly as before M132B.
    unranked = engine("we meet at noon", frequencies=None)
    assert {row.score for row in unranked.candidates} == {0.5}
    assert all(
        row.components is not None and row.components.frequency_counts is None
        for row in unranked.candidates
    )


def test_the_bar_runs_on_the_record_path_before_any_replay_is_spent() -> None:
    case = render_case("meet")
    listed = engine(case=case, config=fixture_config(cutoff=0.0))
    cut = engine(case=case)
    assert [row.applied_text for row in listed.candidates] == ["Meat", "Mete"]
    (kept,) = cut.candidates
    assert (kept.applied_text, kept.applied_text_source) == ("Meat", "replay")
    # The dropped row built no candidate and replayed nothing.
    assert cut.replay_count == listed.replay_count - 1
    (dropped,) = cutoff_exclusions(cut)
    # The record path scores the recognized word, not the capitalized visible one.
    assert dropped.detail == f"'meet'->'mete' score={100 / 80_100:.4f}"  # type: ignore[attr-defined]
    assert "candidate_no_change" not in {value.reason for value in cut.exclusions}


def test_the_bar_never_faces_undo_vocabulary_or_learned_rows() -> None:
    # The highest possible bar: every catalog pair is dropped, nothing else is.
    strict = fixture_config(cutoff=1.0)
    catalog = HomophoneCatalog(sets=(("principal", "principle"),))
    linked = LearnedMatchEntry("link", "cube", kind="vocabulary", vocabulary_id="v_kubernetes")
    own = LearnedMatchEntry("pair", "principle", "principal")
    result = engine(
        "cube and principle", snapshot=lexicon_of(kubernetes()), learned=(linked, own),
        config=strict, homophones=catalog,
    )
    assert {row.kind for row in result.candidates} == {"vocabulary", "learned"}
    assert [value.kind for value in cutoff_exclusions(result)] == ["homophone"]  # type: ignore[attr-defined]
    # Matcher rows keep the matcher's formula: no frequency term, with or without a list.
    assert all(
        row.components is not None
        and (row.components.frequency, row.components.frequency_counts) == (0.0, None)
        and row.score_base == "matcher"
        for row in result.candidates
    )
    vocabulary = kubernetes()
    undo = engine(
        case=case_of("cooper netties", vocabulary), snapshot=lexicon_of(vocabulary),
        config=strict, homophones=catalog,
    )
    assert "undo" in {row.kind for row in undo.candidates}


def test_the_record_path_learns_from_the_recognized_spelling() -> None:
    result = engine(case=render_case("night"), homophones=MIXED, frequencies=EVEN)
    spelling = next(row for row in result.candidates if row.applied_text == "Nite")
    (identity,) = spelling.learning
    # Recognition wrote "night"; the capital is the renderer's.
    assert (spelling.kind, spelling.expected_visible) == ("variant", "Night")
    assert (identity.target_kind, identity.heard, identity.heard_source) == (
        "variant", "night", "recognition",
    )


@pytest.mark.parametrize(
    ("row_kind", "recognized", "expected"),
    [
        ("variant", "night", "variant"),
        ("variant", "Night", "variant"),
        # Not a spelling of "nite": never a context-free spelling preference.
        ("variant", "knight", "homophone"),
        ("variant", "nit", "homophone"),
        ("variant", "good night", "homophone"),
        ("homophone", "night", "homophone"),
    ],
)
def test_only_a_reviewed_variant_pair_teaches_a_spelling_preference(
    row_kind: str, recognized: str, expected: str
) -> None:
    assert _recognized_pair_kind(row_kind, recognized, "nite", MIXED) == expected


# ---------------------------------------------------------------------------
# Another locale (V13, scoring part): data only, no English rule
# ---------------------------------------------------------------------------


def test_a_french_fixture_scores_and_ranks_with_neutral_elisions() -> None:
    french = HomophoneCatalog(sets=(("c'est", "s'est", "ces", "ses"),), locale="fr-FR")
    counts = WordFrequencies("fr-FR", {"ces": 4_000, "ses": 1_000, "enfants": 900})
    by_score = fixture_config(catalog_last=False)
    result = choices("ses enfants", homophones=french, frequencies=counts, config=by_score)
    rows = {row.applied_text: row for row in result.candidates}
    assert set(rows) == {"ces", "c'est", "s'est"}
    assert result.candidates[0].applied_text == "ces"
    assert rows["ces"].components.frequency == pytest.approx(math.log(4))  # type: ignore[union-attr]
    for elision in ("c'est", "s'est"):
        parts = rows[elision].components
        assert parts is not None
        assert (parts.frequency, parts.frequency_counts, parts.score) == (0.0, None, 0.5)
    # From an elision, typographic or not, every pair is neutral.
    for text in ("c’est enfants", "c'est enfants"):
        neutral = choices(text, homophones=french, frequencies=counts, config=by_score)
        assert {row.applied_text for row in neutral.candidates} == {"s'est", "ces", "ses"}
        assert {row.score for row in neutral.candidates} == {0.5}


# ---------------------------------------------------------------------------
# Variant rows: kind, tag and evidence (V25)
# ---------------------------------------------------------------------------


def test_a_variant_row_has_its_own_kind_tag_id_and_learning_key() -> None:
    gray = HomophoneCatalog(variants=(("gray", "grey"),))
    counts = WordFrequencies("en-US", {"gray": 900, "grey": 300})
    (row,) = engine("the wall is gray", homophones=gray, frequencies=counts).candidates
    assert (row.kind, row.resulting_text) == ("variant", "the wall is grey")
    assert _correction_row_source(row.kind) == "spelling"
    assert row.source_id == gray.variant_target_id("grey")
    # Scored and cut like any catalog pair.
    assert row.score_base == "catalog_frequency"
    assert row.components is not None
    assert row.components.frequency == pytest.approx(math.log(300 / 900))
    (identity,) = row.learning
    assert identity.target_kind == "variant"
    assert identity.key == correction_key("variant", "gray", "grey")
    assert identity.key != correction_key("homophone", "gray", "grey")
    rare = WordFrequencies("en-US", {"gray": 90_000, "grey": 100})
    cut = engine("the wall is gray", homophones=gray, frequencies=rare)
    assert cut.candidates == ()
    assert [value.kind for value in cutoff_exclusions(cut)] == ["variant"]  # type: ignore[attr-defined]


def test_every_other_kind_is_its_own_tag() -> None:
    assert [_correction_row_source(kind) for kind in ("undo", "vocabulary", "learned", "homophone")] == [  # type: ignore[arg-type]
        "undo", "vocabulary", "learned", "homophone",
    ]


def test_homophone_evidence_never_feeds_a_variant_row_nor_the_reverse() -> None:
    def history(kind: str, target: str) -> LearnedMatchEntry:
        return LearnedMatchEntry(
            f"lc_{kind}_{target}", "night", target, kind=kind,  # type: ignore[arg-type]
            override_boost=1.0, was_selected=False,
        )

    crossed = engine(
        "night", homophones=MIXED, frequencies=EVEN,
        learned=(history("homophone", "nite"), history("variant", "knight")),
    )
    assert {row.applied_text for row in crossed.candidates} == {"nite", "knight"}
    assert all(row.components.boost == 0.0 for row in crossed.candidates)  # type: ignore[union-attr]
    own = engine(
        "night", homophones=MIXED, frequencies=EVEN,
        learned=(history("variant", "nite"), history("homophone", "knight")),
    )
    assert all(row.components.boost == 1.0 for row in own.candidates)  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# Variant auto-apply: the learned spelling pair only (V25)
# ---------------------------------------------------------------------------


def test_a_learned_variant_applies_without_context_where_a_homophone_does_not() -> None:
    (applied,) = matched("chili", variant())
    parts = applied.components
    # No context at all, and the common-word penalty is charged and cleared.
    assert parts.context == 0.0 and parts.common_word_penalty > 0
    assert parts.score >= fixture_config().scoring.apply_threshold
    assert (applied.disposition, applied.learned_kind, applied.written) == (
        "applied", "variant", "chilli",
    )
    (same_history,) = matched("chili", variant(kind="homophone"))
    assert same_history.components == parts
    assert same_history.disposition == "offer_only_entry"


@pytest.mark.parametrize(
    ("learned_heard", "text"),
    [
        ("chili", "Chili"),
        ("chili", "CHILI"),
        ("ma'am", "ma’am"),
        ("a  lot", "a lot"),
    ],
)
def test_the_exemption_follows_the_spelling_key_and_needs_no_phones(
    learned_heard: str, text: str
) -> None:
    learned = variant(heard=learned_heard, heard_phones=(), phones_identity="")
    result = match_segment(
        text, build_lexicon_index(snapshot_of(), (learned,)), {},
        config=fixture_config(), common_words=common(),
    )
    candidate = heard(result.candidates, text)
    assert candidate.heard_phones == ()
    assert candidate.disposition == "applied"


@pytest.mark.parametrize("other", ["chilly", "chile"])
def test_another_spelling_with_identical_phones_is_only_offered(other: str) -> None:
    threshold = fixture_config().scoring.apply_threshold
    (candidate,) = matched(other, variant())
    # Identical phones through the learned route, and a score that would apply.
    assert (candidate.p, candidate.matched_source, candidate.learned_kind) == (1.0, "learned", "variant")
    assert candidate.score >= threshold
    assert candidate.disposition == "offer_only_entry"
    # Many selections, supported context and a boost change nothing: phones do
    # not establish a spelling preference. "chile" is in the same reviewed
    # variant group and inherits nothing either.
    strong = variant(
        evidence=LearnedEvidence(selected=10, near={"pepper": (10, 0)}), override_boost=2.0
    )
    backed = heard(matched(f"pepper {other}", strong), other)
    assert backed.components.context > 0 and backed.components.context_support >= 3
    assert backed.components.boost == 2.0 and backed.score >= threshold
    assert backed.disposition == "offer_only_entry"
    assert heard(matched("pepper chili", strong), "chili").disposition == "applied"


def test_selections_disable_and_the_global_switch_still_gate_a_variant() -> None:
    (once,) = matched("chili", variant(evidence=LearnedEvidence(selected=1)))
    assert once.disposition == "offer_only_entry"
    (disabled,) = matched("chili", variant(override_disabled=True))
    assert disabled.disposition == "suppressed_by_learned_disable"
    (switched_off,) = matched("chili", variant(), config=fixture_config(auto_replace=False))
    assert switched_off.disposition == "offer_only_global"
    # A disabled pair also loses its catalog row; the group's other rows stay.
    result = engine(
        "chili", learned=(variant(override_disabled=True),), homophones=CHILI, frequencies=None,
    )
    assert {row.applied_text: row.kind for row in result.candidates} == {
        "chile": "variant", "chilly": "homophone",
    }


def test_rendering_applies_the_learned_pair_and_leaves_the_other_spelling() -> None:
    snapshot = learned_snapshot(variant())
    # A variant route alone is something to match: the lexicon is not "empty".
    assert LexiconProposer(fixture_config()).short_circuit(snapshot) is None
    assert LexiconProposer(fixture_config()).short_circuit(
        learned_snapshot(variant(was_selected=False))
    ) == ("empty", "")
    assert evidence_of(rendered("chili", snapshot)).final_intrinsic_text == "Chilli"
    unchanged = evidence_of(rendered("chilly", snapshot))
    assert unchanged.final_intrinsic_text == "Chilly"
    # The match is kept for `correct that`, where choosing it is the user's call.
    assert [value.candidate.disposition for value in unchanged.near_misses] == ["offer_only_entry"]


def test_choosing_the_other_spelling_learns_a_separate_homophone_on_both_paths(
    tmp_path: Path,
) -> None:
    snapshot = learned_snapshot(variant())
    prepared = PreparedPronunciations(dict(SPELLINGS), IDENTITY)
    fresh = engine(
        "chilly", snapshot=snapshot, pronunciations=prepared, homophones=HomophoneCatalog(),
    )
    retained = engine(
        case=rendered("chilly", snapshot), snapshot=snapshot, pronunciations=prepared,
        homophones=HomophoneCatalog(),
    )
    variant_key = correction_key("variant", "chili", "chilli")
    homophone_key = correction_key("homophone", "chilly", "chilli")
    for result, source in ((fresh, "observed"), (retained, "recognition")):
        (row,) = result.candidates
        (identity,) = row.learning
        # A learned suggestion, never a catalog variant row with a spelling tag.
        assert row.kind == "learned"
        assert (identity.target_kind, identity.heard, identity.replacement, identity.heard_source) == (
            "homophone", "chilly", "chilli", source,
        )
        assert identity.key == homophone_key

    store = store_at(tmp_path)
    chosen = LearningIdentity(
        "chili", (), "", "variant", "chilli", "chilli", (0, 5), ContextBuckets(), 0
    )
    for index in range(2):
        store.apply_correction(ResolvedOffer(
            f"v{index}", "u", (OfferRow("variant", (0, 5), (chosen,)),), "chosen",
            chosen_indices=(0,), mutation_success=True,
            prepared_phones=SPELLINGS, prepared_identity=IDENTITY,
        ))
    before = store.correction(variant_key)
    assert (before.kind, before.counts.selected) == ("variant", 2)
    # Repeated choices of the phonetic suggestion, on either path.
    for index, result in enumerate((fresh, retained, fresh)):
        store.apply_correction(offer_of(result, result.candidates[0].applied_text, f"h{index}"))
    # The variant pair's counts and context were neither copied nor touched.
    assert store.correction(variant_key) == before
    learned = store.correction(homophone_key)
    assert (learned.kind, learned.counts.selected, learned.counts.rejected) == ("homophone", 3, 0)
    assert {value.key for value in store.corrections()} == {variant_key, homophone_key}
    # Without supporting context, neither route may apply to "chilly".
    result = match_segment(
        "chilly", build_lexicon_index(store.snapshot()), SPELLINGS,
        config=fixture_config(), common_words=ORDINARY, phones_identity=IDENTITY,
    )
    assert {value.learned_kind for value in result.candidates} == {"homophone", "variant"}
    assert {value.disposition for value in result.candidates} == {"offer_only_entry"}


# ---------------------------------------------------------------------------
# Mixed groups: the kind belongs to the pair (V28)
# ---------------------------------------------------------------------------


def test_a_mixed_group_gives_each_pair_one_row_of_its_own_kind() -> None:
    night = engine("night", homophones=MIXED, frequencies=EVEN)
    knight = engine("knight", homophones=MIXED, frequencies=EVEN)
    assert {row.applied_text: row.kind for row in night.candidates} == {
        "nite": "variant", "knight": "homophone",
    }
    assert {row.applied_text: _correction_row_source(row.kind) for row in night.candidates} == {
        "nite": "spelling", "knight": "homophone",
    }
    assert {row.applied_text: row.kind for row in knight.candidates} == {
        "night": "homophone", "nite": "homophone",
    }
    for result in (night, knight):
        # One row per pair: nothing was left for the duplicate pass to settle.
        assert len(result.candidates) == 2
        assert "duplicate_result" not in {value.reason for value in result.exclusions}
        assert all(
            row.learning[0].target_kind == row.kind and row.source_id.startswith(f"{row.kind}_")
            for row in result.candidates
        )


def test_each_pair_of_a_mixed_group_learns_and_applies_under_its_own_kind(
    tmp_path: Path,
) -> None:
    store = store_at(tmp_path)
    rounds = fixture_config().learning.auto_apply_min_selected
    for text, target in (("night", "nite"), ("knight", "night")):
        for index in range(rounds):
            result = engine(
                text, homophones=MIXED, frequencies=EVEN, snapshot=store.snapshot(),
            )
            store.apply_correction(offer_of(result, target, f"{text}{index}"))
    entries = {value.key: value for value in store.corrections()}
    spelling = entries[correction_key("variant", "night", "nite")]
    word = entries[correction_key("homophone", "knight", "night")]
    assert (spelling.kind, spelling.counts.selected, spelling.counts.rejected) == ("variant", rounds, 0)
    assert (word.kind, word.counts.selected, word.counts.rejected) == ("homophone", rounds, 0)
    # Each pair holds only its own evidence: no key of the other kind exists.
    assert correction_key("homophone", "night", "nite") not in entries
    assert correction_key("variant", "knight", "night") not in entries
    assert entries[correction_key("homophone", "night", "knight")].counts.rejected == rounds

    def dictated(text: str) -> LexiconCandidate:
        (candidate,) = match_segment(
            text, build_lexicon_index(store.snapshot()), {},
            config=fixture_config(), common_words=common(),
        ).candidates
        return candidate

    spelled = dictated("night")
    assert (spelled.written, spelled.components.context, spelled.disposition) == ("nite", 0.0, "applied")
    other_word = dictated("knight")
    assert (other_word.written, other_word.disposition) == ("night", "offer_only_entry")
    # `corrections.json` stores the new kind as it stores the others.
    assert store.close(5)
    assert {value.key: value.kind for value in store_at(tmp_path).corrections()} == {
        key: value.kind for key, value in entries.items()
    }


# ---------------------------------------------------------------------------
# The runtime call
# ---------------------------------------------------------------------------


def test_the_session_ranks_catalog_rows_with_the_configured_frequency_list(
    tmp_path: Path,
) -> None:
    session, _backend, _chooser, _pointer = _live_selection_session(tmp_path)
    outcome, _events = _run(session, "opening", "correct that")
    assert outcome.status == "success"
    offer = session._correction_controller.active_offer()
    assert offer is not None
    counts = session.config.word_frequencies
    row = next(value for value in offer.result.candidates if value.resulting_text == "right")
    # Pins the argument: without it the pair is neutral and the chooser's
    # ranking silently goes flat.
    assert row.score_base == "catalog_frequency"
    assert row.components.frequency_counts == (counts.count("right"), counts.count("write"))


def test_the_session_shows_a_variant_row_with_the_spelling_tag(tmp_path: Path) -> None:
    base = app_config()
    listed = replace(
        base,
        homophone_catalog=HomophoneCatalog(variants=(("gray", "grey"),)),
        # Every pair listed, whatever the shipped counts say about "grey".
        lexicon=replace(base.lexicon, chooser=replace(base.lexicon.chooser, min_catalog_score=0.0)),
    )
    session, _backend, chooser, _pointer = _live_selection_session(
        tmp_path, selected="gray", app_config=listed,
    )
    outcome, _events = _run(session, "opening", "correct that")
    assert outcome.status == "success"
    # The shipped sound-alikes of "gray" are listed too; the variant row is the one under test.
    (row,) = [value for value in chooser.snapshot.rows if value.text == "grey"]
    assert row.source == "spelling"
    offer = session._correction_controller.active_offer()
    assert offer is not None
    (candidate,) = [value for value in offer.result.candidates if value.applied_text == "grey"]
    assert candidate.kind == "variant"
    assert candidate.learning[0].key == correction_key("variant", "gray", "grey")


def test_the_explanation_names_the_pair_the_bar_dropped() -> None:
    result = engine("we meet at noon")
    event = CorrectionOffered(
        "offer", "utt", "selection", "we meet at noon", "we meet at noon", 1, 1,
        ("1",), result.candidates, result.exclusions, "ok", "", "uia", (), 0, 1.0, 2.0, 3.0,
    )
    (excluded,) = [
        dict(value.fields) for value in project_runtime_event(event)
        if value.code == "dictation.correction_exclusion"
    ]
    assert excluded["reason"] == "below_min_catalog_score"
    assert excluded["detail"].startswith("'meet'->'mete' score=")
