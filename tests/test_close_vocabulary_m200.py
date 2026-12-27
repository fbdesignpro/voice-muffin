# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M200 step 4: close custom vocabulary in `correct that`, and the single-ordinary-word rule (L4)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from tests.test_correction_candidates_m129 import evidence_of
from tests.test_lexicon_matcher_m127 import common, entry, lexicon_config
from tests.test_lexicon_rendering_m128 import case_of, lexicon_of
from voice_muffin.core.config import (
    LexiconChooserConfig,
    LexiconScoringConfig,
    LexiconSoundAlikesConfig,
)
from voice_muffin.lexicon.correction_candidates import (
    CorrectionCandidates,
    build_correction_candidates,
)
from voice_muffin.lexicon.matcher import build_lexicon_index, match_segment
from voice_muffin.lexicon.model import LearnedMatchEntry, VocabularyEntry
from voice_muffin.lexicon.pronunciation_prep import PreparedPronunciations
from voice_muffin.lexicon.scoring import (
    ContextBuckets,
    LearnedEvidence,
    LexiconScoringContext,
    score_close_vocabulary,
)
from voice_muffin.phonetics.sound_distance import InsertionClass, PhoneDistances, SubstitutionGroup
from voice_muffin.transcription.homophones import HomophoneCatalog

# One phone per character, so every similarity below is worked by hand.
TABLE = PhoneDistances(
    locale="en-US",
    groups=(
        SubstitutionGroup(0.3, (("d", "t"),)),
        SubstitutionGroup(0.4, (("ɛ", "ɪ"),)),
        SubstitutionGroup(0.5, (("ɛ", "ʌ"),)),
        SubstitutionGroup(0.55, (("æ", "ɛ"),)),
    ),
    weak=InsertionClass(0.5, ("ə",)),
)
SETTINGS = LexiconSoundAlikesConfig(enabled=True, vocabulary_min_similarity=0.8, weight=4.0)
PHONES = PreparedPronunciations(
    {"get": tuple("ɡɛt"), "hub": tuple("hʌb"), "push": tuple("pʊʃ"), "it": tuple("ɪt"), "to": tuple("tə"),
     "please": tuple("pliz"), "the": tuple("ðə"), "thing": tuple("θɪŋ"), "now": tuple("naʊ"),
     "sight": tuple("saɪt"), "a": ("ə",), "cooper": tuple("kupɚ"), "netties": tuple("nɛɾiz")},
    "fake:1",
)
NO_PHONES = PreparedPronunciations(status="provider_unavailable")


def stamped(value: VocabularyEntry) -> VocabularyEntry:
    """Phones cached under the prepared identity, so `correct that` keeps them."""
    return replace(value, pronunciations=tuple(
        replace(pronunciation, identity="fake:1") if pronunciation.phones else pronunciation
        for pronunciation in value.pronunciations
    ))


def git() -> VocabularyEntry:
    return stamped(entry("v_git", "Git", written_phones="ɡɪt"))


def github() -> VocabularyEntry:
    return stamped(entry("v_github", "GitHub", written_phones="ɡɪthʌb"))


def choices(text: str, *vocabulary: VocabularyEntry, settings: LexiconSoundAlikesConfig = SETTINGS,
            **kwargs: object) -> CorrectionCandidates:
    values: dict[str, object] = {
        "snapshot": lexicon_of(*vocabulary), "context": LexiconScoringContext(), "pronunciations": PHONES,
        "homophones": HomophoneCatalog(), "config": lexicon_config(sound_alikes=settings),
        "common_words": common("get", "hub", "push", "it", "to", "the", "a", "please", "thing", "now"),
        "phone_distances": TABLE,
    }
    values.update(kwargs)
    return build_correction_candidates(text, **values)  # type: ignore[arg-type]


def rows(result: CorrectionCandidates) -> list[tuple[str, str, str]]:
    return [(row.kind, row.applied_text, row.score_base) for row in result.candidates]


# -- the close pass -----------------------------------------------------------------------


def test_a_short_entry_one_close_phone_away_is_listed() -> None:
    result = choices("get", git())
    assert rows(result) == [("vocabulary", "Git", "sound_alike")]
    (row,) = result.candidates
    # 1 - 0.4 / 3: the vowel pair's cost over three phones.
    expected = score_close_vocabulary(similarity=1 - 0.4 / 3, min_similarity=0.8, weight=4.0,
                                      buckets=ContextBuckets(), scoring=LexiconScoringConfig())
    assert row.components == expected and row.components.common_word_penalty == 0
    assert (row.learning[0].target_kind, row.learning[0].target_id) == ("vocabulary", "v_git")
    # Without the switch only the matcher runs, and three phones are too few for it.
    assert choices("get", git(), settings=replace(SETTINGS, enabled=False)).candidates == ()


def test_ordinary_heard_words_are_listed_despite_the_common_word_penalty() -> None:
    result = choices("push it to get hub", github())
    assert rows(result) == [("vocabulary", "GitHub", "sound_alike")]
    assert result.candidates[0].expected_visible == "get hub"
    # The matcher found it too, and the penalty kept it under the offer bar.
    assert ("below_offer", "v_github") in {(value.reason, value.source_id) for value in result.exclusions}


def test_the_matchers_own_row_wins_a_duplicate() -> None:
    kubernetes = stamped(entry("v_kubernetes", "Kubernetes", written_phones="kubɚnɛɾiz"))
    result = choices("cooper netties", kubernetes)
    assert rows(result) == [("vocabulary", "Kubernetes", "matcher")]


def test_a_weaker_close_neighbour_of_the_same_entry_is_dropped() -> None:
    # "a get hub" is one weak phone further from GitHub than "get hub".
    result = choices("a get hub", github())
    assert rows(result) == [("vocabulary", "GitHub", "sound_alike")]
    assert result.candidates[0].expected_visible == "get hub"
    assert ("weaker_overlap", "v_github", (0, 9)) in {
        (value.reason, value.source_id, value.final_span) for value in result.exclusions}


def test_close_rows_have_no_scope_budget_but_the_column_cap_holds() -> None:
    entries = (
        stamped(entry("v_ged", "Ged", written_phones="ɡɛd")),  # 0.90
        git(),  # 0.867
        stamped(entry("v_gut", "Gut", written_phones="ɡʌt")),  # 0.833
        stamped(entry("v_gat", "Gat", written_phones="ɡæt")),  # 0.817
    )
    config = lexicon_config(sound_alikes=SETTINGS, chooser=LexiconChooserConfig(column_view=True, column_max_choices=3))
    result = choices("please get the thing now", *entries, config=config)
    assert [row.applied_text for row in result.candidates] == ["Ged", "Git", "Gut"]
    assert ("column_row_limit", "v_gat") in {(value.reason, value.source_id) for value in result.exclusions}


def test_nothing_without_phones_or_a_table() -> None:
    assert choices("get", git(), pronunciations=NO_PHONES).candidates == ()
    missing = choices("get", git(), phone_distances=None)
    assert missing.candidates == ()
    assert [(value.reason, value.kind, value.detail) for value in missing.exclusions
            if value.kind == "vocabulary"] == [
        ("sound_alikes_unavailable", "vocabulary", "no phone-distance table for this locale")]


def test_the_record_path_replays_a_close_row_on_what_was_heard() -> None:
    case = case_of("push it to get hub", github())
    evidence = evidence_of(case)
    # Dictation never runs the close pass: the record is what was heard.
    assert evidence.final_intrinsic_text == "Push it to get hub"
    result = choices(evidence.final_intrinsic_text, github(), evidence=evidence)
    (row,) = [value for value in result.candidates if value.kind == "vocabulary"]
    assert (row.applied_text, row.resulting_text, row.applied_text_source) == (
        "GitHub", "Push it to GitHub", "replay")
    assert (row.learning[0].heard, row.learning[0].heard_source) == ("get hub", "recognition")


@pytest.mark.parametrize("value", [0.0, 1.0])
def test_vocabulary_min_similarity_must_lie_strictly_inside_zero_and_one(value: float) -> None:
    with pytest.raises(ValueError, match="vocabulary_min_similarity"):
        LexiconSoundAlikesConfig(vocabulary_min_similarity=value)


# -- L4: one ordinary word ------------------------------------------------------------------

SCORING = LexiconScoringConfig(
    # Explicit fixture weights: what the rule holds back, and what it does not.
    apply_threshold=0.85, offer_threshold=0.35, similarity_weight=4.0, common_word_penalty=3.0,
    prior_smoothing=1.0, context_smoothing=0.5, context_min_support=2, context_weight_near=1.0,
    context_clip=3.0,
)


def linked(heard: str, entry_id: str, written: str, phones: str, evidence: LearnedEvidence) -> LearnedMatchEntry:
    return LearnedMatchEntry(f"lc_{entry_id}_{heard.replace(' ', '_')}", heard, written, kind="vocabulary",
                             vocabulary_id=entry_id, heard_phones=tuple(phones), phones_identity="fake:1",
                             evidence=evidence)


def disposition(text: str, target: VocabularyEntry, *learned: LearnedMatchEntry,
                scoring: LexiconScoringConfig = SCORING, heard: str | None = None) -> str:
    from tests.test_lexicon_matcher_m127 import snapshot_of

    result = match_segment(
        text, build_lexicon_index(snapshot_of(target), learned), PHONES.phones,
        config=lexicon_config(scoring=scoring), common_words=common("get", "hub", "sight", "commit", "pie", "torch"),
    )
    found = [value for value in result.candidates if value.entry_id == target.id
             and (heard is None or value.heard == heard)]
    return found[0].disposition if found else "none"


TWO = LearnedEvidence(selected=2)
IN_CONTEXT = LearnedEvidence(selected=3, near={"commit": (3, 0)})


@pytest.mark.parametrize("penalty", [3.0, 0.0])
def test_a_learned_route_needs_context_for_one_ordinary_word(penalty: float) -> None:
    scoring = replace(SCORING, common_word_penalty=penalty)
    route = linked("get", "v_git", "Git", "ɡɛt", TWO)
    assert disposition("get", git(), route, scoring=scoring) == "offer_only_entry"
    assert disposition("get commit", git(), linked("get", "v_git", "Git", "ɡɛt", IN_CONTEXT),
                       scoring=scoring, heard="get") == "applied"


@pytest.mark.parametrize("penalty", [3.0, 0.0])
def test_history_on_the_entrys_own_pronunciation_needs_context_too(penalty: float) -> None:
    scoring = replace(SCORING, common_word_penalty=penalty)
    site = entry("v_site", "Site", written_phones="saɪt")
    history = linked("sight", "v_site", "Site", "saɪt", TWO)
    expected = "offer_only_entry"
    if penalty == 0.0:
        # Without the penalty identical phones apply on their own strength,
        # and a selection never stops a word applying.
        expected = "applied"
    assert disposition("sight", site, history, scoring=scoring) == expected
    assert disposition("sight", site, scoring=scoring) == ("applied" if penalty == 0.0 else "common_word_guard")


def test_an_entry_that_applies_alone_still_applies_after_selections() -> None:
    strong = entry("v_site", "Site", written_phones="saɪt", boost=2.0)
    assert disposition("sight", strong) == "applied"
    assert disposition("sight", strong, linked("sight", "v_site", "Site", "saɪt", TWO)) == "applied"


def test_a_two_word_form_still_applies_after_two_selections() -> None:
    pytorch = entry("v_pytorch", "PyTorch", written_phones="paɪtɔɹtʃ")
    route = linked("pie torch", "v_pytorch", "PyTorch", "paɪtɔɹtʃ", TWO)
    phones = {"pie": tuple("paɪ"), "torch": tuple("tɔɹtʃ")}
    from tests.test_lexicon_matcher_m127 import snapshot_of

    result = match_segment(
        "pie torch", build_lexicon_index(snapshot_of(pytorch), (route,)), phones,
        config=lexicon_config(scoring=SCORING), common_words=common("pie", "torch"),
    )
    assert [value.disposition for value in result.candidates if value.entry_id == "v_pytorch"] == ["applied"]
