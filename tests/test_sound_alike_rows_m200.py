# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M200 step 3: shipped sound-alike rows in `correct that`, their learning, and their tools."""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tests.m18_helpers import render_case
from tests.m133_helpers import learn, service_at
from tests.test_authoring_devtools_m133 import lexicon as lexicon_cli
from tests.test_correction_candidates_m129 import evidence_of
from tests.test_learning_rules_m132 import entry_for, learning
from tests.test_lexicon_matcher_m127 import common, entry, lexicon_config
from tests.test_lexicon_rendering_m128 import case_of, lexicon_of, offer_only
from tests.test_manager_presenter_m133 import harness, labels
from voice_muffin.authoring.records import LEARNED_SOUND_ALIKES, learned_category
from voice_muffin.core.config import (
    LexiconChooserConfig,
    LexiconLearningConfig,
    LexiconScoringConfig,
    LexiconSoundAlikesConfig,
)
from voice_muffin.devtools import command_repl
from voice_muffin.devtools.prepare_sound_alikes import Generated, render
from voice_muffin.lexicon.common_words import WordList
from voice_muffin.lexicon.correction_candidates import (
    CorrectionCandidates,
    build_correction_candidates,
)
from voice_muffin.lexicon.learning import (
    CorrectionCounts,
    LearningIdentity,
    OfferRow,
    ResolvedOffer,
    apply_updates,
    correction_key,
    reduce_offer,
)
from voice_muffin.lexicon.matcher import build_lexicon_index, match_segment
from voice_muffin.lexicon.model import LearnedMatchEntry
from voice_muffin.lexicon.pronunciation_prep import PreparedPronunciations
from voice_muffin.lexicon.scoring import (
    ContextBuckets,
    LearnedEvidence,
    LexiconScoringContext,
    score_sound_alike,
)
from voice_muffin.lexicon.sound_alikes import (
    SoundAlikes,
    load_default_sound_alikes,
    load_sound_alikes,
)
from voice_muffin.lexicon.store import LexiconStore
from voice_muffin.lexicon.word_frequencies import WordFrequencies
from voice_muffin.phonetics.sound_distance import PhoneDistances
from voice_muffin.recognition.casing import casing_lexicon_from_data
from voice_muffin.transcription.homophones import HomophoneCatalog

NO_PHONES = PreparedPronunciations(status="provider_unavailable")
CATALOG = HomophoneCatalog((("meet", "meat", "mete"),))
# Isolated settings: every value the tests depend on is stated here, not read
# from the shipped configuration.
SETTINGS = LexiconSoundAlikesConfig(
    enabled=True, narrow_max_words=2, narrow_column_max_choices=8, wide_max_rows=3,
    wide_min_score=0.5, min_score=0.05, weight=4.0, frequency_weight=0.25, context_weight=0.5,
)
# Similarities in hundredths. With weight 4 over a 0.70 floor and no frequency
# list: 0.90 scores 0.79, 0.88 0.69, 0.86 0.57, 0.80 0.21, 0.78 0.13,
# 0.77 0.11, and 0.72 0.03 (below `min_score`).
LISTS = {
    "beach": (("peach", 90), ("bitch", 88), ("breach", 86), ("beaches", 78), ("pitch", 77),
              ("bench", 72)),
    "sand": (("sound", 80),),
    "meet": (("meat", 95), ("melt", 90)),
    "right": (("ride", 80),),
    "hive": (("i've", 85),),
    "i've": (("hive", 85),),
}
BEACH_ROWS = ["peach", "bitch", "breach", "beaches", "pitch"]


def write_alikes(path: Path, lists: dict[str, tuple[tuple[str, int], ...]] = LISTS) -> SoundAlikes:
    text = render(
        Generated(lists), locale="en-US", provider="fake:1",
        frequencies=WordFrequencies(locale="en-US", counts={"beach": 1}), table=PhoneDistances(locale="en-US"),
        extra_words=None, exclusions=None, target_min_count=1, min_similarity=0.7, max_per_word=20,
    )
    path.write_bytes(text.encode("utf-8"))
    return load_sound_alikes(path)


@pytest.fixture(scope="module")
def alikes(tmp_path_factory: pytest.TempPathFactory) -> SoundAlikes:
    return write_alikes(tmp_path_factory.mktemp("m200") / "sound-alikes.en-US.txt")


def config_of(settings: LexiconSoundAlikesConfig = SETTINGS, **changes: object) -> object:
    return lexicon_config(sound_alikes=settings, **changes)


def columns(**changes: object) -> LexiconChooserConfig:
    return LexiconChooserConfig(column_view=True, **changes)  # type: ignore[arg-type]


def choices(text: str, alikes: SoundAlikes | None, **kwargs: object) -> CorrectionCandidates:
    values: dict[str, object] = {
        "snapshot": lexicon_of(), "context": LexiconScoringContext(), "pronunciations": NO_PHONES,
        "homophones": CATALOG, "config": config_of(), "common_words": common(), "sound_alikes": alikes,
    }
    values.update(kwargs)
    return build_correction_candidates(text, **values)  # type: ignore[arg-type]


def sound_rows(result: CorrectionCandidates) -> list[str]:
    return [row.applied_text for row in result.candidates if row.kind == "sound_alike"]


def reasons(result: CorrectionCandidates, reason: str) -> list[str]:
    """The pairs one exclusion reason names, from its detail."""
    return [value.detail for value in result.exclusions if value.reason == reason]


# -- lookup, score and bar ----------------------------------------------------------------


def test_a_word_lists_its_sound_alikes_scored_by_sound_frequency_and_context(alikes: SoundAlikes) -> None:
    counts = {word: 100 for word in ("beach", "bitch", "breach", "beaches", "pitch", "bench")}
    frequencies = WordFrequencies(locale="en-US", counts={**counts, "peach": 50})
    config = config_of()
    result = choices("beach", alikes, frequencies=frequencies, config=config)
    assert sound_rows(result) == BEACH_ROWS
    peach = result.candidates[0]
    expected = score_sound_alike(
        similarity=0.90, min_similarity=0.70, weight=4.0, buckets=ContextBuckets(),
        context_weight=0.5, scoring=config.scoring,  # type: ignore[attr-defined]
        frequency=0.25 * math.log(50 / 100), frequency_counts=(50, 100),
    )
    assert peach.components == expected
    assert peach.components.p == 0.90 and peach.score_base == "sound_alike"
    assert (peach.final_span, peach.resulting_text, peach.source_id) == ((0, 5), "peach", alikes.target_id("peach"))
    (identity,) = peach.learning
    assert (identity.heard, identity.target_kind, identity.target_id, identity.heard_source) == (
        "beach", "sound_alike", "peach", "observed")
    # 0.72 scores under `min_score`: its own bar and reason, with the pair in the detail.
    (detail,) = reasons(result, "below_min_sound_alike_score")
    assert detail.startswith("'beach'->'bench' score=")
    assert not reasons(result, "below_min_catalog_score")


def test_a_catalog_pair_keeps_its_reviewed_row_and_a_disabled_pair_is_skipped(alikes: SoundAlikes) -> None:
    rows = [(row.kind, row.applied_text) for row in choices("meet", alikes).candidates]
    assert ("homophone", "meat") in rows and ("sound_alike", "meat") not in rows
    assert ("sound_alike", "melt") in rows
    disabled = LearnedMatchEntry("lc_melt", "meet", "melt", kind="sound_alike", override_disabled=True)
    assert "melt" not in sound_rows(choices("meet", alikes, learned=(disabled,)))


def test_sound_alikes_use_their_own_bar_and_score_base_never_the_catalog_ones(alikes: SoundAlikes) -> None:
    strict = config_of(chooser=LexiconChooserConfig(column_view=False, min_catalog_score=0.99))
    result = choices("meet", alikes, config=strict)
    # The catalog bar drops the reviewed rows and leaves the sound-alike alone.
    assert [(row.kind, row.applied_text) for row in result.candidates] == [("sound_alike", "melt")]
    assert {value.kind for value in result.exclusions if value.reason == "below_min_catalog_score"} == {"homophone"}
    raised = config_of(replace(SETTINGS, min_score=0.9))
    excluded = choices("meet", alikes, config=raised)
    assert sound_rows(excluded) == []
    assert reasons(excluded, "below_min_sound_alike_score")[0].startswith("'meet'->'melt'")


# -- scope ---------------------------------------------------------------------------------


def test_a_narrow_target_gets_a_deep_column(alikes: SoundAlikes) -> None:
    deep = choices("beach", alikes, config=config_of(chooser=columns(column_max_choices=3)))
    assert sound_rows(deep) == BEACH_ROWS
    assert [len(column.rows) for column in deep.columns] == [5]
    capped = choices("beach", alikes, config=config_of(replace(SETTINGS, narrow_column_max_choices=3),
                                                      chooser=columns(column_max_choices=3)))
    assert sound_rows(capped) == BEACH_ROWS[:3]
    assert [value.reason for value in capped.exclusions if value.kind == "sound_alike"][-2:] == [
        "column_row_limit", "column_row_limit"]


@pytest.mark.parametrize("chooser", [LexiconChooserConfig(column_view=False), columns()])
def test_a_wide_target_keeps_the_best_rows_wherever_they_fall(alikes: SoundAlikes, chooser: object) -> None:
    text = "we sat on the beach in the sand"
    result = choices(text, alikes, config=config_of(chooser=chooser))
    # Three on "beach" and none on "sand" (0.21, under the wide bar).
    assert sound_rows(result) == ["peach", "bitch", "breach"]
    assert {row.final_span for row in result.candidates} == {(14, 19)}
    limited = reasons(result, "sound_alike_scope_limit")
    assert [detail.split(" ")[0] for detail in limited] == ["'beach'->'beaches'", "'beach'->'pitch'", "'sand'->'sound'"]
    fewer = choices(text, alikes, config=config_of(replace(SETTINGS, wide_max_rows=2), chooser=chooser))
    assert sound_rows(fewer) == ["peach", "bitch"]
    assert [value.kind for value in fewer.exclusions if value.reason == "sound_alike_scope_limit"].count(
        "sound_alike") == 4
    # A row over the bar that the spent allowance cut says so, with its pair and score.
    (spent,) = [detail for detail in reasons(fewer, "sound_alike_scope_limit") if detail.endswith(" spent")]
    assert spent.startswith("'beach'->'breach' score=") and spent.endswith(" wide_max_rows=2 spent")
    none = choices(text, alikes, config=config_of(replace(SETTINGS, wide_max_rows=0), chooser=chooser))
    assert sound_rows(none) == [] and none.candidates == ()


def test_a_column_full_of_catalog_rows_spends_none_of_the_wide_allowance(alikes: SoundAlikes) -> None:
    text = "meet me on the beach today"
    config = config_of(replace(SETTINGS, wide_max_rows=2), chooser=columns(column_max_choices=2))
    result = choices(text, alikes, config=config)
    assert [(row.kind, row.applied_text) for row in result.candidates] == [
        ("homophone", "meat"), ("homophone", "mete"), ("sound_alike", "peach"), ("sound_alike", "bitch")]
    melt = next(value for value in result.exclusions if value.source_id == alikes.target_id("melt"))
    # Cut by the column cap, so the allowance still holds both "beach" rows.
    assert melt.reason == "column_row_limit"


def test_a_duplicate_spends_none_of_the_wide_allowance_in_the_flat_list(alikes: SoundAlikes) -> None:
    route = LearnedMatchEntry("lc_peach", "beach", "peach", kind="sound_alike",
                              evidence=LearnedEvidence(selected=1))
    text = "we sat on the beach in the sand"
    result = choices(text, alikes, learned=(route,), config=config_of(replace(SETTINGS, wide_max_rows=2)))
    assert [(row.kind, row.applied_text) for row in result.candidates] == [
        ("learned", "peach"), ("sound_alike", "bitch"), ("sound_alike", "breach")]
    assert "duplicate_result" in {value.reason for value in result.exclusions if value.kind == "sound_alike"}
    # The column view drops the copy before any cap, as a duplicate route.
    column = choices(text, alikes, learned=(route,), config=config_of(chooser=columns()))
    assert "duplicate_route" in {value.reason for value in column.exclusions if value.kind == "sound_alike"}
    assert sound_rows(column) == ["bitch", "breach"]


@pytest.mark.parametrize("catalog_last", [True, False])
def test_sound_alikes_sort_after_every_other_row(alikes: SoundAlikes, catalog_last: bool) -> None:
    meetup = offer_only(entry("v_meetup", "Meetup", ("meet", "meet")))
    config = config_of(chooser=LexiconChooserConfig(column_view=False, catalog_last=catalog_last))
    result = choices("meet", alikes, snapshot=lexicon_of(meetup), config=config)
    kinds = [row.kind for row in result.candidates]
    assert kinds[-1] == "sound_alike" and kinds.count("sound_alike") == 1
    melt = result.candidates[-1]
    others = result.candidates[:-1]
    # It outscores the reviewed rows and still follows them.
    assert all(melt.score > row.score for row in others if row.kind == "homophone")
    if catalog_last:
        assert kinds[:-1] == ["vocabulary", "homophone", "homophone"]
    else:
        # The other rows keep their order by score alone, as before M200.
        assert [row.score for row in others] == sorted((row.score for row in others), reverse=True)


# -- display spelling ------------------------------------------------------------------------


def test_the_display_spelling_comes_from_the_casing_lexicon(alikes: SoundAlikes) -> None:
    casing = casing_lexicon_from_data({"schema_version": 1, "locale": "en-US", "entries": {"i've": "I've"}})
    assert sound_rows(choices("hive", alikes, casing=casing)) == ["I've"]
    assert sound_rows(choices("hive", alikes)) == ["i've"]
    # A mid-sentence "I've" is written with its capital anywhere, so it says
    # nothing about position and its alternative stays lower-case.
    assert sound_rows(choices("so I've gone", alikes, casing=casing)) == ["hive"]
    assert sound_rows(choices("so I've gone", alikes)) == ["Hive"]


# -- switch and availability --------------------------------------------------------------------


def test_the_switch_and_an_unavailable_list(alikes: SoundAlikes, tmp_path: Path) -> None:
    off = choices("beach", alikes, config=config_of(replace(SETTINGS, enabled=False)))
    assert off.candidates == () and not any(value.kind == "sound_alike" for value in off.exclusions)
    missing = choices("beach", None)
    assert missing.candidates == ()
    assert [(value.reason, value.detail) for value in missing.exclusions if value.kind == "sound_alike"] == [
        ("sound_alikes_unavailable", "no sound-alike list for this locale")]
    path = tmp_path / "sound-alikes.en-US.txt"
    broken = write_alikes(path)
    path.write_bytes(path.read_bytes().replace(b"peach:0.90", b"peach:0.91"))
    result = choices("meet", broken)
    # The chooser still opens with its other sources, and says why.
    assert [row.kind for row in result.candidates] == ["homophone", "homophone"]
    (unavailable,) = [value for value in result.exclusions
                      if value.reason == "sound_alikes_unavailable" and value.kind == "sound_alike"]
    assert "does not match its header digest" in unavailable.detail


# -- record path --------------------------------------------------------------------------------


def test_a_recognized_word_is_anchored_to_what_was_heard(alikes: SoundAlikes) -> None:
    evidence = evidence_of(render_case("beach"))
    result = choices(evidence.final_intrinsic_text, alikes, evidence=evidence)
    rows = [row for row in result.candidates if row.kind == "sound_alike"]
    assert [row.applied_text for row in rows] == ["Peach", "Bitch", "Breach", "Beaches", "Pitch"]
    peach = rows[0]
    assert peach.applied_text_source == "replay"
    (identity,) = peach.learning
    assert (identity.heard, identity.heard_source, identity.segment_index) == ("beach", "recognition", 0)


def test_a_word_render_rules_wrote_gets_no_sound_alike_row(alikes: SoundAlikes) -> None:
    case = case_of("write", entry("v_right", "Right", ("write", "write")))
    evidence = evidence_of(case)
    assert evidence.final_intrinsic_text == "Right"
    result = choices("Right", alikes, evidence=evidence)
    assert sound_rows(result) == []
    (differs,) = [value for value in result.exclusions if value.reason == "sound_alike_heard_differs"]
    assert (differs.final_span, differs.detail) == ((0, 5), "visible='Right'")


def test_a_check_replay_that_differs_lists_no_sound_alike_row(alikes: SoundAlikes) -> None:
    evidence = evidence_of(render_case("beach"))
    # A stable non-text field differs, so the check fails with identical text.
    altered = replace(evidence.render_basis.proposal, proposal_id="text-proposal:different-generated-id")
    evidence = replace(evidence, render_basis=replace(evidence.render_basis, proposal=altered))
    result = choices(evidence.final_intrinsic_text, alikes, evidence=evidence)
    assert result.replay_count == 1
    assert sound_rows(result) == []
    assert "sound_alike_heard_differs" in {value.reason for value in result.exclusions}


# -- learning -----------------------------------------------------------------------------------


def sound_alike(heard: str, written: str, span: tuple[int, int] = (0, 5), *,
                near: tuple[str, ...] = ()) -> LearningIdentity:
    return LearningIdentity(heard, (), "", "sound_alike", written.casefold(), written, span,
                            ContextBuckets(near=near), 0)


def test_choosing_a_sound_alike_learns_its_own_kind(alikes: SoundAlikes) -> None:
    row = choices("beach", alikes).candidates[0]
    (identity,) = row.learning
    assert identity.key == correction_key("sound_alike", "beach", "peach")
    peach, bitch = sound_alike("beach", "peach"), sound_alike("beach", "bitch")
    updates = reduce_offer(ResolvedOffer(
        "run:1", "u1", (OfferRow("sound_alike", (0, 5), (peach,)), OfferRow("sound_alike", (0, 5), (bitch,))),
        "chosen", chosen_indices=(0,), mutation_success=True,
    ))
    result = apply_updates({}, updates, learning=learning(), scoring=LexiconScoringConfig(), now="2026-12-05T12:00:00Z")
    assert {value.kind for value in result.entries.values()} == {"sound_alike"}
    # The unchosen row teaches too: a rejection, never a selection.
    assert result.entries[bitch.key].counts.rejected == 1
    assert result.entries[bitch.key].last_selected is None


def test_a_full_store_evicts_never_selected_sound_alikes_first() -> None:
    selected = sound_alike("aa", "x")
    never = sound_alike("cc", "x")
    existing = {
        selected.key: entry_for(selected, counts=CorrectionCounts(offered=1, selected=1),
                                last_selected="2026-01-01T00:00:00Z"),
        never.key: entry_for(never, counts=CorrectionCounts(offered=5, rejected=5)),
    }
    fresh = sound_alike("dd", "x", (0, 2))
    updates = reduce_offer(ResolvedOffer("run:1", "u1", (OfferRow("sound_alike", (0, 2), (fresh,)),), "chosen",
                                         chosen_indices=(0,), mutation_success=True))
    result = apply_updates(existing, updates, learning=learning(max_entries=2), scoring=LexiconScoringConfig(),
                           now="2026-12-05T12:00:00Z")
    assert set(result.entries) == {selected.key, fresh.key}
    assert set(result.evicted) == {never.key}


STOP = WordList(locale="en-US", words=frozenset({"the", "a", "to"}))


def _selections(tmp_path: Path, rounds: int) -> LexiconStore:
    config = lexicon_config(
        scoring=LexiconScoringConfig(
            # Explicit fixture weights, as the homophone test states them.
            apply_threshold=0.85, offer_threshold=0.35, similarity_weight=4.0,
            common_word_penalty=3.0, context_smoothing=0.5, context_min_support=2,
            context_weight_near=1.0, context_clip=3.0,
        ),
        learning=LexiconLearningConfig(homophone_min_context_events=3),
    )
    store = LexiconStore(data_dir=tmp_path, locale="en-US", config=config, stopwords=STOP,
                         clock=lambda: datetime(2026, 12, 5, 12, 0, tzinfo=UTC))
    identity = sound_alike("beach", "peach", (2, 7), near=("ripe",))
    for index in range(rounds):
        store.apply_correction(ResolvedOffer(
            f"o{index}", "u", (OfferRow("sound_alike", (2, 7), (identity,)),),
            "chosen", chosen_indices=(0,), mutation_success=True,
        ))
    return store


def _beach(store: LexiconStore, text: str) -> object:
    result = match_segment(
        text, build_lexicon_index(store.snapshot()), {}, config=store.config,
        common_words=common("i", "beach", "peach", "a", "ripe", "sandy"), stopwords=STOP.words,
    )
    return next(candidate for candidate in result.candidates if candidate.heard == "beach")


def test_a_chosen_sound_alike_applies_only_where_its_context_was_learned(tmp_path: Path) -> None:
    store = _selections(tmp_path, 3)
    (entry_value,) = store.snapshot().learned
    assert entry_value.kind == "sound_alike"
    applied = _beach(store, "a ripe beach")
    assert applied.disposition == "applied"  # type: ignore[attr-defined]
    assert applied.written == "peach"  # type: ignore[attr-defined]
    # Elsewhere, without its context, it is offered and never applied.
    assert _beach(store, "a sandy beach").disposition == "offer_only_entry"  # type: ignore[attr-defined]
    assert _beach(_selections(tmp_path / "two", 2), "a ripe beach").disposition == "offer_only_entry"  # type: ignore[attr-defined]


@pytest.mark.parametrize("context_weight", [0.0, 0.5, 1.0])
def test_learned_context_moves_the_row_at_the_reduced_rate(alikes: SoundAlikes, context_weight: float) -> None:
    scoring = LexiconScoringConfig(context_min_support=2, context_weight_near=1.0)
    history = LearnedMatchEntry("lc_peach", "beach", "peach", kind="sound_alike", was_selected=False,
                                evidence=LearnedEvidence(selected=3, rejected=3, near={"ripe": (3, 0)}))
    config = config_of(replace(SETTINGS, context_weight=context_weight), scoring=scoring)
    row = next(value for value in choices("ripe beach", alikes, learned=(history,), config=config).candidates
               if value.applied_text == "peach")
    full = score_sound_alike(similarity=0.9, min_similarity=0.7, weight=4.0, buckets=ContextBuckets(near=("ripe",)),
                             evidence=history.evidence, context_weight=1.0, scoring=scoring)
    assert full.context > 0
    assert row.components.context == pytest.approx(context_weight * full.context)
    assert row.components.z == pytest.approx(4.0 * full.similarity + context_weight * full.context)


def test_the_manager_files_sound_alikes_in_their_own_group(tmp_path: Path) -> None:
    h = harness(tmp_path)
    key = learn(h.service, sound_alike("beach", "peach"))
    assert learned_category(h.service.store.correction(key), h.service.store.authoring()) is LEARNED_SOUND_ALIKES
    h.presenter.published()
    h.run()
    h.presenter.select_tab("corrections")
    assert labels(h) == {"Sound-alikes": ["beach → peach"]}


# -- tools ----------------------------------------------------------------------------------------


def test_corrections_show_scores_a_never_selected_sound_alike(tmp_path: Path) -> None:
    shipped = load_default_sound_alikes("en-US")
    assert shipped is not None
    first, second = (value.target for value in shipped.lookup("beach")[:2])
    service = service_at(tmp_path)
    chosen, rejected = sound_alike("beach", first), sound_alike("beach", second)
    service.store.apply_correction(ResolvedOffer(
        "run:1", "u1", (OfferRow("sound_alike", (0, 5), (chosen,)), OfferRow("sound_alike", (0, 5), (rejected,))),
        "chosen", chosen_indices=(0,), mutation_success=True, counting_basis=service.store.counting_basis,
    ))
    assert service.store.close(5)
    shown = lexicon_cli(tmp_path, "corrections", "show", rejected.key)
    assert "disposition=sound_alike_offer" in shown
    assert "Sound-alikes" in shown


def test_the_repl_preview_lists_a_sound_alike_for_one_word(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = tmp_path / "config.toml"
    config.write_bytes(
        f'[lexicon]\ndata_dir = "{(tmp_path / "lexicon").as_posix()}"\n'
        "[lexicon.sound_alikes]\nenabled = true\n".encode()
    )
    command_repl.main(
        packs_dir=Path("config/commands"), utterance="correct that", live=False, config_path=config,
        app=None, window_title=None, correction_record_text="beach",
    )
    output = capsys.readouterr().out
    assert "Correction preview only: text='beach'" in output
    assert "kind=sound_alike" in output
