# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""benchmark_phonetics --chooser, M132D: the column-view report and the member ranker (V46)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from tests.test_chooser_benchmark_m132 import service
from tests.test_chooser_benchmark_m132b import CATALOG, config_with, write_homophones
from tests.test_correction_candidates_m129 import choices
from tests.test_lexicon_matcher_m127 import FakeProvider, entry, lexicon_config, write_corpus
from tests.test_lexicon_rendering_m128 import lexicon_of
from voice_muffin.core.config import AppConfig
from voice_muffin.devtools.benchmark_phonetics import (
    HOMOPHONES_FILE,
    MULTI_HOMOPHONES_FILE,
    UNCHANGED_FILE,
    ExpectedAlternative,
    catalog_rank,
    column_fix,
    run_chooser,
    run_column_chooser,
    writes_member,
)
from voice_muffin.devtools.benchmark_phonetics import main as benchmark_main
from voice_muffin.lexicon.correction_candidates import CorrectionCandidate
from voice_muffin.phonetics.pronunciation import PronunciationService
from voice_muffin.transcription.homophones import HomophoneCatalog


def row(span: tuple[int, int], old: str, new: str, kind: str = "homophone") -> CorrectionCandidate:
    return CorrectionCandidate(kind, span, old, new, "text", span, "case_pattern", 0.5, None, "id")  # type: ignore[arg-type]


def with_view(config: AppConfig, column_view: bool) -> AppConfig:
    lexicon = config.lexicon
    return replace(config, lexicon=replace(lexicon, chooser=replace(lexicon.chooser, column_view=column_view)))


def write_multi(directory: Path, *records: tuple[str, str, tuple[tuple[str, str], ...]]) -> None:
    """Records as (id, text, ((wrong word, member), ...)); each wrong word's first occurrence."""
    lines = ["// comment lines are skipped"]
    for case_id, text, edits in records:
        expected = []
        for word, member in edits:
            start = text.index(word)
            expected.append({"start": start, "end": start + len(word), "replacement": member})
        lines.append(json.dumps({"id": case_id, "text": text, "expected": expected}))
    (directory / MULTI_HOMOPHONES_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# The member ranker
# ---------------------------------------------------------------------------


def test_a_row_writes_the_member_only_over_the_expected_word() -> None:
    wanted = ExpectedAlternative(15, 20, "there")
    assert writes_member(row((15, 20), "their", "There"), wanted)  # case is ignored
    # Widened to its comma: the rest of the span is unchanged, so it counts.
    assert writes_member(row((15, 21), "their,", "there,"), wanted)
    assert not writes_member(row((15, 21), "their,", "there;"), wanted)
    assert not writes_member(row((15, 20), "their", "they're"), wanted)
    assert not writes_member(row((16, 20), "heir", "here"), wanted)  # does not cover the word


def test_the_catalog_rank_counts_a_row_widened_past_the_word() -> None:
    wanted = ExpectedAlternative(15, 20, "there")
    rows = (row((15, 21), "their,", "they're,"), row((15, 21), "their,", "there,"))
    assert catalog_rank(rows, wanted) == 2
    assert catalog_rank((row((15, 21), "their,", "there,", kind="vocabulary"),), wanted) is None


# ---------------------------------------------------------------------------
# Fixability and the fill share
# ---------------------------------------------------------------------------


def _columns(text: str, **kwargs: object):  # type: ignore[no-untyped-def]
    base = lexicon_config()
    config = replace(base, chooser=replace(base.chooser, column_view=True))
    return choices(text, homophones=CATALOG, config=config, **kwargs)


def test_fixable_needs_every_wrong_word_in_a_column_and_filled_needs_a_pick_in_each() -> None:
    text = "we meat their at noon"
    result = _columns(text)
    assert [column.text for column in result.columns] == ["meat", "their"]
    meat, their = ExpectedAlternative(3, 7, "meet"), ExpectedAlternative(8, 13, "there")
    assert column_fix(text, result, (meat, their)) == (True, True)
    # The "meat" column then reads as typed: fixable without a pick there.
    assert column_fix(text, result, (their,)) == (True, False)
    # No column over "noon": nothing can be picked for it.
    assert column_fix(text, result, (their, ExpectedAlternative(17, 21, "none"))) == (False, False)
    # A member the column does not list.
    assert column_fix(text, result, (ExpectedAlternative(8, 13, "thier"),)) == (False, False)


def test_two_wrong_words_in_one_merged_column_are_not_fixable_together() -> None:
    text = "their too"
    vocabulary = entry("v_thereto", "thereto", ("their too", "theirtoo"))
    catalog = HomophoneCatalog((("their", "there"), ("to", "too")))
    base = lexicon_config()
    config = replace(base, chooser=replace(base.chooser, column_view=True))
    result = choices(text, snapshot=lexicon_of(vocabulary), homophones=catalog, config=config)
    assert [column.text for column in result.columns] == ["their too"]
    both = (ExpectedAlternative(0, 5, "there"), ExpectedAlternative(6, 9, "to"))
    # One pick per column: each fix alone is listed, both together are not.
    assert column_fix(text, result, both) == (False, False)
    assert column_fix(text, result, both[:1]) == (True, True)


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------


def _corpus(directory: Path) -> None:
    write_corpus(directory, applies=True)
    with (directory / UNCHANGED_FILE).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"id": "u9", "text": "deploy cooper netties now"}) + "\n")
    write_homophones(directory, ("h0", "we should meet their at noon", "their", "there"))
    write_multi(
        directory,
        ("m0", "they will meat there friends", (("meat", "meet"), ("there", "their"))),
        ("m1", "we meat there at noon", (("meat", "meet"),)),
    )


@pytest.mark.parametrize("vocabulary", ["empty", "corpus"])
def test_the_column_report_measures_each_file_in_the_column_view(tmp_path: Path, vocabulary: str) -> None:
    _corpus(tmp_path)
    # Configured off: the report forces the column view on.
    config = with_view(config_with(weight=1.0, cutoff=0.0), False)
    outcome = run_column_chooser(config, tmp_path, service(), vocabulary=vocabulary)  # type: ignore[arg-type]
    assert (outcome.vocabulary, outcome.learned) == (vocabulary, "none")
    unchanged, single, multi = outcome.sets
    assert [value.subset for value in outcome.sets] == [UNCHANGED_FILE, HOMOPHONES_FILE, MULTI_HOMOPHONES_FILE]
    # The corpus vocabulary adds a column over "cooper netties"; the catalog adds none.
    assert unchanged.columns == (1 if vocabulary == "corpus" else 0)
    assert unchanged.off_target == unchanged.columns
    assert (single.columns, single.off_target) == (2, 1)  # "meet" is right, "their" is wrong
    # Third label: C and F go to the "meet" column's two rows, on its left.
    assert [(hit.replacement, hit.place, hit.label) for hit in single.words] == [("there", 1, "H")]
    assert [(value.case_id, value.listed, value.fixable, value.filled) for value in multi.details] == [
        ("m0", True, True, True), ("m1", True, True, False),
    ]
    assert sum(multi.rows_per_column) == multi.columns
    assert len(multi.engine_ms) == multi.sentences == 2


def test_the_flat_figures_ignore_the_configured_view(tmp_path: Path) -> None:
    _corpus(tmp_path)
    config = config_with(weight=1.0, cutoff=0.0)
    flat = run_chooser(with_view(config, False), tmp_path, service())
    assert run_chooser(with_view(config, True), tmp_path, service()) == flat


def test_the_chooser_flag_prints_both_column_reports_with_their_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    _corpus(tmp_path)
    monkeypatch.setattr(
        "voice_muffin.devtools.benchmark_phonetics.PronunciationService",
        lambda config: PronunciationService(config, provider=FakeProvider()),
    )
    benchmark_main(("--chooser", "--corpus", str(tmp_path)))
    printed = capsys.readouterr().out
    assert "numbered list, vocabulary: corpus, learned history: none" in printed
    assert "column view (report only); vocabulary: empty, learned history: none" in printed
    assert "column view (report only); vocabulary: corpus, learned history: none" in printed
    assert "fill share" in printed
    assert f"{UNCHANGED_FILE} + {HOMOPHONES_FILE} columns" in printed
    assert "m0       filled" in printed
