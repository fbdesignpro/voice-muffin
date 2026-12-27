# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""benchmark_phonetics --chooser, M132B: the homophone fixtures' catalog rank report."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from tests.test_chooser_benchmark_m132 import service
from tests.test_lexicon_matcher_m127 import FakeProvider, write_corpus
from voice_muffin.core.config import AppConfig, load_config_text
from voice_muffin.devtools.benchmark_phonetics import (
    HOMOPHONES_FILE,
    ExpectedAlternative,
    catalog_rank,
    hit_counts,
    load_homophones,
    run_chooser,
)
from voice_muffin.devtools.benchmark_phonetics import main as benchmark_main
from voice_muffin.lexicon.correction_candidates import CorrectionCandidate
from voice_muffin.lexicon.word_frequencies import WordFrequencies
from voice_muffin.phonetics.pronunciation import PronunciationService
from voice_muffin.transcription.homophones import HomophoneCatalog

CATALOG = HomophoneCatalog(sets=(("their", "there", "they're"), ("meet", "meat", "mete")))
COUNTS = WordFrequencies("en-US", {"there": 3000, "their": 600, "meet": 2000, "meat": 1500, "mete": 1})


def written(kind: str, span: tuple[int, int], applied: str) -> CorrectionCandidate:
    return CorrectionCandidate(kind, span, "x", applied, "text", span, "case_pattern", 0.5, None, "id")  # type: ignore[arg-type]


def config_with(*, weight: float, cutoff: float) -> AppConfig:
    """Explicit fixture settings: the report is checked at these, never at the tuned values."""
    config = replace(load_config_text(""), homophone_catalog=CATALOG, word_frequencies=COUNTS)
    lexicon = replace(
        config.lexicon,
        scoring=replace(config.lexicon.scoring, catalog_frequency_weight=weight),
        chooser=replace(config.lexicon.chooser, min_catalog_score=cutoff, catalog_last=True),
    )
    return replace(config, lexicon=lexicon)


def write_homophones(directory: Path, *records: tuple[str, str, str, str]) -> None:
    lines = ["// comment lines are skipped"]
    for case_id, text, word, replacement in records:
        start = text.index(word)
        lines.append(json.dumps({"id": case_id, "text": text, "expected": [
            {"start": start, "end": start + len(word), "replacement": replacement}]}))
    (directory / HOMOPHONES_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_the_catalog_rank_is_the_first_catalog_row_writing_the_member_over_the_span() -> None:
    wanted = ExpectedAlternative(15, 20, "there")
    rows = (
        written("vocabulary", (15, 20), "there"),  # not a catalog row
        written("homophone", (15, 20), "they're"),  # another member
        written("homophone", (0, 2), "there"),  # no overlap
        written("variant", (15, 20), "There"),  # casefolded match
    )
    assert catalog_rank(rows, wanted) == 4
    assert catalog_rank(rows[:3], wanted) is None


def test_homophone_records_load_with_their_member_and_span(tmp_path: Path) -> None:
    write_homophones(tmp_path, ("h0", "we should meet their at noon", "their", "there"))
    (sentence,) = load_homophones(tmp_path / HOMOPHONES_FILE)
    assert (sentence.case_id, sentence.expected) == ("h0", (ExpectedAlternative(15, 20, "there"),))
    (tmp_path / "bad.jsonl").write_text('{"text": "x", "expected": ["there"]}\n', encoding="utf-8")
    with pytest.raises(TypeError, match="list of objects"):
        load_homophones(tmp_path / "bad.jsonl")


def test_the_report_ranks_lists_and_names_the_cut_for_each_fixture(tmp_path: Path) -> None:
    write_corpus(tmp_path, applies=True)
    write_homophones(
        tmp_path,
        ("h0", "we should meet their at noon", "their", "there"),
        ("h1", "they will meet out justice", "meet", "mete"),
    )
    outcome = run_chooser(config_with(weight=1.0, cutoff=0.05), tmp_path, service())
    first, second = outcome.homophones
    # their->there outranks the neutral they're and the meet->meat row.
    assert (first.case_id, first.replacement, first.rank, first.excluded) == ("h0", "there", 1, "")
    # mete is two thousand times rarer than meet: below the cutoff, and the report says so.
    assert second.rank is None
    assert second.excluded.startswith("below_min_catalog_score 'meet'->'mete'")
    assert hit_counts(outcome.homophones) == (1, 1, 1)
    # h0 lists there, they're and meat; h1 lists meat.
    assert (outcome.homophone_sentences, outcome.homophone_catalog_rows) == (2, 4)
    assert outcome.catalog_rows_each == 2.0
    # A smaller weight moves the same pair above the same cutoff.
    lighter = run_chooser(config_with(weight=0.25, cutoff=0.05), tmp_path, service())
    assert [hit.rank for hit in lighter.homophones] == [1, 2]


def test_a_corpus_without_homophone_fixtures_reports_none(tmp_path: Path) -> None:
    write_corpus(tmp_path, applies=True)
    outcome = run_chooser(config_with(weight=1.0, cutoff=0.05), tmp_path, service())
    assert (outcome.homophones, outcome.catalog_rows_each) == ((), 0.0)


def test_the_chooser_flag_prints_the_homophone_section(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    write_corpus(tmp_path, applies=True)
    write_homophones(tmp_path, ("h0", "we should meet their at noon", "their", "there"))
    monkeypatch.setattr(
        "voice_muffin.devtools.benchmark_phonetics.PronunciationService",
        lambda config: PronunciationService(config, provider=FakeProvider()),
    )
    benchmark_main(("--chooser", "--corpus", str(tmp_path)))
    printed = capsys.readouterr().out
    assert "homophone alternatives" in printed
    assert "catalog rows each" in printed
    assert "h0" in printed
