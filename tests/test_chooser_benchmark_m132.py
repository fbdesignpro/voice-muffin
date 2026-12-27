# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""benchmark_phonetics --chooser: rank arithmetic, plumbing, and a read-only corpus."""

import json
from pathlib import Path

import pytest

from tests.test_lexicon_matcher_m127 import FakeProvider, write_corpus
from voice_muffin.core.config import LexiconGateConfig, load_config_text
from voice_muffin.devtools.benchmark_phonetics import (
    NEAR_MISS_FILE,
    ChooserHit,
    ExpectedReplacement,
    chooser_rank,
    hit_counts,
    load_mixed,
    run_chooser,
    run_gate,
)
from voice_muffin.devtools.benchmark_phonetics import main as benchmark_main
from voice_muffin.lexicon.correction_candidates import CorrectionCandidate
from voice_muffin.phonetics.config import PhoneticsConfig
from voice_muffin.phonetics.pronunciation import PronunciationService


def row(kind: str, source_id: str, span: tuple[int, int]) -> CorrectionCandidate:
    return CorrectionCandidate(kind, span, "x", "y", "text", span, "case_pattern", 0.5, None, source_id)  # type: ignore[arg-type]


def service() -> PronunciationService:
    return PronunciationService(PhoneticsConfig(), provider=FakeProvider())


def test_the_rank_is_the_first_vocabulary_row_for_the_entry_overlapping_the_span() -> None:
    wanted = ExpectedReplacement(7, 21, "v_kub")
    rows = (
        row("homophone", "v_kub", (7, 21)),   # wrong kind
        row("vocabulary", "v_other", (7, 21)),  # wrong entry
        row("vocabulary", "v_kub", (0, 6)),   # no overlap
        row("vocabulary", "v_kub", (0, 14)),  # widened edit still overlaps
    )
    assert chooser_rank(rows, wanted) == 4
    assert chooser_rank(rows[:3], wanted) is None


def test_hit_counts_split_row_one_first_three_and_listed() -> None:
    hits = [ChooserHit("c", "v", "t", rank, None) for rank in (1, 2, 3, 4, None)]
    assert hit_counts(hits) == (1, 3, 4)


def test_the_chooser_report_runs_end_to_end_on_a_corpus_on_disk(tmp_path: Path) -> None:
    write_corpus(tmp_path, applies=True)
    text = "deploy kubernete now"
    (tmp_path / NEAR_MISS_FILE).write_text(
        json.dumps({"id": "n0", "text": text,
                    "expected": [{"start": 7, "end": 16, "entry_id": "v_kub"}]}) + "\n",
        encoding="utf-8",
    )
    outcome = run_chooser(load_config_text(""), tmp_path, service())
    (mixed,) = outcome.mixed
    assert (mixed.case_id, mixed.rank) == ("m0", 1)
    (near,) = outcome.near_miss
    assert near.case_id == "n0" and near.rank == 1
    assert near.best_p is not None and near.best_p < 1.0
    assert (outcome.unchanged_sentences, outcome.unchanged_rows) == (2, 0)
    assert load_mixed(tmp_path / NEAR_MISS_FILE)[0].text == text


def test_benchmark_runs_never_rewrite_the_corpus_vocabulary(tmp_path: Path) -> None:
    # The fixture is tracked; a run under another provider must not refresh it on disk.
    write_corpus(tmp_path, applies=True)
    before = (tmp_path / "vocabulary.json").read_bytes()
    limits = LexiconGateConfig(min_unchanged_sentences=1, min_mixed_sentences=1)
    outcome, _ = run_gate(load_config_text(""), tmp_path, limits, service())
    assert outcome.passed
    run_chooser(load_config_text(""), tmp_path, service())
    assert (tmp_path / "vocabulary.json").read_bytes() == before


def test_the_chooser_flag_prints_a_report_without_an_exit_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    write_corpus(tmp_path, applies=True)
    # Keep the CLI test independent of a native eSpeak installation.
    monkeypatch.setattr(
        "voice_muffin.devtools.benchmark_phonetics.PronunciationService",
        lambda config: PronunciationService(config, provider=FakeProvider()),
    )
    benchmark_main(("--chooser", "--corpus", str(tmp_path)))
    printed = capsys.readouterr().out
    assert "lexicon chooser quality" in printed
    assert "mixed replacements" in printed
