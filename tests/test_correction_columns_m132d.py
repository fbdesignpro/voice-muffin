# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M132D step 1: the column view in the candidate engine, its keys and its preview (V38, V44, V45)."""

from __future__ import annotations

import json
import tomllib
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.m18_helpers import render_case
from tests.test_correction_candidates_m129 import choices
from tests.test_lexicon_matcher_m127 import entry, lexicon_config
from tests.test_lexicon_rendering_m128 import case_of, lexicon_of, literal
from voice_muffin.core.config import (
    DEFAULT_CONFIG_PATH,
    LexiconChooserConfig,
    load_config,
    load_config_text,
)
from voice_muffin.core.grid import GRID_ALPHABET
from voice_muffin.devtools import correct_preview
from voice_muffin.lexicon.correction_candidates import (
    CorrectionCandidates,
    _cap_columns,
    column_row_display,
)
from voice_muffin.lexicon.model import LearnedMatchEntry
from voice_muffin.lexicon.scoring import LearnedEvidence
from voice_muffin.transcription.homophones import HomophoneCatalog
from voice_muffin.transcription.model import RenderReplay, TextRenderFailure
from voice_muffin.transcription.renderer import replay_render

THEIR_TOO = HomophoneCatalog((("their", "there"), ("to", "too")))
SENTENCE = HomophoneCatalog((("right", "write"), ("to", "two", "too"), ("principal", "principle")))


def column_config(**chooser: object):  # type: ignore[no-untyped-def]
    base = lexicon_config()
    return replace(base, chooser=replace(base.chooser, column_view=True, **chooser))  # type: ignore[arg-type]


def flat_config(**chooser: object):  # type: ignore[no-untyped-def]
    base = lexicon_config()
    return replace(base, chooser=replace(base.chooser, column_view=False, **chooser))  # type: ignore[arg-type]


def columns(result: CorrectionCandidates) -> list[tuple[str, list[tuple[str, str, str]]]]:
    """Each column's exact text and its rows as (label, kind, applied text), in order."""
    return [
        (column.text, [(result.labels[i], result.candidates[i].kind, result.candidates[i].applied_text)
                       for i in column.rows])
        for column in result.columns
    ]


def reasons(result: CorrectionCandidates) -> list[tuple[str, str | None, tuple[int, int] | None]]:
    return [(value.reason, value.kind, value.final_span) for value in result.exclusions]


def thereto():  # type: ignore[no-untyped-def]
    return entry("v_thereto", "thereto", ("their too", "theirtoo"))


def undo_case():  # type: ignore[no-untyped-def]
    # A literal no-op decision on each "write": two undo units, only the first
    # of which changes the text ("Write" at the sentence start).
    winner = literal(entry("winner", "write"))
    loser = entry("loser", "right", ("write", "write"), auto_replace=False)
    return case_of("write is here write", winner, loser), lexicon_of(winner, loser)


# ---------------------------------------------------------------------------
# Columns and rows (V38)
# ---------------------------------------------------------------------------


def test_contested_words_become_labelled_columns_left_to_right() -> None:
    result = choices("Write to the principle", config=column_config())
    assert result.view == "column"
    assert columns(result) == [
        ("Write", [("C", "homophone", "Right")]),
        ("principle", [("F", "homophone", "principal")]),
    ]
    assert [column.span for column in result.columns] == [(0, 5), (13, 22)]
    assert [row.resulting_text for row in result.candidates] == [
        "Right to the principle", "Write to the principal",
    ]


def test_a_merged_column_lists_single_edits_as_whole_column_text() -> None:
    text = "their too"
    result = choices(text, snapshot=lexicon_of(thereto()), homophones=THEIR_TOO, config=column_config())
    # The vocabulary row ranks before every catalog row (`catalog_last`).
    assert columns(result) == [("their too", [
        ("C", "vocabulary", "thereto"), ("F", "homophone", "there"), ("H", "homophone", "to"),
    ])]
    (column,) = result.columns
    shown = [column_row_display(text, column, row) for row in result.candidates]
    assert [value.text for value in shown] == ["thereto", "there too", "their to"]
    assert [value.text[slice(*value.changed_span)] for value in shown] == ["thereto", "there", "to"]
    # Each row is still one edit, bound to its own span.
    assert [row.final_span for row in result.candidates] == [(0, 9), (0, 5), (6, 9)]
    with pytest.raises(ValueError, match="inside its column"):
        column_row_display("their two", column, result.candidates[2])


def test_labels_follow_the_grid_alphabet_and_the_eleventh_is_a_digit() -> None:
    result = choices(" ".join(["write"] * 11), config=column_config(max_choices=len(GRID_ALPHABET)))
    assert result.labels == tuple(GRID_ALPHABET[:11])
    # Letters come first, so "one" is only needed from the eleventh alternative.
    assert result.labels[10] == "1"
    assert [len(column.rows) for column in result.columns] == [1] * 11


def test_the_column_and_overall_caps_name_their_reasons() -> None:
    capped = choices("to", homophones=SENTENCE, config=column_config(column_max_choices=1))
    assert len(capped.candidates) == 1
    assert ("column_row_limit", "homophone", (0, 2)) in reasons(capped)
    limited = choices("write write write", config=column_config(max_choices=2))
    assert [column.text for column in limited.columns] == ["write", "write"]
    assert ("choice_limit", "homophone", (12, 17)) in reasons(limited)


def test_undo_rows_take_their_sorted_place_and_their_own_replay_allowance() -> None:
    case, snapshot = undo_case()
    kwargs = {"case": case, "snapshot": snapshot, "homophones": HomophoneCatalog()}
    column = choices(config=column_config(max_choices=2), **kwargs)  # type: ignore[arg-type]
    assert columns(column) == [("write", [("C", "undo", "Write"), ("F", "vocabulary", "Right")])]
    assert ("choice_limit", "vocabulary", (14, 19)) in reasons(column)
    # Check, two undo units, one row: the units cannot use the row's replay.
    assert column.replay_count == 4 <= 1 + 2 * 2
    assert column.candidates[1].applied_text_source == "replay"
    # The flat list keeps one shared budget: the units spend it, the row is case-pattern text.
    flat = choices(config=flat_config(max_choices=2), **kwargs)  # type: ignore[arg-type]
    assert flat.view == "flat" and flat.columns == () and flat.labels == ()
    assert flat.replay_count == 3
    assert [(row.kind, row.applied_text_source) for row in flat.candidates] == [
        ("undo", "replay"), ("vocabulary", "case_pattern"),
    ]


def test_replays_stay_within_one_check_one_per_undo_unit_and_one_per_row() -> None:
    # Worst case for the bound: every undo unit is replayed and builds nothing,
    # and every kept row is replayed too.
    winner = literal(entry("winner", "write"))
    loser = entry("loser", "right", ("write", "write"), auto_replace=False)
    case = case_of("so write and write and write", winner, loser)
    result = choices(case=case, snapshot=lexicon_of(winner, loser), homophones=HomophoneCatalog(),
                     config=column_config(max_choices=2))
    found = [reason for reason, _, _ in reasons(result)]
    assert found.count("undo_no_change") == 2 and found.count("undo_not_built") == 1
    assert found.count("choice_limit") == 1
    assert [row.applied_text_source for row in result.candidates] == ["replay", "replay"]
    assert result.replay_count == 1 + 2 * 2


def test_a_widening_replay_merges_two_columns_and_the_cap_applies_again() -> None:
    case = render_case("write to the principle")

    def widening(basis, suppressed=frozenset(), added=(), *, probes=()):  # type: ignore[no-untyped-def]
        result = replay_render(basis, suppressed, added, probes=probes)
        proposal = result.proposal
        if proposal is None or not added or added[0].candidate.written != "right":
            return result
        # Stand-in for a replay whose effect reaches the next word. A real
        # proposal validates its length bookkeeping, so the engine gets a copy
        # of every field it reads, with only the text changed.
        text = proposal.rendered_text.replace("Right to", "Right two", 1)
        values = {field.name: getattr(proposal, field.name) for field in fields(proposal)}
        values.update(rendered_text=text, intrinsic_span=(0, len(text)))
        return SimpleNamespace(proposal=SimpleNamespace(**values))

    merged = choices(case=case, homophones=SENTENCE, config=column_config(), replay=widening)
    assert [column.text for column in merged.columns] == ["Write to", "principle"]
    first = merged.columns[0]
    assert merged.candidates[first.rows[0]].applied_text == "Right two"
    assert {merged.candidates[i].applied_text for i in first.rows[1:]} == {"two", "too"}
    assert merged.replay_count == 5  # the check and four rows
    capped = choices(case=case, homophones=SENTENCE, config=column_config(column_max_choices=2), replay=widening)
    assert len(capped.columns[0].rows) == 2
    assert ("column_row_limit", "homophone", (6, 8)) in reasons(capped)


def test_a_row_lost_to_a_failed_replay_is_not_replaced() -> None:
    case = render_case("write to the principle")

    def failing(basis, suppressed=frozenset(), added=(), *, probes=()):  # type: ignore[no-untyped-def]
        result = replay_render(basis, suppressed, added, probes=probes)
        if added and added[0].candidate.written in {"two", "too"}:
            proposal = result.proposal
            assert proposal is not None
            return RenderReplay(TextRenderFailure(
                proposal.identity, "invalid_plan", proposal.configuration_generation,
            ))
        return result

    result = choices(case=case, homophones=SENTENCE, config=column_config(column_max_choices=1), replay=failing)
    assert [column.text for column in result.columns] == ["Write", "principle"]
    assert ("candidate_not_renderable", "homophone", (6, 8)) in reasons(result)
    # The other "to" alternative was cut by the cap and stays cut.
    assert ("column_row_limit", "homophone", (6, 8)) in reasons(result)


@pytest.mark.parametrize("catalog_last", [True, False])
def test_a_learned_and_a_catalog_route_to_one_word_keep_the_learned_row(catalog_last: bool) -> None:
    # Many dismissals put the learned row below the catalog pair's score, so
    # with `catalog_last = false` the catalog route ranks first; the learned
    # route still keeps the slot.
    pair = LearnedMatchEntry("pair", "principle", "principal", evidence=LearnedEvidence(rejected=100))
    result = choices("principle", learned=(pair,), config=column_config(catalog_last=catalog_last))
    assert columns(result) == [("principle", [("C", "learned", "principal")])]
    assert result.candidates[0].score < 0.5
    assert ("duplicate_route", "homophone", (0, 9)) in reasons(result)


def test_a_duplicate_found_after_replay_leaves_a_short_column() -> None:
    vocabulary = entry("v_principal", "principal", ("principle", "principle"))
    pair = LearnedMatchEntry("pair", "principle", "principal")
    catalog = HomophoneCatalog((("principal", "principle", "prinsipal"),))
    result = choices("principle", snapshot=lexicon_of(vocabulary), learned=(pair,), homophones=catalog,
                     config=column_config(column_max_choices=2))
    assert columns(result) == [("principle", [("C", "vocabulary", "principal")])]
    found = reasons(result)
    assert ("duplicate_route", "homophone", (0, 9)) in found  # catalog "principal", before any slot
    assert ("column_row_limit", "homophone", (0, 9)) in found  # "prinsipal", cut by the cap
    assert ("duplicate_result", "learned", (0, 9)) in found  # spent its slot; not replaced


def test_cutting_a_bridging_row_keeps_the_two_words_apart() -> None:
    # Boosted single-word entries outrank the phrase, so the cap cuts the
    # phrase rather than one word's alternative.
    theyre = entry("v_theyre", "they're", ("their", "their"), boost=2)
    two = entry("v_two", "two", ("too", "too"), boost=2)
    result = choices("their too", snapshot=lexicon_of(thereto(), theyre, two), homophones=HomophoneCatalog(),
                     config=column_config(column_max_choices=2))
    assert columns(result) == [
        ("their", [("C", "vocabulary", "they're")]),
        ("too", [("F", "vocabulary", "two")]),
    ]
    assert ("column_row_limit", "vocabulary", (0, 9)) in reasons(result)


def test_overlapping_spans_join_and_touching_spans_stay_apart() -> None:
    # Half-open spans, as in learning's overlap rule.
    assert _cap_columns([(0, 5), (5, 9)], per_column=1, overall=9) == ([0, 1], [])
    assert _cap_columns([(0, 5), (4, 9)], per_column=1, overall=9) == ([0], [(1, "column_row_limit")])
    # A row bridging two kept columns counts both.
    assert _cap_columns([(0, 3), (5, 9), (2, 6)], per_column=2, overall=9) == ([0, 1], [(2, "column_row_limit")])
    assert _cap_columns([(0, 3), (5, 9), (2, 6)], per_column=3, overall=2) == ([0, 1], [(2, "choice_limit")])


def test_a_column_result_validates_its_shape() -> None:
    result = choices("Write to the principle", config=column_config())
    with pytest.raises(ValueError, match="label"):
        replace(result, labels=result.labels[:1])
    with pytest.raises(ValueError, match="left to right|column order"):
        replace(result, columns=tuple(reversed(result.columns)))
    with pytest.raises(ValueError, match="no columns or labels"):
        replace(result, view="flat")


# ---------------------------------------------------------------------------
# Configuration (V45)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("changes", "error"), [
    ({"column_max_choices": 0}, ValueError),
    ({"column_max_choices": "3"}, TypeError),
    ({"column_max_choices": True}, TypeError),
    ({"column_view": "yes"}, TypeError),
])
def test_column_keys_are_validated(changes: dict[str, object], error: type[Exception]) -> None:
    with pytest.raises(error):
        LexiconChooserConfig(**changes)  # type: ignore[arg-type]


def test_max_choices_beyond_the_alphabet_is_refused_only_in_the_column_view() -> None:
    # Material limit: one distinct Grid symbol per alternative (C91).
    beyond = len(GRID_ALPHABET) + 1
    assert LexiconChooserConfig(max_choices=beyond, column_view=False).max_choices == beyond
    assert LexiconChooserConfig(max_choices=len(GRID_ALPHABET), column_view=True).column_view
    with pytest.raises(ValueError, match="Grid alphabet"):
        LexiconChooserConfig(max_choices=beyond, column_view=True)
    with pytest.raises(ValueError, match="Grid alphabet"):
        load_config_text(f"[lexicon.chooser]\ncolumn_view = true\nmax_choices = {beyond}\n")


def test_omitted_column_keys_fall_back_to_the_dataclass_defaults() -> None:
    loaded = load_config_text("").lexicon.chooser
    default = LexiconChooserConfig()
    assert (loaded.column_view, loaded.column_max_choices) == (default.column_view, default.column_max_choices)


def test_the_shipped_configuration_authors_the_column_keys_and_they_load() -> None:
    raw = tomllib.loads(Path(DEFAULT_CONFIG_PATH).read_text(encoding="utf-8"))["lexicon"]["chooser"]
    shipped = load_config(DEFAULT_CONFIG_PATH).lexicon.chooser
    assert shipped.column_view == raw["column_view"]
    assert shipped.column_max_choices == raw["column_max_choices"]


# ---------------------------------------------------------------------------
# Preview (V44)
# ---------------------------------------------------------------------------


def _column_config_file(tmp_path: Path) -> Path:
    path = tmp_path / "column.toml"
    path.write_bytes(b"[lexicon.chooser]\ncolumn_view = true\n")
    return path


def test_preview_prints_columns_labels_and_whole_column_rows(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    arguments = ["--text", "Write to the principle", "--config", str(_column_config_file(tmp_path)),
                 "--lexicon-dir", str(tmp_path / "lexicon"), "--no-phones"]
    assert correct_preview.main(arguments) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "view=column"
    headers = [line for line in lines if line.startswith("column=")]
    assert headers[0].startswith("column=0 span=(0, 5) text='Write' labels=C")
    assert any(line.startswith("  C. display='Right' kind=homophone") for line in lines)
    assert any("text='principle'" in line for line in headers)
    assert correct_preview.main([*arguments, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["view"] == "column"
    assert data["labels"][0] == "C"
    assert data["columns"][0]["text"] == "Write"
    assert correct_preview.main([*arguments, "--flat"]) == 0
    flat = capsys.readouterr().out.splitlines()
    assert flat[:2] == ["view=flat", "Ranked correction candidates"]
    assert not any(line.startswith("column=") for line in flat)


def _writes_itself():  # type: ignore[no-untyped-def]
    """A learned "write -> right" route whose phones match the word "right" itself.

    Picking `right` for `write` teaches it; on later text it matches "right"
    and writes "right" back, which changes nothing.
    """
    from voice_muffin.lexicon.pronunciation_prep import PreparedPronunciations

    route = LearnedMatchEntry("pair", "write", "right", heard_phones=tuple("right"), phones_identity="fake:1")
    return route, PreparedPronunciations({"right": tuple("right")}, "fake:1")


def test_a_row_that_changes_nothing_never_takes_a_column_slot() -> None:
    route, phones = _writes_itself()
    catalog = HomophoneCatalog((("right", "write", "rite"),))
    result = choices("right", learned=(route,), pronunciations=phones, homophones=catalog,
                     config=column_config(column_max_choices=2))
    # Both real alternatives are listed; before the fix the no-op took a slot.
    assert {row.applied_text for row in result.candidates} == {"write", "rite"}
    found = reasons(result)
    assert ("candidate_no_change", "learned", (0, 5)) in found
    assert not any(reason == "column_row_limit" for reason, _, _ in found)


def test_a_replayed_row_that_writes_itself_back_spends_no_slot_or_replay() -> None:
    route, phones = _writes_itself()
    catalog = HomophoneCatalog((("right", "write", "rite"),))
    case = render_case("right a note")
    result = choices(case=case, learned=(route,), pronunciations=phones, homophones=catalog,
                     config=column_config(column_max_choices=2))
    assert {row.applied_text.casefold() for row in result.candidates} == {"write", "rite"}
    assert ("candidate_no_change", "learned", (0, 5)) in reasons(result)
    assert result.replay_count == 1 + 2  # the check and the two listed rows only
