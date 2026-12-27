# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M132D step 3: Grid-symbol labels, the column view's utterance parser and lane grammar (V39, V44)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from tests.test_correction_m131 import _offer_candidate
from voice_muffin.commands.loader import load_command_packs
from voice_muffin.core.config import AppConfig, load_config_text
from voice_muffin.core.grid import GRID_ALPHABET, GRID_LETTERS
from voice_muffin.platform.correction_chooser import (
    CorrectionChooserChoice,
    CorrectionChooserRow,
    numbered_labels,
)
from voice_muffin.recognition.correction_labels import (
    CorrectionUtterance,
    build_correction_label_grammar,
    resolve_correction_utterance,
)
from voice_muffin.recognition.correction_numbers import (
    build_correction_number_grammar,
    resolve_correction_number,
)
from voice_muffin.recognition.grid import GRID_DIGIT_REPAIRS, GRID_LETTER_NAMES
from voice_muffin.runtime import bootstrap
from voice_muffin.runtime.events import CorrectionOffered, CorrectionResolved

ALL = tuple(GRID_ALPHABET)
DIGIT_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "seven": "7", "nine": "9"}


def parse(text: str | None, labels: tuple[str, ...] = ALL, **kwargs: object) -> CorrectionUtterance:
    return resolve_correction_utterance(text, labels=labels, **kwargs)  # type: ignore[arg-type]


def with_view(config: AppConfig, column_view: bool) -> AppConfig:
    lexicon = config.lexicon
    return replace(config, lexicon=replace(lexicon, chooser=replace(lexicon.chooser, column_view=column_view)))


# ---------------------------------------------------------------------------
# Symbols
# ---------------------------------------------------------------------------


def test_every_grid_symbol_and_its_repairs_resolve() -> None:
    spoken = {letter.lower(): letter for letter in GRID_LETTERS}
    spoken.update(GRID_LETTER_NAMES)  # "see" C, "tea" T, "you" U, "why" Y
    spoken.update(DIGIT_WORDS)
    spoken.update({word: DIGIT_WORDS[digit] for word, digit in GRID_DIGIT_REPAIRS.items()})  # "to" 2, "on" 1
    assert set(spoken.values()) == set(GRID_ALPHABET)
    for word, symbol in spoken.items():
        assert parse(word) == CorrectionUtterance("picks", (symbol,)), word


@pytest.mark.parametrize("word", ["charlie", "eight", "zero", "b", "e", "eleven"])
def test_words_outside_the_alphabet_are_not_symbols(word: str) -> None:
    # As Grid: only one-character tokens read as letters, and the alphabet
    # leaves out B, E, 8 and 0; compound numbers are never labels.
    assert parse(word) == CorrectionUtterance("unknown", reason="unknown_word")


# ---------------------------------------------------------------------------
# Utterances
# ---------------------------------------------------------------------------


def test_several_labels_apply_in_spoken_order_with_an_optional_final_done() -> None:
    assert parse("c f") == CorrectionUtterance("picks", ("C", "F"))
    assert parse("f c done") == CorrectionUtterance("picks", ("F", "C"), done=True)
    assert parse("pick see eff done") == CorrectionUtterance("picks", ("C", "F"), done=True)
    assert parse("done") == CorrectionUtterance("done", done=True)
    # Two symbols, not twelve: the numbered list's reading of "one two" is not used here.
    assert parse("one two") == CorrectionUtterance("picks", ("1", "2"))
    assert parse("c c") == CorrectionUtterance("picks", ("C", "C"))  # toggling is the session's


@pytest.mark.parametrize(("text", "kwargs", "reason"), [
    ("c dog done", {}, "unknown_word"),
    ("c [unk] done", {}, "unknown_word"),
    ("c f done", {"contains_unknown": True}, "unknown_word"),
    ("c done f", {}, "words_after_done"),
    ("done done", {}, "words_after_done"),
    ("pick", {}, "unknown_word"),
    ("", {}, "unknown_word"),
])
def test_an_utterance_is_refused_whole(text: str, kwargs: dict[str, object], reason: str) -> None:
    assert parse(text, **kwargs) == CorrectionUtterance("unknown", reason=reason)


def test_a_label_not_in_the_offer_refuses_the_whole_utterance() -> None:
    assert parse("c h done", ("C", "F")) == CorrectionUtterance(
        "unavailable", ("C", "H"), done=True, reason="unassigned_label",
    )


def test_an_assigned_label_is_accepted_whatever_is_visible() -> None:
    # The parser sees the offer's labels only; a row scrolled out of view is
    # still in the offer (C98, C108).
    assert parse("one", tuple(GRID_ALPHABET[:11])) == CorrectionUtterance("picks", ("1",))


def test_cancel_microphone_controls_and_stale_routes() -> None:
    controls = frozenset({"microphone off"})
    assert parse("cancel").disposition == parse("escape").disposition == "cancel"
    assert parse("escape c") == CorrectionUtterance("unknown", reason="unknown_word")
    assert parse("microphone off", microphone_controls=controls) == CorrectionUtterance(
        "mic_control", control_phrase="microphone off",
    )
    assert parse("c", route_current=False) == CorrectionUtterance("stale")
    assert parse(None) == CorrectionUtterance("unknown", reason="unknown_word")


# ---------------------------------------------------------------------------
# Grammar and bootstrap
# ---------------------------------------------------------------------------


def test_the_grammar_holds_the_symbol_words_and_no_repair_spelling() -> None:
    grammar = build_correction_label_grammar(())
    assert set(grammar) == {
        *(letter.lower() for letter in GRID_LETTERS), *DIGIT_WORDS,
        "done", "choose", "pick", "number", "cancel", "escape", "[unk]",
    }
    assert not set(grammar) & (GRID_LETTER_NAMES.keys() | GRID_DIGIT_REPAIRS.keys())
    # Every word the lane can emit as a symbol reads back as that symbol.
    for word in grammar:
        result = parse(word)
        if result.disposition == "picks":
            assert result.labels[0] in GRID_ALPHABET


def test_microphone_controls_join_the_grammar_with_their_own_words() -> None:
    specs = load_command_packs("config/commands").specs
    grammar = set(build_correction_label_grammar(specs))
    assert "[unk]" in grammar and {"microphone", "off"} <= grammar
    # A repair spelling appears only when a control phrase brings it ("go to sleep").
    control_words = {word for phrase in ("go to sleep", "listen to me") for word in phrase.split()}
    assert grammar & (GRID_LETTER_NAMES.keys() | GRID_DIGIT_REPAIRS.keys()) <= control_words


def test_the_lane_grammar_follows_the_view() -> None:
    config = load_config_text("")
    column = with_view(config, True)
    assert bootstrap.correction_lane_grammar((), column) == build_correction_label_grammar(())
    flat = with_view(config, False)
    assert bootstrap.correction_lane_grammar((), flat) == build_correction_number_grammar(
        (), maximum=int(numbered_labels(flat.lexicon.chooser.max_choices)[-1]),
    )
    # The lane builder's own fallback goes through the same selection.
    manager = bootstrap._make_recognition_manager(column, object(), (), "off")
    lane = next(value for value in manager._lanes if value.profile.source == "correction_number")
    assert lane.adapter._grammar == build_correction_label_grammar(())  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# String labels (C128)
# ---------------------------------------------------------------------------


def test_the_numbered_list_uses_decimal_string_labels() -> None:
    labels = numbered_labels(10)
    assert labels[:3] == ("1", "2", "3") and labels[9] == "11"  # zero-free, as Show
    resolved = resolve_correction_number("eleven", labels=labels)
    assert (resolved.disposition, resolved.label, resolved.choice_index) == ("choice", "11", 9)
    assert resolve_correction_number("twelve", labels=labels).label == "12"


def test_label_bearing_values_require_non_empty_strings() -> None:
    with pytest.raises(ValueError, match="non-empty string"):
        CorrectionChooserRow(0, "", "text", (0, 1), "undo")
    with pytest.raises(ValueError, match="non-empty string"):
        CorrectionChooserRow(0, 1, "text", (0, 1), "undo")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty string"):
        CorrectionChooserChoice(1, 0, "", 812, (1, 1), 1)
    candidate = _offer_candidate()
    arguments = ("offer", "owner", "selection", "Write", "Write", 1, 1)
    tail = ((candidate,), (), "ok", "", "uia", (), 0, 0.0, 0.0, 0.0)
    assert CorrectionOffered(*arguments, ("C",), *tail).labels == ("C",)  # type: ignore[arg-type]
    for labels in ((1,), ("",)):
        with pytest.raises(ValueError, match="non-empty strings"):
            CorrectionOffered(*arguments, labels, *tail)  # type: ignore[arg-type]
    resolved = CorrectionResolved("offer", "owner", "chosen", "click", execution_id="x",
                                  chosen_indices=(0,), chosen_labels=("C",))
    assert resolved.chosen_labels == ("C",)
