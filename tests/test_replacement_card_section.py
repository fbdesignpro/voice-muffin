# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The Debug card's Replacements section: automatic substitutions before execution."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from tests.test_explanation_m24 import _explanation_from_events, _outcome
from tests.test_lexicon_consumers_m128 import PRINCIPAL, harness
from tests.test_lexicon_rendering_m128 import hard, kubernetes
from tests.test_user_replacements_m126 import render
from voice_muffin.gui.logs import GuiLogCard, build_gui_log_record, curate_log_card
from voice_muffin.lexicon.model import LexiconSnapshot, lexicon_generation_for
from voice_muffin.runtime.events import MixedTextConsumed, RuntimeEvent
from voice_muffin.runtime.explanation import UtteranceExplanation
from voice_muffin.runtime.explanation_gui import render_gui
from voice_muffin.transcription.replacements import (
    BuiltinReplacementChanges,
    ReplacementEntry,
    load_default_replacement_catalog,
)


def consumed(events: list[RuntimeEvent]) -> MixedTextConsumed:
    (event,) = (value for value in events if isinstance(value, MixedTextConsumed))
    return event


def explanation_of(event: MixedTextConsumed) -> UtteranceExplanation:
    return _explanation_from_events(event, _outcome(event.utterance_id))


def card_of(event: MixedTextConsumed) -> GuiLogCard:
    return curate_log_card(
        build_gui_log_record(explanation_of(event), session_generation=1, ordinal=1)
    )


def rows(card: GuiLogCard) -> list[tuple[str, str]]:
    """The Replacements section as (label, sentence) rows; empty when absent."""

    section = next(
        (value for value in card.sections if value.section_id == "replacements"), None
    )
    if section is None:
        return []
    assert section.title == "Replacements"
    return [(line.label, line.sentence) for line in section.lines]


def test_vocabulary_and_literal_replacements_are_listed_in_text_order(
    tmp_path: Path,
) -> None:
    run = harness(tmp_path, vocabulary=(kubernetes(),))
    run.store.save_user_replacement(hard("ur_sig", "sig block", "Best, F."))
    # The save starts a warm; a dictation submitted meanwhile is skipped as
    # worker_busy, which a slow runner hits.
    assert run.worker.wait_idle(5.0)

    event = consumed(run.dictate("dictation", "sig block cooper netties et cetera"))

    assert rows(card_of(event)) == [
        ("Literal", '"sig block" → "Best, F." (custom)'),
        ("Vocabulary", '"cooper netties" → "Kubernetes" (sounds-like spelling)'),
        ("Literal", '"et cetera" → "etc." (built-in)'),
    ]


def test_the_section_sits_between_context_and_execution(tmp_path: Path) -> None:
    run = harness(tmp_path, vocabulary=(kubernetes(),))

    card = card_of(consumed(run.dictate("dictation", "deploy to cooper netties")))

    order = [section.section_id for section in card.sections]
    assert "replacements" in order
    later = order[order.index("replacements") + 1 :]
    earlier = order[: order.index("replacements")]
    assert "context" not in later
    assert "execution" not in earlier


def test_no_section_when_nothing_was_replaced(tmp_path: Path) -> None:
    run = harness(tmp_path, vocabulary=(kubernetes(),))

    event = consumed(run.dictate("dictation", "deploy the service now"))

    assert rows(card_of(event)) == []
    assert "Automatic replacements" not in render_gui(explanation_of(event).to_gui())


def test_a_match_that_writes_back_what_was_heard_is_not_listed(tmp_path: Path) -> None:
    run = harness(tmp_path, vocabulary=(kubernetes(),))

    event = consumed(run.dictate("dictation", "deploy to Kubernetes"))

    assert rows(card_of(event)) == []


def test_a_literal_vetoed_replacement_is_not_listed(tmp_path: Path) -> None:
    run = harness(tmp_path)

    event = consumed(run.dictate("dictation", "literal et cetera"))

    assert [value.outcome for value in event.replacement_decisions] == ["vetoed_by_literal"]
    assert rows(card_of(event)) == []


def test_an_applied_learned_homophone_says_it_was_learned(tmp_path: Path) -> None:
    run = harness(tmp_path, learned=(PRINCIPAL,), continuity=True)
    run.dictate("first", "the school")

    event = consumed(run.dictate("second", "principle is strict"))

    assert rows(card_of(event)) == [
        ("Learned", '"principle" → "principal" (homophone, learned from correct that)'),
    ]


KUBERNETES = '"cooper netties" → "Kubernetes"'


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        # A heard form taught by `correct that` reached the vocabulary entry.
        (
            {"matched_source": "learned", "learned_id": "lc_cooper", "exact": True},
            ("Learned", f"{KUBERNETES} (vocabulary word, learned from correct that)"),
        ),
        (
            {"matched_source": "learned", "learned_id": "lc_cooper", "exact": False, "p": 0.874},
            (
                "Learned",
                f"{KUBERNETES} (vocabulary word, learned from correct that, sound match 0.87)",
            ),
        ),
        # The entry's own pronunciation matched; learned history only scored it.
        (
            {"matched_source": "auto", "learned_id": "lc_cooper", "exact": False, "p": 0.912},
            ("Vocabulary", f"{KUBERNETES} (sound match 0.91, learned evidence)"),
        ),
        (
            {"matched_source": "written", "exact": True},
            ("Vocabulary", f"{KUBERNETES} (exact spelling)"),
        ),
    ],
)
def test_vocabulary_rows_name_how_the_match_was_found(
    tmp_path: Path,
    changes: dict[str, object],
    expected: tuple[str, str],
) -> None:
    run = harness(tmp_path, vocabulary=(kubernetes(),))
    event = consumed(run.dictate("dictation", "cooper netties"))
    decision = next(value for value in event.lexicon_decisions if value.is_applied)
    decision = replace(decision, candidate=replace(decision.candidate, **changes))  # type: ignore[arg-type]

    assert rows(card_of(replace(event, lexicon_decisions=(decision,)))) == [expected]


def test_a_customized_built_in_is_marked_on_the_decision_and_the_card(
    tmp_path: Path,
) -> None:
    changes = BuiltinReplacementChanges(
        overrides=(ReplacementEntry("et_cetera", ("et cetera",), "et al."),),
    )
    snapshot = LexiconSnapshot(
        locale="en-US",
        generation=lexicon_generation_for(
            locale="en-US", vocabulary=(), replacements=(), builtin_changes=changes
        ),
        builtin_changes=changes,
    )
    proposal = render("et cetera three d", lexicon=snapshot)

    assert [(value.entry_id, value.customized) for value in proposal.replacement_decisions] == [
        ("et_cetera", True),
        ("three_d", False),
    ]

    run = harness(tmp_path)
    event = consumed(run.dictate("dictation", "et cetera"))
    (decision,) = event.replacement_decisions
    event = replace(event, replacement_decisions=(replace(decision, customized=True),))
    assert rows(card_of(event)) == [
        ("Literal", '"et cetera" → "etc." (built-in, customized)'),
    ]


def test_a_disabled_override_is_not_reported_as_customized() -> None:
    shipped = load_default_replacement_catalog()
    changes = BuiltinReplacementChanges(
        overrides=(ReplacementEntry("et_cetera", ("et cetera",), "et al."),),
        disabled=frozenset({"et_cetera"}),
    )
    snapshot = LexiconSnapshot(
        locale="en-US",
        generation=lexicon_generation_for(
            locale="en-US", vocabulary=(), replacements=(), builtin_changes=changes
        ),
        builtin_changes=changes,
    )

    assert snapshot.effective_replacements(shipped).customized == frozenset()


def test_copy_keeps_the_exact_evidence_behind_each_row(tmp_path: Path) -> None:
    run = harness(tmp_path, vocabulary=(kubernetes(),))
    event = consumed(run.dictate("dictation", "cooper netties et cetera"))

    copied = render_gui(explanation_of(event).to_gui())

    assert "Automatic replacements" in copied
    assert 'Vocabulary: "cooper netties" → "Kubernetes"' in copied
    assert 'Literal: "et cetera" → "etc." (built-in)' in copied
    assert "replacement.lexicon.0.entry=v_kubernetes" in copied
    assert "replacement.literal.0.layer=shipped" in copied
    assert "replacement.literal.0.customized=false" in copied
