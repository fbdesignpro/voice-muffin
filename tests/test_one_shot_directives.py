# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import pytest

from tests.m18_helpers import render_case
from tests.test_command_session_m14f import (
    one as one_m14f,
)
from tests.test_command_session_m14f import (
    process as process_m14f,
)
from voice_muffin.recognition.quality import QualityAdapterResult
from voice_muffin.runtime.events import MixedTextConsumed
from voice_muffin.runtime.mixed_text import RecordingMixedTextConsumer
from voice_muffin.transcription.model import (
    TextInsertionProposal,
    TextRenderFailure,
)


def _proposal(text: str, *directives: str) -> TextInsertionProposal:
    result = render_case(
        text,
        app="code", insertion_policy_default="exact",
        directive_ids=tuple(directives),
    ).result
    assert isinstance(result, TextInsertionProposal)
    return result


def test_cap_targets_only_the_first_cased_token_and_consumes_on_success() -> None:
    result = _proposal("25 hello world", "initial_cap_next")

    assert result.rendered_text == "25 Hello world"
    assert result.one_shot_slots_to_consume_on_success == frozenset(
        {"next_token_capitalization"}
    )
    assert result.successor_state_after_success.next_token_case is None
    assert [value.transform for value in result.applied_transforms] == [
        "capitalize_token"
    ]


def test_cap_without_a_cased_target_remains_pending() -> None:
    result = _proposal("25", "initial_cap_next")

    assert result.rendered_text == "25"
    assert result.one_shot_slots_to_consume_on_success == frozenset()
    assert result.successor_state_after_success.next_token_case == "capitalized"


def test_numeral_converts_only_the_first_canonical_phrase() -> None:
    result = _proposal("twenty five files and six folders", "numeral_next")

    assert result.rendered_text == "25 files and six folders"
    assert result.one_shot_slots_to_consume_on_success == frozenset(
        {"next_number"}
    )
    assert result.successor_state_after_success.next_number_style is None
    number = next(
        value for value in result.applied_transforms if value.transform == "number_digits"
    )
    assert number.target_kind == "number"
    assert number.join_left is None
    assert number.join_right is None


def test_numeral_without_a_number_inserts_and_remains_pending() -> None:
    result = _proposal("hello", "numeral_next")

    assert result.rendered_text == "hello"
    assert result.one_shot_slots_to_consume_on_success == frozenset()
    assert result.successor_state_after_success.next_number_style == "digits"


@pytest.mark.parametrize(
    ("text", "number_code"),
    [
        ("twenty 5", "mixed_words_digits"),
        ("2 five", "mixed_words_digits"),
        ("2 5", "ambiguous"),
        ("one two", "number_like_tail"),
        ("point hundred", "invalid_arrangement"),
        ("one point hundred", "invalid_arrangement"),
    ],
)
def test_malformed_number_like_run_rejects_the_complete_render(
    text: str,
    number_code: str,
) -> None:
    result = render_case(
        text,
        app="code", insertion_policy_default="exact",
        directive_ids=("numeral_next",),
    ).result

    assert isinstance(result, TextRenderFailure)
    assert result.code == "malformed_number_phrase"
    assert result.number_code == number_code


def test_literal_veto_claims_punctuation_and_is_independent_from_cap() -> None:
    result = _proposal(
        "comma and comma",
        "literal_next",
        "initial_cap_next",
    )

    assert result.rendered_text == "Comma and,"
    assert result.one_shot_slots_to_consume_on_success == frozenset(
        {"next_literal", "next_token_capitalization"}
    )
    assert result.successor_state_after_success.literal_next is False
    assert result.successor_state_after_success.next_token_case is None
    literal = next(
        value for value in result.applied_transforms if value.transform == "literal_veto"
    )
    assert literal.target_kind == "punctuation"


def test_literal_claims_the_first_number_and_leaves_numeral_pending() -> None:
    result = _proposal(
        "twenty five",
        "literal_next",
        "numeral_next",
    )

    assert result.rendered_text == "twenty five"
    assert result.one_shot_slots_to_consume_on_success == frozenset(
        {"next_literal"}
    )
    assert result.successor_state_after_success.literal_next is False
    assert result.successor_state_after_success.next_number_style == "digits"


def test_literal_protects_a_numeral_homophone_and_leaves_numeral_pending() -> None:
    result = _proposal(
        "to",
        "literal_next",
        "numeral_next",
    )

    assert result.rendered_text == "to"
    assert result.number_decisions == ()
    assert result.one_shot_slots_to_consume_on_success == frozenset(
        {"next_literal"}
    )
    assert result.successor_state_after_success.literal_next is False
    assert result.successor_state_after_success.next_number_style == "digits"


def test_persistent_caps_runs_before_cap_next_override() -> None:
    result = _proposal("hello world", "all_caps_on", "initial_cap_next")

    assert result.rendered_text == "Hello WORLD"
    assert result.successor_state_after_success.caps == "upper"
    assert result.successor_state_after_success.next_token_case is None
    assert [value.transform for value in result.applied_transforms] == [
        "upper",
        "capitalize_token",
    ]


def test_prior_pending_state_combines_with_current_directives() -> None:
    first = render_case(
        "hello",
        app="code", insertion_policy_default="exact",
        directive_ids=("numeral_next",),
    ).result
    assert isinstance(first, TextInsertionProposal)

    second = render_case(
        "twenty five",
        app="code", insertion_policy_default="exact",
        before_state=first.successor_state_after_success,
        directive_ids=("initial_cap_next",),
    ).result
    assert isinstance(second, TextInsertionProposal)
    assert second.rendered_text == "25"
    assert second.one_shot_slots_to_consume_on_success == frozenset(
        {"next_number"}
    )
    assert second.successor_state_after_success.next_token_case == "capitalized"
    assert second.successor_state_after_success.next_number_style is None


def test_required_quality_failure_discards_every_new_one_shot() -> None:
    consumer = RecordingMixedTextConsumer()
    outcome, events, _, _ = process_m14f(
        bias_text="all caps on cap numeral literal [unk]",
        payload_result=QualityAdapterResult("no_text"),
        consumer=consumer,
    )

    consumed = one_m14f(events, MixedTextConsumed)
    assert outcome.status == "partial_failure"
    assert len(consumer.handoffs) == 1
    assert [value.directive_id for value in consumer.handoffs[0].directives] == [
        "all_caps_on"
    ]
    assert consumed.discarded_one_shot_directive_ids == (
        "initial_cap_next",
        "numeral_next",
        "literal_next",
    )
