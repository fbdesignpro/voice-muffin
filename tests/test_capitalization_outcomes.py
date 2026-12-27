# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace

import pytest

from tests.m18_helpers import GENERATION, M18Case, render_case
from voice_muffin.recognition.model import RecognitionPositionalCaseCandidate
from voice_muffin.transcription.model import (
    CapitalizationDisposition,
    CapitalizationOperation,
    CapitalizationOutcome,
    EffectiveTranscriptionGuidelines,
    TextInsertionProposal,
    TextRenderRequest,
)
from voice_muffin.transcription.renderer import TextRenderer


def _proposal(case: M18Case) -> TextInsertionProposal:
    assert isinstance(case.result, TextInsertionProposal)
    return case.result


def _rerender(
    case: M18Case,
    *,
    guidelines: EffectiveTranscriptionGuidelines,
) -> TextInsertionProposal:
    result = TextRenderer().render(
        TextRenderRequest(
            identity=case.identity,
            plan=case.plan,
            directive_transition=case.transition,
            insertion_policy=case.policy,
            guidelines=guidelines,
            insertion_context=case.insertion_context,
            configuration_generation=GENERATION,
        )
    )
    assert isinstance(result, TextInsertionProposal)
    return result


def test_sentence_capitalization_reports_changed_already_and_internal_counts() -> None:
    changed = _proposal(render_case("hello"))
    already = _proposal(render_case("Hello"))
    after_period = _proposal(render_case(
        "there",
        left_text="Hello.",
        left_edge="contiguous",
    ))
    multiple = _proposal(render_case("hello period there period again"))

    assert changed.capitalization_outcomes == (
        CapitalizationOutcome(
            "sentence_initial",
            "changed",
            "document_start",
            origin_id="en-us-baseline",
        ),
    )
    assert already.capitalization_outcomes == (
        CapitalizationOutcome(
            "sentence_initial",
            "already_satisfied",
            "document_start",
            origin_id="en-us-baseline",
        ),
    )
    assert after_period.capitalization_outcomes == (
        CapitalizationOutcome(
            "sentence_initial",
            "changed",
            "preceding_terminal_punctuation",
            origin_id="en-us-baseline",
        ),
    )
    assert multiple.capitalization_outcomes == (
        CapitalizationOutcome(
            "sentence_initial",
            "changed",
            "document_start",
            origin_id="en-us-baseline",
        ),
        CapitalizationOutcome(
            "sentence_initial",
            "changed",
            "spoken_terminal_punctuation",
            count=2,
            origin_id="en-us-baseline",
        ),
    )


@pytest.mark.parametrize(
    ("left_text", "left_edge", "payload", "reason"),
    (
        ("existing text", "contiguous", "hello", "continuation"),
        ("unavailable", "unknown", "hello", "context_unavailable"),
        ("captured gap", "gapped", "hello", "context_gapped"),
        ("", "document_edge", "123", "no_cased_character"),
    ),
)
def test_automatic_capitalization_reports_negative_reason(
    left_text: str,
    left_edge: str,
    payload: str,
    reason: str,
) -> None:
    proposal = _proposal(render_case(
        payload,
        left_text=left_text,
        left_edge=left_edge,  # type: ignore[arg-type]
    ))

    assert proposal.capitalization_outcomes == (
        CapitalizationOutcome(
            "sentence_initial",
            "skipped",
            reason,  # type: ignore[arg-type]
        ),
    )


def test_disabled_sentence_capitalization_is_distinct_from_continuation() -> None:
    case = render_case("hello")
    guidelines = replace(
        case.guidelines,
        values=replace(
            case.guidelines.values,
            capitalization=replace(
                case.guidelines.values.capitalization,
                sentence_initial_caps=False,
            ),
        ),
    )

    proposal = _rerender(case, guidelines=guidelines)

    assert proposal.capitalization_outcomes == (
        CapitalizationOutcome(
            "sentence_initial",
            "skipped",
            "guideline_disabled",
        ),
    )


def test_exact_policy_reports_bypass_alongside_directive_results() -> None:
    plain = _proposal(render_case("hello", app="code", insertion_policy_default="exact"))
    changed = _proposal(
        render_case(
            "hello",
            app="code", insertion_policy_default="exact",
            directive_ids=("all_caps_next",),
        )
    )
    missing_word = _proposal(
        render_case(
            "123",
            app="code", insertion_policy_default="exact",
            directive_ids=("all_caps_next",),
        )
    )

    exact = CapitalizationOutcome(
        "sentence_initial",
        "skipped",
        "exact_policy",
    )
    assert plain.capitalization_outcomes == (exact,)
    assert changed.capitalization_outcomes == (
        CapitalizationOutcome(
            "next_token_upper",
            "changed",
            "directive",
            origin_id="all_caps_next",
        ),
        exact,
    )
    assert missing_word.capitalization_outcomes == (
        CapitalizationOutcome(
            "next_token_upper",
            "skipped",
            "no_cased_character",
            origin_id="all_caps_next",
        ),
        exact,
    )


def test_persistent_mode_records_automatic_sentence_override() -> None:
    proposal = _proposal(render_case(
        "hello",
        directive_ids=("no_caps_on",),
    ))

    assert proposal.capitalization_outcomes == (
        CapitalizationOutcome(
            "persistent_lower",
            "already_satisfied",
            "directive",
            origin_id="no_caps_on",
        ),
        CapitalizationOutcome(
            "sentence_initial",
            "skipped",
            "persistent_override",
            origin_id="no_caps_on",
        ),
    )


def test_inline_persistent_mode_only_overrides_sentence_case_when_it_owns_first_text() -> None:
    normal_first = _proposal(render_case("hello all caps on world"))
    persistent_first = _proposal(
        render_case("all caps on hello caps off world")
    )

    assert normal_first.capitalization_outcomes == (
        CapitalizationOutcome(
            "sentence_initial",
            "changed",
            "document_start",
            origin_id="en-us-baseline",
        ),
        CapitalizationOutcome(
            "persistent_upper",
            "changed",
            "directive",
            origin_id="all_caps_on",
        ),
    )
    assert persistent_first.capitalization_outcomes == (
        CapitalizationOutcome(
            "persistent_upper",
            "changed",
            "directive",
            origin_id="all_caps_on",
        ),
        CapitalizationOutcome(
            "sentence_initial",
            "skipped",
            "persistent_override",
            origin_id="all_caps_on",
        ),
    )


@pytest.mark.parametrize(
    (
        "directive",
        "payload",
        "rendered",
        "operation",
        "disposition",
    ),
    (
        ("all_caps_on", "hello world", " HELLO WORLD", "persistent_upper", "changed"),
        (
            "all_caps_on",
            "HELLO WORLD",
            " HELLO WORLD",
            "persistent_upper",
            "already_satisfied",
        ),
        ("no_caps_on", "HELLO", " hello", "persistent_lower", "changed"),
        (
            "no_caps_on",
            "hello",
            " hello",
            "persistent_lower",
            "already_satisfied",
        ),
        (
            "initial_caps_on",
            "hello world",
            " Hello World",
            "persistent_initial",
            "changed",
        ),
        (
            "initial_caps_on",
            "Hello World",
            " Hello World",
            "persistent_initial",
            "already_satisfied",
        ),
        ("all_caps_next", "hello", " HELLO", "next_token_upper", "changed"),
        (
            "all_caps_next",
            "HELLO",
            " HELLO",
            "next_token_upper",
            "already_satisfied",
        ),
        ("no_caps_next", "HELLO", " hello", "next_token_lower", "changed"),
        (
            "no_caps_next",
            "hello",
            " hello",
            "next_token_lower",
            "already_satisfied",
        ),
        (
            "initial_cap_next",
            "hello",
            " Hello",
            "next_token_capitalized",
            "changed",
        ),
        (
            "initial_cap_next",
            "Hello",
            " Hello",
            "next_token_capitalized",
            "already_satisfied",
        ),
    ),
)
def test_directive_capitalization_reports_changed_and_already_satisfied(
    directive: str,
    payload: str,
    rendered: str,
    operation: CapitalizationOperation,
    disposition: CapitalizationDisposition,
) -> None:
    proposal = _proposal(render_case(
        payload,
        left_text="existing",
        left_edge="contiguous",
        directive_ids=(directive,),
    ))

    assert proposal.rendered_text == rendered
    assert proposal.capitalization_outcomes == (
        CapitalizationOutcome(
            operation,
            disposition,
            "directive",
            origin_id=directive,
        ),
        CapitalizationOutcome(
            "sentence_initial",
            "skipped",
            "continuation",
        ),
    )


@pytest.mark.parametrize(
    ("directive", "operation"),
    (
        ("all_caps_on", "persistent_upper"),
        ("no_caps_on", "persistent_lower"),
        ("initial_caps_on", "persistent_initial"),
        ("all_caps_next", "next_token_upper"),
        ("no_caps_next", "next_token_lower"),
        ("initial_cap_next", "next_token_capitalized"),
    ),
)
def test_directive_capitalization_reports_missing_letter(
    directive: str,
    operation: CapitalizationOperation,
) -> None:
    proposal = _proposal(render_case("123", directive_ids=(directive,)))

    assert proposal.capitalization_outcomes == (
        CapitalizationOutcome(
            operation,
            "skipped",
            "no_cased_character",
            origin_id=directive,
        ),
    )


def test_spoken_sentence_boundary_reports_each_negative_reason() -> None:
    disabled_case = render_case(
        "hello period world",
        left_text="existing",
        left_edge="contiguous",
    )
    disabled_guidelines = replace(
        disabled_case.guidelines,
        values=replace(
            disabled_case.guidelines.values,
            capitalization=replace(
                disabled_case.guidelines.values.capitalization,
                after_terminal_punctuation=False,
            ),
        ),
    )
    disabled = _rerender(
        disabled_case,
        guidelines=disabled_guidelines,
    )
    missing_letter = _proposal(render_case("hello period 123"))
    persistent = _proposal(
        render_case(
            "hello period world",
            left_text="existing",
            left_edge="contiguous",
            directive_ids=("no_caps_on",),
        )
    )

    assert disabled.capitalization_outcomes == (
        CapitalizationOutcome(
            "sentence_initial",
            "skipped",
            "spoken_terminal_punctuation_disabled",
            origin_id="en-us-baseline",
        ),
        CapitalizationOutcome(
            "sentence_initial",
            "skipped",
            "continuation",
        ),
    )
    assert missing_letter.capitalization_outcomes == (
        CapitalizationOutcome(
            "sentence_initial",
            "changed",
            "document_start",
            origin_id="en-us-baseline",
        ),
        CapitalizationOutcome(
            "sentence_initial",
            "skipped",
            "no_cased_character",
            origin_id="en-us-baseline",
        ),
    )
    assert persistent.capitalization_outcomes == (
        CapitalizationOutcome(
            "persistent_lower",
            "already_satisfied",
            "directive",
            origin_id="no_caps_on",
        ),
        CapitalizationOutcome(
            "sentence_initial",
            "skipped",
            "persistent_override",
            origin_id="no_caps_on",
        ),
        CapitalizationOutcome(
            "sentence_initial",
            "skipped",
            "continuation",
        ),
    )


@pytest.mark.parametrize(
    ("left_text", "left_edge", "reason"),
    (
        ("existing text", "contiguous", "continuation"),
        ("unavailable", "unknown", "context_unavailable"),
        ("captured gap", "gapped", "context_gapped"),
    ),
)
def test_positional_initial_lowercase_reports_why_it_ran(
    left_text: str,
    left_edge: str,
    reason: str,
) -> None:
    proposal = _proposal(render_case(
        "What's next",
        left_text=left_text,
        left_edge=left_edge,  # type: ignore[arg-type]
        positional_case_candidate=RecognitionPositionalCaseCandidate(
            0,
            "What's",
            "what's",
        ),
    ))

    assert proposal.capitalization_outcomes == (
        CapitalizationOutcome(
            "positional_initial_lower",
            "changed",
            reason,  # type: ignore[arg-type]
            origin_id="smart-insertion",
        ),
    )
