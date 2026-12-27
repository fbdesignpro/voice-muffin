# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace

import pytest

from tests.m18_helpers import GENERATION, render_case
from voice_muffin.context.model import ContextQuality
from voice_muffin.transcription.model import (
    SpacingGuidelines,
    TextInsertionProposal,
    TextRenderRequest,
)
from voice_muffin.transcription.renderer import TextRenderer


@pytest.mark.parametrize(
    (
        "left_text",
        "right_text",
        "left_edge",
        "right_edge",
        "expected",
        "statuses",
        "intrinsic_span",
    ),
    [
        (
            "left",
            "",
            "contiguous",
            "document_edge",
            " hello",
            ("insert", "no_change"),
            (1, 6),
        ),
        (
            "",
            "right",
            "document_edge",
            "contiguous",
            "Hello ",
            ("no_change", "insert"),
            (0, 5),
        ),
        (
            "left",
            "right",
            "contiguous",
            "contiguous",
            " hello ",
            ("insert", "insert"),
            (1, 6),
        ),
        (
            "left ",
            " right",
            "contiguous",
            "contiguous",
            "hello",
            ("no_change", "no_change"),
            (0, 5),
        ),
    ],
)
def test_smart_word_boundaries_are_bidirectional_and_nonduplicating(
    left_text: str,
    right_text: str,
    left_edge: str,
    right_edge: str,
    expected: str,
    statuses: tuple[str, str],
    intrinsic_span: tuple[int, int],
) -> None:
    case = render_case(
        "hello",
        left_text=left_text,
        right_text=right_text,
        left_edge=left_edge,  # type: ignore[arg-type]
        right_edge=right_edge,  # type: ignore[arg-type]
    )
    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == expected
    assert tuple(
        decision.status for decision in case.result.boundary_decisions
    ) == statuses
    assert case.result.intrinsic_span == intrinsic_span


def test_captured_percent_sign_ends_smart_word_boundary() -> None:
    case = render_case(
        "at the level itself",
        left_text="50%",
        right_text="\n",
        left_edge="contiguous",
        right_edge="contiguous",
    )

    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == " at the level itself"
    assert case.result.boundary_decisions[0].status == "insert"
    assert (
        case.result.boundary_decisions[0].rule_id
        == "spacing.smart_word_boundary"
    )


def test_captured_equals_sign_ends_smart_word_boundary() -> None:
    case = render_case(
        "value",
        left_text="result=",
        left_edge="contiguous",
    )

    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == " value"
    assert case.result.boundary_decisions[0].status == "insert"
    assert (
        case.result.boundary_decisions[0].rule_id
        == "spacing.smart_word_boundary"
    )


def test_spoken_period_plans_removal_of_two_preceding_spaces() -> None:
    case = render_case(
        "period",
        left_text="alpha  ",
        right_text="beta",
        left_edge="contiguous",
        right_edge="contiguous",
    )

    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == ". "
    adjustment = case.result.space_adjustment
    assert adjustment.requested
    assert adjustment.planned_counts == (2, 0)
    assert adjustment.left.guard == "a  "
    assert adjustment.left.required_space_count == 0
    assert adjustment.left.provenance == "spoken_punctuation:period:join_left"


def test_word_boundary_collapses_two_spaces_to_one() -> None:
    case = render_case(
        "hello",
        left_text="alpha  ",
        left_edge="contiguous",
    )

    assert isinstance(case.result, TextInsertionProposal)
    adjustment = case.result.space_adjustment.left
    assert adjustment.status == "planned"
    assert adjustment.remove_count == 1
    assert adjustment.required_space_count == 1
    assert adjustment.reason == "excess_smart_boundary"


def test_join_join_punctuation_can_plan_both_side_removal() -> None:
    case = render_case(
        "dot",
        left_text="a  ",
        right_text="  b",
        left_edge="contiguous",
        right_edge="contiguous",
    )

    assert isinstance(case.result, TextInsertionProposal)
    adjustment = case.result.space_adjustment
    assert adjustment.planned_counts == (2, 2)
    assert adjustment.left.provenance == "spoken_punctuation:dot:join_left"
    assert adjustment.right.provenance == "spoken_punctuation:dot:join_right"


def test_selection_replacement_uses_same_adjacent_space_plan() -> None:
    case = render_case(
        "comma",
        left_text="alpha ",
        selected_text="foo",
        right_text=" beta",
        replacing_selection=True,
        left_edge="contiguous",
        right_edge="contiguous",
    )

    assert isinstance(case.result, TextInsertionProposal)
    adjustment = case.result.space_adjustment
    assert adjustment.replacing_selection
    assert adjustment.selection_text == "foo"
    assert adjustment.selection_text_hash is not None
    assert adjustment.planned_counts == (1, 0)


@pytest.mark.parametrize(
    ("left_text", "expected_reason"),
    [
        ("alpha   ", "run_exceeds_limit"),
        ("alpha\t ", "adjacent_whitespace_protected"),
        ("alpha\u00a0 ", "adjacent_whitespace_protected"),
        ("\t", "adjacent_whitespace_protected"),
        ("\n", "adjacent_whitespace_protected"),
    ],
)
def test_long_runs_and_non_space_whitespace_are_wholly_protected(
    left_text: str,
    expected_reason: str,
) -> None:
    case = render_case(
        "period",
        left_text=left_text,
        left_edge="contiguous",
    )

    assert isinstance(case.result, TextInsertionProposal)
    adjustment = case.result.space_adjustment.left
    assert adjustment.status == "protected"
    assert adjustment.reason == expected_reason
    assert adjustment.remove_count == 0


def test_unproven_run_exact_policy_and_no_space_never_plan_deletion() -> None:
    unproven = render_case(
        "period",
        left_text="  ",
        left_edge="contiguous",
        before_truncated=True,
    )
    exact = render_case(
        "period",
        app="code", insertion_policy_default="exact",
        document_language="python",
        left_text="alpha  ",
        left_edge="contiguous",
    )
    no_space = render_case(
        "hello",
        left_text="alpha  ",
        left_edge="contiguous",
        directive_ids=("no_space",),
    )

    assert isinstance(unproven.result, TextInsertionProposal)
    assert unproven.result.space_adjustment.left.reason == "run_extent_unproven"
    assert isinstance(exact.result, TextInsertionProposal)
    assert exact.result.space_adjustment.left.reason == "policy_exact"
    assert isinstance(no_space.result, TextInsertionProposal)
    assert no_space.result.space_adjustment.left.reason == "no_space_directive"
    assert not unproven.result.space_adjustment.requested
    assert not exact.result.space_adjustment.requested
    assert not no_space.result.space_adjustment.requested


def test_suppressed_leading_boundary_does_not_shift_intrinsic_span() -> None:
    case = render_case(
        "hello",
        left_text="left",
        left_edge="contiguous",
        directive_ids=("no_space",),
    )

    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == "hello"
    assert case.result.boundary_decisions[0].status == (
        "suppressed_by_no_space"
    )
    assert case.result.boundary_decisions[0].characters == " "
    assert case.result.intrinsic_span == (0, 5)
    assert tuple(part.role for part in case.result.plan.parts)[-1] == (
        "boundary_control"
    )


def test_empty_intrinsic_span_is_valid_for_a_nonempty_boundary_only_output() -> None:
    case = render_case(
        "hello",
        left_text="left",
        left_edge="contiguous",
    )
    assert isinstance(case.result, TextInsertionProposal)

    boundary_only = replace(
        case.result,
        rendered_text=" ",
        intrinsic_span=(1, 1),
        output_length=1,
    )

    assert boundary_only.rendered_text == " "
    assert boundary_only.intrinsic_span == (1, 1)
    with pytest.raises(ValueError, match="outside rendered text"):
        replace(boundary_only, intrinsic_span=(1, 2))


def test_document_edges_and_empty_unproven_context_are_distinct() -> None:
    document = render_case("hello")
    unproven = render_case(
        "hello",
        left_edge="contiguous",
        right_edge="unknown",
    )

    assert isinstance(document.result, TextInsertionProposal)
    assert document.result.rendered_text == "Hello"
    assert tuple(
        decision.status for decision in document.result.boundary_decisions
    ) == ("no_change", "no_change")
    assert isinstance(unproven.result, TextInsertionProposal)
    assert unproven.result.rendered_text == "hello"
    assert tuple(
        decision.status for decision in unproven.result.boundary_decisions
    ) == (
        "unknown_adjacent_context",
        "unknown_adjacent_context",
    )


def test_leading_format_sentinel_at_proven_document_start_is_ignored() -> None:
    case = render_case(
        "hello",
        left_text="\uFEFF",
        right_text="\n",
        left_edge="contiguous",
        right_edge="contiguous",
    )

    assert case.insertion_context.left_text == ""
    assert case.insertion_context.left_edge == "document_edge"
    assert case.insertion_context.left_text_reaches_document_start
    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == "Hello"


@pytest.mark.parametrize(
    ("left_text", "before_truncated"),
    (("\uFEFF", True), ("prior\uFEFF", False)),
)
def test_format_mark_is_retained_without_proven_leading_document_start(
    left_text: str,
    before_truncated: bool,
) -> None:
    case = render_case(
        "hello",
        left_text=left_text,
        left_edge="contiguous",
        before_truncated=before_truncated,
    )

    assert case.insertion_context.left_text == left_text
    assert case.insertion_context.left_edge == "contiguous"
    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == "hello"


@pytest.mark.parametrize(
    "left_text",
    (
        "future.\n\uFEFF\n",
        "future!\r\n\uFEFF\uFEFF\r\n\t",
        "future?\t\uFEFF \uFEFF\n  ",
    ),
)
def test_sentence_capitalization_looks_through_whitespace_format_marks(
    left_text: str,
) -> None:
    case = render_case(
        "on the long term planning",
        left_text=left_text,
        left_edge="contiguous",
    )

    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == "On the long term planning"
    # Sentence inference must not strip the marker or authorize layout changes.
    assert case.insertion_context.left_text == left_text
    assert case.result.space_adjustment.planned_counts == (0, 0)
    assert case.result.space_adjustment.left.reason == "adjacent_whitespace_protected"
    assert [change.rule_id for change in case.result.implicit_changes] == [
        "capitalization.after_terminal_punctuation"
    ]


@pytest.mark.parametrize(
    "left_text",
    (
        "future\n\uFEFF\n",
        "future.\n\u200B\n",
        "future.\uFEFF\n",
        "future.\n\uFEFF",
        "\n\uFEFF\n",
    ),
)
def test_sentence_format_mark_exception_requires_whitespace_and_punctuation(
    left_text: str,
) -> None:
    case = render_case(
        "on the long term planning",
        left_text=left_text,
        left_edge="contiguous",
    )

    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == "on the long term planning"
    assert case.insertion_context.left_text == left_text


@pytest.mark.parametrize(
    ("app", "document_language", "directive_ids"),
    (
        ("code", "python", ()),
        ("notepad", "plaintext", ("no_caps_on",)),
        ("notepad", "plaintext", ("no_caps_next",)),
    ),
)
def test_sentence_format_marks_do_not_override_explicit_case_policy(
    app: str,
    document_language: str,
    directive_ids: tuple[str, ...],
) -> None:
    case = render_case(
        "on the long term planning",
        app=app,
        document_language=document_language,
        directive_ids=directive_ids,
        left_text="future.\n\uFEFF\n",
        left_edge="contiguous",
        insertion_policy_default="exact" if app == "code" else None,
    )

    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == "on the long term planning"


@pytest.mark.parametrize(
    ("left", "payload", "right", "expected"),
    [
        ("(", "hello", "", "hello"),
        ("word", ",", "", ","),
        ("", "hello", ")", "Hello"),
        ("", "(", "word", "("),
    ],
)
def test_opening_and_closing_punctuation_suppress_external_boundaries(
    left: str,
    payload: str,
    right: str,
    expected: str,
) -> None:
    case = render_case(
        payload,
        left_text=left,
        right_text=right,
        left_edge="contiguous" if left else "document_edge",
        right_edge="contiguous" if right else "document_edge",
    )
    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == expected


@pytest.mark.parametrize(
    ("left_text", "before_truncated", "payload", "expected", "rule_id"),
    [
        ('world"', False, "next", " next", "spacing.smart_word_boundary"),
        ('He said "', False, "hello", "hello", "spacing.no_boundary_required"),
        ('("', False, "hello", "hello", "spacing.no_boundary_required"),
        ('end."', False, "next", " next", "spacing.smart_word_boundary"),
        ('word,"', False, "next", " next", "spacing.smart_word_boundary"),
        ('"', False, "hello", "hello", "spacing.no_boundary_required"),
        ('"', True, "hello", " hello", "spacing.ambiguous_quote_boundary"),
        ('x = ""', False, "next", " next", "spacing.ambiguous_quote_boundary"),
        ("boys'", False, "next", " next", "spacing.smart_word_boundary"),
        ("don'", False, "t", " t", "spacing.smart_word_boundary"),
        ("don\u2019", False, "next", " next", "spacing.smart_word_boundary"),
        ("world\u201d", False, "next", " next", "spacing.smart_word_boundary"),
        ("\u201c", False, "hello", "hello", "spacing.no_boundary_required"),
    ],
)
def test_left_context_quotes_are_classified_from_bounded_context(
    left_text: str,
    before_truncated: bool,
    payload: str,
    expected: str,
    rule_id: str,
) -> None:
    case = render_case(
        payload,
        left_text=left_text,
        left_edge="contiguous",
        before_truncated=before_truncated,
    )

    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == expected
    assert case.result.boundary_decisions[0].rule_id == rule_id


@pytest.mark.parametrize(
    ("payload", "right_text", "after_truncated", "expected", "rule_id"),
    [
        ("say", '"hello"', False, "say ", "spacing.smart_word_boundary"),
        ("say", '" end', False, "say", "spacing.no_boundary_required"),
        ("say", '"', False, "say", "spacing.no_boundary_required"),
        ("say", '"', True, "say ", "spacing.ambiguous_quote_boundary"),
        ("boy", "'s", False, "boy", "spacing.no_boundary_required"),
        ("boy", "\u2019s", False, "boy", "spacing.no_boundary_required"),
        ("say", "\u201chello\u201d", False, "say ", "spacing.smart_word_boundary"),
        ("say", "\u201d", False, "say", "spacing.no_boundary_required"),
        ("word", '""', False, "word ", "spacing.ambiguous_quote_boundary"),
    ],
)
def test_right_context_quotes_are_classified_from_bounded_context(
    payload: str,
    right_text: str,
    after_truncated: bool,
    expected: str,
    rule_id: str,
) -> None:
    case = render_case(
        payload,
        left_text="note ",
        right_text=right_text,
        left_edge="contiguous",
        right_edge="contiguous",
        after_truncated=after_truncated,
    )

    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == expected
    assert case.result.boundary_decisions[1].rule_id == rule_id


def test_terminal_punctuation_closes_both_prose_boundary_rules() -> None:
    after_context = render_case(
        "world",
        left_text="Hello.",
        left_edge="contiguous",
    )
    before_context = render_case(
        "Hello.",
        right_text="World",
        right_edge="contiguous",
    )
    intrinsic = render_case("Hello.World")

    assert isinstance(after_context.result, TextInsertionProposal)
    assert after_context.result.rendered_text == " World"
    assert {
        change.kind for change in after_context.result.implicit_changes
    } == {"boundary_insert", "sentence_capitalization"}
    assert isinstance(before_context.result, TextInsertionProposal)
    assert before_context.result.rendered_text == "Hello. "
    assert isinstance(intrinsic.result, TextInsertionProposal)
    assert intrinsic.result.rendered_text == "Hello.World"


@pytest.mark.parametrize("marker", ("•", "◦", "▪", "■"))
def test_list_marker_with_existing_space_capitalizes_without_another_boundary(
    marker: str,
) -> None:
    case = render_case(
        "grapple mechanics",
        left_text=marker + " ",
        left_edge="contiguous",
    )

    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == "Grapple mechanics"
    assert case.result.boundary_decisions[0].status == "no_change"
    assert not case.result.space_adjustment.requested
    assert [
        change.kind for change in case.result.implicit_changes
    ] == ["sentence_capitalization"]


@pytest.mark.parametrize("marker", ("•", "◦", "▪", "■"))
@pytest.mark.parametrize("space_count", (1, 2))
@pytest.mark.parametrize(
    ("payload", "expected"),
    (("option colon", "Option:"), ("colon", ":")),
)
def test_nested_list_separator_is_never_selected_for_space_normalization(
    marker: str,
    space_count: int,
    payload: str,
    expected: str,
) -> None:
    before = f"Agenda\n• Parent item\n\t◦ Nested item\n\t\t{marker}{' ' * space_count}"
    case = render_case(
        payload,
        left_text=before,
        right_text="\n◦ Next item",
        left_edge="contiguous",
        right_edge="contiguous",
    )

    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == expected
    assert case.insertion_context.left_text == before
    assert not case.result.space_adjustment.requested
    adjustment = case.result.space_adjustment.left
    assert adjustment.status == "protected"
    assert adjustment.reason == "list_marker_spacing_protected"
    assert adjustment.adjacent_space_count == space_count
    assert adjustment.remove_count == 0
    assert adjustment.guard == ""


def test_list_marker_protection_keeps_other_boundary_adjustments_available() -> None:
    case = render_case(
        "dot",
        left_text="Agenda\n■ ",
        right_text="  next",
        left_edge="contiguous",
        right_edge="contiguous",
        replacing_selection=True,
        selected_text="previous",
    )

    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == "."
    assert case.result.space_adjustment.planned_counts == (0, 2)
    assert case.result.space_adjustment.selection_text == "previous"
    assert case.result.space_adjustment.right.reason == "punctuation_join"


def test_space_after_list_content_still_joins_spoken_punctuation() -> None:
    case = render_case(
        "colon",
        left_text="Agenda\n■ Option ",
        right_text="\n◦ Next item",
        left_edge="contiguous",
        right_edge="contiguous",
    )

    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == ":"
    assert case.result.space_adjustment.planned_counts == (1, 0)
    assert case.result.space_adjustment.left.reason == "punctuation_join"


@pytest.mark.parametrize("separator", [",", ";", ":", ")"])
def test_trailing_punctuation_requires_a_boundary_only_after_it(
    separator: str,
) -> None:
    after_context = render_case(
        "next",
        left_text=f"word{separator}",
        left_edge="contiguous",
    )
    punctuation_payload = render_case(
        separator,
        left_text="word",
        right_text="next",
        left_edge="contiguous",
        right_edge="contiguous",
    )

    assert isinstance(after_context.result, TextInsertionProposal)
    assert after_context.result.rendered_text == " next"
    assert isinstance(punctuation_payload.result, TextInsertionProposal)
    assert punctuation_payload.result.rendered_text == f"{separator} "


@pytest.mark.parametrize(
    ("left_text", "payload", "right_text", "expected"),
    [
        # An open bracket begins a word, so it takes a boundary before it.
        ("word", "(", "", " ("),
        ("word", "[", "", " ["),
        ("word", "{", "", " {"),
        # The same rule seen from the other side: dictated text landing
        # immediately before an open bracket already in the document.
        ("", "word", "(", "Word "),
        # "<" is deliberately excluded from the bracket set.
        ("word", "<", "", "<"),
        (">", "next", "", "next"),
        # A close bracket takes no boundary before it,
        ("word", ")", "", ")"),
        ("word", "]", "", "]"),
        ("word", "}", "", "}"),
        # but does require one after it.
        ("word)", "next", "", " next"),
        ("word]", "next", "", " next"),
        ("word}", "next", "", " next"),
    ],
)
def test_brackets_take_word_boundaries_on_their_outer_side(
    left_text: str,
    payload: str,
    right_text: str,
    expected: str,
) -> None:
    case = render_case(
        payload,
        left_text=left_text,
        right_text=right_text,
        left_edge="contiguous" if left_text else "document_edge",
        right_edge="contiguous" if right_text else "document_edge",
    )

    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == expected


@pytest.mark.parametrize(
    ("left_text", "expected"),
    (("Hello.", " World"), ("Hello.\n\uFEFF\n", "World")),
)
def test_adjacent_gap_blocks_guess_but_distant_truncation_does_not(
    left_text: str,
    expected: str,
) -> None:
    gapped = render_case(
        "world",
        left_text=left_text,
        left_edge="gapped",
    )
    approximate_edge = render_case(
        "world",
        left_text=left_text,
        left_edge="contiguous",
        quality=ContextQuality(
            approximate_fields=("surrounding_text.before_edge",)
        ),
    )
    distant_truncation = render_case(
        "world",
        left_text=left_text,
        left_edge="contiguous",
        before_truncated=True,
    )

    assert isinstance(gapped.result, TextInsertionProposal)
    assert gapped.result.rendered_text == "world"
    assert (
        gapped.result.boundary_decisions[0].status
        == "unknown_adjacent_context"
    )
    assert isinstance(approximate_edge.result, TextInsertionProposal)
    assert approximate_edge.result.rendered_text == "world"
    assert isinstance(distant_truncation.result, TextInsertionProposal)
    assert distant_truncation.result.rendered_text == expected


def test_selection_replacement_uses_only_before_and_after_context() -> None:
    case = render_case(
        "middle",
        left_text="left",
        right_text="right",
        left_edge="contiguous",
        right_edge="contiguous",
        replacing_selection=True,
        selected_text="private selected punctuation!!!",
    )

    assert case.insertion_context.replacing_selection
    assert "private" not in case.insertion_context.left_text
    assert "private" not in case.insertion_context.right_text
    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == " middle "


@pytest.mark.parametrize(
    ("left_text", "left_edge"),
    [
        ("", "document_edge"),
        ("Sentence. ", "contiguous"),
    ],
)
def test_selection_replacement_capitalizes_from_selection_start(
    left_text: str,
    left_edge: str,
) -> None:
    case = render_case(
        "actually",
        left_text=left_text,
        left_edge=left_edge,  # type: ignore[arg-type]
        replacing_selection=True,
        selected_text="replace me",
    )

    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == "Actually"


def test_no_space_suppresses_an_ambiguous_quote_boundary_with_its_rule() -> None:
    case = render_case(
        "next",
        left_text='"',
        left_edge="contiguous",
        before_truncated=True,
        directive_ids=("no_space",),
    )

    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == "next"
    decision = case.result.boundary_decisions[0]
    assert decision.status == "suppressed_by_no_space"
    assert decision.characters == " "
    assert decision.rule_id == "spacing.ambiguous_quote_boundary"
    assert case.result.one_shot_slots_to_consume_on_success == frozenset(
        {"next_boundary_spacing"}
    )
    suppression = next(
        change
        for change in case.result.implicit_changes
        if change.kind == "boundary_suppression"
    )
    assert suppression.rule_id == "spacing.ambiguous_quote_boundary"


def test_empty_configured_ambiguous_boundary_retains_rule_and_pending_no_space() -> None:
    case = render_case(
        "next",
        left_text='"',
        left_edge="contiguous",
        before_truncated=True,
        directive_ids=("no_space",),
    )
    empty_guidelines = replace(
        case.guidelines,
        values=replace(
            case.guidelines.values,
            spacing=SpacingGuidelines(""),
        ),
    )
    result = TextRenderer().render(
        TextRenderRequest(
            identity=case.identity,
            plan=case.plan,
            directive_transition=case.transition,
            insertion_policy=case.policy,
            guidelines=empty_guidelines,
            insertion_context=case.insertion_context,
            configuration_generation=GENERATION,
        )
    )

    assert isinstance(result, TextInsertionProposal)
    assert result.rendered_text == "next"
    assert result.boundary_decisions[0].status == "no_change"
    assert (
        result.boundary_decisions[0].rule_id
        == "spacing.ambiguous_quote_boundary"
    )
    assert result.one_shot_slots_to_consume_on_success == frozenset()
    assert result.successor_state_after_success.suppress_next_boundary
