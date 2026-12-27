# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace

import pytest

from tests.m18_helpers import M18Case, render_case
from voice_muffin.context.model import AdjacentEdgeStatus, ContextQuality
from voice_muffin.insertion.context_view import (
    EndpointFinalContext,
    build_final_context,
    derive_effective_insertion_context,
)
from voice_muffin.transcription.model import (
    TextInsertionProposal,
    TextRenderFailure,
)


def test_empty_editor_barriers_derive_consistent_document_edges() -> None:
    before = "outside page labels\uFFFC"
    after = "\n\uFFFCoutside page labels"
    case = render_case(
        "hello",
        left_text=before,
        right_text=after,
        left_edge="contiguous",
        right_edge="contiguous",
    )

    surrounding = case.final_context.endpoint_context.surrounding_text
    assert surrounding is not None
    assert surrounding.before == before
    assert surrounding.after == after
    assert case.insertion_context.left_text == ""
    assert case.insertion_context.right_text == ""
    assert case.insertion_context.left_edge == "document_edge"
    assert case.insertion_context.right_edge == "document_edge"
    assert case.insertion_context.left_object_barrier_applied
    assert case.insertion_context.right_object_barrier_applied
    assert not case.insertion_context.left_text_reaches_document_start
    assert not case.insertion_context.right_text_reaches_document_end

    proposal = _proposal(case)
    assert proposal.rendered_text == "Hello"
    assert tuple(
        decision.context_provenance
        for decision in proposal.boundary_decisions
    ) == (
        "endpoint:captured:document_edge",
        "endpoint:captured:document_edge",
    )


@pytest.mark.parametrize(
    (
        "before",
        "after",
        "expected_left",
        "expected_right",
        "expected_edges",
        "expected_rendered",
    ),
    [
        (
            "outside\uFFFC",
            "world\uFFFCoutside",
            "",
            "world",
            ("document_edge", "contiguous"),
            "Hello ",
        ),
        (
            "outside\uFFFCHello",
            "world\uFFFCoutside",
            "Hello",
            "world",
            ("contiguous", "contiguous"),
            " hello ",
        ),
        (
            "outside\uFFFCHello",
            "\uFFFCoutside",
            "Hello",
            "",
            ("contiguous", "document_edge"),
            " hello",
        ),
    ],
)
def test_barriers_preserve_local_context_at_beginning_middle_and_end(
    before: str,
    after: str,
    expected_left: str,
    expected_right: str,
    expected_edges: tuple[AdjacentEdgeStatus, AdjacentEdgeStatus],
    expected_rendered: str,
) -> None:
    case = render_case(
        "hello",
        left_text=before,
        right_text=after,
        left_edge="contiguous",
        right_edge="contiguous",
    )

    assert (
        case.insertion_context.left_text,
        case.insertion_context.right_text,
    ) == (expected_left, expected_right)
    assert (
        case.insertion_context.left_edge,
        case.insertion_context.right_edge,
    ) == expected_edges
    assert case.insertion_context.left_object_barrier_applied
    assert case.insertion_context.right_object_barrier_applied
    assert _proposal(case).rendered_text == expected_rendered


def test_repeated_dictation_uses_new_local_context_after_initial_edge() -> None:
    first = render_case(
        "hello",
        left_text="outside\uFFFC",
        right_text="\uFFFCoutside",
        left_edge="contiguous",
        right_edge="contiguous",
    )
    second = render_case(
        "world",
        left_text="outside\uFFFCHello",
        right_text="\uFFFCoutside",
        left_edge="contiguous",
        right_edge="contiguous",
    )

    assert _proposal(first).rendered_text == "Hello"
    assert second.insertion_context.left_text == "Hello"
    assert second.insertion_context.left_edge == "contiguous"
    assert _proposal(second).rendered_text == " world"


def test_nearest_barrier_to_each_caret_side_wins() -> None:
    case = render_case(
        "hello",
        left_text="outside\uFFFCstale\uFFFClocal",
        right_text="near\uFFFCstale\uFFFCoutside",
        left_edge="contiguous",
        right_edge="contiguous",
    )

    assert case.insertion_context.left_text == "local"
    assert case.insertion_context.right_text == "near"
    assert case.insertion_context.left_edge == "contiguous"
    assert case.insertion_context.right_edge == "contiguous"
    assert _proposal(case).rendered_text == " hello "


def test_fully_selected_marker_bracketed_input_ignores_selected_text() -> None:
    selected = "selected \uFFFC content"
    case = render_case(
        "hello",
        left_text="outside\uFFFC",
        right_text="\uFFFCoutside",
        left_edge="contiguous",
        right_edge="contiguous",
        replacing_selection=True,
        selected_text=selected,
    )

    surrounding = case.final_context.endpoint_context.surrounding_text
    assert surrounding is not None
    assert surrounding.selected == selected
    assert case.insertion_context.replacing_selection
    assert case.insertion_context.left_text == ""
    assert case.insertion_context.right_text == ""
    assert case.insertion_context.left_edge == "document_edge"
    assert case.insertion_context.right_edge == "document_edge"
    assert case.insertion_context.left_object_barrier_applied
    assert case.insertion_context.right_object_barrier_applied
    assert _proposal(case).rendered_text == "Hello"


def test_partial_replacement_projects_both_sides_only() -> None:
    selected = "private \uFFFC selection"
    case = render_case(
        "middle",
        left_text="outside\uFFFCleft",
        right_text="right\uFFFCoutside",
        left_edge="contiguous",
        right_edge="contiguous",
        replacing_selection=True,
        selected_text=selected,
    )

    surrounding = case.final_context.endpoint_context.surrounding_text
    assert surrounding is not None
    assert surrounding.selected == selected
    assert case.insertion_context.replacing_selection
    assert case.insertion_context.left_text == "left"
    assert case.insertion_context.right_text == "right"
    assert case.insertion_context.left_object_barrier_applied
    assert case.insertion_context.right_object_barrier_applied
    assert _proposal(case).rendered_text == " middle "


@pytest.mark.parametrize(
    "line_breaks",
    ["\n", "\r", "\r\n", "\n\r\r\n"],
)
def test_only_cr_and_lf_are_ignored_beside_a_barrier(
    line_breaks: str,
) -> None:
    case = render_case(
        "hello",
        left_text=f"outside\uFFFC{line_breaks}",
        right_text=f"{line_breaks}\uFFFCoutside",
        left_edge="contiguous",
        right_edge="contiguous",
    )

    assert case.insertion_context.left_text == ""
    assert case.insertion_context.right_text == ""
    assert case.insertion_context.left_edge == "document_edge"
    assert case.insertion_context.right_edge == "document_edge"
    assert case.insertion_context.left_object_barrier_applied
    assert case.insertion_context.right_object_barrier_applied
    assert _proposal(case).rendered_text == "Hello"


@pytest.mark.parametrize(
    "retained",
    [" ", "\t", "\v", "\f", "\u0085", "\u2028", "\u2029"],
)
def test_other_unicode_whitespace_is_retained_as_contiguous(
    retained: str,
) -> None:
    case = render_case(
        "hello",
        left_text=f"outside\uFFFC{retained}",
        right_text=f"{retained}\uFFFCoutside",
        left_edge="contiguous",
        right_edge="contiguous",
    )

    assert case.insertion_context.left_text == retained
    assert case.insertion_context.right_text == retained
    assert case.insertion_context.left_edge == "contiguous"
    assert case.insertion_context.right_edge == "contiguous"
    assert case.insertion_context.left_object_barrier_applied
    assert case.insertion_context.right_object_barrier_applied
    proposal = _proposal(case)
    assert proposal.rendered_text == "hello"
    assert tuple(
        decision.status for decision in proposal.boundary_decisions
    ) == ("no_change", "no_change")


def test_structural_line_break_rule_requires_a_barrier() -> None:
    barrier = render_case(
        "hello",
        left_text="outside\uFFFC\n",
        left_edge="contiguous",
    )
    ordinary = render_case(
        "hello",
        left_text="outside\n",
        left_edge="contiguous",
    )

    assert barrier.insertion_context.left_text == ""
    assert barrier.insertion_context.left_edge == "document_edge"
    assert _proposal(barrier).rendered_text == "Hello"
    assert ordinary.insertion_context.left_text == "outside\n"
    assert ordinary.insertion_context.left_edge == "contiguous"
    assert not ordinary.insertion_context.left_object_barrier_applied
    assert _proposal(ordinary).rendered_text == "hello"


@pytest.mark.parametrize(
    "edge",
    ["gapped", "unknown", "document_edge"],
)
def test_noncontiguous_qualified_edges_are_not_projected(
    edge: AdjacentEdgeStatus,
) -> None:
    captured = "outside\uFFFClocal"
    case = render_case(
        "hello",
        left_text=captured,
        left_edge=edge,
    )

    assert case.insertion_context.left_text == captured
    assert case.insertion_context.left_edge == edge
    assert not case.insertion_context.left_object_barrier_applied
    if edge == "document_edge":
        assert isinstance(case.result, TextRenderFailure)
        assert case.result.code == "context_unavailable"


def test_approximate_edge_evidence_becomes_unknown_without_projection() -> None:
    captured = "outside\uFFFClocal"
    case = render_case(
        "hello",
        left_text=captured,
        left_edge="contiguous",
        quality=ContextQuality(
            approximate_fields=("surrounding_text.before_edge",)
        ),
    )

    assert case.insertion_context.left_text == captured
    assert case.insertion_context.left_edge == "unknown"
    assert not case.insertion_context.left_object_barrier_applied


def test_unavailable_surrounding_content_does_not_run_projection() -> None:
    case = render_case(
        "hello",
        left_text="outside\uFFFClocal",
        right_text="local\uFFFCoutside",
        left_edge="contiguous",
        right_edge="contiguous",
        quality=ContextQuality(
            unavailable_fields=("surrounding_text.content",)
        ),
    )

    assert case.insertion_context.left_text == ""
    assert case.insertion_context.right_text == ""
    assert case.insertion_context.left_edge == "unknown"
    assert case.insertion_context.right_edge == "unknown"
    assert not case.insertion_context.left_object_barrier_applied
    assert not case.insertion_context.right_object_barrier_applied


def test_projection_only_inspects_the_bounded_adjacent_slice() -> None:
    case = render_case(
        "hello",
        left_text="\uFFFC" + ("a" * 300),
        left_edge="contiguous",
    )

    assert case.insertion_context.left_text == "a" * 256
    assert case.insertion_context.left_edge == "contiguous"
    assert not case.insertion_context.left_object_barrier_applied


def test_context_slice_completeness_tracks_capture_and_renderer_truncation() -> None:
    complete = render_case(
        "hello",
        left_text="left",
        right_text="right",
        left_edge="contiguous",
        right_edge="contiguous",
    )
    capture_truncated = render_case(
        "hello",
        left_text="left",
        right_text="right",
        left_edge="contiguous",
        right_edge="contiguous",
        before_truncated=True,
        after_truncated=True,
    )
    renderer_truncated = derive_effective_insertion_context(
        render_case(
            "hello",
            left_text='x"',
            left_edge="contiguous",
        ).final_context,
        max_adjacent_chars=1,
    )

    assert complete.insertion_context.left_text_reaches_document_start
    assert complete.insertion_context.right_text_reaches_document_end
    assert not (
        capture_truncated.insertion_context.left_text_reaches_document_start
    )
    assert not (
        capture_truncated.insertion_context.right_text_reaches_document_end
    )
    assert renderer_truncated.left_text == '"'
    assert not renderer_truncated.left_text_reaches_document_start


@pytest.mark.parametrize(
    ("side", "context_text"),
    [
        ("left", 'outside\uFFFC"'),
        ("right", '"\uFFFCoutside'),
    ],
)
def test_quote_beyond_object_barrier_remains_ambiguous(
    side: str,
    context_text: str,
) -> None:
    case = render_case(
        "next",
        left_text=context_text if side == "left" else "note ",
        right_text=context_text if side == "right" else "",
        left_edge="contiguous",
        right_edge="contiguous" if side == "right" else "document_edge",
    )
    decision_index = 0 if side == "left" else 1

    assert getattr(
        case.insertion_context,
        f"{side}_object_barrier_applied",
    )
    assert not getattr(
        case.insertion_context,
        (
            "left_text_reaches_document_start"
            if side == "left"
            else "right_text_reaches_document_end"
        ),
    )
    assert _proposal(case).boundary_decisions[decision_index].rule_id == (
        "spacing.ambiguous_quote_boundary"
    )
    assert _proposal(case).boundary_decisions[decision_index].status == "insert"


def test_no_marker_behavior_and_applied_flags_remain_independent() -> None:
    no_markers = render_case(
        "hello",
        left_text="left",
        right_text="right",
        left_edge="contiguous",
        right_edge="contiguous",
    )
    left_only = render_case(
        "hello",
        left_text="outside\uFFFCleft",
        right_text="right",
        left_edge="contiguous",
        right_edge="contiguous",
    )

    assert not no_markers.insertion_context.left_object_barrier_applied
    assert not no_markers.insertion_context.right_object_barrier_applied
    assert _proposal(no_markers).rendered_text == " hello "
    assert left_only.insertion_context.left_text == "left"
    assert left_only.insertion_context.right_text == "right"
    assert left_only.insertion_context.left_object_barrier_applied
    assert not left_only.insertion_context.right_object_barrier_applied
    assert _proposal(left_only).rendered_text == " hello "


def test_focus_value_preview_has_no_bearing_on_projection() -> None:
    case = render_case(
        "hello",
        left_text="outside\uFFFC",
        right_text="\uFFFCoutside",
        left_edge="contiguous",
        right_edge="contiguous",
    )
    endpoint = case.final_context.endpoint_context
    assert endpoint.focus is not None
    with_misleading_preview = replace(
        endpoint,
        focus=replace(
            endpoint.focus,
            value_preview="outer document text\uFFFCnot editor proof",
        ),
    )
    rebuilt = build_final_context(
        case.identity,
        with_misleading_preview,
        case.final_context.endpoint_capture,
        had_preceding_effects=False,
    )
    assert isinstance(rebuilt, EndpointFinalContext)

    projected = derive_effective_insertion_context(rebuilt)
    assert projected.left_text == ""
    assert projected.right_text == ""
    assert projected.left_edge == "document_edge"
    assert projected.right_edge == "document_edge"
    assert projected.left_object_barrier_applied
    assert projected.right_object_barrier_applied


def test_exact_policy_leaves_payload_byte_for_byte_unchanged() -> None:
    payload = "hello Straße"
    case = render_case(
        payload,
        app="code", insertion_policy_default="exact",
        document_language="python",
        left_text="outside\uFFFC",
        right_text="\uFFFCoutside",
        left_edge="contiguous",
        right_edge="contiguous",
    )

    assert case.policy.name == "exact"
    assert case.insertion_context.left_object_barrier_applied
    assert case.insertion_context.right_object_barrier_applied
    assert _proposal(case).rendered_text == payload


def test_inline_object_false_edge_is_an_explicit_accepted_limitation() -> None:
    case = render_case(
        "hello",
        left_text="mid sentence\uFFFC",
        left_edge="contiguous",
    )

    assert case.insertion_context.left_text == ""
    assert case.insertion_context.left_edge == "document_edge"
    assert case.insertion_context.left_object_barrier_applied
    assert _proposal(case).rendered_text == "Hello"


def test_empty_smart_nonprose_field_may_capitalize() -> None:
    case = render_case(
        "alice",
        app="search",
        left_text="outside\uFFFC",
        right_text="\uFFFCoutside",
        left_edge="contiguous",
        right_edge="contiguous",
    )

    assert case.policy.name == "smart"
    assert _proposal(case).rendered_text == "Alice"


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("left_object_barrier_applied", 1),
        ("right_object_barrier_applied", None),
        ("left_text_reaches_document_start", 1),
        ("right_text_reaches_document_end", None),
    ],
)
def test_effective_context_flags_are_strict_booleans(
    field: str,
    invalid: object,
) -> None:
    case = render_case("hello")

    with pytest.raises(TypeError, match=f"{field} must be a boolean"):
        replace(case.insertion_context, **{field: invalid})


def _proposal(case: M18Case) -> TextInsertionProposal:
    assert isinstance(case.result, TextInsertionProposal)
    return case.result
