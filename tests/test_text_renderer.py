# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace

from tests.m18_helpers import GENERATION, render_case
from voice_muffin.transcription.model import (
    TextInsertionProposal,
    TextRenderFailure,
    TextRenderRequest,
)
from voice_muffin.transcription.renderer import TextRenderer


def test_text_proposal_retains_complete_basis_and_typed_provenance() -> None:
    case = render_case(
        "world",
        left_text="Hello.",
        right_text="again",
        left_edge="contiguous",
        right_edge="contiguous",
    )

    assert isinstance(case.result, TextInsertionProposal)
    proposal = case.result
    assert proposal.identity is case.identity
    assert (
        proposal.final_target_evidence_id
        == case.insertion_context.final_target_evidence_id
        == case.policy.final_target_evidence_id
        == case.guidelines.final_target_evidence_id
    )
    assert (
        proposal.directive_transition_id
        == case.transition.transition_id
        == case.plan.directive_transition_id
    )
    assert (
        proposal.directive_state_fingerprint
        == case.transition.timeline_state_fingerprint
    )
    assert (
        proposal.guideline_resolution_id
        == case.guidelines.resolution_id
    )
    assert (
        proposal.insertion_policy_resolution_id
        == case.policy.resolution_id
    )
    assert tuple(
        decision.side for decision in proposal.boundary_decisions
    ) == ("left", "right")
    assert all(
        decision.context_provenance
        == "endpoint:captured:contiguous"
        for decision in proposal.boundary_decisions
    )
    assert all(
        decision.rule_id is not None
        for decision in proposal.boundary_decisions
    )


def test_render_bound_applies_after_inferred_boundaries() -> None:
    case = render_case(
        "hello",
        left_text="left",
        left_edge="contiguous",
        max_render_chars=5,
    )

    assert isinstance(case.result, TextRenderFailure)
    assert case.result.code == "overflow"
    assert case.result.details_code == (
        "rendered_output_exceeds_render_bound"
    )
    assert case.payload.text == "hello"
    assert case.transition.effective_for_text == case.transition.before


def test_unsupported_locale_and_context_contradiction_are_tagged() -> None:
    case = render_case("hello")
    unsupported = replace(
        case.guidelines,
        values=replace(case.guidelines.values, locale="fr-CA"),
    )
    unsupported_result = _render(case, guidelines=unsupported)
    contradiction = replace(
        case.insertion_context,
        left_text="private",
        left_edge="document_edge",
    )
    context_result = _render(
        case,
        insertion_context=contradiction,
    )

    assert isinstance(unsupported_result, TextRenderFailure)
    assert unsupported_result.code == "unsupported_locale"
    assert isinstance(context_result, TextRenderFailure)
    assert context_result.code == "context_unavailable"
    assert "private" not in repr(context_result)


def test_invalid_plan_transform_is_tagged_instead_of_partially_rendered() -> None:
    case = render_case("hello")
    invalid_part = replace(case.plan.parts[0], transform="upper")
    invalid_plan = replace(
        case.plan,
        parts=(invalid_part, *case.plan.parts[1:]),
    )
    result = _render(case, plan=invalid_plan)

    assert isinstance(result, TextRenderFailure)
    assert result.code == "invalid_plan"
    assert result.details_code == "render_plan_transform_intent_mismatch"
    assert not hasattr(result, "rendered_text")


def test_altered_plan_join_and_provenance_are_tagged() -> None:
    case = render_case("hello")
    changed_join = replace(
        case.plan,
        parts=(
            replace(case.plan.parts[0], join_left="join"),
            *case.plan.parts[1:],
        ),
    )
    changed_provenance = replace(
        case.plan,
        parts=(
            replace(case.plan.parts[0], provenance=None),
            *case.plan.parts[1:],
        ),
    )

    join_result = _render(case, plan=changed_join)
    provenance_result = _render(case, plan=changed_provenance)

    assert isinstance(join_result, TextRenderFailure)
    assert join_result.code == "invalid_plan"
    assert join_result.details_code == "render_plan_intrinsic_join_mismatch"
    assert isinstance(provenance_result, TextRenderFailure)
    assert provenance_result.code == "invalid_plan"
    assert provenance_result.details_code == (
        "render_plan_payload_provenance_mismatch"
    )


def test_intrinsic_payload_characters_and_inputs_remain_unchanged() -> None:
    case = render_case(
        "hello world",
        left_text="left",
        right_text="right",
        left_edge="contiguous",
        right_edge="contiguous",
    )
    original_parts = case.plan.parts
    original_state = case.transition.effective_for_text
    rerendered = _render(case)

    assert isinstance(case.result, TextInsertionProposal)
    assert isinstance(rerendered, TextInsertionProposal)
    assert rerendered.rendered_text == " hello world "
    assert rerendered.proposal_id == case.result.proposal_id
    assert case.plan.parts == original_parts
    assert case.plan.intrinsic_text == "hello world"
    assert case.transition.effective_for_text == original_state


def test_punctuation_and_number_parts_are_intrinsic_not_implicit_changes() -> None:
    case = render_case("version 2.0!")

    assert isinstance(case.result, TextInsertionProposal)
    assert case.plan.intrinsic_text == "version 2.0!"
    assert tuple(part.role for part in case.plan.intrinsic_parts) == (
        "content",
        "literal",
        "number",
        "punctuation",
        "number",
        "punctuation",
    )
    assert all(
        change.kind != "boundary_insert"
        for change in case.result.implicit_changes
    )


def test_effective_context_retains_only_bounded_adjacent_slices() -> None:
    case = render_case(
        "hello",
        left_text=("a" * 300) + "Z",
        right_text=("R" + ("b" * 300)),
        left_edge="contiguous",
        right_edge="contiguous",
    )

    assert len(case.insertion_context.left_text) == 256
    assert len(case.insertion_context.right_text) == 256
    assert case.insertion_context.left_text.endswith("Z")
    assert case.insertion_context.right_text.startswith("R")


def _render(
    case,  # type: ignore[no-untyped-def]
    *,
    plan=None,  # type: ignore[no-untyped-def]
    guidelines=None,  # type: ignore[no-untyped-def]
    insertion_context=None,  # type: ignore[no-untyped-def]
):
    return TextRenderer().render(
        TextRenderRequest(
            identity=case.identity,
            plan=case.plan if plan is None else plan,
            directive_transition=case.transition,
            insertion_policy=case.policy,
            guidelines=(
                case.guidelines
                if guidelines is None
                else guidelines
            ),
            insertion_context=(
                case.insertion_context
                if insertion_context is None
                else insertion_context
            ),
            configuration_generation=GENERATION,
        )
    )
