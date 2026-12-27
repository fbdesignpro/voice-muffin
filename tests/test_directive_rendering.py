# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace

import pytest

from tests.m18_helpers import GENERATION, render_case
from voice_muffin.commands.model import TokenSpan
from voice_muffin.context.directive_state import (
    AppliedDirectiveStateOrigin,
    BuiltInDirectiveStateOrigin,
    DirectiveState,
)
from voice_muffin.directives.catalog import load_default_directive_catalog
from voice_muffin.directives.interpreter import DirectiveStateInterpreter
from voice_muffin.directives.model import DirectiveStep
from voice_muffin.transcription.model import (
    DirectiveOnlyStateProposal,
    PersistentFailureStateProposal,
    StateOnlyPreparationFailure,
    TextInsertionProposal,
    TextRenderFailure,
    TextRenderRequest,
)
from voice_muffin.transcription.renderer import (
    TextRenderer,
    prepare_state_only,
)


def _caps_state(mode: str) -> DirectiveState:
    return DirectiveState(
        caps=mode,  # type: ignore[arg-type]
        provenance=(
            AppliedDirectiveStateOrigin(
                directive_id="prior-caps",
                utterance_id="prior",
                program_id="prior-program",
                original_step_index=0,
                transition_kind="set_persistent_caps",
                axis="capitalization",
                state_slot="persistent_capitalization",
                active_value=mode,  # type: ignore[arg-type]
            ),
        ),
    )


def _pending_no_space_state() -> DirectiveState:
    return DirectiveState(
        suppress_next_boundary=True,
        provenance=(
            BuiltInDirectiveStateOrigin(),
            AppliedDirectiveStateOrigin(
                directive_id="prior-no-space",
                utterance_id="prior",
                program_id="prior-program",
                original_step_index=0,
                transition_kind="suppress_next_boundary",
                axis="spacing",
                state_slot="next_boundary_spacing",
                active_value=True,
            ),
        ),
    )


@pytest.mark.parametrize(
    ("state", "payload", "expected"),
    [
        (_caps_state("upper"), "Straße déjà", "STRASSE DÉJÀ"),
        (_caps_state("lower"), "Straße DÉJÀ", "straße déjà"),
        (_caps_state("upper"), "ⅳ", "Ⅳ"),
        (_caps_state("lower"), "Ⅳ", "ⅳ"),
    ],
)
def test_persistent_unicode_caps_are_deterministic_and_provenance_bearing(
    state: DirectiveState,
    payload: str,
    expected: str,
) -> None:
    case = render_case(
        payload,
        before_state=state,
        left_edge="unknown",
        right_edge="unknown",
    )

    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == expected
    assert case.result.applied_transforms
    assert all(
        transform.origin_id == "prior-caps"
        for transform in case.result.applied_transforms
    )


def test_smart_sentence_caps_changes_only_first_cased_character() -> None:
    case = render_case("123 hello WORLD")

    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == "123 Hello WORLD"
    sentence = tuple(
        transform
        for transform in case.result.applied_transforms
        if transform.transform == "capitalize_initial"
    )
    assert len(sentence) == 1
    assert sentence[0].character_index == 4


def test_exact_policy_adds_nothing_but_explicit_caps_still_apply() -> None:
    normal = render_case(
        "hello world",
        app="code", insertion_policy_default="exact",
        document_language="python",
        left_text="left",
        right_text="right",
        left_edge="contiguous",
        right_edge="contiguous",
    )
    upper = render_case(
        "hello world",
        app="code", insertion_policy_default="exact",
        document_language="python",
        left_text="left",
        right_text="right",
        left_edge="contiguous",
        right_edge="contiguous",
        directive_ids=("all_caps_on",),
    )

    assert normal.policy.name == "exact"
    assert isinstance(normal.result, TextInsertionProposal)
    assert normal.result.rendered_text == "hello world"
    assert not normal.result.implicit_changes
    assert isinstance(upper.result, TextInsertionProposal)
    assert upper.result.rendered_text == "HELLO WORLD"
    assert {
        transform.transform for transform in upper.result.applied_transforms
    } == {"upper"}


def test_ordered_all_caps_on_then_caps_off_uses_final_normal_state() -> None:
    case = render_case(
        "mixed Case",
        directive_ids=("all_caps_on", "caps_off"),
        left_edge="unknown",
        right_edge="unknown",
    )

    assert case.transition.applied_directive_ids == (
        "all_caps_on",
        "caps_off",
    )
    assert case.transition.effective_for_text.caps == "normal"
    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == "mixed Case"
    assert not any(
        transform.transform in {"upper", "lower"}
        for transform in case.result.applied_transforms
    )


def test_no_space_suppresses_left_first_and_consumes_only_after_success() -> None:
    case = render_case(
        "middle",
        left_text="left",
        right_text="right",
        left_edge="contiguous",
        right_edge="contiguous",
        directive_ids=("no_space",),
    )

    assert case.transition.effective_for_text.suppress_next_boundary
    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == "middle "
    assert tuple(
        decision.status for decision in case.result.boundary_decisions
    ) == ("suppressed_by_no_space", "insert")
    assert case.result.one_shot_slots_to_consume_on_success == frozenset(
        {"next_boundary_spacing"}
    )
    assert not (
        case.result.successor_state_after_success.suppress_next_boundary
    )
    assert case.transition.effective_for_text.suppress_next_boundary


def test_no_space_suppresses_right_when_left_is_not_applicable() -> None:
    case = render_case(
        "middle",
        right_text="right",
        right_edge="contiguous",
        directive_ids=("no_space",),
    )

    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == "Middle"
    assert tuple(
        decision.status for decision in case.result.boundary_decisions
    ) == ("no_change", "suppressed_by_no_space")
    assert not (
        case.result.successor_state_after_success.suppress_next_boundary
    )


def test_plain_payload_consumes_previously_pending_no_space_when_applicable() -> None:
    case = render_case(
        "middle",
        before_state=_pending_no_space_state(),
        left_text="left",
        left_edge="contiguous",
        right_edge="document_edge",
    )

    assert case.plan.declared_payload_owner == "plain"
    assert case.transition.applied == ()
    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == "middle"
    assert (
        case.result.boundary_decisions[0].status
        == "suppressed_by_no_space"
    )
    assert case.result.one_shot_slots_to_consume_on_success == frozenset(
        {"next_boundary_spacing"}
    )
    assert not (
        case.result.successor_state_after_success.suppress_next_boundary
    )
    control = tuple(
        part
        for part in case.plan.parts
        if part.role == "boundary_control"
    )
    assert len(control) == 1
    assert control[0].provenance is not None
    assert control[0].provenance.source_id == "prior-no-space"


@pytest.mark.parametrize(
    ("app", "left_text", "left_edge"),
    [
        ("code", "left", "contiguous"),
        ("notepad", "", "unknown"),
    ],
)
def test_no_space_remains_pending_without_applicable_inferred_boundary(
    app: str,
    left_text: str,
    left_edge: str,
) -> None:
    case = render_case(
        "hello world",
        app=app,
        document_language="python" if app == "code" else "plaintext",
        left_text=left_text,
        left_edge=left_edge,  # type: ignore[arg-type]
        right_edge="unknown",
        directive_ids=("no_space",),
        insertion_policy_default="exact" if app == "code" else None,
    )

    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == "hello world"
    assert case.result.one_shot_slots_to_consume_on_success == frozenset()
    assert case.result.successor_state_after_success.suppress_next_boundary


def test_post_unicode_case_expansion_obeys_render_bound() -> None:
    case = render_case(
        "ß",
        directive_ids=("all_caps_on",),
        max_render_chars=1,
    )

    assert isinstance(case.result, TextRenderFailure)
    assert case.result.code == "overflow"
    assert case.transition.effective_for_text.caps == "upper"


def test_state_only_forms_are_distinct_and_never_manufacture_text() -> None:
    base = render_case("hello")
    interpreter = DirectiveStateInterpreter(
        load_default_directive_catalog()
    )
    directive_only = interpreter.prepare(
        before=DirectiveState(),
        directives=(
            DirectiveStep(
                0,
                TokenSpan(0, 2),
                "no_space",
                "spacing",
                "one_shot",
            ),
        ),
        form="directive_only",
        has_payload=False,
        identity=base.identity,
        configuration_generation=GENERATION,
    )
    persistent_failure = interpreter.prepare(
        before=DirectiveState(),
        directives=(
            DirectiveStep(
                0,
                TokenSpan(0, 2),
                "all_caps_on",
                "capitalization",
                "persistent",
            ),
        ),
        form="persistent_payload_failure",
        has_payload=False,
        identity=base.identity,
        configuration_generation=GENERATION,
    )

    directive_result = prepare_state_only(directive_only)
    persistent_result = prepare_state_only(persistent_failure)
    payload_result = prepare_state_only(base.transition)
    object.__setattr__(directive_only, "state_only_successor", None)
    missing_successor = prepare_state_only(directive_only)

    assert isinstance(directive_result, DirectiveOnlyStateProposal)
    assert directive_result.successor_state.suppress_next_boundary
    assert isinstance(
        persistent_result,
        PersistentFailureStateProposal,
    )
    assert (
        persistent_result.outer_failure_reason
        == "quality_payload_required"
    )
    assert not persistent_result.successor_state.suppress_next_boundary
    assert isinstance(payload_result, StateOnlyPreparationFailure)
    assert payload_result.code == "invalid_form"
    assert isinstance(missing_successor, StateOnlyPreparationFailure)
    assert missing_successor.code == "missing_state_only_successor"


def test_renderer_basis_mismatch_is_tagged_and_has_no_successor() -> None:
    case = render_case("hello")
    mismatched = replace(
        case.policy,
        final_target_evidence_id="target:other",
    )
    result = TextRenderer().render(
        TextRenderRequest(
            identity=case.identity,
            plan=case.plan,
            directive_transition=case.transition,
            insertion_policy=mismatched,
            guidelines=case.guidelines,
            insertion_context=case.insertion_context,
            configuration_generation=GENERATION,
        )
    )

    assert isinstance(result, TextRenderFailure)
    assert result.code == "target_basis_mismatch"
    assert not hasattr(result, "successor_state_after_success")
