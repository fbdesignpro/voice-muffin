# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import inspect
from dataclasses import FrozenInstanceError, replace
from typing import Any, cast

import pytest

from tests.m18_helpers import GENERATION, render_case
from voice_muffin.context.directive_state import DirectiveState
from voice_muffin.transcription.compiler import TextPlanCompiler
from voice_muffin.transcription.guidelines import (
    TranscriptionGuidelineResolver,
    load_default_transcription_guidelines,
)
from voice_muffin.transcription.model import (
    TextCompileFailure,
    TextPart,
    TextPlan,
)
from voice_muffin.transcription.renderer import TextRenderer


def test_compiler_partitions_without_changing_canonical_selected_text() -> None:
    case = render_case("caps on, version 12")

    assert case.plan.intrinsic_text == "caps on, version 12"
    assert tuple(part.role for part in case.plan.intrinsic_parts) == (
        "content",
        "literal",
        "content",
        "punctuation",
        "literal",
        "content",
        "literal",
        "number",
    )
    assert all(
        part.provenance is not None
        and part.provenance.kind == "payload"
        for part in case.plan.intrinsic_parts
    )
    assert case.plan.declared_payload_owner == "plain"
    assert case.plan.payload_source == "general_fallback"
    assert case.payload.text == "caps on, version 12"


def test_plain_and_directive_payloads_share_compiler_but_retain_owner() -> None:
    plain = render_case("hello")
    directive = render_case("hello", directive_ids=("all_caps_on",))

    assert plain.plan.declared_payload_owner == "plain"
    assert directive.plan.declared_payload_owner == "directive_prefix"
    assert plain.plan.intrinsic_text == directive.plan.intrinsic_text
    assert tuple(part.role for part in plain.plan.intrinsic_parts) == tuple(
        part.role for part in directive.plan.intrinsic_parts
    )


def test_compiler_returns_tagged_basis_failures_without_partial_plan() -> None:
    case = render_case("hello")
    other_identity = replace(case.identity)
    mismatched_guidelines = replace(
        case.guidelines,
        identity=other_identity,
    )

    identity_failure = TextPlanCompiler().compile(
        payload=case.payload,
        directive_transition=case.transition,
        guidelines=mismatched_guidelines,
        configuration_generation=GENERATION,
    )
    generation_failure = TextPlanCompiler().compile(
        payload=case.payload,
        directive_transition=case.transition,
        guidelines=case.guidelines,
        configuration_generation="other-generation",
    )

    assert isinstance(identity_failure, TextCompileFailure)
    assert identity_failure.code == "identity_mismatch"
    assert isinstance(generation_failure, TextCompileFailure)
    assert generation_failure.code == "configuration_mismatch"
    assert not hasattr(identity_failure, "parts")


def test_compiler_rejects_corrupted_quality_provenance_and_overflow() -> None:
    case = render_case("hello")
    object.__setattr__(
        case.payload.declared_payload,
        "text_policy",
        "quality_required",
    )
    invalid = TextPlanCompiler().compile(
        payload=case.payload,
        directive_transition=case.transition,
        guidelines=case.guidelines,
        configuration_generation=GENERATION,
    )
    overflow_case = render_case("four", max_render_chars=4)
    overflow = TextPlanCompiler(3).compile(
        payload=overflow_case.payload,
        directive_transition=overflow_case.transition,
        guidelines=overflow_case.guidelines,
        configuration_generation=GENERATION,
    )

    assert isinstance(invalid, TextCompileFailure)
    assert invalid.code == "invalid_payload"
    assert invalid.details_code == "quality_required_source_mismatch"
    assert isinstance(overflow, TextCompileFailure)
    assert overflow.code == "overflow"


def test_text_models_are_frozen_and_fail_closed_on_unknown_structure() -> None:
    case = render_case("hello")
    with pytest.raises(FrozenInstanceError):
        case.plan.parts = ()  # type: ignore[misc]
    with pytest.raises(ValueError, match="unsupported text part role"):
        TextPart("hello", cast(Any, "identifier"))
    with pytest.raises(TypeError, match="immutable TextPart tuple"):
        TextPlan(
            identity=case.identity,
            parts=cast(Any, [TextPart("hello", "content")]),
            payload_source="general_fallback",
            declared_payload_owner="plain",
            payload_text_policy="general_fallback_allowed",
            directive_transition_id=case.transition.transition_id,
            directive_state_fingerprint=(
                case.transition.effective_state_fingerprint
            ),
            guideline_resolution_id=case.guidelines.resolution_id,
            configuration_generation=GENERATION,
        )


def test_compiler_and_renderer_expose_no_second_directive_state_argument() -> None:
    assert "directive_state" not in inspect.signature(
        TextPlanCompiler.compile
    ).parameters
    assert "directive_state" not in inspect.signature(
        TextRenderer.render
    ).parameters


def test_divergent_endpoint_and_zero_step_transition_reject_before_compile() -> None:
    case = render_case("hello")
    divergent_final = replace(
        case.final_context,
        endpoint_context=replace(
            case.final_context.endpoint_context,
            voice_muffin=replace(
                case.final_context.endpoint_context.voice_muffin,
                directive_state=DirectiveState(word_join="join"),
            ),
        ),
    )

    with pytest.raises(ValueError, match="before-state differs"):
        TranscriptionGuidelineResolver(
            load_default_transcription_guidelines()
        ).resolve(
            divergent_final,
            case.transition,
            configuration_generation=GENERATION,
        )
