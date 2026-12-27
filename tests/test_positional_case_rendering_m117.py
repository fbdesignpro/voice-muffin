# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace
from typing import cast

import pytest

from tests.m18_helpers import GENERATION, M18Case, render_case
from tests.test_command_session_m15 import StubQualityManager
from tests.test_command_session_m19 import DeterministicLiveBackend, _one
from tests.test_command_session_m19 import _run as _run_session
from tests.test_mixed_programs import config, navigation_specs
from voice_muffin.audio.spans import SampleSpan
from voice_muffin.context.model import SurroundingTextContext
from voice_muffin.context.state_store import StateStore
from voice_muffin.devtools.run_commands import _format_event
from voice_muffin.recognition.model import (
    RecognitionPositionalCaseCandidate,
    RecognitionTextTrace,
)
from voice_muffin.recognition.quality import QualityRecognitionOutcome
from voice_muffin.runtime.dictation_context import exact_boundary_context
from voice_muffin.runtime.events import (
    EffectiveInsertionContextResolved,
    MixedTextConsumed,
    QualityRecognitionResolved,
)
from voice_muffin.runtime.live_mixed_text import LiveMixedTextConsumer
from voice_muffin.runtime.session import CommandSession
from voice_muffin.transcription.model import (
    CapitalizationOutcome,
    EffectiveTranscriptionGuidelines,
    TextInsertionProposal,
    TextRenderRequest,
)
from voice_muffin.transcription.renderer import TextRenderer


def _candidate(
    before: str = "What's",
    continuation: str = "what's",
) -> RecognitionPositionalCaseCandidate:
    return RecognitionPositionalCaseCandidate(0, before, continuation)


def _rerender(
    case: M18Case,
    *,
    guidelines: EffectiveTranscriptionGuidelines | None = None,
) -> TextInsertionProposal:
    result = TextRenderer().render(
        TextRenderRequest(
            identity=case.identity,
            plan=case.plan,
            directive_transition=case.transition,
            insertion_policy=case.policy,
            guidelines=guidelines or case.guidelines,
            insertion_context=case.insertion_context,
            configuration_generation=GENERATION,
        )
    )
    assert isinstance(result, TextInsertionProposal)
    return result


def test_quality_candidate_survives_payload_selection_and_compilation() -> None:
    quality = render_case(
        "What's next",
        positional_case_candidate=_candidate(),
        left_text="ordinary text",
        left_edge="contiguous",
    )
    fallback = render_case("what's next")

    assert quality.payload.source == "quality"
    assert quality.payload.quality_outcome is not None
    assert (
        quality.payload.quality_outcome.provider_text_trace
        is not None
    )
    assert quality.plan.positional_case_candidate == _candidate()
    assert fallback.payload.source == "general_fallback"
    assert fallback.plan.positional_case_candidate is None


def test_whisper_candidate_flows_through_live_smart_insertion_and_diagnostics() -> None:
    candidate = _candidate()
    trace = RecognitionTextTrace(
        raw_text=" What's next",
        canonical_text="What's next",
        published_text="What's next",
        positional_case_candidate=candidate,
    )
    quality = StubQualityManager(
        QualityRecognitionOutcome(
            utterance_id="positional-live",
            quality_session_id="positional-live:quality",
            provider_id="whisper",
            model_id="base.en",
            purpose="whole_utterance",
            status="success",
            canonical_audio_span=SampleSpan(0, 160),
            text="What's next",
            use="fast_plain_payload",
            started_monotonic=1.0,
            completed_monotonic=1.1,
            decode_duration_ms=1.0,
            decode_duration_known=True,
            provider_text_trace=trace,
        )
    )
    backend = DeterministicLiveBackend()
    backend.platform_context = replace(
        backend.platform_context,
        surrounding_text=SurroundingTextContext(
            before="Once all that works",
            before_edge="contiguous",
            after_edge="document_edge",
        ),
    )
    app_config = replace(
        config(),
        debug=replace(
            config().debug,
            allow_sensitive_transcript_text=True,
        ),
    )
    session = CommandSession(
        app_config,
        navigation_specs(),
        backend,
        mixed_text_consumer=LiveMixedTextConsumer(
            app_config,
            backend.info(),
        ),
        quality_manager=cast(object, quality),
        state_store=StateStore(),
    )

    outcome, events = _run_session(
        session,
        "positional-live",
        "what's next",
        diagnostic=True,
    )

    assert getattr(outcome, "status", None) == "success"
    assert [op.text for op in backend.ops if hasattr(op, "text")] == [
        " what's next"
    ]
    quality_event = _one(events, QualityRecognitionResolved)
    context_event = _one(events, EffectiveInsertionContextResolved)
    mixed_event = _one(events, MixedTextConsumed)
    assert (
        "positional_case_candidate(token=0,before='What\\'s',"
        "continuation='what\\'s')"
    ) in _format_event(quality_event)
    context_line = _format_event(context_event)
    assert "left='Once all that works'" in context_line
    assert "left_edge=contiguous" in context_line
    assert (
        "lowercase_positional_initial:smart-insertion"
        in mixed_event.text_transform_ids
    )
    raw_event = _format_event(mixed_event)
    assert mixed_event.capitalization_outcomes == (
        CapitalizationOutcome(
            "positional_initial_lower",
            "changed",
            "continuation",
            origin_id="smart-insertion",
        ),
    )
    assert (
        "lowercase_positional_initial:smart-insertion"
        in raw_event
    )
    assert "'operation': 'positional_initial_lower'" in raw_event
    assert "'disposition': 'changed'" in raw_event
    assert "'reason': 'continuation'" in raw_event


@pytest.mark.parametrize(
    ("left_text", "left_edge", "expected"),
    (
        ("Once all that works", "contiguous", " what's next"),
        ("Once all that works,", "contiguous", " what's next"),
        ("Once all that works;", "contiguous", " what's next"),
        ("unavailable", "unknown", "what's next"),
        ("captured gap", "gapped", "what's next"),
    ),
)
def test_smart_continuation_lowercases_arbitrary_initial_candidates(
    left_text: str,
    left_edge: str,
    expected: str,
) -> None:
    case = render_case(
        "What's next",
        positional_case_candidate=_candidate(),
        left_text=left_text,
        left_edge=left_edge,  # type: ignore[arg-type]
        right_edge="document_edge",
    )

    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == expected
    transform = next(
        transform
        for transform in case.result.applied_transforms
        if transform.transform == "lowercase_positional_initial"
    )
    assert transform.origin_id == "smart-insertion"
    assert (transform.input_text, transform.output_text) == (
        "What's",
        "what's",
    )
    assert any(
        change.kind == "positional_case_reconciliation"
        and change.rule_id == "capitalization.smart_continuation"
        and change.source_id == "smart-insertion"
        for change in case.result.implicit_changes
    )


@pytest.mark.parametrize(
    ("left_text", "left_edge", "expected"),
    (
        ("", "document_edge", "What's next"),
        ("Once all that works.", "contiguous", " What's next"),
        ("Once all that works.\n\uFEFF\n", "contiguous", "What's next"),
        ("Really!", "contiguous", " What's next"),
        ("Really?", "contiguous", " What's next"),
        ("Done…", "contiguous", " What's next"),
        ("•", "contiguous", " What's next"),
    ),
)
def test_proven_sentence_start_preserves_candidate_and_forward_capitalizes(
    left_text: str,
    left_edge: str,
    expected: str,
) -> None:
    case = render_case(
        "What's next",
        positional_case_candidate=_candidate(),
        left_text=left_text,
        left_edge=left_edge,  # type: ignore[arg-type]
        right_edge="document_edge",
    )

    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == expected
    assert not any(
        transform.transform == "lowercase_positional_initial"
        for transform in case.result.applied_transforms
    )
    assert any(
        transform.transform == "capitalize_initial"
        for transform in case.result.applied_transforms
    )


def test_nearest_non_whitespace_drives_case_without_changing_existing_spacing() -> None:
    case = render_case(
        "What's next",
        positional_case_candidate=_candidate(),
        left_text="Once all that works.  ",
        left_edge="contiguous",
        right_edge="document_edge",
    )

    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == "What's next"
    assert case.result.boundary_decisions[0].status == "no_change"
    assert not any(
        transform.transform == "lowercase_positional_initial"
        for transform in case.result.applied_transforms
    )
    assert any(
        transform.transform == "capitalize_initial"
        for transform in case.result.applied_transforms
    )


@pytest.mark.parametrize(
    ("left_text", "left_edge", "property_name"),
    (
        ("", "document_edge", "sentence_initial_caps"),
        ("Done.  ", "contiguous", "after_terminal_punctuation"),
        ("Done.\n\uFEFF\n", "contiguous", "after_terminal_punctuation"),
    ),
)
def test_disabled_capitalization_guideline_resolves_candidate_as_continuation(
    left_text: str,
    left_edge: str,
    property_name: str,
) -> None:
    case = render_case(
        "What's next",
        positional_case_candidate=_candidate(),
        left_text=left_text,
        left_edge=left_edge,  # type: ignore[arg-type]
        right_edge="document_edge",
    )
    capitalization = replace(
        case.guidelines.values.capitalization,
        **{property_name: False},
    )
    guidelines = replace(
        case.guidelines,
        values=replace(
            case.guidelines.values,
            capitalization=capitalization,
        ),
    )

    rendered = _rerender(case, guidelines=guidelines)

    assert rendered.rendered_text == "what's next"
    assert any(
        transform.transform == "lowercase_positional_initial"
        for transform in rendered.applied_transforms
    )


def test_exact_insertion_preserves_whisper_case() -> None:
    case = render_case(
        "What's next",
        app="code", insertion_policy_default="exact",
        document_language="python",
        positional_case_candidate=_candidate(),
        left_text="ordinary_text",
        left_edge="contiguous",
        right_edge="unknown",
    )

    assert case.policy.name == "exact"
    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == "What's next"
    assert not any(
        transform.transform == "lowercase_positional_initial"
        for transform in case.result.applied_transforms
    )


def test_missing_context_keeps_whisper_normalization_to_vosk_style() -> None:
    case = render_case(
        "Quick test",
        positional_case_candidate=_candidate("Quick", "quick"),
    )
    case = replace(case, insertion_context=exact_boundary_context(case.insertion_context))
    result = _rerender(case)

    assert case.insertion_context.left_context_source == "unavailable"
    assert case.insertion_context.right_context_source == "unavailable"
    assert case.policy.name == "smart"
    assert case.plan.intrinsic_text == "Quick test"
    assert result.rendered_text == "quick test"
    assert [transform.transform for transform in result.applied_transforms] == [
        "lowercase_positional_initial"
    ]
    assert all(decision.characters == "" for decision in result.boundary_decisions)


@pytest.mark.parametrize(
    ("directive_id", "expected", "expected_directive_transform"),
    (
        ("all_caps_on", " WHAT'S NEXT", "upper"),
        ("no_caps_on", " what's next", "lower"),
        ("all_caps_next", " WHAT'S next", "capitalize_token"),
        ("no_caps_next", " what's next", "capitalize_token"),
    ),
)
def test_explicit_casing_directives_take_precedence(
    directive_id: str,
    expected: str,
    expected_directive_transform: str,
) -> None:
    case = render_case(
        "What's next",
        positional_case_candidate=_candidate(),
        directive_ids=(directive_id,),
        left_text="ordinary text",
        left_edge="contiguous",
        right_edge="document_edge",
    )

    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == expected
    assert any(
        transform.transform == expected_directive_transform
        and transform.origin_id == directive_id
        for transform in case.result.applied_transforms
    )
    if directive_id.endswith("_on"):
        assert not any(
            transform.transform == "lowercase_positional_initial"
            for transform in case.result.applied_transforms
        )


def test_text_plan_rejects_nonquality_and_mismatched_candidate_evidence() -> None:
    fallback = render_case("What's next")

    with pytest.raises(ValueError, match="only a quality"):
        replace(
            fallback.plan,
            positional_case_candidate=_candidate(),
        )
    with pytest.raises(ValueError, match="first payload token"):
        replace(
            fallback.plan,
            payload_source="quality",
            positional_case_candidate=_candidate("Worker", "worker"),
        )
