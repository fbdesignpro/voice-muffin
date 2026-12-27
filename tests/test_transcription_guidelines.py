# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from typing import Any

import pytest

from tests.test_insertion_policy import endpoint_final
from voice_muffin.commands.model import ProgramExecutionIdentity, TokenSpan
from voice_muffin.context.directive_state import DirectiveState
from voice_muffin.context.execution_observation import (
    ExecutionObservation,
    ObservationFieldRequest,
    ObservationRequirements,
    observation_field_evidence,
)
from voice_muffin.context.model import (
    DocumentContext,
    ElementRef,
    FocusContext,
    SelectionContext,
    SurroundingTextContext,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.directives.catalog import load_default_directive_catalog
from voice_muffin.directives.interpreter import (
    DirectiveStateInterpreter,
    DirectiveTransitionProposal,
)
from voice_muffin.directives.model import DirectiveStep
from voice_muffin.insertion.context_view import (
    ObservedFinalContext,
    build_final_context,
)
from voice_muffin.platform.base import (
    CaptureGroup,
    PlatformContextSnapshot,
)
from voice_muffin.transcription.guidelines import (
    TranscriptionGuidelineResolver,
    guideline_configuration_from_data,
    load_default_transcription_guidelines,
)
from voice_muffin.transcription.model import (
    GUIDELINE_PROPERTY_PATHS,
    CapitalizationOverlay,
    ExplicitOperationOverlay,
    TranscriptionGuidelineOverlay,
)

GENERATION = "m17-generation"


def test_shipped_baseline_supplies_every_property_with_provenance() -> None:
    final = endpoint_final(app="notepad")
    transition = plain_transition(final.identity)
    effective = TranscriptionGuidelineResolver(
        load_default_transcription_guidelines()
    ).resolve(
        final,
        transition,
        configuration_generation=GENERATION,
    )

    assert effective.values.locale == "en-US"
    assert effective.values.capitalization.sentence_initial_caps
    assert effective.values.spacing.smart_word_boundary == " "
    assert effective.values.numbers.cardinal.style == "mixed"
    assert effective.values.punctuation.spoken_punctuation_enabled
    assert effective.applied_overlays == (
        "en-us-baseline",
        "user-defaults",
        "profile-default",
    )
    assert {
        source.property_path for source in effective.property_sources
    } == GUIDELINE_PROPERTY_PATHS


def test_seven_layers_apply_in_order_and_false_is_not_omission() -> None:
    configuration = guideline_configuration_from_data(layered_data())
    final = observed_final()
    transition = directive_transition(final.identity)
    before = transition.effective_for_text
    explicit = ExplicitOperationOverlay(
        "operation-literal",
        values=TranscriptionGuidelineOverlay(
            capitalization=CapitalizationOverlay(
                sentence_initial_caps=False
            )
        ),
        literal=True,
    )

    effective = TranscriptionGuidelineResolver(configuration).resolve(
        final,
        transition,
        configuration_generation=GENERATION,
        explicit_operation=explicit,
    )

    assert effective.applied_overlays == (
        "layered-baseline",
        "user-layer",
        "profile-layer",
        "endpoint-locale-layer",
        "observed-app-layer",
        "directive-state",
        "operation-literal",
    )
    assert not effective.values.capitalization.sentence_initial_caps
    assert not effective.values.numbers.automatic
    assert effective.values.numbers.cardinal.mixed_minimum == 20
    assert not effective.values.numbers.grouping.enabled
    assert effective.values.numbers.year.style == "spoken"
    source = {
        value.property_path: value.overlay_id
        for value in effective.property_sources
    }
    assert (
        source["capitalization.sentence_initial_caps"]
        == "operation-literal"
    )
    assert (
        source["capitalization.after_terminal_punctuation"]
        == "layered-baseline"
    )
    assert source["numbers.automatic"] == "user-layer"
    assert source["numbers.cardinal.mixed_minimum"] == "profile-layer"
    assert source["numbers.grouping.enabled"] == "endpoint-locale-layer"
    assert source["numbers.year.style"] == "observed-app-layer"
    assert effective.directive_overlay.caps == "upper"
    assert effective.directive_overlay.suppress_next_boundary
    assert effective.explicit_operation_id == "operation-literal"
    assert transition.effective_for_text == before


def test_observation_layer_does_not_reuse_stale_endpoint_app() -> None:
    data = layered_data()
    context_overlays = data["context_overlays"]
    assert isinstance(context_overlays, dict)
    observed = context_overlays["execution_observation"]
    assert isinstance(observed, list)
    observed[0]["when"] = {"app": "endpoint-app"}
    configuration = guideline_configuration_from_data(data)

    effective = TranscriptionGuidelineResolver(configuration).resolve(
        (
            final := observed_final(
                endpoint_app="endpoint-app",
                observed_app="other-app",
            )
        ),
        plain_transition(final.identity),
        configuration_generation=GENERATION,
    )

    assert "observed-app-layer" not in effective.applied_overlays
    assert "endpoint-locale-layer" in effective.applied_overlays


def test_same_layer_later_matching_overlay_wins_only_supplied_property() -> None:
    data = layered_data()
    context_overlays = data["context_overlays"]
    assert isinstance(context_overlays, dict)
    endpoint = context_overlays["endpoint"]
    assert isinstance(endpoint, list)
    endpoint.extend(
        [
            {
                "id": "first-spacing",
                "when": {"locale": "en-US"},
                "values": {"spacing": {"smart_word_boundary": "-"}},
            },
            {
                "id": "second-spacing",
                "when": {"locale": "en-US"},
                "values": {"spacing": {"smart_word_boundary": ""}},
            },
        ]
    )
    final = endpoint_final(app="notepad")
    effective = TranscriptionGuidelineResolver(
        guideline_configuration_from_data(data)
    ).resolve(
        final,
        plain_transition(final.identity),
        configuration_generation=GENERATION,
    )

    assert effective.values.spacing.smart_word_boundary == ""
    sources = {
        source.property_path: source.overlay_id
        for source in effective.property_sources
    }
    assert sources["spacing.smart_word_boundary"] == "second-spacing"
    assert (
        sources["capitalization.after_terminal_punctuation"]
        == "layered-baseline"
    )


def test_transition_and_configuration_basis_must_match_exactly() -> None:
    resolver = TranscriptionGuidelineResolver(
        load_default_transcription_guidelines()
    )
    final = endpoint_final(app="notepad")
    transition = plain_transition(final.identity)

    with pytest.raises(ValueError, match="generation"):
        resolver.resolve(
            final,
            transition,
            configuration_generation="other-generation",
        )
    other_identity = replace(final.identity)
    other_final = replace(
        final,
        identity=other_identity,
        target=replace(final.target, identity=other_identity),
    )
    with pytest.raises(ValueError, match="identity object"):
        resolver.resolve(
            other_final,
            transition,
            configuration_generation=GENERATION,
        )


def test_explicit_operation_content_is_bound_into_resolution_identity() -> None:
    final = endpoint_final(app="notepad")
    transition = plain_transition(final.identity)
    resolver = TranscriptionGuidelineResolver(
        load_default_transcription_guidelines()
    )

    enabled = resolver.resolve(
        final,
        transition,
        configuration_generation=GENERATION,
        explicit_operation=ExplicitOperationOverlay(
            "operation-test",
            values=TranscriptionGuidelineOverlay(
                capitalization=CapitalizationOverlay(
                    sentence_initial_caps=True
                )
            ),
        ),
    )
    disabled = resolver.resolve(
        final,
        transition,
        configuration_generation=GENERATION,
        explicit_operation=ExplicitOperationOverlay(
            "operation-test",
            values=TranscriptionGuidelineOverlay(
                capitalization=CapitalizationOverlay(
                    sentence_initial_caps=False
                )
            ),
        ),
    )

    assert enabled.resolution_id != disabled.resolution_id
    assert (
        enabled.values.capitalization.sentence_initial_caps
        is not disabled.values.capitalization.sentence_initial_caps
    )


def test_guideline_models_are_frozen_and_unknown_properties_fail_load() -> None:
    configuration = load_default_transcription_guidelines()
    with pytest.raises(FrozenInstanceError):
        configuration.baseline.locale = "fr-CA"  # type: ignore[misc]

    data = layered_data()
    baseline = data["baseline"]
    assert isinstance(baseline, dict)
    baseline["dates"] = {"style": "iso"}
    with pytest.raises(ValueError, match="unknown keys"):
        guideline_configuration_from_data(data)


def plain_transition(
    identity: ProgramExecutionIdentity,
) -> DirectiveTransitionProposal:
    return DirectiveStateInterpreter(
        load_default_directive_catalog()
    ).prepare(
        before=DirectiveState(),
        directives=(),
        form="plain_payload",
        has_payload=True,
        identity=identity,
        configuration_generation=GENERATION,
    )


def directive_transition(
    identity: ProgramExecutionIdentity,
) -> DirectiveTransitionProposal:
    return DirectiveStateInterpreter(
        load_default_directive_catalog()
    ).prepare(
        before=DirectiveState(),
        directives=(
            DirectiveStep(
                0,
                TokenSpan(0, 2),
                "all_caps_on",
                "capitalization",
                "persistent",
            ),
            DirectiveStep(
                1,
                TokenSpan(2, 4),
                "no_space",
                "spacing",
                "one_shot",
            ),
        ),
        form="directive_payload",
        has_payload=True,
        identity=identity,
        configuration_generation=GENERATION,
    )


def observed_final(
    *,
    endpoint_app: str = "notepad",
    observed_app: str = "code",
) -> ObservedFinalContext:
    endpoint = endpoint_final(app=endpoint_app)
    identity = endpoint.identity
    window = WindowRef("test", f"observed-{observed_app}")
    platform = PlatformContextSnapshot(
        windows=WindowCatalog(
            active_window=window,
            windows=(
                WindowInfo(
                    window,
                    app_name=observed_app,
                    is_active=True,
                    is_visible=True,
                ),
            ),
        ),
        focus=FocusContext(
            element_ref=ElementRef("test", "observed-focus"),
            role="edit",
            is_password=False,
            is_editable=True,
            owner_window=window,
        ),
        selection=SelectionContext(is_collapsed=True),
        document=DocumentContext(
            uri="file:///private",
            language_id="markdown",
        ),
        surrounding_text=SurroundingTextContext(
            before_edge="contiguous",
            after_edge="contiguous",
        ),
        capabilities=endpoint.endpoint_context.capabilities,
        obtained_groups=frozenset(CaptureGroup),
        foreground_consistent=True,
    )
    request = ObservationFieldRequest(
        required_fields=frozenset(
            {
                "windows.active_window",
                "focus.owner_window",
                "focus.is_password",
                "focus.is_editable",
            }
        ),
        advisory_fields=frozenset(
            {
                "windows.active_app",
                "document.language",
                "document.uri_present",
                "focus.element_ref",
                "focus.role",
                "selection.state",
                "surrounding_text.content",
                "surrounding_text.left_edge",
                "surrounding_text.right_edge",
            }
        ),
    )
    requirements = ObservationRequirements(
        required_fields=request.required_fields,
        advisory_fields=request.advisory_fields,
        required_groups=frozenset(
            {CaptureGroup.WINDOWS, CaptureGroup.FOCUS}
        ),
        advisory_only_groups=frozenset(
            {CaptureGroup.SELECTION, CaptureGroup.TEXT}
        ),
    )
    evidence = observation_field_evidence(
        platform,
        requirements,
        source="execution_observation",
    )
    observation = ExecutionObservation(
        utterance_id=identity.utterance_id,
        program_id=identity.program_id,
        parent_context_id=identity.endpoint_context_id,
        observed_after_step_index=0,
        environment_generation=identity.endpoint_generation,
        directive_epoch=0,
        captured_monotonic=1.0,
        platform=platform,
        requested_fields=requirements.fields,
        requirements=requirements,
        field_evidence=evidence,
        obtained_fields=frozenset(
            value.field
            for value in evidence
            if value.status == "available"
        ),
    )
    final = build_final_context(
        identity,
        endpoint.endpoint_context,
        endpoint.endpoint_capture,
        had_preceding_effects=True,
        observation=observation,
    )
    assert isinstance(final, ObservedFinalContext)
    return final


def layered_data() -> dict[str, Any]:
    return {
        "schema_version": 2,
        "locale": "en-US",
        "fallback_locale": "en-US",
        "baseline": {
            "id": "layered-baseline",
            "capitalization": {
                "sentence_initial_caps": True,
                "after_terminal_punctuation": True,
            },
            "spacing": {"smart_word_boundary": " "},
            "numbers": _number_settings(),
            "punctuation": {"spoken_punctuation_enabled": True},
        },
        "user_defaults": {
            "id": "user-layer",
            "values": {
                "capitalization": {"sentence_initial_caps": False},
                "numbers": {"automatic": False},
            },
        },
        "profiles": [
            {
                "profile_id": "default",
                "id": "profile-layer",
                "values": {
                    "capitalization": {"sentence_initial_caps": True},
                    "numbers": {
                        "cardinal": {"mixed_minimum": 20}
                    },
                },
            }
        ],
        "context_overlays": {
            "endpoint": [
                {
                    "id": "endpoint-locale-layer",
                    "when": {"locale": "en-US"},
                    "values": {
                        "capitalization": {
                            "sentence_initial_caps": False
                        },
                        "numbers": {"grouping": {"enabled": False}},
                    },
                }
            ],
            "execution_observation": [
                {
                    "id": "observed-app-layer",
                    "when": {"app": "code"},
                    "values": {
                        "capitalization": {
                            "sentence_initial_caps": True
                        },
                        "numbers": {"year": {"style": "spoken"}},
                    },
                }
            ],
        },
    }


def _number_settings() -> dict[str, Any]:
    return {
        "automatic": True,
        "cardinal": {
            "style": "mixed",
            "mixed_minimum": 10,
            "maximum_scale": "million",
        },
        "decimal": {
            "style": "digits",
            "separator": ".",
            "maximum_fraction_digits": 12,
        },
        "grouping": {
            "enabled": True,
            "separator": ",",
            "sizes": [3],
            "minimum_integer_digits": 4,
        },
        "year": {
            "style": "digits",
            "minimum": 1900,
            "maximum": 2100,
            "grouping": False,
        },
    }
