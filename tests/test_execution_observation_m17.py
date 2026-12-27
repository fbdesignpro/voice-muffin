# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace

import pytest

from tests.m136_helpers import no_app_rules, shipped_app_rules
from voice_muffin.context.app_rules import (
    DOCS_DEGRADED_HINT_ID,
    GRIDCELL_FRESH_ENTRY_HINT_ID,
    GRIDCELL_KEYBOARD_EDITABLE_HINT_ID,
)
from voice_muffin.context.capture_service import CaptureService
from voice_muffin.context.execution_observation import (
    OBSERVATION_FIELD_GROUPS,
    OBSERVATION_FIELDS,
    ExecutionObservationService,
    ObservationFieldRequest,
    ObservationRequirementsError,
    normalize_observation_fields,
)
from voice_muffin.context.generation import EnvironmentGenerationCounter
from voice_muffin.context.model import (
    CapabilityReport,
    ContextQuality,
    DocumentContext,
    ElementRef,
    FocusContext,
    PlatformContext,
    SelectionContext,
    SurroundingTextContext,
    SyntaxContext,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.context.state_store import StateStore
from voice_muffin.platform.base import (
    CaptureGroup,
    PlatformContextSnapshot,
)
from voice_muffin.platform.dryrun import DryRunBackend


def test_exact_leaf_capture_reconciles_required_and_advisory_evidence() -> None:
    service = observation_service(rich_backend())
    requirements = service.prepare(full_request())

    result = capture(service, requirements)

    assert result.status == "captured"
    assert result.succeeded
    assert result.observation is not None
    assert result.obtained_fields == (
        full_request().required_fields | full_request().advisory_fields
    )
    assert result.unavailable_required_fields == frozenset()
    assert result.unavailable_advisory_fields == frozenset()
    assert requirements.required_groups == frozenset(
        {CaptureGroup.WINDOWS, CaptureGroup.FOCUS}
    )
    assert requirements.advisory_only_groups == frozenset(
        {CaptureGroup.SELECTION, CaptureGroup.TEXT}
    )
    assert all(
        evidence.source == "execution_observation"
        for evidence in result.field_evidence
    )


def test_advisory_degradation_succeeds_with_exact_provenance() -> None:
    backend = rich_backend()
    backend.platform_context = replace(
        backend.platform_context,
        quality=ContextQuality(
            unavailable_fields=("document.language",)
        ),
    )
    service = observation_service(backend)
    requirements = service.prepare(full_request())

    result = capture(service, requirements)

    assert result.status == "captured_degraded"
    assert result.succeeded
    assert result.observation is not None
    assert result.unavailable_required_fields == frozenset()
    assert result.unavailable_advisory_fields == frozenset(
        {"document.language"}
    )
    evidence = {
        value.field: value.status for value in result.field_evidence
    }
    assert evidence["document.language"] == "unavailable"
    assert "document.language" not in result.obtained_fields


def test_directional_range_failures_degrade_matching_edge_evidence() -> None:
    backend = rich_backend()
    backend.platform_context = replace(
        backend.platform_context,
        quality=ContextQuality(
            unavailable_fields=(
                "surrounding_text.before",
                "surrounding_text.after",
            )
        ),
    )
    service = observation_service(backend)
    requirements = service.prepare(full_request())

    result = capture(service, requirements)

    evidence = {
        value.field: value.status for value in result.field_evidence
    }
    assert result.status == "captured_degraded"
    assert evidence["surrounding_text.content"] == "available"
    assert evidence["surrounding_text.left_edge"] == "unavailable"
    assert evidence["surrounding_text.right_edge"] == "unavailable"


def test_bounded_side_truncation_does_not_degrade_adjacent_edge() -> None:
    backend = rich_backend()
    backend.platform_context = replace(
        backend.platform_context,
        quality=ContextQuality(
            approximate_fields=("surrounding_text.before",)
        ),
    )
    service = observation_service(backend)
    requirements = service.prepare(full_request())

    result = capture(service, requirements)

    evidence = {
        value.field: value.status for value in result.field_evidence
    }
    assert result.status == "captured"
    assert evidence["surrounding_text.left_edge"] == "available"


def test_missing_required_leaf_fails_even_when_capture_groups_succeed() -> None:
    backend = rich_backend()
    backend.platform_context = replace(
        backend.platform_context,
        focus=None,
    )
    service = observation_service(backend)
    requirements = service.prepare(full_request())

    result = capture(service, requirements)

    assert result.status == "capture_failed"
    assert result.observation is None
    assert {
        "focus.owner_window",
        "focus.is_editable",
    } <= result.unavailable_required_fields
    assert "focus.is_password" in result.unavailable_advisory_fields
    assert CaptureGroup.FOCUS in backend.platform_context.obtained_groups


def test_known_noneditable_target_has_stronger_typed_result() -> None:
    backend = rich_backend()
    backend.platform_context = replace(
        backend.platform_context,
        focus=FocusContext(
            owner_window=WindowRef("test", "window"),
            is_password=False,
            is_editable=False,
        ),
        quality=ContextQuality(unavailable_fields=()),
    )
    service = observation_service(backend)
    requirements = service.prepare(full_request())

    result = capture(service, requirements)

    assert result.status == "captured_unsafe"
    assert not result.succeeded
    assert result.observation is not None
    assert result.details == "known_noneditable"


# Observe-only: password state is recorded as evidence but never marks the
# observation unsafe (see AGENTS.md core design decision).
def test_password_focus_is_observe_only_and_still_captures() -> None:
    backend = rich_backend()
    assert backend.platform_context.focus is not None
    backend.platform_context = replace(
        backend.platform_context,
        focus=replace(backend.platform_context.focus, is_password=True),
    )
    service = observation_service(backend)
    requirements = service.prepare(full_request())

    result = capture(service, requirements)

    assert result.status == "captured"
    assert result.succeeded
    assert result.observation is not None
    evidence = {
        value.field: value.status for value in result.field_evidence
    }
    assert evidence["focus.is_password"] == "available"


def test_indeterminate_password_degrades_advisory_evidence_only() -> None:
    backend = rich_backend()
    assert backend.platform_context.focus is not None
    backend.platform_context = replace(
        backend.platform_context,
        focus=replace(backend.platform_context.focus, is_password=None),
        quality=ContextQuality(unavailable_fields=("focus.is_password",)),
    )
    service = observation_service(backend)
    requirements = service.prepare(full_request())

    result = capture(service, requirements)

    assert result.status == "captured_degraded"
    assert result.succeeded
    assert result.observation is not None
    assert result.unavailable_required_fields == frozenset()
    assert "focus.is_password" in result.unavailable_advisory_fields


def test_unknown_editability_opt_in_is_the_only_required_leaf_exception() -> None:
    backend = rich_backend()
    assert backend.platform_context.focus is not None
    backend.platform_context = replace(
        backend.platform_context,
        focus=replace(
            backend.platform_context.focus,
            is_editable=None,
        ),
        quality=ContextQuality(
            unavailable_fields=("focus.is_editable",)
        ),
    )
    service = observation_service(backend)
    requirements = service.prepare(full_request())

    refused = capture(service, requirements)
    allowed = capture(
        service,
        requirements,
        allow_unknown_editability=True,
    )

    assert refused.status == "capture_failed"
    assert allowed.status == "captured_degraded"
    assert allowed.observation is not None
    assert allowed.unavailable_required_fields == frozenset(
        {"focus.is_editable"}
    )
    assert "focus.is_editable" not in allowed.obtained_fields


def test_sheets_gridcell_observation_uses_effective_editability_and_hint() -> None:
    backend = sheets_backend()
    raw_focus = backend.platform_context.focus
    assert raw_focus is not None
    service = observation_service(backend)
    requirements = service.prepare(full_request())

    result = capture(service, requirements)

    assert raw_focus.is_editable is False
    assert raw_focus.text_entry_mode is None
    assert backend.platform_context.focus is raw_focus
    assert result.status == "captured"
    assert result.observation is not None
    assert result.observation.platform.focus is not None
    assert result.observation.platform.focus.is_editable is True
    assert (
        result.observation.platform.focus.text_entry_mode
        == "replace_entire_target"
    )
    assert "focus.is_editable" in result.obtained_fields
    assert [hint.id for hint in result.hints] == [
        GRIDCELL_KEYBOARD_EDITABLE_HINT_ID,
        GRIDCELL_FRESH_ENTRY_HINT_ID,
    ]
    assert result.hints == result.observation.platform.quality.hints
    with pytest.raises(ValueError, match="result hints differ"):
        replace(result, hints=())


def test_empty_observation_rule_registry_keeps_sheets_known_noneditable() -> None:
    backend = sheets_backend()
    generation = EnvironmentGenerationCounter()
    service = ExecutionObservationService(
        CaptureService(backend, generation),
        generation,
        StateStore(),
        frozenset(CaptureGroup),
        capabilities=backend.platform_context.capabilities,
        app_rules=no_app_rules,
    )
    requirements = service.prepare(full_request())

    result = capture(service, requirements)

    assert result.status == "captured_unsafe"
    assert result.hints == ()
    assert result.observation is not None
    assert result.observation.platform.focus is not None
    assert result.observation.platform.focus.is_editable is False
    assert result.observation.platform.focus.text_entry_mode is None


def test_sheets_indeterminate_editability_is_not_overridden() -> None:
    backend = sheets_backend(editable=None)
    backend.platform_context = replace(
        backend.platform_context,
        quality=replace(
            backend.platform_context.quality,
            unavailable_fields=("focus.is_editable",),
        ),
    )
    service = observation_service(backend)
    requirements = service.prepare(full_request())

    result = capture(
        service,
        requirements,
        allow_unknown_editability=True,
    )

    assert result.status == "captured_degraded"
    assert result.hints == ()
    assert result.observation is not None
    assert result.observation.platform.focus is not None
    assert result.observation.platform.focus.is_editable is None
    assert "focus.is_editable" in result.unavailable_required_fields


def test_docs_adjudication_marks_required_observation_failure_with_hint() -> None:
    service = observation_service(docs_degraded_backend())
    requirements = service.prepare(
        ObservationFieldRequest(
            frozenset({"windows.active_window", "document.language"}),
            frozenset(),
        )
    )

    result = capture(service, requirements)

    assert result.status == "capture_failed"
    assert result.observation is None
    assert result.unavailable_required_fields == frozenset(
        {"document.language"}
    )
    assert [hint.id for hint in result.hints] == [DOCS_DEGRADED_HINT_ID]


def test_docs_adjudication_degrades_advisory_observation_with_hint() -> None:
    service = observation_service(docs_degraded_backend())
    requirements = service.prepare(
        ObservationFieldRequest(
            frozenset({"windows.active_window"}),
            frozenset(
                {"document.language", "surrounding_text.content"}
            ),
        )
    )

    result = capture(service, requirements)

    assert result.status == "captured_degraded"
    assert result.observation is not None
    assert result.unavailable_advisory_fields == frozenset(
        {"document.language", "surrounding_text.content"}
    )
    assert [hint.id for hint in result.hints] == [DOCS_DEGRADED_HINT_ID]
    assert result.hints == result.observation.platform.quality.hints


def test_docs_adjudication_applies_before_legacy_field_check() -> None:
    service = observation_service(docs_degraded_backend())
    requirements = service.prepare({"document"})

    result = capture(service, requirements)

    assert result.status == "capture_failed"
    assert result.observation is None
    assert "document" in result.details
    assert [hint.id for hint in result.hints] == [DOCS_DEGRADED_HINT_ID]


def test_unsupported_advisory_leaf_is_omitted_but_retained_as_evidence() -> None:
    backend = rich_backend()
    backend.platform_context = replace(
        backend.platform_context,
        capabilities=replace(
            backend.platform_context.capabilities,
            can_get_syntax_scope=False,
        ),
        syntax=None,
    )
    service = observation_service(backend)
    requirements = service.prepare(
        ObservationFieldRequest(
            required_fields=full_request().required_fields,
            advisory_fields=frozenset({"syntax.language"}),
        )
    )

    result = capture(service, requirements)

    assert requirements.unsupported_advisory_fields == frozenset(
        {"syntax.language"}
    )
    assert CaptureGroup.TEXT not in requirements.groups
    assert result.status == "captured_degraded"
    assert result.unavailable_advisory_fields == frozenset(
        {"syntax.language"}
    )


def test_closed_leaf_registry_and_legacy_compatibility_are_separate() -> None:
    assert set(OBSERVATION_FIELD_GROUPS) == OBSERVATION_FIELDS
    assert all(OBSERVATION_FIELD_GROUPS.values())
    with pytest.raises(ObservationRequirementsError, match="unknown"):
        normalize_observation_fields({"focus"})
    with pytest.raises(ObservationRequirementsError, match="unknown"):
        normalize_observation_fields({"payload.text"})

    legacy = observation_service(rich_backend()).prepare({"focus"})
    assert legacy.legacy_fields == frozenset({"focus"})
    assert legacy.fields == frozenset({"focus"})


def test_required_and_advisory_sets_are_disjoint_and_frozen() -> None:
    with pytest.raises(
        ObservationRequirementsError,
        match="both required and advisory",
    ):
        ObservationFieldRequest(
            required_fields=frozenset({"focus.is_editable"}),
            advisory_fields=frozenset({"focus.is_editable"}),
        )


def test_captured_result_requires_complete_matching_leaf_evidence() -> None:
    service = observation_service(rich_backend())
    result = capture(service, service.prepare(full_request()))
    assert result.observation is not None

    with pytest.raises(ValueError, match="incomplete"):
        replace(
            result,
            field_evidence=result.field_evidence[:-1],
        )
    with pytest.raises(ValueError, match="requested fields differ"):
        replace(
            result.observation,
            requested_fields=frozenset({"windows.active_window"}),
        )


def test_captured_and_degraded_statuses_match_leaf_disposition() -> None:
    backend = rich_backend()
    backend.platform_context = replace(
        backend.platform_context,
        quality=ContextQuality(
            unavailable_fields=("document.language",)
        ),
    )
    service = observation_service(backend)
    degraded = capture(service, service.prepare(full_request()))

    with pytest.raises(ValueError, match="non-degraded"):
        replace(degraded, status="captured")


def full_request() -> ObservationFieldRequest:
    # Observe-only: focus.is_password is advisory, mirroring the production
    # request shape (see AGENTS.md core design decision).
    return ObservationFieldRequest(
        required_fields=frozenset(
            {
                "windows.active_window",
                "focus.owner_window",
                "focus.is_editable",
            }
        ),
        advisory_fields=frozenset(
            {
                "windows.active_app",
                "focus.is_password",
                "focus.element_ref",
                "focus.role",
                "selection.state",
                "document.language",
                "document.uri_present",
                "surrounding_text.content",
                "surrounding_text.left_edge",
                "surrounding_text.right_edge",
                "syntax.language",
            }
        ),
    )


def rich_backend() -> DryRunBackend:
    window = WindowRef("test", "window")
    capabilities = CapabilityReport(
        can_list_windows=True,
        can_get_focused_element=True,
        can_get_selection_text=True,
        can_get_full_document_text=True,
        can_get_surrounding_text=True,
        can_get_syntax_scope=True,
        can_send_keys=True,
    )
    platform = PlatformContextSnapshot(
        windows=WindowCatalog(
            active_window=window,
            windows=(
                WindowInfo(
                    window,
                    app_name="code",
                    is_active=True,
                    is_visible=True,
                ),
            ),
        ),
        focus=FocusContext(
            element_ref=ElementRef("test", "focus"),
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
        syntax=SyntaxContext(programming_language="markdown"),
        capabilities=capabilities,
        obtained_groups=frozenset(CaptureGroup),
        foreground_consistent=True,
    )
    return DryRunBackend(
        platform_context=platform,
        current_foreground_stamp=window,
    )


def sheets_backend(*, editable: bool | None = False) -> DryRunBackend:
    backend = rich_backend()
    platform = backend.platform_context
    active = platform.windows.active_window
    assert active is not None
    assert platform.focus is not None
    backend.platform_context = replace(
        platform,
        platform=PlatformContext(backend="windows"),
        windows=WindowCatalog(
            active_window=active,
            windows=(
                WindowInfo(
                    active,
                    title="Budget - Google Sheets - Google Chrome",
                    app_name="chrome",
                    is_active=True,
                    is_visible=True,
                ),
            ),
        ),
        focus=replace(
            platform.focus,
            role="data_item (50029)",
            is_editable=editable,
            owner_window=active,
        ),
    )
    return backend


def docs_degraded_backend() -> DryRunBackend:
    backend = rich_backend()
    platform = backend.platform_context
    active = platform.windows.active_window
    assert active is not None
    assert platform.document is not None
    backend.platform_context = replace(
        platform,
        windows=WindowCatalog(
            active_window=active,
            windows=(
                WindowInfo(
                    active,
                    title="Notes - Google Docs - Google Chrome",
                    app_name="chrome",
                    is_active=True,
                    is_visible=True,
                ),
            ),
        ),
        document=replace(
            platform.document,
            full_text="Document content\nBanner hidden",
            full_text_available=True,
        ),
        surrounding_text=SurroundingTextContext(before="Banner hidden"),
    )
    return backend


def observation_service(
    backend: DryRunBackend,
) -> ExecutionObservationService:
    generation = EnvironmentGenerationCounter()
    return ExecutionObservationService(
        CaptureService(backend, generation),
        generation,
        StateStore(),
        frozenset(CaptureGroup),
        capabilities=backend.platform_context.capabilities,
        app_rules=shipped_app_rules,
    )


def capture(
    service: ExecutionObservationService,
    requirements,  # type: ignore[no-untyped-def]
    *,
    allow_unknown_editability: bool = False,
):  # type: ignore[no-untyped-def]
    return service.capture_after_step(
        utterance_id="utterance",
        program_id="program",
        parent_context_id="endpoint",
        after_step_index=0,
        requirements=requirements,
        allow_unknown_editability=allow_unknown_editability,
    )
