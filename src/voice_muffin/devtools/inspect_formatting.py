# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, cast

import typer

from voice_muffin.applications.effective import ApplicationCatalog
from voice_muffin.commands.model import ProgramExecutionIdentity, TokenSpan
from voice_muffin.context.directive_state import DirectiveState
from voice_muffin.context.execution_observation import (
    OBSERVATION_FIELDS,
    ExecutionObservation,
    ObservationField,
    ObservationRequirements,
    observation_field_evidence,
)
from voice_muffin.context.model import (
    CapabilityReport,
    ContextCaptureReceipt,
    ContextQuality,
    ContextSnapshot,
    DocumentContext,
    ElementRef,
    FocusContext,
    SelectionContext,
    SurroundingTextContext,
    SyntaxContext,
    VoiceMuffinContext,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.core.config import DEFAULT_CONFIG_PATH, load_config
from voice_muffin.directives.interpreter import DirectiveStateInterpreter
from voice_muffin.directives.model import DirectiveStep
from voice_muffin.insertion.context_view import (
    UnavailableFinalContext,
    build_final_context,
)
from voice_muffin.insertion.policy import InsertionPolicyResolver
from voice_muffin.platform.base import (
    CaptureGroup,
    PlatformContextSnapshot,
)
from voice_muffin.transcription.guidelines import (
    TranscriptionGuidelineResolver,
)
from voice_muffin.transcription.model import ExplicitOperationOverlay

FixtureSource = Literal["endpoint", "execution_observation"]
# Observe-only: focus.is_password is advisory, mirroring
# insertion.requirements (see AGENTS.md core design decision).
_REQUIRED_FIELDS: frozenset[ObservationField] = frozenset(
    {
        "windows.active_window",
        "focus.owner_window",
        "focus.is_editable",
    }
)
_ADVISORY_FIELDS: frozenset[ObservationField] = frozenset(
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
)


def main(
    context_json: Path = typer.Option(
        ...,
        "--context-json",
        exists=True,
        dir_okay=False,
        readable=True,
        help=(
            "Offline M17/M18 context fixture. This policy/guideline inspector "
            "never prints or renders adjacent text."
        ),
    ),
    config_path: Path = typer.Option(
        DEFAULT_CONFIG_PATH,
        "--config",
        exists=True,
        dir_okay=False,
        readable=True,
    ),
) -> None:
    config = load_config(config_path)
    fixture = _load_fixture(context_json)
    identity = ProgramExecutionIdentity(
        utterance_id="m17-offline",
        program_id="m17-offline:program",
        candidate_id="offline-candidate",
        program_source="general",
        endpoint_context_id="m17-offline:endpoint",
        endpoint_generation=1,
    )
    endpoint, receipt = _endpoint_basis(identity, fixture)
    source = _source(fixture.get("source", "endpoint"))
    observation = (
        None
        if source == "endpoint"
        else _observation(identity, fixture, endpoint.capabilities)
    )
    final_context = build_final_context(
        identity,
        endpoint,
        receipt,
        had_preceding_effects=source == "execution_observation",
        observation=observation,
        allow_unknown_editability=_bool(
            fixture.get("allow_unknown_editability", False),
            "allow_unknown_editability",
        ),
    )
    if isinstance(final_context, UnavailableFinalContext):
        typer.echo(
            json.dumps(
                {
                    "status": "unavailable_target",
                    "reason": final_context.reason,
                    "failed_required_fields": sorted(
                        final_context.failed_required_fields
                    ),
                    "committed": False,
                    "rendered": False,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    transition = _transition(
        identity,
        config.configuration_generation,
        config.directive_catalog,
        all_caps_on=_bool(
            fixture.get("all_caps_on", False),
            "all_caps_on",
        ),
        no_space=_bool(fixture.get("no_space", False), "no_space"),
    )
    explicit_operation = (
        ExplicitOperationOverlay(
            "operation-literal",
            literal=True,
        )
        if _bool(
            fixture.get("explicit_literal", False),
            "explicit_literal",
        )
        else None
    )
    policy = InsertionPolicyResolver(config.insertion_policy).resolve(
        final_context,
        configuration_generation=config.configuration_generation,
        # The built-in entries as shipped; the user's own are not read here.
        applications=ApplicationCatalog.from_builtin(config.application_catalog),
    )
    guidelines = TranscriptionGuidelineResolver(
        config.transcription_guidelines
    ).resolve(
        final_context,
        transition,
        configuration_generation=config.configuration_generation,
        explicit_operation=explicit_operation,
    )
    target = final_context.target
    requirements = (
        observation.requirements
        if observation is not None
        else None
    )
    typer.echo(
        json.dumps(
            {
                "status": "resolved",
                "context_source": target.source,
                "target_evidence_id": target.evidence_id,
                "target_reliability": target.reliability,
                "target": {
                    "source": target.source,
                    "evidence_id": target.evidence_id,
                    "reliability": target.reliability,
                    "requested_groups": sorted(
                        group.value for group in target.requested_groups
                    ),
                    "obtained_groups": sorted(
                        group.value for group in target.obtained_groups
                    ),
                    "foreground_consistent": (
                        target.foreground_consistent
                    ),
                    "field_evidence": [
                        {
                            "field": value.field,
                            "status": value.status,
                            "source": value.source,
                        }
                        for value in target.field_evidence
                    ],
                },
                "policy": {
                    "name": policy.name,
                    "source": policy.source,
                    "matched_rule_id": policy.matched_rule_id,
                    "matched_application_id": policy.matched_application_id,
                    "fallback_reason": policy.fallback_reason,
                    "configured_default": policy.configured_default,
                    "resolution_id": policy.resolution_id,
                },
                "guidelines": {
                    "resolution_id": guidelines.resolution_id,
                    "baseline_id": guidelines.values.id,
                    "locale": guidelines.values.locale,
                    "applied_overlays": list(
                        guidelines.applied_overlays
                    ),
                    "property_sources": {
                        value.property_path: value.overlay_id
                        for value in guidelines.property_sources
                    },
                    "directive_state": {
                        "caps": guidelines.directive_overlay.caps,
                        "next_token_case": (
                            guidelines.directive_overlay.next_token_case
                        ),
                        "word_join": (
                            guidelines.directive_overlay.word_join
                        ),
                        "suppress_next_boundary": (
                            guidelines.directive_overlay
                            .suppress_next_boundary
                        ),
                        "next_number_style": (
                            guidelines.directive_overlay.next_number_style
                        ),
                        "literal_next": (
                            guidelines.directive_overlay.literal_next
                        ),
                        "sources": [
                            {
                                "state_slot": value.state_slot,
                                "origin_id": value.origin_id,
                            }
                            for value in (
                                guidelines.directive_overlay.sources
                            )
                        ],
                    },
                    "explicit_operation": (
                        None
                        if explicit_operation is None
                        else {
                            "id": explicit_operation.id,
                            "force_exact_spelling": (
                                explicit_operation.force_exact_spelling
                            ),
                            "literal": explicit_operation.literal,
                        }
                    ),
                    "directive_transition_id": (
                        guidelines.directive_transition_id
                    ),
                    "directive_state_fingerprint": (
                        guidelines.directive_state_fingerprint
                    ),
                },
                "observation": {
                    "required_fields": (
                        []
                        if requirements is None
                        else sorted(requirements.required_fields)
                    ),
                    "advisory_fields": (
                        []
                        if requirements is None
                        else sorted(requirements.advisory_fields)
                    ),
                    "field_evidence": (
                        []
                        if observation is None
                        else [
                            {
                                "field": value.field,
                                "status": value.status,
                                "source": value.source,
                            }
                            for value in observation.field_evidence
                        ]
                    ),
                },
                "configuration_generation": (
                    config.configuration_generation
                ),
                "committed": False,
                "rendered": False,
            },
            indent=2,
            sort_keys=True,
        )
    )


def _load_fixture(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("M17/M18 context fixture must be a JSON object")
    allowed = {
        "source",
        "endpoint_app",
        "app",
        "document_language",
        "document_uri_present",
        "focus_role",
        "focus_editable",
        "focus_password",
        "focus_owner_available",
        "selection",
        "surrounding_available",
        "syntax_language",
        "locale",
        "profile_id",
        "foreground_consistent",
        "unavailable_fields",
        "approximate_fields",
        "permission_denied_fields",
        "allow_unknown_editability",
        "all_caps_on",
        "no_space",
        "explicit_literal",
        "before",
        "selected_text",
        "after",
        "before_truncated",
        "after_truncated",
        "before_edge",
        "after_edge",
    }
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(
            "M17/M18 context fixture contains unknown/private-capable keys: "
            + ", ".join(sorted(unknown))
        )
    return cast(dict[str, Any], raw)


def _endpoint_basis(
    identity: ProgramExecutionIdentity,
    fixture: dict[str, Any],
) -> tuple[ContextSnapshot, ContextCaptureReceipt]:
    app = _string(
        fixture.get("endpoint_app", fixture.get("app", "notepad")),
        "endpoint_app",
    )
    window = WindowRef("offline", "endpoint-window")
    platform = _platform(
        fixture,
        app=app,
        window=window,
        source="endpoint",
    )
    voice_muffin = VoiceMuffinContext(
        locale=_string(fixture.get("locale", "en-US"), "locale"),
        active_profile_id=_string(
            fixture.get("profile_id", "default"),
            "profile_id",
        ),
    )
    endpoint = ContextSnapshot(
        snapshot_id=identity.endpoint_context_id,
        utterance_id=identity.utterance_id,
        environment_generation=identity.endpoint_generation,
        platform=platform.platform,
        windows=platform.windows,
        focus=platform.focus,
        selection=platform.selection,
        document=platform.document,
        surrounding_text=platform.surrounding_text,
        syntax=platform.syntax,
        voice_muffin=voice_muffin,
        capabilities=platform.capabilities,
        quality=platform.quality,
    )
    receipt = ContextCaptureReceipt(
        snapshot_id=endpoint.snapshot_id,
        environment_generation=endpoint.environment_generation,
        requested_groups=frozenset(CaptureGroup),
        obtained_groups=frozenset(CaptureGroup),
        foreground_consistent=platform.foreground_consistent,
        active_window=platform.windows.active_window,
    )
    return endpoint, receipt


def _observation(
    identity: ProgramExecutionIdentity,
    fixture: dict[str, Any],
    capabilities: CapabilityReport,
) -> ExecutionObservation:
    window = WindowRef("offline", "observed-window")
    platform = _platform(
        fixture,
        app=_string(fixture.get("app", "notepad"), "app"),
        window=window,
        source="execution_observation",
        capabilities=capabilities,
    )
    requirements = ObservationRequirements(
        required_fields=_REQUIRED_FIELDS,
        advisory_fields=_ADVISORY_FIELDS,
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
    return ExecutionObservation(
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


def _platform(
    fixture: dict[str, Any],
    *,
    app: str,
    window: WindowRef,
    source: FixtureSource,
    capabilities: CapabilityReport | None = None,
) -> PlatformContextSnapshot:
    owner_available = _bool(
        fixture.get("focus_owner_available", True),
        "focus_owner_available",
    )
    editable = _optional_bool(
        fixture.get("focus_editable", True),
        "focus_editable",
    )
    password = _optional_bool(
        fixture.get("focus_password", False),
        "focus_password",
    )
    selection_value = fixture.get("selection", "collapsed")
    if selection_value not in {"collapsed", "noncollapsed", None}:
        raise ValueError(
            "selection must be collapsed, noncollapsed, or null"
        )
    surrounding_available = _bool(
        fixture.get("surrounding_available", True),
        "surrounding_available",
    )
    document_language = fixture.get("document_language", "plaintext")
    if document_language is not None:
        document_language = _string(
            document_language,
            "document_language",
        )
    syntax_language = fixture.get(
        "syntax_language",
        document_language,
    )
    if syntax_language is not None:
        syntax_language = _string(
            syntax_language,
            "syntax_language",
        )
    uri_present = _bool(
        fixture.get("document_uri_present", False),
        "document_uri_present",
    )
    selected_capabilities = capabilities or CapabilityReport(
        can_list_windows=True,
        can_get_focused_element=True,
        can_get_selection_text=True,
        can_get_full_document_text=True,
        can_get_surrounding_text=True,
        can_get_syntax_scope=True,
    )
    return PlatformContextSnapshot(
        windows=WindowCatalog(
            active_window=window,
            windows=(
                WindowInfo(
                    window,
                    app_name=app,
                    is_active=True,
                    is_visible=True,
                ),
            ),
        ),
        focus=FocusContext(
            element_ref=ElementRef(
                "offline",
                f"{source}-focus",
            ),
            role=_string(
                fixture.get("focus_role", "edit"),
                "focus_role",
            ),
            is_editable=editable,
            is_password=password,
            owner_window=window if owner_available else None,
        ),
        selection=(
            None
            if selection_value is None
            else SelectionContext(
                is_collapsed=selection_value == "collapsed"
            )
        ),
        document=(
            None
            if document_language is None
            else DocumentContext(
                uri=(
                    "redacted://present"
                    if uri_present
                    else None
                ),
                language_id=document_language,
            )
        ),
        surrounding_text=(
            SurroundingTextContext(
                before=_text(fixture.get("before", ""), "before"),
                selected=_text(
                    fixture.get("selected_text", ""),
                    "selected_text",
                ),
                after=_text(fixture.get("after", ""), "after"),
                before_truncated=_bool(
                    fixture.get("before_truncated", False),
                    "before_truncated",
                ),
                after_truncated=_bool(
                    fixture.get("after_truncated", False),
                    "after_truncated",
                ),
                before_edge=_edge(
                    fixture.get("before_edge", "contiguous"),
                    "before_edge",
                ),
                after_edge=_edge(
                    fixture.get("after_edge", "contiguous"),
                    "after_edge",
                ),
            )
            if surrounding_available
            else None
        ),
        syntax=(
            None
            if syntax_language is None
            else SyntaxContext(
                programming_language=syntax_language
            )
        ),
        capabilities=selected_capabilities,
        quality=ContextQuality(
            unavailable_fields=_quality_field_tuple(
                fixture.get("unavailable_fields", []),
                "unavailable_fields",
            ),
            approximate_fields=_quality_field_tuple(
                fixture.get("approximate_fields", []),
                "approximate_fields",
            ),
            permission_denied_fields=_quality_field_tuple(
                fixture.get("permission_denied_fields", []),
                "permission_denied_fields",
            ),
        ),
        obtained_groups=frozenset(CaptureGroup),
        foreground_consistent=_bool(
            fixture.get("foreground_consistent", True),
            "foreground_consistent",
        ),
    )


def _transition(
    identity: ProgramExecutionIdentity,
    configuration_generation: str,
    catalog: object,
    *,
    all_caps_on: bool,
    no_space: bool,
):  # type: ignore[no-untyped-def]
    from voice_muffin.directives.catalog import DirectiveCatalog

    if not isinstance(catalog, DirectiveCatalog):
        raise TypeError("configured directive catalog is invalid")
    directives: list[DirectiveStep] = []
    token_index = 0
    if all_caps_on:
        directives.append(
            DirectiveStep(
                len(directives),
                TokenSpan(token_index, token_index + 2),
                "all_caps_on",
                "capitalization",
                "persistent",
            )
        )
        token_index += 2
    if no_space:
        directives.append(
            DirectiveStep(
                len(directives),
                TokenSpan(token_index, token_index + 2),
                "no_space",
                "spacing",
                "one_shot",
            )
        )
    return DirectiveStateInterpreter(catalog).prepare(
        before=DirectiveState(),
        directives=tuple(directives),
        form=(
            "directive_payload" if directives else "plain_payload"
        ),
        has_payload=True,
        identity=identity,
        configuration_generation=configuration_generation,
    )


def _source(raw: object) -> FixtureSource:
    if raw not in {"endpoint", "execution_observation"}:
        raise ValueError(
            "source must be endpoint or execution_observation"
        )
    return cast(FixtureSource, raw)


def _string(raw: object, name: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise TypeError(f"{name} must be a nonempty string")
    return raw.strip()


def _text(raw: object, name: str) -> str:
    if not isinstance(raw, str):
        raise TypeError(f"{name} must be a string")
    return raw


def _edge(raw: object, name: str):  # type: ignore[no-untyped-def]
    if raw not in {
        "document_edge",
        "contiguous",
        "gapped",
        "unknown",
    }:
        raise ValueError(
            f"{name} must be document_edge, contiguous, gapped, or unknown"
        )
    return raw


def _bool(raw: object, name: str) -> bool:
    if type(raw) is not bool:
        raise TypeError(f"{name} must be a boolean")
    return raw


def _optional_bool(raw: object, name: str) -> bool | None:
    if raw is None:
        return None
    return _bool(raw, name)


def _quality_field_tuple(raw: object, name: str) -> tuple[str, ...]:
    if not isinstance(raw, list) or not all(
        isinstance(value, str) for value in raw
    ):
        raise TypeError(f"{name} must be a string list")
    values = tuple(raw)
    unknown = set(values) - OBSERVATION_FIELDS
    if unknown:
        raise ValueError(
            f"{name} contains unknown observation leaves: "
            + ", ".join(sorted(unknown))
        )
    return values


if __name__ == "__main__":
    typer.run(main)
