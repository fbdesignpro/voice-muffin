# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, TypeAlias, cast

from voice_muffin.context.app_rules import (
    AppRuleSource,
    adjudicate_snapshot,
)
from voice_muffin.context.capture_service import CaptureService
from voice_muffin.context.generation import EnvironmentGenerationCounter
from voice_muffin.context.model import CapabilityReport, ContextHint
from voice_muffin.context.state_store import StateStore
from voice_muffin.platform.base import (
    CaptureGroup,
    CaptureRequest,
    PlatformContextSnapshot,
)

ObservationField: TypeAlias = Literal[
    "windows.active_window",
    "windows.active_app",
    "focus.owner_window",
    "focus.element_ref",
    "focus.role",
    "focus.is_password",
    "focus.is_editable",
    "selection.state",
    "document.language",
    "document.uri_present",
    "surrounding_text.content",
    "surrounding_text.left_edge",
    "surrounding_text.right_edge",
    "syntax.language",
]
ObservationFieldStatus: TypeAlias = Literal[
    "available",
    "unavailable",
    "permission_denied",
    "approximate",
    "not_requested",
]
ObservationSource: TypeAlias = Literal["endpoint", "execution_observation"]
LegacyObservationField: TypeAlias = Literal[
    "windows",
    "focus",
    "selection",
    "document",
    "surrounding_text",
    "syntax",
]
ExecutionObservationStatus: TypeAlias = Literal[
    "captured",
    "captured_degraded",
    "captured_unsafe",
    "cancelled",
    "timeout",
    "stale",
    "capture_failed",
]

OBSERVATION_FIELDS: frozenset[str] = frozenset(
    {
        "windows.active_window",
        "windows.active_app",
        "focus.owner_window",
        "focus.element_ref",
        "focus.role",
        "focus.is_password",
        "focus.is_editable",
        "selection.state",
        "document.language",
        "document.uri_present",
        "surrounding_text.content",
        "surrounding_text.left_edge",
        "surrounding_text.right_edge",
        "syntax.language",
    }
)
LEGACY_OBSERVATION_FIELDS: frozenset[str] = frozenset(
    {
        "windows",
        "focus",
        "selection",
        "document",
        "surrounding_text",
        "syntax",
    }
)
OBSERVATION_FIELD_LIMIT = len(OBSERVATION_FIELDS)

_FIELD_GROUPS_MUTABLE: dict[ObservationField, frozenset[CaptureGroup]] = {
    "windows.active_window": frozenset({CaptureGroup.WINDOWS}),
    "windows.active_app": frozenset({CaptureGroup.WINDOWS}),
    "focus.owner_window": frozenset({CaptureGroup.WINDOWS, CaptureGroup.FOCUS}),
    "focus.element_ref": frozenset({CaptureGroup.WINDOWS, CaptureGroup.FOCUS}),
    "focus.role": frozenset({CaptureGroup.WINDOWS, CaptureGroup.FOCUS}),
    "focus.is_password": frozenset({CaptureGroup.WINDOWS, CaptureGroup.FOCUS}),
    "focus.is_editable": frozenset({CaptureGroup.WINDOWS, CaptureGroup.FOCUS}),
    "selection.state": frozenset(
        {CaptureGroup.WINDOWS, CaptureGroup.FOCUS, CaptureGroup.SELECTION}
    ),
    "document.language": frozenset(
        {CaptureGroup.WINDOWS, CaptureGroup.FOCUS, CaptureGroup.TEXT}
    ),
    "document.uri_present": frozenset(
        {CaptureGroup.WINDOWS, CaptureGroup.FOCUS, CaptureGroup.TEXT}
    ),
    "surrounding_text.content": frozenset(
        {CaptureGroup.WINDOWS, CaptureGroup.FOCUS, CaptureGroup.TEXT}
    ),
    "surrounding_text.left_edge": frozenset(
        {CaptureGroup.WINDOWS, CaptureGroup.FOCUS, CaptureGroup.TEXT}
    ),
    "surrounding_text.right_edge": frozenset(
        {CaptureGroup.WINDOWS, CaptureGroup.FOCUS, CaptureGroup.TEXT}
    ),
    "syntax.language": frozenset(
        {CaptureGroup.WINDOWS, CaptureGroup.FOCUS, CaptureGroup.TEXT}
    ),
}
OBSERVATION_FIELD_GROUPS: Mapping[
    ObservationField, frozenset[CaptureGroup]
] = MappingProxyType(_FIELD_GROUPS_MUTABLE)

_FIELD_CAPABILITIES: Mapping[ObservationField, str] = MappingProxyType(
    {
        "windows.active_window": "can_list_windows",
        "windows.active_app": "can_list_windows",
        "focus.owner_window": "can_get_focused_element",
        "focus.element_ref": "can_get_focused_element",
        "focus.role": "can_get_focused_element",
        "focus.is_password": "can_get_focused_element",
        "focus.is_editable": "can_get_focused_element",
        "selection.state": "can_get_selection_text",
        "document.language": "can_get_full_document_text",
        "document.uri_present": "can_get_full_document_text",
        "surrounding_text.content": "can_get_surrounding_text",
        "surrounding_text.left_edge": "can_get_surrounding_text",
        "surrounding_text.right_edge": "can_get_surrounding_text",
        "syntax.language": "can_get_syntax_scope",
    }
)
_LEGACY_EXPANSIONS: Mapping[
    LegacyObservationField, frozenset[ObservationField]
] = MappingProxyType(
    {
        "windows": frozenset({"windows.active_window", "windows.active_app"}),
        "focus": frozenset(
            {
                "focus.owner_window",
                "focus.element_ref",
                "focus.role",
                "focus.is_password",
                "focus.is_editable",
            }
        ),
        "selection": frozenset({"selection.state"}),
        "document": frozenset(
            {"document.language", "document.uri_present"}
        ),
        "surrounding_text": frozenset(
            {
                "surrounding_text.content",
                "surrounding_text.left_edge",
                "surrounding_text.right_edge",
            }
        ),
        "syntax": frozenset({"syntax.language"}),
    }
)
_LEGACY_GROUPS: Mapping[LegacyObservationField, frozenset[CaptureGroup]] = (
    MappingProxyType(
        {
            "windows": frozenset({CaptureGroup.WINDOWS}),
            "focus": frozenset({CaptureGroup.WINDOWS, CaptureGroup.FOCUS}),
            "selection": frozenset(
                {CaptureGroup.WINDOWS, CaptureGroup.FOCUS, CaptureGroup.SELECTION}
            ),
            "document": frozenset(
                {CaptureGroup.WINDOWS, CaptureGroup.FOCUS, CaptureGroup.TEXT}
            ),
            "surrounding_text": frozenset(
                {CaptureGroup.WINDOWS, CaptureGroup.FOCUS, CaptureGroup.TEXT}
            ),
            "syntax": frozenset(
                {CaptureGroup.WINDOWS, CaptureGroup.FOCUS, CaptureGroup.TEXT}
            ),
        }
    )
)
_LEGACY_CAPABILITIES: Mapping[LegacyObservationField, str] = MappingProxyType(
    {
        "windows": "can_list_windows",
        "focus": "can_get_focused_element",
        "selection": "can_get_selection_text",
        "document": "can_get_full_document_text",
        "surrounding_text": "can_get_surrounding_text",
        "syntax": "can_get_syntax_scope",
    }
)


class ObservationRequirementsError(ValueError):
    """A consumer requested an invalid or unavailable observation leaf."""


@dataclass(frozen=True)
class ObservationFieldRequest:
    """A bounded, pre-effect split between safety and advisory leaves."""

    required_fields: frozenset[ObservationField]
    advisory_fields: frozenset[ObservationField]

    def __post_init__(self) -> None:
        _validate_exact_field_set(self.required_fields, "required")
        _validate_exact_field_set(self.advisory_fields, "advisory")
        overlap = self.required_fields & self.advisory_fields
        if overlap:
            raise ObservationRequirementsError(
                "observation fields cannot be both required and advisory: "
                + ", ".join(sorted(overlap))
            )
        if len(self.required_fields | self.advisory_fields) > OBSERVATION_FIELD_LIMIT:
            raise ObservationRequirementsError(
                "observation request exceeds the closed field bound"
            )


@dataclass(frozen=True)
class ObservationRequirements:
    """The immutable exact leaf/group request resolved before effects."""

    required_fields: frozenset[ObservationField] = frozenset()
    advisory_fields: frozenset[ObservationField] = frozenset()
    required_groups: frozenset[CaptureGroup] = frozenset()
    advisory_only_groups: frozenset[CaptureGroup] = frozenset()
    unsupported_advisory_fields: frozenset[ObservationField] = frozenset()
    legacy_fields: frozenset[LegacyObservationField] = frozenset()

    def __post_init__(self) -> None:
        _validate_exact_field_set(self.required_fields, "required")
        _validate_exact_field_set(self.advisory_fields, "advisory")
        _validate_exact_field_set(
            self.unsupported_advisory_fields,
            "unsupported advisory",
        )
        if not isinstance(self.required_groups, frozenset):
            raise TypeError("required observation groups must be a frozenset")
        if not isinstance(self.advisory_only_groups, frozenset):
            raise TypeError("advisory observation groups must be a frozenset")
        if not isinstance(self.legacy_fields, frozenset):
            raise TypeError("legacy observation fields must be a frozenset")
        unknown_legacy = set(self.legacy_fields) - LEGACY_OBSERVATION_FIELDS
        if unknown_legacy:
            raise ObservationRequirementsError(
                "unknown legacy observation fields: "
                + ", ".join(sorted(unknown_legacy))
            )
        if self.required_fields & self.advisory_fields:
            raise ObservationRequirementsError(
                "required and advisory observation fields must be disjoint"
            )
        if not self.unsupported_advisory_fields.issubset(
            self.advisory_fields
        ):
            raise ObservationRequirementsError(
                "unsupported advisory leaves must belong to the advisory request"
            )
        if self.required_groups & self.advisory_only_groups:
            raise ObservationRequirementsError(
                "advisory-only groups cannot also be required"
            )

    @property
    def fields(self) -> frozenset[str]:
        """Compatibility view; new callers use required/advisory fields."""

        if self.legacy_fields:
            return cast(frozenset[str], self.legacy_fields)
        return cast(
            frozenset[str],
            self.required_fields | self.advisory_fields,
        )

    @property
    def groups(self) -> frozenset[CaptureGroup]:
        return self.required_groups | self.advisory_only_groups


@dataclass(frozen=True)
class ObservationFieldEvidence:
    field: ObservationField
    status: ObservationFieldStatus
    source: ObservationSource

    def __post_init__(self) -> None:
        if self.field not in OBSERVATION_FIELDS:
            raise ValueError(f"unknown observation evidence field: {self.field!r}")
        if self.status not in {
            "available",
            "unavailable",
            "permission_denied",
            "approximate",
            "not_requested",
        }:
            raise ValueError(
                f"unknown observation evidence status: {self.status!r}"
            )
        if self.source not in {"endpoint", "execution_observation"}:
            raise ValueError(
                f"unknown observation evidence source: {self.source!r}"
            )


@dataclass(frozen=True)
class ExecutionObservation:
    """A restricted post-effect view that cannot reinterpret an utterance."""

    utterance_id: str
    program_id: str
    parent_context_id: str
    observed_after_step_index: int
    environment_generation: int
    directive_epoch: int
    captured_monotonic: float
    platform: PlatformContextSnapshot
    requested_fields: frozenset[str] = frozenset()
    requirements: ObservationRequirements | None = None
    field_evidence: tuple[ObservationFieldEvidence, ...] = ()
    obtained_fields: frozenset[ObservationField] = frozenset()

    def __post_init__(self) -> None:
        if not self.utterance_id or not self.program_id or not self.parent_context_id:
            raise ValueError(
                "observation utterance/program/context ids must not be empty"
            )
        if (
            not isinstance(self.observed_after_step_index, int)
            or isinstance(self.observed_after_step_index, bool)
            or self.observed_after_step_index < 0
        ):
            raise ValueError(
                "observed_after_step_index must be a non-negative integer"
            )
        for name in ("environment_generation", "directive_epoch"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(
                    f"observation {name} must be a non-negative integer"
                )
        if not isinstance(self.captured_monotonic, int | float):
            raise TypeError("captured_monotonic must be numeric")
        if not isinstance(self.platform, PlatformContextSnapshot):
            raise TypeError(
                "observation platform must be a PlatformContextSnapshot"
            )
        _validate_observation_names(self.requested_fields)
        if self.requirements is not None and not isinstance(
            self.requirements, ObservationRequirements
        ):
            raise TypeError(
                "observation requirements must be ObservationRequirements"
            )
        if not isinstance(self.field_evidence, tuple) or not all(
            isinstance(value, ObservationFieldEvidence)
            for value in self.field_evidence
        ):
            raise TypeError("observation field evidence must be an immutable tuple")
        fields = tuple(value.field for value in self.field_evidence)
        if len(fields) != len(set(fields)):
            raise ValueError("observation field evidence contains duplicate leaves")
        requirements = self.requirements
        if requirements is not None:
            if self.requested_fields != requirements.fields:
                raise ValueError(
                    "observation requested fields differ from its frozen "
                    "requirements"
                )
            if not requirements.legacy_fields:
                if frozenset(fields) != requirements.fields:
                    raise ValueError(
                        "an exact observation requires one evidence row for "
                        "every requested leaf"
                    )
                if any(
                    value.source != "execution_observation"
                    for value in self.field_evidence
                ):
                    raise ValueError(
                        "execution observation evidence must use the fresh "
                        "observation source"
                    )
        _validate_exact_field_set(self.obtained_fields, "obtained")
        evidence_available = frozenset(
            value.field
            for value in self.field_evidence
            if value.status == "available"
        )
        if self.field_evidence and self.obtained_fields != evidence_available:
            raise ValueError(
                "observation obtained fields differ from available leaf evidence"
            )

    @property
    def captured_at(self) -> float:
        """Architecture-name alias for the monotonic capture timestamp."""

        return float(self.captured_monotonic)


@dataclass(frozen=True)
class ExecutionObservationResult:
    status: ExecutionObservationStatus
    requirements: ObservationRequirements
    observation: ExecutionObservation | None = None
    field_evidence: tuple[ObservationFieldEvidence, ...] = ()
    obtained_fields: frozenset[ObservationField] = frozenset()
    unavailable_required_fields: frozenset[ObservationField] = frozenset()
    unavailable_advisory_fields: frozenset[ObservationField] = frozenset()
    details: str = ""
    hints: tuple[ContextHint, ...] = ()

    def __post_init__(self) -> None:
        successful_capture = self.status in {
            "captured",
            "captured_degraded",
            "captured_unsafe",
        }
        if successful_capture and self.observation is None:
            raise ValueError(
                f"a {self.status} observation result requires an observation"
            )
        if not successful_capture and self.observation is not None:
            raise ValueError(
                "a failed observation result cannot expose an observation"
            )
        if not isinstance(self.requirements, ObservationRequirements):
            raise TypeError(
                "observation result requirements are invalid"
            )
        if not isinstance(self.field_evidence, tuple) or not all(
            isinstance(value, ObservationFieldEvidence)
            for value in self.field_evidence
        ):
            raise TypeError(
                "observation result field evidence must be an immutable tuple"
            )
        if not isinstance(self.hints, tuple) or not all(
            isinstance(value, ContextHint) for value in self.hints
        ):
            raise TypeError("observation result hints must be an immutable tuple")
        _validate_exact_field_set(self.obtained_fields, "obtained")
        _validate_exact_field_set(
            self.unavailable_required_fields,
            "unavailable required",
        )
        _validate_exact_field_set(
            self.unavailable_advisory_fields,
            "unavailable advisory",
        )
        if not self.unavailable_required_fields.issubset(
            self.requirements.required_fields
        ):
            raise ValueError(
                "unavailable required leaves were not in the frozen request"
            )
        if not self.unavailable_advisory_fields.issubset(
            self.requirements.advisory_fields
        ):
            raise ValueError(
                "unavailable advisory leaves were not in the frozen request"
            )
        evidence_fields = frozenset(
            value.field for value in self.field_evidence
        )
        if self.field_evidence:
            if evidence_fields != self.requirements.fields:
                raise ValueError(
                    "observation result evidence is incomplete for its frozen "
                    "leaf request"
                )
            available = frozenset(
                value.field
                for value in self.field_evidence
                if value.status == "available"
            )
            unavailable_required = frozenset(
                value.field
                for value in self.field_evidence
                if value.field in self.requirements.required_fields
                and value.status != "available"
            )
            unavailable_advisory = frozenset(
                value.field
                for value in self.field_evidence
                if value.field in self.requirements.advisory_fields
                and value.status != "available"
            )
            if self.obtained_fields != available:
                raise ValueError(
                    "observation result obtained leaves differ from available "
                    "evidence"
                )
            if self.unavailable_required_fields != unavailable_required:
                raise ValueError(
                    "observation result required-leaf disposition differs "
                    "from evidence"
                )
            if self.unavailable_advisory_fields != unavailable_advisory:
                raise ValueError(
                    "observation result advisory-leaf disposition differs "
                    "from evidence"
                )
        elif (
            self.obtained_fields
            or self.unavailable_required_fields
            or self.unavailable_advisory_fields
        ):
            raise ValueError(
                "observation result leaf dispositions require field evidence"
            )
        observation = self.observation
        if observation is not None:
            if observation.requirements != self.requirements:
                raise ValueError(
                    "captured observation and result requirements differ"
                )
            if not self.requirements.legacy_fields and (
                observation.field_evidence != self.field_evidence
                or observation.obtained_fields != self.obtained_fields
            ):
                raise ValueError(
                    "captured observation and result leaf evidence differ"
                )
            if self.hints != observation.platform.quality.hints:
                raise ValueError(
                    "captured observation and result hints differ"
                )
        if self.status == "captured" and (
            self.unavailable_required_fields
            or self.unavailable_advisory_fields
        ):
            raise ValueError(
                "a non-degraded captured result cannot have unavailable leaves"
            )
        if self.status == "captured_degraded" and not (
            self.unavailable_required_fields
            or self.unavailable_advisory_fields
        ):
            raise ValueError(
                "a degraded captured result requires an unavailable leaf"
            )

    @property
    def succeeded(self) -> bool:
        return self.status in {"captured", "captured_degraded"}


class ExecutionObservationService:
    """Capture one fresh bounded post-effect view without endpoint prefetch."""

    def __init__(
        self,
        capture_service: CaptureService,
        generation: EnvironmentGenerationCounter,
        state_store: StateStore,
        supported_groups: Iterable[CaptureGroup],
        *,
        capabilities: CapabilityReport | None = None,
        enabled: bool = True,
        capture_timeout_ms: int = 400,
        monotonic: Callable[[], float] = time.monotonic,
        app_rules: AppRuleSource,
    ) -> None:
        if capture_timeout_ms <= 0:
            raise ValueError("execution observation timeout must be positive")
        self._capture_service = capture_service
        self._generation = generation
        self._state_store = state_store
        self._supported_groups = frozenset(supported_groups)
        self._capabilities = capabilities
        self._enabled = enabled
        self._capture_timeout_ms = capture_timeout_ms
        self._monotonic = monotonic
        # Read at each capture, so an edited application applies to the next one.
        self._app_rules = app_rules

    def prepare(
        self,
        fields: ObservationFieldRequest | Iterable[str],
    ) -> ObservationRequirements:
        """Freeze an exact request; retain a group-only M16 compatibility path."""

        if isinstance(fields, ObservationFieldRequest):
            return self._prepare_exact(fields)
        names = _coerce_names(fields)
        if names and set(names).issubset(LEGACY_OBSERVATION_FIELDS):
            return self._prepare_legacy(
                cast(frozenset[LegacyObservationField], frozenset(names))
            )
        normalized = normalize_observation_fields(names)
        return self._prepare_exact(
            ObservationFieldRequest(normalized, frozenset())
        )

    def _prepare_exact(
        self,
        request: ObservationFieldRequest,
    ) -> ObservationRequirements:
        if (request.required_fields or request.advisory_fields) and not self._enabled:
            raise ObservationRequirementsError(
                "execution observation is disabled"
            )
        unsupported_required = frozenset(
            field
            for field in request.required_fields
            if not self._field_supported(field)
        )
        if unsupported_required:
            raise ObservationRequirementsError(
                "backend lacks capabilities for required observation fields: "
                + ", ".join(sorted(unsupported_required))
            )
        unsupported_advisory = frozenset(
            field
            for field in request.advisory_fields
            if not self._field_supported(field)
        )
        required_groups = _groups_for(request.required_fields)
        supported_advisory = (
            request.advisory_fields - unsupported_advisory
        )
        advisory_groups = _groups_for(supported_advisory)
        unsupported_groups = (
            required_groups | advisory_groups
        ) - self._supported_groups
        required_group_failure = required_groups - self._supported_groups
        if required_group_failure:
            names = ", ".join(
                sorted(group.value for group in required_group_failure)
            )
            raise ObservationRequirementsError(
                "backend does not support required observation groups: "
                f"{names}"
            )
        if unsupported_groups:
            unsupported_advisory = unsupported_advisory | frozenset(
                field
                for field in supported_advisory
                if OBSERVATION_FIELD_GROUPS[field] & unsupported_groups
            )
            supported_advisory = (
                request.advisory_fields - unsupported_advisory
            )
            advisory_groups = _groups_for(supported_advisory)
        return ObservationRequirements(
            required_fields=request.required_fields,
            advisory_fields=request.advisory_fields,
            required_groups=required_groups,
            advisory_only_groups=advisory_groups - required_groups,
            unsupported_advisory_fields=unsupported_advisory,
        )

    def _prepare_legacy(
        self,
        fields: frozenset[LegacyObservationField],
    ) -> ObservationRequirements:
        groups = frozenset(
            group for field in fields for group in _LEGACY_GROUPS[field]
        )
        if groups and not self._enabled:
            raise ObservationRequirementsError(
                "execution observation is disabled"
            )
        if self._capabilities is not None:
            unavailable = tuple(
                field
                for field in fields
                if not getattr(
                    self._capabilities,
                    _LEGACY_CAPABILITIES[field],
                )
            )
            if unavailable:
                raise ObservationRequirementsError(
                    "backend lacks capabilities for observation fields: "
                    + ", ".join(sorted(unavailable))
                )
        unsupported = groups - self._supported_groups
        if unsupported:
            raise ObservationRequirementsError(
                "backend does not support required observation groups: "
                + ", ".join(sorted(group.value for group in unsupported))
            )
        expanded = frozenset(
            leaf for field in fields for leaf in _LEGACY_EXPANSIONS[field]
        )
        return ObservationRequirements(
            required_fields=expanded,
            required_groups=groups,
            legacy_fields=fields,
        )

    def _field_supported(self, field: ObservationField) -> bool:
        if not OBSERVATION_FIELD_GROUPS[field].issubset(
            self._supported_groups
        ):
            return False
        return self._capabilities is None or bool(
            getattr(self._capabilities, _FIELD_CAPABILITIES[field])
        )

    def capture_after_step(
        self,
        *,
        utterance_id: str,
        program_id: str,
        parent_context_id: str,
        after_step_index: int,
        requirements: ObservationRequirements,
        cancel: threading.Event | None = None,
        allow_unknown_editability: bool = False,
    ) -> ExecutionObservationResult:
        if not requirements.fields or not requirements.groups:
            raise ValueError(
                "execution observation requires at least one capture field"
            )
        if cancel is not None and cancel.is_set():
            return ExecutionObservationResult(
                "cancelled",
                requirements,
                details="session stopped before execution observation",
            )

        directive_epoch = (
            self._state_store.snapshot().voice_muffin_state_epoch
        )
        deadline = self._monotonic() + self._capture_timeout_ms / 1000.0
        request = CaptureRequest(
            reason="execution_observation",
            deadline_monotonic=deadline,
            groups=requirements.groups,
        )
        pending = self._capture_service.begin(request)
        outcome = pending.wait_until(deadline)
        if outcome is None:
            code = pending.failure_code or "capture_failed"
            status: ExecutionObservationStatus = (
                "timeout" if code == "capture_timeout" else "capture_failed"
            )
            return ExecutionObservationResult(
                status,
                requirements,
                details=_failure_details(
                    code,
                    self._capture_service.failure_details_for(pending),
                ),
            )
        if cancel is not None and cancel.is_set():
            return ExecutionObservationResult(
                "cancelled",
                requirements,
                details="session stopped during execution observation",
            )
        platform = outcome.platform_result
        if platform is None:
            return ExecutionObservationResult(
                "capture_failed",
                requirements,
                details=_failure_details(
                    outcome.error_code or "capture_backend_error",
                    outcome.error_details,
                ),
            )

        current_generation = self._generation.generation()
        current_epoch = (
            self._state_store.snapshot().voice_muffin_state_epoch
        )
        if (
            outcome.gen_start != outcome.gen_end
            or outcome.gen_end != current_generation
            or current_epoch != directive_epoch
            or not platform.foreground_consistent
        ):
            return ExecutionObservationResult(
                "stale",
                requirements,
                details=(
                    "environment generation, state epoch, or foreground changed "
                    "during execution observation"
                ),
            )

        platform = adjudicate_snapshot(platform, self._app_rules())
        hints = platform.quality.hints

        if requirements.legacy_fields:
            return self._capture_legacy_result(
                utterance_id=utterance_id,
                program_id=program_id,
                parent_context_id=parent_context_id,
                after_step_index=after_step_index,
                requirements=requirements,
                directive_epoch=current_epoch,
                completed_monotonic=outcome.completed_monotonic,
                generation=outcome.gen_end,
                platform=platform,
            )

        evidence = observation_field_evidence(
            platform,
            requirements,
            source="execution_observation",
        )
        obtained = frozenset(
            value.field
            for value in evidence
            if value.status == "available"
        )
        unavailable_required = frozenset(
            value.field
            for value in evidence
            if value.field in requirements.required_fields
            and value.status != "available"
        )
        unavailable_advisory = frozenset(
            value.field
            for value in evidence
            if value.field in requirements.advisory_fields
            and value.status != "available"
        )
        # Observe-only: password state is recorded but never marks the
        # observation unsafe (see AGENTS.md core design decision).
        known_noneditable = (
            platform.focus is not None
            and platform.focus.is_editable is False
            and "focus.is_editable" in obtained
        )
        editability_exception = (
            allow_unknown_editability
            and unavailable_required == frozenset({"focus.is_editable"})
        )

        if unavailable_required and not editability_exception:
            return ExecutionObservationResult(
                "capture_failed",
                requirements,
                field_evidence=evidence,
                obtained_fields=obtained,
                unavailable_required_fields=unavailable_required,
                unavailable_advisory_fields=unavailable_advisory,
                details=(
                    "required observation fields were unavailable: "
                    + ", ".join(sorted(unavailable_required))
                ),
                hints=hints,
            )

        observation = ExecutionObservation(
            utterance_id=utterance_id,
            program_id=program_id,
            parent_context_id=parent_context_id,
            observed_after_step_index=after_step_index,
            environment_generation=outcome.gen_end,
            directive_epoch=current_epoch,
            captured_monotonic=outcome.completed_monotonic,
            platform=platform,
            requested_fields=requirements.fields,
            requirements=requirements,
            field_evidence=evidence,
            obtained_fields=obtained,
        )
        if known_noneditable:
            return ExecutionObservationResult(
                "captured_unsafe",
                requirements,
                observation=observation,
                field_evidence=evidence,
                obtained_fields=obtained,
                unavailable_required_fields=unavailable_required,
                unavailable_advisory_fields=unavailable_advisory,
                details="known_noneditable",
                hints=hints,
            )
        final_status: ExecutionObservationStatus = (
            "captured_degraded"
            if unavailable_required or unavailable_advisory
            else "captured"
        )
        return ExecutionObservationResult(
            final_status,
            requirements,
            observation=observation,
            field_evidence=evidence,
            obtained_fields=obtained,
            unavailable_required_fields=unavailable_required,
            unavailable_advisory_fields=unavailable_advisory,
            details=(
                "advisory observation fields degraded"
                if unavailable_advisory
                else (
                    "focus editability unavailable under explicit opt-in"
                    if unavailable_required
                    else ""
                )
            ),
            hints=hints,
        )

    def _capture_legacy_result(
        self,
        *,
        utterance_id: str,
        program_id: str,
        parent_context_id: str,
        after_step_index: int,
        requirements: ObservationRequirements,
        directive_epoch: int,
        completed_monotonic: float,
        generation: int,
        platform: PlatformContextSnapshot,
    ) -> ExecutionObservationResult:
        missing = requirements.groups - platform.obtained_groups
        if missing:
            return ExecutionObservationResult(
                "capture_failed",
                requirements,
                details=(
                    "required observation groups were not obtained: "
                    + ", ".join(sorted(group.value for group in missing))
                ),
                hints=platform.quality.hints,
            )
        unavailable = requirements.legacy_fields & frozenset(
            (
                *platform.quality.unavailable_fields,
                *platform.quality.permission_denied_fields,
            )
        )
        if unavailable:
            return ExecutionObservationResult(
                "capture_failed",
                requirements,
                details=(
                    "required observation fields were unavailable: "
                    + ", ".join(sorted(unavailable))
                ),
                hints=platform.quality.hints,
            )
        observation = ExecutionObservation(
            utterance_id=utterance_id,
            program_id=program_id,
            parent_context_id=parent_context_id,
            observed_after_step_index=after_step_index,
            environment_generation=generation,
            directive_epoch=directive_epoch,
            captured_monotonic=completed_monotonic,
            platform=platform,
            requested_fields=cast(frozenset[str], requirements.legacy_fields),
            requirements=requirements,
        )
        return ExecutionObservationResult(
            "captured",
            requirements,
            observation=observation,
            hints=platform.quality.hints,
        )


def normalize_observation_fields(
    fields: Iterable[str],
) -> frozenset[ObservationField]:
    values = _coerce_names(fields)
    unknown = set(values) - OBSERVATION_FIELDS
    if unknown:
        raise ObservationRequirementsError(
            "unknown observation fields: " + ", ".join(sorted(unknown))
        )
    return cast(frozenset[ObservationField], frozenset(values))


def observation_field_evidence(
    platform: PlatformContextSnapshot,
    requirements: ObservationRequirements,
    *,
    source: ObservationSource,
) -> tuple[ObservationFieldEvidence, ...]:
    """Reconcile every requested exact leaf against group and quality evidence."""

    rows: list[ObservationFieldEvidence] = []
    for field in sorted(
        requirements.required_fields | requirements.advisory_fields
    ):
        if field in requirements.unsupported_advisory_fields:
            status: ObservationFieldStatus = "unavailable"
        elif not OBSERVATION_FIELD_GROUPS[field].issubset(
            platform.obtained_groups
        ):
            status = "unavailable"
        else:
            status = _quality_status(platform, field)
            if status == "available" and not _leaf_value_available(
                platform,
                field,
            ):
                status = "unavailable"
        rows.append(ObservationFieldEvidence(field, status, source))
    return tuple(rows)


def _quality_status(
    platform: PlatformContextSnapshot,
    field: ObservationField,
) -> ObservationFieldStatus:
    names = _quality_names(field)
    directional_names = _directional_quality_names(field)
    quality = platform.quality
    if any(
        name in quality.permission_denied_fields
        for name in (*names, *directional_names)
    ):
        return "permission_denied"
    if any(name in quality.approximate_fields for name in names):
        return "approximate"
    if any(
        name in quality.unavailable_fields
        for name in (*names, *directional_names)
    ):
        return "unavailable"
    return "available"


def _quality_names(field: ObservationField) -> tuple[str, ...]:
    aliases: dict[ObservationField, tuple[str, ...]] = {
        "windows.active_window": (
            "windows.active_window",
            "windows",
        ),
        "windows.active_app": (
            "windows.active_app",
            "windows.app",
            "windows",
        ),
        "focus.owner_window": (
            "focus.owner_window",
            "focus",
        ),
        "focus.element_ref": (
            "focus.element_ref",
            "focus",
        ),
        "focus.role": ("focus.role", "focus"),
        "focus.is_password": ("focus.is_password", "focus"),
        "focus.is_editable": ("focus.is_editable", "focus"),
        "selection.state": (
            "selection.state",
            "selection.is_collapsed",
            "selection",
        ),
        "document.language": (
            "document.language",
            "document.language_id",
            "document",
        ),
        "document.uri_present": (
            "document.uri_present",
            "document.uri",
            "document",
        ),
        "surrounding_text.content": (
            "surrounding_text.content",
            "surrounding_text",
        ),
        "surrounding_text.left_edge": (
            "surrounding_text.left_edge",
            "surrounding_text.before_edge",
            "surrounding_text",
        ),
        "surrounding_text.right_edge": (
            "surrounding_text.right_edge",
            "surrounding_text.after_edge",
            "surrounding_text",
        ),
        "syntax.language": (
            "syntax.language",
            "syntax.programming_language",
            "syntax",
        ),
    }
    return aliases[field]


def _directional_quality_names(
    field: ObservationField,
) -> tuple[str, ...]:
    """Map range failures without treating bounded truncation as an edge loss."""

    if field == "surrounding_text.left_edge":
        return ("surrounding_text.before",)
    if field == "surrounding_text.right_edge":
        return ("surrounding_text.after",)
    return ()


def _leaf_value_available(
    platform: PlatformContextSnapshot,
    field: ObservationField,
) -> bool:
    active = platform.windows.active_info()
    focus = platform.focus
    selection = platform.selection
    document = platform.document
    surrounding = platform.surrounding_text
    syntax = platform.syntax
    if field == "windows.active_window":
        return (
            platform.windows.active_window is not None
            and active is not None
            and platform.foreground_consistent
        )
    if field == "windows.active_app":
        return active is not None and bool(active.app_id or active.app_name)
    if field == "focus.owner_window":
        return focus is not None and focus.owner_window is not None
    if field == "focus.element_ref":
        return focus is not None and focus.element_ref is not None
    if field == "focus.role":
        return focus is not None and focus.role is not None
    if field == "focus.is_password":
        return focus is not None and type(focus.is_password) is bool
    if field == "focus.is_editable":
        return focus is not None and type(focus.is_editable) is bool
    if field == "selection.state":
        return (
            selection is not None and type(selection.is_collapsed) is bool
        )
    if field == "document.language":
        return document is not None and bool(document.language_id)
    if field == "document.uri_present":
        return document is not None
    if field in {
        "surrounding_text.content",
        "surrounding_text.left_edge",
        "surrounding_text.right_edge",
    }:
        return surrounding is not None
    if field == "syntax.language":
        return syntax is not None and bool(syntax.programming_language)
    raise AssertionError(f"unregistered observation field: {field}")


def _groups_for(
    fields: Iterable[ObservationField],
) -> frozenset[CaptureGroup]:
    return frozenset(
        group for field in fields for group in OBSERVATION_FIELD_GROUPS[field]
    )


def _validate_exact_field_set(
    fields: frozenset[ObservationField],
    label: str,
) -> None:
    if not isinstance(fields, frozenset):
        raise TypeError(f"{label} observation fields must be a frozenset")
    unknown = set(fields) - OBSERVATION_FIELDS
    if unknown:
        raise ObservationRequirementsError(
            f"unknown {label} observation fields: "
            + ", ".join(sorted(unknown))
        )


def _coerce_names(fields: Iterable[str]) -> tuple[str, ...]:
    if isinstance(fields, str):
        raise ObservationRequirementsError(
            "observation fields must be an iterable of names"
        )
    values = tuple(fields)
    if not all(isinstance(value, str) for value in values):
        raise ObservationRequirementsError(
            "observation field names must be strings"
        )
    if len(values) != len(set(values)):
        raise ObservationRequirementsError(
            "observation field names must not contain duplicates"
        )
    return values


def _validate_observation_names(fields: frozenset[str]) -> None:
    if not isinstance(fields, frozenset):
        raise TypeError("observation requested_fields must be a frozenset")
    unknown = set(fields) - OBSERVATION_FIELDS - LEGACY_OBSERVATION_FIELDS
    if unknown:
        raise ObservationRequirementsError(
            "unknown observation fields: " + ", ".join(sorted(unknown))
        )


def _failure_details(code: str, details: str) -> str:
    return code if not details else f"{code}: {details}"


__all__ = [
    "LEGACY_OBSERVATION_FIELDS",
    "OBSERVATION_FIELDS",
    "OBSERVATION_FIELD_GROUPS",
    "ExecutionObservation",
    "ExecutionObservationResult",
    "ExecutionObservationService",
    "ExecutionObservationStatus",
    "ObservationField",
    "ObservationFieldEvidence",
    "ObservationFieldRequest",
    "ObservationFieldStatus",
    "ObservationRequirements",
    "ObservationRequirementsError",
    "ObservationSource",
    "normalize_observation_fields",
    "observation_field_evidence",
]
