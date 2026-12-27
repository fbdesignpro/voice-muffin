# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal, TypeAlias, cast

from voice_muffin.commands.model import ProgramExecutionIdentity
from voice_muffin.context.app_rules import (
    PREDICATE_KEYS,
    PredicateContextSource,
    PredicateContextView,
    PredicateKey,
    SelectionPredicateValue,
)
from voice_muffin.context.execution_observation import (
    OBSERVATION_FIELDS,
    ExecutionObservation,
    ExecutionObservationResult,
    ObservationField,
    ObservationFieldEvidence,
    ObservationFieldStatus,
    ObservationRequirements,
    observation_field_evidence,
)
from voice_muffin.context.model import (
    AdjacentEdgeStatus,
    ContextCaptureReceipt,
    ContextQuality,
    ContextSnapshot,
    ElementRef,
    QuoteRole,
    WindowInfo,
    WindowRef,
)
from voice_muffin.platform.base import (
    CaptureGroup,
    PlatformContextSnapshot,
)

FinalTargetReliability: TypeAlias = Literal[
    "reliable",
    "known_password",
    "known_noneditable",
    "insufficient",
    "conflicting",
]
FinalTargetSource: TypeAlias = Literal[
    "endpoint",
    "execution_observation",
]
EffectiveInsertionContextSource: TypeAlias = FinalTargetSource
AdjacentContextSource: TypeAlias = Literal[
    "captured",
    "dictation_continuity",
    "app_rule",
    "unavailable",
]
InsertionCaptureSource: TypeAlias = Literal[
    "fresh", "prefetch", "degraded", "disabled", "execution_observation", "unknown"
]

EFFECTIVE_INSERTION_CONTEXT_MAX_CHARS = 256

_OBJECT_BARRIER_LINE_BREAKS = frozenset({"\r", "\n"})
_DOCUMENT_START_FORMAT_MARK = "\uFEFF"

# Observe-only: focus.is_password is advisory evidence, never a safety
# requirement (see AGENTS.md core design decision).
_SAFETY_FIELDS: frozenset[ObservationField] = frozenset(
    {
        "windows.active_window",
        "focus.owner_window",
        "focus.is_editable",
    }
)
TARGET_SAFETY_FIELDS = _SAFETY_FIELDS
_ADVISORY_FIELDS = cast(
    frozenset[ObservationField],
    frozenset(OBSERVATION_FIELDS) - _SAFETY_FIELDS,
)
_TARGET_PREDICATE_KEYS: frozenset[PredicateKey] = frozenset(
    {
        "app",
        "document_language",
        "document_uri_present",
        "focus_role",
        "focus_editable",
        "selection",
        "syntax_language",
        "surrounding_available",
    }
)


@dataclass(frozen=True)
class FinalTargetEvidence:
    evidence_id: str
    identity: ProgramExecutionIdentity
    source: FinalTargetSource
    active_window: WindowRef
    focus_owner_window: WindowRef | None
    focus_element: ElementRef | None
    password: bool | None
    editable: bool | None
    requested_groups: frozenset[CaptureGroup]
    obtained_groups: frozenset[CaptureGroup]
    foreground_consistent: bool
    field_evidence: tuple[ObservationFieldEvidence, ...]
    reliability: FinalTargetReliability

    def __post_init__(self) -> None:
        if not isinstance(self.evidence_id, str) or not self.evidence_id:
            raise ValueError("final target evidence_id must not be empty")
        if not isinstance(self.identity, ProgramExecutionIdentity):
            raise TypeError(
                "final target identity must be a ProgramExecutionIdentity"
            )
        if self.source not in {"endpoint", "execution_observation"}:
            raise ValueError(f"unsupported final target source: {self.source!r}")
        if not isinstance(self.active_window, WindowRef):
            raise TypeError("final target active_window must be a WindowRef")
        if self.focus_owner_window is not None and not isinstance(
            self.focus_owner_window,
            WindowRef,
        ):
            raise TypeError(
                "final target focus_owner_window must be a WindowRef"
            )
        if self.focus_element is not None and not isinstance(
            self.focus_element,
            ElementRef,
        ):
            raise TypeError("final target focus_element must be an ElementRef")
        for name in ("password", "editable"):
            value = getattr(self, name)
            if value is not None and type(value) is not bool:
                raise TypeError(f"final target {name} must be a boolean")
        if not isinstance(self.requested_groups, frozenset):
            raise TypeError("final target requested_groups must be a frozenset")
        if not isinstance(self.obtained_groups, frozenset):
            raise TypeError("final target obtained_groups must be a frozenset")
        if not self.obtained_groups.issubset(self.requested_groups):
            raise ValueError(
                "final target obtained groups must have been requested"
            )
        if type(self.foreground_consistent) is not bool:
            raise TypeError(
                "final target foreground_consistent must be a boolean"
            )
        if not isinstance(self.field_evidence, tuple) or not all(
            isinstance(value, ObservationFieldEvidence)
            for value in self.field_evidence
        ):
            raise TypeError(
                "final target field evidence must be an immutable tuple"
            )
        if self.reliability not in {
            "reliable",
            "known_password",
            "known_noneditable",
            "insufficient",
            "conflicting",
        }:
            raise ValueError(
                f"unsupported final-target reliability: {self.reliability!r}"
            )
        # Observe-only: password state does not constrain reliability
        # (see AGENTS.md core design decision).
        if self.reliability == "reliable" and (
            self.focus_owner_window != self.active_window
            or self.editable is not True
            or not self.foreground_consistent
        ):
            raise ValueError(
                "reliable final-target evidence needs one coherent editable target"
            )


@dataclass(frozen=True)
class EndpointFinalContext:
    identity: ProgramExecutionIdentity
    target: FinalTargetEvidence
    endpoint_context: ContextSnapshot
    endpoint_capture: ContextCaptureReceipt

    def __post_init__(self) -> None:
        _validate_final_context_identity(
            self.identity,
            self.target,
            self.endpoint_context,
        )
        if self.target.source != "endpoint":
            raise ValueError(
                "endpoint final context needs endpoint target evidence"
            )


@dataclass(frozen=True)
class ObservedFinalContext:
    identity: ProgramExecutionIdentity
    target: FinalTargetEvidence
    endpoint_context: ContextSnapshot
    observation: ExecutionObservation

    def __post_init__(self) -> None:
        _validate_final_context_identity(
            self.identity,
            self.target,
            self.endpoint_context,
        )
        if self.target.source != "execution_observation":
            raise ValueError(
                "observed final context needs observation target evidence"
            )
        if (
            self.observation.utterance_id != self.identity.utterance_id
            or self.observation.program_id != self.identity.program_id
            or self.observation.parent_context_id
            != self.identity.endpoint_context_id
        ):
            raise ValueError(
                "execution observation identity differs from final context"
            )


@dataclass(frozen=True)
class UnavailableFinalContext:
    identity: ProgramExecutionIdentity
    endpoint_context: ContextSnapshot
    reason: str
    failed_required_fields: frozenset[ObservationField]

    def __post_init__(self) -> None:
        if not isinstance(self.identity, ProgramExecutionIdentity):
            raise TypeError(
                "unavailable final context identity must be a "
                "ProgramExecutionIdentity"
            )
        if not isinstance(self.endpoint_context, ContextSnapshot):
            raise TypeError(
                "unavailable final context endpoint must be a ContextSnapshot"
            )
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError(
                "unavailable final context reason must not be empty"
            )
        if not isinstance(self.failed_required_fields, frozenset):
            raise TypeError(
                "failed required observation fields must be a frozenset"
            )
        if not self.failed_required_fields.issubset(_SAFETY_FIELDS):
            raise ValueError(
                "unavailable final context contains non-safety failed fields"
            )


FinalContextView: TypeAlias = (
    EndpointFinalContext | ObservedFinalContext | UnavailableFinalContext
)


@dataclass(frozen=True)
class InsertionCaptureDiagnostics:
    """Original application evidence, retained even when rendering discards it."""

    source: InsertionCaptureSource
    snapshot_id: str
    program_id: str
    target_evidence_id: str
    backend: str
    content_status: ObservationFieldStatus
    left_status: ObservationFieldStatus
    right_status: ObservationFieldStatus
    quality: ContextQuality
    app_rule_applied: bool = False

    def __post_init__(self) -> None:
        if self.source not in {
            "fresh", "prefetch", "degraded", "disabled", "execution_observation", "unknown"
        }:
            raise ValueError("unsupported insertion capture source")
        for name in ("snapshot_id", "program_id", "target_evidence_id", "backend"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"insertion capture {name} must not be empty")
        for name in ("content_status", "left_status", "right_status"):
            if getattr(self, name) not in {
                "available", "unavailable", "permission_denied", "approximate", "not_requested"
            }:
                raise ValueError(f"unsupported insertion capture {name}")
        if not isinstance(self.quality, ContextQuality):
            raise TypeError("insertion capture quality must be ContextQuality")
        if type(self.app_rule_applied) is not bool:
            raise TypeError("insertion capture app rule flag must be boolean")


@dataclass(frozen=True)
class EffectiveInsertionContext:
    """Bounded adjacent text and provenance used only by the pure renderer."""

    identity: ProgramExecutionIdentity
    final_target_evidence_id: str
    left_text: str
    right_text: str
    left_edge: AdjacentEdgeStatus
    right_edge: AdjacentEdgeStatus
    left_object_barrier_applied: bool
    right_object_barrier_applied: bool
    replacing_selection: bool
    source: EffectiveInsertionContextSource
    final_target: FinalTargetEvidence
    left_context_source: AdjacentContextSource = "captured"
    right_context_source: AdjacentContextSource = "captured"
    left_text_reaches_document_start: bool = False
    right_text_reaches_document_end: bool = False
    left_text_truncated: bool = False
    right_text_truncated: bool = False
    selection_text: str = ""
    selection_text_hash: str | None = None
    selection_reliable: bool = False
    capture_diagnostics: InsertionCaptureDiagnostics | None = None
    # Explicit intent belongs to the adjacent quote, not to the whole slice.
    left_quote_role: QuoteRole | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.identity, ProgramExecutionIdentity):
            raise TypeError(
                "effective insertion context identity must be a "
                "ProgramExecutionIdentity"
            )
        if (
            not isinstance(self.final_target_evidence_id, str)
            or not self.final_target_evidence_id
        ):
            raise ValueError(
                "effective insertion context target evidence id must not be empty"
            )
        for name in ("left_text", "right_text"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise TypeError(
                    f"effective insertion context {name} must be a string"
                )
            if len(value) > EFFECTIVE_INSERTION_CONTEXT_MAX_CHARS:
                raise ValueError(
                    f"effective insertion context {name} exceeds the reviewed bound"
                )
        if self.left_quote_role not in {None, "opening", "closing"}:
            raise ValueError("effective insertion context left quote role is invalid")
        if self.left_quote_role is not None and self.left_text[-1:] not in {"\"", "'", "’"}:
            raise ValueError("effective insertion quote intent needs an adjacent quote")
        supported_edges = {
            "document_edge",
            "contiguous",
            "gapped",
            "unknown",
        }
        if self.left_edge not in supported_edges:
            raise ValueError(
                f"unsupported effective left edge: {self.left_edge!r}"
            )
        if self.right_edge not in supported_edges:
            raise ValueError(
                f"unsupported effective right edge: {self.right_edge!r}"
            )
        for name in (
            "left_object_barrier_applied",
            "right_object_barrier_applied",
            "left_text_reaches_document_start",
            "right_text_reaches_document_end",
            "left_text_truncated",
            "right_text_truncated",
            "selection_reliable",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(
                    f"effective insertion context {name} must be a boolean"
                )
        if type(self.replacing_selection) is not bool:
            raise TypeError("replacing_selection must be a boolean")
        if self.source not in {"endpoint", "execution_observation"}:
            raise ValueError(
                f"unsupported effective insertion context source: {self.source!r}"
            )
        supported_context_sources = {
            "captured",
            "dictation_continuity",
            "app_rule",
            "unavailable",
        }
        if self.left_context_source not in supported_context_sources:
            raise ValueError(
                "unsupported effective left context source: "
                f"{self.left_context_source!r}"
            )
        if self.right_context_source not in supported_context_sources:
            raise ValueError(
                "unsupported effective right context source: "
                f"{self.right_context_source!r}"
            )
        if self.right_context_source == "dictation_continuity":
            raise ValueError(
                "dictation continuity cannot infer right context"
            )
        if (
            self.left_context_source == "dictation_continuity"
            and self.left_edge != "contiguous"
        ):
            raise ValueError(
                "dictation continuity left context must be contiguous"
            )
        if not isinstance(self.final_target, FinalTargetEvidence):
            raise TypeError(
                "effective insertion context final_target must be "
                "FinalTargetEvidence"
            )
        diagnostics = self.capture_diagnostics
        if diagnostics is not None:
            if not isinstance(diagnostics, InsertionCaptureDiagnostics):
                raise TypeError("effective capture diagnostics must be typed")
            if (
                diagnostics.program_id != self.identity.program_id
                or diagnostics.snapshot_id != self.identity.endpoint_context_id
                or diagnostics.target_evidence_id != self.final_target_evidence_id
                or (diagnostics.source == "execution_observation")
                != (self.source == "execution_observation")
            ):
                raise ValueError("effective capture diagnostics belong to another context")
        if not isinstance(self.selection_text, str):
            raise TypeError("effective insertion selection text must be a string")
        if self.selection_text_hash is not None and (
            len(self.selection_text_hash) != 64
            or any(
                character not in "0123456789abcdef"
                for character in self.selection_text_hash
            )
        ):
            raise ValueError("effective insertion selection hash must be SHA-256")


def build_final_context(
    identity: ProgramExecutionIdentity,
    endpoint_context: ContextSnapshot,
    endpoint_capture: ContextCaptureReceipt,
    *,
    had_preceding_effects: bool,
    observation: ExecutionObservation | ExecutionObservationResult | None = None,
    allow_unknown_editability: bool = False,
) -> FinalContextView:
    """Select exactly one authoritative target source without stale mixing."""

    _validate_endpoint_basis(identity, endpoint_context, endpoint_capture)
    if type(had_preceding_effects) is not bool:
        raise TypeError("had_preceding_effects must be a boolean")
    if type(allow_unknown_editability) is not bool:
        raise TypeError("allow_unknown_editability must be a boolean")

    if had_preceding_effects:
        result = (
            observation
            if isinstance(observation, ExecutionObservationResult)
            else None
        )
        observed = (
            result.observation
            if result is not None
            else (
                observation
                if isinstance(observation, ExecutionObservation)
                else None
            )
        )
        if observed is None:
            reason = (
                f"execution_observation_{result.status}"
                if result is not None
                else "execution_observation_required"
            )
            failed = (
                result.unavailable_required_fields
                if result is not None
                else _SAFETY_FIELDS
            )
            return UnavailableFinalContext(
                identity,
                endpoint_context,
                reason,
                failed,
            )
        _validate_observation_identity(identity, observed)
        requirements = (
            observed.requirements
            or (
                result.requirements
                if result is not None
                else ObservationRequirements()
            )
        )
        evidence = (
            observed.field_evidence
            or (
                result.field_evidence
                if result is not None
                else ()
            )
        )
        if not evidence and requirements.fields:
            evidence = observation_field_evidence(
                observed.platform,
                requirements,
                source="execution_observation",
            )
        return _observed_final_context(
            identity,
            endpoint_context,
            observed,
            requirements,
            evidence,
            allow_unknown_editability=allow_unknown_editability,
        )

    if observation is not None:
        raise ValueError(
            "a no-effect final context cannot also select a fresh execution "
            "observation"
        )
    platform = endpoint_platform_snapshot(
        endpoint_context,
        endpoint_capture,
    )
    requirements = ObservationRequirements(
        required_fields=_SAFETY_FIELDS,
        advisory_fields=_ADVISORY_FIELDS,
        required_groups=frozenset(
            {CaptureGroup.WINDOWS, CaptureGroup.FOCUS}
        ),
        advisory_only_groups=(
            frozenset(endpoint_capture.requested_groups)
            - {CaptureGroup.WINDOWS, CaptureGroup.FOCUS}
        ),
    )
    evidence = observation_field_evidence(
        platform,
        requirements,
        source="endpoint",
    )
    return _endpoint_final_context(
        identity,
        endpoint_context,
        endpoint_capture,
        platform,
        requirements,
        evidence,
        allow_unknown_editability=allow_unknown_editability,
    )


def derive_effective_insertion_context(
    context: EndpointFinalContext | ObservedFinalContext,
    *,
    max_adjacent_chars: int = EFFECTIVE_INSERTION_CONTEXT_MAX_CHARS,
) -> EffectiveInsertionContext:
    """Project one final context into bounded, independently qualified edges."""

    if not isinstance(context, EndpointFinalContext | ObservedFinalContext):
        raise TypeError(
            "effective insertion context requires an available final context"
        )
    if (
        not isinstance(max_adjacent_chars, int)
        or isinstance(max_adjacent_chars, bool)
    ):
        raise TypeError("max_adjacent_chars must be an integer")
    if (
        max_adjacent_chars <= 0
        or max_adjacent_chars > EFFECTIVE_INSERTION_CONTEXT_MAX_CHARS
    ):
        raise ValueError(
            "max_adjacent_chars must be within the reviewed positive bound"
        )

    platform = (
        context.observation.platform
        if isinstance(context, ObservedFinalContext)
        else endpoint_platform_snapshot(
            context.endpoint_context,
            context.endpoint_capture,
        )
    )
    statuses = {
        evidence.field: evidence.status
        for evidence in context.target.field_evidence
    }
    capture_text_requested = CaptureGroup.TEXT in context.target.requested_groups
    # Freeze the selected capture before projection or continuity replaces either
    # renderer boundary; later diagnostics must not borrow another snapshot.
    capture_diagnostics = InsertionCaptureDiagnostics(
        source=(
            "execution_observation"
            if isinstance(context, ObservedFinalContext)
            else context.endpoint_capture.source or "unknown"
        ),
        snapshot_id=context.endpoint_context.snapshot_id,
        program_id=context.identity.program_id,
        target_evidence_id=context.target.evidence_id,
        backend=platform.platform.backend or "unknown",
        content_status=(
            statuses.get("surrounding_text.content", "not_requested")
            if capture_text_requested else "not_requested"
        ),
        left_status=(
            statuses.get("surrounding_text.left_edge", "not_requested")
            if capture_text_requested else "not_requested"
        ),
        right_status=(
            statuses.get("surrounding_text.right_edge", "not_requested")
            if capture_text_requested else "not_requested"
        ),
        quality=platform.quality,
        app_rule_applied=(
            platform.focus is not None
            and platform.focus.text_entry_mode == "replace_entire_target"
        ),
    )
    selection = platform.selection
    focus = platform.focus
    if (
        focus is not None
        and focus.text_entry_mode == "replace_entire_target"
    ):
        # App adjudication proves that keyboard input replaces this focused
        # target; do not mistake provider cell text for caret-adjacent text.
        return EffectiveInsertionContext(
            identity=context.identity,
            final_target_evidence_id=context.target.evidence_id,
            left_text="",
            right_text="",
            left_edge="document_edge",
            right_edge="document_edge",
            left_object_barrier_applied=False,
            right_object_barrier_applied=False,
            replacing_selection=(
                selection is not None
                and selection.is_collapsed is False
            ),
            source=context.target.source,
            final_target=context.target,
            left_context_source="app_rule",
            right_context_source="app_rule",
            left_text_reaches_document_start=True,
            right_text_reaches_document_end=True,
            left_text_truncated=False,
            right_text_truncated=False,
            selection_text=(
                "" if selection is None or selection.text is None else selection.text
            ),
            selection_text_hash=(
                None if selection is None else selection.text_hash
            ),
            selection_reliable=_selection_is_reliable(selection, platform),
            capture_diagnostics=capture_diagnostics,
        )
    surrounding = platform.surrounding_text
    content_available = (
        surrounding is not None
        and statuses.get("surrounding_text.content") == "available"
    )
    left_available = (
        statuses.get("surrounding_text.left_edge") == "available"
    )
    right_available = (
        statuses.get("surrounding_text.right_edge") == "available"
    )
    left_object_barrier_applied = False
    right_object_barrier_applied = False
    left_text_reaches_document_start = False
    right_text_reaches_document_end = False
    left_text_truncated = False
    right_text_truncated = False
    if content_available:
        assert surrounding is not None
        left_text = surrounding.before[-max_adjacent_chars:]
        left_text_truncated = (
            surrounding.before_truncated
            or len(surrounding.before) > max_adjacent_chars
        )
        left_edge = _qualified_adjacent_edge(
            surrounding.before_edge,
            statuses.get("surrounding_text.left_edge"),
        )
        if left_edge == "contiguous":
            (
                left_text,
                left_edge,
                left_object_barrier_applied,
            ) = _project_object_barrier(left_text, side="left")
        left_text_reaches_document_start = (
            left_available
            and not surrounding.before_truncated
            and len(surrounding.before) <= max_adjacent_chars
            and not left_object_barrier_applied
        )
        if (
            left_text_reaches_document_start
            and left_edge == "contiguous"
            and left_text.startswith(_DOCUMENT_START_FORMAT_MARK)
        ):
            # Some text providers expose U+FEFF as a leading format sentinel.
            # Ignore it only when a complete contiguous slice proves document start.
            left_text = left_text.lstrip(_DOCUMENT_START_FORMAT_MARK)
            if not left_text:
                left_edge = "document_edge"
        left_context_source: AdjacentContextSource = (
            "captured"
            if captured_left_context_available(platform, statuses)
            else "unavailable"
        )
    else:
        left_text = ""
        left_edge = "unknown"
        left_context_source = "unavailable"

    if content_available:
        assert surrounding is not None
        right_text = surrounding.after[:max_adjacent_chars]
        right_text_truncated = (
            surrounding.after_truncated
            or len(surrounding.after) > max_adjacent_chars
        )
        right_edge = _qualified_adjacent_edge(
            surrounding.after_edge,
            statuses.get("surrounding_text.right_edge"),
        )
        if right_edge == "contiguous":
            (
                right_text,
                right_edge,
                right_object_barrier_applied,
            ) = _project_object_barrier(right_text, side="right")
        right_text_reaches_document_end = (
            right_available
            and not surrounding.after_truncated
            and len(surrounding.after) <= max_adjacent_chars
            and not right_object_barrier_applied
        )
        right_context_source: AdjacentContextSource = (
            "captured" if right_available else "unavailable"
        )
    else:
        right_text = ""
        right_edge = "unknown"
        right_context_source = "unavailable"

    return EffectiveInsertionContext(
        identity=context.identity,
        final_target_evidence_id=context.target.evidence_id,
        left_text=left_text,
        right_text=right_text,
        left_edge=left_edge,
        right_edge=right_edge,
        left_object_barrier_applied=left_object_barrier_applied,
        right_object_barrier_applied=right_object_barrier_applied,
        replacing_selection=(
            selection is not None and selection.is_collapsed is False
        ),
        source=context.target.source,
        final_target=context.target,
        left_context_source=left_context_source,
        right_context_source=right_context_source,
        left_text_reaches_document_start=(
            left_text_reaches_document_start
        ),
        right_text_reaches_document_end=right_text_reaches_document_end,
        left_text_truncated=left_text_truncated,
        right_text_truncated=right_text_truncated,
        selection_text=(
            "" if selection is None or selection.text is None else selection.text
        ),
        selection_text_hash=(
            None if selection is None else selection.text_hash
        ),
        selection_reliable=_selection_is_reliable(selection, platform),
        capture_diagnostics=capture_diagnostics,
    )


def _selection_is_reliable(
    selection: object,
    platform: PlatformContextSnapshot,
) -> bool:
    """Require one complete caret/selection that agrees with surrounding text."""

    from voice_muffin.context.model import SelectionContext

    if (
        not isinstance(selection, SelectionContext)
        or selection.is_collapsed is None
        or selection.text is None
        or selection.text_truncated
    ):
        return False
    if selection.is_collapsed:
        return selection.text == ""
    surrounding = platform.surrounding_text
    return (
        bool(selection.text)
        and selection.text_hash is not None
        and surrounding is not None
        and surrounding.selected == selection.text
    )


def _project_object_barrier(
    text: str,
    *,
    side: Literal["left", "right"],
) -> tuple[str, AdjacentEdgeStatus, bool]:
    marker_index = (
        text.rfind("\uFFFC")
        if side == "left"
        else text.find("\uFFFC")
    )
    if marker_index < 0:
        return text, "contiguous", False

    retained = (
        text[marker_index + 1 :]
        if side == "left"
        else text[:marker_index]
    )
    if all(
        character in _OBJECT_BARRIER_LINE_BREAKS
        for character in retained
    ):
        return "", "document_edge", True
    return retained, "contiguous", True


def _qualified_adjacent_edge(
    edge: AdjacentEdgeStatus,
    evidence_status: str | None,
) -> AdjacentEdgeStatus:
    if evidence_status != "available":
        return "unknown"
    return edge


def final_context_active_window(context: FinalContextView) -> WindowInfo | None:
    """The final target's foreground window, when its evidence names one.

    Mirrors `final_context_predicate_view`: an observation's window after
    effects, the endpoint's otherwise, and nothing without app evidence.
    """

    if isinstance(context, UnavailableFinalContext):
        return None
    statuses = {value.field: value.status for value in context.target.field_evidence}
    if statuses.get("windows.active_app") != "available":
        return None
    if isinstance(context, ObservedFinalContext):
        platform = context.observation.platform
    else:
        platform = endpoint_platform_snapshot(
            context.endpoint_context, context.endpoint_capture
        )
    return platform.windows.active_info()


def final_context_predicate_view(
    context: FinalContextView,
    *,
    source: PredicateContextSource | None = None,
) -> PredicateContextView:
    """Project one declared predicate layer from the selected context branch."""

    endpoint = context.endpoint_context
    selected_source: PredicateContextSource
    if source is None:
        selected_source = (
            "execution_observation"
            if isinstance(context, ObservedFinalContext)
            else "endpoint"
        )
    else:
        selected_source = source
    if isinstance(context, UnavailableFinalContext):
        return _target_independent_view(endpoint, selected_source)
    if selected_source == "execution_observation":
        if not isinstance(context, ObservedFinalContext):
            return _target_independent_view(endpoint, selected_source)
        return _predicate_view(
            context.observation.platform,
            context.target.field_evidence,
            endpoint=endpoint,
            source=selected_source,
        )
    if isinstance(context, ObservedFinalContext):
        # After effects, endpoint target facts are stale.  Locale/profile remain
        # transaction facts and are the only permitted layer-4 inputs.
        return _target_independent_view(endpoint, selected_source)
    return _predicate_view(
        endpoint_platform_snapshot(
            endpoint,
            context.endpoint_capture,
        ),
        context.target.field_evidence,
        endpoint=endpoint,
        source=selected_source,
    )


def _endpoint_final_context(
    identity: ProgramExecutionIdentity,
    endpoint: ContextSnapshot,
    receipt: ContextCaptureReceipt,
    platform: PlatformContextSnapshot,
    requirements: ObservationRequirements,
    evidence: tuple[ObservationFieldEvidence, ...],
    *,
    allow_unknown_editability: bool,
) -> FinalContextView:
    target_or_failure = _target_evidence(
        identity,
        platform,
        requirements,
        evidence,
        source="endpoint",
        basis_id=receipt.snapshot_id,
        allow_unknown_editability=allow_unknown_editability,
    )
    if isinstance(target_or_failure, tuple):
        reason, failed = target_or_failure
        return UnavailableFinalContext(identity, endpoint, reason, failed)
    return EndpointFinalContext(
        identity,
        target_or_failure,
        endpoint,
        receipt,
    )


def _observed_final_context(
    identity: ProgramExecutionIdentity,
    endpoint: ContextSnapshot,
    observation: ExecutionObservation,
    requirements: ObservationRequirements,
    evidence: tuple[ObservationFieldEvidence, ...],
    *,
    allow_unknown_editability: bool,
) -> FinalContextView:
    target_or_failure = _target_evidence(
        identity,
        observation.platform,
        requirements,
        evidence,
        source="execution_observation",
        basis_id=(
            f"{observation.parent_context_id}:"
            f"{observation.environment_generation}:"
            f"{observation.observed_after_step_index}:"
            f"{observation.captured_monotonic:.9f}"
        ),
        allow_unknown_editability=allow_unknown_editability,
    )
    if isinstance(target_or_failure, tuple):
        reason, failed = target_or_failure
        return UnavailableFinalContext(identity, endpoint, reason, failed)
    return ObservedFinalContext(
        identity,
        target_or_failure,
        endpoint,
        observation,
    )


def _target_evidence(
    identity: ProgramExecutionIdentity,
    platform: PlatformContextSnapshot,
    requirements: ObservationRequirements,
    evidence: tuple[ObservationFieldEvidence, ...],
    *,
    source: FinalTargetSource,
    basis_id: str,
    allow_unknown_editability: bool,
) -> FinalTargetEvidence | tuple[str, frozenset[ObservationField]]:
    statuses = {value.field: value.status for value in evidence}
    reliability = classify_target_reliability(
        platform,
        statuses,
        allow_unknown_editability=allow_unknown_editability,
    )
    if isinstance(reliability, tuple):
        return reliability
    active = platform.windows.active_window
    assert active is not None
    focus = platform.focus
    owner = None if focus is None else focus.owner_window
    password = None if focus is None else focus.is_password
    editable = None if focus is None else focus.is_editable
    focus_element = None if focus is None else focus.element_ref

    return FinalTargetEvidence(
        evidence_id=_target_evidence_id(identity, source, basis_id),
        identity=identity,
        source=source,
        active_window=active,
        focus_owner_window=owner,
        focus_element=focus_element,
        password=password,
        editable=editable,
        requested_groups=requirements.groups,
        obtained_groups=platform.obtained_groups & requirements.groups,
        foreground_consistent=platform.foreground_consistent,
        field_evidence=evidence,
        reliability=reliability,
    )


def classify_target_reliability(
    platform: PlatformContextSnapshot,
    statuses: Mapping[ObservationField, ObservationFieldStatus],
    *,
    allow_unknown_editability: bool,
) -> FinalTargetReliability | tuple[str, frozenset[ObservationField]]:
    """Classify one target's safety evidence, or name why it is unavailable.

    Shared by final-target selection and the context-status classifier so the
    status display cannot disagree with what text insertion will accept.
    """

    missing = frozenset(
        field
        for field in _SAFETY_FIELDS
        if statuses.get(field) != "available"
    )
    active = platform.windows.active_window
    active_info = platform.windows.active_info()
    if (
        active is None
        or active_info is None
        or statuses.get("windows.active_window") != "available"
        or not platform.foreground_consistent
    ):
        return (
            "reliable_active_window_unavailable",
            missing | frozenset({"windows.active_window"}),
        )

    focus = platform.focus
    owner = None if focus is None else focus.owner_window
    editable = None if focus is None else focus.is_editable

    if owner is not None and owner != active:
        return "conflicting"
    if statuses.get("focus.owner_window") != "available" or owner is None:
        return (
            "focus_owner_unavailable",
            missing | frozenset({"focus.owner_window"}),
        )
    # Observe-only: password evidence is recorded on the final target but
    # never gates reliability (see AGENTS.md core design decision).
    if statuses.get("focus.is_editable") == "available" and editable is False:
        return "known_noneditable"
    if statuses.get("focus.is_editable") == "available" and editable is True:
        return "reliable"
    if allow_unknown_editability and missing == frozenset({"focus.is_editable"}):
        return "insufficient"
    return (
        "editability_evidence_unavailable",
        missing | frozenset({"focus.is_editable"}),
    )


def captured_left_context_available(
    platform: PlatformContextSnapshot,
    statuses: Mapping[ObservationField, ObservationFieldStatus],
) -> bool:
    """Whether the renderer would take its left boundary from captured text.

    App-rule targets replace provider text, so they never count as captured.
    """

    focus = platform.focus
    if focus is not None and focus.text_entry_mode == "replace_entire_target":
        return False
    return (
        platform.surrounding_text is not None
        and statuses.get("surrounding_text.content") == "available"
        and statuses.get("surrounding_text.left_edge") == "available"
    )


def _predicate_view(
    platform: PlatformContextSnapshot,
    evidence: tuple[ObservationFieldEvidence, ...],
    *,
    endpoint: ContextSnapshot,
    source: PredicateContextSource,
) -> PredicateContextView:
    statuses = {value.field: value.status for value in evidence}
    unavailable: set[PredicateKey] = set()

    def available(key: PredicateKey, field: ObservationField) -> bool:
        if statuses.get(field) != "available":
            unavailable.add(key)
            return False
        return True

    active = platform.windows.active_info()
    app = (
        (active.app_id or active.app_name)
        if active is not None and available("app", "windows.active_app")
        else None
    )
    document = platform.document
    document_language = (
        document.language_id
        if document is not None
        and available("document_language", "document.language")
        else None
    )
    document_uri_present = (
        document.uri is not None
        if document is not None
        and available("document_uri_present", "document.uri_present")
        else None
    )
    focus = platform.focus
    focus_role = (
        focus.role
        if focus is not None and available("focus_role", "focus.role")
        else None
    )
    focus_editable = (
        focus.is_editable
        if focus is not None
        and available("focus_editable", "focus.is_editable")
        else None
    )
    selection_context = platform.selection
    selection: SelectionPredicateValue | None = None
    if (
        selection_context is not None
        and available("selection", "selection.state")
    ):
        selection = (
            "collapsed"
            if selection_context.is_collapsed is True
            else "noncollapsed"
        )
    syntax = platform.syntax
    syntax_language = (
        syntax.programming_language
        if syntax is not None
        and available("syntax_language", "syntax.language")
        else None
    )
    surrounding_available = None
    surrounding_fields: tuple[ObservationField, ...] = (
        "surrounding_text.content",
        "surrounding_text.left_edge",
        "surrounding_text.right_edge",
    )
    if all(
        available("surrounding_available", field)
        for field in surrounding_fields
    ):
        surrounding_available = platform.surrounding_text is not None
    return PredicateContextView(
        source=source,
        app=app,
        document_language=document_language,
        document_uri_present=document_uri_present,
        focus_role=focus_role,
        focus_editable=focus_editable,
        selection=selection,
        syntax_language=syntax_language,
        surrounding_available=surrounding_available,
        profile_id=endpoint.voice_muffin.active_profile_id,
        locale=endpoint.voice_muffin.locale,
        unavailable_fields=frozenset(unavailable),
    )


def _target_independent_view(
    endpoint: ContextSnapshot,
    source: PredicateContextSource,
) -> PredicateContextView:
    unavailable = cast(
        frozenset[PredicateKey],
        frozenset(
            key
            for key in PREDICATE_KEYS
            if key not in {"profile_id", "locale"}
        ),
    )
    return PredicateContextView(
        source=source,
        profile_id=endpoint.voice_muffin.active_profile_id,
        locale=endpoint.voice_muffin.locale,
        unavailable_fields=unavailable,
    )


def endpoint_platform_snapshot(
    endpoint: ContextSnapshot,
    receipt: ContextCaptureReceipt,
) -> PlatformContextSnapshot:
    """Rejoin an endpoint snapshot with its receipt's group and foreground evidence."""

    return PlatformContextSnapshot(
        platform=endpoint.platform,
        windows=endpoint.windows,
        focus=endpoint.focus,
        selection=endpoint.selection,
        document=endpoint.document,
        surrounding_text=endpoint.surrounding_text,
        syntax=endpoint.syntax,
        capabilities=endpoint.capabilities,
        quality=endpoint.quality,
        obtained_groups=receipt.obtained_groups,
        foreground_consistent=receipt.foreground_consistent,
        capture_duration_ms=endpoint.capture_duration_ms,
    )


def _validate_endpoint_basis(
    identity: ProgramExecutionIdentity,
    endpoint: ContextSnapshot,
    receipt: ContextCaptureReceipt,
) -> None:
    if not isinstance(identity, ProgramExecutionIdentity):
        raise TypeError("final context identity must be a ProgramExecutionIdentity")
    if not isinstance(endpoint, ContextSnapshot):
        raise TypeError("final context endpoint must be a ContextSnapshot")
    if not isinstance(receipt, ContextCaptureReceipt):
        raise TypeError(
            "final context endpoint capture must be a ContextCaptureReceipt"
        )
    if (
        endpoint.utterance_id != identity.utterance_id
        or endpoint.snapshot_id != identity.endpoint_context_id
        or endpoint.environment_generation != identity.endpoint_generation
    ):
        raise ValueError("endpoint context identity differs from final context")
    if (
        receipt.snapshot_id != endpoint.snapshot_id
        or receipt.environment_generation
        != endpoint.environment_generation
        or receipt.active_window != endpoint.windows.active_window
    ):
        raise ValueError(
            "endpoint capture receipt differs from final context endpoint"
        )


def _validate_observation_identity(
    identity: ProgramExecutionIdentity,
    observation: ExecutionObservation,
) -> None:
    if (
        observation.utterance_id != identity.utterance_id
        or observation.program_id != identity.program_id
        or observation.parent_context_id != identity.endpoint_context_id
    ):
        raise ValueError(
            "execution observation identity differs from selected program"
        )


def _validate_final_context_identity(
    identity: ProgramExecutionIdentity,
    target: FinalTargetEvidence,
    endpoint: ContextSnapshot,
) -> None:
    if target.identity is not identity:
        raise ValueError(
            "final target must carry the selected identity object"
        )
    if (
        endpoint.utterance_id != identity.utterance_id
        or endpoint.snapshot_id != identity.endpoint_context_id
        or endpoint.environment_generation != identity.endpoint_generation
    ):
        raise ValueError(
            "final context endpoint differs from selected identity"
        )


def _target_evidence_id(
    identity: ProgramExecutionIdentity,
    source: FinalTargetSource,
    basis_id: str,
) -> str:
    material = "\0".join(
        (
            identity.utterance_id,
            identity.program_id,
            identity.candidate_id,
            identity.endpoint_context_id,
            str(identity.endpoint_generation),
            source,
            basis_id,
        )
    ).encode("utf-8")
    digest = sha256(b"voice-muffin.m17.target\0" + material).hexdigest()
    return f"target:{digest[:32]}"


__all__ = [
    "EFFECTIVE_INSERTION_CONTEXT_MAX_CHARS",
    "TARGET_SAFETY_FIELDS",
    "AdjacentContextSource",
    "EffectiveInsertionContext",
    "EffectiveInsertionContextSource",
    "EndpointFinalContext",
    "FinalContextView",
    "FinalTargetEvidence",
    "FinalTargetReliability",
    "FinalTargetSource",
    "InsertionCaptureDiagnostics",
    "InsertionCaptureSource",
    "ObservedFinalContext",
    "UnavailableFinalContext",
    "build_final_context",
    "captured_left_context_available",
    "classify_target_reliability",
    "derive_effective_insertion_context",
    "endpoint_platform_snapshot",
    "final_context_active_window",
    "final_context_predicate_view",
]
