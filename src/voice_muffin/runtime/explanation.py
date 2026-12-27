# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import queue
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, cast

from voice_muffin.commands.model import InterpretationRepair, ResolvedWindowTarget
from voice_muffin.context.model import ContextHint
from voice_muffin.recognition.model import RecognitionTextTrace
from voice_muffin.runtime.context_diagnostics import capture_diagnostic_fields
from voice_muffin.runtime.context_status import what_works
from voice_muffin.runtime.events import (
    ApplicationInteractionEvent,
    ApplicationSwitchResolved,
    CommandMatched,
    CommandProgramAdmission,
    CommandProgramOutcome,
    CommandProgramResolved,
    CommandProgramStepOutcome,
    CommandRejected,
    ContextCaptured,
    ContextStatusChanged,
    CorrectionLearningUpdated,
    CorrectionNotice,
    CorrectionOffered,
    CorrectionPicksChanged,
    CorrectionRecognitionResolved,
    CorrectionResolved,
    DictationContinuity,
    EffectiveInsertionContextResolved,
    ExecutionObservationCaptured,
    FormattingDisputeResolved,
    GridEvent,
    LastDictationRecorded,
    LexiconChanged,
    LexiconPersistenceFailed,
    LexiconProposalDiscarded,
    MicStateChanged,
    MixedTextConsumed,
    MixedTextQuarantineChanged,
    PlanExecuted,
    PreviousDictationCommandResolved,
    ProgramTerminalStage,
    QualityCommandFallbackResolved,
    QualityRecognitionResolved,
    QualityRecognitionSuppressed,
    RecognitionArbitrated,
    RuntimeEvent,
    ShowModeChanged,
    ShowRecognitionResolved,
    ShowTargetsChanged,
    ShowTransitionRefused,
    TextTargetResolutionObserved,
    UtteranceOutcome,
    UtteranceRecognized,
    UtteranceStatus,
    UtteranceTimingLedger,
)
from voice_muffin.runtime.text_target_diagnostics import text_target_diagnostic_fields

if TYPE_CHECKING:
    from voice_muffin.runtime.explanation_gui import GuiExplanation

ExplanationLayer: TypeAlias = Literal[
    "audio",
    "context",
    "recognition",
    "arbitration",
    "routing",
    "formatting",
    "dictation",
    "effects",
    "state",
    "outcome",
    "timing",
]
ExplanationLevel: TypeAlias = Literal["decision", "detail", "diagnostic"]
EntryOutcome: TypeAlias = Literal["ok", "refused", "failed", "skipped", "info"]

EXPLANATION_LAYERS: tuple[ExplanationLayer, ...] = (
    "audio",
    "context",
    "recognition",
    "arbitration",
    "routing",
    "formatting",
    "dictation",
    "effects",
    "state",
    "outcome",
    "timing",
)
# The timing ledger observes the pipeline rather than being a stage of it, so
# an utterance without one (a synthetic or pre-ledger record) has no stage gap.
_STAGE_LAYERS: tuple[ExplanationLayer, ...] = tuple(
    layer for layer in EXPLANATION_LAYERS if layer != "timing"
)
EXPLANATION_LEVELS: tuple[ExplanationLevel, ...] = (
    "decision",
    "detail",
    "diagnostic",
)
ENTRY_OUTCOMES: tuple[EntryOutcome, ...] = (
    "ok",
    "refused",
    "failed",
    "skipped",
    "info",
)


@dataclass(frozen=True)
class ExplanationEntry:
    layer: ExplanationLayer
    level: ExplanationLevel
    code: str
    outcome: EntryOutcome
    reason: str | None
    fields: tuple[tuple[str, str], ...]
    group: str | None
    source_event: str
    sequence: int
    late: bool = False

    def __post_init__(self) -> None:
        if self.layer not in EXPLANATION_LAYERS:
            raise ValueError(f"unsupported explanation layer: {self.layer!r}")
        if self.level not in EXPLANATION_LEVELS:
            raise ValueError(f"unsupported explanation level: {self.level!r}")
        if self.outcome not in ENTRY_OUTCOMES:
            raise ValueError(f"unsupported explanation outcome: {self.outcome!r}")
        if (
            not isinstance(self.code, str)
            or not self.code
            or not isinstance(self.source_event, str)
            or not self.source_event
        ):
            raise ValueError("explanation entry code and source event are required")
        if (
            not isinstance(self.sequence, int)
            or isinstance(self.sequence, bool)
            or self.sequence < 0
        ):
            raise ValueError("explanation entry sequence must be non-negative")
        if not isinstance(self.fields, tuple) or not all(
            isinstance(item, tuple)
            and len(item) == 2
            and all(isinstance(value, str) for value in item)
            for item in self.fields
        ):
            raise TypeError("explanation fields must be immutable string pairs")

    def field(self, name: str) -> str | None:
        return next(
            (value for field_name, value in self.fields if field_name == name),
            None,
        )


@dataclass(frozen=True)
class UtteranceExplanation:
    utterance_id: str
    entries: tuple[ExplanationEntry, ...]
    terminal_status: UtteranceStatus | None
    terminal_stage: ProgramTerminalStage | None
    primary_failure_reason: str | None
    secondary_failure_reason: str | None
    gap_layers: tuple[ExplanationLayer, ...]
    truncated: bool
    projection_errors: int
    terminal_text: str | None = None
    terminal_text_length: int = 0
    terminal_snapshot_id: str | None = None
    terminal_total_ops: int = 0
    collection_gaps: tuple[str, ...] = ()
    event_count: int = 0
    revision: int = 0
    diagnostic_only_revision: bool = False

    def __post_init__(self) -> None:
        if (
            not isinstance(self.revision, int)
            or isinstance(self.revision, bool)
            or self.revision < 0
        ):
            raise ValueError("explanation revision must be non-negative")
        if type(self.diagnostic_only_revision) is not bool:
            raise TypeError(
                "diagnostic_only_revision must be a boolean"
            )

    @property
    def finalized(self) -> bool:
        return self.terminal_status is not None

    def render_concise(
        self,
        *,
        layers: frozenset[ExplanationLayer] | None = None,
    ) -> str:
        from voice_muffin.runtime.explanation_render import render_concise

        return render_concise(self, layers=layers)

    def render_detailed(
        self,
        *,
        layers: frozenset[ExplanationLayer] | None = None,
        levels: frozenset[ExplanationLevel] | None = None,
    ) -> str:
        from voice_muffin.runtime.explanation_render import render_detailed

        return render_detailed(self, layers=layers, levels=levels)

    def to_json(
        self,
        *,
        layers: frozenset[ExplanationLayer] | None = None,
        levels: frozenset[ExplanationLevel] | None = None,
        indent: int | None = 2,
    ) -> str:
        from voice_muffin.runtime.explanation_render import to_json

        return to_json(self, layers=layers, levels=levels, indent=indent)

    def to_gui(self) -> GuiExplanation:
        from voice_muffin.runtime.explanation_gui import (
            build_gui_explanation,
        )

        return build_gui_explanation(self)

    def render_gui(self) -> str:
        from voice_muffin.runtime.explanation_gui import render_gui

        return render_gui(self.to_gui())


@dataclass(frozen=True)
class ExplanationCollectorDiagnostics:
    events_submitted: int = 0
    events_processed: int = 0
    queue_high_water_mark: int = 0
    queue_overflow_drops: int = 0
    evicted_event_drops: int = 0
    projection_errors: int = 0
    shutdown_undrained_events: int = 0
    empty_utterance_id_drops: int = 0


@dataclass(frozen=True)
class _EntryDraft:
    layer: ExplanationLayer
    level: ExplanationLevel
    code: str
    outcome: EntryOutcome
    reason: str | None = None
    fields: tuple[tuple[str, str], ...] = ()
    group: str | None = None


def _value(value: object) -> str:
    if isinstance(value, Enum):
        return str(value.value)
    if value is None:
        return "unavailable"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _fields(**values: object) -> tuple[tuple[str, str], ...]:
    return tuple((name, _value(value)) for name, value in values.items())


def _hint_fields(hint: ContextHint) -> tuple[tuple[str, str], ...]:
    """A hint's evidence; its application's note is shown exactly as written."""

    fields = _fields(
        hint_id=hint.id,
        severity=hint.severity,
        rule_id=hint.rule_id or "none",
        app_name=hint.app_name,
        application_id=hint.application_id or "none",
        application_label=hint.application_label or "none",
    )
    if hint.application_note:
        fields += _fields(application_note=hint.application_note)
    return fields


def _joined(values: object) -> str:
    if not isinstance(values, tuple | list | frozenset | set):
        return _value(values)
    return ",".join(_value(value) for value in values) or "none"


def _status_outcome(status: str) -> EntryOutcome:
    if status in {
        "success",
        "selected",
        "admitted",
        "captured",
        "captured_degraded",
        "complete",
        "completed",
        "transcribed",
    }:
        return "ok"
    if status in {
        "rejected",
        "unmatched",
        "mic_asleep",
        "no_action",
        "recognition_ambiguous",
        "recognition_context_stale",
        "program_rejected",
        "cancelled",
        "not_started_after_failure",
    }:
        return "refused"
    if status in {
        "partial_failure",
        "internal_error",
        "error",
        "failed",
        "provider_error",
        "capture_failed",
        "timeout",
        "stale",
        "overflow",
        "deadline_exceeded",
        "recognizer_error",
        "source_overloaded",
    }:
        return "failed"
    if status in {
        "disabled",
        "not_permitted",
        "stopped",
        "no_text",
        "no_speech",
    }:
        return "skipped"
    return "info"


def _trace_fields(trace: RecognitionTextTrace) -> tuple[tuple[str, str], ...]:
    if trace.redacted:
        return _fields(
            raw=f"<redacted, length {trace.raw_length}>",
            canonical=f"<redacted, length {trace.canonical_length}>",
            published=f"<redacted, length {trace.published_length}>",
            casing_edits=(
                f"{trace.casing_repair_count} token changes, values redacted"
            ),
            casing_repair_count=trace.casing_repair_count,
            text_redacted=True,
        )
    edits = "; ".join(
        (
            f'token {repair.token_index} "{repair.before}" -> '
            f'"{repair.after}"'
        )
        for repair in trace.casing_repairs
    )
    fields = _fields(
        raw=trace.raw_text,
        canonical=trace.canonical_text,
        published=trace.published_text,
        casing_edits=edits or "none",
        casing_repair_count=trace.casing_repair_count,
        text_redacted=False,
    )
    candidate = trace.positional_case_candidate
    if candidate is None:
        return fields
    return fields + _fields(
        positional_case_candidate=(
            f'token {candidate.token_index} "{candidate.before}" -> '
            f'"{candidate.continuation}"'
        )
    )


def _repair_summary(repairs: tuple[InterpretationRepair, ...]) -> str:
    values: list[str] = []
    for repair in repairs:
        if repair.observed_tokens and all(
            token == "redacted" for token in repair.observed_tokens
        ):
            values.append(f"{repair.kind}: values redacted")
            continue
        observed = " ".join(repair.observed_tokens)
        canonical = " ".join(repair.canonical_tokens)
        values.append(f'{repair.kind}: "{observed}" -> "{canonical}"')
    return "; ".join(values) or "none"


def _project_text_target(event: TextTargetResolutionObserved) -> tuple[_EntryDraft, ...]:
    """Project lookup evidence independently of whether caret execution succeeded."""

    status = event.diagnostics.search_status
    outcome: EntryOutcome = (
        "ok" if status == "matched"
        else "failed" if status == "error"
        else "info" if status == "unreported"
        else "refused"
    )
    return (
        _EntryDraft(
            "context",
            "decision",
            "context.text_target_resolution",
            outcome,
            reason=event.diagnostics.detail_code,
            fields=_fields(**text_target_diagnostic_fields(event)),
            group=event.program_id,
        ),
    )


def _project_context(event: ContextCaptured) -> tuple[_EntryDraft, ...]:
    outcome: EntryOutcome = (
        "failed"
        if event.errors and not event.obtained_groups
        else "ok"
        if event.consistency.status == "consistent"
        else "info"
    )
    entries = [
        _EntryDraft(
            "context",
            "decision",
            "context.captured",
            outcome,
            reason=event.consistency.status,
            fields=_fields(
                source=event.source,
                snapshot_id=event.snapshot_id,
                consistency=event.consistency.status,
                requested_groups=_joined(tuple(sorted(event.requested_groups))),
                obtained_groups=_joined(tuple(sorted(event.obtained_groups))),
                unavailable_fields=_joined(event.unavailable_fields),
                permission_denied_fields=_joined(event.permission_denied_fields),
                approximate_fields=_joined(event.approximate_fields),
                truncated_fields=_joined(event.truncated_fields),
                errors=_joined(event.errors),
                error_details=repr(event.error_details) if event.error_details else "none",
                is_password=(
                    "unknown"
                    if event.is_password is None
                    else event.is_password
                ),
            ),
        )
    ]
    entries.extend(
        _EntryDraft(
            "context",
            "detail",
            "context.hint",
            "info",
            reason=hint.id,
            fields=_hint_fields(hint),
            group=hint.id,
        )
        for hint in event.hints
    )
    entries.append(
        _EntryDraft(
            "context",
            "diagnostic",
            "context.capture_timing",
            "info",
            fields=_fields(
                capture_duration_ms=event.capture_duration_ms,
                barrier_wait_ms=event.barrier_wait_ms,
                environment_generation=event.environment_generation,
                state_epoch=event.voice_muffin_state_epoch,
            ),
        )
    )
    return tuple(entries)


def _project_context_status(
    event: ContextStatusChanged,
) -> tuple[_EntryDraft, ...]:
    """Project advisory status at detail level so concise Copy text is unchanged."""

    status = event.status
    dictation, select = what_works(status)
    return (
        _EntryDraft(
            "context",
            "detail",
            "context.status",
            "info",
            reason=f"{status.target}/{status.text}/{status.continuity}",
            fields=_fields(
                source=event.source,
                snapshot_id=event.snapshot_id,
                environment_generation=status.environment_generation,
                target=status.target,
                target_reason=status.target_reason,
                text=status.text,
                text_reason=status.text_reason,
                continuity=status.continuity,
                continuity_reason=status.continuity_reason,
                captured_left_context=status.captured_left_context,
                app_name=event.app_name,
                window_title=event.window_title,
                focus_role=event.focus_role,
                is_password=(
                    "unknown" if status.is_password is None else status.is_password
                ),
                obtained_groups=_joined(tuple(sorted(event.capture_groups_obtained))),
                capture_duration_ms=event.capture_duration_ms,
                hints=_joined(tuple(hint.id for hint in event.hints)),
                dictation=dictation,
                select=select,
            ),
            group=event.source,
        ),
    )


def _project_execution_observation(
    event: ExecutionObservationCaptured,
) -> tuple[_EntryDraft, ...]:
    entries = [
        _EntryDraft(
            "context",
            "decision",
            "context.execution_observation",
            _status_outcome(event.status),
            reason=event.status,
            fields=_fields(
                program_id=event.program_id,
                parent_context_id=event.parent_context_id,
                status=event.status,
                after_step=event.observed_after_step_index,
                details=event.details,
                requested_fields=_joined(event.requested_fields),
                required_fields=_joined(event.required_fields),
                advisory_fields=_joined(event.advisory_fields),
                obtained_fields=_joined(event.obtained_fields),
                unavailable_required_fields=_joined(
                    event.unavailable_required_fields
                ),
                unavailable_advisory_fields=_joined(
                    event.unavailable_advisory_fields
                ),
                hints=_joined(tuple(hint.id for hint in event.hints)),
            ),
            group=event.program_id,
        ),
    ]
    entries.extend(
        _EntryDraft(
            "context",
            "detail",
            "context.execution_observation_hint",
            "info",
            reason=hint.id,
            fields=_hint_fields(hint),
            group=event.program_id,
        )
        for hint in event.hints
    )
    return tuple(entries)


def _project_effective_insertion_context(
    event: EffectiveInsertionContextResolved,
) -> tuple[_EntryDraft, ...]:
    def text(value: str, length: int) -> str:
        if event.text_redacted:
            return f"<redacted, length {length}>"
        return value

    return (
        _EntryDraft(
            "context",
            "decision",
            "context.effective_insertion",
            "ok",
            fields=_fields(
                program_id=event.program_id,
                final_target_evidence_id=event.final_target_evidence_id,
                source=event.source,
                left_text=text(event.left_text, event.left_text_length),
                right_text=text(event.right_text, event.right_text_length),
                left_quote_role=event.left_quote_role,
                left_edge=event.left_edge,
                right_edge=event.right_edge,
                left_object_barrier_applied=(
                    event.left_object_barrier_applied
                ),
                right_object_barrier_applied=(
                    event.right_object_barrier_applied
                ),
                replacing_selection=event.replacing_selection,
                left_context_source=event.left_context_source,
                right_context_source=event.right_context_source,
                left_text_reaches_document_start=(
                    event.left_text_reaches_document_start
                ),
                right_text_reaches_document_end=(
                    event.right_text_reaches_document_end
                ),
                left_text_truncated=event.left_text_truncated,
                right_text_truncated=event.right_text_truncated,
                is_password=(
                    "unknown"
                    if event.is_password is None
                    else event.is_password
                ),
                editable=(
                    "unknown"
                    if event.editable is None
                    else event.editable
                ),
                target_reliability=event.target_reliability,
                text_redacted=event.text_redacted,
                resolution_mode=event.resolution_mode,
                resolution_reason=event.resolution_reason,
                continuity_unavailable_reason=event.continuity_unavailable_reason,
                continuity_chain_id=event.continuity_chain_id,
                continuity_source_utterance_id=event.continuity_source_utterance_id,
                **capture_diagnostic_fields(event.capture_diagnostics),
            ),
            group=event.program_id,
        ),
    )


def _project_immediate_recognition(
    event: UtteranceRecognized,
) -> tuple[_EntryDraft, ...]:
    routing_fields = (
        ()
        if event.routing_mode == "normal"
        and event.routing_generation == 0
        and not event.safety_veto_only
        else _fields(
            admitted_sources=_joined(event.admitted_sources),
            routing_mode=event.routing_mode,
            routing_generation=event.routing_generation,
            regular_fallback_allowed=event.regular_fallback_allowed,
            safety_veto_only=event.safety_veto_only,
        )
    )
    entries = [
        _EntryDraft(
            "recognition",
            "decision",
            f"recognition.immediate.{event.source}",
            _status_outcome(event.status),
            reason=event.status,
            fields=(
                *_fields(
                    source=event.source,
                    status=event.status,
                    text=event.text if event.text else "redacted_or_unavailable",
                    text_length=event.text_length,
                    casing_repairs=event.casing_repairs,
                    timing_complete=event.timing_complete,
                    detail=event.detail,
                    model_options=event.model_options,
                    configured_sources=_joined(event.configured_sources),
                    enabled_sources=_joined(event.enabled_sources),
                ),
                *routing_fields,
            ),
            group=event.source,
        )
    ]
    if event.text_trace is not None:
        entries.append(
            _EntryDraft(
                "recognition",
                "detail",
                f"recognition.trace.{event.source}",
                "info",
                fields=_trace_fields(event.text_trace),
                group=event.source,
            )
        )
    entries.append(
        _EntryDraft(
            "recognition",
            "diagnostic",
            f"recognition.timing.{event.source}",
            "info",
            fields=_fields(
                decode_ms=event.decode_ms,
                audio_duration_ms=event.audio_duration_ms,
                endpoint_to_final_ms=event.endpoint_to_final_ms,
                real_time_factor=event.real_time_factor,
                frame_count=event.frame_count,
                queue_high_water_mark=event.queue_high_water_mark,
            ),
            group=event.source,
        )
    )
    return tuple(entries)


def _quality_name(purpose: str) -> str:
    return "q0" if purpose == "whole_utterance" else "qpayload"


def _quality_group(event: QualityRecognitionResolved) -> str:
    return (
        f"{_quality_name(event.purpose)}:g{event.generation}:"
        f"{event.quality_session_id or 'none'}"
    )


def _project_quality_resolved(
    event: QualityRecognitionResolved,
) -> tuple[_EntryDraft, ...]:
    name = _quality_name(event.purpose)
    group = _quality_group(event)
    selected_source = (
        "general_fallback"
        if event.use == "general_fallback"
        else "quality_provider"
        if event.status == "success"
        else "none"
    )
    entries = [
        _EntryDraft(
            "recognition",
            "decision",
            f"recognition.quality.{name}",
            _status_outcome(event.status),
            reason=event.fallback_reason or event.status,
            fields=_fields(
                purpose=event.purpose,
                status=event.status,
                use=event.use,
                selected_source=selected_source,
                provider_id=event.provider_id,
                model_id=event.model_id,
                device=event.device,
                session_id=event.quality_session_id,
                generation=event.generation,
                fallback_disposition=event.fallback_disposition,
                detail=event.detail,
                text=(
                    event.text
                    if event.text is not None and event.text
                    else "redacted_or_unavailable"
                ),
                text_length=event.text_length,
            ),
            group=group,
        )
    ]
    if event.provider_text_trace is not None:
        entries.append(
            _EntryDraft(
                "recognition",
                "detail",
                f"recognition.quality_trace.{name}",
                "info",
                fields=(
                    *_trace_fields(event.provider_text_trace),
                    ("trace_source", "quality_provider"),
                ),
                group=group,
            )
        )
    requested = event.finish_requested_monotonic
    entries.append(
        _EntryDraft(
            "recognition",
            "diagnostic",
            f"recognition.timing.{name}",
            "info",
            fields=_fields(
                decode_ms=(
                    event.decode_duration_ms if event.decode_duration_known else None
                ),
                casing_repair_ms=event.casing_repair_ms,
                # Worker pickup and the whole request-to-result wait, both on
                # the ticket's monotonic clock (coarse on some platforms).
                request_to_start_ms=_elapsed_between_ms(
                    requested, event.finish_started_monotonic
                ),
                request_to_result_ms=_elapsed_between_ms(
                    requested, event.completed_monotonic
                ),
                finalize_budget_ms=event.finalize_budget_ms,
                audio_duration_ms=event.audio_duration_ms,
                real_time_factor=(
                    event.real_time_factor if event.decode_duration_known else None
                ),
                device=event.device,
                compute_type=event.compute_type,
            ),
            group=group,
        )
    )
    return tuple(entries)


def _elapsed_between_ms(start: float | None, end: float | None) -> float | None:
    if start is None or end is None:
        return None
    return (end - start) * 1000.0


def _project_quality_suppressed(
    event: QualityRecognitionSuppressed,
) -> tuple[_EntryDraft, ...]:
    name = _quality_name(event.purpose)
    group = (
        f"{name}:{event.quality_session_id or 'none'}:"
        f"{event.provider_id or 'none'}"
    )
    entries = [
        _EntryDraft(
            "recognition",
            "diagnostic",
            f"recognition.quality_suppressed.{name}",
            "skipped",
            reason=event.status,
            fields=_fields(
                purpose=event.purpose,
                status=event.status,
                use="unused_late_provider_result",
                detail=event.detail,
                deadline_lateness_ms=event.deadline_lateness_ms,
                session_id=event.quality_session_id,
                provider_id=event.provider_id,
            ),
            group=group,
        )
    ]
    if event.provider_text_trace is not None:
        entries.append(
            _EntryDraft(
                "recognition",
                "diagnostic",
                f"recognition.quality_suppressed_trace.{name}",
                "skipped",
                reason="unused",
                fields=(
                    *_trace_fields(event.provider_text_trace),
                    ("trace_source", "quality_provider"),
                    ("use", "unused"),
                ),
                group=group,
            )
        )
    return tuple(entries)


def _project_quality_command_fallback(
    event: QualityCommandFallbackResolved,
) -> tuple[_EntryDraft, ...]:
    # A refused interpretation followed by dictation is not a terminal command error.
    return (_EntryDraft(
        "routing",
        "decision",
        "routing.quality_command_fallback",
        "ok" if event.decision == "command" else "info",
        reason=event.reason,
        fields=_fields(
            decision=event.decision,
            reason=event.reason,
            fast_text=event.fast_text,
            quality_text=event.quality_text,
            quality_candidate_id=event.quality_candidate_id,
            command_ids=_joined(event.command_ids),
            directive_ids=_joined(event.directive_ids),
            payload_text=event.payload_text,
            payload_token_start=event.payload_token_start,
            payload_token_end=event.payload_token_end,
        ),
    ),)


def _project_formatting_dispute(event: FormattingDisputeResolved) -> tuple[_EntryDraft, ...]:
    return (_EntryDraft(
        "arbitration", "decision", "arbitration.formatting_dispute",
        "refused" if event.decision == "aborted" else "ok",
        reason=event.reason,
        fields=_fields(
            decision=event.decision,
            reason=event.reason,
            immediate_reason=event.immediate_reason,
            general_text=event.general_text,
            bias_text=event.bias_text,
            quality_text=event.quality_text,
            directive_ids=_joined(event.directive_ids),
            payload_text=event.payload_text,
            payload_token_start=event.payload_token_start,
            payload_token_end=event.payload_token_end,
        ),
    ),)


def _project_arbitration(event: RecognitionArbitrated) -> tuple[_EntryDraft, ...]:
    entries = [
        _EntryDraft(
            "arbitration",
            "decision",
            "recognition.arbitrated",
            _status_outcome(event.status),
            reason=event.reason,
            fields=_fields(
                status=event.status,
                selected_source=event.selected_source,
                reason=event.reason,
                candidate_count=event.candidate_count,
                selected_shape=event.selected_shape,
                deduplicated=event.deduplicated,
                endpoint_to_selected_plan_ms=(
                    event.endpoint_to_selected_plan_ms
                ),
            ),
        )
    ]
    repair_map = dict(event.candidate_directive_repairs)
    for source, count in event.candidate_directive_repair_counts:
        entries.append(
            _EntryDraft(
                "arbitration",
                "detail",
                "arbitration.candidate",
                "info",
                fields=_fields(
                    source=source,
                    directive_repair_count=count,
                    repairs=_repair_summary(repair_map.get(source, ())),
                ),
                group=source,
            )
        )
    return tuple(entries)


def _project_command_matched(event: CommandMatched) -> tuple[_EntryDraft, ...]:
    window_target = next(
        (
            value
            for value in event.slot_values.values()
            if isinstance(value, ResolvedWindowTarget)
        ),
        None,
    )
    return (
        _EntryDraft(
            "routing",
            "decision",
            "routing.command_matched",
            "ok",
            fields=(
                *_fields(
                    command_id=event.command_id,
                    route=event.route,
                    source=event.source,
                    alternative_count=len(event.ranked_alternatives),
                    repairs=_repair_summary(event.repairs),
                    window_title=(
                        None if window_target is None else window_target.title
                    ),
                    window_app_name=(
                        None if window_target is None else window_target.app_name
                    ),
                    window_tie_break_class=(
                        None
                        if window_target is None
                        else window_target.tie_break_class
                    ),
                ),
                *(
                    ()
                    if event.diagnostic_repaired_text is None
                    else _fields(
                        selected_text=event.diagnostic_repaired_text,
                    )
                ),
            ),
            group=event.command_id,
        ),
    )


def _project_program_resolved(
    event: CommandProgramResolved,
) -> tuple[_EntryDraft, ...]:
    return (
        _EntryDraft(
            "routing",
            "decision",
            "routing.program_resolved",
            "ok" if event.status == "selected" else "refused",
            reason=event.reason,
            fields=_fields(
                status=event.status,
                reason=event.reason,
                program_id=event.program_id,
                program_form=event.program_form,
                source=event.source,
                step_count=event.step_count,
                command_ids=_joined(tuple(step.command_id for step in event.steps)),
                directive_ids=_joined(
                    tuple(step.directive_id for step in event.directives)
                ),
                payload_owner=event.payload_owner,
                payload_boundary_status=event.payload_boundary_status,
                reserved_refusal_command_id=event.reserved_refusal_command_id,
                reserved_refusal_detail_code=event.reserved_refusal_detail_code,
                reserved_refusal_token_count=event.reserved_refusal_token_count,
                reserved_refusal_item_count=event.reserved_refusal_item_count,
                reserved_refusal_output_count=event.reserved_refusal_output_count,
                full_coverage=event.full_coverage,
            ),
            group=event.program_id or event.candidate_id,
        ),
    )


def _project_program_admission(
    event: CommandProgramAdmission,
) -> tuple[_EntryDraft, ...]:
    return (
        _EntryDraft(
            "routing",
            "decision",
            "routing.program_admission",
            "ok" if event.status == "admitted" else "refused",
            reason=event.reason,
            fields=_fields(
                program_id=event.program_id,
                status=event.status,
                reason=event.reason,
                step_count=event.step_count,
                failed_step_index=event.failed_step_index,
                platform_effects_total=event.platform_effects_total,
            ),
            group=event.program_id,
        ),
    )


def _project_command_rejected(event: CommandRejected) -> tuple[_EntryDraft, ...]:
    return (
        _EntryDraft(
            "routing",
            "decision",
            "routing.command_rejected",
            "refused",
            reason=event.reason,
            fields=_fields(
                reason=event.reason,
                text=event.text if event.text else "redacted_or_unavailable",
                text_length=event.text_length,
                filtered_command_ids=_joined(event.filtered_command_ids),
                details=event.details or None,
                command_id=event.command_id,
                rejected_slot_name=event.rejected_slot_name,
                rejected_slot_value=(
                    event.rejected_slot_value
                    if event.rejected_slot_value is not None
                    else "redacted_or_unavailable"
                ),
                rejected_slot_value_length=(
                    event.rejected_slot_value_length
                ),
            ),
        ),
    )


def _project_step_outcome(
    event: CommandProgramStepOutcome,
) -> tuple[_EntryDraft, ...]:
    return (
        _EntryDraft(
            "effects",
            "decision",
            "effects.program_step",
            _status_outcome(event.status),
            reason=event.status,
            fields=_fields(
                program_id=event.program_id,
                step_index=event.step_index,
                command_id=event.command_id,
                status=event.status,
                risk=event.risk,
                platform_ops_total=event.platform_ops_total,
                platform_ops_executed=event.platform_ops_executed,
                effect_evidence=(
                    None if event.plan is None else event.plan.effect_evidence
                ),
                details=event.details or None,
            ),
            group=str(event.step_index),
        ),
    )


def _project_program_outcome(
    event: CommandProgramOutcome,
) -> tuple[_EntryDraft, ...]:
    return (
        _EntryDraft(
            "outcome",
            "decision",
            "outcome.program",
            _status_outcome(event.status),
            reason=event.failure_reason or event.status,
            fields=_fields(
                program_id=event.program_id,
                status=event.status,
                terminal_stage=event.terminal_stage,
                completed_steps=event.completed_steps,
                failed_step_index=event.failed_step_index,
                unstarted_steps=event.unstarted_steps,
                primary_failure_reason=event.failure_reason,
                details=event.details or None,
                secondary_failure_reason=event.secondary_failure_reason,
                platform_effects_total=event.platform_effects_total,
                platform_effects_executed=event.platform_effects_executed,
                endpoint_to_terminal_ms=event.endpoint_to_terminal_ms,
                effect_evidence=event.effect_evidence,
                payload_source=event.payload_source,
                payload_fallback_reason=event.payload_fallback_reason,
                payload_fallback_disposition=(
                    event.payload_fallback_disposition
                ),
                text_effect_disposition=event.text_effect_disposition,
                text_delivery_status=event.text_delivery_status,
                text_utf16_units_total=event.text_utf16_units_total,
                text_utf16_units_confirmed=event.text_utf16_units_confirmed,
            ),
            group=event.program_id,
        ),
    )


def _project_plan_executed(event: PlanExecuted) -> tuple[_EntryDraft, ...]:
    return (
        _EntryDraft(
            "effects",
            "decision",
            "effects.plan_executed",
            _status_outcome(event.status),
            reason=event.status,
            fields=_fields(
                command_id=event.command_id,
                status=event.status,
                ops_summary=event.ops_summary,
                platform_ops_total=event.platform_ops_total,
                platform_ops_executed=event.platform_ops_executed,
                effect_evidence=event.effect_evidence,
                plan_ms=event.plan_ms,
                execute_ms=event.execute_ms,
                endpoint_to_execution_ms=event.endpoint_to_execution_ms,
                details=event.details or None,
            ),
            group=event.command_id,
        ),
    )


def _lexicon_decision_fields(event: MixedTextConsumed) -> tuple[tuple[str, str], ...]:
    """The phonetic pass of the inserted variant, as indexed fields and table rows."""

    decisions = event.lexicon_decisions
    # An untouched or switched-off lexicon has nothing to explain; leaving it
    # out keeps such an explanation exactly as it read before the lexicon.
    if event.lexicon_status in {None, "empty", "disabled"} and not decisions:
        return ()
    summary = _fields(
        lexicon_status=event.lexicon_status,
        lexicon_generation=event.lexicon_generation,
        lexicon_context_source=event.lexicon_context_source,
        lexicon_elapsed_ms=event.lexicon_elapsed_ms,
        # Only a skipped pass has a detail; "unavailable" would mislead.
        **({"lexicon_detail": event.lexicon_detail} if event.lexicon_detail else {}),
        lexicon_decision_count=len(decisions),
        lexicon_joined=_joined(
            tuple(
                f"{decision.heard}>{decision.written}:{decision.disposition}"
                for decision in decisions
            )
        ),
    )
    indexed = tuple(
        field
        for index, decision in enumerate(decisions)
        for field in (
            (f"lexicon_{index}_heard", decision.heard),
            (f"lexicon_{index}_written", decision.written),
            (f"lexicon_{index}_source", decision.entry_source),
            (f"lexicon_{index}_entry", decision.entry_id),
            (f"lexicon_{index}_score", _value(decision.score)),
            # The phone similarity p; the table below carries every component.
            (f"lexicon_{index}_similarity", _value(decision.p)),
            (f"lexicon_{index}_disposition", decision.disposition),
            (f"lexicon_{index}_vetoed_by", decision.vetoed_by or "none"),
            # An entry with several pronunciations is not identified by its id
            # and written text, so the winning one is named in full.
            (f"lexicon_{index}_matched_spelling", decision.matched_spelling or "none"),
            (f"lexicon_{index}_matched_source", decision.matched_source),
            (
                f"lexicon_{index}_matched_phones",
                " ".join(decision.matched_phones) or "none",
            ),
            (f"lexicon_{index}_match", "exact" if decision.candidate.exact else "sound"),
            (f"lexicon_{index}_learned_id", decision.learned_id or "none"),
            (f"lexicon_{index}_learned_kind", decision.candidate.learned_kind or "none"),
            # The exact final text the decision occupies, and where; "none" when
            # it was not placed (only applied and offerable decisions are).
            (
                f"lexicon_{index}_visible",
                "none" if decision.expected_visible is None else decision.expected_visible,
            ),
            (
                f"lexicon_{index}_final_span",
                "none"
                if decision.final_span is None
                else f"{decision.final_span[0]}:{decision.final_span[1]}",
            ),
        )
    )
    rows = [
        {
            "heard": decision.heard,
            "heard_phones": " ".join(decision.heard_phones),
            "entry": f"{decision.entry_source}:{decision.entry_id}",
            "written": decision.written,
            "matched_spelling": decision.matched_spelling,
            "matched_source": decision.matched_source,
            "entry_phones": " ".join(decision.matched_phones),
            "p": decision.p,
            "similarity": decision.components.similarity,
            "prior": decision.components.prior,
            "context": decision.components.context,
            "boost": decision.components.boost,
            "common_word_penalty": decision.components.common_word_penalty,
            "z": decision.components.z,
            "score": decision.score,
            "disposition": decision.disposition,
            "vetoed_by": decision.vetoed_by,
        }
        for decision in decisions
    ]
    return (
        *summary,
        *indexed,
        *((("lexicon_comparisons", json.dumps(rows, ensure_ascii=False)),) if rows else ()),
    )


def _project_mixed_text(event: MixedTextConsumed) -> tuple[_EntryDraft, ...]:
    effective_state = event.directive_state_effective
    state_origins = (
        {}
        if effective_state is None
        else {
            origin.state_slot: origin.origin_id
            for origin in effective_state.active_origins
        }
    )
    formatting_outcome: EntryOutcome = (
        "ok"
        if event.render_status == "prepared"
        else "failed"
        if event.render_status == "failed"
        else "skipped"
    )
    effects_outcome: EntryOutcome = (
        "ok"
        if event.text_delivery_status == "complete"
        else "failed"
        if event.text_delivery_status
        in {"partial", "indeterminate", "failed", "timeout"}
        else "skipped"
    )
    state_outcome: EntryOutcome = (
        "ok"
        if event.committed
        else "failed"
        if event.state_commit_disposition is not None
        else "skipped"
    )
    boundary_fields = tuple(
        field
        for side, status, characters, rule_id in event.boundary_decision_details
        for field in (
            (f"boundary_{side}_status", _value(status)),
            (f"boundary_{side}_characters", characters),
            (f"boundary_{side}_rule_id", _value(rule_id)),
        )
    )
    space_plan_fields = tuple(
        field
        for (
            side,
            status,
            reason,
            adjacent_count,
            remove_count,
            required_count,
            provenance,
        ) in event.space_adjustment_plan_details
        for field in (
            (f"space_plan_{side}_status", status),
            (f"space_plan_{side}_reason", reason),
            (f"space_plan_{side}_adjacent_count", str(adjacent_count)),
            (f"space_plan_{side}_remove_count", str(remove_count)),
            (f"space_plan_{side}_required_count", _value(required_count)),
            (f"space_plan_{side}_provenance", _value(provenance)),
        )
    )
    punctuation_fields = tuple(
        field
        for index, (origin_id, spoken, rendered) in enumerate(
            event.punctuation_replacements
        )
        for field in (
            (f"punctuation_{index}_origin_id", origin_id),
            (f"punctuation_{index}_spoken", spoken),
            (f"punctuation_{index}_rendered", rendered),
        )
    )
    capitalization_summaries = tuple(
        ":".join(
            (
                outcome.operation,
                outcome.disposition,
                outcome.reason,
                str(outcome.count),
                outcome.origin_id or "none",
            )
        )
        for outcome in event.capitalization_outcomes
    )
    capitalization_fields = tuple(
        field
        for index, outcome in enumerate(event.capitalization_outcomes)
        for field in (
            (f"capitalization_{index}_operation", outcome.operation),
            (f"capitalization_{index}_disposition", outcome.disposition),
            (f"capitalization_{index}_reason", outcome.reason),
            (f"capitalization_{index}_count", str(outcome.count)),
            (f"capitalization_{index}_origin_id", outcome.origin_id or "none"),
        )
    )
    lexicon_fields = _lexicon_decision_fields(event)
    replacement_fields = tuple(
        field
        for index, decision in enumerate(event.replacement_decisions)
        for field in (
            (f"replacement_{index}_form", decision.form),
            (f"replacement_{index}_matched", decision.matched_text),
            (f"replacement_{index}_written", decision.written_text),
            (f"replacement_{index}_layer", decision.layer),
            (f"replacement_{index}_outcome", decision.outcome),
            (f"replacement_{index}_entry", decision.entry_id),
            (f"replacement_{index}_customized", _value(decision.customized)),
            # The exact final text the decision occupies, and where.
            (f"replacement_{index}_rendered", decision.rendered_text),
            (
                f"replacement_{index}_span",
                f"{decision.character_start}:{decision.character_end}",
            ),
        )
    )
    if event.replacement_decisions:
        replacement_fields = (
            ("replacement_decision_count", str(len(event.replacement_decisions))),
            (
                "replacement_joined",
                _joined(
                    tuple(
                        f"{decision.matched_text}>{decision.written_text}:"
                        f"{decision.outcome}"
                        for decision in event.replacement_decisions
                    )
                ),
            ),
            *replacement_fields,
        )
    return (
        _EntryDraft(
            "formatting",
            "decision",
            "formatting.mixed_text",
            formatting_outcome,
            reason=event.failure_code or event.render_status,
            fields=(
                *_fields(
                    program_id=event.program_id,
                    payload_source=event.payload_source,
                    insertion_policy=event.insertion_policy,
                    insertion_policy_source=event.insertion_policy_source,
                    insertion_policy_rule_id=event.insertion_policy_rule_id,
                    insertion_policy_application_id=(
                        event.insertion_policy_application_id
                    ),
                    insertion_policy_application=(
                        event.insertion_policy_application_label or "none"
                    ),
                    guideline_overlays=_joined(event.guideline_applied_overlays),
                    guideline_sentence_initial_caps=(
                        event.guideline_sentence_initial_caps
                    ),
                    guideline_after_terminal_punctuation=(
                        event.guideline_after_terminal_punctuation
                    ),
                    initial_caps_mode=(
                        None if effective_state is None else effective_state.caps
                    ),
                    initial_caps_origin=state_origins.get(
                        "persistent_capitalization"
                    ),
                    pending_next_token_case=(
                        None
                        if effective_state is None
                        else effective_state.next_token_case or "none"
                    ),
                    pending_next_token_case_origin=(
                        None
                        if effective_state is None
                        else state_origins.get(
                            "next_token_capitalization",
                            "none",
                        )
                    ),
                    render_status=event.render_status,
                    transform_ids=_joined(event.text_transform_ids),
                    capitalization_outcome_count=len(
                        event.capitalization_outcomes
                    ),
                    capitalization_outcomes=_joined(
                        capitalization_summaries
                    ),
                    directive_ids=_joined(event.directive_ids),
                    directive_timeline_steps=len(event.directive_timeline_steps),
                    directive_timeline_segments=len(
                        event.directive_timeline_segments
                    ),
                    text_output_length=event.text_output_length,
                    space_adjustment=event.space_adjustment,
                    space_adjustment_planned_left=(
                        event.space_adjustment_planned_left
                    ),
                    space_adjustment_planned_right=(
                        event.space_adjustment_planned_right
                    ),
                    space_adjustment_removed_left=(
                        event.space_adjustment_removed_left
                    ),
                    space_adjustment_removed_right=(
                        event.space_adjustment_removed_right
                    ),
                    space_adjustment_reason=event.space_adjustment_reason,
                    space_adjustment_strategy=event.space_adjustment_strategy,
                    punctuation_replacement_count=len(
                        event.punctuation_replacements
                    ),
                ),
                *boundary_fields,
                *space_plan_fields,
                *punctuation_fields,
                *capitalization_fields,
                *lexicon_fields,
                *replacement_fields,
            ),
            group=event.program_id,
        ),
        _EntryDraft(
            "effects",
            "decision",
            "effects.mixed_text",
            effects_outcome,
            reason=event.primary_failure_reason or event.text_delivery_status,
            fields=(
                *_fields(
                    program_id=event.program_id,
                    execution_mode=event.execution_mode,
                    disposition=event.text_effect_disposition,
                    delivery_status=event.text_delivery_status,
                    delivery_termination=event.text_delivery_termination,
                    delivery_details=event.text_delivery_details or None,
                    utf16_units_total=event.text_utf16_units_total,
                    utf16_units_confirmed=event.text_utf16_units_confirmed,
                    effects_total=event.platform_text_effects_total,
                    effects_executed=event.platform_text_effects_executed,
                    effect_evidence=event.text_effect_evidence,
                    endpoint_to_text_delivery_ms=event.endpoint_to_text_delivery_ms,
                ),
                *(
                    ()
                    if event.diagnostic_rendered_text is None
                    else _fields(text=event.diagnostic_rendered_text)
                ),
            ),
            group=event.program_id,
        ),
        _EntryDraft(
            "state",
            "decision",
            "state.mixed_text",
            state_outcome,
            reason=event.state_commit_disposition,
            fields=_fields(
                program_id=event.program_id,
                transaction_id=event.state_transaction_id,
                disposition=event.state_commit_disposition,
                receipt_role=event.state_commit_role,
                resulting_epoch=event.resulting_state_epoch,
                committed=event.committed,
            ),
            group=event.program_id,
        ),
        _EntryDraft(
            "outcome",
            "decision",
            "outcome.mixed_text",
            _status_outcome(event.status),
            reason=event.primary_failure_reason or event.status,
            fields=_fields(
                program_id=event.program_id,
                status=event.status,
                terminal_stage=event.terminal_stage,
                consumed=event.consumed,
                committed=event.committed,
                primary_failure_reason=event.primary_failure_reason,
                secondary_failure_reason=event.secondary_failure_reason,
                failure_code=event.failure_code,
            ),
            group=event.program_id,
        ),
    )


def _project_quarantine(
    event: MixedTextQuarantineChanged,
) -> tuple[_EntryDraft, ...]:
    return (
        _EntryDraft(
            "state",
            "decision",
            "state.quarantine_changed",
            (
                "failed"
                if event.action in {"entered", "blocked"}
                else "ok"
                if event.action.endswith("exit")
                else "refused"
            ),
            reason=event.reason,
            fields=_fields(
                affected_utterance_id=event.affected_utterance_id,
                transaction_id=event.transaction_id,
                action=event.action,
                reason=event.reason,
                previous_reason=event.previous_reason,
            ),
        ),
    )


def _project_lexicon_changed(
    event: LexiconChanged,
) -> tuple[_EntryDraft, ...]:
    """Project the store contents in force from the next utterance on."""

    return (
        _EntryDraft(
            "formatting",
            "detail",
            "formatting.lexicon_changed",
            "failed" if event.load_errors else "info",
            reason=event.reason,
            fields=_fields(
                generation=event.generation,
                vocabulary_entries=event.vocabulary_entries,
                replacement_entries=event.replacement_entries,
                data_dir=event.data_dir,
                load_errors=_joined(
                    tuple(
                        f"{value.store}:{value.failure}"
                        for value in event.load_errors
                    )
                ),
                # Each shadowed form names both owners, so a user entry that
                # quietly takes over a shipped form is visible here.
                shadowed_forms=_joined(
                    tuple(
                        f"{value.form}:{value.shipped_entry_id}"
                        f">{value.user_entry_id}"
                        for value in event.shadowed_forms
                    )
                ),
                customized_builtins=_joined(event.customized_builtins),
                disabled_builtins=_joined(event.disabled_builtins),
                stale_builtins=_joined(event.stale_builtins),
                corrections_entries=event.corrections_entries,
                corrections_status=event.corrections_status,
                corrections_reset_fields=_joined(event.corrections_reset_fields),
                withheld_orphans=_joined(event.withheld_orphans),
                withheld_linked=event.withheld_linked,
                cascaded_corrections=_joined(event.cascaded_corrections),
                refreshed_entries=event.refreshed_entries,
                corrections_over_capacity=event.corrections_over_capacity,
                corrections_detail=event.corrections_detail,
                validity_revision=event.validity_revision,
            ),
        ),
    )


def _project_lexicon_proposal_discarded(
    event: LexiconProposalDiscarded,
) -> tuple[_EntryDraft, ...]:
    """Project a proposal that finished after its dictation stopped waiting."""

    return (
        _EntryDraft(
            "formatting",
            "detail",
            "formatting.lexicon_proposal_discarded",
            "info",
            fields=_fields(
                proposal_id=event.proposal_id,
                elapsed_ms=float(event.elapsed_ms),
            ),
        ),
    )


_RECORD_TARGETS: Mapping[str, str] = MappingProxyType(
    {
        "created_from_dictation": "dictation",
        "replaced_from_dictation": "dictation",
        "replaced_from_record_transform": "record",
        "created_from_selection_transform": "selection",
        "replaced_from_selection_transform": "selection",
        "cleared_after_delete": "record",
        "cleared_post_effect_failure": "record",
        "suppressed_password": "dictation",
        "suppressed_privacy": "dictation",
        "suppressed_empty_intrinsic": "dictation",
    }
)


def _project_last_dictation(
    event: LastDictationRecorded,
) -> tuple[_EntryDraft, ...]:
    target = _RECORD_TARGETS[event.disposition]
    return (
        _EntryDraft(
            "dictation",
            "decision",
            f"dictation.record.{event.disposition}",
            (
                "ok"
                if event.record_present_after
                or event.disposition
                in {"cleared_after_delete", "cleared_post_effect_failure"}
                else "skipped"
            ),
            reason=event.disposition,
            fields=_fields(
                target_source=target,
                source_program_id=event.source_program_id,
                disposition=event.disposition,
                record_present_after=event.record_present_after,
                execution_mode=event.execution_mode,
                visible_text=(
                    event.diagnostic_visible_text
                    if event.diagnostic_visible_text
                    else "redacted_or_unavailable"
                ),
                intrinsic_text=(
                    event.diagnostic_intrinsic_text
                    if event.diagnostic_intrinsic_text
                    else "redacted_or_unavailable"
                ),
            ),
            group=event.source_program_id,
        ),
    )


def _project_continuity(event: DictationContinuity) -> tuple[_EntryDraft, ...]:
    def stage(value: str, length: int | None) -> str:
        if event.text_redacted:
            return f"<redacted, length {length}>"
        return value

    return (
        _EntryDraft(
            "dictation",
            "decision",
            f"dictation.continuity.{event.update}",
            "ok" if event.update in {"seeded", "extended"} else "info",
            reason=event.reason,
            fields=_fields(
                target_source="dictation_insertion",
                mode=event.mode,
                update=event.update,
                reason=event.reason,
                chain_id=event.chain_id,
                target_match=event.target_match,
                program_id=event.program_id,
                resolution_reason=event.resolution_reason,
                unavailable_reason=event.unavailable_reason,
                source_utterance_id=event.source_utterance_id,
                selection="unavailable" if event.selection_unavailable else "known",
            ),
            group=event.chain_id,
        ),
        _EntryDraft(
            "dictation",
            "diagnostic",
            "dictation.continuity_counters",
            "info",
            fields=_fields(
                target_source="dictation_insertion",
                counts_before=_joined(event.counts_before),
                counts_after=_joined(event.counts_after),
                ignored_wheel_delta=event.ignored_wheel_delta,
            ),
            group=event.chain_id,
        ),
        _EntryDraft(
            "dictation",
            "detail",
            "dictation.continuity_text",
            "info",
            fields=_fields(
                target_source="dictation_insertion",
                tail_before=stage(
                    event.tail_before,
                    event.tail_before_length,
                ),
                effective_left=stage(
                    event.effective_left,
                    event.effective_left_length,
                ),
                rendered=stage(event.rendered, event.rendered_length),
                tail_after=stage(event.tail_after, event.tail_after_length),
                text_redacted=event.text_redacted,
            ),
            group=event.chain_id,
        ),
    )


def _project_previous_dictation(
    event: PreviousDictationCommandResolved,
) -> tuple[_EntryDraft, ...]:
    target = event.target_source
    target_entry = _EntryDraft(
        "dictation",
        "decision",
        "dictation.target",
        "info",
        fields=_fields(
            target_source=target,
            verb=event.verb,
            program_id=event.program_id,
        ),
        group=event.program_id,
    )
    if event.resolved:
        result = _EntryDraft(
            "dictation",
            "decision",
            "dictation.command_resolved",
            "ok",
            fields=_fields(
                target_source=target,
                verb=event.verb,
                stage=event.stage,
                resolved=True,
            ),
            group=event.program_id,
        )
    else:
        classification = event.reason_classification
        fields = _fields(
            target_source=target,
            verb=event.verb,
            stage=event.stage,
            reason_code=event.reason_code,
            reason_classification=classification,
            resolved=False,
            expected_text=(
                event.diagnostic_expected_text
                if event.diagnostic_expected_text
                else "redacted_or_unavailable"
            ),
            readback_count=len(event.diagnostic_readback_texts),
        )
        if event.diagnostic_before_edge is not None:
            # Exact caret-side tail (repr keeps spaces and line breaks visible):
            # an adjacency refusal must show what the capture held, not only
            # what was expected.
            fields = (
                *fields,
                *_fields(
                    before_edge=event.diagnostic_before_edge,
                    before_tail=(
                        None
                        if event.diagnostic_before_tail is None
                        else repr(event.diagnostic_before_tail)
                    ),
                ),
            )
        result = _EntryDraft(
            "dictation",
            "decision",
            (
                "dictation.guard_failed"
                if classification == "post_effect"
                else "dictation.guard_refused"
            ),
            "failed" if classification == "post_effect" else "refused",
            reason=event.reason_code,
            fields=fields,
            group=event.program_id,
        )
    return target_entry, result


def _project_correction_offered(event: CorrectionOffered) -> tuple[_EntryDraft, ...]:
    entries = [_EntryDraft(
        "dictation", "decision", "dictation.correction_offered", "ok",
        fields=_fields(
            offer_id=event.offer_id, owner_utterance_id=event.owner_utterance_id,
            target_source=event.target_source, visible_text=event.visible_text,
            intrinsic_text=event.intrinsic_text, renderer_epoch=event.renderer_epoch,
            routing_generation=event.routing_generation,
            configuration_generation=event.configuration_generation,
            anchor_source=event.anchor_source,
            anchor_attempts=_joined(event.anchor_attempts),
            pronunciation_status=event.pronunciation_status,
            pronunciation_detail=event.pronunciation_detail,
            candidate_count=len(event.candidates), replay_count=event.replay_count,
            replay_ms=event.replay_ms,
            preparation_ms=event.preparation_ms, engine_ms=event.engine_ms,
            presentation_ms=event.presentation_ms,
            view=event.view, column_count=len(event.columns),
        ), group=event.offer_id,
    )]
    column_of: dict[int, int] = {}
    for number, column in enumerate(event.columns):
        column_of.update((index, number) for index in column.rows)
        entries.append(_EntryDraft(
            "dictation", "detail", "dictation.correction_column", "info",
            fields=_fields(
                offer_id=event.offer_id, column=number, span=column.span, text=column.text,
                labels=_joined(tuple(event.labels[index] for index in column.rows)),
            ), group=event.offer_id,
        ))
    for index, (label, candidate) in enumerate(zip(event.labels, event.candidates, strict=True)):
        entries.append(_EntryDraft(
            "dictation", "detail", "dictation.correction_candidate", "info",
            fields=_fields(
                offer_id=event.offer_id, index=index, label=label, column=column_of.get(index),
                final_span=candidate.final_span,
                expected_visible=candidate.expected_visible,
                applied_text=candidate.applied_text,
                applied_text_source=candidate.applied_text_source,
                resulting_text=candidate.resulting_text,
                resulting_span=candidate.resulting_span,
                kind=candidate.kind, score=candidate.score,
                components=candidate.components,
                suppressed=_joined(candidate.suppressed),
                undo_unit_kind=candidate.undo_unit_kind,
                learning_identities=candidate.learning,
                heard=_joined(tuple(identity.heard for identity in candidate.learning)),
            ), group=event.offer_id,
        ))
    for exclusion in event.exclusions:
        entries.append(_EntryDraft(
            "dictation", "diagnostic", "dictation.correction_exclusion", "info",
            fields=_fields(offer_id=event.offer_id, reason=exclusion.reason,
                           kind=exclusion.kind, source_id=exclusion.source_id,
                           final_span=exclusion.final_span, detail=exclusion.detail),
            group=event.offer_id,
        ))
    return tuple(entries)


def _project_correction_resolved(event: CorrectionResolved) -> tuple[_EntryDraft, ...]:
    return (_EntryDraft(
        "dictation", "decision", "dictation.correction_resolved",
        "ok" if event.resolution == "chosen" else "refused",
        reason=event.reason or None,
        fields=_fields(
            offer_id=event.offer_id, owner_utterance_id=event.owner_utterance_id,
            resolution=event.resolution, input=event.input,
            choice_utterance_id=event.choice_utterance_id,
            execution_id=event.execution_id,
            chosen_indices=_joined(tuple(str(index) for index in event.chosen_indices)),
            chosen_labels=_joined(event.chosen_labels), mismatch_field=event.mismatch_field,
            correlation=event.correlation,
        ), group=event.offer_id,
    ),)


def _project_correction_learning(
    event: CorrectionLearningUpdated,
) -> tuple[_EntryDraft, ...]:
    """Project what one resolved offer taught, into the offer owner's dictation."""

    entries = [_EntryDraft(
        "dictation", "decision", "dictation.correction_learning",
        "ok" if event.learning in {"updated", "unchanged"} else "skipped",
        reason=event.reason or None,
        fields=_fields(
            offer_id=event.offer_id, owner_utterance_id=event.owner_utterance_id,
            execution_id=event.execution_id, resolution=event.resolution,
            chosen_indices=_joined(tuple(str(index) for index in event.chosen_indices)),
            mutation_success=event.mutation_success,
            learning=event.learning, key_count=len(event.deltas),
            evicted=_joined(event.evicted), not_retained=_joined(event.not_retained),
            over_capacity=event.over_capacity,
            context_provenance=event.context_provenance,
            counting_basis=event.counting_basis,
            persistence_revision=event.persistence_revision,
            lexicon_generation=event.lexicon_generation,
        ), group=event.offer_id,
    )]
    for delta in event.deltas:
        entries.append(_EntryDraft(
            "dictation", "detail", "dictation.correction_learning_key", "info",
            fields=_fields(
                offer_id=event.offer_id, key=delta.key, kind=delta.kind,
                heard=delta.heard, heard_source=delta.heard_source,
                replacement=delta.replacement, role=delta.role, outcome=delta.outcome,
                offered_delta=delta.offered, selected_delta=delta.selected,
                rejected_delta=delta.rejected, dismissed_delta=delta.dismissed,
                reverted_delta=delta.reverted, phones_filled=delta.phones_filled,
            ), group=event.offer_id,
        ))
    return tuple(entries)


def _project_lexicon_persistence_failed(
    event: LexiconPersistenceFailed,
) -> tuple[_EntryDraft, ...]:
    return (_EntryDraft(
        "formatting", "diagnostic", "formatting.lexicon_persistence_failed", "failed",
        reason=event.error,
        fields=_fields(store=event.store, path=event.path, revision=event.revision),
    ),)


def _project_correction_notice(event: CorrectionNotice) -> tuple[_EntryDraft, ...]:
    outcome: EntryOutcome = (
        "ok" if event.status == "shown"
        else "skipped"
        if event.status in {"disabled", "no_window", "anchor_unavailable", "unavailable"}
        else "failed"
    )
    return (_EntryDraft(
        "dictation", "detail", "dictation.correction_notice", outcome,
        reason=event.detail or None,
        fields=_fields(
            status=event.status, text=event.text, duration_s=event.duration_s,
            anchor_status=event.anchor_status, anchor_source=event.anchor_source,
            anchor_attempts=_joined(event.anchor_attempts), anchor_ms=event.anchor_ms,
            popup_rect=event.popup_rect, placement=event.placement,
            presentation_ms=event.presentation_ms,
        ),
    ),)


def _project_correction_picks(event: CorrectionPicksChanged) -> tuple[_EntryDraft, ...]:
    """One accepted column-view utterance or click and the picks after it."""
    return (_EntryDraft(
        "dictation", "decision", "dictation.correction_picks", "ok",
        fields=_fields(
            offer_id=event.offer_id, owner_utterance_id=event.owner_utterance_id,
            input=event.input, choice_utterance_id=event.choice_utterance_id,
            labels=_joined(event.labels), picks=_joined(event.picks),
            renderer_epoch=event.renderer_epoch,
        ), group=event.offer_id,
    ),)


def _project_correction_recognition(
    event: CorrectionRecognitionResolved,
) -> tuple[_EntryDraft, ...]:
    return (_EntryDraft(
        "routing", "decision", "routing.correction_recognition",
        "ok" if event.disposition in {"choice", "picks", "done"} else "refused",
        reason=event.reason or None,
        fields=_fields(
            route=event.route, routing_generation=event.routing_generation,
            disposition=event.disposition, constrained_text=event.constrained_text,
            contains_unknown=event.contains_unknown,
            regular_fallback_allowed=event.regular_fallback_allowed,
        ),
    ),)


def _project_mic_state(event: MicStateChanged) -> tuple[_EntryDraft, ...]:
    return (
        _EntryDraft(
            "audio",
            "decision",
            "audio.mic_state_changed",
            "ok",
            fields=_fields(
                old_state=event.old_state,
                new_state=event.new_state,
                origin=event.origin,
            ),
        ),
    )


def _project_grid(event: GridEvent) -> tuple[_EntryDraft, ...]:
    return (_EntryDraft(
        "routing" if event.stage in {"recognition", "action", "shift"} else "state",
        "decision", f"grid.{event.stage}", "info", reason=event.reason,
        fields=_fields(mode=event.mode, epoch=event.epoch, text=event.recognized_text,
                       constrained=event.constrained_text, label=event.label, action=event.action,
                       modifiers=event.modifiers, click_x=event.click_x, click_y=event.click_y,
                       monitor_id=event.monitor_id, dpi=event.dpi, cell_size_px=event.cell_size_px,
                       cells=event.cells, cache=event.cache, cached_bytes=event.cached_bytes,
                       direction=event.direction, step_px=event.step_px,
                       offset_x_px=event.offset_x_px, offset_y_px=event.offset_y_px,
                       sequence_index=event.sequence_index,
                       sequence_length=event.sequence_length,
                       raster_ms=event.raster_ms, present_ms=event.present_ms, ack_ms=event.ack_ms),
    ),)


def _project_show_mode(event: ShowModeChanged) -> tuple[_EntryDraft, ...]:
    return (
        _EntryDraft(
            "state",
            "decision",
            "state.show_mode_changed",
            "ok",
            reason=event.reason,
            fields=_fields(
                transition_id=event.transition_id,
                previous=event.previous,
                mode=event.mode,
                reason=event.reason,
                mode_epoch=event.mode_epoch,
                target_epoch=event.target_epoch,
                target_revision=event.target_revision,
                routing_generation=event.routing_generation,
            ),
        ),
    )


def _project_show_targets(event: ShowTargetsChanged) -> tuple[_EntryDraft, ...]:
    return (
        _EntryDraft(
            "state",
            "decision",
            "state.show_targets_changed",
            "ok" if event.reason not in {"failure", "refresh_failed"} else "refused",
            reason=event.reason,
            fields=_fields(
                transition_id=event.transition_id,
                action=event.action,
                reason=event.reason,
                target_epoch=event.target_epoch,
                target_revision=event.target_revision,
                capture_stage=event.capture_stage,
                target_count=event.target_count,
                foreground_window=event.foreground_window,
                omitted_occluded=event.omitted_occluded,
                truncated=event.truncated,
                capture_ms=event.capture_ms,
                paint_ms=event.paint_ms,
                ready_ms=event.ready_ms,
                detail=event.detail,
            ),
        ),
    )


def _project_show_recognition(
    event: ShowRecognitionResolved,
) -> tuple[_EntryDraft, ...]:
    return (
        _EntryDraft(
            "routing",
            "decision",
            "routing.show_recognition",
            (
                "ok"
                if event.disposition
                in {
                    "number",
                    "number_executed",
                    "pointer",
                    "pointer_executed",
                    "refresh_started",
                    "turn_off",
                    "fall_through",
                }
                else "refused"
            ),
            reason=event.reason,
            fields=_fields(
                routing_mode=event.routing_mode,
                routing_generation=event.routing_generation,
                mode=event.mode,
                mode_epoch=event.mode_epoch,
                target_epoch=event.target_epoch,
                target_revision=event.target_revision,
                disposition=event.disposition,
                reason=event.reason,
                number=event.number,
                action=event.action,
                modifiers=",".join(event.modifiers) or None,
                preflight_status=event.preflight_status,
                click_status=event.click_status,
                click_x=event.click_x,
                click_y=event.click_y,
                constrained_text=event.constrained_text,
                general_veto=event.general_veto,
            ),
        ),
    )


def _project_show_refusal(
    event: ShowTransitionRefused,
) -> tuple[_EntryDraft, ...]:
    return (
        _EntryDraft(
            "state",
            "decision",
            "state.show_transition_refused",
            "refused",
            reason=event.reason,
            fields=_fields(
                transition_id=event.transition_id,
                requested=event.requested,
                reason=event.reason,
            ),
        ),
    )


def _project_utterance_outcome(
    event: UtteranceOutcome,
) -> tuple[_EntryDraft, ...]:
    return (
        _EntryDraft(
            "outcome",
            "decision",
            "outcome.utterance",
            _status_outcome(event.status),
            reason=event.primary_failure_reason or event.status,
            fields=_fields(
                status=event.status,
                terminal_stage=event.terminal_stage,
                primary_failure_reason=event.primary_failure_reason,
                secondary_failure_reason=event.secondary_failure_reason,
                snapshot_id=event.snapshot_id,
                total_ops=event.total_ops,
                executed_ops=event.executed_ops,
                effect_evidence=event.effect_evidence,
                state_transaction_id=event.state_transaction_id,
                state_commit_disposition=event.state_commit_disposition,
                resulting_state_epoch=event.resulting_state_epoch,
            ),
        ),
    )


def _project_timing_ledger(
    event: UtteranceTimingLedger,
) -> tuple[_EntryDraft, ...]:
    # Decision-free evidence: every field, in ledger order, never a verdict.
    return (
        _EntryDraft(
            "timing",
            "diagnostic",
            "timing.ledger",
            "info",
            reason=event.route,
            fields=tuple(
                (name, _value(getattr(event, name)))
                for name in event.__dataclass_fields__
                if name != "utterance_id"
            ),
        ),
    )


_Projector = Callable[[Any], tuple[_EntryDraft, ...]]
PROJECTION_TABLE: Mapping[type[Any], _Projector] = MappingProxyType(
    {
        # Application preference failures are diagnostic-only until failure UI is designed.
        ApplicationInteractionEvent: lambda event: (),
        ApplicationSwitchResolved: lambda event: (),
        ContextCaptured: _project_context,
        ContextStatusChanged: _project_context_status,
        TextTargetResolutionObserved: _project_text_target,
        ExecutionObservationCaptured: _project_execution_observation,
        EffectiveInsertionContextResolved: (
            _project_effective_insertion_context
        ),
        UtteranceRecognized: _project_immediate_recognition,
        QualityRecognitionResolved: _project_quality_resolved,
        QualityRecognitionSuppressed: _project_quality_suppressed,
        QualityCommandFallbackResolved: _project_quality_command_fallback,
        FormattingDisputeResolved: _project_formatting_dispute,
        RecognitionArbitrated: _project_arbitration,
        CommandMatched: _project_command_matched,
        CommandProgramResolved: _project_program_resolved,
        CommandProgramAdmission: _project_program_admission,
        CommandProgramStepOutcome: _project_step_outcome,
        CommandProgramOutcome: _project_program_outcome,
        MixedTextConsumed: _project_mixed_text,
        MixedTextQuarantineChanged: _project_quarantine,
        LastDictationRecorded: _project_last_dictation,
        LexiconChanged: _project_lexicon_changed,
        LexiconProposalDiscarded: _project_lexicon_proposal_discarded,
        LexiconPersistenceFailed: _project_lexicon_persistence_failed,
        DictationContinuity: _project_continuity,
        PreviousDictationCommandResolved: _project_previous_dictation,
        CorrectionOffered: _project_correction_offered,
        CorrectionResolved: _project_correction_resolved,
        CorrectionLearningUpdated: _project_correction_learning,
        CorrectionNotice: _project_correction_notice,
        CorrectionRecognitionResolved: _project_correction_recognition,
        CorrectionPicksChanged: _project_correction_picks,
        CommandRejected: _project_command_rejected,
        PlanExecuted: _project_plan_executed,
        MicStateChanged: _project_mic_state,
        ShowRecognitionResolved: _project_show_recognition,
        ShowTargetsChanged: _project_show_targets,
        ShowModeChanged: _project_show_mode,
        GridEvent: _project_grid,
        ShowTransitionRefused: _project_show_refusal,
        UtteranceTimingLedger: _project_timing_ledger,
        UtteranceOutcome: _project_utterance_outcome,
    }
)


def project_runtime_event(
    event: RuntimeEvent,
    *,
    sequence_start: int = 0,
    late: bool = False,
) -> tuple[ExplanationEntry, ...]:
    """Project one privacy-safe runtime event through the sole projection table."""

    projector = PROJECTION_TABLE.get(type(event))
    if projector is None:
        raise TypeError(
            f"runtime event has no explanation projection: {type(event).__name__}"
        )
    drafts = projector(event)
    return tuple(
        ExplanationEntry(
            layer=draft.layer,
            level=draft.level,
            code=draft.code,
            outcome=draft.outcome,
            reason=draft.reason,
            fields=draft.fields,
            group=draft.group,
            source_event=type(event).__name__,
            sequence=sequence_start + index,
            late=late,
        )
        for index, draft in enumerate(drafts)
    )


@dataclass
class _MutableExplanation:
    utterance_id: str
    entries: list[ExplanationEntry] = field(default_factory=list)
    terminal_status: UtteranceStatus | None = None
    terminal_stage: ProgramTerminalStage | None = None
    primary_failure_reason: str | None = None
    secondary_failure_reason: str | None = None
    terminal_text: str | None = None
    terminal_text_length: int = 0
    terminal_snapshot_id: str | None = None
    terminal_total_ops: int = 0
    truncated: bool = False
    projection_errors: int = 0
    collection_gaps: list[str] = field(default_factory=list)
    next_sequence: int = 0
    event_count: int = 0
    revision: int = 0
    diagnostic_only_revision: bool = False

    @property
    def finalized(self) -> bool:
        return self.terminal_status is not None


_ProjectEvent = Callable[[RuntimeEvent], tuple[ExplanationEntry, ...]]
_WAKE = object()


class ExplanationCollector:
    """Bounded non-blocking queue plus process-lifetime explanation ring."""

    def __init__(
        self,
        *,
        retention_count: int = 50,
        entry_cap: int = 256,
        pending_event_queue_bound: int = 1024,
        projector: _ProjectEvent = project_runtime_event,
        monotonic: Callable[[], float] = time.monotonic,
        thread_factory: Callable[..., threading.Thread] = threading.Thread,
    ) -> None:
        for name, value in (
            ("retention_count", retention_count),
            ("entry_cap", entry_cap),
            ("pending_event_queue_bound", pending_event_queue_bound),
        ):
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value <= 0
            ):
                raise ValueError(f"{name} must be a positive integer")
        self.retention_count = retention_count
        self.entry_cap = entry_cap
        self.pending_event_queue_bound = pending_event_queue_bound
        self._projector = projector
        self._monotonic = monotonic
        self._thread_factory = thread_factory
        self._queue: queue.Queue[RuntimeEvent | object] = queue.Queue(
            maxsize=pending_event_queue_bound
        )
        self._condition = threading.Condition()
        self._records: OrderedDict[str, _MutableExplanation] = OrderedDict()
        self._correction_execution_owner: dict[str, str] = {}
        self._evicted_order: deque[str] = deque(
            maxlen=max(4, retention_count * 4)
        )
        self._evicted_ids: set[str] = set()
        self._pending_gaps: OrderedDict[str, list[str]] = OrderedDict()
        self._thread: threading.Thread | None = None
        self._started = False
        self._accepting = True
        self._stop_requested = False
        self._shutdown_deadline: float | None = None
        self._abandon_pending = False
        self._active_utterance_id: str | None = None
        self._events_submitted = 0
        self._events_processed = 0
        self._queue_high_water_mark = 0
        self._queue_overflow_drops = 0
        self._empty_utterance_id_drops = 0
        self._evicted_event_drops = 0
        self._projection_errors = 0
        self._shutdown_undrained_events = 0

    def start(self) -> None:
        with self._condition:
            if self._started:
                return
            self._started = True
            try:
                self._thread = self._thread_factory(
                    target=self._run,
                    name="voice-muffin-explanations",
                    daemon=True,
                )
                self._thread.start()
            except BaseException:
                self._thread = None
                self._started = False
                raise

    def submit(self, event: RuntimeEvent) -> bool:
        """Offer one event without waiting for projection or storage."""

        with self._condition:
            # External runtime events intentionally have no utterance bucket.
            # Count and discard them before they consume bounded queue capacity.
            if not getattr(event, "utterance_id", ""):
                self._empty_utterance_id_drops += 1
                return False
            if not self._accepting:
                self._record_gap_locked(
                    getattr(event, "utterance_id", ""),
                    "collector_not_accepting",
                )
                return False
        try:
            self._queue.put_nowait(event)
        except queue.Full:
            with self._condition:
                self._queue_overflow_drops += 1
                self._record_gap_locked(
                    getattr(event, "utterance_id", ""),
                    "queue_overflow",
                )
                self._condition.notify_all()
            return False
        with self._condition:
            self._events_submitted += 1
            self._queue_high_water_mark = max(
                self._queue_high_water_mark,
                self._queue.qsize(),
            )
            self._condition.notify_all()
        return True

    def get(self, utterance_id: str) -> UtteranceExplanation | None:
        with self._condition:
            record = self._records.get(utterance_id)
            return None if record is None else self._snapshot_locked(record)

    def last(self, count: int = 1) -> tuple[UtteranceExplanation, ...]:
        if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
            raise ValueError("explanation count must be positive")
        with self._condition:
            records = tuple(self._records.values())[-count:]
            return tuple(self._snapshot_locked(record) for record in records)

    def wait_for_finalized(
        self,
        utterance_id: str,
        timeout: float = 1.0,
    ) -> UtteranceExplanation | None:
        if timeout < 0:
            raise ValueError("wait timeout must be non-negative")
        deadline = self._monotonic() + timeout
        with self._condition:
            while True:
                record = self._records.get(utterance_id)
                if record is not None and record.finalized:
                    return self._snapshot_locked(record)
                remaining = deadline - self._monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(timeout=remaining)

    def wait_for_revision(
        self,
        utterance_id: str,
        after_revision: int,
        timeout: float = 1.0,
    ) -> UtteranceExplanation | None:
        """Wait for a newer immutable snapshot on a background consumer."""

        if (
            not isinstance(after_revision, int)
            or isinstance(after_revision, bool)
            or after_revision < 0
        ):
            raise ValueError("after_revision must be non-negative")
        if timeout < 0:
            raise ValueError("wait timeout must be non-negative")
        deadline = self._monotonic() + timeout
        with self._condition:
            while True:
                record = self._records.get(utterance_id)
                if record is not None and record.revision > after_revision:
                    return self._snapshot_locked(record)
                if utterance_id in self._evicted_ids:
                    return None
                if (
                    not self._accepting
                    and self._events_processed >= self._events_submitted
                ):
                    return None
                remaining = deadline - self._monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(timeout=remaining)

    def flush(self, timeout: float = 1.0) -> bool:
        """Wait for every event accepted before this call to be processed."""

        if timeout < 0:
            raise ValueError("flush timeout must be non-negative")
        deadline = self._monotonic() + timeout
        with self._condition:
            target = self._events_submitted
            while self._events_processed < target:
                remaining = deadline - self._monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(timeout=remaining)
            return True

    def shutdown(self, timeout: float = 1.0) -> bool:
        """Drain within the deadline, then abandon and report any remainder."""

        if timeout < 0:
            raise ValueError("shutdown timeout must be non-negative")
        self.start()
        deadline = self._monotonic() + timeout
        with self._condition:
            self._accepting = False
            self._stop_requested = True
            self._shutdown_deadline = deadline
            thread = self._thread
            self._condition.notify_all()
        try:
            self._queue.put_nowait(_WAKE)
        except queue.Full:
            pass
        assert thread is not None
        thread.join(timeout=max(0.0, deadline - self._monotonic()))
        if not thread.is_alive():
            return True
        with self._condition:
            # The wake sentinel is queue plumbing, not a dropped runtime event.
            remainder = max(
                0,
                self._events_submitted - self._events_processed,
            )
            if self._active_utterance_id is not None:
                self._record_gap_locked(
                    self._active_utterance_id,
                    "shutdown_undrained",
                )
            self._shutdown_undrained_events += remainder
            self._abandon_pending = True
            self._condition.notify_all()
        return False

    def diagnostics(self) -> ExplanationCollectorDiagnostics:
        with self._condition:
            return ExplanationCollectorDiagnostics(
                events_submitted=self._events_submitted,
                events_processed=self._events_processed,
                queue_high_water_mark=self._queue_high_water_mark,
                queue_overflow_drops=self._queue_overflow_drops,
                empty_utterance_id_drops=self._empty_utterance_id_drops,
                evicted_event_drops=self._evicted_event_drops,
                projection_errors=self._projection_errors,
                shutdown_undrained_events=self._shutdown_undrained_events,
            )

    def _run(self) -> None:
        while True:
            with self._condition:
                if self._abandon_pending:
                    self._drop_pending_after_shutdown()
                    return
                deadline = self._shutdown_deadline
                should_stop = self._stop_requested and self._queue.empty()
                deadline_expired = (
                    deadline is not None and self._monotonic() >= deadline
                )
            if should_stop:
                return
            if deadline_expired:
                with self._condition:
                    self._abandon_pending = True
                continue
            try:
                item = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue
            if item is _WAKE:
                self._queue.task_done()
                continue
            event = cast(RuntimeEvent, item)
            utterance_id = getattr(event, "utterance_id", "")
            with self._condition:
                self._active_utterance_id = utterance_id
            try:
                self._process_event(event)  # type: ignore[arg-type]
            finally:
                self._queue.task_done()
                with self._condition:
                    self._active_utterance_id = None
                    self._events_processed += 1
                    self._condition.notify_all()

    def _process_event(self, event: RuntimeEvent) -> None:
        utterance_id = getattr(event, "utterance_id", "")
        if not utterance_id:
            with self._condition:
                self._projection_errors += 1
            return
        with self._condition:
            # Click execution has no speech record; join its outcome to the offer owner.
            if (isinstance(event, CorrectionResolved) and event.execution_id is not None
                    and event.execution_id.startswith("correction-click:")
                    and event.owner_utterance_id not in self._evicted_ids):
                self._correction_execution_owner[event.execution_id] = event.owner_utterance_id
            utterance_id = self._correction_execution_owner.get(utterance_id, utterance_id)
            if utterance_id in self._evicted_ids:
                self._evicted_event_drops += 1
                self._condition.notify_all()
                return
            record = self._records.get(utterance_id)
            late = record.finalized if record is not None else False
        try:
            projected = self._projector(event)
        except Exception:  # noqa: BLE001 -- projection is an isolated diagnostics boundary.
            projected = ()
            with self._condition:
                self._projection_errors += 1
                record = self._record_for_locked(utterance_id)
                record.projection_errors += 1
                if "projection_error" not in record.collection_gaps:
                    record.collection_gaps.append("projection_error")
        with self._condition:
            record = self._record_for_locked(utterance_id)
            resequenced = tuple(
                replace(
                    entry,
                    sequence=record.next_sequence + index,
                    late=late,
                )
                for index, entry in enumerate(projected)
            )
            # Reserve one entry for the explicit terminal row so detail-heavy
            # utterances remain explainable even when they hit the cap.
            capacity = (
                self.entry_cap
                if isinstance(event, UtteranceOutcome)
                else max(0, self.entry_cap - 1)
            )
            remaining = max(0, capacity - len(record.entries))
            record.entries.extend(resequenced[:remaining])
            record.next_sequence += len(resequenced[:remaining])
            if len(resequenced) > remaining:
                record.truncated = True
                if "entry_cap" not in record.collection_gaps:
                    record.collection_gaps.append("entry_cap")
            record.event_count += 1
            if isinstance(event, UtteranceOutcome) and not record.finalized:
                record.terminal_status = event.status
                record.terminal_stage = event.terminal_stage
                record.primary_failure_reason = event.primary_failure_reason
                record.secondary_failure_reason = event.secondary_failure_reason
                record.terminal_text = event.text or None
                record.terminal_text_length = event.text_length
                record.terminal_snapshot_id = event.snapshot_id
                record.terminal_total_ops = event.total_ops
            elif (
                isinstance(event, UtteranceOutcome)
                and "duplicate_terminal_event" not in record.collection_gaps
            ):
                record.collection_gaps.append("duplicate_terminal_event")
            record.revision += 1
            record.diagnostic_only_revision = (
                late
                and bool(resequenced)
                and all(
                    entry.level == "diagnostic"
                    for entry in resequenced
                )
            )
            self._condition.notify_all()

    def _record_for_locked(self, utterance_id: str) -> _MutableExplanation:
        record = self._records.get(utterance_id)
        if record is not None:
            return record
        while len(self._records) >= self.retention_count:
            evicted_id, _ = self._records.popitem(last=False)
            self._correction_execution_owner = {
                execution_id: owner_id
                for execution_id, owner_id in self._correction_execution_owner.items()
                if owner_id != evicted_id
            }
            self._remember_evicted_locked(evicted_id)
        record = _MutableExplanation(utterance_id)
        pending = self._pending_gaps.pop(utterance_id, ())
        record.collection_gaps.extend(pending)
        self._records[utterance_id] = record
        return record

    def _remember_evicted_locked(self, utterance_id: str) -> None:
        if len(self._evicted_order) == self._evicted_order.maxlen:
            oldest = self._evicted_order.popleft()
            self._evicted_ids.discard(oldest)
        self._evicted_order.append(utterance_id)
        self._evicted_ids.add(utterance_id)

    def _record_gap_locked(self, utterance_id: str, gap: str) -> None:
        if not utterance_id:
            return
        record = self._records.get(utterance_id)
        if record is not None:
            if gap not in record.collection_gaps:
                record.collection_gaps.append(gap)
                record.revision += 1
                record.diagnostic_only_revision = record.finalized
            return
        if utterance_id in self._evicted_ids:
            self._evicted_event_drops += 1
            return
        gaps = self._pending_gaps.setdefault(utterance_id, [])
        if gap not in gaps:
            gaps.append(gap)
        self._pending_gaps.move_to_end(utterance_id)
        while len(self._pending_gaps) > self.retention_count * 2:
            self._pending_gaps.popitem(last=False)

    def _drop_pending_after_shutdown(self) -> None:
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                return
            try:
                if item is not _WAKE:
                    utterance_id = getattr(item, "utterance_id", "")
                    with self._condition:
                        self._record_gap_locked(
                            utterance_id,
                            "shutdown_undrained",
                        )
                        self._events_processed += 1
            finally:
                self._queue.task_done()

    def _snapshot_locked(
        self,
        record: _MutableExplanation,
    ) -> UtteranceExplanation:
        present_layers = {entry.layer for entry in record.entries}
        return UtteranceExplanation(
            utterance_id=record.utterance_id,
            entries=tuple(record.entries),
            terminal_status=record.terminal_status,
            terminal_stage=record.terminal_stage,
            primary_failure_reason=record.primary_failure_reason,
            secondary_failure_reason=record.secondary_failure_reason,
            gap_layers=tuple(
                layer
                for layer in _STAGE_LAYERS
                if layer not in present_layers
            ),
            truncated=record.truncated,
            projection_errors=record.projection_errors,
            terminal_text=record.terminal_text,
            terminal_text_length=record.terminal_text_length,
            terminal_snapshot_id=record.terminal_snapshot_id,
            terminal_total_ops=record.terminal_total_ops,
            collection_gaps=tuple(record.collection_gaps),
            event_count=record.event_count,
            revision=record.revision,
            diagnostic_only_revision=record.diagnostic_only_revision,
        )


__all__ = [
    "ENTRY_OUTCOMES",
    "EXPLANATION_LAYERS",
    "EXPLANATION_LEVELS",
    "PROJECTION_TABLE",
    "EntryOutcome",
    "ExplanationCollector",
    "ExplanationCollectorDiagnostics",
    "ExplanationEntry",
    "ExplanationLayer",
    "ExplanationLevel",
    "UtteranceExplanation",
    "project_runtime_event",
]
