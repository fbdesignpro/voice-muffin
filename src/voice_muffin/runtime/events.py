# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, get_args

from voice_muffin.commands.model import (
    PAYLOAD_BOUNDARY_STATUSES,
    CommandMatch,
    ExecutionStatus,
    InterpretationRepair,
    LastDictationVerb,
    MicState,
    PayloadBoundaryStatus,
    PayloadOwner,
    PayloadTextPolicy,
    ProgramForm,
    RiskLevel,
)
from voice_muffin.commands.text_target_diagnostics import TextTargetDiagnostics
from voice_muffin.context.directive_state import (
    CapsMode,
    DirectiveAxis,
    DirectiveStateSchemaVersion,
    DirectiveStateSlot,
    NextTokenCase,
    NumberStyle,
    WordJoinMode,
)
from voice_muffin.context.model import (
    AdjacentEdgeStatus,
    CaretDiagnostics,
    ContextConsistency,
    ContextHint,
    QuoteRole,
    Rect,
    ShowMode,
    WindowRef,
)
from voice_muffin.context.state_store import (
    StateCommitDisposition,
    StateCommitReceiptRole,
)
from voice_muffin.core.events import SpeechEndReason
from voice_muffin.insertion.context_view import (
    EFFECTIVE_INSERTION_CONTEXT_MAX_CHARS,
    AdjacentContextSource,
    EffectiveInsertionContextSource,
    FinalTargetReliability,
    InsertionCaptureDiagnostics,
)
from voice_muffin.insertion.model import (
    InsertionPolicyName,
    InsertionPolicySource,
)
from voice_muffin.lexicon.correction_candidates import (
    CorrectionCandidate,
    CorrectionColumn,
    CorrectionExclusion,
)
from voice_muffin.lexicon.learning import LEARNING_DISPOSITIONS, KeyDelta
from voice_muffin.lexicon.model import (
    LEXICON_CHANGE_REASONS,
    LexiconChangeReason,
    LexiconLoadError,
)
from voice_muffin.lexicon.proposal import LexiconProposalStatus
from voice_muffin.lexicon.scoring import LexiconContextSource
from voice_muffin.platform.base import CaptureGroup, EffectEvidence
from voice_muffin.recognition.model import (
    ARBITRATION_STATUSES,
    COMMAND_SHAPES,
    ArbitrationStatus,
    BiasVocabularyMode,
    CommandShape,
    ImmediateSource,
    RecognitionOption,
    RecognitionRoutingMode,
    RecognitionSource,
    RecognitionStatus,
    RecognitionTextTrace,
    TimingUnavailableReason,
)
from voice_muffin.recognition.quality import (
    PayloadFallbackDisposition,
    PayloadFallbackReason,
    QualityAdapterStatus,
    QualityPurpose,
    QualityStatus,
    QualityUse,
)
from voice_muffin.recognition.show_numbers import (
    SHOW_UTTERANCE_DISPOSITIONS,
    ShowUtteranceDisposition,
)
from voice_muffin.runtime.context_status import (
    STATUS_SOURCES,
    ContextStatus,
    StatusSource,
)
from voice_muffin.runtime.dictation_context import (
    DictationContextMode,
    DictationContextUpdate,
    DictationTargetMatch,
)
from voice_muffin.runtime.last_dictation import (
    LAST_DICTATION_REASON_CLASSIFICATIONS,
    LastDictationReasonCode,
)
from voice_muffin.transcription.model import (
    BoundaryDecisionStatus,
    BoundarySide,
    BoundarySpaceReason,
    BoundarySpaceSideStatus,
    CapitalizationOutcome,
    GuidelinePropertyPath,
    LexicalTargetKind,
    LexiconRenderDecision,
    ReplacementRenderDecision,
    TextJoin,
)
from voice_muffin.transcription.numbers import NumberRenderDecision
from voice_muffin.transcription.replacements import ShadowedReplacementForm

MicChangeOrigin: TypeAlias = Literal["command", "hotkey", "gui", "api"]
ShowModeChangeReason: TypeAlias = Literal[
    "command",
    "navigation",
    "transient_unknown",
    "show_off",
    "click",
    "stale_target",
    "failure",
    "escape",
    "user_input",
    "focus_change",
    "input_monitor_failed",
    "no_targets",
    "capture_failed",
    "renderer_failed",
    "refresh_failed",
    "recognition_unavailable",
    "microphone_off",
    "session_stop",
]
ShowTransitionRefusalReason: TypeAlias = Literal[
    "show_disabled",
    "show_unavailable",
    "transition_busy",
    "capture_failed",
    "no_targets",
    "renderer_failed",
    "input_monitor_unavailable",
]
ShowTargetsAction: TypeAlias = Literal[
    "shown",
    "hidden",
    "refreshed",
    "extended",
    "extension_failed",
]
ShowTargetsCaptureStage: TypeAlias = Literal["foreground", "final"]
ShowTargetsChangeReason: TypeAlias = Literal[
    "command",
    "navigation",
    "unknown",
    "show_off",
    "click",
    "focus_change",
    "escape",
    "user_input",
    "stale_target",
    "failure",
    "refresh_failed",
    "recognition_unavailable",
    "input_monitor_failed",
    "microphone_off",
    "session_stop",
]
ShowRecognitionDisposition: TypeAlias = ShowUtteranceDisposition | Literal[
    "number_executed",
    "number_refused",
    "pointer_executed",
    "pointer_refused",
    "refresh_started",
]
ShowClickStatus: TypeAlias = Literal[
    "success",
    "refused",
    "partial_failure",
    "error",
]

_SHOW_MODES = frozenset(get_args(ShowMode))
_SHOW_MODE_CHANGE_REASONS = frozenset(get_args(ShowModeChangeReason))
_SHOW_TRANSITION_REFUSAL_REASONS = frozenset(
    get_args(ShowTransitionRefusalReason)
)
_SHOW_TARGET_ACTIONS = frozenset(get_args(ShowTargetsAction))
_SHOW_TARGET_CHANGE_REASONS = frozenset(get_args(ShowTargetsChangeReason))
_SHOW_RECOGNITION_DISPOSITIONS = frozenset(
    (
        *SHOW_UTTERANCE_DISPOSITIONS,
        "number_executed",
        "number_refused",
        "pointer_executed",
        "pointer_refused",
        "refresh_started",
    )
)

if TYPE_CHECKING:
    from voice_muffin.runtime.guarded_text import (
        CanonicalTextEffectRecord,
        ExecutionMode,
        TextDeliveryStatus,
        TextDeliveryTermination,
        TextEffectDisposition,
    )

CaptureEventSource: TypeAlias = Literal["prefetch", "fresh", "degraded", "disabled"]
UtteranceStatus: TypeAlias = (
    ExecutionStatus
    | Literal[
        "transcribed",
        "unmatched",
        "mic_asleep",
        "rejected",
        "partial_failure",
        "cancelled",
    ]
)
ProgramStepStatus: TypeAlias = ExecutionStatus | Literal["not_started_after_failure"]
ProgramStatus: TypeAlias = Literal[
    "success",
    "partial_failure",
    "cancelled",
    "internal_error",
    "rejected",
]
ProgramTerminalStage: TypeAlias = Literal[
    "admission",
    "commands",
    "observation",
    "payload",
    "render",
    "text_effect",
    "state_commit",
    "consumer",
    "complete",
]
TextRenderStatus: TypeAlias = Literal[
    "not_requested",
    "prepared",
    "failed",
]


@dataclass(frozen=True)
class ContextCaptured:
    utterance_id: str
    source: CaptureEventSource
    snapshot_id: str
    requested_groups: frozenset[CaptureGroup]
    obtained_groups: frozenset[CaptureGroup]
    capture_duration_ms: float
    barrier_wait_ms: float
    environment_generation: int
    voice_muffin_state_epoch: int
    consistency: ContextConsistency
    unavailable_fields: tuple[str, ...] = ()
    approximate_fields: tuple[str, ...] = ()
    truncated_fields: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    error_details: tuple[str, ...] = ()
    hints: tuple[ContextHint, ...] = ()
    invalidation_status: str = "not_started"
    invalidation_running: bool = False
    invalidation_counts: tuple[tuple[str, int], ...] = ()
    recognition_strategy: Literal["mixed"] = "mixed"
    caret: CaretDiagnostics = field(default_factory=CaretDiagnostics)
    is_password: bool | None = None
    permission_denied_fields: tuple[str, ...] = ()
    # Preserve admission state even when this utterance later sleeps or wakes the mic.
    mic_state: MicState = "awake"

    @property
    def generation(self) -> int:
        return self.environment_generation

    @property
    def state_epoch(self) -> int:
        return self.voice_muffin_state_epoch

    @property
    def wait_ms(self) -> float:
        return self.barrier_wait_ms

    @property
    def consistency_status(self) -> str:
        return self.consistency.status

    @property
    def consistency_details(self) -> tuple[str, ...]:
        return self.consistency.details


SamplerTrigger: TypeAlias = Literal["settle", "heartbeat"]
SamplerBackoff: TypeAlias = Literal["none", "slow_window"]
SamplerCaptureStatus: TypeAlias = Literal["captured", "timed_out"]


@dataclass(frozen=True)
class SamplerDiagnostics:
    """Why and how the M123 sampler took one status sample."""

    trigger: SamplerTrigger
    settle_ms: int
    backoff: SamplerBackoff = "none"
    capture: SamplerCaptureStatus = "captured"

    def __post_init__(self) -> None:
        if self.trigger not in get_args(SamplerTrigger):
            raise ValueError(f"unsupported sampler trigger: {self.trigger!r}")
        if self.backoff not in get_args(SamplerBackoff):
            raise ValueError(f"unsupported sampler backoff: {self.backoff!r}")
        if self.capture not in get_args(SamplerCaptureStatus):
            raise ValueError(f"unsupported sampler capture status: {self.capture!r}")
        if type(self.settle_ms) is not int or self.settle_ms < 0:
            raise ValueError("sampler settle_ms must be a non-negative integer")


@dataclass(frozen=True)
class ContextStatusChanged:
    """One advisory context classification; never an utterance's endpoint evidence.

    Carries no document or surrounding text. Window titles and app names are
    ordinary local diagnostics and are not redacted (AGENTS.md usability rule).
    """

    utterance_id: str
    source: StatusSource
    status: ContextStatus
    snapshot_id: str | None = None
    captured_monotonic: float | None = None
    capture_duration_ms: float | None = None
    capture_groups_obtained: frozenset[CaptureGroup] = frozenset()
    app_name: str | None = None
    window_title: str | None = None
    focus_role: str | None = None
    hints: tuple[ContextHint, ...] = ()
    # Present only for source="status_sample" (M123).
    sampler: SamplerDiagnostics | None = None
    # The window the evidence describes (or, for foreground_change, the new
    # foreground); the session compares it with the live foreground stamp.
    active_window: WindowRef | None = None

    def __post_init__(self) -> None:
        if self.source not in STATUS_SOURCES:
            raise ValueError(f"unsupported context status source: {self.source!r}")
        if not isinstance(self.status, ContextStatus):
            raise TypeError("context status event requires a ContextStatus")
        if self.sampler is not None and not isinstance(self.sampler, SamplerDiagnostics):
            raise TypeError("context status sampler diagnostics must be SamplerDiagnostics")

    @property
    def environment_generation(self) -> int:
        return self.status.environment_generation

    @property
    def is_password(self) -> bool | None:
        # Observe-only display evidence (AGENTS.md core design decision).
        return self.status.is_password


@dataclass(frozen=True)
class TextTargetResolutionObserved:
    """The selected caret lookup's context and result, not an execution claim."""

    utterance_id: str
    diagnostics: TextTargetDiagnostics
    capture_source: CaptureEventSource | Literal["unknown"] = "unknown"
    capture_identity_status: Literal["matched", "missing", "mismatch"] = "missing"
    program_id: str | None = None
    candidate_id: str | None = None
    requested_groups: frozenset[CaptureGroup] = frozenset()
    obtained_groups: frozenset[CaptureGroup] = frozenset()


@dataclass(frozen=True)
class ExecutionObservationCaptured:
    """Bounded diagnostics for one conditional post-effect capture attempt."""

    utterance_id: str
    program_id: str
    parent_context_id: str
    status: Literal[
        "captured",
        "captured_degraded",
        "captured_unsafe",
        "cancelled",
        "timeout",
        "stale",
        "capture_failed",
    ]
    requested_fields: tuple[str, ...]
    requested_groups: frozenset[CaptureGroup]
    observed_after_step_index: int
    required_fields: tuple[str, ...] = ()
    advisory_fields: tuple[str, ...] = ()
    obtained_fields: tuple[str, ...] = ()
    unavailable_required_fields: tuple[str, ...] = ()
    unavailable_advisory_fields: tuple[str, ...] = ()
    environment_generation: int | None = None
    directive_epoch: int | None = None
    captured_monotonic: float | None = None
    details: str = ""
    hints: tuple[ContextHint, ...] = ()


@dataclass(frozen=True)
class EffectiveInsertionContextResolved:
    """The exact bounded context supplied to one text renderer."""

    utterance_id: str
    program_id: str
    final_target_evidence_id: str
    source: EffectiveInsertionContextSource
    left_text: str
    right_text: str
    left_edge: AdjacentEdgeStatus
    right_edge: AdjacentEdgeStatus
    left_object_barrier_applied: bool
    right_object_barrier_applied: bool
    replacing_selection: bool
    left_context_source: AdjacentContextSource
    right_context_source: AdjacentContextSource
    left_text_reaches_document_start: bool
    right_text_reaches_document_end: bool
    left_text_truncated: bool
    right_text_truncated: bool
    is_password: bool | None
    editable: bool | None
    target_reliability: FinalTargetReliability
    left_text_length: int = 0
    right_text_length: int = 0
    text_redacted: bool = False
    capture_diagnostics: InsertionCaptureDiagnostics | None = None
    resolution_mode: DictationContextMode | None = None
    resolution_reason: str | None = None
    continuity_unavailable_reason: str | None = None
    continuity_chain_id: str | None = None
    continuity_source_utterance_id: str | None = None
    left_quote_role: QuoteRole | None = None

    def __post_init__(self) -> None:
        if not self.utterance_id or not self.program_id:
            raise ValueError(
                "effective insertion context event ids must not be empty"
            )
        if not self.final_target_evidence_id:
            raise ValueError(
                "effective insertion context evidence id must not be empty"
            )
        if self.left_quote_role not in {None, "opening", "closing"}:
            raise ValueError("effective insertion context event left quote role is invalid")
        if self.source not in {"endpoint", "execution_observation"}:
            raise ValueError(
                f"unsupported effective insertion context source: {self.source!r}"
            )
        diagnostics = self.capture_diagnostics
        if diagnostics is not None:
            if not isinstance(diagnostics, InsertionCaptureDiagnostics):
                raise TypeError("effective capture event diagnostics must be typed")
            if (
                diagnostics.program_id != self.program_id
                or diagnostics.target_evidence_id != self.final_target_evidence_id
                or (diagnostics.source == "execution_observation")
                != (self.source == "execution_observation")
            ):
                raise ValueError("effective capture event diagnostics belong to another context")
        if self.resolution_mode not in {
            None, "captured", "exact_seed", "app_rule_seed", "inferred_left", "exact"
        }:
            raise ValueError("unsupported effective context resolution mode")
        for name in (
            "resolution_reason", "continuity_unavailable_reason",
            "continuity_chain_id", "continuity_source_utterance_id",
        ):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"effective context {name} must be non-empty text or None")
        if self.left_edge not in {
            "document_edge",
            "contiguous",
            "gapped",
            "unknown",
        } or self.right_edge not in {
            "document_edge",
            "contiguous",
            "gapped",
            "unknown",
        }:
            raise ValueError("effective insertion context edge is invalid")
        for name in (
            "left_object_barrier_applied",
            "right_object_barrier_applied",
            "replacing_selection",
            "left_text_reaches_document_start",
            "right_text_reaches_document_end",
            "left_text_truncated",
            "right_text_truncated",
            "text_redacted",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(
                    f"effective insertion context event {name} must be boolean"
                )
        for name in ("is_password", "editable"):
            value = getattr(self, name)
            if value is not None and type(value) is not bool:
                raise TypeError(
                    f"effective insertion context event {name} must be boolean"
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
            raise ValueError("dictation continuity cannot infer right context")
        if self.target_reliability not in {
            "reliable",
            "known_password",
            "known_noneditable",
            "insufficient",
            "conflicting",
        }:
            raise ValueError(
                "unsupported effective target reliability: "
                f"{self.target_reliability!r}"
            )
        for side in ("left", "right"):
            text = getattr(self, f"{side}_text")
            length_name = f"{side}_text_length"
            length = getattr(self, length_name)
            if not isinstance(text, str):
                raise TypeError(
                    f"effective insertion context event {side} text must be text"
                )
            if len(text) > EFFECTIVE_INSERTION_CONTEXT_MAX_CHARS:
                raise ValueError(
                    f"effective insertion context event {side} text exceeds "
                    "the reviewed bound"
                )
            if length == 0 and text:
                object.__setattr__(self, length_name, len(text))
                length = len(text)
            if (
                not isinstance(length, int)
                or isinstance(length, bool)
                or length < 0
            ):
                raise ValueError(
                    f"effective insertion context event {length_name} "
                    "must be non-negative"
                )
            if not self.text_redacted and length != len(text):
                raise ValueError(
                    f"effective insertion context event {length_name} "
                    "differs from text"
                )
            if length > EFFECTIVE_INSERTION_CONTEXT_MAX_CHARS:
                raise ValueError(
                    f"effective insertion context event {length_name} exceeds "
                    "the reviewed bound"
                )
        if self.text_redacted and (self.left_text or self.right_text):
            raise ValueError(
                "redacted effective insertion context cannot retain text"
            )


@dataclass(frozen=True)
class UtteranceRecognized:
    utterance_id: str
    text: str
    decode_ms: float
    source: ImmediateSource = "general"
    status: RecognitionStatus = "success"
    frame_count: int = 0
    audio_duration_ms: float = 0.0
    decode_duration_ms: float = 0.0
    finalize_duration_ms: float = 0.0
    endpoint_to_final_ms: float = 0.0
    real_time_factor: float = 0.0
    queue_high_water_mark: int = 0
    frame_admission_failures: int = 0
    producer_delay_ms_max: float = 0.0
    pre_roll_frame_age_ms_max: float = 0.0
    capture_callback_gap_ms_max: float = 0.0
    capture_queue_delay_ms_max: float = 0.0
    capture_dropped_chunks: int = 0
    capture_status_frames: int = 0
    detail: str | None = None
    configured_sources: tuple[ImmediateSource, ...] = ("general",)
    enabled_sources: tuple[ImmediateSource, ...] = ("general",)
    admitted_sources: tuple[ImmediateSource, ...] = ("general",)
    routing_mode: RecognitionRoutingMode = "normal"
    routing_generation: int = 0
    regular_fallback_allowed: bool = True
    safety_veto_only: bool = False
    bias_vocabulary_mode: BiasVocabularyMode | None = None
    bias_vocabulary_version: int | None = None
    bias_source_window_count: int = 0
    bias_dynamic_word_count: int = 0
    bias_omitted_oov_count: int = 0
    bias_truncated_count: int = 0
    bias_provider_locale: str | None = None
    bias_literal_candidate_count: int = 0
    bias_generated_candidate_count: int = 0
    bias_provenance_counts: tuple[tuple[str, int], ...] = ()
    bias_dynamic_cap_reached: bool = False
    bias_vocabulary_age_ms: float = 0.0
    contains_unknown: bool = False
    canonical_sample_count: int = 0
    timed_word_count: int = 0
    timing_complete: bool = False
    timing_unavailable_reason: TimingUnavailableReason | None = None
    first_timed_sample: int | None = None
    last_timed_sample: int | None = None
    speech_end_reason: SpeechEndReason | None = None
    text_length: int = 0
    text_character_classes: tuple[str, ...] = ()
    casing_repairs: int = 0
    model_options: tuple[RecognitionOption, ...] = ()
    text_trace: RecognitionTextTrace | None = None


@dataclass(frozen=True)
class QualityRecognitionResolved:
    """A Q0/Qpayload disposition; never an immediate routing candidate."""

    utterance_id: str
    quality_session_id: str | None
    provider_id: str | None
    model_id: str | None
    purpose: QualityPurpose
    status: QualityStatus
    use: QualityUse
    text: str | None
    canonical_start_sample: int | None
    canonical_end_sample: int | None
    started_monotonic: float | None
    completed_monotonic: float | None
    decode_duration_ms: float
    decode_duration_known: bool = True
    finalize_budget_ms: float = 0.0
    audio_duration_ms: float = 0.0
    real_time_factor: float = 0.0
    queue_high_water_mark: int = 0
    frame_admission_failures: int = 0
    producer_delay_ms_max: float = 0.0
    detail: str | None = None
    generation: int = 0
    replayed_sample_count: int = 0
    live_sample_count: int = 0
    handoff_sample: int | None = None
    fallback_reason: PayloadFallbackReason | None = None
    fallback_disposition: PayloadFallbackDisposition | None = None
    text_length: int = 0
    text_character_classes: tuple[str, ...] = ()
    provider_text_trace: RecognitionTextTrace | None = None
    # Quality-worker handshake on the ticket's monotonic clock; None if unreached.
    finish_requested_monotonic: float | None = None
    finish_started_monotonic: float | None = None
    casing_repair_ms: float | None = None
    device: str | None = None
    compute_type: str | None = None


@dataclass(frozen=True)
class QualityRecognitionSuppressed:
    """Diagnostic-only provider completion after a frozen deadline fallback."""

    utterance_id: str
    quality_session_id: str | None
    provider_id: str | None
    model_id: str | None
    purpose: QualityPurpose
    status: QualityAdapterStatus
    completed_monotonic: float
    decode_duration_ms: float
    deadline_lateness_ms: float
    detail: str | None = None
    provider_text_trace: RecognitionTextTrace | None = None


@dataclass(frozen=True)
class QualityCommandFallbackResolved:
    """Effect-free interpretation of Q0 after immediate routing chose plain text."""

    utterance_id: str
    decision: Literal["command", "dictation", "aborted"]
    reason: str
    fast_text: str
    quality_text: str | None = None
    quality_candidate_id: str | None = None
    command_ids: tuple[str, ...] = ()
    directive_ids: tuple[str, ...] = ()
    payload_text: str | None = None
    payload_token_start: int | None = None
    payload_token_end: int | None = None

    def __post_init__(self) -> None:
        if not self.utterance_id or not self.reason:
            raise ValueError("quality command fallback requires utterance and reason")
        if self.decision not in {"command", "dictation", "aborted"}:
            raise ValueError("unsupported quality command fallback decision")
        if self.decision == "command" and self.quality_candidate_id is None:
            raise ValueError("quality command selection requires a candidate identity")


@dataclass(frozen=True)
class FormattingDisputeResolved:
    """Whole-utterance HQ decision before any formatting or insertion effects."""

    utterance_id: str
    decision: Literal["quality", "general_fallback", "aborted"]
    reason: str
    immediate_reason: str
    general_text: str
    bias_text: str
    quality_text: str | None = None
    directive_ids: tuple[str, ...] = ()
    payload_text: str | None = None
    payload_token_start: int | None = None
    payload_token_end: int | None = None


@dataclass(frozen=True)
class RecognitionArbitrated:
    utterance_id: str
    status: ArbitrationStatus
    selected_source: RecognitionSource | None
    reason: str
    candidate_count: int
    selected_shape: CommandShape | None = None
    deduplicated: bool = False
    endpoint_to_selected_plan_ms: float = 0.0
    candidate_directive_repair_counts: tuple[
        tuple[RecognitionSource, int],
        ...,
    ] = ()
    candidate_directive_repairs: tuple[
        tuple[RecognitionSource, tuple[InterpretationRepair, ...]],
        ...,
    ] = ()

    def __post_init__(self) -> None:
        if self.status not in ARBITRATION_STATUSES:
            raise ValueError(
                f"unsupported recognition arbitration status: {self.status!r}"
            )
        if self.selected_shape is not None and self.selected_shape not in COMMAND_SHAPES:
            raise ValueError(
                f"unsupported selected command shape: {self.selected_shape!r}"
            )
        if (
            not isinstance(self.candidate_count, int)
            or isinstance(self.candidate_count, bool)
            or self.candidate_count < 0
        ):
            raise ValueError("arbitration candidate_count must be non-negative")
        if self.endpoint_to_selected_plan_ms < 0:
            raise ValueError(
                "endpoint_to_selected_plan_ms must be non-negative"
            )


@dataclass(frozen=True)
class CommandMatched:
    utterance_id: str
    command_id: str
    slot_values: Mapping[str, Any]
    ranked_alternatives: tuple[CommandMatch, ...]
    route: Literal["exact_single"] = "exact_single"
    source: RecognitionSource | None = None
    repairs: tuple[InterpretationRepair, ...] = ()
    diagnostic_repaired_text: str | None = None


@dataclass(frozen=True)
class CommandProgramStepSelected:
    step_index: int
    command_id: str
    token_start: int
    token_end: int
    risk: RiskLevel
    plan_id: str | None
    slot_values: Mapping[str, Any] = field(default_factory=dict)
    repairs: tuple[InterpretationRepair, ...] = ()


@dataclass(frozen=True)
class DirectiveProgramStepSelected:
    step_index: int
    directive_id: str
    token_start: int
    token_end: int
    axis: str
    lifetime: Literal["one_shot", "persistent"]
    repairs: tuple[InterpretationRepair, ...] = ()


@dataclass(frozen=True)
class CommandProgramResolved:
    utterance_id: str
    candidate_id: str
    source: RecognitionSource
    status: Literal["selected", "rejected"]
    reason: str
    program_id: str | None = None
    endpoint_context_id: str = ""
    endpoint_generation: int = 0
    step_count: int = 0
    steps: tuple[CommandProgramStepSelected, ...] = ()
    program_form: ProgramForm | None = None
    directives: tuple[DirectiveProgramStepSelected, ...] = ()
    payload_owner: PayloadOwner | None = None
    payload_slot_name: str | None = None
    payload_token_start: int | None = None
    payload_token_end: int | None = None
    payload_boundary_status: PayloadBoundaryStatus | None = None
    payload_word_start_sample: int | None = None
    payload_word_end_sample: int | None = None
    recognizer_input_start_sample: int | None = None
    recognizer_input_end_sample: int | None = None
    payload_text_policy: PayloadTextPolicy | None = None
    directive_consumer_required: bool = False
    directive_consumer_available: bool = False
    mixed_text_consumer_required: bool = False
    mixed_text_consumer_available: bool = False
    full_coverage: bool = False
    complete_segmentations: int = 0
    resolved_programs: int = 0
    equivalence_classes: int = 0
    parser_states_explored: int = 0
    parser_path_high_water: int = 0
    parser_work_units: int = 0
    reserved_refusal_command_id: str | None = None
    reserved_refusal_detail_code: str | None = None
    reserved_refusal_token_count: int = 0
    reserved_refusal_item_count: int = 0
    reserved_refusal_output_count: int = 0
    details: str = ""

    def __post_init__(self) -> None:
        if (
            self.payload_boundary_status is not None
            and self.payload_boundary_status not in PAYLOAD_BOUNDARY_STATUSES
        ):
            raise ValueError(
                "unsupported projected payload boundary status: "
                f"{self.payload_boundary_status!r}"
            )


@dataclass(frozen=True)
class CommandProgramAdmission:
    utterance_id: str
    program_id: str
    status: Literal["admitted", "rejected"]
    reason: str
    step_count: int
    platform_effects_total: int
    failed_step_index: int | None = None
    directive_consumer_required: bool = False
    directive_consumer_available: bool = False
    consumer_id: str | None = None
    required_observation_fields: tuple[str, ...] = ()
    execution_observation_required: bool = False
    mixed_text_consumer_required: bool = False
    mixed_text_consumer_available: bool = False


@dataclass(frozen=True)
class CommandRejected:
    utterance_id: str
    text: str
    reason: str
    filtered_command_ids: tuple[str, ...] = ()
    details: str = ""
    text_length: int = 0
    text_character_classes: tuple[str, ...] = ()
    command_id: str | None = None
    rejected_slot_name: str | None = None
    rejected_slot_value: str | None = None
    rejected_slot_value_length: int = 0

    def __post_init__(self) -> None:
        if self.rejected_slot_name is not None and not self.rejected_slot_name:
            raise ValueError("rejected slot name must not be empty")
        if (
            self.rejected_slot_value is not None
            and not isinstance(self.rejected_slot_value, str)
        ):
            raise TypeError("rejected slot value must be text")
        if self.rejected_slot_value is not None and not self.rejected_slot_value_length:
            object.__setattr__(
                self,
                "rejected_slot_value_length",
                len(self.rejected_slot_value),
            )
        if self.rejected_slot_value_length < 0:
            raise ValueError("rejected slot value length must be non-negative")


@dataclass(frozen=True)
class PlanExecuted:
    utterance_id: str
    command_id: str
    status: ExecutionStatus
    ops_summary: str
    plan_ms: float
    execute_ms: float
    details: str = ""
    platform_ops_total: int = 0
    platform_ops_executed: int = 0
    effect_evidence: EffectEvidence = EffectEvidence.NOT_APPLICABLE
    endpoint_to_execution_ms: float | None = None

    @property
    def total_ops(self) -> int:
        return self.platform_ops_total

    @property
    def executed_ops(self) -> int:
        return self.platform_ops_executed


@dataclass(frozen=True)
class MicStateChanged:
    old_state: MicState
    new_state: MicState
    utterance_id: str
    origin: MicChangeOrigin = "command"

    def __post_init__(self) -> None:
        if self.origin not in {"command", "hotkey", "gui", "api"}:
            raise ValueError(f"unsupported mic-change origin: {self.origin!r}")


@dataclass(frozen=True)
class ShowModeChanged:
    """One committed public Show-mode transition."""

    transition_id: str
    utterance_id: str | None
    previous: ShowMode
    mode: ShowMode
    reason: ShowModeChangeReason
    mode_epoch: int
    target_epoch: int | None = None
    routing_generation: int = 0
    target_revision: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.transition_id, str) or not self.transition_id.strip():
            raise ValueError("Show transition id must not be empty")
        object.__setattr__(self, "transition_id", self.transition_id.strip())
        if self.utterance_id is not None:
            if not isinstance(self.utterance_id, str) or not self.utterance_id.strip():
                raise ValueError("Show utterance id must be nonempty or None")
            object.__setattr__(self, "utterance_id", self.utterance_id.strip())
        if self.previous not in _SHOW_MODES or self.mode not in _SHOW_MODES:
            raise ValueError("Show mode change contains an unsupported mode")
        if self.reason not in _SHOW_MODE_CHANGE_REASONS:
            raise ValueError(f"unsupported Show mode-change reason: {self.reason!r}")
        if (
            not isinstance(self.mode_epoch, int)
            or isinstance(self.mode_epoch, bool)
            or self.mode_epoch <= 0
        ):
            raise ValueError("Show mode epoch must be positive")
        if self.target_epoch is not None and (
            not isinstance(self.target_epoch, int)
            or isinstance(self.target_epoch, bool)
            or self.target_epoch <= 0
        ):
            raise ValueError("Show target epoch must be positive or None")
        if self.target_revision is not None and (
            not isinstance(self.target_revision, int)
            or isinstance(self.target_revision, bool)
            or self.target_revision <= 0
        ):
            raise ValueError("Show target revision must be positive or None")
        if (
            not isinstance(self.routing_generation, int)
            or isinstance(self.routing_generation, bool)
            or self.routing_generation < 0
        ):
            raise ValueError("Show routing generation must be non-negative")


@dataclass(frozen=True)
class ShowTargetsChanged:
    """One acknowledged replacement or removal of the displayed target set."""

    transition_id: str
    utterance_id: str | None
    action: ShowTargetsAction
    target_epoch: int | None
    target_count: int
    foreground_window: WindowRef | None
    omitted_occluded: int
    truncated: bool
    capture_ms: float
    reason: ShowTargetsChangeReason
    paint_ms: float = 0.0
    target_revision: int | None = None
    capture_stage: ShowTargetsCaptureStage | None = None
    ready_ms: float = 0.0
    detail: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.transition_id, str) or not self.transition_id.strip():
            raise ValueError("Show target transition id must not be empty")
        object.__setattr__(self, "transition_id", self.transition_id.strip())
        if self.utterance_id is not None:
            if not isinstance(self.utterance_id, str) or not self.utterance_id.strip():
                raise ValueError("Show target utterance id must be nonempty or None")
            object.__setattr__(self, "utterance_id", self.utterance_id.strip())
        if self.action not in _SHOW_TARGET_ACTIONS:
            raise ValueError(f"unsupported Show target action: {self.action!r}")
        if self.target_epoch is not None and (
            not isinstance(self.target_epoch, int)
            or isinstance(self.target_epoch, bool)
            or self.target_epoch <= 0
        ):
            raise ValueError("Show target epoch must be positive or None")
        if self.target_revision is not None and (
            not isinstance(self.target_revision, int)
            or isinstance(self.target_revision, bool)
            or self.target_revision <= 0
        ):
            raise ValueError("Show target revision must be positive or None")
        for name in ("target_count", "omitted_occluded"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"Show target {name} must be non-negative")
        if self.foreground_window is not None and not isinstance(
            self.foreground_window, WindowRef
        ):
            raise TypeError("Show target foreground_window must be a WindowRef or None")
        if not isinstance(self.truncated, bool):
            raise TypeError("Show target truncated must be a boolean")
        if (
            not isinstance(self.capture_ms, int | float)
            or isinstance(self.capture_ms, bool)
            or self.capture_ms < 0
        ):
            raise ValueError("Show target capture_ms must be non-negative")
        for name in ("paint_ms", "ready_ms"):
            value = getattr(self, name)
            if (
                not isinstance(value, int | float)
                or isinstance(value, bool)
                or value < 0
            ):
                raise ValueError(f"Show target {name} must be non-negative")
        if self.capture_stage not in {None, "foreground", "final"}:
            raise ValueError(
                f"unsupported Show target capture stage: {self.capture_stage!r}"
            )
        if not isinstance(self.detail, str):
            raise TypeError("Show target detail must be text")
        object.__setattr__(self, "detail", " ".join(self.detail.split())[:512])
        if self.reason not in _SHOW_TARGET_CHANGE_REASONS:
            raise ValueError(f"unsupported Show target change reason: {self.reason!r}")
        publishes_targets = self.action in {
            "shown",
            "refreshed",
            "extended",
            "extension_failed",
        }
        if publishes_targets and (
            self.target_epoch is None
            or self.target_revision is None
            or self.capture_stage is None
        ):
            raise ValueError(
                "published Show targets require an epoch, revision, and capture stage"
            )
        if self.action == "hidden" and self.target_count:
            raise ValueError("hidden targets must publish target_count=0")


@dataclass(frozen=True)
class ShowRecognitionResolved:
    """The modal Show decision made before ordinary command arbitration."""

    utterance_id: str
    disposition: ShowRecognitionDisposition
    reason: str
    routing_mode: RecognitionRoutingMode
    routing_generation: int
    number: int | None = None
    constrained_text: str | None = None
    general_veto: bool = False
    mode: ShowMode | None = None
    mode_epoch: int = 0
    target_epoch: int | None = None
    target_revision: int | None = None
    preflight_status: str | None = None
    click_status: ShowClickStatus | None = None
    click_x: int | None = None
    click_y: int | None = None
    # Spelled exactly like GridEvent.action so both overlays read alike in logs.
    action: str | None = None
    modifiers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.utterance_id, str) or not self.utterance_id.strip():
            raise ValueError("Show recognition utterance id must not be empty")
        if self.action is not None and (
            not isinstance(self.action, str) or not self.action
        ):
            raise ValueError("Show recognition action must be nonempty or None")
        if not isinstance(self.modifiers, tuple) or not all(
            isinstance(mod, str) and mod for mod in self.modifiers
        ):
            raise TypeError("Show recognition modifiers must be a tuple of names")
        object.__setattr__(self, "utterance_id", self.utterance_id.strip())
        if self.disposition not in _SHOW_RECOGNITION_DISPOSITIONS:
            raise ValueError(
                f"unsupported Show recognition disposition: {self.disposition!r}"
            )
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("Show recognition reason must not be empty")
        if self.routing_mode not in {"show_transient", "show_sticky"}:
            raise ValueError("Show recognition requires an active Show route")
        if (
            not isinstance(self.routing_generation, int)
            or isinstance(self.routing_generation, bool)
            or self.routing_generation < 0
        ):
            raise ValueError("Show recognition routing generation must be non-negative")
        if self.number is not None and (
            not isinstance(self.number, int) or isinstance(self.number, bool)
        ):
            raise TypeError("Show recognition number must be an integer or None")
        if self.constrained_text is not None and not isinstance(
            self.constrained_text,
            str,
        ):
            raise TypeError("Show constrained text must be a string or None")
        if not isinstance(self.general_veto, bool):
            raise TypeError("Show general_veto must be a boolean")
        if self.mode is not None and self.mode not in _SHOW_MODES:
            raise ValueError(f"unsupported admitted Show mode: {self.mode!r}")
        if (
            not isinstance(self.mode_epoch, int)
            or isinstance(self.mode_epoch, bool)
            or self.mode_epoch < 0
        ):
            raise ValueError("Show recognition mode epoch must be non-negative")
        if self.target_epoch is not None and (
            not isinstance(self.target_epoch, int)
            or isinstance(self.target_epoch, bool)
            or self.target_epoch <= 0
        ):
            raise ValueError("Show recognition target epoch must be positive or None")
        if self.target_revision is not None and (
            not isinstance(self.target_revision, int)
            or isinstance(self.target_revision, bool)
            or self.target_revision <= 0
        ):
            raise ValueError("Show recognition target revision must be positive or None")
        if self.preflight_status is not None and (
            not isinstance(self.preflight_status, str) or not self.preflight_status
        ):
            raise ValueError("Show click preflight status must be nonempty or None")
        if self.click_status not in {
            None,
            "success",
            "refused",
            "partial_failure",
            "error",
        }:
            raise ValueError(f"unsupported Show click status: {self.click_status!r}")
        if (self.click_x is None) != (self.click_y is None):
            raise ValueError("Show click coordinates must be both present or both absent")
        for name in ("click_x", "click_y"):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, int) or isinstance(value, bool)
            ):
                raise TypeError(f"Show {name} must be an integer or None")
        if (
            self.click_status == "success"
            and self.disposition == "number_executed"
            and self.click_x is None
        ):
            raise ValueError("a successful numbered Show click requires exact coordinates")


@dataclass(frozen=True)
class ShowTransitionRefused:
    """A Show lifecycle request that published no public mode change."""

    transition_id: str
    utterance_id: str | None
    requested: ShowMode
    reason: ShowTransitionRefusalReason

    def __post_init__(self) -> None:
        if not isinstance(self.transition_id, str) or not self.transition_id.strip():
            raise ValueError("Show transition id must not be empty")
        object.__setattr__(self, "transition_id", self.transition_id.strip())
        if self.utterance_id is not None:
            if not isinstance(self.utterance_id, str) or not self.utterance_id.strip():
                raise ValueError("Show utterance id must be nonempty or None")
            object.__setattr__(self, "utterance_id", self.utterance_id.strip())
        if self.requested not in _SHOW_MODES:
            raise ValueError(f"unsupported requested Show mode: {self.requested!r}")
        if self.reason not in _SHOW_TRANSITION_REFUSAL_REASONS:
            raise ValueError(f"unsupported Show refusal reason: {self.reason!r}")


TimingLedgerRoute: TypeAlias = Literal[
    "plain_dictation",
    "command",
    "program",
    "modal",
    "failed",
    "stopped",
]
TIMING_LEDGER_ROUTES: tuple[TimingLedgerRoute, ...] = get_args(TimingLedgerRoute)
# Session-thread spans in pipeline order. They are exclusive (a nested span's
# time belongs only to it), so unattributed_ms is the total minus their sum.
TIMING_LEDGER_SPANS: tuple[str, ...] = (
    "capture_wait",
    "window_vocabulary_offer",
    "fast_wait",
    "immediate_arbitration",
    "q0_wait",
    "quality_arbitration",
    "qpayload_wait",
    "render",
    "lexicon_wait",
    "delivery",
    "state_commit",
    "emit",
)


@dataclass(frozen=True)
class UtteranceTimingLedger:
    """Where one utterance transaction spent its time; diagnostics only.

    Waypoints are milliseconds after `SpeechEnd.ended_at_monotonic`; `None`
    means never reached. Session-thread values share one high-resolution clock
    anchored to the endpoint; `q0_requested_ms`, `q0_worker_started_ms`, and
    `q0_result_ready_ms` come from the quality ticket's monotonic clock.
    Emitted immediately before the utterance's `UtteranceOutcome`.
    """

    utterance_id: str
    route: TimingLedgerRoute
    enqueued_ms: float | None = None
    transaction_start_ms: float | None = None
    capture_wait_ms: float | None = None
    capture_source: CaptureEventSource | None = None
    window_vocabulary_offer_ms: float | None = None
    fast_wait_ms: float | None = None
    fast_final_available_ms: float | None = None
    fast_final_consumed_ms: float | None = None
    immediate_arbitration_ms: float | None = None
    q0_provider_id: str | None = None
    q0_requested_ms: float | None = None
    q0_worker_started_ms: float | None = None
    q0_decode_ms: float | None = None
    q0_casing_repair_ms: float | None = None
    q0_result_ready_ms: float | None = None
    q0_wait_ms: float | None = None
    q0_consumed_ms: float | None = None
    q0_status: QualityStatus | None = None
    q0_use: QualityUse | None = None
    quality_arbitration_ms: float | None = None
    qpayload_wait_ms: float | None = None
    render_ms: float | None = None
    lexicon_wait_ms: float | None = None
    lexicon_status: LexiconProposalStatus | None = None
    lexicon_decision_count: int | None = None
    execution_start_ms: float | None = None
    delivery_ms: float | None = None
    state_commit_ms: float | None = None
    terminal_ms: float | None = None
    emit_ms_total: float = 0.0
    unattributed_ms: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.utterance_id, str) or not self.utterance_id:
            raise ValueError("a timing ledger needs its utterance id")
        if self.route not in TIMING_LEDGER_ROUTES:
            raise ValueError(f"unsupported timing ledger route: {self.route!r}")
        for name, value in timing_ledger_numbers(self):
            if value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not math.isfinite(value)
            ):
                raise ValueError(f"timing ledger {name} must be finite or None")
        count = self.lexicon_decision_count
        if count is not None and (type(count) is not int or count < 0):
            raise ValueError("timing ledger lexicon_decision_count must be non-negative")


def timing_ledger_numbers(
    ledger: UtteranceTimingLedger,
) -> tuple[tuple[str, float | None], ...]:
    """Every millisecond field of one ledger, in declaration order."""

    return tuple(
        (name, getattr(ledger, name))
        for name in ledger.__dataclass_fields__
        if name.endswith("_ms") or name == "emit_ms_total"
    )


@dataclass(frozen=True)
class UtteranceOutcome:
    """The terminal, state-committed row for one utterance transaction."""

    utterance_id: str
    text: str
    status: UtteranceStatus
    snapshot_id: str
    details: str = ""
    total_ops: int = 0
    executed_ops: int = 0
    effect_evidence: EffectEvidence = EffectEvidence.NOT_APPLICABLE
    text_length: int = 0
    text_character_classes: tuple[str, ...] = ()
    terminal_stage: ProgramTerminalStage | None = None
    primary_failure_reason: str | None = None
    secondary_failure_reason: str | None = None
    state_transaction_id: str | None = None
    state_commit_disposition: StateCommitDisposition | None = None
    state_commit_role: StateCommitReceiptRole | None = None
    resulting_state_epoch: int | None = None


@dataclass(frozen=True)
class CommandOutcome:
    """The selected command and its terminal status, when a command was selected."""

    command_id: str
    status: str
    details: str = ""
    total_ops: int = 0
    executed_ops: int = 0
    effect_evidence: EffectEvidence = EffectEvidence.NOT_APPLICABLE


@dataclass(frozen=True)
class PlanOutcome:
    """One bounded history row for a built action plan."""

    plan_id: str
    command_id: str
    status: ExecutionStatus
    platform_ops_total: int
    platform_ops_executed: int
    details: str = ""
    effect_evidence: EffectEvidence = EffectEvidence.NOT_APPLICABLE

    @property
    def total_ops(self) -> int:
        return self.platform_ops_total

    @property
    def executed_ops(self) -> int:
        return self.platform_ops_executed

    @property
    def input_count(self) -> int:
        return self.platform_ops_executed

    @property
    def input_count_total(self) -> int:
        return self.platform_ops_total


@dataclass(frozen=True)
class CommandProgramStepOutcome:
    utterance_id: str
    program_id: str
    step_index: int
    command_id: str
    token_start: int
    token_end: int
    risk: RiskLevel
    status: ProgramStepStatus
    plan: PlanOutcome | None = None
    details: str = ""

    @property
    def platform_ops_total(self) -> int:
        return 0 if self.plan is None else self.plan.platform_ops_total

    @property
    def platform_ops_executed(self) -> int:
        return 0 if self.plan is None else self.plan.platform_ops_executed


@dataclass(frozen=True)
class CommandProgramOutcome:
    utterance_id: str
    program_id: str
    status: ProgramStatus
    step_outcomes: tuple[CommandProgramStepOutcome, ...]
    completed_steps: int
    failed_step_index: int | None
    unstarted_steps: int
    platform_effects_total: int
    platform_effects_executed: int
    details: str = ""
    endpoint_to_terminal_ms: float = 0.0
    terminal_stage: ProgramTerminalStage = "commands"
    failure_reason: str | None = None
    secondary_failure_reason: str | None = None
    observation_status: Literal[
        "not_required",
        "captured",
        "captured_degraded",
        "captured_unsafe",
        "cancelled",
        "timeout",
        "stale",
        "capture_failed",
    ] = "not_required"
    consumer_id: str | None = None
    mixed_text_consumed: bool = False
    mixed_text_committed: bool = False
    payload_source: Literal["quality", "general_fallback"] | None = None
    effect_evidence: EffectEvidence = EffectEvidence.NOT_APPLICABLE
    handoff_kind: Literal[
        "complete_program",
        "persistent_after_payload_failure",
    ] | None = None
    persistent_directive_ids: tuple[str, ...] = ()
    discarded_one_shot_directive_ids: tuple[str, ...] = ()
    payload_fallback_reason: PayloadFallbackReason | None = None
    payload_fallback_disposition: PayloadFallbackDisposition | None = None
    execution_mode: ExecutionMode | None = None
    text_effect_disposition: TextEffectDisposition = "not_requested"
    text_delivery_status: TextDeliveryStatus = "not_started"
    text_utf16_units_total: int = 0
    text_utf16_units_confirmed: int = 0
    canonical_text_effect: CanonicalTextEffectRecord | None = None
    state_transaction_id: str | None = None
    state_commit_disposition: StateCommitDisposition | None = None
    state_commit_role: StateCommitReceiptRole | None = None
    resulting_state_epoch: int | None = None

    @property
    def command_ids(self) -> tuple[str, ...]:
        return tuple(step.command_id for step in self.step_outcomes)

    @property
    def total_ops(self) -> int:
        return self.platform_effects_total

    @property
    def executed_ops(self) -> int:
        return self.platform_effects_executed


@dataclass(frozen=True)
class DirectiveStateOriginEvidence:
    """One bounded, payload-free active-slot origin for runtime diagnostics."""

    state_slot: DirectiveStateSlot
    kind: Literal["built_in_default", "applied_directive"]
    origin_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.origin_id, str) or not self.origin_id:
            raise ValueError("directive-state origin evidence id must not be empty")


@dataclass(frozen=True)
class DirectiveStateEvidence:
    """Categorical directive state safe for ordinary runtime diagnostics."""

    schema_version: DirectiveStateSchemaVersion
    caps: CapsMode
    next_token_case: NextTokenCase | None
    word_join: WordJoinMode
    suppress_next_boundary: bool
    next_number_style: NumberStyle | None
    literal_next: bool
    active_origins: tuple[DirectiveStateOriginEvidence, ...]

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported directive-state evidence schema")
        if not isinstance(self.active_origins, tuple):
            raise TypeError("directive-state origin evidence must be a tuple")
        slots = tuple(origin.state_slot for origin in self.active_origins)
        if len(slots) > 5 or len(set(slots)) != len(slots):
            raise ValueError("directive-state origin evidence is not bounded and unique")


@dataclass(frozen=True)
class DirectiveTimelineStepEvidence:
    """Exact local evidence for one leading or inline directive match."""

    position: Literal["leading", "inline"]
    entry_index: int | None
    step_index: int
    token_start: int
    token_end: int
    directive_id: str
    matched_phrase: str
    repairs: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.position not in {"leading", "inline"}:
            raise ValueError("directive timeline step position is invalid")
        if (self.position == "leading") != (self.entry_index is None):
            raise ValueError(
                "only inline directive evidence has a timeline entry index"
            )
        if self.entry_index is not None and (
            not isinstance(self.entry_index, int)
            or isinstance(self.entry_index, bool)
            or self.entry_index < 0
        ):
            raise ValueError(
                "directive timeline step entry index must be non-negative"
            )
        for value in (
            self.step_index,
            self.token_start,
            self.token_end,
        ):
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
            ):
                raise ValueError(
                    "directive timeline step coordinates must be non-negative"
                )
        if self.token_end <= self.token_start:
            raise ValueError(
                "directive timeline step token span must be nonempty"
            )
        if (
            not isinstance(self.directive_id, str)
            or not self.directive_id
            or not isinstance(self.matched_phrase, str)
            or not self.matched_phrase
        ):
            raise ValueError(
                "directive timeline step ids and phrase evidence are required"
            )
        if not isinstance(self.repairs, tuple) or not all(
            isinstance(repair, tuple)
            and len(repair) == 2
            and all(isinstance(token, str) for token in repair)
            for repair in self.repairs
        ):
            raise TypeError(
                "directive timeline repairs must be immutable text pairs"
            )


@dataclass(frozen=True)
class DirectiveTimelineSegmentEvidence:
    """Exact local text and effective state for one payload segment."""

    entry_index: int
    token_start: int
    token_end: int
    diagnostic_text: str
    escaped_tokens: tuple[tuple[int, str], ...]
    effective_state_fingerprint: str
    effective_state: DirectiveStateEvidence

    def __post_init__(self) -> None:
        if (
            not isinstance(self.entry_index, int)
            or isinstance(self.entry_index, bool)
            or self.entry_index < 0
        ):
            raise ValueError(
                "directive timeline segment entry index must be non-negative"
            )
        if (
            not isinstance(self.token_start, int)
            or isinstance(self.token_start, bool)
            or not isinstance(self.token_end, int)
            or isinstance(self.token_end, bool)
            or self.token_start < 0
            or self.token_end <= self.token_start
            or not isinstance(self.diagnostic_text, str)
            or not self.diagnostic_text
        ):
            raise ValueError(
                "directive timeline segment text span is invalid"
            )
        if not isinstance(self.escaped_tokens, tuple) or not all(
            isinstance(value, tuple)
            and len(value) == 2
            and isinstance(value[0], int)
            and not isinstance(value[0], bool)
            and self.token_start <= value[0] < self.token_end
            and isinstance(value[1], str)
            and bool(value[1])
            for value in self.escaped_tokens
        ):
            raise TypeError(
                "directive timeline escaped tokens must be immutable pairs"
            )
        if tuple(
            sorted({index for index, _ in self.escaped_tokens})
        ) != tuple(index for index, _ in self.escaped_tokens):
            raise ValueError(
                "directive timeline escaped tokens must be unique and ordered"
            )
        if (
            not isinstance(self.effective_state_fingerprint, str)
            or len(self.effective_state_fingerprint) != 64
            or any(
                character not in "0123456789abcdef"
                for character in self.effective_state_fingerprint
            )
        ):
            raise ValueError(
                "directive timeline segment state fingerprint is invalid"
            )
        if not isinstance(self.effective_state, DirectiveStateEvidence):
            raise TypeError(
                "directive timeline segment state evidence is invalid"
            )


@dataclass(frozen=True)
class MixedTextConsumed:
    """One terminal consumer call with exact local formatting evidence."""

    utterance_id: str
    program_id: str
    consumer_id: str
    status: Literal["success", "rejected", "error", "cancelled"]
    directive_ids: tuple[str, ...]
    payload_present: bool
    payload_source: Literal["quality", "general_fallback"] | None
    execution_observation_present: bool
    consumed: bool
    committed: bool
    terminal_stage: ProgramTerminalStage = "consumer"
    handoff_kind: Literal[
        "complete_program",
        "persistent_after_payload_failure",
    ] = "complete_program"
    discarded_one_shot_directive_ids: tuple[str, ...] = ()
    details: str = ""
    candidate_id: str = ""
    program_source: RecognitionSource = "general"
    endpoint_context_id: str = ""
    endpoint_generation: int = 0
    program_form: ProgramForm | None = None
    payload_owner: PayloadOwner | None = None
    payload_text_policy: PayloadTextPolicy | None = None
    payload_text_length: int = 0
    quality_status: QualityStatus | None = None
    quality_use: QualityUse | None = None
    payload_fallback_reason: PayloadFallbackReason | None = None
    payload_fallback_disposition: PayloadFallbackDisposition | None = None
    transition_id: str | None = None
    transition_proposed: bool = False
    changed_directive_axes: tuple[DirectiveAxis, ...] = ()
    pending_one_shot_slots: tuple[DirectiveStateSlot, ...] = ()
    applicable_one_shot_slots: tuple[DirectiveStateSlot, ...] = ()
    consumed_one_shot_slots: tuple[DirectiveStateSlot, ...] = ()
    catalog_schema_version: Literal[1] | None = None
    catalog_locale: str | None = None
    configuration_generation: str | None = None
    directive_state_before: DirectiveStateEvidence | None = None
    directive_state_effective: DirectiveStateEvidence | None = None
    directive_state_proposed: DirectiveStateEvidence | None = None
    directive_state_after: DirectiveStateEvidence | None = None
    directive_timeline_steps: tuple[
        DirectiveTimelineStepEvidence,
        ...,
    ] = ()
    directive_timeline_segments: tuple[
        DirectiveTimelineSegmentEvidence,
        ...,
    ] = ()
    execution_mode: ExecutionMode | None = None
    text_effect_disposition: TextEffectDisposition = "not_requested"
    text_delivery_status: TextDeliveryStatus = "not_started"
    text_utf16_units_total: int = 0
    text_utf16_units_confirmed: int = 0
    endpoint_to_text_delivery_ms: float | None = None
    proposal_id: str | None = None
    final_target_evidence_id: str | None = None
    insertion_policy_resolution_id: str | None = None
    insertion_policy: InsertionPolicyName | None = None
    insertion_policy_source: InsertionPolicySource | None = None
    insertion_policy_rule_id: str | None = None
    insertion_policy_fallback_reason: str | None = None
    # The application entry whose typing decided, when no rule matched.
    insertion_policy_application_id: str | None = None
    insertion_policy_application_label: str = ""
    guideline_resolution_id: str | None = None
    guideline_applied_overlays: tuple[str, ...] = ()
    guideline_property_sources: tuple[
        tuple[GuidelinePropertyPath, str],
        ...,
    ] = ()
    guideline_sentence_initial_caps: bool | None = None
    guideline_after_terminal_punctuation: bool | None = None
    render_status: TextRenderStatus = "not_requested"
    boundary_decisions: tuple[
        tuple[BoundarySide, BoundaryDecisionStatus, str | None],
        ...,
    ] = ()
    boundary_decision_details: tuple[
        tuple[BoundarySide, BoundaryDecisionStatus, str, str | None],
        ...,
    ] = ()
    space_adjustment: Literal[
        "not_requested",
        "applied",
        "fallback",
        "indeterminate",
    ] = "not_requested"
    space_adjustment_planned_left: int = 0
    space_adjustment_planned_right: int = 0
    space_adjustment_removed_left: int | None = 0
    space_adjustment_removed_right: int | None = 0
    space_adjustment_reason: str = "not_requested"
    space_adjustment_strategy: Literal[
        "none",
        "uia",
        "keyboard",
        "simulated",
        "add_only",
    ] = "none"
    space_adjustment_plan_details: tuple[
        tuple[
            BoundarySide,
            BoundarySpaceSideStatus,
            BoundarySpaceReason,
            int,
            int,
            int | None,
            str | None,
        ],
        ...,
    ] = ()
    text_transform_ids: tuple[str, ...] = ()
    capitalization_outcomes: tuple[CapitalizationOutcome, ...] = ()
    number_decisions: tuple[NumberRenderDecision, ...] = ()
    replacement_decisions: tuple[ReplacementRenderDecision, ...] = ()
    # The phonetic pass of the variant that was inserted (after any
    # continuity fallback). None when no proposal reached the render.
    lexicon_status: LexiconProposalStatus | None = None
    lexicon_generation: str | None = None
    lexicon_context_source: LexiconContextSource | None = None
    lexicon_elapsed_ms: float | None = None
    # Why a skipped pass was skipped, in exact words.
    lexicon_detail: str = ""
    lexicon_decisions: tuple[LexiconRenderDecision, ...] = ()
    punctuation_join_decisions: tuple[tuple[str, TextJoin, TextJoin], ...] = ()
    punctuation_replacements: tuple[tuple[str, str, str], ...] = ()
    # Every literal veto this render applied, in stage order: one escaped span
    # can veto a number or punctuation candidate and then a replacement match.
    literal_veto_target_kinds: tuple[LexicalTargetKind, ...] = ()
    text_plan_part_roles: tuple[
        Literal[
            "content",
            "punctuation",
            "number",
            "literal",
            "boundary_control",
        ],
        ...,
    ] = ()
    text_plan_part_count: int = 0
    text_output_length: int = 0
    platform_text_effects_total: int = 0
    platform_text_effects_executed: int = 0
    text_effect_evidence: EffectEvidence = EffectEvidence.NOT_APPLICABLE
    state_transaction_id: str | None = None
    state_commit_disposition: StateCommitDisposition | None = None
    state_commit_role: StateCommitReceiptRole | None = None
    resulting_state_epoch: int | None = None
    primary_failure_reason: str | None = None
    secondary_failure_reason: str | None = None
    failure_code: str | None = None
    diagnostic_rendered_text: str | None = None
    # Retain backend evidence separately from the generic terminal failure code.
    text_delivery_termination: TextDeliveryTermination | None = None
    text_delivery_details: str = ""


@dataclass(frozen=True)
class MixedTextQuarantineChanged:
    """Payload-free lifecycle evidence for an M19 invariant quarantine."""

    utterance_id: str
    affected_utterance_id: str
    transaction_id: str
    action: Literal[
        "entered",
        "blocked",
        "receipt_resolved_exit",
        "receipt_rejected_transition",
        "explicit_reset_exit",
        "explicit_reset_refused",
    ]
    reason: Literal[
        "canonical_effect_mismatch",
        "post_effect_prepared_root_conflict",
        "commit_receipt_unresolved",
    ]
    previous_reason: Literal[
        "canonical_effect_mismatch",
        "post_effect_prepared_root_conflict",
        "commit_receipt_unresolved",
    ] | None = None


LastDictationDisposition: TypeAlias = Literal[
    "created_from_dictation",
    "replaced_from_dictation",
    "replaced_from_record_transform",
    "created_from_selection_transform",
    "replaced_from_selection_transform",
    "cleared_after_delete",
    "cleared_post_effect_failure",
    "suppressed_password",
    "suppressed_privacy",
    "suppressed_empty_intrinsic",
]


@dataclass(frozen=True)
class LexiconChanged:
    """The per-user lexicon that takes effect from the next utterance on.

    It is session-scoped and carries no utterance id: the stores are read at
    session start and reloaded explicitly, and one render always works from a
    single immutable snapshot.
    """

    generation: str
    reason: LexiconChangeReason
    data_dir: str = ""
    vocabulary_entries: int = 0
    replacement_entries: int = 0
    load_errors: tuple[LexiconLoadError, ...] = ()
    # Shipped forms this user store took over. Shadowing is legitimate, so it is
    # reported rather than refused; it is never silent.
    shadowed_forms: tuple[ShadowedReplacementForm, ...] = ()
    # Built-in entries the user changed or turned off. Their decisions keep the
    # shipped layer and id, so this is what says the text is no longer the default.
    customized_builtins: tuple[str, ...] = ()
    disabled_builtins: tuple[str, ...] = ()
    # Changes to built-in entries this version does not have: kept, never used.
    stale_builtins: tuple[str, ...] = ()
    # Always empty, like the other session-scoped events: consumers read this
    # field on every runtime event to group diagnostics by utterance.
    utterance_id: str = ""
    # Learned corrections (M132): entry count and store status, counting-basis
    # fields whose change reset statistics, "<key>:<vocabulary id>" of entries
    # withheld because their word is gone, all linked entries withheld while it is
    # unusable, entries removed with their vocabulary entry, and entries whose
    # phones a refresh pass updated.
    corrections_entries: int = 0
    corrections_status: str = ""
    corrections_reset_fields: tuple[str, ...] = ()
    withheld_orphans: tuple[str, ...] = ()
    withheld_linked: int = 0
    cascaded_corrections: tuple[str, ...] = ()
    refreshed_entries: int = 0
    corrections_over_capacity: bool = False
    corrections_detail: str = ""
    # Advances only on user edits, reloads, and resets.
    validity_revision: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.generation, str) or not self.generation:
            raise ValueError("lexicon generation must not be empty")
        if self.reason not in LEXICON_CHANGE_REASONS:
            raise ValueError(f"unsupported lexicon change reason: {self.reason!r}")
        if not isinstance(self.data_dir, str):
            raise TypeError("lexicon data_dir must be a string")
        for name in (
            "vocabulary_entries",
            "replacement_entries",
            "corrections_entries",
            "withheld_linked",
            "refreshed_entries",
            "validity_revision",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"lexicon {name} must be a non-negative integer")
        for name in (
            "corrections_reset_fields",
            "withheld_orphans",
            "cascaded_corrections",
            "customized_builtins",
            "disabled_builtins",
            "stale_builtins",
        ):
            value = getattr(self, name)
            if not isinstance(value, tuple) or not all(isinstance(item, str) for item in value):
                raise TypeError(f"lexicon {name} must be a tuple of strings")
        if type(self.corrections_over_capacity) is not bool:
            raise TypeError("lexicon corrections_over_capacity must be a boolean")
        for name in ("corrections_status", "corrections_detail"):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"lexicon {name} must be a string")
        if not isinstance(self.load_errors, tuple) or not all(
            isinstance(value, LexiconLoadError) for value in self.load_errors
        ):
            raise TypeError("lexicon load errors must be a tuple of typed errors")
        if not isinstance(self.shadowed_forms, tuple) or not all(
            isinstance(value, ShadowedReplacementForm) for value in self.shadowed_forms
        ):
            raise TypeError("lexicon shadowed forms must be a tuple of typed forms")
        if self.utterance_id:
            raise ValueError("a lexicon change belongs to no single utterance")


@dataclass(frozen=True)
class LexiconProposalDiscarded:
    """A lexicon proposal that finished after its dictation stopped waiting.

    The dictation already rendered without the phonetic pass, and a late
    proposal is never applied to any later render; its pronunciations stay in
    the service cache so the next utterance benefits. Session-scoped like
    `LexiconChanged`: it arrives after its utterance's record is complete.
    The proposal id names the utterance it was made for.
    """

    proposal_id: str
    elapsed_ms: float
    utterance_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.proposal_id, str) or not self.proposal_id:
            raise ValueError("a discarded lexicon proposal needs its id")
        if (
            isinstance(self.elapsed_ms, bool)
            or not isinstance(self.elapsed_ms, int | float)
            or not math.isfinite(self.elapsed_ms)
            or self.elapsed_ms < 0
        ):
            raise ValueError("discarded lexicon proposal elapsed_ms must be non-negative")
        if self.utterance_id:
            raise ValueError("a discarded lexicon proposal belongs to no utterance record")


@dataclass(frozen=True)
class LastDictationRecorded:
    """Record lifecycle evidence with local-only diagnostic proof text."""

    utterance_id: str
    source_program_id: str
    disposition: LastDictationDisposition
    record_present_after: bool
    execution_mode: ExecutionMode
    diagnostic_visible_text: str | None = None
    diagnostic_intrinsic_text: str | None = None

    def __post_init__(self) -> None:
        if not self.utterance_id or not self.source_program_id:
            raise ValueError(
                "last-dictation record event ids must not be empty"
            )
        record_present_dispositions = {
            "created_from_dictation",
            "replaced_from_dictation",
            "replaced_from_record_transform",
            "created_from_selection_transform",
            "replaced_from_selection_transform",
        }
        if self.record_present_after != (
            self.disposition in record_present_dispositions
        ):
            raise ValueError(
                "last-dictation record presence differs from its disposition"
            )
        for name in (
            "diagnostic_visible_text",
            "diagnostic_intrinsic_text",
        ):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise TypeError(f"{name} must be text or None")


@dataclass(frozen=True)
class DictationContinuity:
    """Final local-only continuity evidence for one attempted text insertion."""

    utterance_id: str
    mode: DictationContextMode
    update: DictationContextUpdate
    reason: str
    chain_id: str | None
    target_match: DictationTargetMatch
    counts_before: tuple[tuple[str, int], ...] = ()
    counts_after: tuple[tuple[str, int], ...] = ()
    ignored_wheel_delta: int = 0
    tail_before: str = ""
    effective_left: str = ""
    rendered: str = ""
    tail_after: str = ""
    tail_before_length: int | None = None
    effective_left_length: int | None = None
    rendered_length: int | None = None
    tail_after_length: int | None = None
    text_redacted: bool = False
    program_id: str | None = None
    resolution_reason: str | None = None
    unavailable_reason: str | None = None
    source_utterance_id: str | None = None
    # M124: True when the chain decision rested on lease counters alone.
    selection_unavailable: bool = False

    def __post_init__(self) -> None:
        if not self.utterance_id or not self.reason:
            raise ValueError(
                "dictation continuity utterance and reason are required"
            )
        for name in ("program_id", "resolution_reason", "unavailable_reason", "source_utterance_id"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"dictation continuity {name} must be non-empty text or None")
        if self.mode not in {
            "captured",
            "exact_seed",
            "app_rule_seed",
            "inferred_left",
            "exact",
        }:
            raise ValueError(
                f"unsupported dictation continuity mode: {self.mode!r}"
            )
        if self.update not in {
            "seeded",
            "extended",
            "cleared",
            "none",
        }:
            raise ValueError(
                f"unsupported dictation continuity update: {self.update!r}"
            )
        if self.target_match not in {
            "element",
            "window_fallback",
            "none",
        }:
            raise ValueError(
                "unsupported dictation continuity target match: "
                f"{self.target_match!r}"
            )
        if self.chain_id is not None and not self.chain_id:
            raise ValueError(
                "dictation continuity chain id must not be empty"
            )
        for name in ("counts_before", "counts_after"):
            counts = getattr(self, name)
            if (
                not isinstance(counts, tuple)
                or not all(
                    isinstance(item, tuple)
                    and len(item) == 2
                    and isinstance(item[0], str)
                    and isinstance(item[1], int)
                    and not isinstance(item[1], bool)
                    and item[1] >= 0
                    for item in counts
                )
            ):
                raise TypeError(
                    f"dictation continuity {name} must contain counters"
                )
            if counts and tuple(item[0] for item in counts) != (
                "foreground",
                "keyboard",
                "mouse_button",
            ):
                raise ValueError(
                    f"dictation continuity {name} fields differ"
                )
        if (
            not isinstance(self.ignored_wheel_delta, int)
            or isinstance(self.ignored_wheel_delta, bool)
        ):
            raise TypeError(
                "dictation continuity wheel delta must be an integer"
            )
        for name in (
            "tail_before",
            "effective_left",
            "rendered",
            "tail_after",
        ):
            if not isinstance(getattr(self, name), str):
                raise TypeError(
                    f"dictation continuity {name} must be text"
                )
            length_name = f"{name}_length"
            configured_length = getattr(self, length_name)
            if configured_length is None:
                object.__setattr__(
                    self,
                    length_name,
                    len(getattr(self, name)),
                )
            elif (
                not isinstance(configured_length, int)
                or isinstance(configured_length, bool)
                or configured_length < 0
            ):
                raise ValueError(
                    f"dictation continuity {length_name} must be non-negative"
                )
            elif (
                not self.text_redacted
                and configured_length != len(getattr(self, name))
            ):
                raise ValueError(
                    f"dictation continuity {length_name} differs from its text"
                )
        if not isinstance(self.text_redacted, bool):
            raise TypeError(
                "dictation continuity text_redacted must be a boolean"
            )
        if self.text_redacted and any(
            getattr(self, name)
            for name in (
                "tail_before",
                "effective_left",
                "rendered",
                "tail_after",
            )
        ):
            raise ValueError(
                "redacted dictation continuity cannot retain text stages"
            )


@dataclass(frozen=True)
class PreviousDictationCommandResolved:
    """Phase A/B result with local-only expected/readback proof text."""

    utterance_id: str
    program_id: str
    verb: LastDictationVerb
    target_source: Literal["selection", "record", "unresolved"]
    stage: Literal[
        "classify",
        "resolve",
        "scope",
        "capability",
        "readability",
        "tappability",
        "adjacency",
        "select",
        "readback",
        "verified",
        "transform",
        "effect",
        "publish",
    ]
    reason_code: LastDictationReasonCode | None
    reason_classification: Literal["pre_effect", "post_effect"] | None
    resolved: bool
    diagnostic_expected_text: str | None = None
    diagnostic_readback_texts: tuple[str | None, ...] = ()
    # Captured text touching the caret on its left, so an adjacency refusal
    # shows what the capture actually held next to the expected text.
    diagnostic_before_edge: AdjacentEdgeStatus | None = None
    diagnostic_before_tail: str | None = None

    def __post_init__(self) -> None:
        if not self.utterance_id or not self.program_id:
            raise ValueError(
                "previous-dictation command event ids must not be empty"
            )
        if not isinstance(self.diagnostic_readback_texts, tuple) or not all(
            value is None or isinstance(value, str)
            for value in self.diagnostic_readback_texts
        ):
            raise TypeError(
                "diagnostic_readback_texts must be a tuple of text or None"
            )
        if (
            self.diagnostic_expected_text is not None
            and not isinstance(self.diagnostic_expected_text, str)
        ):
            raise TypeError("diagnostic_expected_text must be text or None")
        if (
            self.diagnostic_before_tail is not None
            and not isinstance(self.diagnostic_before_tail, str)
        ):
            raise TypeError("diagnostic_before_tail must be text or None")
        if self.diagnostic_before_edge is not None and (
            self.diagnostic_before_edge
            not in {"document_edge", "contiguous", "gapped", "unknown"}
        ):
            raise ValueError(
                "diagnostic_before_edge must be a surrounding-text edge status"
            )
        if self.reason_code is not None:
            expected_classification = LAST_DICTATION_REASON_CLASSIFICATIONS.get(
                self.reason_code
            )
            if expected_classification is None:
                raise ValueError(
                    "previous-dictation command reason is not registered"
                )
            if self.reason_classification != expected_classification:
                raise ValueError(
                    "previous-dictation command reason classification differs "
                    "from the closed registry"
                )
        if self.resolved:
            valid_stage = (
                self.stage == "verified"
                if self.verb == "select"
                else self.stage in {"verified", "publish"}
            )
            if (
                not valid_stage
                or self.reason_code is not None
                or self.reason_classification is not None
                or self.target_source == "unresolved"
            ):
                raise ValueError(
                    "a resolved previous-dictation command must carry a verified target"
                )
            return
        if (
            self.stage == "verified"
            or not self.reason_code
            or self.reason_classification is None
        ):
            raise ValueError(
                "a refused previous-dictation command requires reason evidence"
            )
        if (self.target_source == "unresolved") != (
            self.reason_code == "selection_state_unknown"
        ):
            raise ValueError(
                "only selection_state_unknown may have an unresolved target"
            )


@dataclass(frozen=True)
class CorrectionOffered:
    offer_id: str
    owner_utterance_id: str
    target_source: Literal["selection", "record"]
    visible_text: str
    intrinsic_text: str
    renderer_epoch: int
    routing_generation: int
    labels: tuple[str, ...]
    candidates: tuple[CorrectionCandidate, ...]
    exclusions: tuple[CorrectionExclusion, ...]
    pronunciation_status: str
    pronunciation_detail: str
    anchor_source: str
    anchor_attempts: tuple[str, ...]
    replay_count: int
    preparation_ms: float
    engine_ms: float
    presentation_ms: float
    configuration_generation: str = ""
    replay_ms: float = 0.0
    # The column view lists every column with its exact text and rows (C120).
    view: Literal["flat", "column"] = "flat"
    columns: tuple[CorrectionColumn, ...] = ()

    def __post_init__(self) -> None:
        if not self.offer_id or not self.owner_utterance_id:
            raise ValueError("correction offer identity is required")
        if (self.view == "column") != bool(self.columns) or self.view not in {"flat", "column"}:
            raise ValueError("only a column-view offer carries columns, and it needs them")
        if not self.visible_text or not self.intrinsic_text:
            raise ValueError("correction offer must retain exact target text")
        if not self.candidates or len(self.labels) != len(self.candidates):
            raise ValueError("correction offer needs a label for each candidate")
        if len(set(self.labels)) != len(self.labels) or not all(
            isinstance(label, str) and label for label in self.labels
        ):
            raise ValueError("correction offer labels must be distinct non-empty strings")

    @property
    def utterance_id(self) -> str:
        return self.owner_utterance_id


@dataclass(frozen=True)
class CorrectionResolved:
    offer_id: str
    owner_utterance_id: str
    resolution: Literal["chosen", "cancelled", "timed_out", "invalidated", "refused"]
    input: Literal["voice", "click"] | None = None
    choice_utterance_id: str | None = None
    execution_id: str | None = None
    # Every row the one edit applies, with its label: one for the numbered
    # list, the picks for the column view. Emitted when they bind, before the
    # edit runs; whether it happened is the outcome event's claim (C120).
    chosen_indices: tuple[int, ...] = ()
    chosen_labels: tuple[str, ...] = ()
    reason: str = ""
    mismatch_field: str | None = None
    correlation: str = ""

    def __post_init__(self) -> None:
        if not self.offer_id or not self.owner_utterance_id:
            raise ValueError("correction resolution identity is required")
        if self.resolution == "chosen":
            if (self.input not in {"voice", "click"} or self.execution_id is None
                    or not self.chosen_indices
                    or len(self.chosen_indices) != len(self.chosen_labels)
                    or (self.input == "voice") != (self.choice_utterance_id is not None)):
                raise ValueError("chosen correction requires one bound execution and input")
        elif self.execution_id is not None or self.chosen_indices or self.chosen_labels:
            raise ValueError("dismissed correction cannot claim a chosen execution")

    @property
    def utterance_id(self) -> str:
        return self.owner_utterance_id


@dataclass(frozen=True)
class CorrectionLearningUpdated:
    """What one resolved `correct that` offer taught the learned store (M132).

    For a chosen row it is appended after `PlanExecuted`, so voice and click
    both print it after `executed`; a dismissal emits it right after its
    `CorrectionResolved`. It never amends a `CorrectionResolved` already
    emitted, and a failed save is reported separately, never as a failed edit.
    """

    offer_id: str
    owner_utterance_id: str
    resolution: str
    mutation_success: bool
    learning: str
    execution_id: str | None = None
    chosen_indices: tuple[int, ...] = ()
    # The exact failure or dismissal reason when nothing was learned as a choice.
    reason: str = ""
    deltas: tuple[KeyDelta, ...] = ()
    evicted: tuple[str, ...] = ()
    not_retained: tuple[str, ...] = ()
    over_capacity: bool = False
    # Where the context came from: retained dictation evidence or the
    # correction-time capture.
    context_provenance: str = ""
    counting_basis: str = ""
    # The in-memory revision awaiting the save thread, and the generation
    # matching reads from the next request on.
    persistence_revision: int = 0
    lexicon_generation: str = ""

    def __post_init__(self) -> None:
        if not self.offer_id or not self.owner_utterance_id:
            raise ValueError("correction learning identity is required")
        if self.learning not in LEARNING_DISPOSITIONS:
            raise ValueError(f"unsupported learning disposition: {self.learning!r}")
        if type(self.mutation_success) is not bool:
            raise TypeError("correction learning mutation_success must be a boolean")
        if not isinstance(self.deltas, tuple) or not all(
            isinstance(value, KeyDelta) for value in self.deltas
        ):
            raise TypeError("correction learning deltas must be a tuple of KeyDelta")

    @property
    def utterance_id(self) -> str:
        return self.owner_utterance_id


@dataclass(frozen=True)
class LexiconPersistenceFailed:
    """An asynchronous learned-store save or debug-log write failed.

    Session-scoped; it never turns a successful document correction into a
    failed edit. The previous file is intact and the revision stays dirty.
    """

    store: str
    path: str
    revision: int
    error: str
    utterance_id: str = ""

    def __post_init__(self) -> None:
        if not self.store or not self.error:
            raise ValueError("a persistence failure needs its store and error")
        if type(self.revision) is not int or self.revision < 0:
            raise ValueError("persistence failure revision must be non-negative")
        if self.utterance_id:
            raise ValueError("a persistence failure belongs to no utterance record")


@dataclass(frozen=True)
class CorrectionNotice:
    """Best-effort notice after a candidate-free `correct that`; never changes its outcome.

    ``status`` is ``shown``; ``disabled``, ``no_window``, or ``anchor_unavailable``
    when nothing was attempted; a renderer ack status (``unavailable``, ``stale``,
    ``failed``, ``timeout``); or ``error`` when presentation raised.
    """

    utterance_id: str
    status: str
    text: str
    duration_s: float
    detail: str = ""
    anchor_status: str = ""
    anchor_source: str = ""
    anchor_attempts: tuple[str, ...] = ()
    anchor_ms: float = 0.0
    popup_rect: Rect | None = None
    placement: str = ""
    presentation_ms: float = 0.0

    def __post_init__(self) -> None:
        if not self.utterance_id or not self.status:
            raise ValueError("correction notice identity and status are required")


@dataclass(frozen=True)
class CorrectionPicksChanged:
    """One accepted column-view utterance or click changed the picks (C134).

    `labels` are the input's own labels in order; `picks` the picked labels
    after it, in column order. Nothing is edited until "done".
    """

    offer_id: str
    owner_utterance_id: str
    input: Literal["voice", "click"]
    choice_utterance_id: str | None
    labels: tuple[str, ...]
    picks: tuple[str, ...]
    renderer_epoch: int

    def __post_init__(self) -> None:
        if not self.offer_id or not self.owner_utterance_id:
            raise ValueError("correction picks identity is required")
        if self.input not in {"voice", "click"} or (
            (self.input == "voice") != (self.choice_utterance_id is not None)
        ):
            raise ValueError("correction picks need their input and, for voice, its utterance")
        if not self.labels or not all(isinstance(label, str) and label for label in (*self.labels, *self.picks)):
            raise ValueError("correction picks carry non-empty labels")

    @property
    def utterance_id(self) -> str:
        return self.owner_utterance_id


@dataclass(frozen=True)
class CorrectionRecognitionResolved:
    utterance_id: str
    routing_generation: int
    disposition: str
    constrained_text: str
    contains_unknown: bool
    reason: str
    route: Literal["correct_transient"] = "correct_transient"
    regular_fallback_allowed: bool = False


@dataclass(frozen=True)
class GridEvent:
    stage: Literal["mode", "render", "recognition", "action", "shift"]
    reason: str
    mode: str
    epoch: int
    utterance_id: str = ""
    recognized_text: str = ""
    constrained_text: str = ""
    label: str | None = None
    action: str | None = None
    modifiers: tuple[str, ...] = ()
    click_x: int | None = None
    click_y: int | None = None
    monitor_id: str | None = None
    dpi: int | None = None
    cell_size_px: int | None = None
    cells: int | None = None
    cache: str | None = None
    cached_bytes: int = 0
    raster_ms: float = 0.0
    present_ms: float = 0.0
    ack_ms: float = 0.0
    direction: str | None = None
    step_px: int | None = None
    offset_x_px: int | None = None
    offset_y_px: int | None = None
    sequence_index: int | None = None
    sequence_length: int | None = None


@dataclass(frozen=True)
class ApplicationInteractionEvent:
    reason: str
    phrase: str = ""
    executable: str = ""
    title: str = ""
    recognized: str = ""
    utterance_id: str | None = None



@dataclass(frozen=True)
class ApplicationSwitchResolved:
    utterance_id: str | None
    phrase: str
    stage: str
    candidates: int
    reason: str
    executable: str
    saved_title: str
    selected_title: str
    ordinary_fallback: bool = False


RuntimeEvent = (
    ApplicationSwitchResolved
    | ApplicationInteractionEvent
    | ContextCaptured
    | ContextStatusChanged
    | TextTargetResolutionObserved
    | ExecutionObservationCaptured
    | EffectiveInsertionContextResolved
    | UtteranceRecognized
    | QualityRecognitionResolved
    | QualityRecognitionSuppressed
    | QualityCommandFallbackResolved
    | FormattingDisputeResolved
    | RecognitionArbitrated
    | CommandMatched
    | CommandProgramResolved
    | CommandProgramAdmission
    | CommandProgramStepOutcome
    | CommandProgramOutcome
    | MixedTextConsumed
    | MixedTextQuarantineChanged
    | LexiconChanged
    | LexiconProposalDiscarded
    | LexiconPersistenceFailed
    | LastDictationRecorded
    | DictationContinuity
    | PreviousDictationCommandResolved
    | CorrectionOffered
    | CorrectionResolved
    | CorrectionLearningUpdated
    | CorrectionNotice
    | CorrectionPicksChanged
    | CorrectionRecognitionResolved
    | CommandRejected
    | PlanExecuted
    | MicStateChanged
    | ShowRecognitionResolved
    | ShowTargetsChanged
    | ShowModeChanged
    | ShowTransitionRefused
    | GridEvent
    | UtteranceTimingLedger
    | UtteranceOutcome
)
