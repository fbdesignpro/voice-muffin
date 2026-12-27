# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias

from voice_muffin.commands.model import ActionPlan, ExecutionStatus, ModifierName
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
    WindowRef,
)

if TYPE_CHECKING:
    from voice_muffin.core.config import ShowConfig
    from voice_muffin.platform.show_targets import (
        GenerationSampler,
        InputObservationSource,
        ShowTargetEnumerator,
    )
    from voice_muffin.runtime.guarded_text import TextDeliveryResult
    from voice_muffin.transcription.model import BoundarySpaceAdjustment

CaptureReason: TypeAlias = Literal[
    "speculative",
    "barrier",
    "execution_observation",
    "diagnostic",
    # M123 advisory status sample; admitted only when no other worker is live.
    "status",
]
WindowComparisonStrength: TypeAlias = Literal["full", "weak", "none"]
BackendEffectMode: TypeAlias = Literal["live", "simulated", "unsupported"]
ModifierStateStatus: TypeAlias = Literal["known", "unknown", "poisoned"]


class CaptureGroup(StrEnum):
    WINDOWS = "windows"
    FOCUS = "focus"
    SELECTION = "selection"
    TEXT = "text"


class EffectEvidence(StrEnum):
    NOT_APPLICABLE = "not_applicable"
    VERIFIED = "verified"
    PROVIDER_ACKNOWLEDGED = "provider_acknowledged"
    INPUT_DELIVERED = "input_delivered"
    INDETERMINATE = "indeterminate"


class SemanticDisposition(StrEnum):
    """Typed direct semantic-text terminal used to decide keyboard eligibility."""

    SELECTED = "selected"
    DIRECT_UNAVAILABLE = "direct_unavailable"
    SURROUNDING_TARGET = "surrounding_target"
    TEXT_PATTERN_UNAVAILABLE = "text_pattern_unavailable"
    TEXT_SELECTION_UNSUPPORTED = "text_selection_unsupported"
    LIVE_DOCUMENT_UNAVAILABLE = "live_document_unavailable"
    RANGE_UNAVAILABLE = "range_unavailable"
    REPEATED_SIGNATURE = "repeated_signature"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    ENVIRONMENT_DRIFT = "environment_drift"
    PERMISSION_REFUSED = "permission_refused"
    CONTEXT_CONTRADICTION = "context_contradiction"
    CANCELLED_OR_DEADLINE = "cancelled_or_deadline"
    EFFECT_INVOKED = "effect_invoked"

    @property
    def keyboard_fallback_eligible(self) -> bool:
        return self in {
            SemanticDisposition.DIRECT_UNAVAILABLE,
            SemanticDisposition.SURROUNDING_TARGET,
            SemanticDisposition.TEXT_PATTERN_UNAVAILABLE,
            SemanticDisposition.TEXT_SELECTION_UNSUPPORTED,
            SemanticDisposition.LIVE_DOCUMENT_UNAVAILABLE,
            SemanticDisposition.RANGE_UNAVAILABLE,
            SemanticDisposition.REPEATED_SIGNATURE,
            SemanticDisposition.PROVIDER_UNAVAILABLE,
        }


class SemanticEffectBoundary(StrEnum):
    PROVEN_PRE_EFFECT = "proven_pre_effect"
    INVOKED = "invoked"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class CaptureRequest:
    reason: CaptureReason
    deadline_monotonic: float
    groups: frozenset[CaptureGroup]
    attempt: int = 1


@dataclass(frozen=True)
class WindowRefComparison:
    matches: bool
    strength: WindowComparisonStrength
    compared_components: tuple[str, ...] = ()
    details: str = ""


@dataclass(frozen=True)
class BackendInfo:
    can_validate_active_window: bool = False
    effect_mode: BackendEffectMode = "unsupported"
    can_report_held_modifiers: bool = False
    supports_invalidation_hooks: bool = False
    capabilities: CapabilityReport = field(default_factory=CapabilityReport)

    def __post_init__(self) -> None:
        if self.effect_mode not in {"live", "simulated", "unsupported"}:
            raise ValueError(
                f"unsupported backend effect mode: {self.effect_mode!r}"
            )
        for name in (
            "can_validate_active_window",
            "can_report_held_modifiers",
            "supports_invalidation_hooks",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"backend info {name} must be a boolean")


@dataclass(frozen=True)
class ModifierStateEvidence:
    status: ModifierStateStatus
    held: frozenset[ModifierName] = frozenset()

    def __post_init__(self) -> None:
        if self.status not in {"known", "unknown", "poisoned"}:
            raise ValueError(
                f"unsupported modifier-state status: {self.status!r}"
            )
        if not isinstance(self.held, frozenset):
            raise TypeError("held modifiers must be a frozenset")
        if not self.held.issubset({"ctrl", "shift", "alt", "win"}):
            raise ValueError("held modifiers contain an unsupported key")
        if self.status != "known" and self.held:
            raise ValueError(
                "unknown or poisoned modifier evidence cannot claim held keys"
            )


@dataclass(frozen=True)
class PlatformContextSnapshot:
    """The platform-owned portion of a full context snapshot."""

    platform: PlatformContext = field(default_factory=PlatformContext)
    windows: WindowCatalog = field(default_factory=WindowCatalog)
    focus: FocusContext | None = None
    selection: SelectionContext | None = None
    document: DocumentContext | None = None
    surrounding_text: SurroundingTextContext | None = None
    syntax: SyntaxContext | None = None
    capabilities: CapabilityReport = field(default_factory=CapabilityReport)
    quality: ContextQuality = field(default_factory=ContextQuality)
    obtained_groups: frozenset[CaptureGroup] = field(default_factory=frozenset)
    foreground_consistent: bool = False
    capture_duration_ms: float = 0.0


@dataclass(frozen=True)
class ExecutionResult:
    status: ExecutionStatus
    details: str = ""
    executed_ops: int = 0
    total_ops: int | None = None
    effect_evidence: EffectEvidence = EffectEvidence.NOT_APPLICABLE
    semantic_disposition: SemanticDisposition | None = None
    semantic_effect_boundary: SemanticEffectBoundary | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.effect_evidence, EffectEvidence):
            raise TypeError("effect_evidence must be an EffectEvidence value")
        if self.semantic_disposition is not None and not isinstance(
            self.semantic_disposition, SemanticDisposition
        ):
            raise TypeError("semantic_disposition must be a SemanticDisposition value")
        if self.semantic_effect_boundary is not None and not isinstance(
            self.semantic_effect_boundary, SemanticEffectBoundary
        ):
            raise TypeError(
                "semantic_effect_boundary must be a SemanticEffectBoundary value"
            )
        if self.executed_ops < 0:
            raise ValueError("executed_ops must be non-negative")
        if self.total_ops is not None:
            if self.total_ops < 0:
                raise ValueError("total_ops must be non-negative")
            if self.executed_ops > self.total_ops:
                raise ValueError("executed_ops cannot exceed total_ops")


class UnsupportedOperationError(RuntimeError):
    """Raised when a backend cannot execute a well-formed operation."""


class ExecutionInterrupted(Exception):
    """Raised inside a backend op when the cancel token halts an in-progress plan."""


class InvalidationSource(Protocol):
    def generation(self) -> int: ...

    def counts(self) -> dict[str, int]: ...

    def is_running(self) -> bool: ...

    def stop(self, deadline_monotonic: float | None = None) -> None: ...


class PlatformBackend(Protocol):
    def info(self) -> BackendInfo: ...

    def supported_capture_groups(self) -> frozenset[CaptureGroup]: ...

    def capture_context(self, request: CaptureRequest) -> PlatformContextSnapshot: ...

    def read_foreground_stamp(self) -> WindowRef | None: ...

    def compare_window_refs(
        self,
        expected: WindowRef,
        current: WindowRef,
    ) -> WindowRefComparison: ...

    def start_invalidation_source(self) -> InvalidationSource | None: ...

    def create_show_target_enumerator(
        self,
        show_config: ShowConfig,
        *,
        generation_sampler: GenerationSampler | None = None,
        input_source: InputObservationSource | None = None,
    ) -> ShowTargetEnumerator: ...

    def read_modifier_state(self) -> ModifierStateEvidence: ...

    def execute(self, plan: ActionPlan, cancel: threading.Event | None = None) -> ExecutionResult:
        """Execute a resolved action plan and return a status instead of raising.

        A set ``cancel`` event stops execution at the next checkpoint — between
        ops, or between repeat iterations inside one — with status
        ``"interrupted"`` and no further input sent.
        """

    def execute_text(
        self,
        plan: ActionPlan,
        *,
        cancel: threading.Event | None,
        deadline_monotonic: float,
        chunk_utf16_units: int,
    ) -> TextDeliveryResult: ...

    def execute_text_range_replacement(
        self,
        plan: ActionPlan,
        adjustment: BoundarySpaceAdjustment,
        expected_focus: ElementRef | None,
        *,
        cancel: threading.Event | None,
        deadline_monotonic: float,
        chunk_utf16_units: int,
    ) -> TextDeliveryResult: ...

    def replace_selection_text(self, text: str) -> ExecutionResult: ...

    def delete_selection(self) -> ExecutionResult: ...
