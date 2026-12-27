# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Literal, TypeAlias

from voice_muffin.commands.model import (
    ActionPlan,
    ActionPreconditions,
    OpText,
    ProgramExecutionIdentity,
)
from voice_muffin.context.model import ContextSnapshot, ElementRef
from voice_muffin.core.config import ActionsConfig
from voice_muffin.insertion.context_view import FinalTargetEvidence
from voice_muffin.platform.base import (
    BackendInfo,
    EffectEvidence,
    ExecutionResult,
    ModifierStateEvidence,
    PlatformBackend,
    PlatformContextSnapshot,
)
from voice_muffin.transcription.model import BoundarySpaceAdjustment

ExecutionMode: TypeAlias = Literal["live", "simulated", "recording"]
TextEffectDisposition: TypeAlias = Literal[
    "not_requested",
    "not_applied",
    "live_applied",
    "partially_applied",
    "simulated",
    "recorded_no_effect",
    "indeterminate",
]
TextDeliveryStatus: TypeAlias = Literal[
    "not_started",
    "complete",
    "partial",
    "indeterminate",
    "failed",
    "cancelled",
    "timeout",
]
TextDeliveryTermination: TypeAlias = Literal[
    "none",
    "cancelled",
    "timeout",
    "os_error",
    "short_submission",
    "internal_error",
]
BoundarySpaceAdjustmentOutcomeStatus: TypeAlias = Literal[
    "not_requested",
    "applied",
    "fallback",
    "indeterminate",
]
BoundarySpaceAdjustmentStrategy: TypeAlias = Literal[
    "none",
    "uia",
    "keyboard",
    "simulated",
    "add_only",
]


@dataclass(frozen=True)
class CanonicalTextEffectRecord:
    execution_mode: Literal["live", "simulated"]
    status: Literal["success"] = "success"
    executed_ops: Literal[1] = 1
    total_ops: Literal[1] = 1
    effect_evidence: EffectEvidence = EffectEvidence.INPUT_DELIVERED

    def __post_init__(self) -> None:
        if self.execution_mode not in {"live", "simulated"}:
            raise ValueError("canonical text effect mode must be live or simulated")
        if self.status != "success" or self.executed_ops != 1 or self.total_ops != 1:
            raise ValueError("canonical text effects are exactly one successful op")
        expected = (
            EffectEvidence.INPUT_DELIVERED
            if self.execution_mode == "live"
            else EffectEvidence.NOT_APPLICABLE
        )
        if self.effect_evidence is not expected:
            raise ValueError(
                "canonical text effect evidence disagrees with execution mode"
            )


ExpectedTextEffectSummary: TypeAlias = CanonicalTextEffectRecord


@dataclass(frozen=True)
class BoundarySpaceAdjustmentOutcome:
    """Final execution evidence for one proposed adjacent-space adjustment."""

    status: BoundarySpaceAdjustmentOutcomeStatus = "not_requested"
    planned_left: int = 0
    planned_right: int = 0
    removed_left: int | None = 0
    removed_right: int | None = 0
    reason: str = "not_requested"
    strategy: BoundarySpaceAdjustmentStrategy = "none"

    def __post_init__(self) -> None:
        if self.status not in {
            "not_requested",
            "applied",
            "fallback",
            "indeterminate",
        }:
            raise ValueError(
                f"unsupported boundary-space outcome: {self.status!r}"
            )
        for name in ("planned_left", "planned_right"):
            value = getattr(self, name)
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or not 0 <= value <= 2
            ):
                raise ValueError(f"boundary-space outcome {name} must be 0..2")
        for name in ("removed_left", "removed_right"):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, int)
                or isinstance(value, bool)
                or not 0 <= value <= 2
            ):
                raise ValueError(
                    f"boundary-space outcome {name} must be 0..2 or unknown"
                )
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("boundary-space outcome reason must not be empty")
        if self.strategy not in {
            "none",
            "uia",
            "keyboard",
            "simulated",
            "add_only",
        }:
            raise ValueError(
                f"unsupported boundary-space strategy: {self.strategy!r}"
            )
        planned = self.planned_left + self.planned_right
        if self.status == "not_requested":
            if planned or self.removed_left != 0 or self.removed_right != 0:
                raise ValueError(
                    "a nonrequested boundary-space outcome cannot carry counts"
                )
        elif planned <= 0:
            raise ValueError(
                "an attempted boundary-space outcome needs planned removal"
            )
        if self.status == "applied" and (
            self.removed_left != self.planned_left
            or self.removed_right != self.planned_right
        ):
            raise ValueError(
                "applied boundary-space counts must equal the plan"
            )
        if self.status == "fallback" and (
            self.removed_left != 0 or self.removed_right != 0
        ):
            raise ValueError("add-only fallback cannot claim removed spaces")


@dataclass(frozen=True)
class TextDeliveryResult:
    execution_mode: Literal["live", "simulated"]
    status: TextDeliveryStatus
    termination: TextDeliveryTermination
    utf16_units_total: int
    utf16_units_confirmed: int
    submission_batches: int
    platform_result: ExecutionResult
    canonical_complete_effect: CanonicalTextEffectRecord | None
    diagnostic_effect_evidence: EffectEvidence
    space_adjustment: BoundarySpaceAdjustmentOutcome = field(
        default_factory=BoundarySpaceAdjustmentOutcome
    )

    def __post_init__(self) -> None:
        if self.execution_mode not in {"live", "simulated"}:
            raise ValueError("text delivery mode must be live or simulated")
        if self.status not in {
            "not_started",
            "complete",
            "partial",
            "indeterminate",
            "failed",
            "cancelled",
            "timeout",
        }:
            raise ValueError(f"unsupported text delivery status: {self.status!r}")
        if self.termination not in {
            "none",
            "cancelled",
            "timeout",
            "os_error",
            "short_submission",
            "internal_error",
        }:
            raise ValueError(
                f"unsupported text delivery termination: {self.termination!r}"
            )
        for name in (
            "utf16_units_total",
            "utf16_units_confirmed",
            "submission_batches",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"text delivery {name} must be non-negative")
        if self.utf16_units_confirmed > self.utf16_units_total:
            raise ValueError("confirmed UTF-16 units cannot exceed the total")
        if self.diagnostic_effect_evidence is not self.platform_result.effect_evidence:
            raise ValueError(
                "delivery diagnostic evidence must equal platform-result evidence"
            )
        if not isinstance(
            self.space_adjustment,
            BoundarySpaceAdjustmentOutcome,
        ):
            raise TypeError("text delivery space adjustment must be typed")
        if self.platform_result.total_ops != 1:
            raise ValueError("text delivery must describe one logical platform op")
        if self.status == "complete":
            derived_canonical = canonicalize_complete_text_effect(
                self.execution_mode,
                self.platform_result,
            )
            if (
                self.utf16_units_confirmed != self.utf16_units_total
                or self.termination != "none"
                or self.platform_result.status != "success"
                or self.platform_result.executed_ops != 1
                or self.canonical_complete_effect is None
                or self.canonical_complete_effect.execution_mode
                != self.execution_mode
                or derived_canonical is None
                or self.canonical_complete_effect != derived_canonical
            ):
                raise ValueError("complete text delivery invariants are inconsistent")
        elif self.canonical_complete_effect is not None:
            raise ValueError(
                "noncomplete text delivery cannot expose a canonical effect"
            )
        if self.status == "partial" and (
            self.utf16_units_confirmed <= 0
            or self.termination == "none"
            or self.platform_result.executed_ops != 1
        ):
            raise ValueError(
                "partial delivery requires confirmed effect progress"
            )
        if self.status == "indeterminate" and (
            self.termination == "none"
            or self.platform_result.executed_ops != 1
        ):
            raise ValueError(
                "indeterminate delivery requires a possible effect"
            )
        if self.status in {"cancelled", "timeout", "failed", "not_started"} and (
            self.utf16_units_confirmed != 0
            or self.platform_result.executed_ops != 0
        ):
            raise ValueError(
                f"{self.status} delivery cannot claim effect progress"
            )
        if (
            self.status == "cancelled"
            and self.termination != "cancelled"
        ) or (
            self.status == "timeout"
            and self.termination != "timeout"
        ):
            raise ValueError(
                "delivery cancellation/timeout termination is inconsistent"
            )


@dataclass(frozen=True)
class GuardedTextResult:
    execution_mode: ExecutionMode
    disposition: TextEffectDisposition
    delivery: TextDeliveryResult | None
    code: str = ""
    details: str = ""

    def __post_init__(self) -> None:
        if self.execution_mode not in {"live", "simulated", "recording"}:
            raise ValueError(
                f"unsupported guarded execution mode: {self.execution_mode!r}"
            )
        if self.disposition not in {
            "not_requested",
            "not_applied",
            "live_applied",
            "partially_applied",
            "simulated",
            "recorded_no_effect",
            "indeterminate",
        }:
            raise ValueError(
                f"unsupported guarded text disposition: {self.disposition!r}"
            )
        if self.disposition == "recorded_no_effect":
            if self.execution_mode != "recording" or self.delivery is not None:
                raise ValueError("recording disposition cannot carry a delivery")
            return
        if self.execution_mode == "recording":
            raise ValueError("recording mode requires recorded_no_effect disposition")
        if self.disposition == "not_requested":
            if self.delivery is not None:
                raise ValueError("not-requested disposition cannot carry delivery")
            return
        if self.delivery is None:
            raise ValueError("an attempted guarded effect requires delivery evidence")
        if self.delivery.execution_mode != self.execution_mode:
            raise ValueError("guarded result and delivery modes differ")
        expected = disposition_for_delivery(self.delivery)
        if self.disposition != expected:
            raise ValueError(
                "guarded text disposition is not derived from its delivery"
            )


@dataclass(frozen=True)
class GuardedLiveTextRequest:
    identity: ProgramExecutionIdentity
    purpose: Literal["mixed_text", "spell"]
    application_id: str
    text: str
    final_target: FinalTargetEvidence
    final_target_evidence_id: str
    endpoint_context: ContextSnapshot
    execution_mode: ExecutionMode
    plan_id: str
    configuration_generation: str
    insertion_policy_resolution_id: str | None
    guideline_resolution_id: str | None
    expected_state_epoch: int
    directive_state_fingerprint: str
    mic_state: Literal["awake"]
    modifier_policy: Literal["require_neutral"] = "require_neutral"
    space_adjustment: BoundarySpaceAdjustment = field(
        default_factory=BoundarySpaceAdjustment
    )

    def __post_init__(self) -> None:
        if not isinstance(self.identity, ProgramExecutionIdentity):
            raise TypeError("guarded text identity must be ProgramExecutionIdentity")
        if self.purpose not in {"mixed_text", "spell"}:
            raise ValueError(f"unsupported guarded text purpose: {self.purpose!r}")
        for name in (
            "application_id",
            "final_target_evidence_id",
            "plan_id",
            "configuration_generation",
            "directive_state_fingerprint",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"guarded text {name} must not be empty")
        if not isinstance(self.text, str) or not self.text:
            raise ValueError("guarded text payload must be nonempty")
        if not isinstance(self.final_target, FinalTargetEvidence):
            raise TypeError("guarded text final target must be FinalTargetEvidence")
        if self.final_target.identity is not self.identity:
            raise ValueError("guarded text target belongs to another identity")
        if self.final_target.evidence_id != self.final_target_evidence_id:
            raise ValueError("guarded text target evidence id differs")
        if not isinstance(self.endpoint_context, ContextSnapshot):
            raise TypeError("guarded text endpoint must be ContextSnapshot")
        if (
            self.endpoint_context.utterance_id != self.identity.utterance_id
            or self.endpoint_context.snapshot_id
            != self.identity.endpoint_context_id
            or self.endpoint_context.environment_generation
            != self.identity.endpoint_generation
        ):
            raise ValueError("guarded text endpoint identity differs")
        if self.execution_mode not in {"live", "simulated", "recording"}:
            raise ValueError(
                f"unsupported guarded text mode: {self.execution_mode!r}"
            )
        if (
            not isinstance(self.expected_state_epoch, int)
            or isinstance(self.expected_state_epoch, bool)
            or self.expected_state_epoch < 0
        ):
            raise ValueError("guarded text expected state epoch is invalid")
        if self.mic_state != "awake":
            raise ValueError("guarded text requests require an awake microphone")
        if self.modifier_policy != "require_neutral":
            raise ValueError("guarded text requires the neutral-modifier policy")
        if not isinstance(self.space_adjustment, BoundarySpaceAdjustment):
            raise TypeError("guarded text space adjustment must be typed")
        if self.purpose == "mixed_text":
            for name in (
                "insertion_policy_resolution_id",
                "guideline_resolution_id",
            ):
                value = getattr(self, name)
                if not isinstance(value, str) or not value:
                    raise ValueError(f"mixed-text request {name} must not be empty")
        elif (
            self.insertion_policy_resolution_id is not None
            or self.guideline_resolution_id is not None
        ):
            raise ValueError(
                "exact spelling requests cannot impersonate dictation policy"
            )
        if self.purpose == "spell" and self.space_adjustment.requested:
            raise ValueError("exact spelling cannot request adjacent-space removal")


def utf16_units(value: str) -> int:
    if not isinstance(value, str):
        raise TypeError("UTF-16 measurement requires a string")
    try:
        encoded = value.encode("utf-16-le")
    except UnicodeEncodeError as exc:
        raise ValueError("text contains an unpaired surrogate") from exc
    return len(encoded) // 2


def boundary_space_guard_failure(
    adjustment: BoundarySpaceAdjustment,
    snapshot: PlatformContextSnapshot,
    expected_focus: ElementRef | None,
) -> str | None:
    """Revalidate one exact caret/selection and its short adjacent guards."""

    if not isinstance(adjustment, BoundarySpaceAdjustment) or not adjustment.requested:
        return "space_adjustment_not_requested"
    if not isinstance(snapshot, PlatformContextSnapshot):
        return "space_adjustment_snapshot_invalid"
    focus = snapshot.focus
    if focus is None:
        return "space_adjustment_focus_unavailable"
    if expected_focus is None or focus.element_ref is None:
        return "space_adjustment_focus_identity_unavailable"
    if focus.element_ref != expected_focus:
        return "space_adjustment_focus_changed"
    selection = snapshot.selection
    if selection is None or selection.is_collapsed is None:
        return "space_adjustment_selection_unavailable"
    expected_collapsed = not adjustment.replacing_selection
    if selection.is_collapsed != expected_collapsed:
        return "space_adjustment_selection_shape_changed"
    if selection.text_truncated or selection.text is None:
        return "space_adjustment_selection_incomplete"
    expected_selected = adjustment.selection_text
    if selection.text != expected_selected:
        return "space_adjustment_selection_text_changed"
    digest = hashlib.sha256(
        selection.text.encode("utf-8", errors="surrogatepass")
    ).hexdigest()
    if (
        adjustment.selection_text_hash is not None
        and digest != adjustment.selection_text_hash
    ):
        return "space_adjustment_selection_hash_changed"
    if selection.text_hash is not None and selection.text_hash != digest:
        return "space_adjustment_live_selection_hash_invalid"
    surrounding = snapshot.surrounding_text
    if surrounding is None:
        return "space_adjustment_surrounding_unavailable"
    if surrounding.selected != expected_selected:
        return "space_adjustment_surrounding_selection_changed"
    if (
        adjustment.left.status == "planned"
        and (
            surrounding.before_edge != "contiguous"
            or not surrounding.before.endswith(adjustment.left.guard)
        )
    ):
        return "space_adjustment_left_guard_changed"
    if (
        adjustment.right.status == "planned"
        and (
            surrounding.after_edge != "contiguous"
            or not surrounding.after.startswith(adjustment.right.guard)
        )
    ):
        return "space_adjustment_right_guard_changed"
    return None


def canonicalize_complete_text_effect(
    execution_mode: Literal["live", "simulated"],
    result: ExecutionResult,
) -> CanonicalTextEffectRecord | None:
    if (
        result.status != "success"
        or result.executed_ops != 1
        or result.total_ops != 1
    ):
        return None
    if execution_mode == "live":
        if result.effect_evidence not in {
            EffectEvidence.INPUT_DELIVERED,
            EffectEvidence.VERIFIED,
        }:
            return None
        evidence = EffectEvidence.INPUT_DELIVERED
    else:
        if result.effect_evidence is not EffectEvidence.NOT_APPLICABLE:
            return None
        evidence = EffectEvidence.NOT_APPLICABLE
    return CanonicalTextEffectRecord(
        execution_mode=execution_mode,
        effect_evidence=evidence,
    )


def disposition_for_delivery(
    delivery: TextDeliveryResult,
) -> TextEffectDisposition:
    if delivery.status == "complete":
        return (
            "live_applied"
            if delivery.execution_mode == "live"
            else "simulated"
        )
    if delivery.status == "partial":
        return "partially_applied"
    if delivery.status == "indeterminate":
        return "indeterminate"
    return "not_applied"


def delivery_from_execution_result(
    execution_mode: Literal["live", "simulated"],
    text: str,
    result: ExecutionResult,
    *,
    submission_batches: int,
) -> TextDeliveryResult:
    total = utf16_units(text)
    canonical = canonicalize_complete_text_effect(execution_mode, result)
    if canonical is not None:
        status: TextDeliveryStatus = "complete"
        termination: TextDeliveryTermination = "none"
        confirmed = total
    elif result.status == "interrupted":
        status = "cancelled"
        termination = "cancelled"
        confirmed = 0
    elif result.executed_ops:
        status = "indeterminate"
        termination = "internal_error"
        confirmed = 0
    else:
        status = "failed"
        termination = "internal_error"
        confirmed = 0
    return TextDeliveryResult(
        execution_mode=execution_mode,
        status=status,
        termination=termination,
        utf16_units_total=total,
        utf16_units_confirmed=confirmed,
        submission_batches=submission_batches,
        platform_result=result,
        canonical_complete_effect=canonical,
        diagnostic_effect_evidence=result.effect_evidence,
    )


class GuardedLiveTextService:
    """One retained, basis-bound authority for generic text effects."""

    def __init__(
        self,
        backend: PlatformBackend,
        actions: ActionsConfig,
        *,
        backend_info: BackendInfo | None = None,
        allow_unknown_editability: bool = False,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(actions, ActionsConfig):
            raise TypeError("guarded text service requires ActionsConfig")
        if type(allow_unknown_editability) is not bool:
            raise TypeError("allow_unknown_editability must be a boolean")
        self._backend = backend
        self._actions = actions
        self._allow_unknown_editability = allow_unknown_editability
        self._monotonic = monotonic
        if backend_info is not None and not isinstance(
            backend_info,
            BackendInfo,
        ):
            raise TypeError("guarded text backend_info must be BackendInfo")
        if backend_info is None:
            try:
                backend_info = backend.info()
            except (AttributeError, NotImplementedError):
                backend_info = BackendInfo()
        self._backend_info = backend_info

    @property
    def backend(self) -> PlatformBackend:
        return self._backend

    def admit(
        self,
        request: GuardedLiveTextRequest,
        *,
        cancel: threading.Event | None = None,
    ) -> str | None:
        """Check a prepared text request without delivery or state publication."""

        admission = self._admit(request, cancel=cancel)
        return None if admission is None else admission[0]

    def _admit(
        self,
        request: GuardedLiveTextRequest,
        *,
        cancel: threading.Event | None = None,
    ) -> tuple[str, str] | None:
        """Return ``(code, details)`` for a refusal; details explain it to the user."""

        if not isinstance(request, GuardedLiveTextRequest):
            raise TypeError("guarded text service requires GuardedLiveTextRequest")
        if request.execution_mode != "recording":
            expected_backend_mode = (
                "live" if request.execution_mode == "live" else "simulated"
            )
            if self._backend_info.effect_mode != expected_backend_mode:
                return _plain_refusal("backend_execution_mode_mismatch")
        if cancel is not None and cancel.is_set():
            return _plain_refusal("cancelled_before_text")
        target_code = self._target_refusal(request.final_target)
        if target_code is not None:
            return _plain_refusal(target_code)
        capabilities = self._backend_info.capabilities
        if not capabilities.can_insert_text:
            return _plain_refusal("text_insertion_capability_unavailable")
        if not self._backend_info.can_validate_active_window:
            return _plain_refusal("active_window_validation_capability_unavailable")
        if not self._backend_info.can_report_held_modifiers:
            return _plain_refusal("modifier_state_capability_unavailable")
        poison = getattr(self._backend, "poison_record", None)
        if poison is not None:
            return _plain_refusal("platform_execution_poisoned")
        units = utf16_units(request.text)
        if units > self._actions.max_live_text_utf16_units:
            return _plain_refusal("text_delivery_bound_exceeded")
        try:
            modifiers = self._backend.read_modifier_state()
        except Exception:  # noqa: BLE001 - capability reads are an effect boundary
            return _plain_refusal("modifier_state_read_failed")
        modifier_code = _modifier_refusal(modifiers)
        if modifier_code is not None:
            return modifier_code, _modifier_refusal_details(modifier_code, modifiers)
        return None

    def execute(
        self,
        request: GuardedLiveTextRequest,
        *,
        cancel: threading.Event | None = None,
    ) -> GuardedTextResult:
        # Revalidate even a previously admitted Q0 request at the delivery boundary.
        refusal = self._admit(request, cancel=cancel)
        if refusal is not None:
            return self._refuse(request, *refusal)
        if request.execution_mode == "recording":
            return GuardedTextResult(
                "recording",
                "recorded_no_effect",
                None,
                code="recording_no_effect",
            )

        capabilities = self._backend_info.capabilities
        units = utf16_units(request.text)
        plan = ActionPlan(
            plan_id=request.plan_id,
            ops=(OpText(request.text),),
            source_utterance_id=request.identity.utterance_id,
            risk="low",
            preconditions=ActionPreconditions(
                expected_active_window=request.final_target.active_window
            ),
            endpoint_context_id=request.endpoint_context.snapshot_id,
            endpoint_generation=request.endpoint_context.environment_generation,
        )
        deadline = (
            self._monotonic()
            + self._actions.text_effect_timeout_ms / 1000.0
        )
        execute_text = getattr(self._backend, "execute_text", None)
        execute_range = getattr(
            self._backend,
            "execute_text_range_replacement",
            None,
        )
        adjustment = request.space_adjustment
        try:
            if (
                adjustment.requested
                and capabilities.can_replace_text_range
                and callable(execute_range)
            ):
                delivery = execute_range(
                    plan,
                    adjustment,
                    request.final_target.focus_element,
                    cancel=cancel,
                    deadline_monotonic=deadline,
                    chunk_utf16_units=(
                        self._actions.text_cancel_chunk_utf16_units
                    ),
                )
                if not isinstance(delivery, TextDeliveryResult):
                    raise TypeError(
                        "backend range replacement returned a non-delivery result"
                    )
            elif callable(execute_text):
                delivery = execute_text(
                    plan,
                    cancel=cancel,
                    deadline_monotonic=deadline,
                    chunk_utf16_units=(
                        self._actions.text_cancel_chunk_utf16_units
                    ),
                )
                if not isinstance(delivery, TextDeliveryResult):
                    raise TypeError(
                        "backend execute_text returned a non-delivery result"
                    )
                if adjustment.requested:
                    left, right = adjustment.planned_counts
                    delivery = replace(
                        delivery,
                        space_adjustment=BoundarySpaceAdjustmentOutcome(
                            "fallback",
                            left,
                            right,
                            0,
                            0,
                            (
                                "range_replacement_capability_unavailable"
                                if not capabilities.can_replace_text_range
                                else "range_replacement_backend_unavailable"
                            ),
                            "add_only",
                        ),
                    )
            else:
                platform_result = self._backend.execute(plan, cancel=cancel)
                delivery = delivery_from_execution_result(
                    request.execution_mode,
                    request.text,
                    platform_result,
                    submission_batches=int(platform_result.executed_ops > 0),
                )
                if adjustment.requested:
                    left, right = adjustment.planned_counts
                    delivery = replace(
                        delivery,
                        space_adjustment=BoundarySpaceAdjustmentOutcome(
                            "fallback",
                            left,
                            right,
                            0,
                            0,
                            "range_replacement_backend_unavailable",
                            "add_only",
                        ),
                    )
        except Exception as exc:  # noqa: BLE001 - backend effect boundary
            # Keep the original exception message so indeterminate delivery is diagnosable.
            platform_result = ExecutionResult(
                "error",
                f"guarded_text_backend_exception:{type(exc).__name__}: {exc}",
                executed_ops=1,
                total_ops=1,
                effect_evidence=EffectEvidence.INDETERMINATE,
            )
            delivery = TextDeliveryResult(
                execution_mode=request.execution_mode,
                status="indeterminate",
                termination="internal_error",
                utf16_units_total=units,
                utf16_units_confirmed=0,
                submission_batches=1,
                platform_result=platform_result,
                canonical_complete_effect=None,
                diagnostic_effect_evidence=EffectEvidence.INDETERMINATE,
                space_adjustment=(
                    BoundarySpaceAdjustmentOutcome()
                    if not adjustment.requested
                    else BoundarySpaceAdjustmentOutcome(
                        "indeterminate",
                        *adjustment.planned_counts,
                        None,
                        None,
                        "range_replacement_backend_exception",
                        "none",
                    )
                ),
            )
        if delivery.execution_mode != request.execution_mode:
            raise ValueError("backend delivery mode differs from guarded request")
        return GuardedTextResult(
            request.execution_mode,
            disposition_for_delivery(delivery),
            delivery,
            code=_guarded_delivery_code(delivery),
            details=delivery.platform_result.details,
        )

    def _target_refusal(self, target: FinalTargetEvidence) -> str | None:
        # Observe-only: password evidence never refuses a text effect
        # (see AGENTS.md core design decision).
        if target.editable is False or target.reliability == "known_noneditable":
            return "known_noneditable_target"
        if target.reliability == "conflicting":
            return "conflicting_target_evidence"
        if target.focus_owner_window != target.active_window:
            return "focus_owner_window_mismatch"
        if not target.foreground_consistent:
            return "unreliable_active_window"
        if target.reliability == "reliable":
            return None
        if (
            target.reliability == "insufficient"
            and self._allow_unknown_editability
            and target.editable is None
        ):
            return None
        return "insufficient_target_evidence"

    @staticmethod
    def _refuse(
        request: GuardedLiveTextRequest,
        code: str,
        details: str | None = None,
    ) -> GuardedTextResult:
        return GuardedTextResult(
            request.execution_mode,
            "not_requested",
            None,
            code=code,
            details=code if details is None else details,
        )


def _plain_refusal(code: str) -> tuple[str, str]:
    return code, code


def _modifier_refusal_details(code: str, evidence: ModifierStateEvidence) -> str:
    """Explain a modifier refusal in user terms; the held keys are Voice Muffin's own record."""

    if code != "modifiers_not_neutral":
        return code
    held = ",".join(sorted(evidence.held))
    return (
        f"{code}; held={held}; Voice Muffin's keyboard controller still records "
        f"{held} as held by an earlier voice command (not by your physical "
        "keyboard), so no text was typed; the GUI will restart the session "
        "automatically with a fresh keyboard controller"
    )


def _modifier_refusal(evidence: ModifierStateEvidence) -> str | None:
    if not isinstance(evidence, ModifierStateEvidence):
        return "modifier_state_invalid"
    if evidence.status == "poisoned":
        return "modifier_state_poisoned"
    if evidence.status != "known":
        return "modifier_state_unknown"
    if evidence.held:
        return "modifiers_not_neutral"
    return None


def _guarded_delivery_code(delivery: TextDeliveryResult) -> str:
    # Backend details may carry evidence after the code ("code; held=ctrl").
    details = delivery.platform_result.details.split(";", 1)[0].strip()
    if details in {
        "modifier_state_poisoned",
        "modifier_state_unknown",
        "modifiers_not_neutral",
    }:
        return details
    if delivery.platform_result.status == "precondition_failed":
        return "active_window_preflight_failed"
    if delivery.status == "complete":
        return "complete"
    if delivery.status in {"cancelled", "timeout"}:
        return delivery.status
    if delivery.status == "partial":
        return "text_delivery_partial"
    if delivery.status == "indeterminate":
        return "text_delivery_indeterminate"
    return "text_delivery_failed"


__all__ = [
    "BoundarySpaceAdjustmentOutcome",
    "BoundarySpaceAdjustmentOutcomeStatus",
    "BoundarySpaceAdjustmentStrategy",
    "CanonicalTextEffectRecord",
    "ExecutionMode",
    "ExpectedTextEffectSummary",
    "GuardedLiveTextRequest",
    "GuardedLiveTextService",
    "GuardedTextResult",
    "TextDeliveryResult",
    "TextDeliveryStatus",
    "TextDeliveryTermination",
    "TextEffectDisposition",
    "boundary_space_guard_failure",
    "canonicalize_complete_text_effect",
    "delivery_from_execution_result",
    "disposition_for_delivery",
    "utf16_units",
]
