# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Literal, Protocol, TypeAlias, cast, get_args

from voice_muffin.commands.model import (
    ActionPlan,
    ActionPreconditions,
    OpMouseClick,
    OpMouseClickAt,
    OpMouseMoveAt,
)
from voice_muffin.context.model import ShowMode, WindowRef
from voice_muffin.core.config import ShowConfig
from voice_muffin.core.show_numbers import show_target_numbers
from voice_muffin.platform.base import ExecutionResult
from voice_muffin.platform.show_hints import (
    ShowHintDiagnostics,
    ShowHintRenderer,
)
from voice_muffin.platform.show_targets import (
    InputObservationSource,
    InputObservationStatus,
    ProgressiveShowTargetCapture,
    ProgressiveShowTargetEnumerator,
    ShowCaptureStage,
    ShowTarget,
    ShowTargetCapture,
    ShowTargetEnumerator,
    ShowTargetValidator,
)
from voice_muffin.recognition.model import RecognitionRoutingMode
from voice_muffin.recognition.overlay_actions import DEFAULT_POINTER_ACTION, PointerAction
from voice_muffin.recognition.show_numbers import ShowUtteranceResolution
from voice_muffin.runtime.events import (
    ShowModeChangeReason,
    ShowTargetsChanged,
    ShowTargetsChangeReason,
    ShowTransitionRefusalReason,
)

ShowLifecycleState: TypeAlias = Literal[
    "off",
    "active",
    "arming",
    "refreshing",
    "stopping",
]
ShowTransitionAction: TypeAlias = Literal[
    "activate",
    "deactivate",
    "promote",
    "refresh",
    "cancel",
    "refuse",
    "continue_cleanup",
]
ShowTransitionDisposition: TypeAlias = Literal["changed", "refused", "silent"]
ShowClickPreflightStatus: TypeAlias = Literal[
    "valid",
    "stale_mode",
    "stale_snapshot",
    "hidden_snapshot",
    "number_unmapped",
]

_SHOW_MODES = frozenset({"off", "transient", "sticky"})
_SHOW_CHANGE_REASONS = frozenset(get_args(ShowModeChangeReason))
_SHOW_REFUSAL_REASONS = frozenset(get_args(ShowTransitionRefusalReason))
_SHOW_TRANSITION_ACTIONS = frozenset(get_args(ShowTransitionAction))
_LIFECYCLE_STATES = frozenset(
    {"off", "active", "arming", "refreshing", "stopping"}
)


@dataclass(frozen=True)
class ShowTransitionRequest:
    """One worker-owned Show request with identity allocated before work."""

    transition_id: str
    utterance_id: str | None
    current_mode: ShowMode
    requested: ShowMode
    lifecycle: ShowLifecycleState | None = None
    cause: ShowModeChangeReason | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.transition_id, str) or not self.transition_id.strip():
            raise ValueError("Show transition request id must not be empty")
        object.__setattr__(self, "transition_id", self.transition_id.strip())
        if self.utterance_id is not None:
            if not isinstance(self.utterance_id, str) or not self.utterance_id.strip():
                raise ValueError("Show transition utterance id must be nonempty or None")
            object.__setattr__(self, "utterance_id", self.utterance_id.strip())
        if self.current_mode not in _SHOW_MODES or self.requested not in _SHOW_MODES:
            raise ValueError("Show transition request contains an unsupported mode")
        lifecycle = self.lifecycle
        if lifecycle is None:
            lifecycle = "off" if self.current_mode == "off" else "active"
            object.__setattr__(self, "lifecycle", lifecycle)
        if lifecycle not in _LIFECYCLE_STATES:
            raise ValueError(f"unsupported Show lifecycle state: {lifecycle!r}")
        if lifecycle == "off" and self.current_mode != "off":
            raise ValueError("an off Show lifecycle requires public mode off")
        if lifecycle == "active" and self.current_mode == "off":
            raise ValueError("an active Show lifecycle requires a public active mode")
        if self.cause is not None and self.cause not in _SHOW_CHANGE_REASONS:
            raise ValueError(f"unsupported Show transition cause: {self.cause!r}")


@dataclass(frozen=True)
class ShowTransitionPolicyDecision:
    """Pure result of the settled M106 public/private re-entry matrix."""

    action: ShowTransitionAction
    mode: ShowMode | None = None
    reason: ShowModeChangeReason | None = None
    refusal_reason: ShowTransitionRefusalReason | None = None

    def __post_init__(self) -> None:
        if self.action not in _SHOW_TRANSITION_ACTIONS:
            raise ValueError(f"unsupported Show policy action: {self.action!r}")
        if self.action == "refuse":
            if (
                self.refusal_reason not in _SHOW_REFUSAL_REASONS
                or self.mode is not None
                or self.reason is not None
            ):
                raise ValueError("a refused Show policy decision requires only a refusal reason")
            return
        if self.action == "continue_cleanup":
            if self.mode is not None or self.reason is not None or self.refusal_reason is not None:
                raise ValueError("continued Show cleanup is a silent policy decision")
            return
        if (
            self.mode not in _SHOW_MODES
            or self.reason not in _SHOW_CHANGE_REASONS
            or self.refusal_reason is not None
        ):
            raise ValueError("a Show policy change requires a mode and change reason")


def resolve_show_transition(
    current_mode: ShowMode,
    requested: ShowMode,
    *,
    lifecycle: ShowLifecycleState | None = None,
    cause: ShowModeChangeReason | None = None,
) -> ShowTransitionPolicyDecision:
    """Resolve every public/private cell without performing lifecycle work."""

    request = ShowTransitionRequest(
        transition_id="policy",
        utterance_id=None,
        current_mode=current_mode,
        requested=requested,
        lifecycle=lifecycle,
        cause=cause,
    )
    effective_lifecycle = request.lifecycle
    assert effective_lifecycle is not None

    if effective_lifecycle in {"arming", "refreshing"}:
        if requested == "off":
            return ShowTransitionPolicyDecision(
                "cancel",
                mode="off",
                reason=cause or "show_off",
            )
        return ShowTransitionPolicyDecision(
            "refuse",
            refusal_reason="transition_busy",
        )
    if effective_lifecycle == "stopping":
        if requested == "off":
            return ShowTransitionPolicyDecision("continue_cleanup")
        return ShowTransitionPolicyDecision(
            "refuse",
            refusal_reason="transition_busy",
        )

    if current_mode == "off":
        if requested == "off":
            return ShowTransitionPolicyDecision(
                "deactivate",
                mode="off",
                reason=cause or "show_off",
            )
        return ShowTransitionPolicyDecision(
            "activate",
            mode=requested,
            reason=cause or "command",
        )

    if current_mode == "transient":
        if requested == "sticky":
            return ShowTransitionPolicyDecision(
                "promote",
                mode="sticky",
                reason=cause or "command",
            )
        return ShowTransitionPolicyDecision(
            "deactivate",
            mode="off",
            reason=(cause or "show_off") if requested == "off" else "transient_unknown",
        )

    if requested == "off":
        return ShowTransitionPolicyDecision(
            "deactivate",
            mode="off",
            reason=cause or "show_off",
        )
    if requested == "transient":
        return ShowTransitionPolicyDecision(
            "deactivate",
            mode="off",
            reason=cause or "command",
        )
    return ShowTransitionPolicyDecision(
        "refresh",
        mode="sticky",
        reason=cause or "command",
    )


@dataclass(frozen=True)
class ShowTransitionResult:
    """Controller completion reported back to the serialized session worker."""

    disposition: ShowTransitionDisposition
    mode: ShowMode | None = None
    reason: ShowModeChangeReason | None = None
    refusal_reason: ShowTransitionRefusalReason | None = None
    mode_epoch: int | None = None
    target_epoch: int | None = None
    target_revision: int | None = None
    routing_generation: int | None = None
    target_events: tuple[ShowTargetsChanged, ...] = ()

    def __post_init__(self) -> None:
        if self.disposition == "changed":
            if (
                self.mode not in _SHOW_MODES
                or self.reason not in _SHOW_CHANGE_REASONS
                or self.refusal_reason is not None
            ):
                raise ValueError("a changed Show result requires a mode and change reason")
        elif self.disposition == "refused":
            if (
                self.refusal_reason not in _SHOW_REFUSAL_REASONS
                or self.mode is not None
                or self.reason is not None
            ):
                raise ValueError("a refused Show result requires only a refusal reason")
        elif self.disposition != "silent":
            raise ValueError(f"unsupported Show result disposition: {self.disposition!r}")
        elif self.mode is not None or self.reason is not None or self.refusal_reason is not None:
            raise ValueError("a silent Show result cannot publish transition fields")
        for name in ("mode_epoch", "target_epoch", "target_revision"):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, int) or isinstance(value, bool) or value <= 0
            ):
                raise ValueError(f"Show result {name} must be positive or None")
        if self.routing_generation is not None and (
            not isinstance(self.routing_generation, int)
            or isinstance(self.routing_generation, bool)
            or self.routing_generation < 0
        ):
            raise ValueError("Show result routing generation must be non-negative or None")
        if not isinstance(self.target_events, tuple) or any(
            not isinstance(event, ShowTargetsChanged) for event in self.target_events
        ):
            raise TypeError("Show result target_events must contain ShowTargetsChanged values")

    @classmethod
    def changed(
        cls,
        mode: ShowMode,
        reason: ShowModeChangeReason,
        *,
        mode_epoch: int | None = None,
        target_epoch: int | None = None,
        target_revision: int | None = None,
        routing_generation: int | None = None,
        target_events: tuple[ShowTargetsChanged, ...] = (),
    ) -> ShowTransitionResult:
        return cls(
            "changed",
            mode=mode,
            reason=reason,
            mode_epoch=mode_epoch,
            target_epoch=target_epoch,
            target_revision=target_revision,
            routing_generation=routing_generation,
            target_events=target_events,
        )

    @classmethod
    def refused(
        cls,
        reason: ShowTransitionRefusalReason,
        *,
        target_events: tuple[ShowTargetsChanged, ...] = (),
    ) -> ShowTransitionResult:
        return cls("refused", refusal_reason=reason, target_events=target_events)

    @classmethod
    def silent(
        cls,
        *,
        target_epoch: int | None = None,
        target_revision: int | None = None,
        routing_generation: int | None = None,
        target_events: tuple[ShowTargetsChanged, ...] = (),
    ) -> ShowTransitionResult:
        return cls(
            "silent",
            target_epoch=target_epoch,
            target_revision=target_revision,
            routing_generation=routing_generation,
            target_events=target_events,
        )


@dataclass(frozen=True)
class ShowTargetSnapshot:
    """Immutable numbered registry proven to match one rendered epoch."""

    epoch: int
    targets: tuple[ShowTarget, ...]
    foreground_window: WindowRef | None
    captured_at_monotonic: float
    capture_environment_generation: int
    capture_input_observation_status: InputObservationStatus
    capture_input_counts: tuple[tuple[str, int], ...]
    rendered_at_monotonic: float
    capture_diagnostics: tuple[str, ...] = ()
    omitted_occluded: int = 0
    truncated: bool = False
    capture_ms: float = 0.0
    paint_ms: float = 0.0
    revision: int = 1
    capture_stage: ShowCaptureStage = "final"
    ready_ms: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.epoch, int) or isinstance(self.epoch, bool) or self.epoch <= 0:
            raise ValueError("Show target snapshot epoch must be positive")
        if (
            not isinstance(self.revision, int)
            or isinstance(self.revision, bool)
            or self.revision <= 0
        ):
            raise ValueError("Show target snapshot revision must be positive")
        if not isinstance(self.targets, tuple) or any(
            not isinstance(target, ShowTarget) for target in self.targets
        ):
            raise TypeError("Show target snapshot targets must contain ShowTarget values")
        if not self.targets:
            raise ValueError("Show target snapshot must contain at least one target")
        if tuple(target.number for target in self.targets) != show_target_numbers(
            len(self.targets)
        ):
            raise ValueError("Show target snapshot numbers must follow zero-free order")
        if self.foreground_window is not None and not isinstance(
            self.foreground_window, WindowRef
        ):
            raise TypeError("Show snapshot foreground_window must be a WindowRef or None")
        for name in (
            "captured_at_monotonic",
            "rendered_at_monotonic",
            "capture_ms",
            "paint_ms",
            "ready_ms",
        ):
            value = getattr(self, name)
            if (
                not isinstance(value, int | float)
                or isinstance(value, bool)
                or value < 0
            ):
                raise ValueError(f"Show target snapshot {name} must be non-negative")
        for name in ("capture_environment_generation", "omitted_occluded"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"Show target snapshot {name} must be non-negative")
        if self.capture_input_observation_status not in {
            "ready",
            "unavailable",
            "stopped",
            "failed",
        }:
            raise ValueError("unsupported Show capture input-observation status")
        if not isinstance(self.capture_input_counts, tuple):
            raise TypeError("Show snapshot input counts must be a tuple")
        if not isinstance(self.capture_diagnostics, tuple) or any(
            not isinstance(value, str) for value in self.capture_diagnostics
        ):
            raise TypeError("Show snapshot capture diagnostics must be strings")
        if not isinstance(self.truncated, bool):
            raise TypeError("Show target snapshot truncated must be a boolean")
        if self.capture_stage not in {"foreground", "final"}:
            raise ValueError(
                f"unsupported Show snapshot capture stage: {self.capture_stage!r}"
            )

    @classmethod
    def from_capture(
        cls,
        epoch: int,
        capture: ShowTargetCapture,
        *,
        revision: int = 1,
        rendered_at_monotonic: float = 0.0,
        ready_ms: float = 0.0,
    ) -> ShowTargetSnapshot:
        return cls(
            epoch=epoch,
            targets=capture.targets,
            foreground_window=capture.foreground_window,
            captured_at_monotonic=capture.captured_at_monotonic,
            capture_environment_generation=capture.environment_generation,
            capture_input_observation_status=capture.input_observation_status,
            capture_input_counts=capture.input_counts,
            capture_diagnostics=capture.diagnostics,
            rendered_at_monotonic=rendered_at_monotonic,
            omitted_occluded=capture.omitted_occluded,
            truncated=capture.truncated,
            capture_ms=capture.capture_ms,
            revision=revision,
            capture_stage=capture.capture_stage,
            ready_ms=ready_ms,
        )


@dataclass(frozen=True)
class ShowUtteranceAdmission:
    """Show lifecycle and target identity sampled atomically at SpeechStart."""

    mode: ShowMode
    mode_epoch: int
    target_epoch: int | None
    lifecycle: ShowLifecycleState
    routing_mode: RecognitionRoutingMode = "normal"
    routing_generation: int = 0
    target_count: int = 0
    target_revision: int | None = None

    def __post_init__(self) -> None:
        if self.mode not in _SHOW_MODES:
            raise ValueError(f"unsupported admitted Show mode: {self.mode!r}")
        if (
            not isinstance(self.mode_epoch, int)
            or isinstance(self.mode_epoch, bool)
            or self.mode_epoch < 0
        ):
            raise ValueError("Show admission mode epoch must be non-negative")
        if self.target_epoch is not None and (
            not isinstance(self.target_epoch, int)
            or isinstance(self.target_epoch, bool)
            or self.target_epoch <= 0
        ):
            raise ValueError("Show admission target epoch must be positive or None")
        if self.target_revision is not None and (
            not isinstance(self.target_revision, int)
            or isinstance(self.target_revision, bool)
            or self.target_revision <= 0
        ):
            raise ValueError("Show admission target revision must be positive or None")
        if self.lifecycle not in _LIFECYCLE_STATES:
            raise ValueError(f"unsupported admitted Show lifecycle: {self.lifecycle!r}")
        if self.routing_mode not in {"normal", "show_transient", "show_sticky"}:
            raise ValueError(f"unsupported admitted Show route: {self.routing_mode!r}")
        if (
            not isinstance(self.routing_generation, int)
            or isinstance(self.routing_generation, bool)
            or self.routing_generation < 0
        ):
            raise ValueError("Show admission routing generation must be non-negative")
        if (
            not isinstance(self.target_count, int)
            or isinstance(self.target_count, bool)
            or self.target_count < 0
        ):
            raise ValueError("Show admission target count must be non-negative")


@dataclass(frozen=True)
class ShowClickPreflight:
    """Internal displayed-mapping checks made before effect authority."""

    status: ShowClickPreflightStatus
    number: int | None
    target_epoch: int | None
    target: ShowTarget | None = None
    target_revision: int | None = None

    def __post_init__(self) -> None:
        if self.status not in {
            "valid",
            "stale_mode",
            "stale_snapshot",
            "hidden_snapshot",
            "number_unmapped",
        }:
            raise ValueError(f"unsupported Show click preflight status: {self.status!r}")
        if self.number is not None and (
            not isinstance(self.number, int) or isinstance(self.number, bool)
        ):
            raise TypeError("Show click number must be an integer or None")
        if self.target_epoch is not None and (
            not isinstance(self.target_epoch, int)
            or isinstance(self.target_epoch, bool)
            or self.target_epoch <= 0
        ):
            raise ValueError("Show click target epoch must be positive or None")
        if self.target_revision is not None and (
            not isinstance(self.target_revision, int)
            or isinstance(self.target_revision, bool)
            or self.target_revision <= 0
        ):
            raise ValueError("Show click target revision must be positive or None")
        if self.target is not None and not isinstance(self.target, ShowTarget):
            raise TypeError("Show click target must be a ShowTarget or None")
        if self.status == "valid" and (self.number is None) != (self.target is None):
            raise ValueError("a valid Show click must address either one target or the current pointer")


@dataclass(frozen=True)
class ShowClickPreparation:
    """Controller-owned preflight plus the only plan authorized by that proof."""

    utterance_id: str
    admission: ShowUtteranceAdmission
    preflight: ShowClickPreflight
    plan: ActionPlan | None = None
    action: PointerAction = DEFAULT_POINTER_ACTION

    def __post_init__(self) -> None:
        if not isinstance(self.utterance_id, str) or not self.utterance_id.strip():
            raise ValueError("Show click utterance id must not be empty")
        object.__setattr__(self, "utterance_id", self.utterance_id.strip())
        if not isinstance(self.admission, ShowUtteranceAdmission):
            raise TypeError("Show click admission is invalid")
        if not isinstance(self.preflight, ShowClickPreflight):
            raise TypeError("Show click preflight is invalid")
        if not isinstance(self.action, PointerAction):
            raise TypeError("Show click pointer action is invalid")
        if (self.plan is None) == (self.preflight.status == "valid"):
            raise ValueError("only a valid Show click preflight may carry a plan")


@dataclass(frozen=True)
class ShowControllerDiagnostics:
    lifecycle: ShowLifecycleState
    mode: ShowMode
    mode_epoch: int
    target_epoch: int | None
    target_count: int
    routing_mode: RecognitionRoutingMode
    routing_generation: int
    renderer: ShowHintDiagnostics
    target_revision: int | None = None
    capture_stage: ShowCaptureStage | None = None
    continuation_id: str | None = None
    transitions: int = 0
    failures: int = 0
    last_failure: str = ""


@dataclass(frozen=True)
class _ShowCaptureContinuation:
    """Identity and immutable foreground evidence for one pending extension."""

    continuation_id: str
    operation: ProgressiveShowTargetCapture
    request: ShowTransitionRequest
    mode: ShowMode
    snapshot: ShowTargetSnapshot


class ShowControllerService(Protocol):
    """Minimum duck-typed seam retained for focused session tests."""

    def request_transition(
        self,
        request: ShowTransitionRequest,
    ) -> ShowTransitionResult: ...


class ShowController:
    """Session-owned transaction coordinator for routing, targets, and hints."""

    manages_recognition_routing = True

    def __init__(
        self,
        config: ShowConfig,
        enumerator: ShowTargetEnumerator,
        renderer: ShowHintRenderer,
        *,
        validator: ShowTargetValidator | None = None,
        generation_sampler: Callable[[], int] | None = None,
        input_source: InputObservationSource | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        settle_wait: Callable[[threading.Event, float], bool] | None = None,
    ) -> None:
        if not isinstance(config, ShowConfig):
            raise TypeError("Show controller config must be a ShowConfig")
        self._config = config
        self._enumerator = enumerator
        self._renderer = renderer
        # Keep the former injection keyword source-compatible, but numbered clicks
        # intentionally never consult a target validator after hints are published.
        _ = validator
        self._generation_sampler = generation_sampler
        self._input_source = input_source
        self._monotonic = monotonic
        self._settle_wait = settle_wait or _wait_for_cancel
        self._lock = threading.RLock()
        self._operation_lock = threading.Lock()
        self._cancel_requested = threading.Event()
        self._lifecycle: ShowLifecycleState = "off"
        self._mode: ShowMode = "off"
        self._mode_epoch = 0
        self._snapshot: ShowTargetSnapshot | None = None
        self._next_target_epoch = 0
        self._routing_mode: RecognitionRoutingMode = "normal"
        self._routing_generation = 0
        self._started = False
        self._transitions = 0
        self._failures = 0
        self._last_failure = ""
        self._pending_click: ShowClickPreparation | None = None
        self._active_capture_operation: ProgressiveShowTargetCapture | None = None
        self._continuation: _ShowCaptureContinuation | None = None
        self._continuation_notifier: Callable[[str], None] | None = None

    @property
    def lifecycle(self) -> ShowLifecycleState:
        with self._lock:
            return self._lifecycle

    @property
    def snapshot(self) -> ShowTargetSnapshot | None:
        with self._lock:
            return self._snapshot

    def start(self) -> ShowControllerDiagnostics:
        with self._lock:
            already_started = self._started
            self._started = True
        if not already_started:
            try:
                diagnostics = self._renderer.start()
            except Exception as error:
                self._record_failure(_failure_detail("renderer_start", error))
            else:
                if not diagnostics.available or not diagnostics.running:
                    self._record_failure(
                        diagnostics.last_error or "show_hint_renderer_unavailable"
                    )
        return self.diagnostics()

    def bind_continuation_notifier(
        self,
        notifier: Callable[[str], None],
    ) -> None:
        """Bind the session handoff used by capture-thread completion callbacks."""

        if not callable(notifier):
            raise TypeError("Show continuation notifier must be callable")
        with self._lock:
            self._continuation_notifier = notifier

    def synchronize(
        self,
        mode: ShowMode,
        *,
        mode_epoch: int = 0,
        routing_generation: int = 0,
    ) -> None:
        """Bind construction-time state before the session starts admitting speech."""

        if mode not in _SHOW_MODES:
            raise ValueError(f"unsupported synchronized Show mode: {mode!r}")
        with self._lock:
            self._mode = mode
            self._mode_epoch = mode_epoch
            self._lifecycle = "off" if mode == "off" else "active"
            self._routing_mode = _route_for_mode(mode)
            self._routing_generation = routing_generation

    def current_admission(self) -> ShowUtteranceAdmission:
        with self._lock:
            snapshot = self._snapshot
            return ShowUtteranceAdmission(
                mode=self._mode,
                mode_epoch=self._mode_epoch,
                target_epoch=None if snapshot is None else snapshot.epoch,
                lifecycle=self._lifecycle,
                routing_mode=self._routing_mode,
                routing_generation=self._routing_generation,
                target_count=0 if snapshot is None else len(snapshot.targets),
                target_revision=None if snapshot is None else snapshot.revision,
            )

    def request_transition(
        self,
        request: ShowTransitionRequest,
    ) -> ShowTransitionResult:
        if not self._operation_lock.acquire(blocking=False):
            with self._lock:
                decision = resolve_show_transition(
                    self._mode,
                    request.requested,
                    lifecycle=self._lifecycle,
                    cause=request.cause,
                )
            if decision.action == "cancel":
                self._cancel_requested.set()
                self._cancel_capture_work()
                self._operation_lock.acquire()
                self._operation_lock.release()
                return self.request_transition(request)
            if decision.action == "continue_cleanup":
                return ShowTransitionResult.silent()
            return ShowTransitionResult.refused("transition_busy")

        try:
            self._cancel_requested.clear()
            with self._lock:
                mode = self._mode
                lifecycle = self._lifecycle
            if mode != request.current_mode:
                # StateStore is authoritative at request admission; repair only an
                # inactive construction-time mismatch, never a displayed snapshot.
                with self._lock:
                    if self._snapshot is None and self._lifecycle in {"off", "active"}:
                        self._mode = request.current_mode
                        self._lifecycle = (
                            "off" if request.current_mode == "off" else "active"
                        )
                        self._set_route_locked(_route_for_mode(request.current_mode))
                        mode = self._mode
                        lifecycle = self._lifecycle
            decision = resolve_show_transition(
                mode,
                request.requested,
                lifecycle=lifecycle,
                cause=request.cause,
            )
            if decision.action == "refuse":
                assert decision.refusal_reason is not None
                return ShowTransitionResult.refused(decision.refusal_reason)
            if decision.action == "continue_cleanup":
                return ShowTransitionResult.silent()
            if decision.action == "activate":
                assert decision.mode is not None and decision.reason is not None
                return self._activate(request, decision.mode, decision.reason)
            if decision.action == "promote":
                assert decision.reason is not None
                return self._promote(request, decision.reason)
            if decision.action == "refresh":
                assert decision.reason is not None
                return self._refresh(request, decision.reason)
            assert decision.mode == "off" and decision.reason is not None
            return self._deactivate(request, decision.reason)
        finally:
            self._operation_lock.release()

    def resolve_recognition(
        self,
        admission: ShowUtteranceAdmission,
        resolution: ShowUtteranceResolution,
    ) -> ShowUtteranceResolution:
        """Bind a modal number to the exact snapshot admitted at SpeechStart."""

        with self._lock:
            snapshot = self._snapshot
            ready = (
                admission.lifecycle == "active"
                and self._lifecycle == "active"
                and admission.mode == self._mode
                and admission.mode_epoch == self._mode_epoch
                and admission.target_epoch is not None
                and admission.target_revision is not None
                and snapshot is not None
                and admission.target_epoch == snapshot.epoch
                and admission.target_revision <= snapshot.revision
            )
        if admission.lifecycle in {"arming", "refreshing", "stopping"}:
            reason = (
                "show_refresh_in_progress"
                if admission.lifecycle == "refreshing"
                else "show_not_ready"
            )
            return replace(
                resolution,
                disposition="show_not_ready",
                number=None,
                reason=reason,
            )
        if resolution.disposition in {"number", "pointer"} and not ready:
            return replace(
                resolution,
                disposition="show_not_ready",
                reason="show_snapshot_changed",
            )
        return resolution

    def prepare_click(
        self,
        admission: ShowUtteranceAdmission,
        number: int,
        *,
        utterance_id: str,
        action: PointerAction = DEFAULT_POINTER_ACTION,
    ) -> ShowClickPreparation:
        """Hold the lifecycle authority from final preflight through execution."""

        if not isinstance(admission, ShowUtteranceAdmission):
            raise TypeError("Show click admission must be ShowUtteranceAdmission")
        if not isinstance(number, int) or isinstance(number, bool):
            raise TypeError("Show click number must be an integer")
        if not isinstance(action, PointerAction):
            raise TypeError("Show click pointer action must be a PointerAction")
        self._operation_lock.acquire()
        try:
            self._cancel_requested.clear()
            self._cancel_continuation()
            preflight = self._preflight_click(admission, number)
            plan = None
            if preflight.status == "valid":
                assert preflight.target is not None
                point = preflight.target.click_point
                # A spoken pointer verb chooses the effect; the displayed label
                # still supplies the only authorized point.
                op: OpMouseClickAt | OpMouseMoveAt = (
                    OpMouseMoveAt(point.x, point.y)
                    if action.kind == "move"
                    else OpMouseClickAt(
                        point.x, point.y, action.button, action.click_count, action.modifiers,
                    )
                )
                plan = ActionPlan(
                    plan_id=(
                        f"{utterance_id}:show-click:"
                        f"{preflight.target_epoch}:{preflight.number}"
                    ),
                    ops=(op,),
                    source_utterance_id=utterance_id,
                    risk="low",
                    preconditions=ActionPreconditions(),
                )
            preparation = ShowClickPreparation(
                utterance_id=utterance_id,
                admission=admission,
                preflight=preflight,
                plan=plan,
                action=action,
            )
            with self._lock:
                if self._pending_click is not None:
                    raise RuntimeError("Show controller already owns a pending click")
                self._pending_click = preparation
            return preparation
        except BaseException:
            self._operation_lock.release()
            raise

    def prepare_pointer_click(
        self,
        admission: ShowUtteranceAdmission,
        *,
        utterance_id: str,
        action: PointerAction,
    ) -> ShowClickPreparation:
        """Hold lifecycle authority for an explicit click at the current pointer."""

        if not isinstance(admission, ShowUtteranceAdmission):
            raise TypeError("Show pointer-click admission must be a ShowUtteranceAdmission")
        if action.kind != "click" or action.modifiers:
            raise ValueError("current-pointer Show actions must be unmodified clicks")
        self._operation_lock.acquire()
        try:
            self._cancel_requested.clear()
            self._cancel_continuation()
            preflight = self._preflight_pointer_click(admission)
            plan = None
            if preflight.status == "valid":
                plan = ActionPlan(
                    plan_id=f"{utterance_id}:show-pointer:{preflight.target_epoch}",
                    ops=(OpMouseClick(action.button, action.click_count),),
                    source_utterance_id=utterance_id,
                    risk="low",
                    preconditions=ActionPreconditions(),
                )
            preparation = ShowClickPreparation(
                utterance_id=utterance_id,
                admission=admission,
                preflight=preflight,
                plan=plan,
                action=action,
            )
            with self._lock:
                if self._pending_click is not None:
                    raise RuntimeError("Show controller already owns a pending click")
                self._pending_click = preparation
            return preparation
        except BaseException:
            self._operation_lock.release()
            raise

    def complete_click(
        self,
        preparation: ShowClickPreparation,
        execution: ExecutionResult | None,
        *,
        transition_id: str,
    ) -> ShowTransitionResult:
        """Apply transient cleanup or sticky replacement from the exact result."""

        try:
            with self._lock:
                if self._pending_click is not preparation:
                    raise RuntimeError("Show click completion does not own the pending proof")
                current_mode = self._mode
                current_snapshot = self._snapshot
            request = ShowTransitionRequest(
                transition_id=transition_id,
                utterance_id=preparation.utterance_id,
                current_mode=current_mode,
                requested=current_mode,
                lifecycle=self._lifecycle,
            )
            preflight = preparation.preflight
            snapshot_still_selected = (
                current_snapshot is not None
                and preflight.target_epoch == current_snapshot.epoch
                and preparation.admission.mode_epoch == self._mode_epoch
            )
            if preflight.status != "valid":
                if current_mode == "transient" and snapshot_still_selected:
                    return self._deactivate(request, "stale_target")
                if (
                    current_mode == "sticky"
                    and snapshot_still_selected
                    and preflight.status in {"hidden_snapshot", "number_unmapped"}
                ):
                    # Sticky Show deliberately keeps its captured mapping between
                    # utterances; the user can say "show on" to refresh explicitly.
                    return ShowTransitionResult.silent(
                        target_epoch=preflight.target_epoch,
                        target_revision=preflight.target_revision,
                        routing_generation=self._routing_generation,
                    )
                return ShowTransitionResult.silent()

            if execution is None:
                raise ValueError("a valid Show click requires an execution result")
            succeeded = (
                execution.status == "success"
                and execution.executed_ops == 1
                and execution.total_ops in {None, 1}
            )
            if current_mode == "transient":
                return self._deactivate(
                    request,
                    "click" if succeeded else "failure",
                )
            if current_mode == "sticky" and succeeded:
                # The click may change focus or controls; never leave its old
                # numbered mapping visible for the next sticky utterance.
                return self._refresh(
                    request,
                    "click",
                    publish_mode_change=False,
                    delay_ms=self._config.sticky_refresh_delay_ms,
                )
            if current_mode == "sticky":
                return self._deactivate(request, "failure")
            return ShowTransitionResult.silent()
        finally:
            with self._lock:
                if self._pending_click is preparation:
                    self._pending_click = None
            self._operation_lock.release()

    def _preflight_click(
        self,
        admission: ShowUtteranceAdmission,
        number: int,
    ) -> ShowClickPreflight:
        """Resolve a number only against its admitted active displayed mapping."""

        with self._lock:
            snapshot = self._snapshot
            mode = self._mode
            mode_epoch = self._mode_epoch
            lifecycle = self._lifecycle
        target_epoch = admission.target_epoch
        target_revision = admission.target_revision
        if (
            admission.mode != mode
            or admission.mode_epoch != mode_epoch
            or lifecycle != "active"
        ):
            return ShowClickPreflight(
                "stale_mode",
                number,
                target_epoch,
                target_revision=target_revision,
            )
        if (
            snapshot is None
            or target_epoch is None
            or target_epoch != snapshot.epoch
            or target_revision is None
            or target_revision > snapshot.revision
        ):
            return ShowClickPreflight(
                "stale_snapshot",
                number,
                target_epoch,
                target_revision=target_revision,
            )
        # Labels skip zeros, so use the admitted prefix length rather than a
        # numeric bound; later progressive targets were not visible at admission.
        target = next(
            (
                candidate
                for candidate in snapshot.targets[:admission.target_count]
                if candidate.number == number
            ),
            None,
        )
        if target is None:
            return ShowClickPreflight(
                "number_unmapped",
                number,
                snapshot.epoch,
                target_revision=target_revision,
            )
        try:
            renderer = self._renderer.diagnostics()
        except Exception:
            return ShowClickPreflight(
                "hidden_snapshot",
                number,
                snapshot.epoch,
                target,
                target_revision,
            )
        if (
            not renderer.visible
            or renderer.rendered_epoch != snapshot.epoch
            or renderer.rendered_revision != snapshot.revision
        ):
            return ShowClickPreflight(
                "hidden_snapshot",
                number,
                snapshot.epoch,
                target,
                target_revision,
            )
        # Speaking a displayed number authorizes its captured physical point;
        # do not delay the click with fresh input, window-owner, or UIA probes.
        return ShowClickPreflight(
            "valid",
            number,
            snapshot.epoch,
            target,
            target_revision,
        )

    def _preflight_pointer_click(
        self,
        admission: ShowUtteranceAdmission,
    ) -> ShowClickPreflight:
        """Require the exact active overlay admitted at SpeechStart, without a target."""

        with self._lock:
            snapshot = self._snapshot
            mode = self._mode
            mode_epoch = self._mode_epoch
            lifecycle = self._lifecycle
            routing_mode = self._routing_mode
            routing_generation = self._routing_generation
        if (
            admission.mode != mode
            or admission.mode_epoch != mode_epoch
            or admission.lifecycle != "active"
            or lifecycle != "active"
            or admission.routing_mode != routing_mode
            or admission.routing_generation != routing_generation
        ):
            return ShowClickPreflight(
                "stale_mode",
                None,
                admission.target_epoch,
                target_revision=admission.target_revision,
            )
        if (
            snapshot is None
            or admission.target_epoch is None
            or admission.target_epoch != snapshot.epoch
            or admission.target_revision is None
            or admission.target_revision > snapshot.revision
        ):
            return ShowClickPreflight(
                "stale_snapshot",
                None,
                admission.target_epoch,
                target_revision=admission.target_revision,
            )
        try:
            renderer = self._renderer.diagnostics()
        except Exception:
            return ShowClickPreflight(
                "hidden_snapshot",
                None,
                snapshot.epoch,
                target_revision=admission.target_revision,
            )
        if (
            not renderer.visible
            or renderer.rendered_epoch != snapshot.epoch
            or renderer.rendered_revision != snapshot.revision
        ):
            return ShowClickPreflight(
                "hidden_snapshot",
                None,
                snapshot.epoch,
                target_revision=admission.target_revision,
            )
        return ShowClickPreflight(
            "valid",
            None,
            snapshot.epoch,
            target_revision=admission.target_revision,
        )

    def refresh_for_environment_change(
        self,
        request: ShowTransitionRequest,
        *,
        foreground_window: WindowRef | None,
        environment_generation: int,
    ) -> ShowTransitionResult:
        """Debounce a target-only sticky refresh from relevant speech evidence."""

        if (
            not isinstance(environment_generation, int)
            or isinstance(environment_generation, bool)
            or environment_generation < 0
        ):
            raise ValueError("Show environment generation must be non-negative")
        self._operation_lock.acquire()
        try:
            self._cancel_requested.clear()
            with self._lock:
                snapshot = self._snapshot
                eligible = self._mode == "sticky" and self._lifecycle == "active"
            if not eligible or snapshot is None:
                return ShowTransitionResult.silent()
            foreground_changed = foreground_window != snapshot.foreground_window
            input_changed = False
            source = self._input_source
            if source is not None:
                try:
                    if not source.is_running():
                        return self._deactivate(request, "input_monitor_failed")
                    input_changed = (
                        _normalized_input_counts(source.counts())
                        != snapshot.capture_input_counts
                    )
                except Exception:
                    return self._deactivate(request, "input_monitor_failed")
            elif environment_generation != snapshot.capture_environment_generation:
                input_changed = True
            if not foreground_changed and not input_changed:
                return ShowTransitionResult.silent(
                    target_epoch=snapshot.epoch,
                    target_revision=snapshot.revision,
                    routing_generation=self._routing_generation,
                )
            return self._refresh(
                request,
                "focus_change",
                publish_mode_change=False,
                delay_ms=self._config.sticky_refresh_delay_ms,
            )
        finally:
            self._operation_lock.release()

    def run_navigation(
        self,
        request: ShowTransitionRequest,
        admission: ShowUtteranceAdmission,
        execute: Callable[[], None],
        cancelled: Callable[[], bool],
    ) -> ShowTransitionResult | None:
        """Invalidate the admitted mapping around one complete navigation attempt."""
        with self._operation_lock:
            if (
                admission.mode != "sticky"
                or cancelled()
                or self._cancel_requested.is_set()
                or self._preflight_pointer_click(admission).status != "valid"
            ):
                return None
            return self._refresh(
                request, "navigation", publish_mode_change=False,
                delay_ms=self._config.sticky_refresh_delay_ms,
                execute_after_hide=execute, cancelled=cancelled,
            )

    def state_commit_failed(self) -> None:
        """Compensate internal routing/visual state after a rejected root swap."""

        self._cancel_capture_work()
        try:
            self._renderer.hide()
        except Exception as error:
            self._record_failure(_failure_detail("state_commit_hide", error))
        with self._lock:
            self._snapshot = None
            self._mode = "off"
            self._lifecycle = "off"
            self._set_route_locked("normal")
            # A changed result reserves one public mode epoch before StateStore
            # publication; rejection must make that epoch reusable by the retry.
            self._mode_epoch = max(0, self._mode_epoch - 1)

    def stop(self, deadline_monotonic: float) -> bool:
        self._cancel_requested.set()
        self._cancel_capture_work()
        self._operation_lock.acquire()
        try:
            with self._lock:
                snapshot = self._snapshot
                self._snapshot = None
                self._mode = "off"
                self._lifecycle = "off"
                self._set_route_locked("normal")
            if snapshot is not None:
                try:
                    self._renderer.hide()
                except Exception as error:
                    self._record_failure(_failure_detail("renderer_stop_hide", error))
            try:
                return self._renderer.stop(deadline_monotonic)
            except Exception as error:
                self._record_failure(_failure_detail("renderer_stop", error))
                return False
        finally:
            self._operation_lock.release()

    def diagnostics(self) -> ShowControllerDiagnostics:
        try:
            renderer = self._renderer.diagnostics()
        except Exception as error:
            renderer = ShowHintDiagnostics(
                False,
                failures=1,
                last_error=_failure_detail("renderer_diagnostics", error),
            )
        with self._lock:
            snapshot = self._snapshot
            continuation = self._continuation
            return ShowControllerDiagnostics(
                lifecycle=self._lifecycle,
                mode=self._mode,
                mode_epoch=self._mode_epoch,
                target_epoch=None if snapshot is None else snapshot.epoch,
                target_count=0 if snapshot is None else len(snapshot.targets),
                routing_mode=self._routing_mode,
                routing_generation=self._routing_generation,
                renderer=renderer,
                target_revision=None if snapshot is None else snapshot.revision,
                capture_stage=None if snapshot is None else snapshot.capture_stage,
                continuation_id=(
                    None
                    if continuation is None
                    else continuation.continuation_id
                ),
                transitions=self._transitions,
                failures=self._failures,
                last_failure=self._last_failure,
            )

    def _activate(
        self,
        request: ShowTransitionRequest,
        mode: ShowMode,
        reason: ShowModeChangeReason,
    ) -> ShowTransitionResult:
        with self._lock:
            self._lifecycle = "arming"
            self._mode = mode
            self._set_route_locked(_route_for_mode(mode))
        if not self._services_available():
            return self._activation_failure(request, "show_unavailable")
        snapshot, refusal = self._capture_and_render(request, mode)
        if refusal is not None:
            return self._activation_failure(request, refusal)
        assert snapshot is not None
        if self._cancel_requested.is_set():
            return self._activation_failure(request, "transition_busy")
        with self._lock:
            self._snapshot = snapshot
            self._mode = mode
            self._lifecycle = "active"
            self._mode_epoch += 1
            self._transitions += 1
            mode_epoch = self._mode_epoch
            routing_generation = self._routing_generation
        target_event = self._target_event(
            request,
            action="shown",
            snapshot=snapshot,
            reason=_target_reason(reason),
        )
        return ShowTransitionResult.changed(
            mode,
            reason,
            mode_epoch=mode_epoch,
            target_epoch=snapshot.epoch,
            target_revision=snapshot.revision,
            routing_generation=routing_generation,
            target_events=(target_event,),
        )

    def _promote(
        self,
        request: ShowTransitionRequest,
        reason: ShowModeChangeReason,
    ) -> ShowTransitionResult:
        """Make a displayed transient mapping sticky without repainting it."""

        with self._lock:
            snapshot = self._snapshot
            if snapshot is not None:
                # Lifetime promotion must retain the exact visible mapping and any
                # progressive extension already gathering more targets for it.
                self._mode = "sticky"
                self._lifecycle = "active"
                self._set_route_locked("show_sticky")
                if self._continuation is not None:
                    self._continuation = replace(self._continuation, mode="sticky")
                self._mode_epoch += 1
                self._transitions += 1
                return ShowTransitionResult.changed(
                    "sticky",
                    reason,
                    mode_epoch=self._mode_epoch,
                    target_epoch=snapshot.epoch,
                    target_revision=snapshot.revision,
                    routing_generation=self._routing_generation,
                )

        # Construction-time state repair can expose an active mode without a
        # rendered snapshot; only that inconsistent state needs normal activation.
        return self._activate(request, "sticky", reason)

    def _refresh(
        self,
        request: ShowTransitionRequest,
        reason: ShowModeChangeReason,
        *,
        publish_mode_change: bool = True,
        delay_ms: int = 0,
        execute_after_hide: Callable[[], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> ShowTransitionResult:
        self._cancel_continuation()
        with self._lock:
            old_snapshot = self._snapshot
            self._lifecycle = "refreshing"
            self._snapshot = None
        hidden: tuple[ShowTargetsChanged, ...] = ()
        if old_snapshot is not None:
            try:
                ack = self._renderer.hide()
            except Exception as error:
                detail = _failure_detail("refresh_hide", error)
                self._record_failure(detail)
                return self._refresh_failure(
                    request,
                    hidden,
                    detail,
                    old_snapshot=old_snapshot,
                )
            if not ack.accepted:
                return self._refresh_failure(
                    request,
                    hidden,
                    ack.detail,
                    old_snapshot=old_snapshot,
                )
            hidden = (
                self._target_event(
                    request,
                    action="hidden",
                    snapshot=old_snapshot,
                    reason=_target_reason(reason),
                ),
            )
        if execute_after_hide is not None and not self._cancel_requested.is_set() and not (
            cancelled is not None and cancelled()
        ):
            execute_after_hide()
        if cancelled is not None and (cancelled() or self._cancel_requested.is_set()):
            return self._refresh_failure(request, hidden, "navigation_refresh_cancelled")
        if delay_ms and self._settle_wait(
            self._cancel_requested,
            delay_ms / 1000,
        ):
            return self._refresh_failure(
                request,
                hidden,
                "transition_cancelled_during_settle_delay",
            )
        if cancelled is not None and cancelled():
            return self._refresh_failure(request, hidden, "navigation_refresh_cancelled")
        snapshot, refusal = self._capture_and_render(request, "sticky", cancelled=cancelled)
        if (
            refusal is not None or snapshot is None or self._cancel_requested.is_set()
            or (cancelled is not None and cancelled())
        ):
            return self._refresh_failure(
                request,
                hidden,
                refusal or "transition_cancelled",
            )
        with self._lock:
            self._snapshot = snapshot
            self._mode = "sticky"
            self._lifecycle = "active"
            if publish_mode_change:
                self._mode_epoch += 1
            self._transitions += 1
            mode_epoch = self._mode_epoch
            routing_generation = self._routing_generation
        refreshed = self._target_event(
            request,
            action="refreshed",
            snapshot=snapshot,
            reason=_target_reason(reason),
        )
        if publish_mode_change:
            return ShowTransitionResult.changed(
                "sticky",
                reason,
                mode_epoch=mode_epoch,
                target_epoch=snapshot.epoch,
                target_revision=snapshot.revision,
                routing_generation=routing_generation,
                target_events=(*hidden, refreshed),
            )
        return ShowTransitionResult.silent(
            target_epoch=snapshot.epoch,
            target_revision=snapshot.revision,
            routing_generation=routing_generation,
            target_events=(*hidden, refreshed),
        )

    def _deactivate(
        self,
        request: ShowTransitionRequest,
        reason: ShowModeChangeReason,
    ) -> ShowTransitionResult:
        self._cancel_continuation()
        with self._lock:
            snapshot = self._snapshot
            self._lifecycle = "stopping"
        events: tuple[ShowTargetsChanged, ...] = ()
        if snapshot is not None:
            try:
                ack = self._renderer.hide()
                if not ack.accepted:
                    self._record_failure(ack.detail or "show_hint_hide_failed")
            except Exception as error:
                self._record_failure(_failure_detail("renderer_hide", error))
            events = (
                self._target_event(
                    request,
                    action="hidden",
                    snapshot=snapshot,
                    reason=_target_reason(reason),
                ),
            )
        with self._lock:
            self._snapshot = None
            self._mode = "off"
            self._lifecycle = "off"
            self._set_route_locked("normal")
            self._mode_epoch += 1
            self._transitions += 1
            return ShowTransitionResult.changed(
                "off",
                reason,
                mode_epoch=self._mode_epoch,
                routing_generation=self._routing_generation,
                target_events=events,
            )

    def _capture_and_render(
        self,
        request: ShowTransitionRequest,
        mode: ShowMode,
        *,
        cancelled: Callable[[], bool] | None = None,
    ) -> tuple[ShowTargetSnapshot | None, ShowTransitionRefusalReason | None]:
        """Paint one complete final capture or a stable foreground revision."""

        deadline = self._monotonic() + self._config.capture_timeout_ms / 1000
        try:
            diagnostics = self._renderer.diagnostics()
        except Exception as error:
            self._record_failure(_failure_detail("renderer_diagnostics", error))
            return None, "renderer_failed"
        excluded = (
            ()
            if diagnostics.window_handle is None
            else (diagnostics.window_handle,)
        )
        capture_started = self._monotonic()
        operation: ProgressiveShowTargetCapture | None = None
        continuation_operation: ProgressiveShowTargetCapture | None = None
        try:
            if isinstance(self._enumerator, ProgressiveShowTargetEnumerator):
                operation = self._enumerator.begin_enumeration(
                    self._config.max_targets,
                    deadline,
                    excluded,
                )
                capture_started = operation.started_at_monotonic
                with self._lock:
                    self._active_capture_operation = operation
                foreground = operation.wait_foreground()
                if (
                    operation.final_done
                    or foreground is None
                    or not foreground.targets
                ):
                    capture = operation.final_result()
                else:
                    capture = foreground
                    if len(foreground.targets) >= self._config.max_targets:
                        operation.cancel()
                    else:
                        continuation_operation = operation
            else:
                capture = self._enumerator.enumerate(
                    self._config.max_targets,
                    deadline,
                    excluded,
                )
        except Exception as error:
            self._record_failure(_failure_detail("target_capture", error))
            return None, "capture_failed"
        finally:
            with self._lock:
                if self._active_capture_operation is operation:
                    self._active_capture_operation = None
        if cancelled is not None and (cancelled() or self._cancel_requested.is_set()):
            # A shutdown during enumeration must not repaint the invalidated mapping.
            if continuation_operation is not None:
                continuation_operation.cancel()
            return None, None
        if not capture.targets:
            if continuation_operation is not None:
                continuation_operation.cancel()
            self._record_failure("show_target_capture_empty")
            return None, "no_targets"
        with self._lock:
            self._next_target_epoch += 1
            epoch = self._next_target_epoch
        snapshot, refusal = self._render_capture(
            epoch,
            1,
            capture,
            capture_started,
        )
        if refusal is not None or snapshot is None:
            if continuation_operation is not None:
                continuation_operation.cancel()
            return None, refusal
        if continuation_operation is not None and not self._cancel_requested.is_set():
            continuation = _ShowCaptureContinuation(
                continuation_id=f"{request.transition_id}:capture:{epoch}",
                operation=continuation_operation,
                request=request,
                mode=mode,
                snapshot=snapshot,
            )
            with self._lock:
                self._continuation = continuation
            continuation_operation.add_done_callback(
                lambda: self._notify_capture_completion(
                    continuation.continuation_id
                )
            )
        elif continuation_operation is not None:
            continuation_operation.cancel()
        return snapshot, None

    def _render_capture(
        self,
        epoch: int,
        revision: int,
        capture: ShowTargetCapture,
        capture_started: float,
    ) -> tuple[ShowTargetSnapshot | None, ShowTransitionRefusalReason | None]:
        """Require an exact renderer address acknowledgement before publication."""

        snapshot = ShowTargetSnapshot.from_capture(
            epoch,
            capture,
            revision=revision,
        )
        try:
            acknowledgement = self._renderer.show(snapshot)
        except Exception as error:
            self._record_failure(_failure_detail("renderer_show", error))
            return None, "renderer_failed"
        if (
            not acknowledgement.accepted
            or acknowledgement.epoch != epoch
            or acknowledgement.revision != revision
            or acknowledgement.rendered_epoch != epoch
            or acknowledgement.rendered_revision != revision
        ):
            self._record_failure(
                acknowledgement.detail
                or "show_hint_renderer_address_acknowledgement_failed"
            )
            return None, "renderer_failed"
        return (
            replace(
                snapshot,
                rendered_at_monotonic=acknowledgement.completed_at_monotonic,
                paint_ms=acknowledgement.paint_ms,
                ready_ms=max(
                    0.0,
                    (
                        acknowledgement.completed_at_monotonic
                        - capture_started
                    )
                    * 1000,
                ),
            ),
            None,
        )

    def complete_capture_extension(
        self,
        continuation_id: str,
    ) -> ShowTransitionResult:
        """Validate and atomically append a completed capture on the session worker."""

        if not isinstance(continuation_id, str) or not continuation_id:
            raise ValueError("Show continuation id must not be empty")
        self._operation_lock.acquire()
        try:
            with self._lock:
                continuation = self._continuation
                if (
                    continuation is None
                    or continuation.continuation_id != continuation_id
                    or not self._continuation_is_current_locked(continuation)
                ):
                    return ShowTransitionResult.silent()
            try:
                capture = continuation.operation.final_result()
            except Exception as error:
                with self._lock:
                    still_current = self._continuation is continuation
                if not still_current:
                    return ShowTransitionResult.silent()
                return self._extension_failure(
                    continuation,
                    _failure_detail("show_extension_capture", error),
                )

            detail = self._extension_validation_failure(continuation, capture)
            if detail == "show_extension_no_additional_targets":
                self._detach_continuation(continuation, cancel=False)
                return ShowTransitionResult.silent(
                    target_epoch=continuation.snapshot.epoch,
                    target_revision=continuation.snapshot.revision,
                    routing_generation=self._routing_generation,
                )
            if detail:
                return self._extension_failure(continuation, detail)

            revision = continuation.snapshot.revision + 1
            snapshot, refusal = self._render_capture(
                continuation.snapshot.epoch,
                revision,
                capture,
                continuation.operation.started_at_monotonic,
            )
            if refusal is not None or snapshot is None:
                return self._extension_failure(
                    continuation,
                    "show_extension_renderer_failed",
                )
            with self._lock:
                if not self._continuation_is_current_locked(continuation):
                    return ShowTransitionResult.silent()
                self._snapshot = snapshot
                self._continuation = None
                routing_generation = self._routing_generation
            event = self._target_event(
                continuation.request,
                action="extended",
                snapshot=snapshot,
                reason=_target_reason(continuation.request.cause or "command"),
            )
            return ShowTransitionResult.silent(
                target_epoch=snapshot.epoch,
                target_revision=snapshot.revision,
                routing_generation=routing_generation,
                target_events=(event,),
            )
        finally:
            self._operation_lock.release()

    def _extension_validation_failure(
        self,
        continuation: _ShowCaptureContinuation,
        capture: ShowTargetCapture,
    ) -> str:
        """Check the immutable prefix and every capture-time invalidation signal."""

        base = continuation.snapshot
        if capture.capture_stage != "final":
            return "show_extension_capture_stage_invalid"
        if capture.foreground_window != base.foreground_window:
            return "show_extension_foreground_changed"
        if capture.environment_generation != base.capture_environment_generation:
            return "show_extension_environment_changed"
        if (
            capture.input_observation_status
            != base.capture_input_observation_status
            or capture.input_counts != base.capture_input_counts
            or "input_observation_changed_during_capture" in capture.diagnostics
        ):
            return "show_extension_input_changed"
        if capture.targets[: len(base.targets)] != base.targets:
            return "show_extension_target_prefix_mismatch"
        if len(capture.targets) == len(base.targets):
            return "show_extension_no_additional_targets"
        sampler = self._generation_sampler
        if sampler is not None:
            try:
                if sampler() != base.capture_environment_generation:
                    return "show_extension_live_environment_changed"
            except Exception:
                return "show_extension_environment_unavailable"
        source = self._input_source
        if source is not None:
            try:
                if (
                    not source.is_running()
                    or _normalized_input_counts(source.counts())
                    != base.capture_input_counts
                    or not source.is_running()
                ):
                    return "show_extension_live_input_changed"
            except Exception:
                return "show_extension_input_unavailable"
        return ""

    def _extension_failure(
        self,
        continuation: _ShowCaptureContinuation,
        detail: str,
    ) -> ShowTransitionResult:
        """Retain revision one while exposing a bounded asynchronous failure."""

        self._record_failure(detail)
        self._detach_continuation(continuation, cancel=False)
        snapshot = continuation.snapshot
        event = self._target_event(
            continuation.request,
            action="extension_failed",
            snapshot=snapshot,
            reason="failure",
            detail=detail,
        )
        return ShowTransitionResult.silent(
            target_epoch=snapshot.epoch,
            target_revision=snapshot.revision,
            routing_generation=self._routing_generation,
            target_events=(event,),
        )

    def _continuation_is_current_locked(
        self,
        continuation: _ShowCaptureContinuation,
    ) -> bool:
        snapshot = self._snapshot
        return (
            self._continuation is continuation
            and self._lifecycle == "active"
            and self._mode in {"sticky", "transient"}
            and snapshot is continuation.snapshot
            and snapshot.epoch == continuation.snapshot.epoch
            and snapshot.revision == 1
        )

    def _notify_capture_completion(self, continuation_id: str) -> None:
        """Let a capture thread enqueue only its opaque identity."""

        with self._lock:
            continuation = self._continuation
            notifier = self._continuation_notifier
            if (
                continuation is None
                or continuation.continuation_id != continuation_id
                or notifier is None
            ):
                return
        try:
            notifier(continuation_id)
        except Exception as error:
            self._record_failure(_failure_detail("show_extension_handoff", error))

    def _detach_continuation(
        self,
        continuation: _ShowCaptureContinuation,
        *,
        cancel: bool,
    ) -> None:
        with self._lock:
            if self._continuation is not continuation:
                return
            self._continuation = None
        if cancel:
            continuation.operation.cancel()

    def _cancel_continuation(self) -> None:
        with self._lock:
            continuation = self._continuation
            self._continuation = None
        if continuation is not None:
            continuation.operation.cancel()

    def _cancel_capture_work(self) -> None:
        """Cancel both an arming capture and an already-painted continuation."""

        with self._lock:
            operation = self._active_capture_operation
            continuation = self._continuation
            self._active_capture_operation = None
            self._continuation = None
        if operation is not None:
            operation.cancel()
        if continuation is not None and continuation.operation is not operation:
            continuation.operation.cancel()

    def _activation_failure(
        self,
        request: ShowTransitionRequest,
        refusal: ShowTransitionRefusalReason,
    ) -> ShowTransitionResult:
        self._cancel_capture_work()
        events: tuple[ShowTargetsChanged, ...] = ()
        try:
            acknowledgement = self._renderer.hide()
        except Exception as error:
            self._record_failure(_failure_detail("activation_compensation_hide", error))
        else:
            if acknowledgement.status not in {"unavailable", "hidden"}:
                events = (
                    self._empty_hidden_event(request, "failure"),
                )
        with self._lock:
            self._snapshot = None
            self._mode = "off"
            self._lifecycle = "off"
            self._set_route_locked("normal")
        return ShowTransitionResult.refused(refusal, target_events=events)

    def _refresh_failure(
        self,
        request: ShowTransitionRequest,
        events: tuple[ShowTargetsChanged, ...],
        detail: str,
        *,
        old_snapshot: ShowTargetSnapshot | None = None,
    ) -> ShowTransitionResult:
        self._cancel_capture_work()
        self._record_failure(detail or "show_refresh_failed")
        try:
            acknowledgement = self._renderer.hide()
        except Exception as error:
            self._record_failure(_failure_detail("refresh_compensation_hide", error))
        else:
            if not acknowledgement.accepted:
                self._record_failure(
                    acknowledgement.detail or "show_refresh_compensation_hide_failed"
                )
            elif not events and old_snapshot is not None:
                events = (
                    self._target_event(
                        request,
                        action="hidden",
                        snapshot=old_snapshot,
                        reason="refresh_failed",
                    ),
                )
        with self._lock:
            self._snapshot = None
            self._mode = "off"
            self._lifecycle = "off"
            self._set_route_locked("normal")
            self._mode_epoch += 1
            self._transitions += 1
            return ShowTransitionResult.changed(
                "off",
                "refresh_failed",
                mode_epoch=self._mode_epoch,
                routing_generation=self._routing_generation,
                target_events=events,
            )

    def _services_available(self) -> bool:
        try:
            available_value = self._enumerator.available
            enumerator_available = (
                bool(available_value()) if callable(available_value) else bool(available_value)
            )
        except Exception as error:
            self._record_failure(_failure_detail("enumerator_availability", error))
            return False
        if not enumerator_available:
            return False
        diagnostics = self.start().renderer
        return diagnostics.available and diagnostics.running

    def _target_event(
        self,
        request: ShowTransitionRequest,
        *,
        action: Literal[
            "shown",
            "hidden",
            "refreshed",
            "extended",
            "extension_failed",
        ],
        snapshot: ShowTargetSnapshot,
        reason: ShowTargetsChangeReason,
        detail: str = "",
    ) -> ShowTargetsChanged:
        return ShowTargetsChanged(
            transition_id=request.transition_id,
            utterance_id=request.utterance_id,
            action=action,
            target_epoch=snapshot.epoch,
            target_count=0 if action == "hidden" else len(snapshot.targets),
            foreground_window=snapshot.foreground_window,
            omitted_occluded=snapshot.omitted_occluded,
            truncated=snapshot.truncated,
            capture_ms=snapshot.capture_ms,
            reason=reason,
            paint_ms=snapshot.paint_ms,
            target_revision=snapshot.revision,
            capture_stage=snapshot.capture_stage,
            ready_ms=snapshot.ready_ms,
            detail=detail,
        )

    def _empty_hidden_event(
        self,
        request: ShowTransitionRequest,
        reason: ShowTargetsChangeReason,
    ) -> ShowTargetsChanged:
        return ShowTargetsChanged(
            transition_id=request.transition_id,
            utterance_id=request.utterance_id,
            action="hidden",
            target_epoch=None,
            target_count=0,
            foreground_window=None,
            omitted_occluded=0,
            truncated=False,
            capture_ms=0.0,
            reason=reason,
            paint_ms=0.0,
        )

    def _set_route_locked(self, route: RecognitionRoutingMode) -> None:
        if route != self._routing_mode:
            self._routing_mode = route
            self._routing_generation += 1

    def _record_failure(self, detail: str) -> None:
        with self._lock:
            self._failures += 1
            self._last_failure = " ".join(detail.split())[:512]


class UnavailableShowController:
    """M106 default: allow dismissal/off, but never claim activation services."""

    manages_recognition_routing = False

    def start(self) -> None:
        return

    def current_admission(self) -> ShowUtteranceAdmission:
        return ShowUtteranceAdmission("off", 0, None, "off")

    def request_transition(
        self,
        request: ShowTransitionRequest,
    ) -> ShowTransitionResult:
        decision = resolve_show_transition(
            request.current_mode,
            request.requested,
            lifecycle=request.lifecycle,
            cause=request.cause,
        )
        if decision.action == "refuse":
            assert decision.refusal_reason is not None
            return ShowTransitionResult.refused(decision.refusal_reason)
        if decision.action == "continue_cleanup":
            return ShowTransitionResult.silent()
        if decision.mode == "off":
            assert decision.reason is not None
            return ShowTransitionResult.changed("off", decision.reason)
        # Capture, recognition routing, and rendering arrive in later milestones.
        return ShowTransitionResult.refused("show_unavailable")

    def resolve_recognition(
        self,
        admission: ShowUtteranceAdmission,
        resolution: ShowUtteranceResolution,
    ) -> ShowUtteranceResolution:
        del admission
        return resolution

    def state_commit_failed(self) -> None:
        return

    def stop(self, deadline_monotonic: float) -> bool:
        del deadline_monotonic
        return True


def _route_for_mode(mode: ShowMode) -> RecognitionRoutingMode:
    if mode == "off":
        return "normal"
    if mode == "transient":
        return "show_transient"
    if mode == "sticky":
        return "show_sticky"
    raise ValueError(f"unsupported Show mode: {mode!r}")


def _target_reason(reason: ShowModeChangeReason) -> ShowTargetsChangeReason:
    if reason == "transient_unknown":
        return "unknown"
    if reason in {"no_targets", "capture_failed", "renderer_failed"}:
        return "failure"
    if reason in {
        "command",
        "navigation",
        "show_off",
        "click",
        "stale_target",
        "failure",
        "escape",
        "user_input",
        "focus_change",
        "input_monitor_failed",
        "refresh_failed",
        "recognition_unavailable",
        "microphone_off",
        "session_stop",
    }:
        return cast(ShowTargetsChangeReason, reason)
    return "failure"


def _failure_detail(operation: str, error: BaseException) -> str:
    return f"{operation}:{type(error).__name__}:{error}"


def _normalized_input_counts(counts: Mapping[str, int]) -> tuple[tuple[str, int], ...]:
    normalized: list[tuple[str, int]] = []
    for name, count in counts.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Show input count names must not be empty")
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError("Show input counts must be non-negative integers")
        normalized.append((name, count))
    return tuple(sorted(normalized))


def _wait_for_cancel(cancel: threading.Event, timeout: float) -> bool:
    return cancel.wait(timeout)


__all__ = [
    "ShowClickPreflight",
    "ShowClickPreflightStatus",
    "ShowClickPreparation",
    "ShowController",
    "ShowControllerDiagnostics",
    "ShowControllerService",
    "ShowLifecycleState",
    "ShowTargetSnapshot",
    "ShowTransitionAction",
    "ShowTransitionDisposition",
    "ShowTransitionPolicyDecision",
    "ShowTransitionRequest",
    "ShowTransitionResult",
    "ShowUtteranceAdmission",
    "UnavailableShowController",
    "resolve_show_transition",
]
