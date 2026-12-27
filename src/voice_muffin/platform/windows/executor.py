# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import replace
from functools import partial

from voice_muffin.commands.model import (
    ActionPlan,
    CaretTargetEdge,
    Chord,
    ExecutionStatus,
    ModifierName,
    OpActivateWindow,
    OpKeyTap,
    OpModifierDown,
    OpModifierUp,
    OpMouseClick,
    OpMouseClickAt,
    OpMouseMoveAt,
    OpMouseWheel,
    OpMoveCaretToText,
    OpRememberApplication,
    OpSelectText,
    OpSetGridMode,
    OpSetMicState,
    OpSetShowMode,
    OpSetWindowState,
    OpSleep,
    OpText,
    ResolvedTextTarget,
)
from voice_muffin.commands.plan_validation import (
    INVALID_SEMANTIC_PLAN,
    validate_action_plan,
)
from voice_muffin.context.model import CapabilityReport, ElementRef, WindowRef
from voice_muffin.core.config import ActionsConfig, ContextConfig, ShowConfig
from voice_muffin.platform.base import (
    BackendInfo,
    CaptureGroup,
    CaptureRequest,
    EffectEvidence,
    ExecutionInterrupted,
    ExecutionResult,
    InvalidationSource,
    ModifierStateEvidence,
    PlatformContextSnapshot,
    SemanticDisposition,
    SemanticEffectBoundary,
    UnsupportedOperationError,
    WindowRefComparison,
)
from voice_muffin.platform.effects import (
    EffectAuthority,
    PoisonRecord,
    _is_platform_affecting,
    _requires_active_window_preflight,
    platform_effect_count,
)
from voice_muffin.platform.show_targets import (
    GenerationSampler,
    InputObservationSource,
    ShowTargetEnumerator,
    create_show_target_enumerator,
)
from voice_muffin.platform.windows.activation import (
    ActivationApi,
    ActivationWait,
    WindowActivator,
    create_activation_api,
)
from voice_muffin.platform.windows.context_capture import (
    WindowCatalogProvider,
    WindowsContextCapture,
)
from voice_muffin.platform.windows.hooks import (
    HookDiagnostics,
    HookStartResult,
    WindowsInvalidationSource,
)
from voice_muffin.platform.windows.input_marker import generate_input_marker
from voice_muffin.platform.windows.keyboard import (
    INPUT_CLEANUP_RECOVERY_GUIDANCE,
    KeyboardController,
    KeyboardTextDelivery,
    MouseWheelTargeting,
    SendInputError,
    format_send_input_error,
)
from voice_muffin.platform.windows.semantic_keyboard import (
    KeyboardPreparation,
    KeyboardRecipeError,
    ReadOnlyRunOutcome,
    ReadOnlySemanticRunner,
    SemanticReadObservation,
    assess_keyboard_caret_observation,
    assess_keyboard_caret_preparation,
    assess_keyboard_observation,
    assess_keyboard_preparation,
    build_adjacent_space_selection_recipe,
    build_keyboard_caret_recipe,
    build_keyboard_selection_recipe,
)
from voice_muffin.platform.windows.semantic_runner import SemanticOpRunner
from voice_muffin.platform.windows.semantic_text import (
    SemanticCaretRequest,
    SemanticSelectionRequest,
    SemanticTextClient,
    create_windows_uia_clients,
)
from voice_muffin.platform.windows.uia import (
    UiaFactory,
    UnavailableUiaCapture,
)
from voice_muffin.platform.windows.window_catalog import parse_window_ref
from voice_muffin.platform.windows.window_state import WindowStateController
from voice_muffin.runtime.guarded_text import (
    BoundarySpaceAdjustmentOutcome,
    TextDeliveryResult,
    TextDeliveryStatus,
    TextDeliveryTermination,
    boundary_space_guard_failure,
    canonicalize_complete_text_effect,
    utf16_units,
)
from voice_muffin.transcription.model import BoundarySpaceAdjustment

_WINDOWS_GROUPS = frozenset({CaptureGroup.WINDOWS})
_SEMANTIC_FOCUS_GROUPS = frozenset(
    {
        CaptureGroup.WINDOWS,
        CaptureGroup.FOCUS,
    }
)
_M8B_GROUPS = frozenset(
    {
        CaptureGroup.WINDOWS,
        CaptureGroup.FOCUS,
        CaptureGroup.SELECTION,
        CaptureGroup.TEXT,
    }
)
HookSourceFactory = Callable[[int], HookStartResult]
SemanticForegroundReader = Callable[[], WindowRef | None]
SemanticWindowComparator = Callable[[WindowRef, WindowRef], WindowRefComparison]
SemanticContextReader = Callable[
    [float],
    SemanticReadObservation | PlatformContextSnapshot,
]
SemanticObservationWait = Callable[[threading.Event | None, float], bool]

_SEMANTIC_OBSERVATION_RECHECK_SECONDS = 0.04
_STRONG_OBSERVATION_MISMATCHES = frozenset(
    {
        "observation_environment_mismatch",
        "observation_focus_mismatch",
    }
)

_PROCESS_EFFECT_AUTHORITY = EffectAuthority()


class WindowsBackend:
    def __init__(
        self,
        keyboard: KeyboardController | None = None,
        *,
        context_config: ContextConfig,
        actions_config: ActionsConfig = ActionsConfig(),
        show_config: ShowConfig | None = None,
        window_catalog: WindowCatalogProvider | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        uia_factory: UiaFactory | None = None,
        hook_source_factory: HookSourceFactory | None = None,
        key_down_observer: Callable[[int], None] | None = None,
        effect_authority: EffectAuthority | None = None,
        activation_api: ActivationApi | None = None,
        activation_wait: ActivationWait | None = None,
        semantic_client: SemanticTextClient | None = None,
        semantic_runner: SemanticOpRunner | None = None,
        semantic_foreground_reader: SemanticForegroundReader | None = None,
        semantic_window_comparator: SemanticWindowComparator | None = None,
        semantic_context_reader: SemanticContextReader | None = None,
        semantic_focus_reader: SemanticContextReader | None = None,
        semantic_read_runner: ReadOnlySemanticRunner | None = None,
        semantic_observation_wait: SemanticObservationWait | None = None,
    ) -> None:
        if context_config.uia_call_timeout_ms > actions_config.semantic_timeout_ms:
            raise ValueError(
                "context.uia_call_timeout_ms must be less than or equal to "
                "actions.semantic_timeout_ms"
            )
        self._context_config = context_config
        self._actions_config = actions_config
        self._show_config = show_config or ShowConfig()
        self._monotonic = monotonic
        production_composition = (
            keyboard is None
            and uia_factory is None
            and semantic_client is None
            and hook_source_factory is None
            and activation_api is None
            and activation_wait is None
            and semantic_context_reader is None
            and semantic_focus_reader is None
            and semantic_read_runner is None
            and semantic_observation_wait is None
        )
        self._effect_authority = effect_authority or (
            _PROCESS_EFFECT_AUTHORITY if production_composition else EffectAuthority()
        )
        self._input_marker = generate_input_marker()
        if keyboard is None:
            self.keyboard = KeyboardController(
                marker=self._input_marker, key_down_observer=key_down_observer,
            )
        else:
            keyboard.bind_input_marker(self._input_marker)
            self.keyboard = keyboard
        self._hook_source_factory = hook_source_factory or (
            lambda marker: WindowsInvalidationSource.try_start(
                marker,
                monotonic=self._monotonic,
            )
        )
        self._hook_status = "not_started"
        self._hook_source: WindowsInvalidationSource | None = None
        selected_semantic_client = semantic_client
        if uia_factory is None:
            try:
                clients = create_windows_uia_clients(context_config, monotonic)
                uia = clients.capture
                if selected_semantic_client is None:
                    selected_semantic_client = clients.semantic_text
            except Exception as error:
                details = " ".join(str(error).split())[:384]
                uia = UnavailableUiaCapture(
                    f"uia_construction_failed: {type(error).__name__}: {details}"
                )
                selected_semantic_client = None
        else:
            try:
                uia = uia_factory(context_config, monotonic)
            except Exception as error:
                details = " ".join(str(error).split())[:384]
                uia = UnavailableUiaCapture(
                    f"uia_construction_failed: {type(error).__name__}: {details}"
                )
                selected_semantic_client = None
        direct_selection_available = selected_semantic_client is not None and callable(
            getattr(selected_semantic_client, "select", None)
        )
        direct_caret_available = selected_semantic_client is not None and callable(
            getattr(selected_semantic_client, "move_caret", None)
        )
        keyboard_semantic_available = bool(getattr(self.keyboard, "available", True))
        strategy = actions_config.semantic_text_strategy
        if strategy == "uia_only":
            selection_available = direct_selection_available
            caret_available = direct_caret_available
        elif strategy == "keyboard_only":
            selection_available = keyboard_semantic_available
            caret_available = keyboard_semantic_available
        else:
            selection_available = direct_selection_available or keyboard_semantic_available
            caret_available = direct_caret_available or keyboard_semantic_available
        range_replacement_available = (
            keyboard_semantic_available and strategy != "uia_only"
        )
        self._semantic_client = selected_semantic_client
        self._semantic_runner = semantic_runner or SemanticOpRunner(monotonic=monotonic)
        self._semantic_read_runner = semantic_read_runner or ReadOnlySemanticRunner(
            monotonic=monotonic
        )
        self._semantic_observation_wait = (
            semantic_observation_wait or _wait_for_semantic_observation
        )
        self._backend_info = BackendInfo(
            can_validate_active_window=True,
            effect_mode="live",
            can_report_held_modifiers=hasattr(
                self.keyboard,
                "held_modifiers",
            ),
            supports_invalidation_hooks=True,
            capabilities=CapabilityReport(
                can_list_windows=True,
                can_get_focused_element=uia.available,
                can_get_selection_text=uia.available,
                can_get_full_document_text=uia.available,
                can_get_surrounding_text=uia.available,
                can_activate_window=True,
                can_set_window_state=True,
                can_select_text_range=selection_available,
                can_move_caret_to_text=caret_available,
                can_replace_text_range=range_replacement_available,
                can_send_keys=True,
                can_insert_text=True,
                can_control_mouse=True,
                can_enumerate_show_targets=(
                    uia.available and self._show_config.enabled
                ),
            ),
        )
        self._supported_groups = _M8B_GROUPS if uia.available else _WINDOWS_GROUPS
        self._context_capture = WindowsContextCapture(
            uia,
            window_catalog,
            can_select_text_range=selection_available,
            can_move_caret_to_text=caret_available,
            can_replace_text_range=range_replacement_available,
            can_enumerate_show_targets=(
                uia.available and self._show_config.enabled
            ),
            monotonic=monotonic,
        )
        self._semantic_foreground_reader = (
            semantic_foreground_reader or self._context_capture.read_foreground_stamp
        )
        self._semantic_window_comparator = semantic_window_comparator or _compare_windows_refs
        self._semantic_context_reader = semantic_context_reader or partial(
            _capture_semantic_read,
            self._context_capture,
            self._semantic_window_comparator,
            _M8B_GROUPS,
        )
        self._semantic_focus_reader = semantic_focus_reader or partial(
            _capture_semantic_read,
            self._context_capture,
            self._semantic_window_comparator,
            _SEMANTIC_FOCUS_GROUPS,
        )
        selected_activation_api = activation_api or create_activation_api()
        self._window_activator = WindowActivator(
            selected_activation_api,
            self.compare_window_refs,
            lambda: self.keyboard.tap_chord(Chord(key="alt")),
            monotonic=self._monotonic,
            wait=activation_wait,
        )
        self._window_state_controller = WindowStateController(
            selected_activation_api,
            self.compare_window_refs,
            monotonic=self._monotonic,
            wait=activation_wait,
        )

    @property
    def context_config(self) -> ContextConfig:
        return self._context_config

    @property
    def actions_config(self) -> ActionsConfig:
        return self._actions_config

    @property
    def input_marker(self) -> int:
        return self._input_marker

    @property
    def poison_record(self) -> PoisonRecord | None:
        return self._effect_authority.poison_record

    def info(self) -> BackendInfo:
        return self._backend_info

    def supported_capture_groups(self) -> frozenset[CaptureGroup]:
        return self._supported_groups

    def capture_context(self, request: CaptureRequest) -> PlatformContextSnapshot:
        return self._context_capture.capture(request, self.compare_window_refs)

    def read_foreground_stamp(self) -> WindowRef | None:
        return self._context_capture.read_foreground_stamp()

    def read_foreground_process_id(self) -> int | None:
        return self._context_capture.read_foreground_process_id()

    def compare_window_refs(
        self,
        expected: WindowRef,
        current: WindowRef,
    ) -> WindowRefComparison:
        return _compare_windows_refs(expected, current)

    def start_invalidation_source(self) -> InvalidationSource | None:
        try:
            result = self._hook_source_factory(self._input_marker)
        except Exception as error:
            details = " ".join(str(error).split())[:160]
            self._hook_status = f"start_exception:{type(error).__name__}:{details}"
            self._hook_source = None
            return None
        self._hook_status = result.status
        self._hook_source = result.source
        return result.source

    def create_show_target_enumerator(
        self,
        show_config: ShowConfig,
        *,
        generation_sampler: GenerationSampler | None = None,
        input_source: InputObservationSource | None = None,
    ) -> ShowTargetEnumerator:
        return create_show_target_enumerator(
            show_config,
            self._context_config,
            generation_sampler=generation_sampler,
            input_source=input_source,
            monotonic=self._monotonic,
        )

    def read_modifier_state(self) -> ModifierStateEvidence:
        if self._effect_authority.poison_record is not None:
            return ModifierStateEvidence("poisoned")
        held = getattr(self.keyboard, "held_modifiers", None)
        if not isinstance(held, frozenset):
            return ModifierStateEvidence("unknown")
        return ModifierStateEvidence("known", held)

    def replace_selection_text(self, text: str) -> ExecutionResult:
        if not isinstance(text, str) or not text:
            raise ValueError("selection replacement text must be nonempty")
        return self._execute_selection_mutation(OpText(text), "replace")

    def delete_selection(self) -> ExecutionResult:
        return self._execute_selection_mutation(
            OpKeyTap(Chord(key="del")),
            "delete",
        )

    def _execute_selection_mutation(
        self,
        op: OpText | OpKeyTap,
        operation: str,
    ) -> ExecutionResult:
        result = self.execute(
            ActionPlan(
                plan_id=f"selection-mutation:{operation}",
                ops=(op,),
                source_utterance_id="selection-mutation",
                risk="medium" if operation == "delete" else "low",
            )
        )
        if result.status != "success":
            return result
        return ExecutionResult(
            result.status,
            result.details,
            executed_ops=result.executed_ops,
            total_ops=result.total_ops,
            effect_evidence=EffectEvidence.INPUT_DELIVERED,
            semantic_disposition=result.semantic_disposition,
            semantic_effect_boundary=result.semantic_effect_boundary,
        )

    def invalidation_diagnostics(self) -> HookDiagnostics:
        source = self._hook_source
        if source is None:
            return HookDiagnostics(
                status=self._hook_status,
                running=False,
                thread_alive=False,
                counts={},
            )
        diagnostics = source.diagnostics()
        return HookDiagnostics(
            status=self._hook_status,
            running=diagnostics.running,
            thread_alive=diagnostics.thread_alive,
            counts=diagnostics.counts,
        )

    def execute(self, plan: ActionPlan, cancel: threading.Event | None = None) -> ExecutionResult:
        effect_total = platform_effect_count(plan.ops)
        if plan.guarded_text_intent is not None:
            return ExecutionResult(
                "internal_error",
                "guarded_text_service_required",
                executed_ops=0,
                total_ops=effect_total,
            )
        if effect_total:
            if cancel is not None and cancel.is_set():
                return _interrupted_before_admission(len(plan.ops), effect_total)
            if not self._effect_authority.acquire(cancel):
                return _interrupted_before_admission(len(plan.ops), effect_total)
            try:
                if cancel is not None and cancel.is_set():
                    return _interrupted_before_admission(len(plan.ops), effect_total)
                poison = self._effect_authority.poison_record
                if poison is not None:
                    return ExecutionResult(
                        "error",
                        f"platform_execution_poisoned:{poison.cause}",
                        executed_ops=0,
                        total_ops=effect_total,
                    )
                return self._execute_admitted(plan, cancel, effect_total)
            finally:
                self._effect_authority.release()
        return self._execute_admitted(plan, cancel, effect_total)

    def execute_text(
        self,
        plan: ActionPlan,
        *,
        cancel: threading.Event | None,
        deadline_monotonic: float,
        chunk_utf16_units: int,
    ) -> TextDeliveryResult:
        """Execute one generic OpText with typed UTF-16 delivery progress."""

        if len(plan.ops) != 1 or not isinstance(plan.ops[0], OpText):
            raise ValueError("Windows text delivery requires exactly one OpText")
        text = plan.ops[0].text
        total_units = utf16_units(text)
        if cancel is not None and cancel.is_set():
            return _zero_text_delivery(
                total_units,
                status="cancelled",
                termination="cancelled",
                details="cancelled before text-effect admission",
            )
        if not self._effect_authority.acquire(
            cancel,
            deadline_monotonic=deadline_monotonic,
            monotonic=self._monotonic,
        ):
            timed_out = (
                cancel is None or not cancel.is_set()
            ) and self._monotonic() >= deadline_monotonic
            return _zero_text_delivery(
                total_units,
                status="timeout" if timed_out else "cancelled",
                termination="timeout" if timed_out else "cancelled",
                details=(
                    "text effect deadline reached while awaiting authority"
                    if timed_out
                    else "cancelled while awaiting text-effect authority"
                ),
            )
        try:
            if cancel is not None and cancel.is_set():
                return _zero_text_delivery(
                    total_units,
                    status="cancelled",
                    termination="cancelled",
                    details="cancelled before text-effect preflight",
                )
            poison = self._effect_authority.poison_record
            if poison is not None:
                return _zero_text_delivery(
                    total_units,
                    status="failed",
                    termination="internal_error",
                    details=f"platform_execution_poisoned:{poison.cause}",
                )
            modifiers = self.read_modifier_state()
            if modifiers.status != "known":
                return _zero_text_delivery(
                    total_units,
                    status="failed",
                    termination="internal_error",
                    details=(
                        "modifier_state_poisoned"
                        if modifiers.status == "poisoned"
                        else "modifier_state_unknown"
                    ),
                )
            if modifiers.held:
                return _zero_text_delivery(
                    total_units,
                    status="failed",
                    termination="internal_error",
                    details=_modifiers_not_neutral_details(modifiers.held),
                )
            validation_error = validate_action_plan(plan)
            if validation_error is not None:
                return _zero_text_delivery(
                    total_units,
                    status="failed",
                    termination="internal_error",
                    details=INVALID_SEMANTIC_PLAN,
                )
            expected = plan.preconditions.expected_active_window
            if expected is None:
                return _zero_text_delivery(
                    total_units,
                    status="failed",
                    termination="internal_error",
                    details="guarded text requires an active-window precondition",
                )
            preflight = self._preflight(expected, 0, 1)
            if preflight is not None:
                return TextDeliveryResult(
                    execution_mode="live",
                    status="failed",
                    termination="internal_error",
                    utf16_units_total=total_units,
                    utf16_units_confirmed=0,
                    submission_batches=0,
                    platform_result=preflight,
                    canonical_complete_effect=None,
                    diagnostic_effect_evidence=preflight.effect_evidence,
                )
            if self._monotonic() >= deadline_monotonic:
                return _zero_text_delivery(
                    total_units,
                    status="timeout",
                    termination="timeout",
                    details="text effect deadline reached before submission",
                )
            return self._deliver_text_admitted(
                text,
                cancel=cancel,
                deadline_monotonic=deadline_monotonic,
                chunk_utf16_units=chunk_utf16_units,
            )
        except UnsupportedOperationError as exc:
            return _zero_text_delivery(
                total_units,
                status="failed",
                termination="os_error",
                details=str(exc),
            )
        except Exception as exc:
            self._effect_authority.publish_poison(
                "backend_effect_boundary_breach",
                f"{type(exc).__name__}: {exc}",
            )
            result = ExecutionResult(
                "error",
                f"{type(exc).__name__}: {exc}",
                executed_ops=1,
                total_ops=1,
                effect_evidence=EffectEvidence.INDETERMINATE,
            )
            return TextDeliveryResult(
                execution_mode="live",
                status="indeterminate",
                termination="internal_error",
                utf16_units_total=total_units,
                utf16_units_confirmed=0,
                submission_batches=1,
                platform_result=result,
                canonical_complete_effect=None,
                diagnostic_effect_evidence=EffectEvidence.INDETERMINATE,
            )
        finally:
            self._effect_authority.release()

    def _deliver_text_admitted(
        self,
        text: str,
        *,
        cancel: threading.Event | None,
        deadline_monotonic: float,
        chunk_utf16_units: int,
    ) -> TextDeliveryResult:
        """Deliver text while the caller owns effect authority and preflight."""

        total_units = utf16_units(text)
        delivery_method = getattr(self.keyboard, "deliver_text", None)
        if callable(delivery_method):
            keyboard_delivery = delivery_method(
                text,
                cancel=cancel,
                deadline_monotonic=deadline_monotonic,
                chunk_utf16_units=chunk_utf16_units,
                monotonic=self._monotonic,
            )
            if not isinstance(keyboard_delivery, KeyboardTextDelivery):
                raise TypeError("keyboard deliver_text returned invalid progress")
        else:
            # Compatibility for injected legacy test keyboards. Production
            # KeyboardController always uses the progress-aware branch.
            self.keyboard.type_text(text)
            keyboard_delivery = KeyboardTextDelivery(
                "complete",
                "none",
                total_units,
                total_units,
                1,
                details="legacy injected keyboard completed one text call",
            )
        if not keyboard_delivery.cleanup_confirmed:
            self._effect_authority.publish_poison(
                "input_cleanup_uncertain",
                keyboard_delivery.details,
            )
        return _text_delivery_result(keyboard_delivery)

    def execute_text_range_replacement(
        self,
        plan: ActionPlan,
        adjustment: BoundarySpaceAdjustment,
        expected_focus: ElementRef | None,
        *,
        cancel: threading.Event | None,
        deadline_monotonic: float,
        chunk_utf16_units: int,
    ) -> TextDeliveryResult:
        """Guard, widen, and replace one caret/selection with no unsafe retry."""

        if len(plan.ops) != 1 or not isinstance(plan.ops[0], OpText):
            raise ValueError("Windows range replacement requires exactly one OpText")
        if not isinstance(adjustment, BoundarySpaceAdjustment) or not adjustment.requested:
            raise ValueError("Windows range replacement needs a planned adjustment")
        text = plan.ops[0].text
        total_units = utf16_units(text)
        planned_left, planned_right = adjustment.planned_counts
        expected_window = plan.preconditions.expected_active_window

        def fallback(reason: str) -> TextDeliveryResult:
            if cancel is not None and cancel.is_set():
                delivery = _zero_text_delivery(
                    total_units,
                    status="cancelled",
                    termination="cancelled",
                    details="cancelled before adjacent-space widening",
                )
            elif self._monotonic() >= deadline_monotonic:
                delivery = _zero_text_delivery(
                    total_units,
                    status="timeout",
                    termination="timeout",
                    details="text effect deadline reached before adjacent-space widening",
                )
            else:
                poison = self._effect_authority.poison_record
                try:
                    modifiers = self.read_modifier_state()
                except BaseException:
                    modifiers = ModifierStateEvidence("unknown")
                if poison is not None:
                    delivery = _zero_text_delivery(
                        total_units,
                        status="failed",
                        termination="internal_error",
                        details=f"platform_execution_poisoned:{poison.cause}",
                    )
                elif modifiers.status != "known" or modifiers.held:
                    delivery = _zero_text_delivery(
                        total_units,
                        status="failed",
                        termination="internal_error",
                        details=(
                            _modifiers_not_neutral_details(modifiers.held)
                            if modifiers.held
                            else "modifier_state_unknown"
                        ),
                    )
                elif expected_window is None:
                    delivery = _zero_text_delivery(
                        total_units,
                        status="failed",
                        termination="internal_error",
                        details="guarded text requires an active-window precondition",
                    )
                else:
                    fallback_preflight = self._preflight(expected_window, 0, 1)
                    if fallback_preflight is not None:
                        delivery = TextDeliveryResult(
                            execution_mode="live",
                            status="failed",
                            termination="internal_error",
                            utf16_units_total=total_units,
                            utf16_units_confirmed=0,
                            submission_batches=0,
                            platform_result=fallback_preflight,
                            canonical_complete_effect=None,
                            diagnostic_effect_evidence=(
                                fallback_preflight.effect_evidence
                            ),
                        )
                    else:
                        delivery = self._deliver_text_admitted(
                            text,
                            cancel=cancel,
                            deadline_monotonic=deadline_monotonic,
                            chunk_utf16_units=chunk_utf16_units,
                        )
            return _with_space_adjustment(
                delivery,
                BoundarySpaceAdjustmentOutcome(
                    "fallback",
                    planned_left,
                    planned_right,
                    0,
                    0,
                    reason,
                    "add_only",
                ),
            )

        if cancel is not None and cancel.is_set():
            return _with_space_adjustment(
                _zero_text_delivery(
                    total_units,
                    status="cancelled",
                    termination="cancelled",
                    details="cancelled before text-effect admission",
                ),
                BoundarySpaceAdjustmentOutcome(
                    "fallback",
                    planned_left,
                    planned_right,
                    0,
                    0,
                    "range_adjustment_cancelled_before_admission",
                    "add_only",
                ),
            )
        if not self._effect_authority.acquire(
            cancel,
            deadline_monotonic=deadline_monotonic,
            monotonic=self._monotonic,
        ):
            timed_out = (
                cancel is None or not cancel.is_set()
            ) and self._monotonic() >= deadline_monotonic
            return _with_space_adjustment(
                _zero_text_delivery(
                    total_units,
                    status="timeout" if timed_out else "cancelled",
                    termination="timeout" if timed_out else "cancelled",
                    details=(
                        "text effect deadline reached while awaiting authority"
                        if timed_out
                        else "cancelled while awaiting text-effect authority"
                    ),
                ),
                BoundarySpaceAdjustmentOutcome(
                    "fallback",
                    planned_left,
                    planned_right,
                    0,
                    0,
                    "range_adjustment_admission_unavailable",
                    "add_only",
                ),
            )
        try:
            if cancel is not None and cancel.is_set():
                return fallback("range_adjustment_cancelled_before_preflight")
            poison = self._effect_authority.poison_record
            if poison is not None:
                return _with_space_adjustment(
                    _zero_text_delivery(
                        total_units,
                        status="failed",
                        termination="internal_error",
                        details=f"platform_execution_poisoned:{poison.cause}",
                    ),
                    BoundarySpaceAdjustmentOutcome(
                        "fallback",
                        planned_left,
                        planned_right,
                        0,
                        0,
                        "range_adjustment_platform_poisoned",
                        "add_only",
                    ),
                )
            modifiers = self.read_modifier_state()
            if modifiers.status != "known" or modifiers.held:
                reason = (
                    "range_adjustment_modifiers_not_neutral"
                    if modifiers.held
                    else "range_adjustment_modifier_state_unavailable"
                )
                return _with_space_adjustment(
                    _zero_text_delivery(
                        total_units,
                        status="failed",
                        termination="internal_error",
                        details=reason,
                    ),
                    BoundarySpaceAdjustmentOutcome(
                        "fallback",
                        planned_left,
                        planned_right,
                        0,
                        0,
                        reason,
                        "add_only",
                    ),
                )
            if validate_action_plan(plan) is not None:
                return _with_space_adjustment(
                    _zero_text_delivery(
                        total_units,
                        status="failed",
                        termination="internal_error",
                        details=INVALID_SEMANTIC_PLAN,
                    ),
                    BoundarySpaceAdjustmentOutcome(
                        "fallback",
                        planned_left,
                        planned_right,
                        0,
                        0,
                        "range_adjustment_plan_invalid",
                        "add_only",
                    ),
                )
            expected = expected_window
            if expected is None:
                return _with_space_adjustment(
                    _zero_text_delivery(
                        total_units,
                        status="failed",
                        termination="internal_error",
                        details="guarded text requires an active-window precondition",
                    ),
                    BoundarySpaceAdjustmentOutcome(
                        "fallback",
                        planned_left,
                        planned_right,
                        0,
                        0,
                        "range_adjustment_window_identity_unavailable",
                        "add_only",
                    ),
                )
            preflight = self._preflight(expected, 0, 1)
            if preflight is not None:
                delivery = TextDeliveryResult(
                    execution_mode="live",
                    status="failed",
                    termination="internal_error",
                    utf16_units_total=total_units,
                    utf16_units_confirmed=0,
                    submission_batches=0,
                    platform_result=preflight,
                    canonical_complete_effect=None,
                    diagnostic_effect_evidence=preflight.effect_evidence,
                )
                return _with_space_adjustment(
                    delivery,
                    BoundarySpaceAdjustmentOutcome(
                        "fallback",
                        planned_left,
                        planned_right,
                        0,
                        0,
                        "range_adjustment_window_preflight_failed",
                        "add_only",
                    ),
                )
            try:
                recipe = build_adjacent_space_selection_recipe(
                    adjustment,
                    self._actions_config.semantic_keyboard_max_steps,
                )
            except KeyboardRecipeError as error:
                return fallback(error.code)

            # This full read is the final adjacency check before marked input.
            observed = self._run_semantic_read(deadline_monotonic, cancel)
            if observed.status != "completed" or observed.value is None:
                return fallback(
                    f"range_adjustment_context_{observed.status}"
                )
            snapshot = observed.value.snapshot
            window_failure = _space_adjustment_window_failure(
                snapshot,
                expected,
                self._semantic_window_comparator,
            )
            guard_failure = boundary_space_guard_failure(
                adjustment,
                snapshot,
                expected_focus,
            )
            if window_failure is not None or guard_failure is not None:
                return fallback(window_failure or guard_failure or "range_guard_failed")
            if cancel is not None and cancel.is_set():
                return fallback("range_adjustment_cancelled_before_widening")
            if self._monotonic() >= deadline_monotonic:
                return fallback("range_adjustment_deadline_before_widening")
            try:
                final_modifiers = self.read_modifier_state()
            except BaseException:
                return fallback("range_adjustment_modifier_recheck_failed")
            if final_modifiers.status != "known" or final_modifiers.held:
                return fallback("range_adjustment_modifiers_changed")
            if self._effect_authority.poison_record is not None:
                return fallback("range_adjustment_platform_poisoned")

            try:
                self.keyboard.send_marked_key_events(recipe.key_events())
            except SendInputError as error:
                if not error.cleanup_confirmed:
                    self._effect_authority.publish_poison(
                        "input_cleanup_uncertain",
                        format_send_input_error(error),
                    )
                if error.result.inserted == 0 and error.cleanup_confirmed:
                    return fallback("range_adjustment_keyboard_zero_effect")
                # Accepted navigation input may already have widened the live
                # selection, so an add-only retry could replace the wrong range.
                return _indeterminate_space_delivery(
                    text,
                    planned_left,
                    planned_right,
                    f"range_adjustment_keyboard_partial:{format_send_input_error(error)}",
                )
            except UnsupportedOperationError:
                return fallback("range_adjustment_keyboard_unavailable")
            except BaseException as error:
                detail = f"range_adjustment_dispatch_failed:{type(error).__name__}"
                self._effect_authority.publish_poison(
                    "backend_effect_boundary_breach",
                    detail,
                )
                return _indeterminate_space_delivery(
                    text,
                    planned_left,
                    planned_right,
                    detail,
                )

            post = self._run_semantic_read(deadline_monotonic, cancel)
            if post.status != "completed" or post.value is None:
                return _indeterminate_space_delivery(
                    text,
                    planned_left,
                    planned_right,
                    f"range_adjustment_postcheck_{post.status}",
                )
            post_failure = _expanded_space_selection_failure(
                adjustment,
                post.value.snapshot,
                expected_focus,
                expected,
                self._semantic_window_comparator,
            )
            if post_failure is not None:
                return _indeterminate_space_delivery(
                    text,
                    planned_left,
                    planned_right,
                    post_failure,
                )

            delivery = self._deliver_text_admitted(
                text,
                cancel=cancel,
                deadline_monotonic=deadline_monotonic,
                chunk_utf16_units=chunk_utf16_units,
            )
            if delivery.status != "complete":
                return _indeterminate_space_delivery(
                    text,
                    planned_left,
                    planned_right,
                    f"range_adjustment_text_delivery_{delivery.status}",
                    confirmed_units=delivery.utf16_units_confirmed,
                    submission_batches=delivery.submission_batches,
                    termination=delivery.termination,
                )
            return _with_space_adjustment(
                delivery,
                BoundarySpaceAdjustmentOutcome(
                    "applied",
                    planned_left,
                    planned_right,
                    planned_left,
                    planned_right,
                    "guarded_range_replacement_complete",
                    "keyboard",
                ),
            )
        except UnsupportedOperationError as error:
            return fallback(f"range_adjustment_unsupported:{error}")
        except Exception as error:
            self._effect_authority.publish_poison(
                "backend_effect_boundary_breach",
                f"{type(error).__name__}: {error}",
            )
            return _indeterminate_space_delivery(
                text,
                planned_left,
                planned_right,
                f"range_adjustment_backend_exception:{type(error).__name__}",
            )
        finally:
            self._effect_authority.release()

    def _execute_admitted(
        self,
        plan: ActionPlan,
        cancel: threading.Event | None,
        effect_total: int,
    ) -> ExecutionResult:
        validation_error = validate_action_plan(plan)
        if validation_error is not None:
            return ExecutionResult(
                "internal_error",
                INVALID_SEMANTIC_PLAN,
                executed_ops=0,
                total_ops=effect_total,
            )

        completed = 0
        executed_effects = 0
        plan_total = len(plan.ops)
        expected = plan.preconditions.expected_active_window
        preflight_complete = expected is None
        current_effect_op = False
        effect_evidence = EffectEvidence.NOT_APPLICABLE
        operation_details: list[str] = []

        try:
            for op in plan.ops:
                current_effect_op = False
                if cancel is not None and cancel.is_set():
                    return self._interrupted(
                        completed,
                        plan_total,
                        executed_effects,
                        effect_total,
                    )
                if not preflight_complete and _requires_active_window_preflight(op):
                    assert expected is not None
                    failure = self._preflight(
                        expected,
                        executed_effects,
                        effect_total,
                    )
                    if failure is not None:
                        return failure
                    preflight_complete = True
                if isinstance(op, OpKeyTap):
                    current_effect_op = True
                    self.keyboard.tap_chord(
                        op.chord, repeat=op.repeat, interval_ms=op.interval_ms, cancel=cancel
                    )
                elif isinstance(op, OpText):
                    current_effect_op = True
                    total_units = utf16_units(op.text)
                    delivery_method = getattr(
                        self.keyboard,
                        "deliver_text",
                        None,
                    )
                    if callable(delivery_method):
                        keyboard_delivery = delivery_method(
                            op.text,
                            cancel=cancel,
                            deadline_monotonic=(
                                self._monotonic()
                                + self._actions_config.text_effect_timeout_ms / 1000.0
                            ),
                            chunk_utf16_units=(self._actions_config.text_cancel_chunk_utf16_units),
                            monotonic=self._monotonic,
                        )
                        if not isinstance(
                            keyboard_delivery,
                            KeyboardTextDelivery,
                        ):
                            raise TypeError("keyboard deliver_text returned invalid progress")
                    else:
                        self.keyboard.type_text(op.text)
                        keyboard_delivery = KeyboardTextDelivery(
                            "complete",
                            "none",
                            total_units,
                            total_units,
                            1,
                            details=("legacy injected keyboard completed one text call"),
                        )
                    if not keyboard_delivery.cleanup_confirmed:
                        self._effect_authority.publish_poison(
                            "input_cleanup_uncertain",
                            keyboard_delivery.details,
                        )
                    text_delivery = _text_delivery_result(keyboard_delivery)
                    if text_delivery.status != "complete":
                        text_result = text_delivery.platform_result
                        return ExecutionResult(
                            text_result.status,
                            text_result.details,
                            executed_ops=(executed_effects + text_result.executed_ops),
                            total_ops=effect_total,
                            effect_evidence=(text_result.effect_evidence),
                        )
                    effect_evidence = EffectEvidence.INPUT_DELIVERED
                elif isinstance(op, OpMouseClick):
                    current_effect_op = True
                    if op.click_count == 1:
                        self.keyboard.click_mouse(op.button)
                    else:
                        self.keyboard.click_mouse(op.button, click_count=op.click_count)
                    effect_evidence = EffectEvidence.INPUT_DELIVERED
                elif isinstance(op, OpMouseWheel):
                    # Preflight can take time; honor cancellation before the first notch.
                    if cancel is not None and cancel.is_set():
                        return self._interrupted(
                            completed, plan_total, executed_effects, effect_total
                        )
                    current_effect_op = True
                    notch_interval_ms = self._actions_config.wheel_notch_interval_ms
                    if op.pointer_target == "active_window_center":
                        targeting = self.keyboard.wheel_mouse_at_foreground_center(
                            op.direction,
                            op.notches,
                            interval_ms=notch_interval_ms,
                            cancel=cancel,
                        )
                        if not isinstance(targeting, MouseWheelTargeting):
                            raise TypeError("centered wheel returned invalid targeting evidence")
                        if targeting.pointer_moved:
                            operation_details.append(
                                "pointer_target=active_window_center; pointer_move=moved; "
                                f"pointer_x={targeting.x}; pointer_y={targeting.y}; "
                                "fallback=not_used"
                            )
                        else:
                            operation_details.append(
                                "pointer_target=active_window_center; pointer_move=skipped; "
                                "fallback=wheel_in_place; "
                                f"fallback_reason={targeting.fallback_reason}"
                            )
                    else:
                        self.keyboard.wheel_mouse(
                            op.direction, op.notches, interval_ms=notch_interval_ms, cancel=cancel
                        )
                    # Input acceptance does not prove that the application scrolled.
                    effect_evidence = EffectEvidence.INPUT_DELIVERED
                elif isinstance(op, OpMouseClickAt):
                    current_effect_op = True
                    if op.click_count == 1 and not op.modifiers:
                        self.keyboard.click_mouse_at(op.x, op.y, op.button)
                    else:
                        self.keyboard.click_mouse_at(
                            op.x, op.y, op.button,
                            click_count=op.click_count, modifiers=op.modifiers,
                        )
                    effect_evidence = EffectEvidence.INPUT_DELIVERED
                elif isinstance(op, OpMouseMoveAt):
                    current_effect_op = True
                    self.keyboard.move_mouse_at(op.x, op.y)
                    effect_evidence = EffectEvidence.INPUT_DELIVERED
                elif isinstance(op, OpSleep):
                    if cancel is None:
                        time.sleep(op.ms / 1000)
                    elif cancel.wait(op.ms / 1000):
                        return self._interrupted(
                            completed,
                            plan_total,
                            executed_effects,
                            effect_total,
                        )
                elif isinstance(op, OpModifierDown):
                    current_effect_op = True
                    self.keyboard.modifier_down(op.mod)
                elif isinstance(op, OpModifierUp):
                    current_effect_op = True
                    self.keyboard.modifier_up(op.mod)
                elif isinstance(op, OpActivateWindow):
                    activation = self._window_activator.activate(
                        op.target,
                        timeout_ms=self._actions_config.activation_confirm_ms,
                        cancel=cancel,
                    )
                    if activation.poison_cause is not None:
                        self._effect_authority.publish_poison(
                            activation.poison_cause,
                            activation.details,
                        )
                    if activation.status != "success":
                        return ExecutionResult(
                            activation.status,
                            activation.details,
                            executed_ops=(executed_effects + int(activation.effect_started)),
                            total_ops=effect_total,
                        )
                    return ExecutionResult(
                        "success",
                        activation.details,
                        executed_ops=executed_effects + 1,
                        total_ops=effect_total,
                    )
                elif isinstance(op, OpSetWindowState):
                    assert expected is not None
                    state_change = self._window_state_controller.set_state(
                        expected,
                        op.state,
                        timeout_ms=self._actions_config.activation_confirm_ms,
                        cancel=cancel,
                    )
                    if state_change.poison_cause is not None:
                        self._effect_authority.publish_poison(
                            state_change.poison_cause,
                            state_change.details,
                        )
                    # Posted requests are not counted as effects until the state query confirms one.
                    executed = executed_effects + int(state_change.effect_confirmed)
                    return ExecutionResult(
                        state_change.status,
                        state_change.details,
                        executed_ops=executed,
                        total_ops=effect_total,
                    )
                elif isinstance(op, OpSelectText):
                    assert expected is not None
                    return self._execute_semantic_selection(
                        op,
                        expected,
                        cancel,
                    )
                elif isinstance(op, OpMoveCaretToText):
                    assert expected is not None
                    return self._execute_semantic_caret(
                        op,
                        expected,
                        cancel,
                    )
                elif isinstance(op, OpSetMicState):
                    return ExecutionResult(
                        "unsupported",
                        "OpSetMicState is an internal operation consumed by CommandSession",
                        executed_ops=executed_effects,
                        total_ops=effect_total,
                    )
                elif isinstance(op, OpSetShowMode | OpSetGridMode | OpRememberApplication):
                    return ExecutionResult(
                        "unsupported",
                        f"{type(op).__name__} is an internal operation consumed by CommandSession",
                        executed_ops=executed_effects,
                        total_ops=effect_total,
                    )
                else:
                    raise UnsupportedOperationError(f"Unsupported operation: {op!r}")
                if _is_platform_affecting(op):
                    executed_effects += 1
                completed += 1
                current_effect_op = False
        except ExecutionInterrupted:
            return self._interrupted(
                completed + int(current_effect_op),
                plan_total,
                executed_effects + int(current_effect_op),
                effect_total,
            )
        except SendInputError as exc:
            # A failed chord or hold step must not leave a modifier recorded as
            # held; that would refuse every later dictation as modifiers_not_neutral.
            cleanup_errors, cleanup_uncertain = self._release_held_modifiers()
            poison_state = "none"
            if not exc.cleanup_confirmed or cleanup_uncertain:
                self._effect_authority.publish_poison(
                    "input_cleanup_uncertain",
                    format_send_input_error(exc),
                )
                poison_state = "input_cleanup_uncertain"
            details = f"SendInputError: {exc}; {format_send_input_error(exc)}"
            if cleanup_errors:
                joined = "; ".join(cleanup_errors)
                details = f"{details}; modifier cleanup failed: {joined}"
            details = f"{details}; poison_state={poison_state}"
            if poison_state != "none":
                details = f"{details}; recovery={INPUT_CLEANUP_RECOVERY_GUIDANCE}"
            return ExecutionResult(
                "error",
                details,
                executed_ops=executed_effects + int(current_effect_op),
                total_ops=effect_total,
            )
        except UnsupportedOperationError as exc:
            return ExecutionResult(
                "unsupported",
                str(exc),
                executed_ops=executed_effects,
                total_ops=effect_total,
            )
        except Exception as exc:
            cleanup_errors, _ = self._release_held_modifiers()
            if current_effect_op:
                self._effect_authority.publish_poison(
                    "backend_effect_boundary_breach",
                    f"{type(exc).__name__}: {exc}",
                )
            details = f"{type(exc).__name__}: {exc}"
            if cleanup_errors:
                joined = "; ".join(cleanup_errors)
                details = f"{details}; modifier cleanup failed: {joined}"
            return ExecutionResult(
                "error",
                details,
                executed_ops=executed_effects,
                total_ops=effect_total,
            )

        details = f"executed {plan_total} ops"
        if operation_details:
            details = f"{details}; {'; '.join(operation_details)}"
        return ExecutionResult(
            "success",
            details,
            executed_ops=executed_effects,
            total_ops=effect_total,
            effect_evidence=effect_evidence,
        )

    def _execute_semantic_selection(
        self,
        op: OpSelectText,
        expected: WindowRef,
        cancel: threading.Event | None,
    ) -> ExecutionResult:
        strategy = self._actions_config.semantic_text_strategy
        deadline = self._monotonic() + self._actions_config.semantic_timeout_ms / 1000.0
        direct: ExecutionResult | None = None

        if op.target.source == "dictation_continuity":
            # Continuity has only bounded relative offsets; provider-owned
            # document ranges must never interpret them as absolute positions.
            return self._execute_keyboard_selection(
                op,
                expected,
                deadline,
                cancel,
                strategy,
                "continuity_forced_keyboard",
                "",
            )

        if strategy != "keyboard_only":
            direct = self._run_direct_selection(op, expected, deadline, cancel)
            if strategy == "uia_only":
                return self._finish_direct_selection(
                    direct,
                    op,
                    expected,
                    deadline,
                    cancel,
                    strategy,
                )
            if direct.status == "success" or direct.executed_ops != 0:
                return self._finish_direct_selection(
                    direct,
                    op,
                    expected,
                    deadline,
                    cancel,
                    strategy,
                )
            disposition = direct.semantic_disposition
            if (
                disposition is None
                or not disposition.keyboard_fallback_eligible
                or direct.semantic_effect_boundary is not SemanticEffectBoundary.PROVEN_PRE_EFFECT
            ):
                return _decorate_direct_result(direct, op, strategy, "uia")

        direct_disposition = (
            "skipped"
            if direct is None or direct.semantic_disposition is None
            else direct.semantic_disposition.value
        )
        return self._execute_keyboard_selection(
            op,
            expected,
            deadline,
            cancel,
            strategy,
            direct_disposition,
            "" if direct is None else direct.details,
        )

    def _run_direct_selection(
        self,
        op: OpSelectText,
        expected: WindowRef,
        deadline: float,
        cancel: threading.Event | None,
    ) -> ExecutionResult:
        semantic_client = self._semantic_client
        if semantic_client is None:
            return ExecutionResult(
                "unsupported",
                "semantic_selection_unavailable",
                executed_ops=0,
                total_ops=1,
                semantic_disposition=SemanticDisposition.DIRECT_UNAVAILABLE,
                semantic_effect_boundary=SemanticEffectBoundary.PROVEN_PRE_EFFECT,
            )
        remaining_ms = _remaining_milliseconds(deadline, self._monotonic())
        if remaining_ms <= 0:
            return _semantic_deadline_result()
        request = SemanticSelectionRequest(
            target=op.target,
            expected_active_window=expected,
            compare_window_refs=self._semantic_window_comparator,
            read_foreground_stamp=self._semantic_foreground_reader,
        )
        try:
            outcome = self._semantic_runner.run(
                partial(semantic_client.select, request),
                timeout_ms=remaining_ms,
                cancel=cancel,
            )
        except Exception as exc:
            details = " ".join(str(exc).split())[:384]
            return ExecutionResult(
                "error",
                f"semantic_runner_failed:{type(exc).__name__}:{details}",
                executed_ops=0,
                total_ops=1,
            )
        if outcome.poison_cause is not None:
            self._effect_authority.publish_poison(
                outcome.poison_cause,
                outcome.poison_details,
            )
        return outcome.result

    def _finish_direct_selection(
        self,
        direct: ExecutionResult,
        op: OpSelectText,
        expected: WindowRef,
        deadline: float,
        cancel: threading.Event | None,
        strategy: str,
    ) -> ExecutionResult:
        if (
            direct.status != "success"
            or direct.executed_ops != 1
            or direct.effect_evidence
            not in {EffectEvidence.PROVIDER_ACKNOWLEDGED, EffectEvidence.VERIFIED}
        ):
            return _decorate_direct_result(direct, op, strategy, "uia")
        if direct.effect_evidence is EffectEvidence.VERIFIED:
            return _decorate_direct_result(direct, op, strategy, "uia")

        observed = self._run_semantic_read(deadline, cancel)
        if observed.status != "completed" or observed.value is None:
            return _decorate_direct_result(
                direct,
                op,
                strategy,
                "uia",
                observation=observed.status,
            )
        assessment = assess_keyboard_observation(
            op.target,
            expected,
            observed.value,
            self._semantic_window_comparator,
        )
        if assessment.kind == "verified":
            return ExecutionResult(
                "success",
                _semantic_details(
                    direct.details,
                    *_text_target_diagnostics("select_text_range", op.target),
                    *_direct_semantic_execution_diagnostics(direct),
                    f"configured_strategy={strategy}",
                    "chosen_strategy=uia",
                    "observation=verified",
                    f"effect_evidence={EffectEvidence.VERIFIED.value}",
                ),
                executed_ops=1,
                total_ops=1,
                effect_evidence=EffectEvidence.VERIFIED,
                semantic_disposition=SemanticDisposition.SELECTED,
                semantic_effect_boundary=SemanticEffectBoundary.INVOKED,
            )
        if assessment.kind == "mismatch":
            return ExecutionResult(
                "error",
                _semantic_details(
                    "semantic_postcheck_mismatch",
                    direct.details,
                    *_text_target_diagnostics("select_text_range", op.target),
                    *_direct_semantic_execution_diagnostics(direct),
                    f"configured_strategy={strategy}",
                    "chosen_strategy=uia",
                    f"observation={assessment.detail}",
                    f"effect_evidence={EffectEvidence.INDETERMINATE.value}",
                ),
                executed_ops=1,
                total_ops=1,
                effect_evidence=EffectEvidence.INDETERMINATE,
                semantic_disposition=SemanticDisposition.EFFECT_INVOKED,
                semantic_effect_boundary=SemanticEffectBoundary.INVOKED,
            )
        return _decorate_direct_result(
            direct,
            op,
            strategy,
            "uia",
            observation=assessment.detail,
        )

    def _execute_keyboard_selection(
        self,
        op: OpSelectText,
        expected: WindowRef,
        deadline: float,
        cancel: threading.Event | None,
        strategy: str,
        direct_disposition: str,
        direct_detail: str,
    ) -> ExecutionResult:
        if cancel is not None and cancel.is_set():
            return _keyboard_zero_result(
                "interrupted",
                "semantic_selection_cancelled",
                op,
                strategy,
                direct_disposition,
            )
        if self._monotonic() >= deadline:
            return _keyboard_zero_result(
                "error",
                "semantic_deadline_expired:keyboard_preparation",
                op,
                strategy,
                direct_disposition,
            )

        read_outcome = self._run_semantic_read(deadline, cancel)
        if read_outcome.status == "cancelled":
            return _keyboard_zero_result(
                "interrupted",
                "semantic_selection_cancelled",
                op,
                strategy,
                direct_disposition,
            )
        if read_outcome.status == "deadline":
            return _keyboard_zero_result(
                "error",
                "semantic_deadline_expired:keyboard_preparation",
                op,
                strategy,
                direct_disposition,
            )
        if read_outcome.status == "completed" and read_outcome.value is not None:
            preparation = assess_keyboard_preparation(
                op.target,
                expected,
                read_outcome.value,
                self._semantic_window_comparator,
            )
        else:
            preparation = KeyboardPreparation(
                "endpoint",
                op.target,
                "endpoint",
                detail=read_outcome.details or "keyboard_preparation_unavailable",
            )

        if preparation.kind == "blocked":
            return _keyboard_zero_result(
                preparation.status,
                preparation.detail,
                OpSelectText(preparation.target),
                strategy,
                direct_disposition,
                target_basis=preparation.target_basis,
                fresh_preparation_disposition=preparation.detail,
            )
        if preparation.kind == "already_satisfied":
            return ExecutionResult(
                "success",
                _semantic_details(
                    preparation.detail,
                    *_text_target_diagnostics(
                        "select_text_range",
                        preparation.target,
                    ),
                    f"configured_strategy={strategy}",
                    "chosen_strategy=keyboard",
                    f"direct_disposition={direct_disposition}",
                    "target_basis=live",
                    "movement_taps=0",
                    f"movement_cap={self._actions_config.semantic_keyboard_max_steps}",
                    "requested_records=0",
                    "inserted_records=0",
                    "cleanup_required=false",
                    "cleanup_attempted=false",
                    "cleanup_confirmed=true",
                    f"fresh_preparation_disposition={preparation.detail}",
                    "input_emission_attempted=false",
                    f"effect_evidence={EffectEvidence.VERIFIED.value}",
                ),
                executed_ops=0,
                total_ops=1,
                effect_evidence=EffectEvidence.VERIFIED,
            )

        try:
            recipe = build_keyboard_selection_recipe(
                preparation.target,
                self._actions_config.semantic_keyboard_max_steps,
                provider_positions=preparation.provider_positions,
            )
        except KeyboardRecipeError as error:
            return _keyboard_zero_result(
                error.status,
                error.code,
                OpSelectText(preparation.target),
                strategy,
                direct_disposition,
                target_basis=preparation.target_basis,
                movement_cap=self._actions_config.semantic_keyboard_max_steps,
                movement_taps=error.movement_taps,
                movement_basis=(
                    None if error.movement_basis is None else error.movement_basis.value
                ),
                recipe_direction=(None if error.direction is None else error.direction.value),
                fresh_preparation_disposition=preparation.detail,
            )

        final_failure = self._keyboard_final_guard(
            preparation.target,
            expected,
            deadline,
            cancel,
        )
        if final_failure is not None:
            return _append_keyboard_diagnostics(
                final_failure,
                OpSelectText(preparation.target),
                strategy,
                direct_disposition,
                preparation.target_basis,
                recipe.direction.value,
                recipe.movement_basis.value,
                recipe.movement_taps,
                self._actions_config.semantic_keyboard_max_steps,
                recipe.requested_records,
                preparation.detail,
            )

        events = recipe.key_events()
        (
            continuity_failure,
            continuity_counts,
            continuity_monitor,
        ) = self._continuity_emission_failure(preparation.target)
        if continuity_failure is not None:
            return _keyboard_zero_result(
                "precondition_failed",
                continuity_failure,
                OpSelectText(preparation.target),
                strategy,
                direct_disposition,
                target_basis=preparation.target_basis,
                movement_cap=self._actions_config.semantic_keyboard_max_steps,
                movement_taps=recipe.movement_taps,
                movement_basis=recipe.movement_basis.value,
                recipe_direction=recipe.direction.value,
                requested_records=recipe.requested_records,
                extra_fields=(
                    "continuity_lease_failure_stage=backend",
                    f"current_counts={continuity_counts}",
                    f"monitor_status={continuity_monitor}",
                ),
                fresh_preparation_disposition=preparation.detail,
            )
        try:
            input_result = self.keyboard.send_marked_key_events(events)
        except SendInputError as error:
            inserted = error.result.inserted
            poison_state = "none"
            if not error.cleanup_confirmed:
                self._effect_authority.publish_poison(
                    "input_cleanup_uncertain",
                    format_send_input_error(error),
                )
                poison_state = "input_cleanup_uncertain"
            code = (
                "keyboard_selection_input_failed"
                if inserted == 0
                else "keyboard_selection_indeterminate"
            )
            evidence = (
                EffectEvidence.NOT_APPLICABLE if inserted == 0 else EffectEvidence.INDETERMINATE
            )
            return ExecutionResult(
                "error",
                _semantic_details(
                    code,
                    *_text_target_diagnostics(
                        "select_text_range",
                        preparation.target,
                    ),
                    f"configured_strategy={strategy}",
                    "chosen_strategy=keyboard",
                    f"direct_disposition={direct_disposition}",
                    f"target_basis={preparation.target_basis}",
                    f"recipe_direction={recipe.direction.value}",
                    f"movement_basis={recipe.movement_basis.value}",
                    f"movement_taps={recipe.movement_taps}",
                    f"movement_cap={self._actions_config.semantic_keyboard_max_steps}",
                    format_send_input_error(error),
                    f"shift_cleanup_required={str(_prefix_holds_shift(events, inserted)).lower()}",
                    f"poison_state={poison_state}",
                    (
                        f"recovery={INPUT_CLEANUP_RECOVERY_GUIDANCE}"
                        if poison_state != "none"
                        else ""
                    ),
                    f"fresh_preparation_disposition={preparation.detail}",
                    "input_emission_attempted=true",
                    f"effect_evidence={evidence.value}",
                ),
                executed_ops=int(inserted > 0),
                total_ops=1,
                effect_evidence=evidence,
            )
        except UnsupportedOperationError as error:
            return _keyboard_zero_result(
                "unsupported",
                f"semantic_keyboard_unavailable:{error}",
                OpSelectText(preparation.target),
                strategy,
                direct_disposition,
                target_basis=preparation.target_basis,
                movement_cap=self._actions_config.semantic_keyboard_max_steps,
                movement_taps=recipe.movement_taps,
                movement_basis=recipe.movement_basis.value,
                recipe_direction=recipe.direction.value,
                requested_records=recipe.requested_records,
                fresh_preparation_disposition=preparation.detail,
            )
        except BaseException as error:
            detail = f"semantic_keyboard_dispatch_failed:{type(error).__name__}"
            self._effect_authority.publish_poison(
                "backend_effect_boundary_breach",
                detail,
            )
            return ExecutionResult(
                "error",
                _semantic_details(
                    detail,
                    *_text_target_diagnostics(
                        "select_text_range",
                        preparation.target,
                    ),
                    f"configured_strategy={strategy}",
                    "chosen_strategy=keyboard",
                    f"direct_disposition={direct_disposition}",
                    f"target_basis={preparation.target_basis}",
                    f"recipe_direction={recipe.direction.value}",
                    f"movement_basis={recipe.movement_basis.value}",
                    f"movement_taps={recipe.movement_taps}",
                    f"movement_cap={self._actions_config.semantic_keyboard_max_steps}",
                    f"requested_records={recipe.requested_records}",
                    "inserted_records=unknown",
                    "cleanup_required=unknown",
                    "cleanup_attempted=unknown",
                    "cleanup_confirmed=unknown",
                    "poison_state=backend_effect_boundary_breach",
                    f"recovery={INPUT_CLEANUP_RECOVERY_GUIDANCE}",
                    f"fresh_preparation_disposition={preparation.detail}",
                    "input_emission_attempted=true",
                    f"effect_evidence={EffectEvidence.INDETERMINATE.value}",
                ),
                executed_ops=1,
                total_ops=1,
                effect_evidence=EffectEvidence.INDETERMINATE,
            )

        base_details = _semantic_details(
            "semantic_keyboard_input_delivered",
            *_text_target_diagnostics(
                "select_text_range",
                preparation.target,
            ),
            f"configured_strategy={strategy}",
            "chosen_strategy=keyboard",
            f"direct_disposition={direct_disposition}",
            f"direct_detail={direct_detail or '-'}",
            f"target_basis={preparation.target_basis}",
            f"recipe_direction={recipe.direction.value}",
            f"movement_basis={recipe.movement_basis.value}",
            f"movement_taps={recipe.movement_taps}",
            f"movement_cap={self._actions_config.semantic_keyboard_max_steps}",
            f"requested_records={input_result.requested}",
            f"inserted_records={input_result.inserted}",
            "cleanup_required=false",
            "cleanup_attempted=false",
            "cleanup_confirmed=true",
            f"fresh_preparation_disposition={preparation.detail}",
            "input_emission_attempted=true",
        )
        return self._finish_keyboard_observation(
            preparation.target,
            expected,
            deadline,
            cancel,
            base_details,
        )

    def _continuity_emission_failure(
        self,
        target: ResolvedTextTarget,
    ) -> tuple[str | None, str, str]:
        lease = target.continuity_lease
        if lease is None:
            return None, "not_applicable", "not_applicable"
        source = self._hook_source
        if source is None:
            return (
                "continuity_monitor_unavailable",
                "unavailable",
                "missing",
            )
        try:
            if not source.is_running():
                return (
                    "continuity_monitor_unavailable",
                    "unavailable",
                    "stopped_before_count_read",
                )
            raw_counts = source.counts()
            required = ("foreground", "keyboard", "mouse_button")
            if not isinstance(raw_counts, dict) or any(
                name not in raw_counts
                or not isinstance(raw_counts[name], int)
                or isinstance(raw_counts[name], bool)
                or raw_counts[name] < 0
                for name in required
            ):
                return (
                    "continuity_monitor_counts_malformed",
                    "unavailable",
                    "malformed_counts",
                )
            current = (
                raw_counts["foreground"],
                raw_counts["keyboard"],
                raw_counts["mouse_button"],
            )
            if not source.is_running():
                return (
                    "continuity_monitor_unavailable",
                    _continuity_count_tuple_summary(current),
                    "stopped_after_count_read",
                )
        except BaseException as error:
            return (
                "continuity_monitor_unavailable",
                "unavailable",
                f"exception:{type(error).__name__}",
            )

        expected = lease.expected_counts
        current_summary = _continuity_count_tuple_summary(current)
        if current[0] != expected[0]:
            return (
                "continuity_foreground_counter_changed",
                current_summary,
                "running",
            )
        if current[1] != expected[1]:
            return (
                "continuity_keyboard_counter_changed",
                current_summary,
                "running",
            )
        if current[2] != expected[2]:
            return (
                "continuity_mouse_button_counter_changed",
                current_summary,
                "running",
            )
        return None, current_summary, "running"

    def _execute_semantic_caret(
        self,
        op: OpMoveCaretToText,
        expected: WindowRef,
        cancel: threading.Event | None,
    ) -> ExecutionResult:
        strategy = self._actions_config.semantic_text_strategy
        deadline = self._monotonic() + self._actions_config.semantic_timeout_ms / 1000.0
        direct: ExecutionResult | None = None
        prepared_op = op

        if strategy != "keyboard_only":
            preparation = self._prepare_caret_target(
                op,
                expected,
                deadline,
                cancel,
                strategy,
                "not_attempted",
                "uia",
            )
            if isinstance(preparation, ExecutionResult):
                return preparation
            if preparation.kind == "blocked":
                return _caret_zero_result(
                    preparation.status,
                    preparation.detail,
                    OpMoveCaretToText(preparation.target, op.edge),
                    strategy,
                    "not_attempted",
                    "uia",
                    target_basis=preparation.target_basis,
                )
            if preparation.kind == "already_satisfied":
                return _caret_noop_result(
                    OpMoveCaretToText(preparation.target, op.edge),
                    strategy,
                    "uia",
                )
            direct = self._run_direct_caret(
                op,
                expected,
                deadline,
                cancel,
            )
            if strategy == "uia_only":
                return self._finish_direct_caret(
                    direct,
                    prepared_op,
                    expected,
                    deadline,
                    cancel,
                    strategy,
                )
            if direct.status == "success" or direct.executed_ops != 0:
                return self._finish_direct_caret(
                    direct,
                    prepared_op,
                    expected,
                    deadline,
                    cancel,
                    strategy,
                )
            disposition = direct.semantic_disposition
            if (
                disposition is None
                or not disposition.keyboard_fallback_eligible
                or direct.semantic_effect_boundary is not SemanticEffectBoundary.PROVEN_PRE_EFFECT
            ):
                return _decorate_caret_direct_result(
                    direct,
                    prepared_op,
                    strategy,
                )

        direct_disposition = (
            "skipped"
            if direct is None or direct.semantic_disposition is None
            else direct.semantic_disposition.value
        )
        return self._execute_keyboard_caret(
            prepared_op,
            expected,
            deadline,
            cancel,
            strategy,
            direct_disposition,
            "" if direct is None else direct.details,
        )

    def _prepare_caret_target(
        self,
        op: OpMoveCaretToText,
        expected: WindowRef,
        deadline: float,
        cancel: threading.Event | None,
        strategy: str,
        direct_disposition: str,
        chosen_strategy: str,
    ) -> KeyboardPreparation | ExecutionResult:
        if cancel is not None and cancel.is_set():
            return _caret_zero_result(
                "interrupted",
                "semantic_caret_cancelled",
                op,
                strategy,
                direct_disposition,
                chosen_strategy,
            )
        if self._monotonic() >= deadline:
            return _caret_zero_result(
                "error",
                "semantic_deadline_expired:caret_preparation",
                op,
                strategy,
                direct_disposition,
                chosen_strategy,
            )
        read_outcome = self._run_semantic_read(deadline, cancel)
        if read_outcome.status == "cancelled":
            return _caret_zero_result(
                "interrupted",
                "semantic_caret_cancelled",
                op,
                strategy,
                direct_disposition,
                chosen_strategy,
            )
        if read_outcome.status == "deadline":
            return _caret_zero_result(
                "error",
                "semantic_deadline_expired:caret_preparation",
                op,
                strategy,
                direct_disposition,
                chosen_strategy,
            )
        if read_outcome.status == "completed" and read_outcome.value is not None:
            return assess_keyboard_caret_preparation(
                op.target,
                op.edge,
                expected,
                read_outcome.value,
                self._semantic_window_comparator,
            )
        return KeyboardPreparation(
            "endpoint",
            op.target,
            "endpoint",
            detail=read_outcome.details or "keyboard_caret_preparation_unavailable",
        )

    def _run_direct_caret(
        self,
        op: OpMoveCaretToText,
        expected: WindowRef,
        deadline: float,
        cancel: threading.Event | None,
    ) -> ExecutionResult:
        semantic_client = self._semantic_client
        move_caret = (
            None if semantic_client is None else getattr(semantic_client, "move_caret", None)
        )
        if not callable(move_caret):
            return ExecutionResult(
                "unsupported",
                "semantic_caret_unavailable",
                executed_ops=0,
                total_ops=1,
                semantic_disposition=SemanticDisposition.DIRECT_UNAVAILABLE,
                semantic_effect_boundary=SemanticEffectBoundary.PROVEN_PRE_EFFECT,
            )
        remaining_ms = _remaining_milliseconds(deadline, self._monotonic())
        if remaining_ms <= 0:
            return _semantic_deadline_result("caret_direct")
        request = SemanticCaretRequest(
            target=op.target,
            edge=op.edge,
            expected_active_window=expected,
            compare_window_refs=self._semantic_window_comparator,
            read_foreground_stamp=self._semantic_foreground_reader,
        )
        try:
            outcome = self._semantic_runner.run(
                partial(move_caret, request),
                timeout_ms=remaining_ms,
                cancel=cancel,
            )
        except Exception as exc:
            details = " ".join(str(exc).split())[:384]
            return ExecutionResult(
                "error",
                f"semantic_runner_failed:{type(exc).__name__}:{details}",
                executed_ops=0,
                total_ops=1,
            )
        if outcome.poison_cause is not None:
            self._effect_authority.publish_poison(
                outcome.poison_cause,
                outcome.poison_details,
            )
        return outcome.result

    def _finish_direct_caret(
        self,
        direct: ExecutionResult,
        op: OpMoveCaretToText,
        expected: WindowRef,
        deadline: float,
        cancel: threading.Event | None,
        strategy: str,
    ) -> ExecutionResult:
        if (
            direct.status != "success"
            or direct.executed_ops != 1
            or direct.effect_evidence
            not in {EffectEvidence.PROVIDER_ACKNOWLEDGED, EffectEvidence.VERIFIED}
        ):
            return _decorate_caret_direct_result(direct, op, strategy)
        if direct.effect_evidence is EffectEvidence.VERIFIED:
            return _decorate_caret_direct_result(direct, op, strategy)

        observed = self._run_semantic_read(deadline, cancel)
        if observed.status != "completed" or observed.value is None:
            return _decorate_caret_direct_result(
                direct,
                op,
                strategy,
                observation=observed.status,
            )
        assessment = assess_keyboard_caret_observation(
            op.target,
            op.edge,
            expected,
            observed.value,
            self._semantic_window_comparator,
        )
        if assessment.kind == "verified":
            return ExecutionResult(
                "success",
                _semantic_details(
                    direct.details,
                    *_caret_diagnostics(op),
                    *_direct_semantic_execution_diagnostics(direct),
                    f"configured_strategy={strategy}",
                    "chosen_strategy=uia",
                    "observation=verified",
                    f"effect_evidence={EffectEvidence.VERIFIED.value}",
                ),
                executed_ops=1,
                total_ops=1,
                effect_evidence=EffectEvidence.VERIFIED,
                semantic_disposition=SemanticDisposition.SELECTED,
                semantic_effect_boundary=SemanticEffectBoundary.INVOKED,
            )
        if assessment.kind == "mismatch":
            return ExecutionResult(
                "error",
                _semantic_details(
                    "semantic_postcheck_mismatch",
                    direct.details,
                    *_caret_diagnostics(op),
                    *_direct_semantic_execution_diagnostics(direct),
                    f"configured_strategy={strategy}",
                    "chosen_strategy=uia",
                    f"observation={assessment.detail}",
                    f"effect_evidence={EffectEvidence.INDETERMINATE.value}",
                ),
                executed_ops=1,
                total_ops=1,
                effect_evidence=EffectEvidence.INDETERMINATE,
                semantic_disposition=SemanticDisposition.EFFECT_INVOKED,
                semantic_effect_boundary=SemanticEffectBoundary.INVOKED,
            )
        return _decorate_caret_direct_result(
            direct,
            op,
            strategy,
            observation=assessment.detail,
        )

    def _execute_keyboard_caret(
        self,
        op: OpMoveCaretToText,
        expected: WindowRef,
        deadline: float,
        cancel: threading.Event | None,
        strategy: str,
        direct_disposition: str,
        direct_detail: str,
    ) -> ExecutionResult:
        preparation = self._prepare_caret_target(
            op,
            expected,
            deadline,
            cancel,
            strategy,
            direct_disposition,
            "keyboard",
        )
        if isinstance(preparation, ExecutionResult):
            return preparation
        if preparation.kind == "blocked":
            return _caret_zero_result(
                preparation.status,
                preparation.detail,
                OpMoveCaretToText(preparation.target, op.edge),
                strategy,
                direct_disposition,
                "keyboard",
                target_basis=preparation.target_basis,
            )
        if preparation.kind == "already_satisfied":
            return _caret_noop_result(
                OpMoveCaretToText(preparation.target, op.edge),
                strategy,
                "keyboard",
                direct_disposition,
            )

        prepared_op = OpMoveCaretToText(preparation.target, op.edge)
        try:
            recipe = build_keyboard_caret_recipe(
                preparation.target,
                op.edge,
                self._actions_config.semantic_keyboard_max_steps,
                provider_positions=preparation.provider_positions,
            )
        except KeyboardRecipeError as error:
            return _caret_zero_result(
                error.status,
                error.code,
                prepared_op,
                strategy,
                direct_disposition,
                "keyboard",
                target_basis=preparation.target_basis,
                movement_cap=self._actions_config.semantic_keyboard_max_steps,
                movement_taps=error.movement_taps,
                movement_basis=(
                    None if error.movement_basis is None else error.movement_basis.value
                ),
                recipe_direction=(None if error.direction is None else error.direction.value),
            )
        if recipe.movement_taps == 0:
            return _caret_zero_result(
                "precondition_failed",
                "keyboard_caret_noop_unverified",
                prepared_op,
                strategy,
                direct_disposition,
                "keyboard",
                target_basis=preparation.target_basis,
                movement_cap=self._actions_config.semantic_keyboard_max_steps,
                movement_taps=0,
                movement_basis=recipe.movement_basis.value,
                recipe_direction=recipe.direction.value,
            )

        final_failure = self._keyboard_final_guard(
            preparation.target,
            expected,
            deadline,
            cancel,
            cancel_detail="semantic_caret_cancelled",
        )
        if final_failure is not None:
            return _append_caret_keyboard_diagnostics(
                final_failure,
                prepared_op,
                strategy,
                direct_disposition,
                preparation.target_basis,
                recipe.direction.value,
                recipe.movement_basis.value,
                recipe.movement_taps,
                self._actions_config.semantic_keyboard_max_steps,
                recipe.requested_records,
            )

        events = recipe.key_events()
        try:
            input_result = self.keyboard.send_marked_key_events(events)
        except SendInputError as error:
            inserted = error.result.inserted
            poison_state = "none"
            if not error.cleanup_confirmed:
                self._effect_authority.publish_poison(
                    "input_cleanup_uncertain",
                    format_send_input_error(error),
                )
                poison_state = "input_cleanup_uncertain"
            code = (
                "keyboard_caret_input_failed" if inserted == 0 else "keyboard_caret_indeterminate"
            )
            evidence = (
                EffectEvidence.NOT_APPLICABLE if inserted == 0 else EffectEvidence.INDETERMINATE
            )
            return ExecutionResult(
                "error",
                _semantic_details(
                    code,
                    *_caret_diagnostics(prepared_op),
                    f"configured_strategy={strategy}",
                    "chosen_strategy=keyboard",
                    f"direct_disposition={direct_disposition}",
                    f"target_basis={preparation.target_basis}",
                    f"recipe_direction={recipe.direction.value}",
                    f"movement_basis={recipe.movement_basis.value}",
                    f"movement_taps={recipe.movement_taps}",
                    f"movement_cap={self._actions_config.semantic_keyboard_max_steps}",
                    format_send_input_error(error),
                    f"poison_state={poison_state}",
                    (
                        f"recovery={INPUT_CLEANUP_RECOVERY_GUIDANCE}"
                        if poison_state != "none"
                        else ""
                    ),
                    f"effect_evidence={evidence.value}",
                ),
                executed_ops=int(inserted > 0),
                total_ops=1,
                effect_evidence=evidence,
            )
        except UnsupportedOperationError as error:
            return _caret_zero_result(
                "unsupported",
                f"semantic_keyboard_unavailable:{error}",
                prepared_op,
                strategy,
                direct_disposition,
                "keyboard",
                target_basis=preparation.target_basis,
                movement_cap=self._actions_config.semantic_keyboard_max_steps,
                movement_taps=recipe.movement_taps,
                movement_basis=recipe.movement_basis.value,
                recipe_direction=recipe.direction.value,
                requested_records=recipe.requested_records,
            )
        except BaseException as error:
            detail = f"semantic_keyboard_caret_dispatch_failed:{type(error).__name__}"
            self._effect_authority.publish_poison(
                "backend_effect_boundary_breach",
                detail,
            )
            return ExecutionResult(
                "error",
                _semantic_details(
                    detail,
                    *_caret_diagnostics(prepared_op),
                    f"configured_strategy={strategy}",
                    "chosen_strategy=keyboard",
                    f"direct_disposition={direct_disposition}",
                    f"target_basis={preparation.target_basis}",
                    f"recipe_direction={recipe.direction.value}",
                    f"movement_basis={recipe.movement_basis.value}",
                    f"movement_taps={recipe.movement_taps}",
                    f"movement_cap={self._actions_config.semantic_keyboard_max_steps}",
                    f"requested_records={recipe.requested_records}",
                    "inserted_records=unknown",
                    "cleanup_required=unknown",
                    "cleanup_attempted=unknown",
                    "cleanup_confirmed=unknown",
                    "poison_state=backend_effect_boundary_breach",
                    f"recovery={INPUT_CLEANUP_RECOVERY_GUIDANCE}",
                    f"effect_evidence={EffectEvidence.INDETERMINATE.value}",
                ),
                executed_ops=1,
                total_ops=1,
                effect_evidence=EffectEvidence.INDETERMINATE,
            )

        base_details = _semantic_details(
            "semantic_keyboard_caret_input_delivered",
            *_caret_diagnostics(prepared_op),
            f"configured_strategy={strategy}",
            "chosen_strategy=keyboard",
            f"direct_disposition={direct_disposition}",
            f"direct_detail={direct_detail or '-'}",
            f"target_basis={preparation.target_basis}",
            f"recipe_direction={recipe.direction.value}",
            f"movement_basis={recipe.movement_basis.value}",
            f"movement_taps={recipe.movement_taps}",
            f"movement_cap={self._actions_config.semantic_keyboard_max_steps}",
            f"requested_records={input_result.requested}",
            f"inserted_records={input_result.inserted}",
            "cleanup_required=false",
            "cleanup_attempted=false",
            "cleanup_confirmed=true",
        )
        return self._finish_keyboard_caret_observation(
            preparation.target,
            op.edge,
            expected,
            deadline,
            cancel,
            base_details,
        )

    def _finish_keyboard_caret_observation(
        self,
        target: ResolvedTextTarget,
        edge: CaretTargetEdge,
        expected: WindowRef,
        deadline: float,
        cancel: threading.Event | None,
        base_details: str,
    ) -> ExecutionResult:
        observed = self._run_semantic_read(deadline, cancel)
        if observed.status != "completed" or observed.value is None:
            return _keyboard_observation_success(
                base_details,
                EffectEvidence.INPUT_DELIVERED,
                observed.status,
                attempts=1,
            )
        assessment = assess_keyboard_caret_observation(
            target,
            edge,
            expected,
            observed.value,
            self._semantic_window_comparator,
        )
        if assessment.kind == "verified":
            return _keyboard_observation_success(
                base_details,
                EffectEvidence.VERIFIED,
                "verified",
                attempts=1,
            )
        if assessment.kind != "mismatch":
            return _keyboard_observation_success(
                base_details,
                EffectEvidence.INPUT_DELIVERED,
                assessment.detail,
                attempts=1,
            )
        if assessment.detail in _STRONG_OBSERVATION_MISMATCHES:
            return _keyboard_observation_error(
                base_details,
                assessment.detail,
                attempts=1,
            )

        first_detail = assessment.detail
        if cancel is not None and cancel.is_set():
            return _keyboard_observation_inconclusive(
                base_details,
                first_detail,
                "cancelled",
                attempts=1,
            )
        remaining = deadline - self._monotonic()
        if remaining <= 0:
            return _keyboard_observation_inconclusive(
                base_details,
                first_detail,
                "deadline",
                attempts=1,
            )
        wait_seconds = min(_SEMANTIC_OBSERVATION_RECHECK_SECONDS, remaining)
        try:
            cancelled = self._semantic_observation_wait(cancel, wait_seconds)
        except BaseException as error:
            return _keyboard_observation_inconclusive(
                base_details,
                first_detail,
                f"wait_failed:{type(error).__name__}",
                attempts=1,
                recheck_ms=round(wait_seconds * 1000),
            )
        if cancelled or (cancel is not None and cancel.is_set()):
            return _keyboard_observation_inconclusive(
                base_details,
                first_detail,
                "cancelled",
                attempts=1,
                recheck_ms=round(wait_seconds * 1000),
            )
        if self._monotonic() >= deadline:
            return _keyboard_observation_inconclusive(
                base_details,
                first_detail,
                "deadline",
                attempts=1,
                recheck_ms=round(wait_seconds * 1000),
            )

        reobserved = self._run_semantic_read(deadline, cancel)
        if reobserved.status != "completed" or reobserved.value is None:
            return _keyboard_observation_inconclusive(
                base_details,
                first_detail,
                reobserved.status,
                attempts=2,
                recheck_ms=round(wait_seconds * 1000),
            )
        reassessment = assess_keyboard_caret_observation(
            target,
            edge,
            expected,
            reobserved.value,
            self._semantic_window_comparator,
        )
        if reassessment.kind == "verified":
            return _keyboard_observation_success(
                base_details,
                EffectEvidence.VERIFIED,
                "verified_after_recheck",
                attempts=2,
                recheck_ms=round(wait_seconds * 1000),
            )
        if reassessment.kind == "mismatch":
            return _keyboard_observation_error(
                base_details,
                reassessment.detail,
                attempts=2,
                recheck_ms=round(wait_seconds * 1000),
            )
        return _keyboard_observation_inconclusive(
            base_details,
            first_detail,
            reassessment.detail,
            attempts=2,
            recheck_ms=round(wait_seconds * 1000),
        )

    def _run_semantic_read(
        self,
        deadline: float,
        cancel: threading.Event | None,
        *,
        reader: SemanticContextReader | None = None,
    ) -> ReadOnlyRunOutcome[SemanticReadObservation]:
        outcome = self._semantic_read_runner.run_until(
            reader or self._semantic_context_reader,
            deadline_monotonic=deadline,
            cancel=cancel,
        )
        if outcome.status != "completed" or outcome.value is None:
            return ReadOnlyRunOutcome(outcome.status, details=outcome.details)
        if isinstance(outcome.value, PlatformContextSnapshot):
            return ReadOnlyRunOutcome(
                "completed",
                SemanticReadObservation(outcome.value),
                outcome.details,
            )
        if not isinstance(outcome.value, SemanticReadObservation):
            return ReadOnlyRunOutcome("failed", details="read_only_invalid_result")
        return ReadOnlyRunOutcome("completed", outcome.value, outcome.details)

    def _keyboard_final_guard(
        self,
        target: ResolvedTextTarget,
        expected: WindowRef,
        deadline: float,
        cancel: threading.Event | None,
        *,
        cancel_detail: str = "semantic_selection_cancelled",
    ) -> ExecutionResult | None:
        if cancel is not None and cancel.is_set():
            return ExecutionResult("interrupted", cancel_detail, total_ops=1)
        if self._monotonic() >= deadline:
            return _semantic_deadline_result("keyboard_dispatch")
        poison = self._effect_authority.poison_record
        if poison is not None:
            return ExecutionResult(
                "error",
                f"platform_execution_poisoned:{poison.cause}",
                total_ops=1,
            )
        try:
            current = self._semantic_foreground_reader()
        except BaseException:
            current = None
        if current is None:
            return ExecutionResult(
                "precondition_failed",
                "final_foreground_unavailable",
                total_ops=1,
            )
        try:
            comparison = self._semantic_window_comparator(expected, current)
        except BaseException:
            comparison = None
        if comparison is None or not comparison.matches:
            return ExecutionResult(
                "precondition_failed",
                "final_foreground_mismatch",
                total_ops=1,
            )

        focus_outcome = self._run_semantic_read(
            deadline,
            cancel,
            reader=self._semantic_focus_reader,
        )
        if focus_outcome.status == "cancelled":
            return ExecutionResult(
                "interrupted",
                cancel_detail,
                total_ops=1,
            )
        if focus_outcome.status == "deadline":
            return _semantic_deadline_result("keyboard_focus_guard")
        if focus_outcome.status != "completed" or focus_outcome.value is None:
            return ExecutionResult(
                "precondition_failed",
                "final_focus_owner_unavailable",
                total_ops=1,
            )

        snapshot = focus_outcome.value.snapshot
        active = snapshot.windows.active_window
        if active is None or not snapshot.foreground_consistent:
            return ExecutionResult(
                "precondition_failed",
                "final_focus_owner_unavailable",
                total_ops=1,
            )
        try:
            focus_window_comparison = self._semantic_window_comparator(expected, active)
        except BaseException:
            focus_window_comparison = None
        if focus_window_comparison is None or not focus_window_comparison.matches:
            return ExecutionResult(
                "precondition_failed",
                "final_focus_owner_mismatch",
                total_ops=1,
            )
        if snapshot.quality.permission_denied_fields:
            return ExecutionResult(
                "permission_denied",
                "final_focus_permission_denied",
                total_ops=1,
            )
        focus = snapshot.focus
        if focus is None or _quality_marks_unavailable(snapshot, "focus.owner_window"):
            return ExecutionResult(
                "precondition_failed",
                "final_focus_owner_unavailable",
                total_ops=1,
            )
        # Observe-only: password state is recorded but never refuses keyboard
        # dispatch (see AGENTS.md core design decision).
        if (
            target.focus_ref is not None
            and focus.element_ref is not None
            and target.focus_ref != focus.element_ref
        ):
            return ExecutionResult(
                "precondition_failed",
                "final_focus_ref_mismatch",
                total_ops=1,
            )
        if cancel is not None and cancel.is_set():
            return ExecutionResult(
                "interrupted",
                cancel_detail,
                total_ops=1,
            )
        if self._monotonic() >= deadline:
            return _semantic_deadline_result("keyboard_dispatch")
        poison = self._effect_authority.poison_record
        if poison is not None:
            return ExecutionResult(
                "error",
                f"platform_execution_poisoned:{poison.cause}",
                total_ops=1,
            )
        return None

    def _finish_keyboard_observation(
        self,
        target: ResolvedTextTarget,
        expected: WindowRef,
        deadline: float,
        cancel: threading.Event | None,
        base_details: str,
    ) -> ExecutionResult:
        observed = self._run_semantic_read(deadline, cancel)
        if observed.status != "completed" or observed.value is None:
            return _keyboard_observation_success(
                base_details,
                EffectEvidence.INPUT_DELIVERED,
                observed.status,
                attempts=1,
            )
        assessment = assess_keyboard_observation(
            target,
            expected,
            observed.value,
            self._semantic_window_comparator,
        )
        if assessment.kind == "verified":
            return _keyboard_observation_success(
                base_details,
                EffectEvidence.VERIFIED,
                "verified",
                attempts=1,
            )
        if assessment.kind != "mismatch":
            return _keyboard_observation_success(
                base_details,
                EffectEvidence.INPUT_DELIVERED,
                assessment.detail,
                attempts=1,
            )
        if assessment.detail in _STRONG_OBSERVATION_MISMATCHES:
            return _keyboard_observation_error(
                base_details,
                assessment.detail,
                attempts=1,
            )

        first_detail = assessment.detail
        if cancel is not None and cancel.is_set():
            return _keyboard_observation_inconclusive(
                base_details,
                first_detail,
                "cancelled",
                attempts=1,
            )
        remaining = deadline - self._monotonic()
        if remaining <= 0:
            return _keyboard_observation_inconclusive(
                base_details,
                first_detail,
                "deadline",
                attempts=1,
            )
        wait_seconds = min(_SEMANTIC_OBSERVATION_RECHECK_SECONDS, remaining)
        try:
            cancelled = self._semantic_observation_wait(cancel, wait_seconds)
        except BaseException as error:
            return _keyboard_observation_inconclusive(
                base_details,
                first_detail,
                f"wait_failed:{type(error).__name__}",
                attempts=1,
                recheck_ms=round(wait_seconds * 1000),
            )
        if cancelled or (cancel is not None and cancel.is_set()):
            return _keyboard_observation_inconclusive(
                base_details,
                first_detail,
                "cancelled",
                attempts=1,
                recheck_ms=round(wait_seconds * 1000),
            )
        if self._monotonic() >= deadline:
            return _keyboard_observation_inconclusive(
                base_details,
                first_detail,
                "deadline",
                attempts=1,
                recheck_ms=round(wait_seconds * 1000),
            )

        reobserved = self._run_semantic_read(deadline, cancel)
        if reobserved.status != "completed" or reobserved.value is None:
            return _keyboard_observation_inconclusive(
                base_details,
                first_detail,
                reobserved.status,
                attempts=2,
                recheck_ms=round(wait_seconds * 1000),
            )
        reassessment = assess_keyboard_observation(
            target,
            expected,
            reobserved.value,
            self._semantic_window_comparator,
        )
        if reassessment.kind == "verified":
            return _keyboard_observation_success(
                base_details,
                EffectEvidence.VERIFIED,
                "verified_after_recheck",
                attempts=2,
                recheck_ms=round(wait_seconds * 1000),
            )
        if (
            reassessment.kind == "mismatch"
            and reassessment.detail in _STRONG_OBSERVATION_MISMATCHES
        ):
            return _keyboard_observation_error(
                base_details,
                reassessment.detail,
                attempts=2,
                recheck_ms=round(wait_seconds * 1000),
            )
        return _keyboard_observation_inconclusive(
            base_details,
            first_detail,
            reassessment.detail,
            attempts=2,
            recheck_ms=round(wait_seconds * 1000),
        )

    def _preflight(
        self,
        expected: WindowRef,
        executed_effects: int,
        effect_total: int,
    ) -> ExecutionResult | None:
        current = self.read_foreground_stamp()
        if current is None:
            return ExecutionResult(
                "precondition_failed",
                "active window is unavailable (strength=none; compared=none)",
                executed_ops=executed_effects,
                total_ops=effect_total,
            )
        comparison = self.compare_window_refs(expected, current)
        if comparison.matches:
            return None
        components = ",".join(comparison.compared_components) or "none"
        return ExecutionResult(
            "precondition_failed",
            (
                "active window mismatch "
                f"(strength={comparison.strength}; compared={components}): "
                f"{comparison.details}"
            ),
            executed_ops=executed_effects,
            total_ops=effect_total,
        )

    def _release_held_modifiers(self) -> tuple[list[str], bool]:
        """Release every modifier the keyboard still records as held."""

        cleanup_errors: list[str] = []
        cleanup_uncertain = False
        for mod in tuple(self.keyboard.held_modifiers):
            try:
                self.keyboard.modifier_up(mod)
            except SendInputError as exc:
                cleanup_errors.append(f"{mod}: {format_send_input_error(exc)}")
                cleanup_uncertain = cleanup_uncertain or not exc.cleanup_confirmed
            except Exception as exc:
                cleanup_errors.append(f"{mod}: {type(exc).__name__}: {exc}")
                cleanup_uncertain = True
        return cleanup_errors, cleanup_uncertain

    def _interrupted(
        self,
        completed: int,
        plan_total: int,
        executed_effects: int,
        effect_total: int,
    ) -> ExecutionResult:
        cleanup_errors, cleanup_uncertain = self._release_held_modifiers()
        details = f"interrupted after {completed} of {plan_total} ops"
        if cleanup_errors:
            details = f"{details}; modifier cleanup failed: {'; '.join(cleanup_errors)}"
        if cleanup_uncertain:
            self._effect_authority.publish_poison(
                "input_cleanup_uncertain",
                details,
            )
            details = (
                f"{details}; poison_state=input_cleanup_uncertain; "
                f"recovery={INPUT_CLEANUP_RECOVERY_GUIDANCE}"
            )
        elif cleanup_errors:
            details = f"{details}; poison_state=none"
        return ExecutionResult(
            "interrupted",
            details,
            executed_ops=executed_effects,
            total_ops=effect_total,
        )


def _decorate_direct_result(
    result: ExecutionResult,
    op: OpSelectText,
    strategy: str,
    chosen_strategy: str,
    *,
    observation: str | None = None,
) -> ExecutionResult:
    disposition = (
        "untyped" if result.semantic_disposition is None else result.semantic_disposition.value
    )
    boundary = (
        "untyped"
        if result.semantic_effect_boundary is None
        else result.semantic_effect_boundary.value
    )
    return ExecutionResult(
        result.status,
        _semantic_details(
            result.details,
            *_text_target_diagnostics("select_text_range", op.target),
            *_direct_semantic_execution_diagnostics(result),
            f"configured_strategy={strategy}",
            f"chosen_strategy={chosen_strategy}",
            f"direct_disposition={disposition}",
            f"direct_effect_boundary={boundary}",
            f"observation={observation or 'not_attempted'}",
            f"effect_evidence={result.effect_evidence.value}",
        ),
        executed_ops=result.executed_ops,
        total_ops=1,
        effect_evidence=result.effect_evidence,
        semantic_disposition=result.semantic_disposition,
        semantic_effect_boundary=result.semantic_effect_boundary,
    )


def _decorate_caret_direct_result(
    result: ExecutionResult,
    op: OpMoveCaretToText,
    strategy: str,
    *,
    observation: str | None = None,
) -> ExecutionResult:
    disposition = (
        "untyped" if result.semantic_disposition is None else result.semantic_disposition.value
    )
    boundary = (
        "untyped"
        if result.semantic_effect_boundary is None
        else result.semantic_effect_boundary.value
    )
    return ExecutionResult(
        result.status,
        _semantic_details(
            result.details,
            *_caret_diagnostics(op),
            *_direct_semantic_execution_diagnostics(result),
            f"configured_strategy={strategy}",
            "chosen_strategy=uia",
            f"direct_disposition={disposition}",
            f"direct_effect_boundary={boundary}",
            f"observation={observation or 'not_attempted'}",
            f"effect_evidence={result.effect_evidence.value}",
        ),
        executed_ops=result.executed_ops,
        total_ops=1,
        effect_evidence=result.effect_evidence,
        semantic_disposition=result.semantic_disposition,
        semantic_effect_boundary=result.semantic_effect_boundary,
    )


def _caret_noop_result(
    op: OpMoveCaretToText,
    strategy: str,
    chosen_strategy: str,
    direct_disposition: str = "not_attempted",
) -> ExecutionResult:
    return ExecutionResult(
        "success",
        _semantic_details(
            "semantic_caret_already_satisfied",
            *_caret_diagnostics(op),
            f"configured_strategy={strategy}",
            f"chosen_strategy={chosen_strategy}",
            f"direct_disposition={direct_disposition}",
            "target_basis=live",
            "movement_basis=not_applicable",
            "movement_taps=0",
            "movement_cap=not_applicable",
            "requested_records=0",
            "inserted_records=0",
            "cleanup_required=false",
            "cleanup_attempted=false",
            "cleanup_confirmed=true",
            f"effect_evidence={EffectEvidence.VERIFIED.value}",
        ),
        executed_ops=0,
        total_ops=1,
        effect_evidence=EffectEvidence.VERIFIED,
    )


def _caret_zero_result(
    status: ExecutionStatus,
    code: str,
    op: OpMoveCaretToText,
    strategy: str,
    direct_disposition: str,
    chosen_strategy: str,
    *,
    target_basis: str = "endpoint",
    movement_cap: int | None = None,
    movement_taps: int | None = None,
    movement_basis: str | None = None,
    recipe_direction: str | None = None,
    requested_records: int = 0,
) -> ExecutionResult:
    fields = [
        code,
        *_caret_diagnostics(op),
        f"configured_strategy={strategy}",
        f"chosen_strategy={chosen_strategy}",
        f"direct_disposition={direct_disposition}",
        f"target_basis={target_basis}",
    ]
    fields.append(
        "movement_cap=not_evaluated" if movement_cap is None else f"movement_cap={movement_cap}"
    )
    fields.append(
        "movement_taps=not_evaluated" if movement_taps is None else f"movement_taps={movement_taps}"
    )
    fields.append(
        "movement_basis=not_evaluated"
        if movement_basis is None
        else f"movement_basis={movement_basis}"
    )
    if recipe_direction is not None:
        fields.append(f"recipe_direction={recipe_direction}")
    fields.extend(
        (
            f"requested_records={requested_records}",
            "inserted_records=0",
            "cleanup_required=false",
            "cleanup_attempted=false",
            "cleanup_confirmed=true",
            f"effect_evidence={EffectEvidence.NOT_APPLICABLE.value}",
        )
    )
    return ExecutionResult(
        status,
        _semantic_details(*fields),
        executed_ops=0,
        total_ops=1,
        effect_evidence=EffectEvidence.NOT_APPLICABLE,
    )


def _append_caret_keyboard_diagnostics(
    result: ExecutionResult,
    op: OpMoveCaretToText,
    strategy: str,
    direct_disposition: str,
    target_basis: str,
    recipe_direction: str,
    movement_basis: str,
    movement_taps: int,
    movement_cap: int,
    requested_records: int,
) -> ExecutionResult:
    return ExecutionResult(
        result.status,
        _semantic_details(
            result.details,
            *_caret_diagnostics(op),
            f"configured_strategy={strategy}",
            "chosen_strategy=keyboard",
            f"direct_disposition={direct_disposition}",
            f"target_basis={target_basis}",
            f"recipe_direction={recipe_direction}",
            f"movement_basis={movement_basis}",
            f"movement_taps={movement_taps}",
            f"movement_cap={movement_cap}",
            f"requested_records={requested_records}",
            "inserted_records=0",
            "cleanup_required=false",
            "cleanup_attempted=false",
            "cleanup_confirmed=true",
            f"effect_evidence={result.effect_evidence.value}",
        ),
        executed_ops=result.executed_ops,
        total_ops=1,
        effect_evidence=result.effect_evidence,
        semantic_disposition=result.semantic_disposition,
        semantic_effect_boundary=result.semantic_effect_boundary,
    )


def _caret_diagnostics(op: OpMoveCaretToText) -> tuple[str, ...]:
    return (
        *_text_target_diagnostics("move_caret_to_text", op.target),
        f"requested_edge={op.edge}",
    )


def _text_target_diagnostics(
    operation: str,
    target: ResolvedTextTarget,
) -> tuple[str, ...]:
    source_length = max(target.source_text_length, target.end_offset)
    signature = target.signature
    lease = target.continuity_lease
    return (
        f"operation={operation}",
        f"target_source={target.source}:{target.source_segment}",
        f"target_evidence={target.evidence}",
        (
            "captured_continuity_decision=continuity"
            if target.source == "dictation_continuity"
            else "captured_continuity_decision=captured"
        ),
        f"overlap_status={target.overlap_status}",
        f"target_text={_bounded_semantic_value(target.text)!r}",
        f"target_range=[{target.start_offset},{target.end_offset})",
        f"occurrence={target.occurrence_index}/{target.total_occurrences}",
        f"anchor_collapsed={str(target.anchor_collapsed).lower()}",
        f"anchor_edge={target.anchor_edge}",
        f"anchor_direction={target.direction}",
        f"anchor_distance={target.boundary_distance}",
        f"context_before_chars={len(target.context_before)}",
        f"context_after_chars={len(target.context_after)}",
        (
            "context_before_truncated="
            f"{str(target.start_offset > len(target.context_before)).lower()}"
        ),
        (
            "context_after_truncated="
            f"{str(source_length - target.end_offset > len(target.context_after)).lower()}"
        ),
        f"gap_before={str(target.gap_before).lower()}",
        f"gap_after={str(target.gap_after).lower()}",
        (
            "signature_left_complete=unavailable"
            if signature is None
            else f"signature_left_complete={str(signature.left_complete).lower()}"
        ),
        (
            "signature_right_complete=unavailable"
            if signature is None
            else f"signature_right_complete={str(signature.right_complete).lower()}"
        ),
        f"chain_id={'-' if lease is None else lease.chain_id}",
        (
            "source_utterance_id=-"
            if lease is None
            else f"source_utterance_id={lease.source_utterance_id}"
        ),
        (
            "retained_tail=-"
            if lease is None
            else f"retained_tail={lease.retained_tail!r}"
        ),
        (
            "expected_counts=not_applicable"
            if lease is None
            else "expected_counts="
            + _continuity_count_tuple_summary(lease.expected_counts)
        ),
    )


def _direct_semantic_execution_diagnostics(
    result: ExecutionResult,
) -> tuple[str, ...]:
    invoked = (
        result.semantic_effect_boundary is SemanticEffectBoundary.INVOKED
        or result.executed_ops != 0
    )
    return (
        f"target_basis={'live' if invoked else 'endpoint'}",
        f"movement_basis={'provider' if invoked else 'not_evaluated'}",
        "movement_taps=not_applicable",
        "movement_cap=not_applicable",
        "requested_records=0",
        "inserted_records=0",
        "cleanup_required=false",
        "cleanup_attempted=false",
        "cleanup_confirmed=true",
    )


def _keyboard_zero_result(
    status: ExecutionStatus,
    code: str,
    op: OpSelectText,
    strategy: str,
    direct_disposition: str,
    *,
    target_basis: str = "endpoint",
    movement_cap: int | None = None,
    movement_taps: int | None = None,
    movement_basis: str | None = None,
    recipe_direction: str | None = None,
    requested_records: int = 0,
    extra_fields: tuple[str, ...] = (),
    fresh_preparation_disposition: str = "not_completed",
) -> ExecutionResult:
    fields = [
        code,
        *_text_target_diagnostics("select_text_range", op.target),
        f"configured_strategy={strategy}",
        "chosen_strategy=keyboard",
        f"direct_disposition={direct_disposition}",
        f"target_basis={target_basis}",
    ]
    fields.append(
        "movement_cap=not_evaluated" if movement_cap is None else f"movement_cap={movement_cap}"
    )
    fields.append(
        "movement_taps=not_evaluated" if movement_taps is None else f"movement_taps={movement_taps}"
    )
    fields.append(
        "movement_basis=not_evaluated"
        if movement_basis is None
        else f"movement_basis={movement_basis}"
    )
    if recipe_direction is not None:
        fields.append(f"recipe_direction={recipe_direction}")
    fields.extend(
        (
            f"requested_records={requested_records}",
            "inserted_records=0",
            "cleanup_required=false",
            "cleanup_attempted=false",
            "cleanup_confirmed=true",
            f"fresh_preparation_disposition={fresh_preparation_disposition}",
            *extra_fields,
            "input_emission_attempted=false",
        )
    )
    fields.append(f"effect_evidence={EffectEvidence.NOT_APPLICABLE.value}")
    return ExecutionResult(
        status,
        _semantic_details(*fields),
        executed_ops=0,
        total_ops=1,
        effect_evidence=EffectEvidence.NOT_APPLICABLE,
    )


def _append_keyboard_diagnostics(
    result: ExecutionResult,
    op: OpSelectText,
    strategy: str,
    direct_disposition: str,
    target_basis: str,
    recipe_direction: str,
    movement_basis: str,
    movement_taps: int,
    movement_cap: int,
    requested_records: int,
    fresh_preparation_disposition: str,
) -> ExecutionResult:
    return ExecutionResult(
        result.status,
        _semantic_details(
            result.details,
            *_text_target_diagnostics("select_text_range", op.target),
            f"configured_strategy={strategy}",
            "chosen_strategy=keyboard",
            f"direct_disposition={direct_disposition}",
            f"target_basis={target_basis}",
            f"recipe_direction={recipe_direction}",
            f"movement_basis={movement_basis}",
            f"movement_taps={movement_taps}",
            f"movement_cap={movement_cap}",
            f"requested_records={requested_records}",
            "inserted_records=0",
            "cleanup_required=false",
            "cleanup_attempted=false",
            "cleanup_confirmed=true",
            f"fresh_preparation_disposition={fresh_preparation_disposition}",
            "input_emission_attempted=false",
            f"effect_evidence={result.effect_evidence.value}",
        ),
        executed_ops=result.executed_ops,
        total_ops=1,
        effect_evidence=result.effect_evidence,
    )


def _continuity_count_tuple_summary(counts: tuple[int, int, int]) -> str:
    return (
        f"foreground:{counts[0]},keyboard:{counts[1]},"
        f"mouse_button:{counts[2]}"
    )


def _semantic_deadline_result(stage: str = "direct") -> ExecutionResult:
    return ExecutionResult(
        "error",
        f"semantic_deadline_expired:{stage}",
        executed_ops=0,
        total_ops=1,
        semantic_disposition=SemanticDisposition.CANCELLED_OR_DEADLINE,
        semantic_effect_boundary=SemanticEffectBoundary.PROVEN_PRE_EFFECT,
    )


def _remaining_milliseconds(deadline: float, now: float) -> int:
    return max(0, int((deadline - now) * 1000))


def _prefix_holds_shift(events: tuple[object, ...], inserted: int) -> bool:
    held = False
    for event in events[:inserted]:
        key = getattr(event, "key", None)
        direction = getattr(event, "direction", None)
        if key == "shift":
            held = direction == "down"
    return held


def _quality_marks_unavailable(
    snapshot: PlatformContextSnapshot,
    field: str,
) -> bool:
    marked = (
        *snapshot.quality.unavailable_fields,
        *snapshot.quality.permission_denied_fields,
    )
    return any(value == field or field.startswith(f"{value}.") for value in marked)


def _keyboard_observation_success(
    base_details: str,
    evidence: EffectEvidence,
    observation: str,
    *,
    attempts: int,
    recheck_ms: int | None = None,
) -> ExecutionResult:
    fields = [
        base_details,
        f"observation={observation}",
        f"observation_attempts={attempts}",
    ]
    if recheck_ms is not None:
        fields.append(f"observation_recheck_ms={recheck_ms}")
    fields.append(f"effect_evidence={evidence.value}")
    return ExecutionResult(
        "success",
        _semantic_details(*fields),
        executed_ops=1,
        total_ops=1,
        effect_evidence=evidence,
    )


def _keyboard_observation_inconclusive(
    base_details: str,
    first_detail: str,
    second_detail: str,
    *,
    attempts: int,
    recheck_ms: int | None = None,
) -> ExecutionResult:
    fields = [
        base_details,
        "observation=observation_inconclusive",
        f"observation_first={first_detail}",
        f"observation_second={second_detail}",
        f"observation_attempts={attempts}",
    ]
    if recheck_ms is not None:
        fields.append(f"observation_recheck_ms={recheck_ms}")
    fields.append(f"effect_evidence={EffectEvidence.INPUT_DELIVERED.value}")
    return ExecutionResult(
        "success",
        _semantic_details(*fields),
        executed_ops=1,
        total_ops=1,
        effect_evidence=EffectEvidence.INPUT_DELIVERED,
    )


def _keyboard_observation_error(
    base_details: str,
    observation: str,
    *,
    attempts: int,
    recheck_ms: int | None = None,
) -> ExecutionResult:
    fields = [
        "semantic_postcheck_mismatch",
        base_details,
        f"observation={observation}",
        f"observation_attempts={attempts}",
    ]
    if recheck_ms is not None:
        fields.append(f"observation_recheck_ms={recheck_ms}")
    fields.append(f"effect_evidence={EffectEvidence.INDETERMINATE.value}")
    return ExecutionResult(
        "error",
        _semantic_details(*fields),
        executed_ops=1,
        total_ops=1,
        effect_evidence=EffectEvidence.INDETERMINATE,
    )


def _wait_for_semantic_observation(
    cancel: threading.Event | None,
    timeout_seconds: float,
) -> bool:
    if cancel is not None:
        return cancel.wait(timeout_seconds)
    return threading.Event().wait(timeout_seconds)


def _semantic_details(*fields: str) -> str:
    return "; ".join(field for field in fields if field)[:2048]


def _bounded_semantic_value(value: str) -> str:
    return " ".join(value.split())[:80]


def _capture_semantic_read(
    capture: WindowsContextCapture,
    compare_window_refs: SemanticWindowComparator,
    groups: frozenset[CaptureGroup],
    deadline: float,
) -> SemanticReadObservation:
    """Read through a closure that owns no keyboard or effect authority."""

    snapshot = capture.capture(
        CaptureRequest(
            reason="execution_observation",
            deadline_monotonic=deadline,
            groups=groups,
        ),
        compare_window_refs,
    )
    return SemanticReadObservation(snapshot)


def _space_adjustment_window_failure(
    snapshot: PlatformContextSnapshot,
    expected: WindowRef,
    comparator: SemanticWindowComparator,
) -> str | None:
    """Require one coherent foreground window for adjacent range widening."""

    active = snapshot.windows.active_window
    if active is None or not snapshot.foreground_consistent:
        return "range_adjustment_foreground_unavailable"
    try:
        comparison = comparator(expected, active)
    except BaseException:
        return "range_adjustment_foreground_comparison_failed"
    if not comparison.matches:
        return "range_adjustment_foreground_changed"
    return None


def _expanded_space_selection_failure(
    adjustment: BoundarySpaceAdjustment,
    snapshot: PlatformContextSnapshot,
    expected_focus: ElementRef | None,
    expected_window: WindowRef,
    comparator: SemanticWindowComparator,
) -> str | None:
    """Verify that marked input selected exactly the intended adjacent range."""

    window_failure = _space_adjustment_window_failure(
        snapshot,
        expected_window,
        comparator,
    )
    if window_failure is not None:
        return window_failure
    focus = snapshot.focus
    if (
        expected_focus is None
        or focus is None
        or focus.element_ref is None
        or focus.element_ref != expected_focus
    ):
        return "range_adjustment_postcheck_focus_changed"
    selection = snapshot.selection
    left, right = adjustment.planned_counts
    expected_selected = f"{' ' * left}{adjustment.selection_text}{' ' * right}"
    if (
        selection is None
        or selection.is_collapsed is not False
        or selection.text_truncated
        or selection.text != expected_selected
    ):
        return "range_adjustment_postcheck_selection_mismatch"
    surrounding = snapshot.surrounding_text
    if surrounding is None or surrounding.selected != expected_selected:
        return "range_adjustment_postcheck_surrounding_mismatch"
    if adjustment.left.status == "planned":
        remaining_left = adjustment.left.guard[:-adjustment.left.remove_count]
        if not surrounding.before.endswith(remaining_left):
            return "range_adjustment_postcheck_left_guard_mismatch"
    if adjustment.right.status == "planned":
        remaining_right = adjustment.right.guard[adjustment.right.remove_count:]
        if not surrounding.after.startswith(remaining_right):
            return "range_adjustment_postcheck_right_guard_mismatch"
    return None


def _with_space_adjustment(
    delivery: TextDeliveryResult,
    outcome: BoundarySpaceAdjustmentOutcome,
) -> TextDeliveryResult:
    return replace(delivery, space_adjustment=outcome)


def _indeterminate_space_delivery(
    text: str,
    planned_left: int,
    planned_right: int,
    reason: str,
    *,
    confirmed_units: int = 0,
    submission_batches: int = 0,
    termination: TextDeliveryTermination = "internal_error",
) -> TextDeliveryResult:
    result = ExecutionResult(
        "error",
        reason,
        executed_ops=1,
        total_ops=1,
        effect_evidence=EffectEvidence.INDETERMINATE,
    )
    return TextDeliveryResult(
        execution_mode="live",
        status="indeterminate",
        termination=("internal_error" if termination == "none" else termination),
        utf16_units_total=utf16_units(text),
        utf16_units_confirmed=confirmed_units,
        submission_batches=submission_batches,
        platform_result=result,
        canonical_complete_effect=None,
        diagnostic_effect_evidence=EffectEvidence.INDETERMINATE,
        space_adjustment=BoundarySpaceAdjustmentOutcome(
            "indeterminate",
            planned_left,
            planned_right,
            None,
            None,
            reason,
            "keyboard",
        ),
    )


def _text_delivery_result(
    delivery: KeyboardTextDelivery,
) -> TextDeliveryResult:
    if delivery.status == "complete":
        platform_status: ExecutionStatus = "success"
        executed_ops = 1
        evidence = EffectEvidence.INPUT_DELIVERED
    elif delivery.status == "partial":
        platform_status = (
            "interrupted" if delivery.termination in {"cancelled", "timeout"} else "error"
        )
        executed_ops = 1
        evidence = EffectEvidence.INPUT_DELIVERED
    elif delivery.status == "indeterminate":
        platform_status = "error"
        executed_ops = 1
        evidence = EffectEvidence.INDETERMINATE
    else:
        platform_status = "interrupted" if delivery.status in {"cancelled", "timeout"} else "error"
        executed_ops = 0
        evidence = EffectEvidence.NOT_APPLICABLE
    platform_result = ExecutionResult(
        platform_status,
        delivery.details,
        executed_ops=executed_ops,
        total_ops=1,
        effect_evidence=evidence,
    )
    canonical = canonicalize_complete_text_effect("live", platform_result)
    return TextDeliveryResult(
        execution_mode="live",
        status=delivery.status,
        termination=delivery.termination,
        utf16_units_total=delivery.utf16_units_total,
        utf16_units_confirmed=delivery.utf16_units_confirmed,
        submission_batches=delivery.submission_batches,
        platform_result=platform_result,
        canonical_complete_effect=canonical,
        diagnostic_effect_evidence=evidence,
    )


def _modifiers_not_neutral_details(held: frozenset[ModifierName]) -> str:
    """Name the stale held modifiers; the code stays first for classification."""

    return f"modifiers_not_neutral; held={','.join(sorted(held))}"


def _zero_text_delivery(
    total_units: int,
    *,
    status: TextDeliveryStatus,
    termination: TextDeliveryTermination,
    details: str,
) -> TextDeliveryResult:
    platform_status: ExecutionStatus = (
        "interrupted" if status in {"cancelled", "timeout"} else "error"
    )
    result = ExecutionResult(
        platform_status,
        details,
        executed_ops=0,
        total_ops=1,
        effect_evidence=EffectEvidence.NOT_APPLICABLE,
    )
    return TextDeliveryResult(
        execution_mode="live",
        status=status,
        termination=termination,
        utf16_units_total=total_units,
        utf16_units_confirmed=0,
        submission_batches=0,
        platform_result=result,
        canonical_complete_effect=None,
        diagnostic_effect_evidence=EffectEvidence.NOT_APPLICABLE,
    )


def _interrupted_before_admission(
    plan_total: int,
    effect_total: int,
) -> ExecutionResult:
    return ExecutionResult(
        "interrupted",
        f"interrupted after 0 of {plan_total} ops",
        executed_ops=0,
        total_ops=effect_total,
    )


def _compare_windows_refs(
    expected: WindowRef,
    current: WindowRef,
) -> WindowRefComparison:
    if expected.backend != "windows" or current.backend != "windows":
        return WindowRefComparison(
            matches=False,
            strength="none",
            compared_components=("backend",),
            details=(
                "backend mismatch: expected "
                f"{expected.backend!r}, current {current.backend!r}; both must be 'windows'"
            ),
        )

    expected_components = parse_window_ref(expected)
    current_components = parse_window_ref(current)
    if expected_components is None or current_components is None:
        return WindowRefComparison(
            matches=False,
            strength="none",
            details="malformed Windows window reference",
        )

    expected_hwnd, expected_pid, expected_create_time = expected_components
    current_hwnd, current_pid, current_create_time = current_components
    if expected_hwnd != current_hwnd:
        return WindowRefComparison(
            matches=False,
            strength="none",
            compared_components=("hwnd",),
            details=f"HWND mismatch: expected {expected_hwnd}, current {current_hwnd}",
        )
    if expected_pid != current_pid:
        return WindowRefComparison(
            matches=False,
            strength="none",
            compared_components=("hwnd", "pid"),
            details=f"PID mismatch: expected {expected_pid}, current {current_pid}",
        )

    if expected_create_time and current_create_time:
        components = ("hwnd", "pid", "process_create_time")
        if expected_create_time != current_create_time:
            return WindowRefComparison(
                matches=False,
                strength="none",
                compared_components=components,
                details=(
                    "process creation time mismatch: expected "
                    f"{expected_create_time}, current {current_create_time}"
                ),
            )
        return WindowRefComparison(
            matches=True,
            strength="full",
            compared_components=components,
            details="matched HWND, PID, and process creation time",
        )

    unknown: list[str] = []
    if not expected_create_time:
        unknown.append("expected process creation time")
    if not current_create_time:
        unknown.append("current process creation time")
    return WindowRefComparison(
        matches=True,
        strength="weak",
        compared_components=("hwnd", "pid"),
        details=f"matched HWND and PID; {' and '.join(unknown)} unavailable",
    )
