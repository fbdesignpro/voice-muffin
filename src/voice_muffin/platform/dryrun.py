# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
from collections.abc import Iterable, Mapping
from dataclasses import replace

from rich.console import Console
from rich.table import Table

from voice_muffin.commands.chords import format_chord
from voice_muffin.commands.model import (
    ActionPlan,
    ExecutionOp,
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
)
from voice_muffin.commands.plan_validation import (
    INVALID_SEMANTIC_PLAN,
    validate_action_plan,
)
from voice_muffin.context.model import (
    CapabilityReport,
    ElementRef,
    FocusContext,
    PlatformContext,
    SelectionContext,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.core.config import ActionsConfig, ContextConfig, ShowConfig
from voice_muffin.platform.base import (
    BackendInfo,
    CaptureGroup,
    CaptureRequest,
    EffectEvidence,
    ExecutionResult,
    ModifierStateEvidence,
    PlatformContextSnapshot,
    SemanticDisposition,
    SemanticEffectBoundary,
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
    UnavailableShowTargetEnumerator,
)
from voice_muffin.runtime.guarded_text import (
    BoundarySpaceAdjustmentOutcome,
    TextDeliveryResult,
    boundary_space_guard_failure,
    delivery_from_execution_result,
)
from voice_muffin.transcription.model import BoundarySpaceAdjustment

_DRY_RUN_WINDOW = WindowRef(backend="dryrun", opaque_id="active-window")
_DRY_RUN_GROUPS = frozenset(CaptureGroup)


class FakeInvalidationSource:
    """Small deterministic invalidation source for platform-neutral tests."""

    def __init__(self) -> None:
        self._generation = 0
        self._counts: dict[str, int] = {}
        self._running = True
        self._lock = threading.Lock()

    def generation(self) -> int:
        with self._lock:
            return self._generation

    def counts(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counts)

    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def increment(self, source: str = "test") -> int:
        with self._lock:
            if not self._running:
                return self._generation
            self._generation += 1
            self._counts[source] = self._counts.get(source, 0) + 1
            return self._generation

    def stop(self, deadline_monotonic: float | None = None) -> None:
        del deadline_monotonic
        with self._lock:
            self._running = False


class DryRunBackend:
    def __init__(
        self,
        console: Console | None = None,
        *,
        platform_context: PlatformContextSnapshot | None = None,
        current_foreground_stamp: WindowRef | None = _DRY_RUN_WINDOW,
        invalidation_source: FakeInvalidationSource | None = None,
        semantic_outcomes: Mapping[object, ExecutionResult] | None = None,
        effect_authority: EffectAuthority | None = None,
        context_config: ContextConfig = ContextConfig(),
        actions_config: ActionsConfig = ActionsConfig(),
    ) -> None:
        if context_config.uia_call_timeout_ms > actions_config.semantic_timeout_ms:
            raise ValueError(
                "context.uia_call_timeout_ms must be less than or equal to "
                "actions.semantic_timeout_ms"
            )
        self.console = console
        self._context_config = context_config
        self._actions_config = actions_config
        self.ops: list[ExecutionOp] = []
        self.plans: list[ActionPlan] = []
        self.platform_context = platform_context or _default_platform_context()
        self.capture_requests: list[CaptureRequest] = []
        self.requested_groups: list[frozenset[CaptureGroup]] = []
        self.current_foreground_stamp = current_foreground_stamp
        # M123 own-window check seam; None means "cannot report" (fallback path).
        self.current_foreground_process_id: int | None = None
        self.invalidation_source = invalidation_source or FakeInvalidationSource()
        self.window_comparisons: list[tuple[WindowRef, WindowRef]] = []
        self.selection_mutations: list[tuple[str, str | None]] = []
        self.selection_mutation_results: list[ExecutionResult] = []
        self._semantic_outcomes = dict(semantic_outcomes or {})
        self._effect_authority = effect_authority or EffectAuthority()
        self._held_modifiers: set[ModifierName] = set()
        self._backend_info = BackendInfo(
            can_validate_active_window=True,
            effect_mode="simulated",
            can_report_held_modifiers=True,
            supports_invalidation_hooks=True,
            capabilities=replace(
                self.platform_context.capabilities,
                can_activate_window=True,
                can_set_window_state=True,
                can_select_text_range=True,
                can_move_caret_to_text=True,
                can_replace_text_range=True,
            ),
        )

    @property
    def capture_call_count(self) -> int:
        return len(self.capture_requests)

    @property
    def context_config(self) -> ContextConfig:
        return self._context_config

    @property
    def actions_config(self) -> ActionsConfig:
        return self._actions_config

    def info(self) -> BackendInfo:
        return self._backend_info

    @property
    def poison_record(self) -> PoisonRecord | None:
        return self._effect_authority.poison_record

    def set_semantic_outcome(
        self,
        target: object,
        status: ExecutionStatus,
        details: str = "",
        *,
        executed_ops: int = 0,
        effect_evidence: EffectEvidence = EffectEvidence.NOT_APPLICABLE,
        semantic_disposition: SemanticDisposition | None = None,
        semantic_effect_boundary: SemanticEffectBoundary | None = None,
    ) -> None:
        self._semantic_outcomes[target] = ExecutionResult(
            status,
            details,
            executed_ops=executed_ops,
            total_ops=1,
            effect_evidence=effect_evidence,
            semantic_disposition=semantic_disposition,
            semantic_effect_boundary=semantic_effect_boundary,
        )

    def supported_capture_groups(self) -> frozenset[CaptureGroup]:
        return _DRY_RUN_GROUPS

    def capture_context(self, request: CaptureRequest) -> PlatformContextSnapshot:
        self.capture_requests.append(request)
        self.requested_groups.append(request.groups)
        return replace(
            self.platform_context,
            obtained_groups=self.platform_context.obtained_groups & request.groups,
        )

    def read_foreground_stamp(self) -> WindowRef | None:
        return self.current_foreground_stamp

    def read_foreground_process_id(self) -> int | None:
        return self.current_foreground_process_id

    def compare_window_refs(
        self,
        expected: WindowRef,
        current: WindowRef,
    ) -> WindowRefComparison:
        self.window_comparisons.append((expected, current))
        matches = expected == current
        return WindowRefComparison(
            matches=matches,
            strength="full" if matches else "none",
            compared_components=("backend", "opaque_id"),
            details="exact dry-run reference comparison",
        )

    def start_invalidation_source(self) -> FakeInvalidationSource | None:
        return self.invalidation_source

    def create_show_target_enumerator(
        self,
        show_config: ShowConfig,
        *,
        generation_sampler: GenerationSampler | None = None,
        input_source: InputObservationSource | None = None,
    ) -> ShowTargetEnumerator:
        diagnostic = (
            "show_target_enumeration_unavailable:dryrun"
            if show_config.enabled
            else "show_target_enumeration_disabled"
        )
        return UnavailableShowTargetEnumerator(
            diagnostic,
            generation_sampler=generation_sampler,
            input_source=input_source,
        )

    def read_modifier_state(self) -> ModifierStateEvidence:
        if self._effect_authority.poison_record is not None:
            return ModifierStateEvidence("poisoned")
        return ModifierStateEvidence("known", frozenset(self._held_modifiers))

    def replace_selection_text(self, text: str) -> ExecutionResult:
        if not isinstance(text, str) or not text:
            raise ValueError("selection replacement text must be nonempty")
        return self._execute_selection_mutation("replace", text)

    def delete_selection(self) -> ExecutionResult:
        return self._execute_selection_mutation("delete", None)

    def _execute_selection_mutation(
        self,
        operation: str,
        text: str | None,
    ) -> ExecutionResult:
        if not self._effect_authority.acquire():
            return self._interrupted(0, 1, 0, 1)
        try:
            poison = self._effect_authority.poison_record
            if poison is not None:
                return ExecutionResult(
                    "error",
                    f"platform_execution_poisoned:{poison.cause}",
                    executed_ops=0,
                    total_ops=1,
                )
            self.selection_mutations.append((operation, text))
            if self.selection_mutation_results:
                result = self.selection_mutation_results.pop(0)
            else:
                result = ExecutionResult(
                    "success",
                    (
                        "replaced selected text"
                        if operation == "replace"
                        else "deleted selected text"
                    ),
                    executed_ops=1,
                    total_ops=1,
                    effect_evidence=EffectEvidence.INPUT_DELIVERED,
                )
            if result.status == "success":
                self._apply_selection_mutation(text)
            return result
        finally:
            self._effect_authority.release()

    def _apply_selection_mutation(self, replacement: str | None) -> None:
        surrounding = self.platform_context.surrounding_text
        if surrounding is not None:
            surrounding = replace(
                surrounding,
                before=(
                    surrounding.before
                    if replacement is None
                    else f"{surrounding.before}{replacement}"
                ),
                selected="",
            )
        self.platform_context = replace(
            self.platform_context,
            selection=SelectionContext(is_collapsed=True),
            surrounding_text=surrounding,
        )

    def execute_text(
        self,
        plan: ActionPlan,
        *,
        cancel: threading.Event | None,
        deadline_monotonic: float,
        chunk_utf16_units: int,
    ) -> TextDeliveryResult:
        del deadline_monotonic, chunk_utf16_units
        if len(plan.ops) != 1 or not isinstance(plan.ops[0], OpText):
            raise ValueError("dry-run text delivery requires exactly one OpText")
        self.plans.append(plan)
        if cancel is not None and cancel.is_set():
            result = self._interrupted(0, 1, 0, 1)
            return delivery_from_execution_result(
                "simulated",
                plan.ops[0].text,
                result,
                submission_batches=0,
            )
        if not self._effect_authority.acquire(cancel):
            result = self._interrupted(0, 1, 0, 1)
            return delivery_from_execution_result(
                "simulated",
                plan.ops[0].text,
                result,
                submission_batches=0,
            )
        try:
            if cancel is not None and cancel.is_set():
                result = self._interrupted(0, 1, 0, 1)
            elif self._effect_authority.poison_record is not None:
                poison = self._effect_authority.poison_record
                assert poison is not None
                result = ExecutionResult(
                    "error",
                    f"platform_execution_poisoned:{poison.cause}",
                    executed_ops=0,
                    total_ops=1,
                )
            elif self._held_modifiers:
                result = ExecutionResult(
                    "precondition_failed",
                    "modifiers_not_neutral",
                    executed_ops=0,
                    total_ops=1,
                )
            else:
                result = self._execute_admitted(plan, cancel, 1)
        finally:
            self._effect_authority.release()
        return delivery_from_execution_result(
            "simulated",
            plan.ops[0].text,
            result,
            submission_batches=int(result.status == "success"),
        )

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
        """Simulate the same guard/fallback contract as a live range edit."""

        if len(plan.ops) != 1 or not isinstance(plan.ops[0], OpText):
            raise ValueError("dry-run range replacement requires one OpText")
        text = plan.ops[0].text
        guard_failure = boundary_space_guard_failure(
            adjustment,
            self.platform_context,
            expected_focus,
        )
        delivery = self.execute_text(
            plan,
            cancel=cancel,
            deadline_monotonic=deadline_monotonic,
            chunk_utf16_units=chunk_utf16_units,
        )
        left, right = adjustment.planned_counts
        if guard_failure is not None:
            return replace(
                delivery,
                space_adjustment=BoundarySpaceAdjustmentOutcome(
                    "fallback",
                    left,
                    right,
                    0,
                    0,
                    guard_failure,
                    "add_only",
                ),
            )
        if delivery.status != "complete":
            return replace(
                delivery,
                space_adjustment=BoundarySpaceAdjustmentOutcome(
                    "indeterminate",
                    left,
                    right,
                    None,
                    None,
                    "simulated_range_delivery_incomplete",
                    "simulated",
                ),
            )
        self._apply_range_replacement_simulation(
            text,
            adjustment,
        )
        return replace(
            delivery,
            space_adjustment=BoundarySpaceAdjustmentOutcome(
                "applied",
                left,
                right,
                left,
                right,
                "simulated_range_replacement",
                "simulated",
            ),
        )

    def _apply_range_replacement_simulation(
        self,
        text: str,
        adjustment: BoundarySpaceAdjustment,
    ) -> None:
        surrounding = self.platform_context.surrounding_text
        if surrounding is None:
            return
        left, right = adjustment.planned_counts
        before = surrounding.before[:-left] if left else surrounding.before
        after = surrounding.after[right:]
        self.platform_context = replace(
            self.platform_context,
            selection=SelectionContext(text="", is_collapsed=True),
            surrounding_text=replace(
                surrounding,
                before=f"{before}{text}",
                selected="",
                after=after,
            ),
        )

    def execute(self, plan: ActionPlan, cancel: threading.Event | None = None) -> ExecutionResult:
        self.plans.append(plan)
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
                return self._interrupted(0, len(plan.ops), 0, effect_total)
            if not self._effect_authority.acquire(cancel):
                return self._interrupted(0, len(plan.ops), 0, effect_total)
            try:
                if cancel is not None and cancel.is_set():
                    return self._interrupted(0, len(plan.ops), 0, effect_total)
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

        expected = plan.preconditions.expected_active_window
        preflight_complete = expected is None
        completed = 0
        executed_effects = 0
        for completed, op in enumerate(plan.ops):
            if cancel is not None and cancel.is_set():
                return self._interrupted(
                    completed,
                    len(plan.ops),
                    executed_effects,
                    effect_total,
                )
            if (
                not preflight_complete
                and expected is not None
                and _requires_active_window_preflight(op)
            ):
                current = self.read_foreground_stamp()
                if current is None:
                    return ExecutionResult(
                        "precondition_failed",
                        "active window is unavailable (strength=none; compared=none)",
                        executed_ops=executed_effects,
                        total_ops=effect_total,
                    )
                comparison = self.compare_window_refs(expected, current)
                if not comparison.matches:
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
                preflight_complete = True

            if isinstance(op, OpSetShowMode | OpSetGridMode | OpRememberApplication):
                return ExecutionResult(
                    "unsupported",
                    f"{type(op).__name__} is an internal operation consumed by CommandSession",
                    executed_ops=executed_effects,
                    total_ops=effect_total,
                )
            self.ops.append(op)
            forced = self._forced_semantic_outcome(op)
            if forced is not None:
                return forced
            self._apply_simulated_keyboard_context(op)
            if isinstance(op, OpModifierDown):
                self._held_modifiers.add(op.mod)
            elif isinstance(op, OpModifierUp):
                self._held_modifiers.discard(op.mod)
            if _is_platform_affecting(op):
                executed_effects += 1

        if self.console is not None:
            self.console.print(render_plan(plan))

        count = len(plan.ops)
        details = f"recorded {count} op{'' if count == 1 else 's'}"
        if len(plan.ops) == 1 and isinstance(plan.ops[0], OpSetWindowState):
            details = (
                f"{details}; operation=set_window_state; "
                f"requested_state={plan.ops[0].state}; simulated=true"
            )
        elif len(plan.ops) == 1 and isinstance(plan.ops[0], OpSelectText | OpMoveCaretToText):
            operation = (
                "select_text_range"
                if isinstance(plan.ops[0], OpSelectText)
                else "move_caret_to_text"
            )
            edge = (
                ""
                if isinstance(plan.ops[0], OpSelectText)
                else f"; requested_edge={plan.ops[0].edge}"
            )
            details = (
                f"{details}; operation={operation}{edge}; configured_strategy="
                f"{self._actions_config.semantic_text_strategy}; "
                f"movement_cap={self._actions_config.semantic_keyboard_max_steps}; "
                f"effect_evidence={EffectEvidence.NOT_APPLICABLE.value}"
            )
        elif len(plan.ops) == 1 and isinstance(plan.ops[0], OpMouseWheel):
            wheel = plan.ops[0]
            details = (
                f"{details}; operation=mouse_wheel; direction={wheel.direction}; "
                f"notches={wheel.notches}; simulated=true"
            )
            if wheel.pointer_target != "current":
                details += f"; pointer_target={wheel.pointer_target}"
        elif len(plan.ops) == 1 and isinstance(plan.ops[0], OpMouseClickAt):
            click = plan.ops[0]
            details = (
                f"{details}; operation=mouse_click_at; x={click.x}; y={click.y}; "
                f"button={click.button}; simulated=true"
            )
            if click.click_count != 1 or click.modifiers:
                details += f"; click_count={click.click_count}; modifiers={','.join(click.modifiers)}"
        elif len(plan.ops) == 1 and isinstance(plan.ops[0], OpMouseMoveAt):
            move = plan.ops[0]
            details += f"; operation=mouse_move_at; x={move.x}; y={move.y}; simulated=true"
        return ExecutionResult(
            "success",
            details,
            executed_ops=executed_effects,
            total_ops=effect_total,
        )

    def _apply_simulated_keyboard_context(self, op: ExecutionOp) -> None:
        if not isinstance(op, OpKeyTap) or op.repeat < 1:
            return
        selection = self.platform_context.selection
        surrounding = self.platform_context.surrounding_text
        if selection is None or surrounding is None:
            return
        if (
            op.chord.key == "left"
            and op.chord.mods == frozenset({"shift"})
            and selection.is_collapsed is True
            and len(surrounding.before) >= op.repeat
        ):
            selected = surrounding.before[-op.repeat :]
            self.platform_context = replace(
                self.platform_context,
                selection=SelectionContext(
                    text=selected,
                    is_collapsed=False,
                ),
                surrounding_text=replace(
                    surrounding,
                    before=surrounding.before[: -op.repeat],
                    selected=selected,
                ),
            )
        elif (
            op.chord.key == "right"
            and not op.chord.mods
            and selection.is_collapsed is False
        ):
            self.platform_context = replace(
                self.platform_context,
                selection=SelectionContext(is_collapsed=True),
                surrounding_text=replace(
                    surrounding,
                    before=f"{surrounding.before}{surrounding.selected}",
                    selected="",
                ),
            )

    def _forced_semantic_outcome(self, op: ExecutionOp) -> ExecutionResult | None:
        key: object
        if isinstance(op, OpActivateWindow):
            key = op.target.ref
        elif isinstance(op, OpSetWindowState):
            key = ("set_window_state", op.state)
        elif isinstance(op, OpSelectText):
            key = op.target
        elif isinstance(op, OpMoveCaretToText):
            key = (op.target, op.edge)
        else:
            return None
        forced = self._semantic_outcomes.get(key)
        if forced is None:
            return None
        return ExecutionResult(
            forced.status,
            forced.details,
            executed_ops=forced.executed_ops,
            total_ops=1,
            effect_evidence=forced.effect_evidence,
            semantic_disposition=forced.semantic_disposition,
            semantic_effect_boundary=forced.semantic_effect_boundary,
        )

    @staticmethod
    def _interrupted(
        completed: int,
        plan_total: int,
        executed_effects: int,
        effect_total: int,
    ) -> ExecutionResult:
        return ExecutionResult(
            "interrupted",
            f"interrupted after {completed} of {plan_total} ops",
            executed_ops=executed_effects,
            total_ops=effect_total,
        )

    def clear(self) -> None:
        self.ops.clear()
        self.plans.clear()
        self.capture_requests.clear()
        self.requested_groups.clear()
        self.window_comparisons.clear()
        self.selection_mutations.clear()
        self.selection_mutation_results.clear()


def _default_platform_context() -> PlatformContextSnapshot:
    info = WindowInfo(
        ref=_DRY_RUN_WINDOW,
        title="Dry Run Window",
        app_name="dryrun",
        is_active=True,
        is_visible=True,
        z_order=0,
    )
    return PlatformContextSnapshot(
        platform=PlatformContext(backend="dryrun"),
        windows=WindowCatalog(active_window=_DRY_RUN_WINDOW, windows=(info,)),
        focus=FocusContext(
            role="edit",
            is_password=False,
            is_editable=True,
            owner_window=_DRY_RUN_WINDOW,
        ),
        capabilities=CapabilityReport(
            can_list_windows=True,
            can_get_focused_element=True,
            can_get_selection_text=True,
            can_get_full_document_text=True,
            can_get_surrounding_text=True,
            can_get_syntax_scope=True,
            can_activate_window=True,
            can_set_window_state=True,
            can_select_text_range=True,
            can_move_caret_to_text=True,
            can_send_keys=True,
            can_insert_text=True,
            can_control_mouse=True,
        ),
        obtained_groups=_DRY_RUN_GROUPS,
        foreground_consistent=True,
    )


def summarize_ops(ops: Iterable[ExecutionOp]) -> str:
    return ", ".join(format_op(op) for op in ops)


def render_plan(plan: ActionPlan) -> Table:
    table = Table(title=f"Dry run: {plan.plan_id}", show_lines=False)
    table.add_column("#", justify="right", style="dim")
    table.add_column("Operation")
    table.add_column("Details")

    for index, op in enumerate(plan.ops, start=1):
        name, details = describe_op(op)
        table.add_row(str(index), name, details)

    return table


def format_op(op: ExecutionOp) -> str:
    name, details = describe_op(op)
    return f"{name}({details})" if details else name


def describe_op(op: ExecutionOp) -> tuple[str, str]:
    if isinstance(op, OpKeyTap):
        details = format_chord(op.chord)
        if op.repeat != 1:
            details = f"{details} x{op.repeat}"
        if op.interval_ms:
            details = f"{details} every {op.interval_ms} ms"
        return "key", details

    if isinstance(op, OpText):
        return "text", repr(op.text)

    if isinstance(op, OpMouseClick):
        details = op.button
        if op.click_count != 1:
            details += f", click_count={op.click_count}"
        return "mouse_click", details

    if isinstance(op, OpMouseWheel):
        details = f"direction={op.direction}, notches={op.notches}"
        if op.pointer_target != "current":
            details += f", pointer_target={op.pointer_target}"
        return "mouse_wheel", details

    if isinstance(op, OpMouseClickAt):
        details = f"x={op.x}, y={op.y}, button={op.button}"
        if op.click_count != 1 or op.modifiers:
            details += f", click_count={op.click_count}, modifiers={','.join(op.modifiers)}"
        return "mouse_click_at", details

    if isinstance(op, OpMouseMoveAt):
        return "mouse_move_at", f"x={op.x}, y={op.y}"

    if isinstance(op, OpSleep):
        return "sleep", f"{op.ms} ms"

    if isinstance(op, OpModifierDown):
        return "modifier_down", op.mod

    if isinstance(op, OpModifierUp):
        return "modifier_up", op.mod

    if isinstance(op, OpSetMicState):
        return "set_mic_state", op.state

    if isinstance(op, OpRememberApplication):
        return "remember_application", ""
    if isinstance(op, OpSetShowMode):
        return "set_show_mode", op.mode

    if isinstance(op, OpSetGridMode):
        return "set_grid_mode", op.mode

    if isinstance(op, OpActivateWindow):
        return (
            "activate_window",
            (f"{_bounded_text(op.target.app_name, 96)}: {_bounded_text(op.target.title, 96)}"),
        )

    if isinstance(op, OpSetWindowState):
        return "set_window_state", op.state

    if isinstance(op, OpSelectText):
        return "select_text", repr(_bounded_text(op.target.text, 96))

    if isinstance(op, OpMoveCaretToText):
        return (
            "move_caret_to_text",
            f"{op.edge} {_bounded_text(op.target.text, 96)!r}",
        )

    return "unknown", repr(op)


def _bounded_text(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return f"{value[: max(0, limit - 3)]}..."
