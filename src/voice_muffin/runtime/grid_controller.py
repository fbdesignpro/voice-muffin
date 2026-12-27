# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Fresh grid snapshots and atomic actions, independent of foreground focus/UIA."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace

from voice_muffin.commands.model import (
    ActionPlan,
    GridModeRequest,
    OpMouseClick,
    OpMouseClickAt,
    OpMouseMoveAt,
)
from voice_muffin.context.model import GridMode
from voice_muffin.core.config import GridConfig
from voice_muffin.core.grid import (
    DEFAULT_FONT_SCALE_MULTIPLIERS,
    FontScaleMultipliers,
    GridDirection,
    GridLayout,
    GridSnapshot,
    normalize_font_scale_multipliers,
)
from voice_muffin.platform.base import ExecutionResult
from voice_muffin.platform.grid import GridRenderer, GridRenderResult
from voice_muffin.recognition.grid import GridAction
from voice_muffin.recognition.model import RecognitionRoutingMode
from voice_muffin.recognition.overlay_actions import PointerAction
from voice_muffin.runtime.events import GridEvent


@dataclass(frozen=True)
class GridAdmission:
    mode: GridMode
    epoch: int
    snapshot: GridSnapshot | None

    @property
    def routing_mode(self) -> RecognitionRoutingMode:
        return "grid_sticky" if self.mode == "sticky" else "grid_transient"


@dataclass(frozen=True)
class GridTransition:
    mode: GridMode
    epoch: int
    reason: str
    render: GridRenderResult | None = None
    success: bool = True


@dataclass(frozen=True)
class GridActionResult:
    reason: str
    mode: GridMode
    snapshot: GridSnapshot | None
    plan: ActionPlan | None = None
    execution: ExecutionResult | None = None
    execute_ms: float = 0.0
    transition: GridTransition | None = None


@dataclass(frozen=True)
class GridShiftResult:
    reason: str
    mode: GridMode
    snapshot: GridSnapshot | None
    step_px: int = 0
    transition: GridTransition | None = None


@dataclass(frozen=True)
class GridSequenceResult:
    """Ordered redraw results plus an optional terminal pointer effect."""

    reason: str
    mode: GridMode
    snapshot: GridSnapshot | None
    shifts: tuple[GridShiftResult, ...] = ()
    action_result: GridActionResult | None = None


def grid_transition_events(transition: GridTransition, utterance_id: str = "") -> tuple[GridEvent, ...]:
    mode = GridEvent("mode", transition.reason, transition.mode, transition.epoch, utterance_id)
    rendered = transition.render
    if rendered is None:
        return (mode,)
    snapshot, stats = rendered.snapshot, rendered.stats
    return (mode, GridEvent(
        "render", transition.reason, transition.mode, transition.epoch, utterance_id,
        monitor_id=snapshot.display.monitor_id, dpi=snapshot.display.dpi,
        cell_size_px=snapshot.layout.cell_size_px, cells=len(snapshot.layout.visible_cells),
        cache=stats.cache, cached_bytes=stats.cached_bytes, raster_ms=stats.raster_ms,
        present_ms=stats.present_ms, ack_ms=stats.ack_ms,
        offset_x_px=snapshot.layout.offset_x_px, offset_y_px=snapshot.layout.offset_y_px,
    ))


class GridController:
    def __init__(
        self,
        config: GridConfig,
        renderer: GridRenderer,
        *,
        font_scale_multipliers: FontScaleMultipliers = DEFAULT_FONT_SCALE_MULTIPLIERS,
    ) -> None:
        self.config = config
        self.renderer = renderer
        # Apply startup font configuration before hidden prewarming can cache pixels.
        self.renderer.style = replace(
            renderer.style,
            font_size_px=config.font_size_px,
            foreground=config.label_text_color,
            background=config.label_background_color,
            background_alpha=config.label_background_alpha,
            label_style=config.label_style,
            font_scale_multipliers=normalize_font_scale_multipliers(
                font_scale_multipliers
            ),
        )
        self._lock = threading.RLock()
        self._operations = threading.RLock()
        self._mode: GridMode = "off"
        self._epoch = 0
        self._snapshot: GridSnapshot | None = None
        self._next_steps = (1, 1)
        self._last_poll = 0.0

    @property
    def mode(self) -> GridMode:
        with self._lock:
            return self._mode

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    def admission(self) -> GridAdmission | None:
        # Sampling never waits for rasterization or input. An arming admission
        # has no snapshot and cannot acquire one retroactively after SpeechStart.
        with self._lock:
            if self._mode == "off":
                return None
            return GridAdmission(self._mode, self._epoch, self._snapshot)

    def start(self) -> None:
        if self.config.enabled:
            self.renderer.start(prewarm_cell_size_dip=self.config.cell_size_dip)

    def transition(self, mode: GridModeRequest, *, monitor_id: str | None = None,
                   reason: str = "grid_command") -> GridTransition:
        """Promote a one-shot in place or publish an acknowledged fresh mapping."""
        if mode not in {"off", "transient", "sticky", "toggle"}:
            raise ValueError("unsupported Grid mode")
        with self._operations:
            with self._lock:
                # Resolve a toggle against live state while holding the transition
                # lock, not against a potentially older utterance snapshot.
                if mode == "toggle":
                    mode = "transient" if self._mode == "off" else "off"
                if mode == "sticky" and self._mode == "transient" and self._snapshot is not None:
                    # The visible frame already owns an acknowledged epoch; changing
                    # only its lifetime preserves its monitor, offsets, and refinement.
                    self._mode = "sticky"
                    return GridTransition("sticky", self._epoch, reason)
            return self._transition(mode, monitor_id=monitor_id, reason=reason)

    def _transition(
        self,
        mode: GridMode,
        *,
        monitor_id: str | None = None,
        reason: str,
        layout: GridLayout | None = None,
        next_steps: tuple[int, int] | None = None,
        source: GridSnapshot | None = None,
    ) -> GridTransition:
        """Render a new authoritative epoch while the operation lock is held."""
        with self._lock:
            self._epoch += 1
            epoch = self._epoch
            self._snapshot = None
            self._mode = mode
        if mode == "off":
            with self._lock:
                self._next_steps = (1, 1)
            try:
                self.renderer.hide()
            except Exception as exc:
                return GridTransition("off", epoch, f"grid_hide_failed: {exc}", success=False)
            return GridTransition("off", epoch, reason)
        if not self.config.enabled:
            with self._lock:
                self._mode = "off"
                self._next_steps = (1, 1)
            return GridTransition("off", epoch, "grid_disabled", success=False)
        try:
            if source is None:
                result: GridRenderResult | str = self.renderer.show(
                    epoch, self.config.cell_size_dip, monitor_id, layout=layout,
                )
            else:
                assert layout is not None
                result = self.renderer.redraw(epoch, self.config.cell_size_dip, source, layout)
        except Exception as exc:
            detail = f"grid_render_failed: {exc}"
            try:
                self.renderer.hide()
            except Exception as hide_error:
                detail += f"; hide_failed: {hide_error}"
            with self._lock:
                if self._epoch == epoch:
                    self._mode = "off"
                    self._next_steps = (1, 1)
            return GridTransition("off", epoch, detail, success=False)
        if isinstance(result, str):
            if result == "grid_display_changed" and source is not None:
                return self._rebind(source, reason=result)
            return self._transition("off", reason=result)
        with self._lock:
            if self._epoch != epoch:
                return GridTransition(self._mode, self._epoch, "grid_activation_cancelled", success=False)
            self._snapshot = result.snapshot
            self._mode = mode
            if layout is not None and next_steps is not None and result.snapshot.layout == layout:
                self._next_steps = next_steps
            else:
                half_step = max(1, result.snapshot.layout.cell_size_px // 2)
                self._next_steps = (half_step, half_step)
        return GridTransition(mode, epoch, reason, result)

    def shift(self, admission: GridAdmission, direction: GridDirection) -> GridShiftResult:
        """Translate the retained lattice without sending any platform input."""
        if direction not in {"up", "down", "left", "right"}:
            raise ValueError("unsupported Grid direction")
        with self._operations:
            with self._lock:
                snapshot = self._snapshot
                steps = self._next_steps
                if not self._matches(admission) or snapshot is None:
                    return GridShiftResult("grid_snapshot_stale", self._mode, snapshot)
            try:
                invalid = self.renderer.validate(snapshot)
            except Exception as exc:
                invalid = f"grid_renderer_failed: {exc}"
            if invalid is not None:
                transition = (
                    self._rebind(snapshot, reason=invalid)
                    if invalid == "grid_display_changed"
                    else self._transition("off", reason=invalid)
                )
                with self._lock:
                    return GridShiftResult(transition.reason, self._mode, self._snapshot,
                                           transition=transition)
            axis = 0 if direction in {"left", "right"} else 1
            step = steps[axis]
            delta_x = step if direction == "right" else -step if direction == "left" else 0
            delta_y = step if direction == "down" else -step if direction == "up" else 0
            layout = replace(
                snapshot.layout,
                offset_x_px=snapshot.layout.offset_x_px + delta_x,
                offset_y_px=snapshot.layout.offset_y_px + delta_y,
            )
            if not layout.visible_cells:
                # Keep a selectable grid instead of moving its last point off-screen.
                return GridShiftResult("grid_shift_limit", self._mode, snapshot)
            refined_steps = list(steps)
            # Physical pixels cannot represent smaller steps; keep one-pixel nudges.
            refined_steps[axis] = max(1, step // 2)
            with self._lock:
                if not self._matches(admission):
                    return GridShiftResult("grid_snapshot_stale", self._mode, self._snapshot)
            transition = self._transition(
                admission.mode, reason="grid_shift_success", layout=layout,
                next_steps=(refined_steps[0], refined_steps[1]), source=snapshot,
            )
            success = transition.reason == "grid_shift_success" and transition.render is not None
            with self._lock:
                return GridShiftResult(
                    "grid_shift_success" if success else transition.reason,
                    self._mode,
                    self._snapshot,
                    step if success else 0,
                    transition,
                )

    def _rebind(self, snapshot: GridSnapshot, *, reason: str) -> GridTransition:
        """Preserve offsets only when the monitor's physical geometry still matches."""
        with self._lock:
            mode = self._mode
            steps = self._next_steps
        if mode == "off":
            return GridTransition("off", self.epoch, reason, success=False)
        return self._transition(
            mode, monitor_id=snapshot.display.monitor_id, reason=reason,
            layout=snapshot.layout, next_steps=steps,
        )

    def discard_attempt(self, admission: GridAdmission, *, force_close: bool = False) -> GridMode:
        with self._operations:
            with self._lock:
                close = self._matches(admission) and (self._mode == "transient" or force_close)
            if close:
                self.transition("off", reason="grid_attempt_complete")
            return self.mode

    def perform(
        self, admission: GridAdmission, action: GridAction, utterance_id: str,
        execute: Callable[[ActionPlan], ExecutionResult],
    ) -> GridActionResult:
        """The spoken code authorizes input; only stale geometry can invalidate it."""
        with self._operations:
            with self._lock:
                snapshot = self._snapshot
                if not self._matches(admission) or snapshot is None:
                    return GridActionResult("grid_snapshot_stale", self._mode, snapshot)
            try:
                reason = self.renderer.validate(snapshot)
            except Exception as exc:
                reason = f"grid_renderer_failed: {exc}"
            point = snapshot.point(action.label)
            if reason is not None or point is None:
                invalid_lifecycle = None
                if reason == "grid_display_changed" and self.mode == "sticky":
                    invalid_lifecycle = self._rebind(snapshot, reason=reason)
                elif reason is not None and reason != "grid_snapshot_stale":
                    invalid_lifecycle = self.transition("off", reason=reason)
                else:
                    self.discard_attempt(admission)
                return GridActionResult(reason or "grid_label_not_displayed", self.mode, snapshot,
                                        transition=invalid_lifecycle)
            with self._lock:
                if not self._matches(admission):
                    return GridActionResult("grid_snapshot_stale", self._mode, snapshot)
            op = (OpMouseMoveAt(*point) if action.kind == "move" else OpMouseClickAt(
                *point, action.button, action.click_count, action.modifiers,
            ))
            plan = ActionPlan(f"grid:{snapshot.epoch}:{utterance_id}", (op,), utterance_id, "low")
            started = time.perf_counter()
            try:
                result = execute(plan)
            except Exception as exc:
                result = ExecutionResult("error", f"grid_input_failed: {exc}", total_ops=1)
            elapsed = (time.perf_counter() - started) * 1000
            # Input may already have been delivered on failure: never retry it.
            lifecycle: GridTransition | None = None
            if self.mode == "transient" or result.status != "success":
                lifecycle = self.transition("off", reason="grid_attempt_complete")
            return GridActionResult("grid_action_" + result.status, self.mode, snapshot,
                                    plan, result, elapsed, lifecycle)

    def perform_pointer(
        self,
        admission: GridAdmission,
        action: PointerAction,
        utterance_id: str,
        execute: Callable[[ActionPlan], ExecutionResult],
    ) -> GridActionResult:
        """Execute one explicit click at the current pointer under Grid authority."""

        if action.kind != "click" or action.modifiers:
            raise ValueError("current-pointer Grid actions must be unmodified clicks")
        with self._operations:
            with self._lock:
                snapshot = self._snapshot
                if not self._matches(admission) or snapshot is None:
                    return GridActionResult("grid_snapshot_stale", self._mode, snapshot)
            try:
                reason = self.renderer.validate(snapshot)
            except Exception as exc:
                reason = f"grid_renderer_failed: {exc}"
            if reason is not None:
                failed_lifecycle = (
                    self._rebind(snapshot, reason=reason)
                    if reason == "grid_display_changed" and self.mode == "sticky"
                    else self.transition("off", reason=reason)
                )
                return GridActionResult(reason, self.mode, snapshot, transition=failed_lifecycle)
            with self._lock:
                if not self._matches(admission):
                    return GridActionResult("grid_snapshot_stale", self._mode, snapshot)
            plan = ActionPlan(
                f"grid-pointer:{snapshot.epoch}:{utterance_id}",
                (OpMouseClick(action.button, action.click_count),),
                utterance_id,
                "low",
            )
            started = time.perf_counter()
            try:
                result = execute(plan)
            except Exception as exc:
                result = ExecutionResult("error", f"grid_input_failed: {exc}", total_ops=1)
            elapsed = (time.perf_counter() - started) * 1000
            lifecycle: GridTransition | None = None
            if self.mode == "transient" or result.status != "success":
                lifecycle = self.transition("off", reason="grid_attempt_complete")
            return GridActionResult(
                "grid_action_" + result.status,
                self.mode,
                snapshot,
                plan,
                result,
                elapsed,
                lifecycle,
            )

    def perform_sequence(
        self,
        admission: GridAdmission,
        directions: tuple[GridDirection, ...],
        *,
        action: GridAction | None,
        pointer_action: PointerAction | None,
        utterance_id: str,
        execute: Callable[[ActionPlan], ExecutionResult],
    ) -> GridSequenceResult:
        """Keep one Grid utterance atomic while carrying each redraw into the next step."""

        if action is not None and pointer_action is not None:
            raise ValueError("a Grid sequence may have only one terminal action")
        if not directions and action is None and pointer_action is None:
            raise ValueError("a Grid sequence needs a shift or pointer action")
        with self._operations:
            current = admission
            shifts: list[GridShiftResult] = []
            for direction in directions:
                shifted = self.shift(current, direction)
                shifts.append(shifted)
                if shifted.reason != "grid_shift_success":
                    return GridSequenceResult(
                        shifted.reason,
                        shifted.mode,
                        shifted.snapshot,
                        tuple(shifts),
                    )
                next_admission = self.admission()
                if next_admission is None:
                    return GridSequenceResult(
                        "grid_snapshot_stale",
                        self.mode,
                        None,
                        tuple(shifts),
                    )
                current = next_admission

            terminal = (
                self.perform(current, action, utterance_id, execute)
                if action is not None
                else self.perform_pointer(current, pointer_action, utterance_id, execute)
                if pointer_action is not None
                else None
            )
            if terminal is not None:
                return GridSequenceResult(
                    terminal.reason,
                    terminal.mode,
                    terminal.snapshot,
                    tuple(shifts),
                    terminal,
                )
            final_snapshot = shifts[-1].snapshot
            return GridSequenceResult(
                shifts[-1].reason,
                shifts[-1].mode,
                final_snapshot,
                tuple(shifts),
            )

    def poll(self) -> GridTransition | None:
        """Rebind changed monitor geometry; ordinary app/focus changes do nothing."""
        with self._operations:
            with self._lock:
                now = time.monotonic()
                if self._snapshot is None or now - self._last_poll < 0.25:
                    return None
                self._last_poll = now
                snapshot = self._snapshot
                current = snapshot.display
            try:
                display = self.renderer.display(current.monitor_id)
            except Exception:
                return self.transition("off", reason="grid_renderer_failed")
            if display is None:
                return self.transition("off", reason="grid_monitor_removed")
            if display != current:
                return self._rebind(snapshot, reason="grid_display_changed")
            return None

    def stop(self, deadline_monotonic: float) -> bool:
        # Shutdown invalidates admissions without waiting for a blocked native call.
        with self._lock:
            self._epoch += 1
            self._snapshot = None
            self._mode = "off"
            self._next_steps = (1, 1)
        return self.renderer.stop(deadline_monotonic)

    def _matches(self, admission: GridAdmission) -> bool:
        return (admission.epoch == self._epoch and admission.mode == self._mode
                and admission.snapshot is self._snapshot and self._mode != "off")
