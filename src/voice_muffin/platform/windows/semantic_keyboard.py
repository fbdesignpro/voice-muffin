# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import pairwise
from typing import Generic, Literal, Protocol, TypeAlias, TypeVar, cast

from voice_muffin.commands.model import (
    CaretTargetEdge,
    ExecutionStatus,
    ResolvedTextTarget,
)
from voice_muffin.commands.slots import (
    SlotResolutionFailure,
    TextSlotResolver,
    adjudicate_text_target_evidence,
    normalize_text_with_indices,
    selection_is_reliably_collapsed,
)
from voice_muffin.commands.text_navigation import estimated_caret_units
from voice_muffin.context.model import ContextSnapshot, WindowRef
from voice_muffin.platform.base import (
    PlatformContextSnapshot,
    WindowRefComparison,
)
from voice_muffin.platform.windows.keyboard import MarkedKeyEvent
from voice_muffin.transcription.model import BoundarySpaceAdjustment

ArrowKey: TypeAlias = Literal["left", "right"]
WindowComparator: TypeAlias = Callable[[WindowRef, WindowRef], WindowRefComparison]
ReadOnlyStatus: TypeAlias = Literal["completed", "failed", "cancelled", "deadline"]
PreparationKind: TypeAlias = Literal["live", "endpoint", "already_satisfied", "blocked"]
ObservationKind: TypeAlias = Literal["verified", "unavailable", "mismatch"]
_T = TypeVar("_T")

_WAIT_SLICE_SECONDS = 0.05
_DETAIL_MAX_CHARS = 512


class MovementBasis(StrEnum):
    PROVIDER = "provider"
    ESTIMATED = "estimated"


class SelectionDirection(StrEnum):
    FORWARD = "forward"
    BACKWARD = "backward"


@dataclass(frozen=True)
class TextUnitPositions:
    target_start: int
    target_end: int
    anchor_start: int
    anchor_end: int

    def __post_init__(self) -> None:
        values = (
            self.target_start,
            self.target_end,
            self.anchor_start,
            self.anchor_end,
        )
        if any(not isinstance(value, int) or isinstance(value, bool) for value in values):
            raise TypeError("text unit positions must be integers")
        if any(value < 0 for value in values):
            raise ValueError("text unit positions must be non-negative")
        if self.target_start >= self.target_end:
            raise ValueError("target text unit range must be nonempty")
        if self.anchor_start > self.anchor_end:
            raise ValueError("anchor text unit range must be ordered")


@dataclass(frozen=True)
class KeyboardSelectionRecipe:
    direction: SelectionDirection
    movement_basis: MovementBasis
    collapse_key: ArrowKey | None
    navigation_key: ArrowKey | None
    navigation_taps: int
    selection_key: ArrowKey
    selection_taps: int
    movement_taps: int

    @property
    def requested_records(self) -> int:
        return self.movement_taps * 2 + 2

    def key_events(self) -> tuple[MarkedKeyEvent, ...]:
        events: list[MarkedKeyEvent] = []
        if self.collapse_key is not None:
            _append_taps(events, self.collapse_key, 1)
        if self.navigation_key is not None:
            _append_taps(events, self.navigation_key, self.navigation_taps)
        events.append(MarkedKeyEvent("shift", "down"))
        _append_taps(events, self.selection_key, self.selection_taps)
        events.append(MarkedKeyEvent("shift", "up"))
        return tuple(events)


@dataclass(frozen=True)
class KeyboardCaretRecipe:
    edge: CaretTargetEdge
    direction: SelectionDirection
    movement_basis: MovementBasis
    collapse_key: ArrowKey | None
    navigation_key: ArrowKey | None
    navigation_taps: int
    movement_taps: int

    @property
    def requested_records(self) -> int:
        return self.movement_taps * 2

    def key_events(self) -> tuple[MarkedKeyEvent, ...]:
        events: list[MarkedKeyEvent] = []
        if self.collapse_key is not None:
            _append_taps(events, self.collapse_key, 1)
        if self.navigation_key is not None:
            _append_taps(events, self.navigation_key, self.navigation_taps)
        return tuple(events)


class KeyboardRecipeError(ValueError):
    def __init__(
        self,
        code: str,
        *,
        status: ExecutionStatus = "unsupported",
        movement_taps: int | None = None,
        movement_basis: MovementBasis | None = None,
        direction: SelectionDirection | None = None,
    ) -> None:
        self.code = code
        self.status = status
        self.movement_taps = movement_taps
        self.movement_basis = movement_basis
        self.direction = direction
        super().__init__(code)


@dataclass(frozen=True)
class _RecipeCandidate:
    direction: SelectionDirection
    collapse_key: ArrowKey | None
    navigation_key: ArrowKey | None
    navigation_taps: int
    selection_key: ArrowKey
    selection_taps: int

    @property
    def movement_taps(self) -> int:
        return int(self.collapse_key is not None) + self.navigation_taps + self.selection_taps


def build_keyboard_selection_recipe(
    target: ResolvedTextTarget,
    max_steps: int,
    *,
    provider_positions: TextUnitPositions | None = None,
) -> KeyboardSelectionRecipe:
    """Build the least-cost deterministic horizontal selection recipe."""

    if not isinstance(max_steps, int) or isinstance(max_steps, bool):
        raise TypeError("semantic keyboard maximum steps must be an integer")
    if max_steps <= 0:
        raise ValueError("semantic keyboard maximum steps must be positive")
    _validate_raw_target(target)

    if provider_positions is None:
        positions = _estimated_positions(target)
        basis = MovementBasis.ESTIMATED
    else:
        positions = provider_positions
        basis = MovementBasis.PROVIDER
    _validate_positions_against_target(target, positions)

    starts = _navigation_starts(target, positions)
    if not starts:
        raise KeyboardRecipeError("keyboard_anchor_unavailable")

    forward = _best_candidate(
        target,
        starts,
        positions.target_start,
        positions.target_end - positions.target_start,
        SelectionDirection.FORWARD,
        "right",
    )
    backward = _best_candidate(
        target,
        starts,
        positions.target_end,
        positions.target_end - positions.target_start,
        SelectionDirection.BACKWARD,
        "left",
    )
    chosen = min(
        (forward, backward),
        key=lambda candidate: (
            candidate.movement_taps,
            0 if candidate.direction is SelectionDirection.FORWARD else 1,
        ),
    )
    if chosen.movement_taps > max_steps:
        raise KeyboardRecipeError(
            "keyboard_target_out_of_range",
            movement_taps=chosen.movement_taps,
            movement_basis=basis,
            direction=chosen.direction,
        )
    return KeyboardSelectionRecipe(
        direction=chosen.direction,
        movement_basis=basis,
        collapse_key=chosen.collapse_key,
        navigation_key=chosen.navigation_key,
        navigation_taps=chosen.navigation_taps,
        selection_key=chosen.selection_key,
        selection_taps=chosen.selection_taps,
        movement_taps=chosen.movement_taps,
    )


def build_backward_selection_recipe(
    unit_count: int,
    max_steps: int,
) -> KeyboardSelectionRecipe:
    """Select a known number of horizontal units behind a collapsed caret."""

    for name, value in (("unit_count", unit_count), ("max_steps", max_steps)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(
                f"backward selection {name} must be an integer"
            )
        if value <= 0:
            raise ValueError(
                f"backward selection {name} must be positive"
            )
    if unit_count > max_steps:
        raise KeyboardRecipeError(
            "keyboard_target_out_of_range",
            movement_taps=unit_count,
            movement_basis=MovementBasis.ESTIMATED,
            direction=SelectionDirection.BACKWARD,
        )
    return KeyboardSelectionRecipe(
        direction=SelectionDirection.BACKWARD,
        movement_basis=MovementBasis.ESTIMATED,
        collapse_key=None,
        navigation_key=None,
        navigation_taps=0,
        selection_key="left",
        selection_taps=unit_count,
        movement_taps=unit_count,
    )


def build_adjacent_space_selection_recipe(
    adjustment: BoundarySpaceAdjustment,
    max_steps: int,
) -> KeyboardSelectionRecipe:
    """Build a bounded marked-keyboard recipe around the current selection."""

    if not isinstance(adjustment, BoundarySpaceAdjustment) or not adjustment.requested:
        raise KeyboardRecipeError(
            "keyboard_space_adjustment_not_requested",
            status="precondition_failed",
        )
    if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps <= 0:
        raise ValueError("semantic keyboard maximum steps must be positive")
    left, right = adjustment.planned_counts
    selected_units = estimated_caret_units(adjustment.selection_text)
    target_units = left + selected_units + right
    collapse_left: ArrowKey | None = (
        "left" if adjustment.replacing_selection else None
    )
    collapse_right: ArrowKey | None = (
        "right" if adjustment.replacing_selection else None
    )
    candidates = (
        _RecipeCandidate(
            SelectionDirection.FORWARD,
            collapse_left,
            "left" if left else None,
            left,
            "right",
            target_units,
        ),
        _RecipeCandidate(
            SelectionDirection.BACKWARD,
            collapse_right,
            "right" if right else None,
            right,
            "left",
            target_units,
        ),
    )
    chosen = min(
        candidates,
        key=lambda candidate: (
            candidate.movement_taps,
            0 if candidate.direction is SelectionDirection.FORWARD else 1,
        ),
    )
    if chosen.movement_taps > max_steps:
        raise KeyboardRecipeError(
            "keyboard_target_out_of_range",
            movement_taps=chosen.movement_taps,
            movement_basis=MovementBasis.ESTIMATED,
            direction=chosen.direction,
        )
    return KeyboardSelectionRecipe(
        direction=chosen.direction,
        movement_basis=MovementBasis.ESTIMATED,
        collapse_key=chosen.collapse_key,
        navigation_key=chosen.navigation_key,
        navigation_taps=chosen.navigation_taps,
        selection_key=chosen.selection_key,
        selection_taps=chosen.selection_taps,
        movement_taps=chosen.movement_taps,
    )


def build_keyboard_caret_recipe(
    target: ResolvedTextTarget,
    edge: CaretTargetEdge,
    max_steps: int,
    *,
    provider_positions: TextUnitPositions | None = None,
) -> KeyboardCaretRecipe:
    """Build the least-cost deterministic horizontal caret-movement recipe."""

    if edge not in {"before", "after"}:
        raise ValueError("caret target edge must be 'before' or 'after'")
    if not isinstance(max_steps, int) or isinstance(max_steps, bool):
        raise TypeError("semantic keyboard maximum steps must be an integer")
    if max_steps <= 0:
        raise ValueError("semantic keyboard maximum steps must be positive")
    _validate_raw_target(target)

    if provider_positions is None:
        positions = _estimated_positions(target)
        basis = MovementBasis.ESTIMATED
    else:
        positions = provider_positions
        basis = MovementBasis.PROVIDER
    _validate_positions_against_target(target, positions)

    starts = _navigation_starts(target, positions)
    if not starts:
        raise KeyboardRecipeError("keyboard_anchor_unavailable")
    destination = (
        positions.target_start if edge == "before" else positions.target_end
    )
    candidates: list[_RecipeCandidate] = []
    for collapse_key, start in starts:
        delta = destination - start
        direction = (
            SelectionDirection.FORWARD
            if delta >= 0
            else SelectionDirection.BACKWARD
        )
        navigation_key: ArrowKey | None = None
        if delta < 0:
            navigation_key = "left"
        elif delta > 0:
            navigation_key = "right"
        candidates.append(
            _RecipeCandidate(
                direction,
                collapse_key,
                navigation_key,
                abs(delta),
                "right",
                0,
            )
        )
    chosen = min(
        candidates,
        key=lambda candidate: (
            candidate.movement_taps,
            0 if candidate.direction is SelectionDirection.FORWARD else 1,
            _collapse_preference(target, candidate.collapse_key),
        ),
    )
    if chosen.movement_taps > max_steps:
        raise KeyboardRecipeError(
            "keyboard_target_out_of_range",
            movement_taps=chosen.movement_taps,
            movement_basis=basis,
            direction=chosen.direction,
        )
    return KeyboardCaretRecipe(
        edge=edge,
        direction=chosen.direction,
        movement_basis=basis,
        collapse_key=chosen.collapse_key,
        navigation_key=chosen.navigation_key,
        navigation_taps=chosen.navigation_taps,
        movement_taps=chosen.movement_taps,
    )


def _validate_raw_target(target: ResolvedTextTarget) -> None:
    if not (
        0 <= target.start_offset < target.end_offset
        and 0 <= target.anchor_start_offset <= target.anchor_end_offset
    ):
        raise KeyboardRecipeError("keyboard_target_boundaries_invalid")
    if target.source_text_length > 0 and (
        target.end_offset > target.source_text_length
        or target.anchor_end_offset > target.source_text_length
    ):
        raise KeyboardRecipeError("keyboard_target_boundaries_invalid")
    if target.gap_before and target.gap_after:
        raise KeyboardRecipeError("keyboard_anchor_ambiguous")


def _estimated_positions(target: ResolvedTextTarget) -> TextUnitPositions:
    values = (
        target.estimated_target_start,
        target.estimated_target_end,
        target.estimated_anchor_start,
        target.estimated_anchor_end,
    )
    if any(value is None for value in values):
        raise KeyboardRecipeError("keyboard_navigation_units_unavailable")
    return TextUnitPositions(
        cast(int, values[0]),
        cast(int, values[1]),
        cast(int, values[2]),
        cast(int, values[3]),
    )


def _validate_positions_against_target(
    target: ResolvedTextTarget,
    positions: TextUnitPositions,
) -> None:
    if target.anchor_collapsed and positions.anchor_start != positions.anchor_end:
        raise KeyboardRecipeError("keyboard_anchor_contradictory", status="precondition_failed")
    raw_order = sorted(
        (
            (target.start_offset, positions.target_start),
            (target.end_offset, positions.target_end),
            (target.anchor_start_offset, positions.anchor_start),
            (target.anchor_end_offset, positions.anchor_end),
        )
    )
    if any(
        left[0] == right[0] and left[1] != right[1]
        for left, right in pairwise(raw_order)
    ):
        raise KeyboardRecipeError("keyboard_navigation_units_contradictory")
    if any(left[1] > right[1] for left, right in pairwise(raw_order)):
        raise KeyboardRecipeError("keyboard_navigation_units_contradictory")


def _navigation_starts(
    target: ResolvedTextTarget,
    positions: TextUnitPositions,
) -> tuple[tuple[ArrowKey | None, int], ...]:
    if target.anchor_collapsed:
        return ((None, positions.anchor_start),)
    starts: list[tuple[ArrowKey | None, int]] = []
    if not target.gap_before:
        starts.append(("left", positions.anchor_start))
    if not target.gap_after:
        starts.append(("right", positions.anchor_end))
    return tuple(starts)


def _best_candidate(
    target: ResolvedTextTarget,
    starts: tuple[tuple[ArrowKey | None, int], ...],
    destination: int,
    selection_taps: int,
    direction: SelectionDirection,
    selection_key: ArrowKey,
) -> _RecipeCandidate:
    candidates: list[_RecipeCandidate] = []
    for collapse_key, start in starts:
        delta = destination - start
        navigation_key: ArrowKey | None = None
        if delta < 0:
            navigation_key = "left"
        elif delta > 0:
            navigation_key = "right"
        candidates.append(
            _RecipeCandidate(
                direction,
                collapse_key,
                navigation_key,
                abs(delta),
                selection_key,
                selection_taps,
            )
        )
    return min(
        candidates,
        key=lambda candidate: (
            candidate.movement_taps,
            _collapse_preference(target, candidate.collapse_key),
        ),
    )


def _collapse_preference(
    target: ResolvedTextTarget,
    collapse_key: ArrowKey | None,
) -> int:
    preferred: ArrowKey | None = {
        "selection_start": "left",
        "selection_end": "right",
        "collapsed": None,
    }[target.anchor_edge]
    if collapse_key == preferred:
        return 0
    return 1 if collapse_key == "left" else 2


def _append_taps(
    events: list[MarkedKeyEvent],
    key: ArrowKey,
    count: int,
) -> None:
    for _ in range(count):
        events.append(MarkedKeyEvent(key, "down"))
        events.append(MarkedKeyEvent(key, "up"))


@dataclass(frozen=True)
class SemanticReadObservation:
    snapshot: PlatformContextSnapshot
    provider_positions: TextUnitPositions | None = None


@dataclass(frozen=True)
class KeyboardPreparation:
    kind: PreparationKind
    target: ResolvedTextTarget
    target_basis: Literal["live", "endpoint"]
    provider_positions: TextUnitPositions | None = None
    status: ExecutionStatus = "success"
    detail: str = ""


@dataclass(frozen=True)
class KeyboardObservation:
    kind: ObservationKind
    detail: str = ""


def assess_keyboard_preparation(
    endpoint_target: ResolvedTextTarget,
    expected_window: WindowRef,
    read: SemanticReadObservation,
    compare_window_refs: WindowComparator,
) -> KeyboardPreparation:
    snapshot = read.snapshot
    environment_failure = _fresh_environment_failure(
        endpoint_target,
        expected_window,
        snapshot,
        compare_window_refs,
    )
    if environment_failure is not None:
        return environment_failure
    continuity_target = endpoint_target.source == "dictation_continuity"
    if (
        not continuity_target
        and _permission_refused(snapshot)
        or continuity_target
        and _continuity_identity_unavailable(snapshot)
    ):
        return KeyboardPreparation(
            "blocked",
            endpoint_target,
            "endpoint",
            status="permission_denied",
            detail="keyboard_preparation_permission_denied",
        )

    fresh = _resolve_fresh_target(endpoint_target, snapshot)
    if continuity_target:
        lease = endpoint_target.continuity_lease
        assert lease is not None
        context = _semantic_context_snapshot(snapshot)
        adjudication = adjudicate_text_target_evidence(
            tuple(endpoint_target.text.split()),
            context,
            fresh,
            continuity_tail=lease.retained_tail,
        )
        if adjudication.evidence == "contradiction":
            return KeyboardPreparation(
                "blocked",
                endpoint_target,
                "endpoint",
                status="precondition_failed",
                detail="keyboard_continuity_overlap_contradiction",
            )
        if adjudication.evidence == "definitive_miss":
            return KeyboardPreparation(
                "blocked",
                endpoint_target,
                "endpoint",
                status="target_disappeared",
                detail="keyboard_continuity_complete_miss",
            )
        if adjudication.evidence in {
            "incomplete_left_miss",
            "context_unavailable",
        }:
            if not selection_is_reliably_collapsed(context):
                return KeyboardPreparation(
                    "blocked",
                    endpoint_target,
                    "endpoint",
                    status="precondition_failed",
                    detail="keyboard_continuity_selection_unavailable",
                )
            return KeyboardPreparation(
                "endpoint",
                endpoint_target,
                "endpoint",
                detail=(
                    "keyboard_continuity_fresh_"
                    f"{adjudication.evidence}_retained"
                ),
            )
        assert adjudication.captured_target is not None
        captured = adjudication.captured_target
        if _fresh_selection_is_target(endpoint_target, captured, snapshot):
            return KeyboardPreparation(
                "already_satisfied",
                _preserve_continuity_authority(endpoint_target, captured),
                "live",
                read.provider_positions,
                detail="semantic_selection_already_satisfied",
            )
        if not _targets_anchor_equivalent(endpoint_target, captured):
            return KeyboardPreparation(
                "blocked",
                endpoint_target,
                "endpoint",
                status="precondition_failed",
                detail="keyboard_continuity_captured_target_contradictory",
            )
        return KeyboardPreparation(
            "live",
            _preserve_continuity_authority(endpoint_target, captured),
            "live",
            read.provider_positions,
            detail="keyboard_continuity_fresh_captured_match",
        )
    if isinstance(fresh, SlotResolutionFailure):
        if fresh.reason == "context_unavailable":
            return KeyboardPreparation(
                "endpoint",
                endpoint_target,
                "endpoint",
                detail="keyboard_preparation_unavailable",
            )
        status: ExecutionStatus = (
            "target_disappeared" if fresh.reason == "text_not_found" else "precondition_failed"
        )
        return KeyboardPreparation(
            "blocked",
            endpoint_target,
            "endpoint",
            status=status,
            detail="keyboard_target_disappeared",
        )

    if _fresh_selection_is_target(endpoint_target, fresh, snapshot):
        return KeyboardPreparation(
            "already_satisfied",
            fresh,
            "live",
            read.provider_positions,
            detail="semantic_selection_already_satisfied",
        )
    if not _targets_anchor_equivalent(endpoint_target, fresh):
        return KeyboardPreparation(
            "blocked",
            endpoint_target,
            "endpoint",
            status="precondition_failed",
            detail="keyboard_anchor_contradictory",
        )
    return KeyboardPreparation(
        "live",
        fresh,
        "live",
        read.provider_positions,
        detail="keyboard_preparation_live",
    )


def assess_keyboard_caret_preparation(
    endpoint_target: ResolvedTextTarget,
    edge: CaretTargetEdge,
    expected_window: WindowRef,
    read: SemanticReadObservation,
    compare_window_refs: WindowComparator,
) -> KeyboardPreparation:
    snapshot = read.snapshot
    environment_failure = _fresh_environment_failure(
        endpoint_target,
        expected_window,
        snapshot,
        compare_window_refs,
    )
    if environment_failure is not None:
        return environment_failure
    if _permission_refused(snapshot):
        return KeyboardPreparation(
            "blocked",
            endpoint_target,
            "endpoint",
            status="permission_denied",
            detail="keyboard_caret_preparation_permission_denied",
        )

    fresh = _resolve_fresh_target(endpoint_target, snapshot)
    if isinstance(fresh, SlotResolutionFailure):
        if fresh.reason == "context_unavailable":
            return KeyboardPreparation(
                "endpoint",
                endpoint_target,
                "endpoint",
                detail="keyboard_caret_preparation_unavailable",
            )
        status: ExecutionStatus = (
            "target_disappeared"
            if fresh.reason == "text_not_found"
            else "precondition_failed"
        )
        return KeyboardPreparation(
            "blocked",
            endpoint_target,
            "endpoint",
            status=status,
            detail="keyboard_caret_target_disappeared",
        )

    if _fresh_caret_is_target(endpoint_target, fresh, snapshot, edge):
        return KeyboardPreparation(
            "already_satisfied",
            fresh,
            "live",
            read.provider_positions,
            detail="semantic_caret_already_satisfied",
        )
    if not _targets_anchor_equivalent(endpoint_target, fresh):
        return KeyboardPreparation(
            "blocked",
            endpoint_target,
            "endpoint",
            status="precondition_failed",
            detail="keyboard_caret_anchor_contradictory",
        )
    return KeyboardPreparation(
        "live",
        fresh,
        "live",
        read.provider_positions,
        detail="keyboard_caret_preparation_live",
    )


def assess_keyboard_observation(
    target: ResolvedTextTarget,
    expected_window: WindowRef,
    read: SemanticReadObservation,
    compare_window_refs: WindowComparator,
) -> KeyboardObservation:
    snapshot = read.snapshot
    active = snapshot.windows.active_window
    if active is not None:
        try:
            comparison = compare_window_refs(expected_window, active)
        except BaseException:
            return KeyboardObservation("unavailable", "observation_window_unavailable")
        if not comparison.matches or not snapshot.foreground_consistent:
            return KeyboardObservation("mismatch", "observation_environment_mismatch")
    focus = snapshot.focus
    if (
        target.focus_ref is not None
        and focus is not None
        and focus.element_ref is not None
        and focus.element_ref != target.focus_ref
    ):
        return KeyboardObservation("mismatch", "observation_focus_mismatch")
    if _permission_refused(snapshot):
        return KeyboardObservation("unavailable", "observation_permission_denied")

    selection = snapshot.selection
    if selection is None or _field_unavailable(snapshot, "selection"):
        return KeyboardObservation("unavailable", "observation_selection_unavailable")
    if selection.is_collapsed is True:
        return KeyboardObservation("mismatch", "observation_selection_collapsed")
    if selection.is_collapsed is None or selection.text_truncated or selection.text is None:
        return KeyboardObservation("unavailable", "observation_selection_incomplete")
    selected = selection.text
    surrounding = snapshot.surrounding_text
    if (
        surrounding is not None
        and not _field_unavailable(snapshot, "surrounding_text.selected")
        and surrounding.selected != selected
    ):
        return KeyboardObservation("mismatch", "observation_selected_text_mismatch")
    signature = target.signature
    if signature is None:
        return KeyboardObservation("unavailable", "observation_signature_unavailable")
    expected_target = signature.normalized_text[
        signature.normalized_target_start : signature.normalized_target_end
    ]
    if normalize_text_with_indices(selected).normalized != expected_target:
        return KeyboardObservation("mismatch", "observation_selected_text_mismatch")
    if surrounding is None or _field_unavailable(snapshot, "surrounding_text"):
        return KeyboardObservation("unavailable", "observation_context_unavailable")
    expected_before = signature.normalized_text[: signature.normalized_target_start]
    expected_after = signature.normalized_text[signature.normalized_target_end :]
    actual_before = normalize_text_with_indices(surrounding.before).normalized
    actual_after = normalize_text_with_indices(surrounding.after).normalized
    if not actual_before.endswith(expected_before) or not actual_after.startswith(
        expected_after
    ):
        return KeyboardObservation("mismatch", "observation_signature_mismatch")
    return KeyboardObservation("verified", "semantic_selection_verified")


def assess_keyboard_caret_observation(
    target: ResolvedTextTarget,
    edge: CaretTargetEdge,
    expected_window: WindowRef,
    read: SemanticReadObservation,
    compare_window_refs: WindowComparator,
) -> KeyboardObservation:
    snapshot = read.snapshot
    active = snapshot.windows.active_window
    if active is not None:
        try:
            comparison = compare_window_refs(expected_window, active)
        except BaseException:
            return KeyboardObservation("unavailable", "observation_window_unavailable")
        if not comparison.matches or not snapshot.foreground_consistent:
            return KeyboardObservation("mismatch", "observation_environment_mismatch")
    focus = snapshot.focus
    if (
        target.focus_ref is not None
        and focus is not None
        and focus.element_ref is not None
        and focus.element_ref != target.focus_ref
    ):
        return KeyboardObservation("mismatch", "observation_focus_mismatch")
    if _permission_refused(snapshot):
        return KeyboardObservation("unavailable", "observation_permission_denied")

    selection = snapshot.selection
    if selection is None or _field_unavailable(snapshot, "selection"):
        return KeyboardObservation("unavailable", "observation_selection_unavailable")
    if selection.is_collapsed is False:
        return KeyboardObservation("mismatch", "observation_caret_not_collapsed")
    if selection.is_collapsed is None:
        return KeyboardObservation("unavailable", "observation_caret_incomplete")
    if selection.text not in {None, ""}:
        return KeyboardObservation("mismatch", "observation_caret_not_collapsed")

    fresh = _resolve_fresh_target(target, snapshot)
    if isinstance(fresh, SlotResolutionFailure):
        if fresh.reason == "context_unavailable":
            return KeyboardObservation("unavailable", "observation_context_unavailable")
        return KeyboardObservation("mismatch", "observation_caret_target_mismatch")
    if not _fresh_caret_is_target(target, fresh, snapshot, edge):
        return KeyboardObservation("mismatch", "observation_caret_boundary_mismatch")
    return KeyboardObservation("verified", "semantic_caret_verified")


def _fresh_environment_failure(
    target: ResolvedTextTarget,
    expected_window: WindowRef,
    snapshot: PlatformContextSnapshot,
    compare_window_refs: WindowComparator,
) -> KeyboardPreparation | None:
    active = snapshot.windows.active_window
    if active is not None:
        try:
            comparison = compare_window_refs(expected_window, active)
        except BaseException:
            comparison = None
        if comparison is None or not comparison.matches or not snapshot.foreground_consistent:
            return KeyboardPreparation(
                "blocked",
                target,
                "endpoint",
                status="precondition_failed",
                detail="keyboard_environment_contradictory",
            )
    focus = snapshot.focus
    if (
        target.focus_ref is not None
        and focus is not None
        and focus.element_ref is not None
        and focus.element_ref != target.focus_ref
    ):
        return KeyboardPreparation(
            "blocked",
            target,
            "endpoint",
            status="precondition_failed",
            detail="keyboard_focus_contradictory",
        )
    return None


def _permission_refused(snapshot: PlatformContextSnapshot) -> bool:
    if snapshot.quality.permission_denied_fields:
        return True
    # Observe-only: password state never refuses keyboard preparation
    # (see AGENTS.md core design decision).
    return snapshot.focus is None


def _continuity_identity_unavailable(snapshot: PlatformContextSnapshot) -> bool:
    """Text permission failures may fall back, but target identity may not."""

    return snapshot.focus is None or any(
        _field_unavailable(snapshot, field)
        for field in (
            "focus",
            "focus.element_ref",
            "windows",
            "windows.active_window",
        )
    )


def _resolve_fresh_target(
    endpoint_target: ResolvedTextTarget,
    snapshot: PlatformContextSnapshot,
) -> ResolvedTextTarget | SlotResolutionFailure:
    context = _semantic_context_snapshot(snapshot)
    context_chars = max(
        1,
        len(endpoint_target.context_before),
        len(endpoint_target.context_after),
    )
    tokens = tuple(endpoint_target.text.split())
    if not tokens:
        return SlotResolutionFailure("context_unavailable", "empty endpoint target")
    return TextSlotResolver(context_chars).resolve(tokens, context)


def _semantic_context_snapshot(snapshot: PlatformContextSnapshot) -> ContextSnapshot:
    return ContextSnapshot(
        snapshot_id="semantic-read-only",
        platform=snapshot.platform,
        windows=snapshot.windows,
        focus=snapshot.focus,
        selection=snapshot.selection,
        document=snapshot.document,
        surrounding_text=snapshot.surrounding_text,
        syntax=snapshot.syntax,
        capabilities=snapshot.capabilities,
        quality=snapshot.quality,
    )


def _preserve_continuity_authority(
    endpoint: ResolvedTextTarget,
    fresh: ResolvedTextTarget,
) -> ResolvedTextTarget:
    """Use live positions while retaining the endpoint's clipped authority."""

    return replace(
        fresh,
        source="dictation_continuity",
        signature=endpoint.signature,
        evidence=endpoint.evidence,
        overlap_status=endpoint.overlap_status,
        continuity_lease=endpoint.continuity_lease,
    )


def _fresh_selection_is_target(
    endpoint: ResolvedTextTarget,
    fresh: ResolvedTextTarget,
    snapshot: PlatformContextSnapshot,
) -> bool:
    selection = snapshot.selection
    if (
        selection is None
        or selection.is_collapsed is not False
        or selection.text is None
        or selection.text_truncated
        or fresh.anchor_collapsed
        or fresh.start_offset != fresh.anchor_start_offset
        or fresh.end_offset != fresh.anchor_end_offset
    ):
        return False
    return (
        normalize_text_with_indices(selection.text).normalized
        == normalize_text_with_indices(endpoint.text).normalized
        and _signatures_equivalent(endpoint, fresh)
    )


def _fresh_caret_is_target(
    endpoint: ResolvedTextTarget,
    fresh: ResolvedTextTarget,
    snapshot: PlatformContextSnapshot,
    edge: CaretTargetEdge,
) -> bool:
    selection = snapshot.selection
    if (
        selection is None
        or selection.is_collapsed is not True
        or selection.text not in {None, ""}
    ):
        return False
    requested_boundary = fresh.start_offset if edge == "before" else fresh.end_offset
    if (
        fresh.anchor_collapsed
        and fresh.anchor_start_offset == requested_boundary
        and fresh.anchor_end_offset == requested_boundary
        and _signatures_equivalent(endpoint, fresh)
    ):
        return True

    signature = endpoint.signature
    surrounding = snapshot.surrounding_text
    if (
        signature is None
        or surrounding is None
        or _field_unavailable(snapshot, "surrounding_text")
    ):
        return False
    normalized_boundary = (
        signature.normalized_target_start
        if edge == "before"
        else signature.normalized_target_end
    )
    expected_before = signature.normalized_text[:normalized_boundary]
    expected_after = signature.normalized_text[normalized_boundary:]
    actual_before = normalize_text_with_indices(surrounding.before).normalized
    actual_after = normalize_text_with_indices(surrounding.after).normalized
    return actual_before.endswith(expected_before) and actual_after.startswith(
        expected_after
    )


def _targets_anchor_equivalent(
    endpoint: ResolvedTextTarget,
    fresh: ResolvedTextTarget,
) -> bool:
    if not _signatures_equivalent(endpoint, fresh):
        return False
    if (
        endpoint.anchor_collapsed != fresh.anchor_collapsed
        or endpoint.gap_before != fresh.gap_before
        or endpoint.gap_after != fresh.gap_after
        or endpoint.anchor_edge != fresh.anchor_edge
    ):
        return False
    endpoint_positions = _optional_positions(endpoint)
    fresh_positions = _optional_positions(fresh)
    if endpoint_positions is None or fresh_positions is None:
        return False
    return _relative_positions(endpoint_positions) == _relative_positions(fresh_positions)


def _signatures_equivalent(
    endpoint: ResolvedTextTarget,
    fresh: ResolvedTextTarget,
) -> bool:
    left = endpoint.signature
    right = fresh.signature
    if left is None or right is None:
        return False
    if endpoint.source != "dictation_continuity":
        return (
            left.normalized_text == right.normalized_text
            and left.normalized_target_start == right.normalized_target_start
            and left.normalized_target_end == right.normalized_target_end
        )

    endpoint_left = left.normalized_text[: left.normalized_target_start]
    endpoint_target_text = left.normalized_text[
        left.normalized_target_start : left.normalized_target_end
    ]
    endpoint_right = left.normalized_text[left.normalized_target_end :]
    fresh_left = right.normalized_text[: right.normalized_target_start]
    fresh_target_text = right.normalized_text[
        right.normalized_target_start : right.normalized_target_end
    ]
    fresh_right = right.normalized_text[right.normalized_target_end :]
    left_matches = (
        fresh_left == endpoint_left
        if left.left_complete
        else fresh_left.endswith(endpoint_left)
    )
    right_matches = (
        fresh_right == endpoint_right
        if left.right_complete
        else fresh_right.startswith(endpoint_right)
    )
    return (
        endpoint_target_text == fresh_target_text
        and left_matches
        and right_matches
    )


def _optional_positions(target: ResolvedTextTarget) -> TextUnitPositions | None:
    try:
        return _estimated_positions(target)
    except KeyboardRecipeError:
        return None


def _relative_positions(positions: TextUnitPositions) -> tuple[int, int, int]:
    return (
        positions.target_start - positions.anchor_start,
        positions.target_end - positions.anchor_start,
        positions.anchor_end - positions.anchor_start,
    )


def _field_unavailable(snapshot: PlatformContextSnapshot, field: str) -> bool:
    marked = (
        *snapshot.quality.unavailable_fields,
        *snapshot.quality.permission_denied_fields,
    )
    return any(value == field or field.startswith(f"{value}.") for value in marked)


class WorkerThread(Protocol):
    def start(self) -> None: ...


ReadOnlyWork: TypeAlias = Callable[[float], _T]
WorkerThreadFactory: TypeAlias = Callable[[Callable[[], None]], WorkerThread]
WaitForPublication: TypeAlias = Callable[[threading.Event, float], bool]


@dataclass(frozen=True)
class ReadOnlyRunOutcome(Generic[_T]):
    status: ReadOnlyStatus
    value: _T | None = None
    details: str = ""


class _ReadOnlyState(Generic[_T]):
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.published = threading.Event()
        self.value: _T | None = None
        self.error: str = ""
        self.completed_at: float | None = None
        self.abandoned = False


class ReadOnlySemanticRunner:
    """Bounded disposable runner whose work closure has no input capability."""

    def __init__(
        self,
        *,
        monotonic: Callable[[], float] = time.monotonic,
        thread_factory: WorkerThreadFactory | None = None,
        wait_for_publication: WaitForPublication | None = None,
        wait_slice_seconds: float = _WAIT_SLICE_SECONDS,
    ) -> None:
        if wait_slice_seconds <= 0 or wait_slice_seconds > _WAIT_SLICE_SECONDS:
            raise ValueError("read-only wait slices must be in (0, 0.05] seconds")
        self._monotonic = monotonic
        self._thread_factory = thread_factory or _daemon_thread
        self._wait_for_publication = wait_for_publication or _wait_on_event
        self._wait_slice_seconds = wait_slice_seconds
        self._count_lock = threading.Lock()
        self._ignored_late_publications = 0

    @property
    def ignored_late_publications(self) -> int:
        with self._count_lock:
            return self._ignored_late_publications

    def run_until(
        self,
        work: ReadOnlyWork[_T],
        *,
        deadline_monotonic: float,
        cancel: threading.Event | None = None,
    ) -> ReadOnlyRunOutcome[_T]:
        if cancel is not None and cancel.is_set():
            return ReadOnlyRunOutcome("cancelled", details="read_only_cancelled")
        state: _ReadOnlyState[_T] = _ReadOnlyState()

        def worker_main() -> None:
            try:
                value = work(deadline_monotonic)
                error = ""
            except BaseException as caught:
                value = None
                error = _bounded_detail(f"read_only_failed:{type(caught).__name__}")
                _clear_exception_references(caught)
            completed_at = self._monotonic()
            with state.lock:
                if state.abandoned:
                    with self._count_lock:
                        self._ignored_late_publications += 1
                    return
                state.value = value
                state.error = error
                state.completed_at = completed_at
                state.published.set()

        try:
            worker = self._thread_factory(worker_main)
            worker.start()
        except BaseException as caught:
            detail = _bounded_detail(f"read_only_start_failed:{type(caught).__name__}")
            _clear_exception_references(caught)
            return ReadOnlyRunOutcome("failed", details=detail)

        while True:
            observed_at = self._monotonic()
            with state.lock:
                if state.completed_at is not None:
                    if state.completed_at > deadline_monotonic:
                        return ReadOnlyRunOutcome("deadline", details="read_only_deadline")
                    if state.error:
                        return ReadOnlyRunOutcome("failed", details=state.error)
                    return ReadOnlyRunOutcome("completed", state.value)
                if cancel is not None and cancel.is_set():
                    state.abandoned = True
                    return ReadOnlyRunOutcome("cancelled", details="read_only_cancelled")
                if observed_at >= deadline_monotonic:
                    state.abandoned = True
                    return ReadOnlyRunOutcome("deadline", details="read_only_deadline")
            remaining = max(0.0, deadline_monotonic - observed_at)
            wait_seconds = min(self._wait_slice_seconds, remaining)
            if wait_seconds > 0:
                self._wait_for_publication(state.published, wait_seconds)


def _daemon_thread(target: Callable[[], None]) -> threading.Thread:
    return threading.Thread(
        target=target,
        name="voice-muffin-semantic-read-only",
        daemon=True,
    )


def _wait_on_event(event: threading.Event, timeout: float) -> bool:
    return event.wait(timeout)


def _bounded_detail(value: str) -> str:
    return " ".join(value.split())[:_DETAIL_MAX_CHARS]


def _clear_exception_references(error: BaseException) -> None:
    error.__traceback__ = None
    error.__context__ = None
    error.__cause__ = None


__all__ = [
    "KeyboardCaretRecipe",
    "KeyboardObservation",
    "KeyboardPreparation",
    "KeyboardRecipeError",
    "KeyboardSelectionRecipe",
    "MovementBasis",
    "ReadOnlyRunOutcome",
    "ReadOnlySemanticRunner",
    "SelectionDirection",
    "SemanticReadObservation",
    "TextUnitPositions",
    "assess_keyboard_caret_observation",
    "assess_keyboard_caret_preparation",
    "assess_keyboard_observation",
    "assess_keyboard_preparation",
    "build_adjacent_space_selection_recipe",
    "build_backward_selection_recipe",
    "build_keyboard_caret_recipe",
    "build_keyboard_selection_recipe",
]
