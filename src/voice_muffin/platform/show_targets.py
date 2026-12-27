# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, TypeAlias, runtime_checkable

from voice_muffin.context.model import ElementRef, Rect, WindowRef
from voice_muffin.core.config import SHOW_MAX_TARGETS_LIMIT, ContextConfig, ShowConfig
from voice_muffin.core.show_numbers import show_target_numbers

InputObservationStatus: TypeAlias = Literal[
    "ready",
    "unavailable",
    "stopped",
    "failed",
]
ShowCaptureStage: TypeAlias = Literal["foreground", "final"]
ShowTargetValidation: TypeAlias = Literal[
    "valid",
    "owner_mismatch",
    "element_mismatch",
    "unavailable",
]
GenerationSampler: TypeAlias = Callable[[], int]
MonotonicClock: TypeAlias = Callable[[], float]
ExcludedWindow: TypeAlias = int | WindowRef


class InputObservationSource(Protocol):
    """Read-only native-input evidence used to qualify one target capture."""

    def generation(self) -> int: ...

    def counts(self) -> Mapping[str, int]: ...

    def is_running(self) -> bool: ...


@dataclass(frozen=True, order=True)
class PhysicalPoint:
    """One point in physical virtual-screen pixel coordinates."""

    x: int
    y: int

    def __post_init__(self) -> None:
        for name in ("x", "y"):
            if not isinstance(getattr(self, name), int) or isinstance(
                getattr(self, name), bool
            ):
                raise TypeError(f"physical point {name} must be an integer")


@dataclass(frozen=True)
class ShowTarget:
    """Immutable, numbered evidence for one captured physical click target."""

    number: int
    window_ref: WindowRef
    element_ref: ElementRef
    control_type_id: int
    control_type_name: str
    rect: Rect
    visible_rect: Rect
    click_point: PhysicalPoint
    window_rank: int
    uia_preorder_index: int

    def __post_init__(self) -> None:
        _require_nonnegative_int("show target number", self.number, positive=True)
        if not isinstance(self.window_ref, WindowRef):
            raise TypeError("show target window_ref must be a WindowRef")
        if not isinstance(self.element_ref, ElementRef):
            raise TypeError("show target element_ref must be an ElementRef")
        _require_nonnegative_int(
            "show target control_type_id",
            self.control_type_id,
            positive=True,
        )
        if not isinstance(self.control_type_name, str) or not self.control_type_name:
            raise ValueError("show target control_type_name must not be empty")
        for name in ("rect", "visible_rect"):
            value = getattr(self, name)
            if not isinstance(value, Rect):
                raise TypeError(f"show target {name} must be a Rect")
            if value.width <= 0 or value.height <= 0:
                raise ValueError(f"show target {name} must have positive dimensions")
        if not isinstance(self.click_point, PhysicalPoint):
            raise TypeError("show target click_point must be a PhysicalPoint")
        if not point_in_rect(self.click_point, self.visible_rect):
            raise ValueError("show target click_point must be inside visible_rect")
        _require_nonnegative_int("show target window_rank", self.window_rank)
        _require_nonnegative_int(
            "show target uia_preorder_index",
            self.uia_preorder_index,
        )


@dataclass(frozen=True)
class ShowTargetCapture:
    """Bounded immutable evidence from one visible-target discovery attempt."""

    targets: tuple[ShowTarget, ...] = ()
    foreground_window: WindowRef | None = None
    considered_window_count: int = 0
    captured_window_count: int = 0
    candidates_seen: int = 0
    omitted_disabled: int = 0
    omitted_geometry: int = 0
    omitted_occluded: int = 0
    omitted_hit_test: int = 0
    truncated: bool = False
    capture_ms: float = 0.0
    captured_at_monotonic: float = 0.0
    environment_generation: int = 0
    input_observation_status: InputObservationStatus = "unavailable"
    input_counts: tuple[tuple[str, int], ...] = ()
    diagnostics: tuple[str, ...] = ()
    capture_stage: ShowCaptureStage = "final"

    def __post_init__(self) -> None:
        if not isinstance(self.targets, tuple):
            raise TypeError("show target capture targets must be a tuple")
        if any(not isinstance(target, ShowTarget) for target in self.targets):
            raise TypeError("show target capture targets must contain ShowTarget values")
        if tuple(target.number for target in self.targets) != show_target_numbers(
            len(self.targets)
        ):
            raise ValueError("show target capture numbers must follow zero-free order")
        if self.foreground_window is not None and not isinstance(
            self.foreground_window,
            WindowRef,
        ):
            raise TypeError("show target capture foreground_window must be a WindowRef")
        for name in (
            "considered_window_count",
            "captured_window_count",
            "candidates_seen",
            "omitted_disabled",
            "omitted_geometry",
            "omitted_occluded",
            "omitted_hit_test",
            "environment_generation",
        ):
            _require_nonnegative_int(f"show target capture {name}", getattr(self, name))
        if self.captured_window_count > self.considered_window_count:
            raise ValueError("captured window count cannot exceed considered window count")
        if not isinstance(self.truncated, bool):
            raise TypeError("show target capture truncated must be a boolean")
        for name in ("capture_ms", "captured_at_monotonic"):
            value = getattr(self, name)
            if not isinstance(value, int | float) or isinstance(value, bool) or value < 0:
                raise ValueError(f"show target capture {name} must be non-negative")
        if self.input_observation_status not in {
            "ready",
            "unavailable",
            "stopped",
            "failed",
        }:
            raise ValueError(
                "unsupported input observation status: "
                f"{self.input_observation_status!r}"
            )
        if not isinstance(self.input_counts, tuple):
            raise TypeError("show target capture input_counts must be a tuple")
        for name, count in self.input_counts:
            if not isinstance(name, str) or not name:
                raise ValueError("input count names must not be empty")
            _require_nonnegative_int(f"input count {name}", count)
        if self.input_observation_status != "ready" and self.input_counts:
            raise ValueError("non-ready input evidence cannot retain native counts")
        if not isinstance(self.diagnostics, tuple) or any(
            not isinstance(value, str) for value in self.diagnostics
        ):
            raise TypeError("show target capture diagnostics must be strings in a tuple")
        if self.capture_stage not in {"foreground", "final"}:
            raise ValueError(
                f"unsupported Show capture stage: {self.capture_stage!r}"
            )


class ShowTargetEnumerator(Protocol):
    @property
    def available(self) -> bool: ...

    def enumerate(
        self,
        max_targets: int,
        deadline_monotonic: float,
        excluded_windows: Sequence[ExcludedWindow] = (),
    ) -> ShowTargetCapture: ...


class ProgressiveShowTargetCapture(Protocol):
    """One cancellable capture with an optional stable foreground prefix."""

    @property
    def started_at_monotonic(self) -> float: ...

    @property
    def deadline_monotonic(self) -> float: ...

    @property
    def final_done(self) -> bool: ...

    def wait_foreground(self) -> ShowTargetCapture | None: ...

    def final_result(self) -> ShowTargetCapture: ...

    def add_done_callback(self, callback: Callable[[], None]) -> None: ...

    def cancel(self) -> None: ...


@runtime_checkable
class ProgressiveShowTargetEnumerator(Protocol):
    """Optional extension used when a platform can publish a stable prefix."""

    def begin_enumeration(
        self,
        max_targets: int,
        deadline_monotonic: float,
        excluded_windows: Sequence[ExcludedWindow] = (),
    ) -> ProgressiveShowTargetCapture: ...


class ShowTargetValidator(Protocol):
    def validate(
        self,
        target: ShowTarget,
        excluded_windows: Sequence[ExcludedWindow] = (),
    ) -> ShowTargetValidation: ...


@dataclass(frozen=True)
class InputEvidence:
    environment_generation: int
    status: InputObservationStatus
    counts: tuple[tuple[str, int], ...]
    diagnostics: tuple[str, ...]


class InputEvidenceSampler:
    """Sample generation and native counts around a bounded capture."""

    def __init__(
        self,
        generation_sampler: GenerationSampler | None,
        input_source: InputObservationSource | None,
    ) -> None:
        self._generation_sampler = generation_sampler
        self._input_source = input_source

    def before_capture(self) -> InputEvidence:
        return self._sample("before")

    def after_capture(self, before: InputEvidence) -> InputEvidence:
        after = self._sample("after")
        if before.status != "ready":
            return before
        if after.status != "ready":
            return after
        diagnostics = list(after.diagnostics)
        if (
            before.environment_generation != after.environment_generation
            or before.counts != after.counts
        ):
            diagnostics.append("input_observation_changed_during_capture")
        return InputEvidence(
            after.environment_generation,
            "ready",
            after.counts,
            tuple(diagnostics),
        )

    def _sample(self, phase: str) -> InputEvidence:
        generation, generation_diagnostic = _sample_generation(
            self._generation_sampler,
            phase,
        )
        diagnostics = [generation_diagnostic] if generation_diagnostic else []
        if generation_diagnostic.startswith("input_generation_failed"):
            return InputEvidence(generation, "failed", (), tuple(diagnostics))
        source = self._input_source
        if source is None:
            diagnostics.append("input_observation_unavailable:no_source")
            return InputEvidence(generation, "unavailable", (), tuple(diagnostics))
        try:
            if not source.is_running():
                diagnostics.append(f"input_observation_stopped:{phase}")
                return InputEvidence(generation, "stopped", (), tuple(diagnostics))
            raw_counts = source.counts()
            if not source.is_running():
                diagnostics.append(f"input_observation_stopped:{phase}")
                return InputEvidence(generation, "stopped", (), tuple(diagnostics))
            counts = _normalize_input_counts(raw_counts)
        except Exception as error:
            diagnostics.append(
                _bounded_diagnostic(
                    f"input_observation_failed:{phase}:{type(error).__name__}:{error}"
                )
            )
            return InputEvidence(generation, "failed", (), tuple(diagnostics))
        if generation_diagnostic:
            return InputEvidence(generation, "failed", (), tuple(diagnostics))
        return InputEvidence(generation, "ready", counts, tuple(diagnostics))


class UnavailableShowTargetEnumerator:
    """Cross-platform null service that still reports input-source evidence."""

    def __init__(
        self,
        diagnostic: str = "show_target_enumeration_unavailable",
        *,
        generation_sampler: GenerationSampler | None = None,
        input_source: InputObservationSource | None = None,
        monotonic: MonotonicClock = time.monotonic,
    ) -> None:
        self._diagnostic = diagnostic
        self._evidence = InputEvidenceSampler(generation_sampler, input_source)
        self._monotonic = monotonic

    @property
    def available(self) -> bool:
        return False

    def enumerate(
        self,
        max_targets: int,
        deadline_monotonic: float,
        excluded_windows: Sequence[ExcludedWindow] = (),
    ) -> ShowTargetCapture:
        _validate_enumeration_request(max_targets, deadline_monotonic)
        del excluded_windows
        started = self._monotonic()
        before = self._evidence.before_capture()
        evidence = self._evidence.after_capture(before)
        captured_at = self._monotonic()
        return ShowTargetCapture(
            capture_ms=max(0.0, (captured_at - started) * 1000),
            captured_at_monotonic=max(0.0, captured_at),
            environment_generation=evidence.environment_generation,
            input_observation_status=evidence.status,
            input_counts=evidence.counts,
            diagnostics=tuple(
                dict.fromkeys((self._diagnostic, *evidence.diagnostics))
            ),
        )


class UnavailableShowTargetValidator:
    def validate(
        self,
        target: ShowTarget,
        excluded_windows: Sequence[ExcludedWindow] = (),
    ) -> ShowTargetValidation:
        del target, excluded_windows
        return "unavailable"


def create_show_target_enumerator(
    show_config: ShowConfig | None = None,
    context_config: ContextConfig | None = None,
    *,
    generation_sampler: GenerationSampler | None = None,
    input_source: InputObservationSource | None = None,
    monotonic: MonotonicClock = time.monotonic,
) -> ShowTargetEnumerator:
    """Create the platform service without importing Windows modules elsewhere."""

    show_config = show_config or ShowConfig()
    context_config = context_config or ContextConfig()
    if not show_config.enabled:
        return UnavailableShowTargetEnumerator(
            "show_target_enumeration_disabled",
            generation_sampler=generation_sampler,
            input_source=input_source,
            monotonic=monotonic,
        )
    if sys.platform != "win32":
        return UnavailableShowTargetEnumerator(
            f"show_target_enumeration_unavailable:platform={sys.platform}",
            generation_sampler=generation_sampler,
            input_source=input_source,
            monotonic=monotonic,
        )
    try:
        from voice_muffin.platform.windows.show_targets import (
            create_windows_show_target_enumerator,
        )

        return create_windows_show_target_enumerator(
            show_config,
            context_config,
            generation_sampler=generation_sampler,
            input_source=input_source,
            monotonic=monotonic,
        )
    except Exception as error:
        return UnavailableShowTargetEnumerator(
            _bounded_diagnostic(
                "show_target_enumeration_construction_failed:"
                f"{type(error).__name__}:{error}"
            ),
            generation_sampler=generation_sampler,
            input_source=input_source,
            monotonic=monotonic,
        )


def intersect_rect(left: Rect, right: Rect) -> Rect | None:
    """Return the positive-area intersection of two half-open pixel rectangles."""

    left_x2, left_y2 = _rect_end(left)
    right_x2, right_y2 = _rect_end(right)
    x1 = max(left.x, right.x)
    y1 = max(left.y, right.y)
    x2 = min(left_x2, right_x2)
    y2 = min(left_y2, right_y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return Rect(x1, y1, x2 - x1, y2 - y1)


def subtract_rect(rect: Rect, occluder: Rect) -> tuple[Rect, ...]:
    """Subtract one rectangle into deterministic, non-overlapping fragments."""

    overlap = intersect_rect(rect, occluder)
    if overlap is None:
        return (rect,) if rect.width > 0 and rect.height > 0 else ()
    rect_right, rect_bottom = _rect_end(rect)
    overlap_right, overlap_bottom = _rect_end(overlap)
    fragments = (
        Rect(rect.x, rect.y, rect.width, overlap.y - rect.y),
        Rect(rect.x, overlap_bottom, rect.width, rect_bottom - overlap_bottom),
        Rect(rect.x, overlap.y, overlap.x - rect.x, overlap.height),
        Rect(overlap_right, overlap.y, rect_right - overlap_right, overlap.height),
    )
    return tuple(fragment for fragment in fragments if _rect_has_area(fragment))


def subtract_rects(rect: Rect, occluders: Sequence[Rect]) -> tuple[Rect, ...]:
    fragments: tuple[Rect, ...] = (rect,) if _rect_has_area(rect) else ()
    for occluder in occluders:
        fragments = tuple(
            child
            for fragment in fragments
            for child in subtract_rect(fragment, occluder)
        )
        if not fragments:
            break
    return order_visible_fragments(fragments)


def order_visible_fragments(fragments: Sequence[Rect]) -> tuple[Rect, ...]:
    """Choose large exposed regions first with stable spatial tie breakers."""

    return tuple(
        sorted(
            (fragment for fragment in fragments if _rect_has_area(fragment)),
            key=lambda value: (
                -(value.width * value.height),
                value.y,
                value.x,
                value.y + value.height,
                value.x + value.width,
            ),
        )
    )


def sample_rect_points(rect: Rect) -> tuple[PhysicalPoint, ...]:
    """Return center, inset corners, then edge centers without duplicates."""

    if not _rect_has_area(rect):
        return ()
    left = rect.x
    top = rect.y
    right = rect.x + rect.width - 1
    bottom = rect.y + rect.height - 1
    center_x = rect.x + rect.width // 2
    center_y = rect.y + rect.height // 2
    inset_x = 1 if rect.width > 2 else 0
    inset_y = 1 if rect.height > 2 else 0
    candidates = (
        PhysicalPoint(center_x, center_y),
        PhysicalPoint(left + inset_x, top + inset_y),
        PhysicalPoint(right - inset_x, top + inset_y),
        PhysicalPoint(left + inset_x, bottom - inset_y),
        PhysicalPoint(right - inset_x, bottom - inset_y),
        PhysicalPoint(center_x, top),
        PhysicalPoint(right, center_y),
        PhysicalPoint(center_x, bottom),
        PhysicalPoint(left, center_y),
    )
    return tuple(dict.fromkeys(candidates))


def point_in_rect(point: PhysicalPoint, rect: Rect) -> bool:
    return (
        rect.width > 0
        and rect.height > 0
        and rect.x <= point.x < rect.x + rect.width
        and rect.y <= point.y < rect.y + rect.height
    )


def excluded_window_handles(
    excluded_windows: Sequence[ExcludedWindow],
) -> frozenset[int]:
    """Normalize explicit HWNDs and Windows WindowRefs into one handle set."""

    handles: set[int] = set()
    for value in excluded_windows:
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            handles.add(value)
            continue
        if not isinstance(value, WindowRef) or value.backend != "windows":
            continue
        head, separator, _tail = value.opaque_id.partition(":")
        if not separator:
            continue
        try:
            hwnd = int(head, 10)
        except ValueError:
            continue
        if hwnd > 0:
            handles.add(hwnd)
    return frozenset(handles)


def _sample_generation(
    sampler: GenerationSampler | None,
    phase: str,
) -> tuple[int, str]:
    if sampler is None:
        return 0, "input_generation_unavailable:no_sampler"
    try:
        generation = sampler()
    except Exception as error:
        return 0, _bounded_diagnostic(
            f"input_generation_failed:{phase}:{type(error).__name__}:{error}"
        )
    if (
        not isinstance(generation, int)
        or isinstance(generation, bool)
        or generation < 0
    ):
        return 0, f"input_generation_failed:{phase}:invalid_value"
    return generation, ""


def _normalize_input_counts(
    raw_counts: Mapping[str, int],
) -> tuple[tuple[str, int], ...]:
    if not isinstance(raw_counts, Mapping):
        raise TypeError("native input counts must be a mapping")
    normalized: list[tuple[str, int]] = []
    for name, count in raw_counts.items():
        if not isinstance(name, str) or not name:
            raise ValueError("native input count name must not be empty")
        _require_nonnegative_int(f"native input count {name}", count)
        normalized.append((name, count))
    return tuple(sorted(normalized))


def _validate_enumeration_request(
    max_targets: int,
    deadline_monotonic: float,
) -> None:
    _require_nonnegative_int("max_targets", max_targets, positive=True)
    if max_targets > SHOW_MAX_TARGETS_LIMIT:
        raise ValueError(
            "max_targets exceeds the reviewed maximum of "
            f"{SHOW_MAX_TARGETS_LIMIT}"
        )
    if not isinstance(deadline_monotonic, int | float) or isinstance(
        deadline_monotonic,
        bool,
    ):
        raise TypeError("deadline_monotonic must be numeric")


def _require_nonnegative_int(name: str, value: object, *, positive: bool = False) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    if value < (1 if positive else 0):
        qualifier = "positive" if positive else "non-negative"
        raise ValueError(f"{name} must be {qualifier}")


def _rect_end(rect: Rect) -> tuple[int, int]:
    return rect.x + rect.width, rect.y + rect.height


def _rect_has_area(rect: Rect) -> bool:
    return rect.width > 0 and rect.height > 0


def _bounded_diagnostic(value: str) -> str:
    return " ".join(value.split())[:512]


__all__ = [
    "ExcludedWindow",
    "GenerationSampler",
    "InputEvidence",
    "InputEvidenceSampler",
    "InputObservationSource",
    "InputObservationStatus",
    "MonotonicClock",
    "PhysicalPoint",
    "ProgressiveShowTargetCapture",
    "ProgressiveShowTargetEnumerator",
    "ShowCaptureStage",
    "ShowTarget",
    "ShowTargetCapture",
    "ShowTargetEnumerator",
    "ShowTargetValidation",
    "ShowTargetValidator",
    "UnavailableShowTargetEnumerator",
    "UnavailableShowTargetValidator",
    "create_show_target_enumerator",
    "excluded_window_handles",
    "intersect_rect",
    "order_visible_fragments",
    "point_in_rect",
    "sample_rect_points",
    "subtract_rect",
    "subtract_rects",
]
