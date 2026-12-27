# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Fresh, bounded screen geometry for correction-popup placement."""

from __future__ import annotations

import math
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol, TypeAlias

from voice_muffin.context.model import ElementRef, Rect, WindowRef
from voice_muffin.core.config import ContextConfig

CaretAnchorSource: TypeAlias = Literal[
    "text_pattern2",
    "text_selection",
    "gui_thread",
    "focused_element",
    "focused_window",
    "foreground_window",
    "explicit",
]
CaretAnchorStatus: TypeAlias = Literal["available", "unavailable", "target_changed"]
AnchorAttemptStatus: TypeAlias = Literal[
    "accepted",
    "unavailable",
    "invalid",
    "timeout",
    "skipped",
]

CARET_ANCHOR_SOURCES: tuple[CaretAnchorSource, ...] = (
    "text_pattern2",
    "text_selection",
    "gui_thread",
    "focused_element",
    "focused_window",
    "foreground_window",
)
_ALL_ANCHOR_SOURCES = frozenset((*CARET_ANCHOR_SOURCES, "explicit"))


@dataclass(frozen=True)
class CaretAnchor:
    """A positive physical-pixel placement rectangle and its true source."""

    rect: Rect
    source: CaretAnchorSource

    def __post_init__(self) -> None:
        _validate_rect(self.rect, field="caret anchor")
        if self.source not in _ALL_ANCHOR_SOURCES:
            raise ValueError(f"unsupported caret anchor source: {self.source!r}")


@dataclass(frozen=True)
class AnchorAttempt:
    """Bounded evidence for one member of the ordered anchor chain."""

    source: CaretAnchorSource
    status: AnchorAttemptStatus
    reason: str
    elapsed_ms: float = 0.0
    budget_ms: int = 0
    detail: str = ""
    last_operation: str = ""
    completed_calls: int = 0
    worker_generation: int | None = None

    def __post_init__(self) -> None:
        if self.source not in CARET_ANCHOR_SOURCES:
            raise ValueError(f"unsupported provider anchor source: {self.source!r}")
        if self.status not in {
            "accepted",
            "unavailable",
            "invalid",
            "timeout",
            "skipped",
        }:
            raise ValueError(f"unsupported anchor attempt status: {self.status!r}")
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("anchor attempt reason must not be empty")
        if not isinstance(self.detail, str) or not isinstance(self.last_operation, str):
            raise TypeError("anchor attempt detail and last_operation must be text")
        if (
            not isinstance(self.elapsed_ms, int | float)
            or isinstance(self.elapsed_ms, bool)
            or not math.isfinite(self.elapsed_ms)
            or self.elapsed_ms < 0
        ):
            raise ValueError("anchor attempt elapsed_ms must be finite and non-negative")
        for name in ("budget_ms", "completed_calls"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"anchor attempt {name} must be a non-negative integer")
        if self.worker_generation is not None and (
            not isinstance(self.worker_generation, int)
            or isinstance(self.worker_generation, bool)
            or self.worker_generation <= 0
        ):
            raise ValueError("anchor attempt worker_generation must be positive or None")


@dataclass(frozen=True)
class CaretAnchorObservation:
    """One fresh observation, including every ordered attempt."""

    status: CaretAnchorStatus
    anchor: CaretAnchor | None
    window_ref: WindowRef | None
    element_ref: ElementRef | None
    attempts: tuple[AnchorAttempt, ...]
    observed_at_monotonic: float
    elapsed_ms: float

    def __post_init__(self) -> None:
        if self.status not in {"available", "unavailable", "target_changed"}:
            raise ValueError(f"unsupported caret observation status: {self.status!r}")
        if self.status == "available" and self.anchor is None:
            raise ValueError("an available caret observation requires an anchor")
        if self.status != "available" and self.anchor is not None:
            raise ValueError("an unavailable/changed observation cannot publish an anchor")
        if (
            self.anchor is not None
            and self.anchor.source == "explicit"
            and (self.window_ref is not None or self.element_ref is not None)
        ):
            # Explicit anchors belong to devtool fixture observations, never providers.
            raise ValueError("an explicit anchor cannot claim a target identity")
        if self.window_ref is not None and not isinstance(self.window_ref, WindowRef):
            raise TypeError("caret observation window_ref must be a WindowRef or None")
        if self.element_ref is not None and not isinstance(self.element_ref, ElementRef):
            raise TypeError("caret observation element_ref must be an ElementRef or None")
        if not isinstance(self.attempts, tuple) or not all(
            isinstance(attempt, AnchorAttempt) for attempt in self.attempts
        ):
            raise TypeError("caret observation attempts must be an AnchorAttempt tuple")
        for name in ("observed_at_monotonic", "elapsed_ms"):
            value = getattr(self, name)
            if (
                not isinstance(value, int | float)
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"caret observation {name} must be finite and non-negative")


@dataclass(frozen=True)
class CaretAnchorDiagnostics:
    """Provider recovery state without exposing apartment-owned objects."""

    available: bool
    stopped: bool = False
    worker_generation: int | None = None
    worker_replacements: int = 0
    busy_workers: int = 0
    late_results_discarded: int = 0
    observations: int = 0
    last_error: str = ""

    def __post_init__(self) -> None:
        if type(self.available) is not bool or type(self.stopped) is not bool:
            raise TypeError("caret diagnostics availability flags must be booleans")
        if self.worker_generation is not None and (
            type(self.worker_generation) is not int or self.worker_generation <= 0
        ):
            raise ValueError("caret diagnostics worker_generation must be positive or None")
        for name in (
            "worker_replacements",
            "busy_workers",
            "late_results_discarded",
            "observations",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"caret diagnostics {name} must be non-negative")
        if not isinstance(self.last_error, str):
            raise TypeError("caret diagnostics last_error must be text")


class CaretAnchorProvider(Protocol):
    """Session-owned provider for fresh screen anchors."""

    def observe(
        self,
        expected_window: WindowRef | None = None,
    ) -> CaretAnchorObservation: ...

    def diagnostics(self) -> CaretAnchorDiagnostics: ...

    def stop(self, deadline_monotonic: float) -> bool: ...


class UnavailableCaretAnchorProvider:
    """Import-safe fallback used outside live Windows sessions."""

    def __init__(
        self,
        diagnostic: str = "caret_anchor_provider_unavailable",
        *,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(diagnostic, str) or not diagnostic:
            raise ValueError("caret provider diagnostic must not be empty")
        self._diagnostic = _bounded_detail(diagnostic)
        self._monotonic = monotonic
        self._stopped = False

    def observe(
        self,
        expected_window: WindowRef | None = None,
    ) -> CaretAnchorObservation:
        del expected_window
        now = max(0.0, self._monotonic())
        attempts = tuple(
            AnchorAttempt(source, "skipped", "provider_unavailable", detail=self._diagnostic)
            for source in CARET_ANCHOR_SOURCES
        )
        return CaretAnchorObservation(
            "unavailable",
            None,
            None,
            None,
            attempts,
            now,
            0.0,
        )

    def diagnostics(self) -> CaretAnchorDiagnostics:
        return CaretAnchorDiagnostics(
            False,
            stopped=self._stopped,
            last_error=self._diagnostic,
        )

    def stop(self, deadline_monotonic: float) -> bool:
        _validate_deadline(deadline_monotonic)
        self._stopped = True
        return True


def explicit_caret_observation(
    rect: Rect,
    *,
    monotonic: Callable[[], float] = time.monotonic,
) -> CaretAnchorObservation:
    """Build the devtool-only observation used for deterministic popup checks."""

    anchor = CaretAnchor(rect, "explicit")
    now = max(0.0, monotonic())
    return CaretAnchorObservation("available", anchor, None, None, (), now, 0.0)


def create_caret_anchor_provider(
    context_config: ContextConfig | None = None,
    *,
    live: bool = True,
    monotonic: Callable[[], float] = time.monotonic,
) -> CaretAnchorProvider:
    """Create the Windows provider lazily so Linux imports never load COM/Win32."""

    selected = context_config or ContextConfig()
    if not live:
        return UnavailableCaretAnchorProvider(
            "caret_anchor_provider_unavailable:dryrun",
            monotonic=monotonic,
        )
    if sys.platform != "win32":
        return UnavailableCaretAnchorProvider(
            f"caret_anchor_provider_unavailable:platform={sys.platform}",
            monotonic=monotonic,
        )
    try:
        from voice_muffin.platform.windows.caret_geometry import (
            WindowsCaretAnchorProvider,
        )

        return WindowsCaretAnchorProvider(
            attempt_timeout_ms=selected.uia_call_timeout_ms,
            monotonic=monotonic,
        )
    # Factories degrade truthfully when an optional native dependency fails to load.
    except Exception as error:  # noqa: BLE001
        return UnavailableCaretAnchorProvider(
            "caret_anchor_provider_construction_failed:"
            f"{type(error).__name__}:{error}",
            monotonic=monotonic,
        )


def _validate_rect(rect: Rect, *, field: str) -> None:
    if not isinstance(rect, Rect):
        raise TypeError(f"{field} rect must be a Rect")
    for name in ("x", "y", "width", "height"):
        value = getattr(rect, name)
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{field} {name} must be an integer")
    if rect.width <= 0 or rect.height <= 0:
        raise ValueError(f"{field} rect must have positive dimensions")


def _validate_deadline(value: float) -> None:
    if (
        not isinstance(value, int | float)
        or isinstance(value, bool)
        or math.isnan(value)
    ):
        raise TypeError("caret provider stop deadline must be numeric")


def _bounded_detail(value: str) -> str:
    return " ".join(str(value).split())[:512]


__all__ = [
    "CARET_ANCHOR_SOURCES",
    "AnchorAttempt",
    "AnchorAttemptStatus",
    "CaretAnchor",
    "CaretAnchorDiagnostics",
    "CaretAnchorObservation",
    "CaretAnchorProvider",
    "CaretAnchorSource",
    "CaretAnchorStatus",
    "UnavailableCaretAnchorProvider",
    "create_caret_anchor_provider",
    "explicit_caret_observation",
]
