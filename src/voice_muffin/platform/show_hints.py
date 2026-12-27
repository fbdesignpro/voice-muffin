# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias

from voice_muffin.core.config import ShowConfig
from voice_muffin.core.grid import (
    DEFAULT_FONT_SCALE_MULTIPLIERS,
    FontScaleMultipliers,
)

if TYPE_CHECKING:
    from voice_muffin.runtime.show_controller import ShowTargetSnapshot

ShowHintAction: TypeAlias = Literal["start", "show", "hide", "stop"]
ShowHintAckStatus: TypeAlias = Literal[
    "ready",
    "shown",
    "hidden",
    "stopped",
    "stale",
    "unavailable",
    "failed",
    "timeout",
]


@dataclass(frozen=True)
class ShowHintAck:
    """Bounded acknowledgement for one renderer command."""

    action: ShowHintAction
    status: ShowHintAckStatus
    epoch: int | None = None
    revision: int | None = None
    rendered_epoch: int | None = None
    rendered_revision: int | None = None
    window_handle: int | None = None
    completed_at_monotonic: float = 0.0
    detail: str = ""
    paint_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.action not in {"start", "show", "hide", "stop"}:
            raise ValueError(f"unsupported Show hint action: {self.action!r}")
        if self.status not in {
            "ready",
            "shown",
            "hidden",
            "stopped",
            "stale",
            "unavailable",
            "failed",
            "timeout",
        }:
            raise ValueError(f"unsupported Show hint status: {self.status!r}")
        for name in (
            "epoch",
            "revision",
            "rendered_epoch",
            "rendered_revision",
            "window_handle",
        ):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, int) or isinstance(value, bool) or value <= 0
            ):
                raise ValueError(f"Show hint {name} must be positive or None")
        if (
            not isinstance(self.completed_at_monotonic, int | float)
            or isinstance(self.completed_at_monotonic, bool)
            or self.completed_at_monotonic < 0
        ):
            raise ValueError("Show hint completion time must be non-negative")
        if not isinstance(self.detail, str):
            raise TypeError("Show hint acknowledgement detail must be text")
        if (
            not isinstance(self.paint_ms, int | float)
            or isinstance(self.paint_ms, bool)
            or self.paint_ms < 0
        ):
            raise ValueError("Show hint paint_ms must be non-negative")

    @property
    def accepted(self) -> bool:
        return self.status in {"ready", "shown", "hidden", "stopped"}


@dataclass(frozen=True)
class ShowHintDiagnostics:
    """Read-only renderer health without exposing its live thread."""

    available: bool
    running: bool = False
    visible: bool = False
    window_handle: int | None = None
    rendered_epoch: int | None = None
    rendered_revision: int | None = None
    pending_epoch: int | None = None
    pending_revision: int | None = None
    submitted_revision: int | None = None
    commands_processed: int = 0
    stale_commands: int = 0
    failures: int = 0
    last_error: str = ""
    paint_ms: float = 0.0

    def __post_init__(self) -> None:
        for name in ("available", "running", "visible"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"Show hint diagnostic {name} must be a boolean")
        for name in (
            "window_handle",
            "rendered_epoch",
            "rendered_revision",
            "pending_epoch",
            "pending_revision",
            "submitted_revision",
        ):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, int) or isinstance(value, bool) or value <= 0
            ):
                raise ValueError(f"Show hint diagnostic {name} must be positive or None")
        for name in ("commands_processed", "stale_commands", "failures"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"Show hint diagnostic {name} must be non-negative")
        if not isinstance(self.last_error, str):
            raise TypeError("Show hint diagnostic last_error must be text")
        if (
            not isinstance(self.paint_ms, int | float)
            or isinstance(self.paint_ms, bool)
            or self.paint_ms < 0
        ):
            raise ValueError("Show hint diagnostic paint_ms must be non-negative")


class ShowHintRenderer(Protocol):
    """Replace-only, epoch-addressed renderer owned by one session."""

    def start(self) -> ShowHintDiagnostics: ...

    def show(self, snapshot: ShowTargetSnapshot) -> ShowHintAck: ...

    def hide(self) -> ShowHintAck: ...

    def diagnostics(self) -> ShowHintDiagnostics: ...

    def stop(self, deadline_monotonic: float) -> bool: ...


class UnavailableShowHintRenderer:
    """Cross-platform null renderer with exact degradation diagnostics."""

    def __init__(
        self,
        diagnostic: str = "show_hint_renderer_unavailable",
        *,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(diagnostic, str) or not diagnostic:
            raise ValueError("renderer diagnostic must not be empty")
        self._diagnostic = _bounded_detail(diagnostic)
        self._monotonic = monotonic

    def start(self) -> ShowHintDiagnostics:
        return self.diagnostics()

    def show(self, snapshot: ShowTargetSnapshot) -> ShowHintAck:
        return ShowHintAck(
            "show",
            "unavailable",
            epoch=snapshot.epoch,
            revision=snapshot.revision,
            completed_at_monotonic=max(0.0, self._monotonic()),
            detail=self._diagnostic,
        )

    def hide(self) -> ShowHintAck:
        return ShowHintAck(
            "hide",
            "unavailable",
            completed_at_monotonic=max(0.0, self._monotonic()),
            detail=self._diagnostic,
        )

    def diagnostics(self) -> ShowHintDiagnostics:
        return ShowHintDiagnostics(False, last_error=self._diagnostic)

    def stop(self, deadline_monotonic: float) -> bool:
        del deadline_monotonic
        return True


def create_show_hint_renderer(
    show_config: ShowConfig | None = None,
    *,
    font_scale_multipliers: FontScaleMultipliers = DEFAULT_FONT_SCALE_MULTIPLIERS,
    live: bool = True,
    monotonic: Callable[[], float] = time.monotonic,
) -> ShowHintRenderer:
    """Create the native renderer lazily so non-Windows imports stay clean."""

    selected = show_config or ShowConfig()
    if not selected.enabled:
        return UnavailableShowHintRenderer(
            "show_hint_renderer_disabled",
            monotonic=monotonic,
        )
    if not live:
        return UnavailableShowHintRenderer(
            "show_hint_renderer_unavailable:dryrun",
            monotonic=monotonic,
        )
    if sys.platform != "win32":
        return UnavailableShowHintRenderer(
            f"show_hint_renderer_unavailable:platform={sys.platform}",
            monotonic=monotonic,
        )
    try:
        from voice_muffin.platform.windows.show_hints import (
            WindowsShowHintRenderer,
        )

        return WindowsShowHintRenderer(
            font_size_px=selected.font_size_px,
            font_scale_multipliers=font_scale_multipliers,
            badge_background_path=selected.badge_background_path,
            label_style=selected.label_style,
            badge_hotspot=selected.badge_hotspot,
            badge_overlap_threshold_x_px=selected.badge_overlap_threshold_x_px,
            badge_overlap_threshold_y_px=selected.badge_overlap_threshold_y_px,
            acknowledgement_timeout_ms=selected.capture_timeout_ms,
            monotonic=monotonic,
        )
    except Exception as error:
        return UnavailableShowHintRenderer(
            "show_hint_renderer_construction_failed:"
            f"{type(error).__name__}:{error}",
            monotonic=monotonic,
        )


def _bounded_detail(value: str) -> str:
    return " ".join(value.split())[:512]


__all__ = [
    "ShowHintAck",
    "ShowHintAckStatus",
    "ShowHintAction",
    "ShowHintDiagnostics",
    "ShowHintRenderer",
    "UnavailableShowHintRenderer",
    "create_show_hint_renderer",
]
