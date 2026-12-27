# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

StartupSurfaceState: TypeAlias = Literal[
    "suppressed",
    "splash",
    "main",
    "reloading",
    "closing",
    "closed",
]
SurfaceTarget: TypeAlias = Literal["splash", "main"]
StartupSurfaceActionKind: TypeAlias = Literal[
    "show_splash",
    "attempt_main",
    "withdraw_splash",
    "show_closing",
    "show_force_exit",
    "finish",
]


@dataclass(frozen=True)
class SplashDeadlineElapsed:
    loading: bool


@dataclass(frozen=True)
class StartupReady:
    pass


@dataclass(frozen=True)
class StartupFailed:
    pass


@dataclass(frozen=True)
class ReloadStarted:
    pass


@dataclass(frozen=True)
class ReloadCompleted:
    pass


@dataclass(frozen=True)
class ShowRequested:
    pass


@dataclass(frozen=True)
class MainDisplaySucceeded:
    fallback: bool = False


@dataclass(frozen=True)
class MainDisplayFailed:
    error_text: str


@dataclass(frozen=True)
class RetryDisplayRequested:
    pass


@dataclass(frozen=True)
class QuitStarted:
    main_visible: bool


@dataclass(frozen=True)
class ShutdownDeadlineElapsed:
    reachable_surface: SurfaceTarget | None


@dataclass(frozen=True)
class ShutdownCompleted:
    pass


StartupSurfaceEvent: TypeAlias = (
    SplashDeadlineElapsed
    | StartupReady
    | StartupFailed
    | ReloadStarted
    | ReloadCompleted
    | ShowRequested
    | MainDisplaySucceeded
    | MainDisplayFailed
    | RetryDisplayRequested
    | QuitStarted
    | ShutdownDeadlineElapsed
    | ShutdownCompleted
)


@dataclass(frozen=True)
class StartupSurfaceAction:
    kind: StartupSurfaceActionKind
    target: SurfaceTarget | None = None
    explicit: bool = False
    handoff: bool = False


class StartupSurfaceController:
    """Tk-free state machine for the cold-start and shutdown surfaces."""

    def __init__(self) -> None:
        self.state: StartupSurfaceState = "suppressed"
        self.handoff_error: str | None = None
        self._main_handoff_pending = False
        self._shutdown_deadline_handled = False

    @property
    def main_handoff_pending(self) -> bool:
        return self._main_handoff_pending

    def dispatch(
        self,
        event: StartupSurfaceEvent,
    ) -> tuple[StartupSurfaceAction, ...]:
        if isinstance(event, SplashDeadlineElapsed):
            return self._on_splash_deadline(event)
        if isinstance(event, StartupReady):
            return self._on_ready()
        if isinstance(event, StartupFailed):
            return self._on_failed()
        if isinstance(event, ReloadStarted):
            return self._on_reload_started()
        if isinstance(event, ReloadCompleted):
            return self._on_reload_completed()
        if isinstance(event, ShowRequested):
            return self._on_show_requested()
        if isinstance(event, MainDisplaySucceeded):
            return self._on_main_display_succeeded(event)
        if isinstance(event, MainDisplayFailed):
            return self._on_main_display_failed(event)
        if isinstance(event, RetryDisplayRequested):
            return self._on_retry_display()
        if isinstance(event, QuitStarted):
            return self._on_quit_started(event)
        if isinstance(event, ShutdownDeadlineElapsed):
            return self._on_shutdown_deadline(event)
        if isinstance(event, ShutdownCompleted):
            return self._on_shutdown_completed()
        raise TypeError(f"unknown startup-surface event: {event!r}")

    reduce = dispatch

    def _on_splash_deadline(
        self,
        event: SplashDeadlineElapsed,
    ) -> tuple[StartupSurfaceAction, ...]:
        if self.state != "suppressed" or not event.loading:
            return ()
        self.state = "splash"
        return (StartupSurfaceAction("show_splash", target="splash"),)

    def _on_ready(self) -> tuple[StartupSurfaceAction, ...]:
        if (
            self.state not in {"suppressed", "splash"}
            or self._main_handoff_pending
            or self.handoff_error is not None
        ):
            return ()
        self._main_handoff_pending = True
        return (
            StartupSurfaceAction(
                "attempt_main",
                target="main",
                handoff=True,
            ),
        )

    def _on_failed(self) -> tuple[StartupSurfaceAction, ...]:
        if self.state == "reloading":
            self.state = "splash"
            return (
                StartupSurfaceAction(
                    "show_splash",
                    target="splash",
                    explicit=True,
                ),
            )
        if self.state != "suppressed":
            return ()
        if self._main_handoff_pending:
            return ()
        self.state = "splash"
        return (StartupSurfaceAction("show_splash", target="splash"),)

    def _on_reload_started(self) -> tuple[StartupSurfaceAction, ...]:
        if self.state != "main" or self._main_handoff_pending:
            return ()
        self.state = "reloading"
        return (
            StartupSurfaceAction(
                "show_splash",
                target="splash",
                explicit=True,
            ),
        )

    def _on_reload_completed(self) -> tuple[StartupSurfaceAction, ...]:
        if self.state != "reloading":
            return ()
        self.state = "main"
        return (StartupSurfaceAction("withdraw_splash", target="splash"),)

    def _on_show_requested(self) -> tuple[StartupSurfaceAction, ...]:
        if self.state == "main":
            return (
                StartupSurfaceAction(
                    "attempt_main",
                    target="main",
                    explicit=True,
                ),
            )
        if self.state in {"suppressed", "splash", "reloading"}:
            # A queued tray event must not revive the splash during handoff.
            if self._main_handoff_pending:
                return ()
            if self.state != "reloading":
                self.state = "splash"
            return (
                StartupSurfaceAction(
                    "show_splash",
                    target="splash",
                    explicit=True,
                ),
            )
        return ()

    def _on_main_display_succeeded(
        self,
        event: MainDisplaySucceeded,
    ) -> tuple[StartupSurfaceAction, ...]:
        if self.state in {"closing", "closed", "main"}:
            return ()
        if not self._main_handoff_pending and not event.fallback:
            return ()
        self.state = "main"
        self._main_handoff_pending = False
        self.handoff_error = None
        # State is authoritative before the caller receives the withdrawal action.
        return (StartupSurfaceAction("withdraw_splash", target="splash"),)

    def _on_main_display_failed(
        self,
        event: MainDisplayFailed,
    ) -> tuple[StartupSurfaceAction, ...]:
        if not self._main_handoff_pending or self.state in {"closing", "closed"}:
            return ()
        self.state = "splash"
        self._main_handoff_pending = False
        self.handoff_error = event.error_text
        return (StartupSurfaceAction("show_splash", target="splash"),)

    def _on_retry_display(self) -> tuple[StartupSurfaceAction, ...]:
        if (
            self.state != "splash"
            or self.handoff_error is None
            or self._main_handoff_pending
        ):
            return ()
        self._main_handoff_pending = True
        return (
            StartupSurfaceAction(
                "attempt_main",
                target="main",
                explicit=True,
                handoff=True,
            ),
        )

    def _on_quit_started(
        self,
        event: QuitStarted,
    ) -> tuple[StartupSurfaceAction, ...]:
        if self.state in {"closing", "closed"}:
            return ()
        previous_state = self.state
        self.state = "closing"
        self._main_handoff_pending = False
        self._shutdown_deadline_handled = False
        target: SurfaceTarget = (
            "main"
            if previous_state == "main" and event.main_visible
            else "splash"
        )
        return (StartupSurfaceAction("show_closing", target=target),)

    def _on_shutdown_deadline(
        self,
        event: ShutdownDeadlineElapsed,
    ) -> tuple[StartupSurfaceAction, ...]:
        if self.state != "closing" or self._shutdown_deadline_handled:
            return ()
        self._shutdown_deadline_handled = True
        return (
            StartupSurfaceAction(
                "show_force_exit",
                target=event.reachable_surface,
            ),
        )

    def _on_shutdown_completed(self) -> tuple[StartupSurfaceAction, ...]:
        if self.state != "closing":
            return ()
        self.state = "closed"
        self._main_handoff_pending = False
        return (StartupSurfaceAction("finish"),)


__all__ = [
    "MainDisplayFailed",
    "MainDisplaySucceeded",
    "QuitStarted",
    "ReloadCompleted",
    "ReloadStarted",
    "RetryDisplayRequested",
    "ShowRequested",
    "ShutdownCompleted",
    "ShutdownDeadlineElapsed",
    "SplashDeadlineElapsed",
    "StartupFailed",
    "StartupReady",
    "StartupSurfaceAction",
    "StartupSurfaceActionKind",
    "StartupSurfaceController",
    "StartupSurfaceEvent",
    "StartupSurfaceState",
    "SurfaceTarget",
]
