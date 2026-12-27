# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

import pytest

from voice_muffin.gui.presenter import Presenter
from voice_muffin.gui.shell import (
    _SHUTDOWN_DEADLINE_MS,
    _SHUTDOWN_TIMEOUT_DIAGNOSTIC,
    _SPLASH_COMPACT_HEIGHT,
    _SPLASH_WIDTH,
    VoiceMuffinShell,
    _configure_startup_splash,
    _install_full_bleed_frame,
)
from voice_muffin.gui.startup_surface import (
    MainDisplayFailed,
    MainDisplaySucceeded,
    QuitStarted,
    ReloadCompleted,
    ReloadStarted,
    RetryDisplayRequested,
    ShowRequested,
    ShutdownCompleted,
    ShutdownDeadlineElapsed,
    SplashDeadlineElapsed,
    StartupFailed,
    StartupReady,
    StartupSurfaceAction,
    StartupSurfaceController,
    StartupSurfaceEvent,
    StartupSurfaceState,
    SurfaceTarget,
)


def _kinds(actions: tuple[StartupSurfaceAction, ...]) -> tuple[str, ...]:
    return tuple(action.kind for action in actions)


def test_fast_success_hands_off_without_showing_splash() -> None:
    controller = StartupSurfaceController()

    actions = controller.dispatch(StartupReady())
    assert _kinds(actions) == ("attempt_main",)
    assert controller.state == "suppressed"
    assert controller.main_handoff_pending

    actions = controller.dispatch(MainDisplaySucceeded())
    assert controller.state == "main"
    assert _kinds(actions) == ("withdraw_splash",)
    assert controller.dispatch(SplashDeadlineElapsed(loading=True)) == ()


def test_loading_at_deadline_shows_splash_but_idle_does_not() -> None:
    loading = StartupSurfaceController()
    idle = StartupSurfaceController()

    assert _kinds(
        loading.dispatch(SplashDeadlineElapsed(loading=True))
    ) == ("show_splash",)
    assert loading.state == "splash"
    assert idle.dispatch(SplashDeadlineElapsed(loading=False)) == ()
    assert idle.state == "suppressed"


@pytest.mark.parametrize("event", [StartupFailed(), ShowRequested()])
def test_failure_and_explicit_show_bypass_splash_gate(
    event: StartupSurfaceEvent,
) -> None:
    controller = StartupSurfaceController()

    actions = controller.dispatch(event)

    assert controller.state == "splash"
    assert _kinds(actions) == ("show_splash",)


def test_duplicate_and_stale_events_are_no_ops() -> None:
    controller = StartupSurfaceController()

    assert _kinds(controller.dispatch(StartupFailed())) == ("show_splash",)
    assert controller.dispatch(StartupFailed()) == ()
    assert controller.dispatch(SplashDeadlineElapsed(loading=True)) == ()
    assert controller.dispatch(MainDisplaySucceeded()) == ()
    assert controller.dispatch(ShutdownCompleted()) == ()


def test_main_is_authoritative_before_splash_withdrawal_is_returned() -> None:
    controller = StartupSurfaceController()
    controller.dispatch(SplashDeadlineElapsed(loading=True))
    controller.dispatch(StartupReady())

    actions = controller.dispatch(MainDisplaySucceeded())

    assert controller.state == "main"
    assert actions == (
        StartupSurfaceAction("withdraw_splash", target="splash"),
    )


def test_reload_reuses_splash_and_returns_to_the_existing_main_surface() -> None:
    controller = _controller_in_state("main")

    started = controller.dispatch(ReloadStarted())

    assert controller.state == "reloading"
    assert started == (
        StartupSurfaceAction("show_splash", target="splash", explicit=True),
    )
    assert controller.dispatch(ShowRequested()) == started

    completed = controller.dispatch(ReloadCompleted())

    assert controller.state == "main"
    assert completed == (
        StartupSurfaceAction("withdraw_splash", target="splash"),
    )


def test_reload_failure_retains_diagnostic_splash() -> None:
    controller = _controller_in_state("main")
    controller.dispatch(ReloadStarted())

    actions = controller.dispatch(StartupFailed())

    assert controller.state == "splash"
    assert actions == (
        StartupSurfaceAction("show_splash", target="splash", explicit=True),
    )


def test_tray_show_cannot_reactivate_splash_during_handoff() -> None:
    controller = StartupSurfaceController()
    controller.dispatch(SplashDeadlineElapsed(loading=True))
    controller.dispatch(StartupReady())

    assert controller.dispatch(ShowRequested()) == ()
    controller.dispatch(MainDisplaySucceeded())
    actions = controller.dispatch(ShowRequested())

    assert controller.state == "main"
    assert actions == (
        StartupSurfaceAction(
            "attempt_main",
            target="main",
            explicit=True,
        ),
    )


def test_display_retry_only_requests_a_main_window_attempt() -> None:
    controller = StartupSurfaceController()
    controller.dispatch(StartupReady())
    controller.dispatch(MainDisplayFailed("TclError: display unavailable"))

    assert controller.dispatch(StartupReady()) == ()

    actions = controller.dispatch(RetryDisplayRequested())

    assert controller.state == "splash"
    assert controller.handoff_error == "TclError: display unavailable"
    assert actions == (
        StartupSurfaceAction(
            "attempt_main",
            target="main",
            explicit=True,
            handoff=True,
        ),
    )


@pytest.mark.parametrize(
    ("surface_state", "main_visible", "expected_target"),
    [
        ("suppressed", False, "splash"),
        ("splash", False, "splash"),
        ("main", True, "main"),
        ("main", False, "splash"),
        ("reloading", True, "splash"),
    ],
)
def test_every_quit_state_uses_one_deadline_and_force_exit_transition(
    surface_state: StartupSurfaceState,
    main_visible: bool,
    expected_target: SurfaceTarget,
) -> None:
    controller = _controller_in_state(surface_state)

    actions = controller.dispatch(QuitStarted(main_visible=main_visible))
    assert controller.state == "closing"
    assert actions == (
        StartupSurfaceAction("show_closing", target=expected_target),
    )
    assert controller.dispatch(QuitStarted(main_visible=main_visible)) == ()

    deadline_actions = controller.dispatch(
        ShutdownDeadlineElapsed(reachable_surface=expected_target)
    )
    assert deadline_actions == (
        StartupSurfaceAction("show_force_exit", target=expected_target),
    )
    assert (
        controller.dispatch(
            ShutdownDeadlineElapsed(reachable_surface=expected_target)
        )
        == ()
    )

    assert _kinds(controller.dispatch(ShutdownCompleted())) == ("finish",)
    assert controller.state == "closed"
    assert controller.dispatch(ShutdownCompleted()) == ()


def test_splash_view_adapter_uses_only_standard_window_configuration() -> None:
    window = _FakeSplashWindow()
    closed: list[bool] = []

    _configure_startup_splash(window, lambda: closed.append(True))

    assert window.calls[:3] == [
        ("title", "Voice Muffin — Starting"),
        ("geometry", f"{_SPLASH_WIDTH}x{_SPLASH_COMPACT_HEIGHT}"),
        ("resizable", False, False),
    ]
    assert window.calls[3][0:2] == ("protocol", "WM_DELETE_WINDOW")
    assert not any(
        call[0]
        in {
            "transient",
            "wm_attributes",
            "overrideredirect",
            "grab_set",
            "focus_set",
            "focus_force",
        }
        for call in window.calls
    )
    assert window.close_callback is not None
    window.close_callback()
    assert closed == [True]


def test_splash_content_frame_is_full_bleed() -> None:
    frame = _FakeFrame()

    _install_full_bleed_frame(frame)

    assert frame.pack_calls == [{"fill": "both", "expand": True}]


def test_splash_close_uses_direct_quit_path() -> None:
    shell = object.__new__(VoiceMuffinShell)
    calls: list[str] = []
    shell._tk_thread_id = threading.get_ident()  # type: ignore[attr-defined]
    shell._begin_shutdown = calls.append  # type: ignore[method-assign]

    shell._on_splash_close()

    assert calls == ["splash_close"]


def test_successful_handoff_withdraws_but_does_not_destroy_splash() -> None:
    shell = object.__new__(VoiceMuffinShell)
    splash = _FakeMappedSplash()
    shell._splash = splash  # type: ignore[attr-defined]
    shell._presenter = Presenter()  # type: ignore[attr-defined]
    shell._cancel_splash_deadline = lambda: None  # type: ignore[method-assign]

    shell._withdraw_splash()

    assert splash.calls == ["withdraw"]


def test_begin_shutdown_schedules_exactly_one_global_deadline() -> None:
    shell = object.__new__(VoiceMuffinShell)
    presenter = Presenter()
    workers = _ShutdownWorkers()
    after_calls: list[tuple[int, Callable[[], None]]] = []

    def schedule_after(delay: int, callback: Callable[[], None]) -> str:
        after_calls.append((delay, callback))
        return "after-id"

    shell._tk_thread_id = threading.get_ident()  # type: ignore[attr-defined]
    shell._presenter = presenter  # type: ignore[attr-defined]
    shell._workers = workers  # type: ignore[assignment]
    shell._surface_controller = StartupSurfaceController()  # type: ignore[attr-defined]
    shell._closing = False  # type: ignore[attr-defined]
    shell._main_visible = False  # type: ignore[attr-defined]
    shell._shutdown_after_id = None  # type: ignore[attr-defined]
    shell.after = schedule_after  # type: ignore[method-assign]
    shell._show_closing_surface = lambda _target: None  # type: ignore[assignment]
    shell._render = lambda: None  # type: ignore[method-assign]

    shell._begin_shutdown()
    shell._begin_shutdown()

    assert presenter.state.quitting
    assert shell._surface_controller.state == "closing"  # type: ignore[attr-defined]
    assert workers.shutdown_calls == 1
    assert len(after_calls) == 1
    assert after_calls[0][0] == _SHUTDOWN_DEADLINE_MS == 7_000


def test_force_exit_prints_exact_flushed_timeout_diagnostic(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    shell = object.__new__(VoiceMuffinShell)

    def fake_exit(code: int) -> None:
        assert code == 1
        raise _ForcedExit

    monkeypatch.setattr("voice_muffin.gui.shell.os._exit", fake_exit)

    with pytest.raises(_ForcedExit):
        shell._force_exit()

    assert capsys.readouterr().err == f"{_SHUTDOWN_TIMEOUT_DIAGNOSTIC}\n"


def _controller_in_state(
    state: StartupSurfaceState,
) -> StartupSurfaceController:
    controller = StartupSurfaceController()
    if state == "suppressed":
        return controller
    if state == "splash":
        controller.dispatch(SplashDeadlineElapsed(loading=True))
        return controller
    if state == "main":
        controller.dispatch(StartupReady())
        controller.dispatch(MainDisplaySucceeded())
        return controller
    if state == "reloading":
        controller.dispatch(StartupReady())
        controller.dispatch(MainDisplaySucceeded())
        controller.dispatch(ReloadStarted())
        return controller
    raise AssertionError(f"unknown test state {state!r}")


class _FakeSplashWindow:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.close_callback: Callable[[], None] | None = None

    def title(self, text: str) -> None:
        self.calls.append(("title", text))

    def geometry(self, geometry: str) -> None:
        self.calls.append(("geometry", geometry))

    def resizable(self, width: bool, height: bool) -> None:
        self.calls.append(("resizable", width, height))

    def protocol(self, name: str, callback: Callable[[], None]) -> None:
        self.calls.append(("protocol", name, callback))
        self.close_callback = callback


class _FakeFrame:
    def __init__(self) -> None:
        self.pack_calls: list[dict[str, object]] = []

    def pack(self, **kwargs: object) -> None:
        self.pack_calls.append(kwargs)


class _FakeMappedSplash:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def withdraw(self) -> None:
        self.calls.append("withdraw")

    def destroy(self) -> None:
        self.calls.append("destroy")


class _ShutdownWorkers:
    def __init__(self) -> None:
        self.shutdown_calls = 0

    def shutdown(self) -> bool:
        self.shutdown_calls += 1
        return True


class _ForcedExit(Exception):
    pass
