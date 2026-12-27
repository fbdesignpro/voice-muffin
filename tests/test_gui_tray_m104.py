# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue
import sys
import threading
from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest

from voice_muffin.commands.model import MicState
from voice_muffin.gui.presenter import (
    ContextStatusView,
    EnginePhase,
    Presenter,
    PresenterState,
    TrayIntentMsg,
    TrayUnavailableMsg,
    derive_tray_presentation,
    derive_tray_state,
)
from voice_muffin.gui.shell import VoiceMuffinShell
from voice_muffin.gui.startup_surface import (
    MainDisplaySucceeded,
    StartupReady,
    StartupSurfaceController,
)
from voice_muffin.gui.tray import (
    DotState,
    PystrayTrayIcon,
    TrayIntent,
    TrayPresentation,
    TrayState,
    TrayStatusPublisher,
    create_tray_image,
    tray_tooltip,
)

_NON_RUNNING_PHASES: tuple[EnginePhase, ...] = (
    "idle",
    "loading",
    "ready",
    "starting",
    "stopping",
    "failed",
)


@pytest.mark.parametrize("phase", _NON_RUNNING_PHASES)
@pytest.mark.parametrize("mic_state", [None, "awake", "asleep"])
def test_every_non_running_presenter_state_derives_off(
    phase: EnginePhase,
    mic_state: MicState | None,
) -> None:
    assert derive_tray_state(PresenterState(phase=phase, mic_state=mic_state)) is TrayState.OFF


@pytest.mark.parametrize(
    ("mic_state", "expected"),
    [("awake", TrayState.AWAKE), ("asleep", TrayState.ASLEEP)],
)
def test_running_presenter_state_derives_mic_state(
    mic_state: MicState,
    expected: TrayState,
) -> None:
    assert (
        derive_tray_state(PresenterState(phase="running", mic_state=mic_state))
        is expected
    )


def test_invalid_running_or_future_phase_fails_loudly() -> None:
    with pytest.raises(ValueError, match="requires a microphone state"):
        derive_tray_state(PresenterState(phase="running", mic_state=None))

    future = PresenterState()
    future.phase = cast(EnginePhase, "paused")
    with pytest.raises(ValueError, match="unknown engine phase"):
        derive_tray_state(future)


def test_presenter_reduces_tray_show_mic_and_quit_intents() -> None:
    presenter = Presenter()
    presenter.tray_started()

    assert presenter.close_window_intent() == "hide"
    assert not presenter.state.window_shown
    presenter.apply(TrayIntentMsg(TrayIntent.SHOW_WINDOW))
    assert presenter.state.window_shown

    presenter.apply(TrayIntentMsg(TrayIntent.MIC_TOGGLE))
    assert presenter.state.status_note == (
        "Microphone change ignored while engine phase is idle."
    )

    presenter.state.phase = "running"
    presenter.state.mic_state = "awake"
    presenter.apply(TrayIntentMsg(TrayIntent.MIC_TOGGLE))
    assert presenter.state.status_note == "Requesting microphone state asleep..."
    assert presenter.state.mic_state == "awake"

    presenter.apply(TrayIntentMsg(TrayIntent.QUIT))
    assert presenter.state.quitting
    assert presenter.state.phase == "stopping"
    assert presenter.state.status_note == "Closing Voice Muffin..."


def test_tray_unavailability_is_persistent_and_close_falls_back_to_quit() -> None:
    icon = _FakeTrayIcon(start_result=False)
    publisher = TrayStatusPublisher(icon)
    presenter = Presenter()

    assert not publisher.start(lambda _intent: None)
    presenter.apply(
        TrayUnavailableMsg(
            publisher.unavailable_reason or "missing unavailable reason"
        )
    )

    assert presenter.state.tray_available is False
    assert presenter.state.tray_status == "Unavailable: simulated tray failure"
    assert "Closing the window will exit" in presenter.state.status_note
    assert presenter.close_window_intent() == "quit"
    assert presenter.state.quitting
    assert presenter.state.window_shown


def test_tray_publisher_pushes_only_changed_state_and_tooltip() -> None:
    icon = _FakeTrayIcon()
    intents: list[TrayIntent] = []
    publisher = TrayStatusPublisher(icon)

    off = TrayPresentation(TrayState.OFF)
    awake = TrayPresentation(TrayState.AWAKE)
    awake_document = TrayPresentation(TrayState.AWAKE, dot="smart_select")
    awake_document_stale = TrayPresentation(
        TrayState.AWAKE, dot="smart_select", stale=True
    )
    assert publisher.start(intents.append)
    publisher.publish(off)
    publisher.publish(off)
    publisher.publish(awake)
    publisher.publish(awake)
    publisher.publish(awake_document)
    publisher.publish(awake_document)
    publisher.publish(awake_document_stale)
    publisher.stop()
    publisher.stop()

    assert icon.calls == [
        ("start",),
        ("state", off),
        ("tooltip", "Voice Muffin - off"),
        ("state", awake),
        ("tooltip", "Voice Muffin - awake"),
        ("state", awake_document),
        ("tooltip", "Voice Muffin - awake - smart insertion, selection available"),
        ("state", awake_document_stale),
        ("tooltip", "Voice Muffin - awake - smart insertion, selection available (stale)"),
        ("stop",),
    ]


def test_tray_callback_from_foreign_thread_only_enqueues_typed_message() -> None:
    shell = object.__new__(VoiceMuffinShell)
    shell._messages = queue.Queue()  # type: ignore[attr-defined]
    callback_thread_ids: list[int] = []

    def deliver() -> None:
        callback_thread_ids.append(threading.get_ident())
        shell._enqueue_tray_intent(TrayIntent.MIC_TOGGLE)

    callback_thread = threading.Thread(target=deliver)
    callback_thread.start()
    callback_thread.join(timeout=2.0)

    assert not callback_thread.is_alive()
    assert callback_thread_ids != [threading.get_ident()]
    assert shell._messages.get_nowait() == TrayIntentMsg(TrayIntent.MIC_TOGGLE)  # type: ignore[attr-defined]


def test_shell_performs_tray_actions_only_after_presenter_reduction() -> None:
    shell = object.__new__(VoiceMuffinShell)
    presenter = Presenter()
    presenter.tray_started()
    assert presenter.close_window_intent() == "hide"
    workers = _FakeWorkers()
    window_calls: list[str] = []
    shell._tk_thread_id = threading.get_ident()  # type: ignore[attr-defined]
    shell._presenter = presenter  # type: ignore[attr-defined]
    shell._workers = workers  # type: ignore[assignment]
    shell._closing = False  # type: ignore[attr-defined]
    shell._main_visible = False  # type: ignore[attr-defined]
    shell._shutdown_after_id = None  # type: ignore[attr-defined]
    shell._surface_controller = _main_surface_controller()  # type: ignore[attr-defined]
    shell._render = lambda: None  # type: ignore[method-assign]
    shell.update_idletasks = lambda: None  # type: ignore[method-assign]
    shell._show_closing_surface = lambda _target: None  # type: ignore[assignment]
    shell.after = lambda _delay, _callback: "after-id"  # type: ignore[method-assign]
    shell.deiconify = lambda: window_calls.append("deiconify")  # type: ignore[method-assign]
    shell.lift = lambda: window_calls.append("lift")  # type: ignore[method-assign]

    presenter.apply(TrayIntentMsg(TrayIntent.SHOW_WINDOW))
    shell._perform_tray_intent(TrayIntent.SHOW_WINDOW)
    assert window_calls == ["deiconify", "lift"]

    presenter.state.phase = "running"
    presenter.state.mic_state = "awake"
    presenter.apply(TrayIntentMsg(TrayIntent.MIC_TOGGLE))
    shell._perform_tray_intent(TrayIntent.MIC_TOGGLE)
    assert workers.mic_requests == [("asleep", "gui")]
    assert "not accepted" in presenter.state.status_note

    presenter.apply(TrayIntentMsg(TrayIntent.QUIT))
    diagnostics = Mock()
    shell._diagnostics = diagnostics
    shell._perform_tray_intent(TrayIntent.QUIT)
    assert shell._closing  # type: ignore[attr-defined]
    assert workers.shutdown_calls == 1
    assert diagnostics.record.call_args.args == ("shutdown_requested",)
    assert diagnostics.record.call_args.kwargs["source"] == "tray_exit"


@pytest.mark.parametrize("broken_console", [False, True])
def test_shell_close_hides_only_while_tray_is_available(
    broken_console: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    available = Presenter()
    available.tray_started()
    available_workers = _FakeWorkers()
    available_shell, available_window_calls = _bare_shell(
        available,
        available_workers,
    )

    if broken_console:
        # Printing the hide notice used to turn a successful hide into a real quit.
        monkeypatch.setattr(sys, "stderr", Mock(write=Mock(side_effect=BrokenPipeError())))
    diagnostics = Mock()
    available_shell._diagnostics = diagnostics
    available_shell._on_close()

    assert available_window_calls == ["withdraw"]
    assert not available.state.window_shown
    assert not available.state.quitting
    assert not available_shell._closing  # type: ignore[attr-defined]
    assert available_workers.shutdown_calls == 0
    assert diagnostics.record.call_args.args == ("window_hidden",)

    unavailable = Presenter()
    unavailable.apply(TrayUnavailableMsg("simulated tray failure"))
    unavailable_workers = _FakeWorkers()
    unavailable_shell, unavailable_window_calls = _bare_shell(
        unavailable,
        unavailable_workers,
    )

    unavailable_shell._diagnostics = diagnostics
    unavailable_shell._on_close()

    assert unavailable_window_calls == []
    assert unavailable.state.window_shown
    assert unavailable.state.quitting
    assert unavailable_shell._closing  # type: ignore[attr-defined]
    assert unavailable_workers.shutdown_calls == 1
    assert diagnostics.record.call_args.args == ("shutdown_requested",)
    assert diagnostics.record.call_args.kwargs["source"] == "window_close"


def _view(**changes: object) -> ContextStatusView:
    base = ContextStatusView(
        target="ok",
        target_reason="reliable",
        text="document",
        text_reason="document_complete",
        continuity="none",
        continuity_reason="no_chain",
        source="endpoint",
        environment_generation=3,
        captured_monotonic=10.0,
        received_monotonic=10.0,
        app_name="notepad",
        window_title="Untitled - Notepad",
        focus_role="document",
        hint_ids=(),
        is_password=False,
        insertion_mode_line="Smart, left boundary from captured text",
        selection_line="Anywhere in the document",
        dot="smart_select",
    )
    return replace(base, **changes)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("view", "expected"),
    [
        (None, TrayPresentation(TrayState.AWAKE)),
        (
            _view(),
            TrayPresentation(TrayState.AWAKE, dot="smart_select"),
        ),
        (
            _view(target="noneditable", target_reason="known_noneditable", dot="exact"),
            TrayPresentation(TrayState.AWAKE, target_blocked=True, dot="exact"),
        ),
        (
            _view(text="near_caret", text_reason="surrounding_contiguous", stale=True),
            TrayPresentation(TrayState.AWAKE, dot="smart_select", stale=True),
        ),
        (
            _view(
                target="no_target",
                target_reason="focus_owner_unavailable",
                text="unknown",
                dot="unknown",
            ),
            TrayPresentation(TrayState.AWAKE, dot="unknown"),
        ),
    ],
)
def test_tray_presentation_composes_mic_light_with_context_status(
    view: ContextStatusView | None,
    expected: TrayPresentation,
) -> None:
    state = PresenterState(phase="running", mic_state="awake", context_status=view)

    assert derive_tray_presentation(state) == expected
    assert state.tray_presentation == expected


def test_tray_presentation_keeps_the_target_facts_while_asleep_or_off() -> None:
    blocked = _view(target="noneditable", target_reason="known_noneditable", dot="exact")
    asleep = PresenterState(phase="running", mic_state="asleep", context_status=blocked)
    assert derive_tray_presentation(asleep) == TrayPresentation(
        TrayState.ASLEEP, target_blocked=True, dot="exact"
    )
    off = PresenterState(phase="ready", context_status=blocked)
    assert derive_tray_presentation(off).mic is TrayState.OFF


@pytest.mark.parametrize("state", list(TrayState))
@pytest.mark.parametrize("size", [16, 32])
def test_tray_outlines_a_speech_bubble(state: TrayState, size: int) -> None:
    image = create_tray_image(TrayPresentation(state), size=size)

    assert image.mode == "RGBA"
    assert image.size == (size, size)
    assert image.getpixel((0, 0))[3] == 0
    # Below the body only the left-hand speech bubble tail remains.
    tail = image.getchannel("A").crop((0, size * 4 // 5, size, size)).getbbox()
    assert tail is not None and tail[2] <= size // 2
    center = image.getpixel((size // 2, size // 2))
    assert center[3] == 255
    # Follow the visible edge rather than assuming a particular outline thickness.
    column = [image.getpixel((size // 2, y)) for y in range(size)]
    visible = [pixel for pixel in column if pixel[3] >= 128]
    assert visible[0][:3] != center[:3]
    assert visible[-1][:3] != center[:3]


@pytest.mark.parametrize("size", [16, 32])
def test_tray_fill_does_not_bleed_into_the_outer_rim(size: int) -> None:
    awake = create_tray_image(TrayPresentation(TrayState.AWAKE), size=size)
    asleep = create_tray_image(TrayPresentation(TrayState.ASLEEP), size=size)
    # Changing the fill must leave even partially covered edge pixels unchanged.
    last = size - 1
    for i in range(size):
        for point in ((i, 0), (i, last), (0, i), (last, i)):
            assert awake.getpixel(point) == asleep.getpixel(point), point


@pytest.mark.parametrize("size", [16, 32])
def test_each_microphone_state_has_its_own_colour(size: int) -> None:
    images = [create_tray_image(TrayPresentation(state), size=size) for state in TrayState]
    assert len({image.getchannel("A").tobytes() for image in images}) == 1
    colours = {image.getpixel((size // 2, size // 2)) for image in images}
    assert len(colours) == len(TrayState)


@pytest.mark.parametrize("state", list(TrayState))
@pytest.mark.parametrize("blocked", [False, True])
@pytest.mark.parametrize("stale", [False, True])
@pytest.mark.parametrize("dot", ["smart_select", "smart_no_select", "exact", "unknown"])
def test_context_never_changes_the_icon(
    state: TrayState, blocked: bool, stale: bool, dot: DotState,
) -> None:
    plain = TrayPresentation(state)
    detailed = replace(plain, target_blocked=blocked, dot=dot, stale=stale)
    assert create_tray_image(detailed).tobytes() == create_tray_image(plain).tobytes()
    if state is TrayState.ASLEEP:
        assert tray_tooltip(detailed) == "Voice Muffin - asleep"


def test_context_detail_and_staleness_remain_in_the_tooltip() -> None:
    awake = TrayPresentation(TrayState.AWAKE)
    assert tray_tooltip(awake) == "Voice Muffin - awake"
    assert tray_tooltip(replace(awake, target_blocked=True)) == (
        "Voice Muffin - awake - field not editable"
    )
    for dot, words in (
        ("smart_select", "smart insertion, selection available"),
        ("smart_no_select", "smart insertion, no selection"),
        ("exact", "exact insertion"),
        ("unknown", "context unknown"),
    ):
        detailed = replace(awake, dot=dot)
        assert tray_tooltip(detailed) == f"Voice Muffin - awake - {words}"
        assert tray_tooltip(replace(detailed, stale=True)) == (
            f"Voice Muffin - awake - {words} (stale)"
        )
        assert tray_tooltip(replace(detailed, target_blocked=True)) == (
            "Voice Muffin - awake - field not editable"
        )


def test_pystray_adapter_builds_menu_updates_state_and_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native_icons: list[_FakeNativeIcon] = []

    def icon_factory(
        name: str,
        icon: Any,
        title: str,
        menu: _FakeMenu,
    ) -> _FakeNativeIcon:
        native = _FakeNativeIcon(name, icon, title, menu)
        native_icons.append(native)
        return native

    fake_pystray = SimpleNamespace(
        Icon=icon_factory,
        Menu=_FakeMenu,
        MenuItem=_FakeMenuItem,
    )
    monkeypatch.setitem(sys.modules, "pystray", fake_pystray)
    delivered: list[TrayIntent] = []
    adapter = PystrayTrayIcon()

    assert adapter.start(delivered.append)
    native = native_icons[0]
    assert native.name == "voice_muffin"
    assert native.title == "Voice Muffin - off"
    assert native.run_detached_calls == 1
    assert [item.text for item in native.menu.items] == [
        "Show window",
        "Mic toggle",
        "Exit",
    ]
    assert native.menu.items[0].default
    assert not native.menu.items[1].is_enabled()

    adapter.set_state(TrayPresentation(TrayState.AWAKE))
    adapter.set_tooltip("Voice Muffin - awake")
    assert native.update_menu_calls == 1
    assert native.menu.items[1].is_enabled()
    assert native.title == "Voice Muffin - awake"
    awake_image = native.icon
    adapter.set_state(TrayPresentation(TrayState.AWAKE, dot="smart_select"))
    assert native.icon is awake_image
    assert native.update_menu_calls == 1
    adapter.set_state(TrayPresentation(TrayState.AWAKE, target_blocked=True))
    assert native.icon is awake_image
    assert native.update_menu_calls == 1
    adapter.set_state(TrayPresentation(TrayState.ASLEEP))
    assert native.icon is not awake_image
    assert native.menu.items[1].is_enabled()
    adapter.set_state(TrayPresentation(TrayState.AWAKE))
    # Each silhouette colour is drawn once and reused.
    assert native.icon is awake_image

    callback_thread = threading.Thread(
        target=native.menu.items[0].action,
        args=(native, native.menu.items[0]),
    )
    callback_thread.start()
    callback_thread.join(timeout=2.0)
    native.menu.items[1].action(native, native.menu.items[1])
    native.menu.items[2].action(native, native.menu.items[2])
    assert delivered == [
        TrayIntent.SHOW_WINDOW,
        TrayIntent.MIC_TOGGLE,
        TrayIntent.QUIT,
    ]

    adapter.stop()
    assert native.stop_calls == 1


class _FakeTrayIcon:
    def __init__(self, *, start_result: bool = True) -> None:
        self.start_result = start_result
        self.unavailable_reason = (
            None if start_result else "simulated tray failure"
        )
        self.calls: list[tuple[object, ...]] = []
        self.menu_intents: Callable[[TrayIntent], None] | None = None

    def start(self, menu_intents: Callable[[TrayIntent], None]) -> bool:
        self.calls.append(("start",))
        self.menu_intents = menu_intents
        return self.start_result

    def set_state(self, presentation: TrayPresentation) -> None:
        self.calls.append(("state", presentation))

    def set_tooltip(self, text: str) -> None:
        self.calls.append(("tooltip", text))

    def stop(self) -> None:
        self.calls.append(("stop",))


class _FakeWorkers:
    def __init__(self) -> None:
        self.mic_requests: list[tuple[MicState, str]] = []
        self.shutdown_calls = 0

    def request_mic_change(self, action: MicState, *, origin: str) -> bool:
        self.mic_requests.append((action, origin))
        return False

    def shutdown(self) -> bool:
        self.shutdown_calls += 1
        return True


def _bare_shell(
    presenter: Presenter,
    workers: _FakeWorkers,
) -> tuple[VoiceMuffinShell, list[str]]:
    shell = object.__new__(VoiceMuffinShell)
    window_calls: list[str] = []
    shell._tk_thread_id = threading.get_ident()  # type: ignore[attr-defined]
    shell._presenter = presenter  # type: ignore[attr-defined]
    shell._workers = workers  # type: ignore[assignment]
    shell._closing = False  # type: ignore[attr-defined]
    shell._main_visible = True  # type: ignore[attr-defined]
    shell._shutdown_after_id = None  # type: ignore[attr-defined]
    shell._surface_controller = _main_surface_controller()  # type: ignore[attr-defined]
    shell.withdraw = lambda: window_calls.append("withdraw")  # type: ignore[method-assign]
    shell._render = lambda: None  # type: ignore[method-assign]
    shell._show_closing_surface = lambda _target: None  # type: ignore[assignment]
    shell.after = lambda _delay, _callback: "after-id"  # type: ignore[method-assign]
    return shell, window_calls


def _main_surface_controller() -> StartupSurfaceController:
    controller = StartupSurfaceController()
    controller.dispatch(StartupReady())
    controller.dispatch(MainDisplaySucceeded())
    return controller


class _FakeMenuItem:
    def __init__(
        self,
        text: str,
        action: Callable[[Any, Any], None],
        *,
        default: bool = False,
        enabled: bool | Callable[[Any], bool] = True,
    ) -> None:
        self.text = text
        self.action = action
        self.default = default
        self.enabled = enabled

    def is_enabled(self) -> bool:
        if callable(self.enabled):
            return self.enabled(self)
        return self.enabled


class _FakeMenu:
    def __init__(self, *items: _FakeMenuItem) -> None:
        self.items = items


class _FakeNativeIcon:
    def __init__(
        self,
        name: str,
        icon: Any,
        title: str,
        menu: _FakeMenu,
    ) -> None:
        self.name = name
        self.icon = icon
        self.title = title
        self.menu = menu
        self.run_detached_calls = 0
        self.update_menu_calls = 0
        self.stop_calls = 0

    def run_detached(self) -> None:
        self.run_detached_calls += 1

    def update_menu(self) -> None:
        self.update_menu_calls += 1

    def stop(self) -> None:
        self.stop_calls += 1
