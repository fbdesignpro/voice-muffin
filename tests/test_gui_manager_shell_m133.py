# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""How the main window owns, feeds, and closes the Vocabulary Manager (V133-6, V133-9)."""

from __future__ import annotations

import queue
from types import SimpleNamespace
from typing import Any

import pytest

from voice_muffin.gui.authoring_host import AuthoringResult
from voice_muffin.gui.presenter import (
    AuthoringResultMsg,
    EnvironmentAppliedMsg,
    LexiconPublishedMsg,
    Presenter,
    SessionDisplayInfo,
    SessionReadyMsg,
)
from voice_muffin.gui.shell import VoiceMuffinShell


class FakeManager:
    def __init__(self) -> None:
        self.calls: list[object] = []
        self.forward = 0
        self.after_close: Any = None
        self.presenter = SimpleNamespace(
            on_result=lambda value: self.calls.append(("result", value)),
            published=lambda: self.calls.append("published"),
            applied=lambda error: self.calls.append(("applied", error)),
            refresh=lambda: self.calls.append("refresh"),
        )

    def bring_forward(self) -> None:
        self.forward += 1

    def close_then(self, callback: Any) -> None:
        self.after_close = callback


def shell(*, manager: FakeManager | None = None, phase: str = "ready") -> Any:
    result: Any = object.__new__(VoiceMuffinShell)
    result._presenter = Presenter()
    result._presenter.state.phase = phase
    result._presenter.state.environment_ready = True
    result._manager = manager
    result._closing = False
    result._input_transition = False
    result._assert_tk_thread = lambda: None
    result._render = lambda: None
    result._main_visible = True
    result.after = lambda *_: "after-id"
    result._dispatch_surface = lambda _event: None
    result._messages = queue.Queue()
    result.acknowledged = 0
    result.applied = 0

    def acknowledge() -> None:
        result.acknowledged += 1

    def apply() -> bool:
        result.applied += 1
        return True

    result._workers = SimpleNamespace(
        acknowledge_publication=acknowledge,
        apply_saved_configuration=apply,
        environment=None,
        shutdown=lambda: None,
    )
    return result


def test_opening_again_brings_the_one_window_forward() -> None:
    manager = FakeManager()
    target = shell(manager=manager)
    target._on_open_manager()
    target._on_open_manager()
    assert manager.forward == 2
    assert target._manager is manager


@pytest.mark.parametrize("page", ["home", "debug"])
def test_vocabulary_navigation_opens_the_manager_without_changing_pages(
    page: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = FakeManager()
    target = shell(phase="running")
    target._presenter.state.active_page = page
    target._presenter.state.mic_state = "asleep"
    target._workers.submit_authoring = lambda _action: None
    target._manager_dismissed = set()
    target._preferences = SimpleNamespace(vocabulary_manager_geometry="")
    created = []

    def open_window(master: Any, presenter: Any, **kwargs: Any) -> FakeManager:
        created.append((master, presenter, kwargs))
        return manager

    monkeypatch.setattr("voice_muffin.gui.shell.ManagerWindow", open_window)
    target._on_navigate("vocabulary")
    assert len(created) == 1
    assert created[0][0] is target and target._manager is manager
    target._on_navigate("vocabulary")
    assert len(created) == 1
    assert manager.forward == 1
    assert target._presenter.state.active_page == page
    assert target._presenter.state.phase == "running"
    assert target._presenter.state.mic_state == "asleep"


def test_each_message_reaches_the_open_manager_once() -> None:
    manager = FakeManager()
    target = shell(manager=manager)
    result = AuthoringResult(1, "value")
    display = SessionDisplayInfo(("general",), "off", "live", "ready")
    for message in (
        AuthoringResultMsg(result),
        LexiconPublishedMsg(3),
        EnvironmentAppliedMsg("applied", True),
        EnvironmentAppliedMsg("restored", True, error_text="broken"),
        # The files may have changed owner, so the manager rereads them.
        SessionReadyMsg(display),
    ):
        target._handle_manager_message(message)
    assert manager.calls == [
        ("result", result), "published", ("applied", ""), ("applied", "broken"), "refresh",
    ]


def test_a_publication_is_acknowledged_even_with_no_manager_open() -> None:
    # Without this, the next publication would never be announced.
    target = shell()
    target._handle_manager_message(LexiconPublishedMsg(1))
    assert target.acknowledged == 1


def test_exit_asks_the_manager_first_and_continues_only_when_it_closes() -> None:
    manager = FakeManager()
    target = shell(manager=manager)
    target._begin_shutdown()
    # Declining the unsaved-change question simply never runs the callback.
    assert not target._closing
    assert not target._presenter.state.quitting
    target._manager = None
    manager.after_close()
    assert target._closing and target._presenter.state.quitting


@pytest.mark.parametrize("phase", ["ready", "running"])
def test_apply_enters_the_operation_only_at_a_safe_boundary(phase: str) -> None:
    target = shell(phase=phase)
    assert target._request_environment_apply()
    assert target.applied == 1
    assert target._presenter.state.applying
    # A second request while one is running is refused and starts nothing.
    assert not target._request_environment_apply()
    assert target.applied == 1


def test_apply_is_refused_during_an_input_device_switch() -> None:
    target = shell()
    target._input_transition = True
    assert not target._request_environment_apply()
    assert target.applied == 0
    assert not target._presenter.state.applying


def test_an_apply_the_worker_cannot_start_returns_to_the_previous_phase() -> None:
    target = shell(phase="running")
    target._presenter.state.mic_state = "asleep"
    target._workers.apply_saved_configuration = lambda: False
    assert not target._request_environment_apply()
    assert target._presenter.state.phase == "running"
    # A running state without a microphone state is one the tray cannot show.
    assert target._presenter.state.mic_state == "asleep"
    assert target._presenter.state.tray_state is not None
    assert not target._presenter.state.applying


def test_the_active_identity_is_the_running_environments() -> None:
    target = shell()
    assert target._active_punctuation_digest() is None
    identity = SimpleNamespace(semantic_digest="abc")
    catalog = SimpleNamespace(identity=identity)
    target._workers.environment = SimpleNamespace(
        config=SimpleNamespace(spoken_punctuation_catalog=catalog)
    )
    assert target._active_punctuation_digest() == "abc"
