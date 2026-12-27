# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The GUI must not repaint widgets while presenter state is unchanged."""

from __future__ import annotations

import queue
import threading
from dataclasses import replace
from typing import Any
from unittest.mock import Mock

from voice_muffin.devtools.profile_gui import sample_record
from voice_muffin.gui.presenter import (
    ExplanationUpdatedMsg,
    ExplanationWatchWarningMsg,
    GuiMessage,
    HotkeyDiagnosticsMsg,
    Presenter,
    RuntimeEventMsg,
)
from voice_muffin.gui.shell import VoiceMuffinShell
from voice_muffin.runtime.context_status import ContextStatus
from voice_muffin.runtime.events import ContextStatusChanged


class _RecordingWidget:
    """Minimal stand-in that records every configure and grid transition."""

    def __init__(self) -> None:
        self.configured: list[dict[str, object]] = []
        self.grid_calls: list[str] = []
        self.saved_grid: dict[str, object] | None = None
        self.layout: dict[str, object] | None = None

    def configure(self, **kwargs: object) -> None:
        self.configured.append(dict(kwargs))

    def grid(self, **kwargs: object) -> None:
        self.grid_calls.append("grid")
        self.saved_grid = dict(kwargs)
        self.layout = dict(kwargs)

    def grid_remove(self) -> None:
        self.grid_calls.append("grid_remove")
        self.layout = None

    def grid_forget(self) -> None:
        self.grid_calls.append("grid_forget")
        self.saved_grid = None
        self.layout = None

    def replay_scaling(self) -> None:
        # CTk replays its saved geometry call on a DPI/widget scaling change.
        if self.saved_grid is not None:
            self.layout = dict(self.saved_grid)

    def tkraise(self) -> None:
        self.grid_calls.append("tkraise")


def _bare_shell() -> Any:
    shell = object.__new__(VoiceMuffinShell)
    shell._tk_thread_id = threading.get_ident()
    shell._applied_options = {}
    return shell


def test_apply_options_forwards_only_changed_values() -> None:
    shell = _bare_shell()
    widget = _RecordingWidget()

    shell._apply_options(widget, text="Ready", state="normal")
    shell._apply_options(widget, text="Ready", state="normal")
    shell._apply_options(widget, text="Ready", state="disabled")

    assert widget.configured == [
        {"text": "Ready", "state": "normal"},
        {"state": "disabled"},
    ]


def test_set_gridded_toggles_only_on_visibility_change() -> None:
    shell = _bare_shell()
    widget = _RecordingWidget()

    shell._set_gridded(widget, False)
    shell._set_gridded(widget, False)
    shell._set_gridded(widget, True)
    shell._set_gridded(widget, True)
    shell._set_gridded(widget, False)

    assert widget.grid_calls == ["grid_remove", "grid", "grid_remove"]


def test_context_card_renders_idempotently() -> None:
    shell = _bare_shell()
    widgets = {
        name: _RecordingWidget()
        for name in (
            "target", "source", "text", "insertion_mode", "selection", "hint",
        )
    }
    shell._context_values = widgets
    clock = [100.0]
    presenter = Presenter(clock=lambda: clock[0])
    shell._presenter = presenter
    presenter.navigate_intent("debug")

    shell._render_context_status()
    shell._render_context_status()
    assert all(len(widget.configured) == 1 for widget in widgets.values())
    assert widgets["target"].configured[0]["text"] == "No status yet"

    presenter.apply(
        RuntimeEventMsg(
            ContextStatusChanged(
                utterance_id="u1",
                source="endpoint",
                status=ContextStatus(
                    target="ok",
                    target_reason="reliable",
                    text="document",
                    text_reason="document_complete",
                    continuity="none",
                    continuity_reason="no_chain",
                    environment_generation=1,
                    is_password=False,
                    captured_left_context=True,
                ),
                captured_monotonic=100.0,
                app_name="notepad",
                window_title="Untitled - Notepad",
                focus_role="document",
            )
        )
    )
    shell._render_context_status()
    shell._render_context_status()
    assert all(len(widget.configured) == 2 for widget in widgets.values())
    assert widgets["source"].configured[-1]["text"] == "last utterance, 0 s ago"

    # Only the age moved: one label changes, the rest stay untouched.
    clock[0] = 101.5
    assert presenter.tick()
    shell._render_context_status()
    assert len(widgets["source"].configured) == 3
    assert widgets["source"].configured[-1] == {"text": "last utterance, 1 s ago"}
    assert all(
        len(widget.configured) == 2
        for name, widget in widgets.items()
        if name != "source"
    )

    presenter.navigate_intent("home")
    clock[0] = 110.0
    assert presenter.tick()
    shell._render_context_status()
    assert len(widgets["source"].configured) == 3
    presenter.navigate_intent("debug")
    shell._render_context_status()
    assert widgets["source"].configured[-1]["text"] == "last utterance, 10 s ago"


def test_navigation_repaints_only_when_the_selected_page_moves() -> None:
    shell = _bare_shell()
    buttons = {page: _RecordingWidget() for page in ("home", "debug", "vocabulary")}
    shell._nav_buttons = buttons
    shell._home_page = _RecordingWidget()
    shell._debug_page = _RecordingWidget()
    shell._rendered_page = None

    shell._render_navigation("home")
    initial = {page: len(button.configured) for page, button in buttons.items()}
    for _ in range(20):
        shell._render_navigation("home")

    assert all(
        len(buttons[page].configured) == count for page, count in initial.items()
    )
    # Inactive pages are unmapped, not stacked, so Home layouts never touch them.
    assert shell._home_page.grid_calls == ["grid"]
    assert shell._debug_page.grid_calls == ["grid_forget"]
    # Tabs only toggle selection; DEBUG's subdued text is fixed when it is built.
    assert buttons["home"].configured[-1] == {"selected": True}
    assert buttons["debug"].configured[-1] == {"selected": False}

    shell._render_navigation("debug")

    # Only the outgoing and incoming buttons change tint.
    assert len(buttons["home"].configured) == initial["home"] + 1
    assert len(buttons["debug"].configured) == initial["debug"] + 1
    assert buttons["debug"].configured[-1] == {"selected": True}
    assert len(buttons["vocabulary"].configured) == initial["vocabulary"]
    assert shell._home_page.grid_calls == ["grid", "grid_forget"]
    assert shell._debug_page.grid_calls == ["grid_forget", "grid"]

    pages = {
        "home": shell._home_page,
        "debug": shell._debug_page,
    }
    for selected in ("home", "debug"):
        assert shell._render_navigation(selected)
        for frame in pages.values():
            frame.replay_scaling()
        assert not shell._render_navigation(selected)
        for page, frame in pages.items():
            # Pages share the window row under the navigation island.
            assert frame.layout == (
                {"row": 2, "column": 0, "sticky": "nsew"}
                if page == selected else None
            )


def test_discard_log_card_destroys_the_card_once_and_forgets_its_state() -> None:
    shell = _bare_shell()
    view = Mock()
    key = ("session", "record")
    shell._log_cards = {key: view}
    shell._rendered_log_revisions = {key: 1}
    shell._rendered_log_rows = {key: 0}
    shell._log_feedback = {key: "Copied"}

    shell._discard_log_card(key)
    shell._discard_log_card(key)

    view.frame.destroy.assert_called_once_with()
    assert shell._log_cards == {}
    assert shell._rendered_log_revisions == {}
    assert shell._rendered_log_rows == {}
    assert shell._log_feedback == {}


def test_message_pump_renders_only_when_a_message_was_delivered() -> None:
    shell = _bare_shell()
    messages: queue.Queue[GuiMessage] = queue.Queue()
    renders: list[int] = []
    shell._messages = messages
    shell._presenter = Presenter()
    shell._closing = False
    shell._pump_after_id = None
    shell._render = lambda: renders.append(1)
    shell._sync_tray = lambda: None
    shell.after = lambda _delay, _callback: "after-id"

    for _ in range(20):
        shell._pump_messages()
    assert renders == []

    messages.put(HotkeyDiagnosticsMsg("hotkey status=disabled binding=- detail=-"))
    shell._pump_messages()
    assert renders == [1]

    for _ in range(20):
        shell._pump_messages()
    assert renders == [1]


def test_home_retains_debug_messages_without_painting_and_debug_catches_up() -> None:
    shell = _bare_shell()
    clock = [100.0]
    shell._presenter = Presenter(clock=lambda: clock[0])
    shell._messages = queue.Queue()
    shell._closing = False
    shell._render = Mock()
    shell._sync_tray = Mock()
    shell._render_context_status = Mock()
    record = sample_record(1)
    newer = replace(record, revision=2, explanation=replace(record.explanation, revision=2))
    shell._messages.put(ExplanationUpdatedMsg(record))
    shell._messages.put(ExplanationUpdatedMsg(newer))
    shell._messages.put(ExplanationWatchWarningMsg("test warning"))
    shell._messages.put(RuntimeEventMsg(ContextStatusChanged(
        utterance_id="u1",
        source="endpoint",
        status=ContextStatus(
            target="ok",
            target_reason="reliable",
            text="document",
            text_reason="document_complete",
            continuity="none",
            continuity_reason="no_chain",
            environment_generation=1,
            is_password=False,
            captured_left_context=True,
        ),
        captured_monotonic=100.0,
    )))
    assert shell._pump_once()
    shell._render.assert_not_called()
    shell._render_context_status.assert_not_called()
    shell._sync_tray.assert_called_once()
    assert shell._presenter.state.log_records == (newer,)

    clock[0] = 200.0
    assert shell._pump_once()
    shell._render_context_status.assert_not_called()
    # Home must not interfere with the tray staleness signal.
    assert shell._presenter.state.context_status.stale
    assert shell._sync_tray.call_count == 2

    shell._logs_scroll = Mock(ready=True)
    shell._render_log_records = Mock()
    shell._presenter.navigate_intent("debug")
    shell._render_latest_logs()
    shell._render_log_records.assert_called_once_with((newer,), ("test warning",))
    shell._messages.put(ExplanationUpdatedMsg(sample_record(2)))
    assert shell._pump_once()
    shell._render.assert_called_once()


def test_copy_feedback_expiry_on_home_is_retained_without_repainting() -> None:
    shell = _bare_shell()
    shell._presenter = Presenter()
    key = (1, "utterance")
    view = Mock()
    shell._log_cards = {key: view}
    shell._log_feedback = {key: "Copied"}
    shell._set_copy_feedback(key, None)
    view.set_feedback.assert_not_called()
    assert shell._log_feedback == {}
