# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M133B: how the main window opens, feeds and closes the Commands window, and the window."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.commands_helpers import commands_service
from tests.test_gui_manager_shell_m133 import FakeManager, shell
from tests.test_manager_presenter_m133 import hidden_root
from voice_muffin.gui.authoring_host import AuthoringResult
from voice_muffin.gui.commands.keys import chord_from_key
from voice_muffin.gui.commands.presenter import CommandsPresenter
from voice_muffin.gui.manager.model import RecordRef
from voice_muffin.gui.preferences import (
    GuiPreferences,
    load_gui_preferences,
    save_gui_preferences,
)
from voice_muffin.gui.presenter import (
    AuthoringResultMsg,
    EnvironmentAppliedMsg,
    SessionDisplayInfo,
    SessionReadyMsg,
)


def _shell_with_commands(window: Any = None) -> Any:
    target = shell()
    target._applications_manager = None
    target._commands_manager = window
    target._commands_dismissed = set()
    target._preferences = GuiPreferences()
    return target


class _ClosingWindow(FakeManager):
    def __init__(self, *, pending: bool, continuing: bool = False) -> None:
        super().__init__()
        self.continuing = continuing
        self.presenter.pending_apply = pending  # type: ignore[attr-defined]


def test_commands_navigation_opens_one_window_without_changing_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = FakeManager()
    target = _shell_with_commands()
    target._presenter.state.active_page = "debug"
    target._workers.submit_authoring = lambda _action: None
    target._preferences = GuiPreferences(commands_manager_geometry="1200x900+5+5")
    created: list[dict[str, Any]] = []

    def open_window(master: Any, presenter: Any, **kwargs: Any) -> FakeManager:
        assert master is target and isinstance(presenter, CommandsPresenter)
        created.append(kwargs)
        return window

    monkeypatch.setattr("voice_muffin.gui.shell.CommandsWindow", open_window)
    target._on_navigate("commands")
    target._on_navigate("commands")

    assert len(created) == 1 and created[0]["geometry"] == "1200x900+5+5"
    assert window.forward == 1
    assert target._presenter.state.active_page == "debug"


def test_results_and_applies_reach_the_commands_window() -> None:
    window = FakeManager()
    target = _shell_with_commands(window)
    result = AuthoringResult(4, "value")

    for message in (
        AuthoringResultMsg(result),
        EnvironmentAppliedMsg("applied", True, "awake"),
        SessionReadyMsg(SessionDisplayInfo(("general",), "off", "live", "ready")),
    ):
        target._handle_manager_message(message)

    assert window.calls == [("result", result), ("applied", ""), "refresh"]


@pytest.mark.parametrize(
    ("pending", "continuing", "environment", "applies"),
    [
        (True, False, True, True),
        (False, False, True, False),
        # Closing on the way to quitting must not start a rebuild.
        (True, True, True, False),
        (True, False, False, False),
    ],
)
def test_closing_with_saved_changes_applies_them(
    tmp_path: Path, pending: bool, continuing: bool, environment: bool, applies: bool
) -> None:
    window = _ClosingWindow(pending=pending, continuing=continuing)
    target = _shell_with_commands(window)
    target._preferences_path = tmp_path / "gui-preferences.json"
    target._workers.environment = object() if environment else None
    requested: list[bool] = []
    target._request_environment_apply = lambda: requested.append(True) or True

    target._on_commands_closed("1000x800+1+1")

    assert target._commands_manager is None
    assert bool(requested) is applies
    assert load_gui_preferences(target._preferences_path).commands_manager_geometry == (
        "1000x800+1+1"
    )


def test_exit_asks_the_commands_window_first() -> None:
    window = FakeManager()
    target = _shell_with_commands(window)

    target._begin_shutdown()

    assert not target._closing
    target._commands_manager = None
    window.after_close()
    assert target._closing


def test_the_windows_geometry_is_remembered(tmp_path: Path) -> None:
    path = tmp_path / "gui-preferences.json"
    save_gui_preferences(GuiPreferences(commands_manager_geometry="1100x900+20+30"), path)

    assert load_gui_preferences(path).commands_manager_geometry == "1100x900+20+30"
    with pytest.raises(ValueError, match="commands_manager_geometry"):
        GuiPreferences(commands_manager_geometry="junk")


@pytest.mark.parametrize(
    ("keysym", "state", "chord"),
    [
        ("z", 0x0004, "c-z"),
        ("Tab", 0x0005, "cs-tab"),
        ("F5", 0x20000, "a-f5"),
        ("Prior", 0, "pgup"),
        ("Return", 0, "enter"),
        ("Control_L", 0x0004, None),
        ("dead_acute", 0, None),
    ],
)
def test_a_key_press_becomes_pack_chord_syntax(keysym: str, state: int, chord: str | None) -> None:
    assert chord_from_key(keysym, state) == chord


def test_the_window_renders_built_in_entries_without_editing(tmp_path: Path) -> None:
    # Shipped packs have no variants or formatters; tests/private renders those
    # from the private optional packs.
    render_entries_without_editing(
        tmp_path, (("macros", "core.editing.undo"), ("builtin_actions", "edit.select_text"))
    )


def render_entries_without_editing(tmp_path: Path, entries: tuple[tuple[str, str], ...]) -> None:
    """Show each built-in entry in the real window and check nothing becomes an edit."""
    from voice_muffin.gui.commands.window import CommandsWindow

    service = commands_service(tmp_path)
    pending: list[tuple[int, Any]] = []
    windows: list[Any] = []

    def submit(action: Any) -> int:
        pending.append((len(pending) + 100, action))
        return pending[-1][0]

    presenter = CommandsPresenter(
        submit, changed=lambda: [value.schedule_render() for value in windows] and None
    )
    root = hidden_root()
    try:
        window = CommandsWindow(root, presenter)
        windows.append(window)

        def settle() -> None:
            for _ in range(10):
                while pending:
                    operation_id, action = pending.pop(0)
                    try:
                        result = AuthoringResult(operation_id, action(service))
                    except Exception as exc:  # noqa: BLE001 -- as the worker reports it.
                        result = AuthoringResult(operation_id, error=exc)
                    presenter.on_result(result)
                root.update()

        settle()
        for tab, entry_id in entries:
            presenter.select_tab(tab)
            presenter.select(RecordRef(tab, "builtin", entry_id))
            settle()
            draft = presenter.current.draft
            assert draft is not None and draft.ref is not None and draft.ref.id == entry_id
            # Showing an entry never counts as an edit.
            assert not draft.dirty
            assert window._editors[tab]._part["frame"].winfo_ismapped()
        presenter.select_tab("builtin_actions")
        presenter.add()
        settle()
        presenter.set_builtin_action("set_show_mode", {"mode": "sticky"})
        settle()
        picker = window._editors["builtin_actions"]._part["picker"]
        assert picker._menu.get() == "Show mode"
        presenter.cancel()
        presenter.request_close()
        settle()
        assert not window.winfo_exists()
    finally:
        root.destroy()


def test_dialog_lists_return_pairs_that_keep_their_type() -> None:
    from voice_muffin.commands.forms import SLOT_FORMS
    from voice_muffin.gui.commands.dialogs import FormDialog

    root = hidden_root()
    try:
        form = SLOT_FORMS["choice"]
        dialog = FormDialog(
            root, title="choice", fields=form.fields,
            values={"choices": (("small", 1), ("big", "B")), "default": ""},
        )
        read = dialog._readers["choices"]
        assert read() == (("small", 1), ("big", "B"))
        box = next(
            child for child in dialog.card.winfo_children() if child.winfo_class() == "Frame"
            and hasattr(child, "get") and "small" in child.get("1.0", "end")
        )
        box.delete("1.0", "end")
        box.insert("1.0", "small = 2\nbig = B")
        assert read() == (("small", "2"), ("big", "B"))
        dialog.destroy()
    finally:
        root.destroy()

