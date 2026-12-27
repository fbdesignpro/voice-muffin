# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M136: how the main window opens and feeds the Applications window, and the window itself."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.applications_helpers import applications_service
from tests.test_gui_manager_shell_m133 import FakeManager, shell
from tests.test_manager_presenter_m133 import hidden_root
from voice_muffin.gui.applications.presenter import ApplicationsPresenter
from voice_muffin.gui.authoring_host import AuthoringResult
from voice_muffin.gui.manager.model import RecordRef
from voice_muffin.gui.preferences import (
    GuiPreferences,
    load_gui_preferences,
    save_gui_preferences,
)
from voice_muffin.gui.presenter import (
    ApplicationsPublishedMsg,
    AuthoringResultMsg,
    LexiconPublishedMsg,
    SessionDisplayInfo,
    SessionReadyMsg,
)


def _shell_with_applications(manager: FakeManager | None = None) -> Any:
    target = shell()
    target._applications_manager = manager
    target._applications_dismissed = set()
    target.applications_acknowledged = 0

    def acknowledge() -> None:
        target.applications_acknowledged += 1

    target._workers.acknowledge_applications_publication = acknowledge
    return target


def test_applications_navigation_opens_one_window_without_changing_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = FakeManager()
    target = _shell_with_applications()
    target._presenter.state.active_page = "debug"
    target._workers.submit_authoring = lambda _action: None
    target._preferences = SimpleNamespace(applications_manager_geometry="1200x900+5+5")
    created: list[dict[str, Any]] = []

    def open_window(master: Any, presenter: Any, **kwargs: Any) -> FakeManager:
        assert master is target and isinstance(presenter, ApplicationsPresenter)
        created.append(kwargs)
        return window

    monkeypatch.setattr("voice_muffin.gui.shell.ApplicationsWindow", open_window)
    target._on_navigate("applications")
    target._on_navigate("applications")

    assert len(created) == 1 and created[0]["geometry"] == "1200x900+5+5"
    assert window.forward == 1
    assert target._presenter.state.active_page == "debug"


def test_messages_reach_both_open_managers_and_publications_are_acknowledged() -> None:
    applications, vocabulary = FakeManager(), FakeManager()
    target = _shell_with_applications(applications)
    target._manager = vocabulary
    result = AuthoringResult(4, "value")
    display = SessionDisplayInfo(("general",), "off", "live", "ready")

    for message in (
        AuthoringResultMsg(result),
        ApplicationsPublishedMsg(),
        LexiconPublishedMsg(2),
        SessionReadyMsg(display),
    ):
        target._handle_manager_message(message)

    # Each presenter ignores the operation ids it did not issue.
    assert applications.calls == [("result", result), "published", "refresh"]
    assert vocabulary.calls == [("result", result), "published", "refresh"]
    assert target.applications_acknowledged == 1


def test_an_applications_notice_is_acknowledged_with_no_window_open() -> None:
    target = _shell_with_applications()

    target._handle_manager_message(ApplicationsPublishedMsg())

    assert target.applications_acknowledged == 1


def test_exit_asks_the_applications_window_first() -> None:
    window = FakeManager()
    target = _shell_with_applications(window)

    target._begin_shutdown()

    assert not target._closing
    target._applications_manager = None
    window.after_close()
    assert target._closing


def test_the_windows_geometry_is_remembered(tmp_path: Path) -> None:
    path = tmp_path / "gui-preferences.json"
    save_gui_preferences(GuiPreferences(applications_manager_geometry="1100x900+20+30"), path)

    assert load_gui_preferences(path).applications_manager_geometry == "1100x900+20+30"
    with pytest.raises(ValueError, match="applications_manager_geometry"):
        GuiPreferences(applications_manager_geometry="junk")


def test_both_tabs_render_and_rendering_is_never_an_edit(tmp_path: Path) -> None:
    from voice_muffin.commands.application_preferences import ApplicationPreference
    from voice_muffin.gui.applications.window import ApplicationsWindow

    service = applications_service(tmp_path)
    service.applications_service().store.save_switch_name(
        ApplicationPreference("fat g", r"C:\Apps\fat.exe", "Fat G Main", "fat")
    )
    pending: list[tuple[int, Any]] = []
    windows: list[Any] = []

    def submit(action: Any) -> int:
        pending.append((len(pending) + 100, action))
        return pending[-1][0]

    presenter = ApplicationsPresenter(
        submit, changed=lambda: [value.schedule_render() for value in windows] and None
    )
    root = hidden_root()
    try:
        window = ApplicationsWindow(root, presenter)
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
        presenter.select(RecordRef("settings", "builtin", "google_docs"))
        settle()
        draft = presenter.current.draft
        assert draft is not None and not draft.dirty
        # The note box shows the authored note without that counting as an edit.
        assert window._editors["settings"]._form is not None
        assert window._tree._categories  # application settings fold into two groups
        presenter.select_tab("switch_names")
        settle()
        assert presenter.state.active == "switch_names"
        # One fixed group has nothing to fold: overrides are listed without a heading.
        tree = window._tree._tree
        (item,) = tree.get_children()
        assert tree.item(item, "text") == "switch to fat g" and not window._tree._categories
        presenter.select(RecordRef("switch_names", "user", "fat g"))
        settle()
        assert tree.selection() == (item,)
        presenter.request_close()
        settle()
        assert not window.winfo_exists()
    finally:
        root.destroy()


def test_program_and_title_lists_edit_with_a_button_instead_of_a_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import customtkinter as ctk

    from voice_muffin.gui.manager.widgets import TextListEditor

    root = hidden_root()
    try:
        changed: list[tuple[str, ...]] = []
        editor = TextListEditor(
            root, noun="A program name", on_change=changed.append, edit_button=True,
            reorder=False, edit_title="Edit program name", edit_prompt="Program name:",
        )
        editor.pack()
        editor.render(("chrome", "msedge"), True)
        root.update()
        # Any of them matches, so there is nothing to reorder and no hint to read.
        assert [button.cget("text") for button in editor._buttons] == ["Add", "Edit", "Remove"]
        assert not any(isinstance(child, ctk.CTkLabel) for child in editor.winfo_children())
        asked: list[dict[str, Any]] = []

        def edit_dialog(_master: Any, **options: Any) -> Any:
            asked.append(options)
            return SimpleNamespace(ask=lambda: "brave")

        monkeypatch.setattr("voice_muffin.gui.manager.widgets.TextDialog", edit_dialog)
        edit = next(button for button in editor._buttons if button.cget("text") == "Edit")
        edit.invoke()
        assert asked == [] and changed == []  # Nothing selected: nothing to edit.
        editor._list.selection_set(1)
        edit.invoke()
        assert asked[0]["title"] == "Edit program name" and asked[0]["initial"] == "msedge"
        assert changed == [("chrome", "brave")]
    finally:
        root.destroy()


def test_the_settings_editor_has_no_subtitle() -> None:
    from voice_muffin.gui.applications.tabs import SettingsTab

    # Built-in, customized, or yours: the list's status column already says it.
    assert "subtitle" not in SettingsTab.__dict__
