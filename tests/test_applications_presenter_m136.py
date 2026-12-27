# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M136: the Applications manager's presenter, without a window."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import pytest

from tests.applications_helpers import NOTES_WINDOW, ApplicationsHarness, applications_service
from voice_muffin.commands.application_preferences import ApplicationPreference
from voice_muffin.commands.loader import load_pack_file
from voice_muffin.commands.model import OpRememberApplication
from voice_muffin.commands.resolver import CommandResolver
from voice_muffin.context.model import ContextSnapshot
from voice_muffin.gui.manager.model import RecordRef
from voice_muffin.platform.open_windows import OpenWindow, OpenWindows

DOCS = RecordRef("settings", "builtin", "google_docs")
FAT = ApplicationPreference("fat g", r"C:\Apps\fat.exe", "Fat G Main", "fat")


@pytest.fixture
def harness(tmp_path: Path) -> ApplicationsHarness:
    return ApplicationsHarness(applications_service(tmp_path))


def _row(harness: ApplicationsHarness, ref: RecordRef) -> object:
    row = harness.presenter.current.items.row(ref)
    assert row is not None
    return row


def test_built_in_entries_are_listed_with_their_state(harness: ApplicationsHarness) -> None:
    presenter = harness.presenter
    assert _row(harness, DOCS).status == "Built-in"  # type: ignore[attr-defined]

    presenter.select(DOCS)
    presenter.edit("note", "Turn braille on first.")
    presenter.save()
    harness.run()

    assert _row(harness, DOCS).status == "Built-in (customized)"  # type: ignore[attr-defined]
    assert [action.label for action in presenter.editor().actions] == [
        "Disable", "Restore default",
    ]
    presenter.run_action("disable")
    harness.run()
    assert _row(harness, DOCS).status == "Built-in (disabled)"  # type: ignore[attr-defined]
    presenter.select(DOCS)
    presenter.run_action("restore")
    harness.run()
    assert _row(harness, DOCS).status == "Built-in"  # type: ignore[attr-defined]
    assert harness.store.snapshot().settings.overrides == {}


def test_the_docs_entry_explains_its_built_in_check(harness: ApplicationsHarness) -> None:
    harness.presenter.select(DOCS)

    notes = harness.presenter.editor().notes

    assert any("Google Docs exposes its document text" in note for note in notes)


def test_a_new_application_is_saved_and_reopened(harness: ApplicationsHarness) -> None:
    presenter = harness.presenter
    presenter.add()
    for name, value in (
        ("label", "Notepad"), ("programs", ("notepad",)), ("typing", "exact"),
        ("note", "My scratch pad."),
    ):
        presenter.edit(name, value)
    presenter.save()
    harness.run()

    draft = presenter.current.draft
    assert draft is not None and draft.ref == RecordRef("settings", "user", "app_notepad")
    assert not draft.dirty
    entry = harness.store.snapshot().catalog.entry("app_notepad")
    assert entry is not None and entry.definition.behaviors.typing == "exact"
    assert _row(harness, draft.ref).status == "Custom"  # type: ignore[attr-defined]


def test_an_invalid_application_keeps_the_draft_and_marks_the_field(
    harness: ApplicationsHarness,
) -> None:
    presenter = harness.presenter
    presenter.add()
    presenter.edit("label", "Nothing to match")
    presenter.save()
    harness.run()

    draft = presenter.current.draft
    assert draft is not None and draft.ref is None
    assert "program name or a window title text" in draft.error
    assert presenter.state.status.startswith("Not saved")


def test_unsaved_changes_are_asked_about_before_switching_tabs(
    harness: ApplicationsHarness,
) -> None:
    presenter = harness.presenter
    presenter.select(DOCS)
    presenter.edit("note", "Changed.")

    presenter.select_tab("switch_names")

    assert presenter.state.guard == "switching tabs"
    presenter.resolve_guard("discard")
    assert presenter.state.active == "switch_names"


def test_the_window_picker_searches_every_column(tmp_path: Path) -> None:
    outlook = OpenWindow("Inbox - Outlook", "outlook", r"C:\Office\outlook.exe")
    harness = ApplicationsHarness(
        applications_service(tmp_path, windows=OpenWindows((outlook, NOTES_WINDOW)))
    )
    presenter = harness.presenter
    presenter.select_tab("switch_names")
    presenter.add()
    harness.run()

    def found(search: str) -> list[str]:
        return [cells[0] for _index, cells in presenter.window_choices(search)]

    assert found("") == ["outlook", "notes"]
    assert found("OFFICE") == ["outlook"]  # the program file
    assert found("scratch") == ["notes"]  # the window title
    assert found("notes") == ["notes"]  # the application


def test_the_overrides_tab_says_how_to_teach_one_by_voice(harness: ApplicationsHarness) -> None:
    presenter = harness.presenter
    assert presenter.editor().help == ""
    presenter.select_tab("switch_names")
    view = presenter.editor()
    assert view.draft is None and view.help
    # The spoken steps must name the command that really starts teaching.
    said = re.search(r"Say “([^”]+)”", view.help)
    assert said is not None
    specs = load_pack_file(Path("config/commands/core.windows.yaml")).specs
    result = CommandResolver(specs).resolve(said.group(1), "help", ContextSnapshot())
    assert result.plan is not None and result.plan.ops == (OpRememberApplication(),)


def test_a_switch_name_starts_from_a_picked_window(tmp_path: Path) -> None:
    harness = ApplicationsHarness(applications_service(tmp_path, known={"notes"}))
    presenter = harness.presenter
    presenter.select_tab("switch_names")

    presenter.add()
    harness.run()
    assert presenter.window_choices() == (
        ("0", (NOTES_WINDOW.app_name, NOTES_WINDOW.executable, NOTES_WINDOW.title)),
    )
    presenter.pick_window("0")
    assert presenter.state.choosing_window == ()
    # Nothing saved yet, so nothing to delete.
    assert presenter.editor().actions == ()
    presenter.edit("phrase", "Notes")
    presenter.save()
    harness.run()

    saved = harness.store.snapshot().switch_names.find("notes")
    assert saved is not None and saved.executable == NOTES_WINDOW.executable
    assert presenter.state.status == "Saved: switch to notes."
    assert [action.label for action in presenter.editor().actions] == ["Delete"]


def test_no_window_to_pick_says_so(tmp_path: Path) -> None:
    harness = ApplicationsHarness(
        applications_service(tmp_path, windows=OpenWindows(unavailable="Windows only."))
    )
    presenter = harness.presenter
    presenter.select_tab("switch_names")

    presenter.add()
    harness.run()

    assert presenter.state.choosing_window == ()
    assert presenter.state.status == "Windows only."


def test_an_unknown_word_refuses_the_save(tmp_path: Path) -> None:
    harness = ApplicationsHarness(applications_service(tmp_path, known={"fat"}))
    harness.store.save_switch_name(replace(FAT, phrase="fat"))
    harness.presenter.published()
    harness.run()
    presenter = harness.presenter
    presenter.select_tab("switch_names")
    presenter.select(RecordRef("switch_names", "user", "fat"))

    presenter.edit("phrase", "fat g")
    presenter.save()
    harness.run()

    draft = presenter.current.draft
    assert draft is not None and "Not in the recognizer's vocabulary: g" in draft.error
    assert harness.store.snapshot().switch_names.find("fat") is not None


def test_a_name_taught_by_voice_appears_after_the_publication(
    harness: ApplicationsHarness,
) -> None:
    harness.store.save_switch_name(FAT)

    harness.presenter.published()
    harness.run()

    rows = harness.presenter.tab_states["switch_names"].items.groups()[0].rows
    assert [row.label for row in rows] == ["switch to fat g"]


def test_unchecked_words_are_noted(harness: ApplicationsHarness) -> None:
    harness.store.save_switch_name(replace(FAT, phrase="big fat"))
    harness.presenter.published()
    harness.run()
    presenter = harness.presenter
    presenter.select_tab("switch_names")
    presenter.select(RecordRef("switch_names", "user", "big fat"))

    notes = presenter.editor().notes

    assert notes == ("Words are checked once Voice Muffin is loaded.",)


def test_a_file_that_did_not_load_locks_its_tab_and_offers_start_over(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "applications"
    folder.mkdir()
    (folder / "switch-names.json").write_text("{bad", encoding="utf-8")
    harness = ApplicationsHarness(applications_service(tmp_path))
    presenter = harness.presenter

    (problem,) = presenter.problems()
    assert (problem.tab, problem.severity) == ("switch_names", "error")
    presenter.select_tab("switch_names")
    assert presenter.locked
    presenter.add()
    assert presenter.state.status.startswith("Nothing can be saved")
    start_over = next(action for action in problem.actions if action.id == "start_over")
    presenter.run_problem_action(problem, start_over)
    harness.run()
    assert presenter.problems() == () and not presenter.locked


def test_a_kept_change_to_a_missing_built_in_can_be_removed(harness: ApplicationsHarness) -> None:
    settings = harness.store.settings_path
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(
        '{"schema_version": 1, "applications": {}, "overrides": {}, "disabled": ["gone"]}',
        encoding="utf-8",
    )
    harness.presenter.reload_files()
    harness.run()

    (problem,) = harness.presenter.problems()
    assert problem.id == "stale:settings:gone"
    remove = next(action for action in problem.actions if action.id == "remove_stale")
    harness.presenter.run_problem_action(problem, remove)
    harness.run()
    assert harness.presenter.problems() == ()
