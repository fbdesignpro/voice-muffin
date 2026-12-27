# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M133B: the Commands manager's presenter, headless, over an isolated commands.json."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.commands_helpers import CommandsHarness, commands_service
from voice_muffin.commands.forms import ActionDraft
from voice_muffin.commands.user_layer import COMMANDS_FILE_NAME


@pytest.fixture
def harness(tmp_path: Path) -> CommandsHarness:
    return CommandsHarness(commands_service(tmp_path))


def _new_text_command(harness: CommandsHarness, phrase: str, text: str) -> None:
    harness.presenter.add()
    harness.edit(spoken=(phrase,), actions=(ActionDraft("text", {"text": text}),))


def test_built_ins_are_listed_by_category_with_their_state(harness: CommandsHarness) -> None:
    row = harness.presenter.current.items.row(
        harness.presenter.tabs["macros"].ref("builtin", "core.editing.undo")
    )

    assert row is not None
    assert (row.label, row.category, row.status) == ("undo [<n>]", "editing", "Built-in")
    assert harness.presenter.state.apply == "none"


def test_a_new_command_waits_for_apply_as_soon_as_it_is_saved(harness: CommandsHarness) -> None:
    _new_text_command(harness, "sign it", "Regards")

    harness.presenter.save()
    harness.step()  # the save itself; its refresh has not run yet

    assert harness.presenter.pending_apply
    harness.run()
    assert harness.row_status("user.sign_it") == "Custom"
    assert harness.presenter.state.status == "Saved — apply changes"
    assert harness.presenter.state.apply == "unapplied"


def test_apply_asks_the_shell_and_clears_once_active(harness: CommandsHarness) -> None:
    _new_text_command(harness, "sign it", "Regards")
    harness.presenter.save()
    harness.run()

    harness.presenter.apply()
    assert harness.apply_requests == 1
    assert harness.presenter.state.apply == "applying"
    harness.active_digest = harness.service.commands_service().saved_digest()
    harness.presenter.applied()
    harness.run()

    assert harness.presenter.state.apply == "none"
    assert not harness.presenter.pending_apply


def test_moving_a_built_in_needs_no_apply(harness: CommandsHarness) -> None:
    ref = harness.presenter.tabs["macros"].ref("builtin", "core.editing.undo")

    harness.presenter.move_entry(ref, "navigation")
    harness.run()

    assert harness.presenter.current.items.row(ref).category == "navigation"  # type: ignore[union-attr]
    assert harness.presenter.state.apply == "none"


def test_editing_a_built_in_customizes_and_restore_brings_it_back(
    harness: CommandsHarness,
) -> None:
    harness.open("core.editing.undo")
    harness.edit(spoken=("undo [<n>]", "revert edit [<n>]"))
    harness.presenter.save()
    harness.run()
    assert harness.row_status("core.editing.undo") == "Built-in (customized)"
    assert any(
        note.startswith("Built-in default: undo [<n>]") for note in harness.presenter.editor().notes
    )

    harness.presenter.run_action("restore")
    harness.run()

    assert harness.row_status("core.editing.undo") == "Built-in"


def test_disable_and_enable_apply_at_once_and_raise_no_problem(
    harness: CommandsHarness,
) -> None:
    harness.open("core.editing.undo")

    harness.presenter.run_action("disable")
    harness.run()
    assert harness.row_status("core.editing.undo") == "Built-in (disabled)"
    # A normal choice: applied right away, and never listed as a problem.
    assert harness.apply_requests == 1
    assert harness.presenter.state.apply == "applying"
    assert harness.presenter.problems() == ()
    harness.active_digest = harness.service.commands_service().saved_digest()
    harness.presenter.applied()
    harness.run()

    harness.open("core.editing.undo")
    harness.presenter.run_action("enable")
    harness.run()
    assert harness.row_status("core.editing.undo") == "Built-in"
    assert harness.apply_requests == 2


def test_a_saved_edit_waits_for_apply_without_a_problem(harness: CommandsHarness) -> None:
    harness.open("core.editing.undo")
    harness.edit(spoken=("undo [<n>]", "revert edit [<n>]"))

    harness.presenter.save()
    harness.run()

    assert harness.presenter.state.apply == "unapplied"
    assert harness.apply_requests == 0
    assert harness.presenter.problems() == ()


def test_a_conflicting_phrase_is_refused_on_the_phrase_field(harness: CommandsHarness) -> None:
    _new_text_command(harness, "grid off", "u")

    harness.presenter.save()
    harness.run()

    draft = harness.presenter.current.draft
    assert draft is not None and draft.ref is None
    assert "spoken" in draft.error_fields
    assert "duplicates" in draft.error
    assert not (harness.service.commands_service().store.path).exists()


def test_a_value_that_is_not_a_number_is_refused_on_the_actions(
    harness: CommandsHarness,
) -> None:
    harness.presenter.add()
    harness.edit(spoken=("wait a bit",), actions=(ActionDraft("pause", {"ms": "soon"}),))

    harness.presenter.save()
    harness.run()

    draft = harness.presenter.current.draft
    assert draft is not None and draft.error_fields == ("actions",)


def test_each_tab_lists_and_adds_only_its_kind(harness: CommandsHarness) -> None:
    assert harness.tab_of("core.editing.undo") == "macros"
    assert harness.tab_of("meta.sleep") == "builtin_actions"
    assert harness.tab_of("text.spell") == "builtin_actions"
    # A built-in category with nothing of a tab's kind is not offered there.
    macro_categories = {value.id for value in harness.presenter.current.items.categories}
    assert "formatters" not in macro_categories and "general" in macro_categories

    harness.presenter.select_tab("formatters")
    harness.presenter.add()
    harness.edit(spoken=("shout <dictation>",))

    fields = harness.fields
    assert fields["kind"] == "formatter"
    assert "case" in fields and "actions" not in fields
    harness.edit(case="upper")
    harness.presenter.save()
    harness.run()
    assert harness.row_status("user.shout_dictation") == "Custom"


def test_spelling_commands_are_fixed(harness: CommandsHarness) -> None:
    harness.open("text.spell")

    draft = harness.presenter.current.draft
    assert draft is not None and draft.read_only
    assert [action.id for action in harness.presenter.editor().actions] == ["disable"]


def test_notes_arrive_for_the_open_entry(harness: CommandsHarness) -> None:
    harness.open("grid.mode.off")

    assert "Also works inside Grid and Show." in harness.presenter.editor().notes


def test_a_broken_entry_is_a_problem_that_opens_it(tmp_path: Path) -> None:
    folder = tmp_path / "commands"
    folder.mkdir()
    (folder / COMMANDS_FILE_NAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "categories": {},
                "commands": {
                    "user.clash": {
                        "category": "general",
                        "definition": {"spoken": ["grid off"], "do": [{"text": "x"}]},
                    }
                },
                "formatters": {},
                "overrides": {},
                "disabled": [],
                "builtin_categories": {},
            }
        ),
        encoding="utf-8",
    )
    harness = CommandsHarness(commands_service(tmp_path))

    (problem,) = [value for value in harness.presenter.problems() if value.severity == "error"]
    assert "conflicts with “grid off”" in problem.title
    harness.presenter.run_problem_action(problem, problem.actions[0])
    harness.run()

    draft = harness.presenter.current.draft
    assert draft is not None and draft.ref is not None and draft.ref.id == "user.clash"


def test_a_damaged_document_locks_the_tab_and_offers_start_over(tmp_path: Path) -> None:
    folder = tmp_path / "commands"
    folder.mkdir()
    (folder / COMMANDS_FILE_NAME).write_text("{ not json", encoding="utf-8")
    harness = CommandsHarness(commands_service(tmp_path))

    assert harness.presenter.locked
    (problem,) = [value for value in harness.presenter.problems() if value.id == "load:macros"]
    assert all(harness.presenter._is_locked(name) for name in harness.presenter.tabs)
    start_over = next(value for value in problem.actions if value.id == "start_over")
    harness.presenter.run_problem_action(problem, start_over)
    harness.run()

    assert not harness.presenter.locked
    assert (folder / f"{COMMANDS_FILE_NAME}.bak").is_file()


def test_a_new_built_in_action_takes_the_settings_it_needs(harness: CommandsHarness) -> None:
    harness.presenter.select_tab("builtin_actions")
    harness.presenter.add()
    harness.edit(spoken=("go to window <target>",))

    harness.presenter.set_builtin_action("activate_window")

    fields = harness.fields
    (action,) = fields["actions"]
    assert action.verb == "activate_window" and action.values["slot"] == "target"
    assert [(slot.name, slot.type) for slot in fields["slots"]] == [("target", "open_window")]
    assert (fields["window_precondition"], fields["auto_release"]) == (False, False)
    harness.presenter.save()
    harness.run()
    assert harness.row_status("user.go_to_window_target") == "Custom"
    assert harness.tab_of("user.go_to_window_target") == "builtin_actions"


def test_waking_by_voice_listens_while_asleep(harness: CommandsHarness) -> None:
    harness.presenter.select_tab("builtin_actions")
    harness.presenter.add()

    harness.presenter.set_builtin_action("set_mic_state", {"state": "awake"})

    assert harness.fields["listens_when"] == "asleep"
    harness.presenter.set_builtin_action("set_show_mode", {"mode": "sticky"})
    assert harness.fields["listens_when"] == "awake"
    assert harness.fields["window_precondition"] is False
    assert harness.fields["slots"] == ()


def test_a_shipped_built_in_action_opens_unchanged(harness: CommandsHarness) -> None:
    harness.open("edit.select_text")
    draft = harness.presenter.current.draft
    assert draft is not None and draft.ref is not None
    (action,) = draft.fields["actions"]

    # Re-choosing its own action keeps its parameter name, <phrase>.
    harness.presenter.set_builtin_action(action.verb, action.values)

    assert not harness.presenter.current.draft.dirty  # type: ignore[union-attr]


def test_a_problem_opens_its_entry_on_its_own_tab(tmp_path: Path) -> None:
    folder = tmp_path / "commands"
    folder.mkdir()
    (folder / COMMANDS_FILE_NAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "categories": {},
                "commands": {
                    "user.clash": {
                        "category": "general",
                        "definition": {"spoken": ["show off"], "do": [{"set_show_mode": "off"}],
                                       "window_precondition": False, "auto_release": True},
                    }
                },
                "formatters": {},
                "overrides": {},
                "disabled": [],
                "builtin_categories": {},
            }
        ),
        encoding="utf-8",
    )
    harness = CommandsHarness(commands_service(tmp_path))

    (problem,) = [value for value in harness.presenter.problems() if value.severity == "error"]
    assert problem.tab == "builtin_actions"
    harness.presenter.run_problem_action(problem, problem.actions[0])
    harness.run()

    assert harness.presenter.state.active == "builtin_actions"
    assert harness.presenter.current.draft.ref.id == "user.clash"  # type: ignore[union-attr]
