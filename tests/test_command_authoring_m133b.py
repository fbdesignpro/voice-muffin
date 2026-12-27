# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M133B: authoring operations, records and editor notes for the Commands window."""

from __future__ import annotations

from pathlib import Path

import pytest

from voice_muffin.authoring.commands import CommandAuthoringService
from voice_muffin.commands.store import CommandStore
from voice_muffin.core.config import load_config
from voice_muffin.core.json_store import AuthoringConflictError
from voice_muffin.directives.catalog import load_default_directive_catalog
from voice_muffin.platform.open_windows import OpenWindow, OpenWindows

DIRECTIVES = load_default_directive_catalog()


@pytest.fixture
def service(tmp_path: Path) -> CommandAuthoringService:
    store = CommandStore("config/commands", tmp_path.as_posix(), DIRECTIVES)
    return CommandAuthoringService(
        load_config(),
        store,
        word_checker=lambda words: tuple(word for word in words if word == "zyxx"),
        open_windows=lambda: OpenWindows((OpenWindow("Notes", "notepad", "notepad.exe"),)),
        known_programs=lambda: ("code", "devenv"),
    )


def test_records_show_built_ins_with_their_pack_and_user_entries(
    service: CommandAuthoringService,
) -> None:
    service.save_command(
        "command", {"spoken": ["sign it"], "do": [{"text": "R"}]}, "general", base=None
    )

    snapshot = service.snapshot()
    undo = snapshot.record("core.editing.undo")
    mine = snapshot.record("user.sign_it")
    assert undo is not None and mine is not None
    assert (undo.layer, undo.source, undo.category, undo.label) == (
        "builtin", "core.editing.yaml", "editing", "undo [<n>]"
    )
    assert (mine.layer, mine.source, mine.category) == ("user", "commands.json", "general")
    assert snapshot.digest == service.saved_digest()


def test_a_built_in_is_edited_and_moved_in_one_save(service: CommandAuthoringService) -> None:
    undo = service.snapshot().record("core.editing.undo")
    assert undo is not None
    service.create_category("mine", "Mine")
    edited = {**undo.definition, "spoken": ["undo [<n>]", "revert edit [<n>]"]}

    service.save_command("command", edited, "mine", base=service.snapshot().record(undo.id))

    after = service.snapshot().record(undo.id)
    assert after is not None and after.customized and after.category == "mine"


def test_an_edit_from_an_outdated_record_is_refused(service: CommandAuthoringService) -> None:
    before = service.snapshot().record("core.editing.undo")
    assert before is not None
    service.set_builtin_disabled("core.editing.undo", True)

    with pytest.raises(AuthoringConflictError):
        service.save_command("command", before.definition, before.category, base=before)


def test_notes_explain_modal_lanes_spelling_and_navigation(
    service: CommandAuthoringService,
) -> None:
    assert "Also works inside Grid and Show." in service.notes("grid.mode.off")
    assert any("inside Grid, Show and the correction list" in note
               for note in service.notes("meta.sleep"))
    assert any("built into spelling" in note for note in service.notes("text.spell"))
    assert "Also works while Grid or Show stays on." in service.notes("core.navigation.up")


def test_notes_name_overlaps_and_unknown_words(service: CommandAuthoringService) -> None:
    service.save_command(
        "command", {"spoken": ["undo", "zyxx here"], "do": [{"text": "u"}]}, "general",
        base=None,
    )

    notes = service.notes("user.undo")

    assert any("Saying 'undo'" in note and "core.editing.undo" in note for note in notes)
    assert "Not in the recognizer's vocabulary: zyxx" in notes


def test_disabling_the_ways_back_warns(service: CommandAuthoringService) -> None:
    assert service.snapshot().voice_warnings() == ()

    service.set_builtin_disabled("meta.wake", True)
    service.set_builtin_disabled("grid.mode.off", True)
    service.set_builtin_disabled("grid.mode.toggle", True)

    warnings = service.snapshot().voice_warnings()
    assert any("wakes the microphone" in value for value in warnings)
    assert any("Grid off" in value for value in warnings)
    assert not any("Show off" in value for value in warnings)


def test_condition_programs_come_from_applications_and_open_windows(
    service: CommandAuthoringService,
) -> None:
    assert service.known_programs() == ("code", "devenv", "notepad")
