# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M133B: the user's commands.json layer, its store, and the configuration identity."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from voice_muffin.commands.store import CommandStore, CommandValidationError
from voice_muffin.commands.user_layer import (
    COMMANDS_FILE_NAME,
    load_effective_commands,
)
from voice_muffin.core.config import load_config
from voice_muffin.core.json_store import StoreChangedOnDiskError, StoreUnusableError
from voice_muffin.directives.catalog import load_default_directive_catalog

DIRECTIVES = load_default_directive_catalog()

_PACK = """schema_version: 1
category: { id: editing, label: Editing }
slot_defaults:
  n: { type: integer, min: 1, max: 99, default: 1 }
commands:
  x.bold:
    spoken: ["make bold"]
    do: [ { key: c-b } ]
  x.undo:
    spoken: ["undo [<n>]"]
    sequence_policy: sequence_safe
    auto_release: false
    do: [ { key: { chord: c-z, repeat: "{n}" } } ]
"""


@pytest.fixture
def packs(tmp_path: Path) -> Path:
    root = tmp_path / "packs"
    root.mkdir()
    (root / "editing.yaml").write_text(_PACK, encoding="utf-8")
    return root


@pytest.fixture
def data(tmp_path: Path) -> Path:
    return tmp_path / "data"


def _store(packs: Path, data: Path) -> CommandStore:
    return CommandStore(packs.as_posix(), data.as_posix(), DIRECTIVES)


def _ids(store: CommandStore) -> set[str]:
    return {spec.id for spec in store.authoring().catalog.specs}


def _stored(data: Path) -> dict[str, object]:
    return json.loads((data / COMMANDS_FILE_NAME).read_text(encoding="utf-8"))


def test_without_a_document_the_effective_catalog_is_the_built_ins(
    packs: Path, data: Path
) -> None:
    catalog = load_effective_commands(packs.as_posix(), data.as_posix(), directive_catalog=DIRECTIVES)

    assert not catalog.has_errors
    assert {spec.id for spec in catalog.specs} == {"x.bold", "x.undo"}
    assert not (data / COMMANDS_FILE_NAME).exists()


def test_a_user_command_compiles_after_the_built_ins(packs: Path, data: Path) -> None:
    store = _store(packs, data)
    before = store.authoring().digest

    store.save_user(
        "user.sign", "command", {"spoken": ["sign it"], "do": [{"text": "Regards"}]}
    )

    assert _ids(store) == {"x.bold", "x.undo", "user.sign"}
    assert store.authoring().digest != before
    stored = _stored(data)
    assert stored["commands"] == {
        "user.sign": {
            "category": "general",
            "definition": {"spoken": ["sign it"], "do": [{"text": "Regards"}]},
        }
    }
    # A fresh read sees exactly what was written.
    assert {spec.id for spec in load_effective_commands(
        packs.as_posix(), data.as_posix(), directive_catalog=DIRECTIVES
    ).specs} == {"x.bold", "x.undo", "user.sign"}


def test_organizing_never_changes_the_behavioral_digest(packs: Path, data: Path) -> None:
    store = _store(packs, data)
    store.save_user("user.sign", "command", {"spoken": ["sign it"], "do": [{"text": "R"}]})
    digest = store.authoring().digest

    store.create_category("mine", "Mine")
    store.move_entry("user.sign", "mine")
    store.move_entry("x.bold", "mine")
    store.rename_category("mine", "My commands")

    assert store.authoring().digest == digest
    assert _stored(data)["builtin_categories"] == {"x.bold": "mine"}
    # Back in its own category, a built-in's move is forgotten.
    store.move_entry("x.bold", "editing")
    assert _stored(data)["builtin_categories"] == {}


def test_override_replaces_and_restore_returns_the_built_in(packs: Path, data: Path) -> None:
    store = _store(packs, data)

    store.save_override(
        "x.bold", {"spoken": ["make bold", "embolden"], "do": [{"key": "c-b"}]}
    )

    bold = next(spec for spec in store.authoring().catalog.specs if spec.id == "x.bold")
    assert bold.spoken_patterns == ("make bold", "embolden")
    store.restore_builtin("x.bold")
    assert _stored(data)["overrides"] == {}


def test_saving_a_built_in_back_to_its_default_drops_the_override(
    packs: Path, data: Path
) -> None:
    store = _store(packs, data)
    store.save_override("x.bold", {"spoken": ["embolden"], "do": [{"key": "c-b"}]})

    # The pack injects an unused `n`; an override without it still equals the default.
    store.save_override("x.bold", {"spoken": ["make bold"], "do": [{"key": "c-b"}]})

    assert _stored(data)["overrides"] == {}


def test_disabling_frees_a_phrase_and_enabling_rechecks(packs: Path, data: Path) -> None:
    store = _store(packs, data)
    with pytest.raises(CommandValidationError) as refused:
        store.save_user("user.bold", "command", {"spoken": ["make bold"], "do": [{"text": "B"}]})
    assert refused.value.diagnostics[0].code == "duplicate_pattern"
    assert set(refused.value.diagnostics[0].ids) == {"user.bold", "x.bold"}

    store.set_builtin_disabled("x.bold", True)
    store.save_user("user.bold", "command", {"spoken": ["make bold"], "do": [{"text": "B"}]})

    assert _ids(store) == {"x.undo", "user.bold"}
    with pytest.raises(CommandValidationError):
        store.set_builtin_disabled("x.bold", False)
    with pytest.raises(CommandValidationError):
        store.restore_builtin("x.bold")


def test_an_invalid_definition_is_refused_with_its_field(packs: Path, data: Path) -> None:
    store = _store(packs, data)

    with pytest.raises(CommandValidationError) as refused:
        store.save_user("user.bad", "command", {"spoken": ["bad <missing>"], "do": [{"text": "x"}]})

    assert refused.value.fields == ("spoken[0]",)
    assert not (data / COMMANDS_FILE_NAME).exists()


def test_a_hand_broken_entry_is_an_error_on_that_entry(packs: Path, data: Path) -> None:
    data.mkdir()
    (data / COMMANDS_FILE_NAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "categories": {},
                "commands": {
                    "user.bad": {"category": "general", "definition": {"spoken": ["x"]}}
                },
                "formatters": {},
                "overrides": {},
                "disabled": [],
                "builtin_categories": {},
            }
        ),
        encoding="utf-8",
    )

    store = _store(packs, data)

    authoring = store.authoring()
    assert authoring.usable
    assert authoring.catalog.has_errors
    assert authoring.catalog.specs == ()
    (error,) = [value for value in authoring.catalog.diagnostics if value.severity == "error"]
    assert error.ids == ("user.bad",)
    # Fixing a different entry is still allowed; deleting the broken one too.
    store.save_user("user.ok", "command", {"spoken": ["fine"], "do": [{"text": "ok"}]})
    store.delete_user("user.bad")
    assert not store.authoring().catalog.has_errors


def test_changes_to_missing_built_ins_are_kept_and_removable(packs: Path, data: Path) -> None:
    data.mkdir()
    (data / COMMANDS_FILE_NAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "categories": {},
                "commands": {},
                "formatters": {},
                "overrides": {"gone.command": {"spoken": ["gone"], "do": [{"text": "g"}]}},
                "disabled": ["gone.too"],
                "builtin_categories": {},
            }
        ),
        encoding="utf-8",
    )
    store = _store(packs, data)

    assert store.authoring().stale_ids == ("gone.command", "gone.too")
    assert not store.authoring().catalog.has_errors
    store.set_builtin_disabled("x.bold", True)
    assert _stored(data)["overrides"] == {
        "gone.command": {"spoken": ["gone"], "do": [{"text": "g"}]}
    }

    store.remove_stale("gone.command")
    store.remove_stale("gone.too")

    assert store.authoring().stale_ids == ()


def test_an_unreadable_document_is_never_saved_over(packs: Path, data: Path) -> None:
    data.mkdir()
    path = data / COMMANDS_FILE_NAME
    path.write_text("{ not json", encoding="utf-8")
    store = _store(packs, data)

    assert not store.authoring().usable
    assert store.authoring().cause == "damaged"
    with pytest.raises(StoreUnusableError):
        store.save_user("user.a", "command", {"spoken": ["a"], "do": [{"text": "a"}]})

    backup = store.start_over()

    assert backup is not None and backup.read_text(encoding="utf-8") == "{ not json"
    assert store.authoring().usable
    store.save_user("user.a", "command", {"spoken": ["a"], "do": [{"text": "a"}]})


def test_a_file_changed_by_another_program_is_not_overwritten(packs: Path, data: Path) -> None:
    store = _store(packs, data)
    store.save_user("user.a", "command", {"spoken": ["a"], "do": [{"text": "a"}]})
    (data / COMMANDS_FILE_NAME).write_text(
        (data / COMMANDS_FILE_NAME).read_text(encoding="utf-8") + "\n", encoding="utf-8"
    )

    with pytest.raises(StoreChangedOnDiskError):
        store.save_user("user.b", "command", {"spoken": ["b"], "do": [{"text": "b"}]})


def test_user_ids_live_in_their_own_namespace(packs: Path, data: Path) -> None:
    data.mkdir()
    (data / COMMANDS_FILE_NAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "categories": {},
                "commands": {"x.bold": {"category": "general", "definition": {}}},
                "formatters": {},
                "overrides": {},
                "disabled": [],
                "builtin_categories": {},
            }
        ),
        encoding="utf-8",
    )

    store = _store(packs, data)

    assert not store.authoring().usable
    assert "user.name" in store.authoring().error
    assert store.new_user_id("Sign it!") == "user.sign_it"


def test_configuration_identity_follows_the_effective_commands(
    tmp_path: Path, packs: Path, data: Path
) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text("", encoding="utf-8")
    first = load_config(config_path, command_packs_dir=packs, command_data_dir=data)
    _store(packs, data).save_user(
        "user.a", "command", {"spoken": ["a"], "do": [{"text": "a"}]}
    )

    second = load_config(config_path, command_packs_dir=packs, command_data_dir=data)

    assert first.commands.packs_dir == str(packs)
    assert first.commands.data_dir == str(data)
    assert second.command_pack_digest != first.command_pack_digest
    assert second.configuration_generation != first.configuration_generation
    assert second.command_catalog is not None
    assert "user.a" in {spec.id for spec in second.command_catalog.specs}
    # An unrelated change keeps the very same compiled catalog.
    kept = replace(second, debug=second.debug)
    assert kept.command_catalog is second.command_catalog
    # The configured data folder is part of the identity too.
    default = load_config(config_path, command_packs_dir=packs)
    assert default.configuration_generation != first.configuration_generation


def test_a_document_that_only_organizes_counts_as_no_document(packs: Path, data: Path) -> None:
    store = _store(packs, data)
    before = store.authoring().digest

    store.create_category("mine", "Mine")
    store.move_entry("x.bold", "mine")

    assert (data / COMMANDS_FILE_NAME).is_file()
    assert store.authoring().digest == before
