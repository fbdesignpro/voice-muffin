# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M136: the user's application files and the store that owns them."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from tests.m133_helpers import config_at
from tests.model_fakes import assume_models_present
from voice_muffin.applications.catalog import load_default_application_catalog
from voice_muffin.applications.model import (
    ApplicationBehaviors,
    ApplicationDefinition,
    ApplicationMatch,
)
from voice_muffin.applications.store import ApplicationStore, applications_data_dir
from voice_muffin.commands.application_preferences import ApplicationPreference
from voice_muffin.core.json_store import StoreChangedOnDiskError, StoreUnusableError
from voice_muffin.runtime import bootstrap
from voice_muffin.runtime.bootstrap import (
    EnvironmentOptions,
    close_runtime_environment,
    compose_runtime_environment,
    recompose_runtime_environment,
)

BUILTIN = load_default_application_catalog()
NOTEPAD = ApplicationDefinition(
    "app_notepad", "Notepad", ApplicationMatch(programs=("notepad",)),
    ApplicationBehaviors(typing="exact"), "My scratch pad.",
)
FAT = ApplicationPreference("fat g", r"C:\Apps\fat.exe", "Fat G Main", "fat")


def _store(tmp_path: Path) -> ApplicationStore:
    return ApplicationStore(BUILTIN, tmp_path)


def _builtin(entry_id: str) -> ApplicationDefinition:
    entry = BUILTIN.entry(entry_id)
    assert entry is not None
    return entry


def test_the_users_entry_is_saved_strictly_and_survives_a_restart(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.save_application(NOTEPAD)

    again = _store(tmp_path)
    assert again.snapshot().settings.entries == (NOTEPAD,)
    assert again.snapshot().catalog.entry("app_notepad") is not None
    raw = json.loads(store.settings_path.read_text(encoding="utf-8"))
    assert set(raw) == {"schema_version", "applications", "overrides", "disabled"}
    # The user's form never carries the built-in-only Docs check.
    assert "docs_accessibility" not in raw["applications"]["app_notepad"]["behaviors"]
    assert not store.settings_path.read_bytes().startswith(b"\xef\xbb\xbf")


def test_a_hand_edited_file_with_a_bom_still_loads(tmp_path: Path) -> None:
    _store(tmp_path).save_application(NOTEPAD)
    path = tmp_path / "application-settings.json"
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())

    assert _store(tmp_path).snapshot().settings_file.usable


@pytest.mark.parametrize(
    ("contents", "cause"),
    [
        ("{bad", "damaged"),
        ('{"schema_version": 2, "applications": {}, "overrides": {}, "disabled": []}',
         "format"),
        (('{"schema_version": 1, "schema_version": 1, "applications": {}, "overrides": {},'
          ' "disabled": []}'), "content"),
        (('{"schema_version": 1, "applications": {"google_docs": {"label": "Mine", "match":'
          ' {"programs": ["chrome"], "title_contains": []}, "behaviors": {"typing": "exact",'
          ' "cell_entry": false}, "note": ""}}, "overrides": {}, "disabled": []}'), "conflict"),
    ],
)
def test_a_file_that_did_not_load_is_locked_and_never_written_over(
    tmp_path: Path, contents: str, cause: str
) -> None:
    path = tmp_path / "application-settings.json"
    path.write_text(contents, encoding="utf-8")
    store = _store(tmp_path)

    state = store.snapshot().settings_file
    assert (state.usable, state.cause) == (False, cause)
    # The built-in entries still work while the user's file is locked.
    assert store.snapshot().catalog.entry("google_docs") is not None
    with pytest.raises(StoreUnusableError):
        store.save_application(NOTEPAD)
    assert path.read_text(encoding="utf-8") == contents


def test_starting_over_keeps_the_old_file_aside(tmp_path: Path) -> None:
    path = tmp_path / "application-settings.json"
    path.write_text("{bad", encoding="utf-8")
    store = _store(tmp_path)

    backup = store.start_over("settings")

    assert backup is not None and backup.read_text(encoding="utf-8") == "{bad"
    assert store.snapshot().settings_file.usable
    store.save_application(NOTEPAD)


def test_a_built_in_change_is_kept_and_saving_its_default_removes_it(tmp_path: Path) -> None:
    store = _store(tmp_path)
    docs = _builtin("google_docs")
    changed = replace(docs, note="My own reminder.")

    store.save_builtin(changed)

    effective = store.snapshot().catalog.entry("google_docs")
    assert effective is not None and effective.definition.note == "My own reminder."
    # A changed Docs entry keeps the check only a built-in entry may have.
    assert effective.definition.behaviors.docs_accessibility
    assert "google_docs" in store.snapshot().settings.overrides
    store.save_builtin(docs)
    assert store.snapshot().settings.overrides == {}


def test_disable_enable_and_restore_a_built_in_entry(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.save_builtin(replace(_builtin("visual_studio"), note="Changed."))
    store.set_builtin_disabled("visual_studio", True)
    assert store.snapshot().catalog.entry("visual_studio") is None
    store.set_builtin_disabled("visual_studio", False)
    assert store.snapshot().catalog.entry("visual_studio") is not None
    store.set_builtin_disabled("visual_studio", True)

    store.restore_builtin("visual_studio")

    settings = store.snapshot().settings
    assert "visual_studio" not in settings.overrides and not settings.disabled
    with pytest.raises(KeyError):
        store.set_builtin_disabled("app_notepad", True)


def test_a_change_to_a_built_in_entry_that_is_gone_is_kept_reported_and_removable(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    store.set_builtin_disabled("windows_terminal", True)
    fewer = replace(BUILTIN, entries=tuple(e for e in BUILTIN.entries
                                           if e.id != "windows_terminal"), semantic_digest="")
    later = ApplicationStore(fewer, tmp_path)

    assert later.snapshot().stale_ids == ("windows_terminal",)
    later.save_application(NOTEPAD)
    # Written back unchanged, so it returns with the entry.
    assert "windows_terminal" in json.loads(
        later.settings_path.read_text(encoding="utf-8")
    )["disabled"]
    later.remove_stale("windows_terminal")
    assert later.snapshot().stale_ids == ()


def test_another_programs_edit_is_noticed_before_a_save(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.save_application(NOTEPAD)
    other = _store(tmp_path)
    other.delete_application("app_notepad")

    with pytest.raises(StoreChangedOnDiskError):
        store.save_application(replace(NOTEPAD, note="Mine."))
    store.reload()
    store.save_application(replace(NOTEPAD, note="Mine."))


def test_the_users_ids_and_the_docs_check_stay_apart_from_built_ins(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(ValueError, match="built-in application id"):
        store.save_application(replace(_builtin("google_docs"), behaviors=ApplicationBehaviors()))
    with pytest.raises(ValueError, match="only the built-in Google Docs entry"):
        store.save_application(
            replace(NOTEPAD, behaviors=ApplicationBehaviors(docs_accessibility=True))
        )


def test_switch_names_rename_in_one_write_and_delete(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.save_switch_name(FAT)

    store.save_switch_name(replace(FAT, phrase="fat"), replacing="fat g")

    assert [entry.phrase for entry in store.snapshot().switch_names.entries] == ["fat"]
    store.delete_switch_name("fat")
    assert store.snapshot().switch_names.entries == ()
    with pytest.raises(KeyError):
        store.delete_switch_name("fat")


def test_every_change_notifies_the_session_and_each_listener(tmp_path: Path) -> None:
    store = _store(tmp_path)
    seen: list[str] = []
    store.set_change_callback(lambda: seen.append("session"))
    remove = store.add_publication_listener(lambda: seen.append(
        f"gui:{store.snapshot().revision}"
    ))

    store.save_switch_name(FAT)
    remove()
    store.save_application(NOTEPAD)

    assert seen == ["session", "gui:1", "session"]


def test_a_closed_store_refuses_every_write(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.close()

    assert store.closed
    with pytest.raises(RuntimeError, match="closed"):
        store.save_switch_name(FAT)


def test_the_folder_is_the_setting_or_the_per_user_one(tmp_path: Path) -> None:
    assert applications_data_dir(str(tmp_path)) == tmp_path
    assert applications_data_dir("").name == "applications"


# -- ownership ------------------------------------------------------------------------


@pytest.fixture
def composed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    assume_models_present(monkeypatch)
    monkeypatch.setattr(bootstrap, "_load_quality_model", lambda *_a, **_k: (None, None))
    return compose_runtime_environment(config_at(tmp_path), EnvironmentOptions())


def test_the_environment_owns_one_store_in_the_configured_folder(
    tmp_path: Path, composed: Any
) -> None:
    store = composed.application_store
    assert store is not None and store.data_dir == tmp_path / "applications"
    close_runtime_environment(composed)
    assert store.closed


def test_a_rebuilt_environment_keeps_the_store_while_its_settings_hold(
    tmp_path: Path, composed: Any
) -> None:
    store = composed.application_store
    rebuilt = recompose_runtime_environment(composed, config_at(tmp_path), EnvironmentOptions())
    assert rebuilt.application_store is store and not store.closed

    moved = config_at(tmp_path / "elsewhere")
    again = recompose_runtime_environment(rebuilt, moved, EnvironmentOptions())
    # Closed before the new owner opened its files.
    assert again.application_store is not store and store.closed
    close_runtime_environment(again)
