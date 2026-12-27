# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from voice_muffin.applications.catalog import (
    APPLICATIONS_FILE_NAME,
    BuiltinApplicationCatalog,
    application_catalog_from_data,
    load_application_catalog,
    load_default_application_catalog,
)
from voice_muffin.applications.model import (
    APPLICATION_MAX_PROGRAMS,
    ApplicationBehaviors,
    ApplicationDefinition,
    ApplicationMatch,
    application_from_data,
    application_to_data,
    window_program,
)
from voice_muffin.context.model import WindowInfo, WindowRef
from voice_muffin.core.categories import failed_catalog_directory
from voice_muffin.core.config import load_config, load_config_text

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "default.toml"


def _window(title: str = "", app_name: str = "", app_id: str | None = None) -> WindowInfo:
    return WindowInfo(WindowRef("windows", "1"), title=title, app_name=app_name, app_id=app_id)


def _entry(**overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "label": "Notepad",
        "match": {"programs": ["notepad"], "title_contains": []},
        "behaviors": {"typing": "exact", "cell_entry": False, "docs_accessibility": False},
        "note": "",
    }
    entry.update(overrides)
    return entry


def _write_catalog(directory: Path, text: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / APPLICATIONS_FILE_NAME).write_text(text, encoding="utf-8")
    return directory


def test_programs_are_normalized_like_application_ids() -> None:
    match = ApplicationMatch(programs=("Code.exe", r"C:\Tools\Chrome.EXE", "code"))
    assert match.programs == ("code", "chrome")


def test_a_match_needs_a_program_or_a_title_text() -> None:
    with pytest.raises(ValueError, match="program name or a window title text"):
        ApplicationMatch()
    with pytest.raises(ValueError, match="must not be empty"):
        ApplicationMatch(title_contains=("  ",))
    with pytest.raises(ValueError, match="listed twice"):
        ApplicationMatch(title_contains=(" - Docs", " - DOCS"))
    with pytest.raises(ValueError, match="more than"):
        ApplicationMatch(programs=tuple(f"p{n}" for n in range(APPLICATION_MAX_PROGRAMS + 1)))


def test_every_given_part_of_a_match_must_hold() -> None:
    docs = ApplicationMatch(programs=("chrome",), title_contains=(" - Google Docs",))
    assert docs.matches(_window("Plan - Google Docs - Google Chrome", "chrome"))
    # Titles compare without case; the program must also match.
    assert docs.matches(_window("plan - GOOGLE DOCS", "chrome"))
    assert not docs.matches(_window("Plan - Google Docs", "msedge"))
    assert not docs.matches(_window("Plan - Google Sheets", "chrome"))
    # The full executable path identifies the program when there is one.
    terminal = ApplicationMatch(programs=("windowsterminal",))
    assert terminal.matches(
        _window("pwsh", "other", r"C:\Program Files\WindowsApps\WindowsTerminal.exe")
    )
    assert window_program(_window()) is None


def test_rank_orders_program_and_title_before_title_before_program() -> None:
    both = ApplicationMatch(programs=("chrome",), title_contains=("x",))
    title = ApplicationMatch(title_contains=("x",))
    program = ApplicationMatch(programs=("chrome",))
    assert (both.rank, title.rank, program.rank) == (0, 1, 2)


def test_definition_validates_its_id_label_note_and_typing() -> None:
    match = ApplicationMatch(programs=("notepad",))
    with pytest.raises(ValueError, match="invalid application id"):
        ApplicationDefinition("Not-An-Id", "Notepad", match)
    with pytest.raises(ValueError, match="needs a name"):
        ApplicationDefinition("notepad", "  ", match)
    with pytest.raises(ValueError, match="note is longer"):
        ApplicationDefinition("notepad", "Notepad", match, note="x" * 2_001)
    with pytest.raises(ValueError, match="default, smart, or exact"):
        ApplicationBehaviors(typing="loose")  # type: ignore[arg-type]
    entry = ApplicationDefinition("notepad", " Notepad ", match, note="  Hi.  ")
    assert (entry.label, entry.note) == ("Notepad", "Hi.")


def test_entries_round_trip_through_their_data_form() -> None:
    entry = application_from_data("notepad", _entry(note="A note."), builtin=True, context="t")
    assert application_from_data(
        "notepad", application_to_data(entry, builtin=True), builtin=True, context="t"
    ) == entry


def test_only_a_built_in_entry_can_turn_the_docs_check_on() -> None:
    user = _entry(behaviors={"typing": "default", "cell_entry": True})
    assert application_from_data("mine", user, builtin=False, context="t").behaviors == (
        ApplicationBehaviors(cell_entry=True)
    )
    with pytest.raises(ValueError, match="unknown key"):
        application_from_data("mine", _entry(), builtin=False, context="t")
    assert "docs_accessibility" not in application_to_data(
        application_from_data("mine", user, builtin=False, context="t"), builtin=False
    )["behaviors"]  # type: ignore[operator]


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        ({"schema_version": 1}, "exactly schema_version and applications"),
        ({"schema_version": 2, "applications": {}}, "schema_version must be 1"),
        ({"schema_version": 1, "applications": {"a": {**_entry(), "extra": 1}}}, "unknown key"),
        ({"schema_version": 1, "applications": {"a": {"label": "A"}}}, "missing key"),
        (
            {"schema_version": 1, "applications": {"a": _entry(match={"programs": "notepad",
                                                                      "title_contains": []})}},
            "list of strings",
        ),
    ],
)
def test_catalog_data_is_strict(raw: dict[str, Any], error: str) -> None:
    with pytest.raises((TypeError, ValueError), match=error):
        application_catalog_from_data(raw, context="test")


def test_a_repeated_yaml_key_is_an_error_named_as_a_built_in_failure(tmp_path: Path) -> None:
    directory = _write_catalog(
        tmp_path / "apps",
        "schema_version: 1\nschema_version: 1\napplications: {}\n",
    )
    with pytest.raises(ValueError, match="duplicate key") as caught:
        load_application_catalog(directory)
    assert failed_catalog_directory(caught.value) == directory


def test_a_missing_catalog_is_a_built_in_failure(tmp_path: Path) -> None:
    with pytest.raises(OSError) as caught:
        load_application_catalog(tmp_path / "nowhere")
    assert failed_catalog_directory(caught.value) == tmp_path / "nowhere"


def test_the_digest_follows_the_entries_only() -> None:
    first = application_catalog_from_data(
        {"schema_version": 1, "applications": {"a": _entry()}}, context="t"
    )
    same = application_catalog_from_data(
        {"schema_version": 1, "applications": {"a": _entry()}}, context="t"
    )
    other = application_catalog_from_data(
        {"schema_version": 1, "applications": {"a": _entry(note="Changed.")}}, context="t"
    )
    assert first.semantic_digest == same.semantic_digest != other.semantic_digest
    with pytest.raises(ValueError, match="duplicate"):
        BuiltinApplicationCatalog((first.entries[0], first.entries[0]))


def test_the_shipped_catalog_is_valid_and_loaded_by_the_configuration() -> None:
    shipped = load_default_application_catalog()
    assert shipped.entries
    config = load_config(DEFAULT_CONFIG)
    assert config.application_catalog == shipped
    # Docs' heuristics fit Docs alone: no other shipped entry turns the check on.
    assert [e.id for e in shipped.entries if e.behaviors.docs_accessibility] == ["google_docs"]


def test_a_custom_catalog_directory_replaces_the_shipped_one(tmp_path: Path) -> None:
    directory = _write_catalog(
        tmp_path / "apps",
        "schema_version: 1\napplications:\n  notepad:\n"
        "    label: Notepad\n    match: {programs: [notepad], title_contains: []}\n"
        "    behaviors: {typing: exact, cell_entry: false, docs_accessibility: false}\n"
        "    note: ''\n",
    )
    source = DEFAULT_CONFIG.read_text(encoding="utf-8").replace(
        'catalog_dir = "config/applications"',
        f"catalog_dir = {directory.as_posix()!r}",
    )
    config = load_config_text(source)
    assert [entry.id for entry in config.application_catalog.entries] == ["notepad"]
    default = load_config(DEFAULT_CONFIG)
    # The built-in entries decide behavior, so they are part of the generation.
    assert config.configuration_generation != default.configuration_generation


def test_the_applications_section_rejects_unknown_and_invalid_keys() -> None:
    source = DEFAULT_CONFIG.read_text(encoding="utf-8")
    with pytest.raises(TypeError):
        load_config_text(source.replace('data_dir = ""\n\n[lexicon]', 'surprise = 1\n\n[lexicon]'))
    with pytest.raises(ValueError, match="catalog_dir must not be empty"):
        load_config_text(source.replace('catalog_dir = "config/applications"', 'catalog_dir = " "'))
