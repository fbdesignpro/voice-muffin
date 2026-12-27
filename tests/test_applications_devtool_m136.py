# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M136: the applications developer tool uses the same store and service as the window."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from tests.m136_helpers import SHIPPED_APPLICATIONS
from voice_muffin.applications.catalog import load_default_application_catalog
from voice_muffin.applications.store import ApplicationStore
from voice_muffin.commands.application_preferences import ApplicationPreference
from voice_muffin.context.model import WindowInfo, WindowRef
from voice_muffin.devtools.applications import app, format_application_matches

FAT = ApplicationPreference("fat g", r"C:\Apps\fat.exe", "Fat G Main", "fat")
BUILTIN = load_default_application_catalog()


@pytest.fixture(autouse=True)
def _wide(monkeypatch: pytest.MonkeyPatch) -> None:
    # Tables must not wrap exact evidence in the captured output.
    monkeypatch.setenv("COLUMNS", "220")


def tool(tmp_path: Path, *args: str, code: int = 0) -> str:
    result = CliRunner().invoke(app, [*args, "--data-dir", str(tmp_path)])
    assert result.exit_code == code, result.output
    return result.output


def test_validate_reports_each_file_and_fails_on_one_that_does_not_load(
    tmp_path: Path,
) -> None:
    assert "0 switch names" in tool(tmp_path, "validate")
    (tmp_path / "switch-names.json").write_text("{bad", encoding="utf-8")

    output = tool(tmp_path, "validate", code=1)

    assert "invalid (damaged)" in output and "switch-names.json" in output


def test_list_shows_built_in_states(tmp_path: Path) -> None:
    store = ApplicationStore(BUILTIN, tmp_path)
    store.set_builtin_disabled("windows_terminal", True)

    output = tool(tmp_path, "list")

    assert "built-in (disabled)" in output and "google_docs" in output


def test_match_orders_entries_and_names_where_typing_comes_from(tmp_path: Path) -> None:
    output = tool(tmp_path, "match", "--app", "devenv", "--title", "Solution")

    assert "applications: visual_studio[typing=exact]; typing_from=exact@visual_studio" in output


def test_names_are_renamed_and_deleted_through_the_service(tmp_path: Path) -> None:
    ApplicationStore(BUILTIN, tmp_path).save_switch_name(FAT)

    tool(tmp_path, "names", "rename", "fat g", "big fat")
    assert "big fat" in tool(tmp_path, "names", "list")
    tool(tmp_path, "names", "delete", "big fat")
    assert "big fat" not in tool(tmp_path, "names", "list")
    assert "no switch name" in tool(tmp_path, "names", "delete", "big fat", code=1)


def test_start_over_keeps_a_backup(tmp_path: Path) -> None:
    (tmp_path / "application-settings.json").write_text("{bad", encoding="utf-8")

    output = tool(tmp_path, "start-over", "settings")

    assert "backup:" in output
    assert (tmp_path / "application-settings.json.bak").read_text(encoding="utf-8") == "{bad"


def test_the_matches_line_says_when_there_is_no_window() -> None:
    assert format_application_matches(SHIPPED_APPLICATIONS, None) == (
        "applications: - (no active window)"
    )
    notes = WindowInfo(WindowRef("t", "1"), "Notes", "notepad")
    assert format_application_matches(SHIPPED_APPLICATIONS, notes) == (
        "applications: -; typing_from=-"
    )

