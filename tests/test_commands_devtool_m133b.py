# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M133B: the commands developer tool, and the shared tools reading the user's layer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from voice_muffin.commands.user_layer import COMMANDS_FILE_NAME
from voice_muffin.devtools.commands import app


@pytest.fixture(autouse=True)
def _wide(monkeypatch: pytest.MonkeyPatch) -> None:
    # Tables must not wrap exact evidence in the captured output.
    monkeypatch.setenv("COLUMNS", "240")


def tool(tmp_path: Path, *args: str, code: int = 0) -> str:
    result = CliRunner().invoke(app, [*args, "--data-dir", str(tmp_path)])
    assert result.exit_code == code, result.output
    return result.output


def _definition(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "definition.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_validate_counts_and_fails_on_a_broken_document(tmp_path: Path) -> None:
    output = tool(tmp_path, "validate")
    assert "Your own" in output and "Digest" in output

    (tmp_path / COMMANDS_FILE_NAME).write_text("{bad", encoding="utf-8")

    assert "invalid:" in tool(tmp_path, "validate", code=1)


def test_save_a_new_command_from_yaml_and_list_it(tmp_path: Path) -> None:
    definition = _definition(tmp_path, 'spoken: ["sign it"]\ndo: [ { text: "Regards" } ]\n')

    output = tool(tmp_path, "save", "--file", str(definition))

    assert "saved 'user.sign_it'" in output and "changed: apply or restart" in output
    listed = tool(tmp_path, "list", "--source", "user")
    assert "user.sign_it" in listed and "Type text: 'Regards'" in listed


def test_customize_disable_and_restore_a_built_in(tmp_path: Path) -> None:
    definition = _definition(
        tmp_path,
        'spoken: ["undo [<n>]", "revert edit [<n>]"]\n'
        "slots: { n: { type: integer, min: 1, max: 99, default: 1 } }\n"
        "sequence_policy: sequence_safe\nauto_release: false\n"
        'do: [ { key: { chord: c-z, repeat: "{n}" } } ]\n',
    )

    tool(tmp_path, "save", "--file", str(definition), "--id", "core.editing.undo")
    assert "built-in (customized)" in tool(tmp_path, "show", "core.editing.undo")
    tool(tmp_path, "disable", "core.editing.bold")
    assert "core.editing.bold" in tool(tmp_path, "list", "--source", "disabled")
    tool(tmp_path, "restore", "core.editing.undo")
    tool(tmp_path, "enable", "core.editing.bold")

    stored = json.loads((tmp_path / COMMANDS_FILE_NAME).read_text(encoding="utf-8"))
    assert stored["overrides"] == {} and stored["disabled"] == []


def test_a_conflicting_phrase_is_rejected(tmp_path: Path) -> None:
    definition = _definition(tmp_path, 'spoken: ["grid off"]\ndo: [ { text: "x" } ]\n')

    output = tool(tmp_path, "save", "--file", str(definition), code=1)

    assert "rejected:" in output and "duplicates" in output


def test_categories_move_without_changing_the_digest(tmp_path: Path) -> None:
    tool(tmp_path, "categories", "create", "--id", "mine", "--label", "Mine")

    output = tool(tmp_path, "categories", "move", "--entry", "core.editing.undo", "--to", "mine")

    assert "(unchanged)" in output
    assert "mine" in tool(tmp_path, "categories", "list")


def test_preview_resolves_saved_commands_without_acting(tmp_path: Path) -> None:
    definition = _definition(tmp_path, 'spoken: ["sign it"]\ndo: [ { text: "Regards" } ]\n')
    tool(tmp_path, "save", "--file", str(definition))

    output = tool(tmp_path, "preview", "-u", "sign it")

    assert "user.sign_it" in output
