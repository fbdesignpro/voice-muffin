# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from pathlib import Path

import pytest

from voice_muffin.commands.loader import PackLoadResult, load_pack_file
from voice_muffin.commands.model import Chord, ContextCondition, KeysStep, KeyStep, TextStep


def test_loads_conditions_and_desugars_ordered_variants(tmp_path: Path) -> None:
    pack = write_pack(
        tmp_path / "conditions.yaml",
        """
schema_version: 1
category:
  id: test_1
  label: Test 1
commands:
  edit.comment_toggle:
    spoken: ["comment that"]
    window_precondition: false
    variants:
      - when: { app: code }
        do: [{ key: c-slash }]
      - when: { app: devenv }
        do: [{ keys: "c-k, c-c" }]
      - do: [{ text: "// " }]
  app.notepad_save:
    spoken: ["save it"]
    when: { app: notepad, window_title: untitled }
    do: [{ key: c-s }]
""",
    )

    result = load_pack_file(pack)

    assert result.diagnostics == ()
    assert [spec.id for spec in result.specs] == [
        "edit.comment_toggle",
        "edit.comment_toggle#variant-2",
        "edit.comment_toggle#variant-3",
        "app.notepad_save",
    ]
    variants = result.specs[:3]
    assert [spec.variant_group for spec in variants] == ["edit.comment_toggle"] * 3
    assert [spec.variant_order for spec in variants] == [0, 1, 2]
    assert [spec.window_precondition for spec in variants] == [False, False, False]
    assert [spec.conditions for spec in variants] == [
        (ContextCondition("app", "code"),),
        (ContextCondition("app", "devenv"),),
        (),
    ]
    assert variants[0].steps == (
        KeyStep(Chord(key="slash", mods=frozenset({"ctrl"}))),
    )
    assert variants[1].steps == (KeysStep("c-k, c-c"),)
    assert variants[2].steps == (TextStep("// "),)
    assert result.specs[3].conditions == (
        ContextCondition("app", "notepad"),
        ContextCondition("window_title", "untitled"),
    )


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (
            """
    when: { workspace: coding }
    do: [{ text: x }]
""",
            "unknown condition key 'workspace'",
        ),
        (
            """
    do: [{ text: x }]
    variants:
      - do: [{ text: y }]
""",
            "exactly one of do or variants",
        ),
        (
            """
    variants:
      - do: [{ text: x }]
      - do: [{ text: y }]
""",
            "at most one unconditional variant",
        ),
        (
            """
    variants:
      - do: [{ text: fallback }]
      - when: { app: code }
        do: [{ text: code }]
""",
            "variants cannot follow an unconditional fallback",
        ),
        (
            """
    window_precondition: "false"
    variants:
      - do: [{ text: x }]
""",
            "window_precondition",
        ),
    ],
)
def test_loader_condition_errors_name_pack_and_command(
    tmp_path: Path,
    body: str,
    message: str,
) -> None:
    pack = write_pack(
        tmp_path / "invalid.yaml",
        f"""
schema_version: 1
category:
  id: test_2
  label: Test 2
commands:
  bad.command:
    spoken: ["bad command"]
{body}
""",
    )

    result = load_pack_file(pack)

    assert_named_error(result, pack, "bad.command", message)


def test_generated_variant_id_collisions_are_errors(tmp_path: Path) -> None:
    pack = write_pack(
        tmp_path / "collision.yaml",
        """
schema_version: 1
category:
  id: test_3
  label: Test 3
commands:
  edit.toggle:
    spoken: ["toggle"]
    variants:
      - when: { app: code }
        do: [{ text: code }]
      - do: [{ text: fallback }]
  "edit.toggle#variant-2":
    spoken: ["other"]
    do: [{ text: other }]
""",
    )

    result = load_pack_file(pack)

    assert_named_error(
        result,
        pack,
        "edit.toggle#variant-2",
        "Duplicate command id 'edit.toggle#variant-2'",
    )


def write_pack(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


def assert_named_error(
    result: PackLoadResult,
    path: Path,
    command_id: str,
    message: str,
) -> None:
    assert result.has_errors
    assert any(
        diagnostic.file == path
        and diagnostic.command_id == command_id
        and message in diagnostic.message
        for diagnostic in result.diagnostics
    ), result.diagnostics
