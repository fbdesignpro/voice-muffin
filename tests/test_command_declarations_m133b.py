# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M133B: reading packs into declarations, compiling them, and locating problems."""

from __future__ import annotations

from pathlib import Path

from voice_muffin.commands.loader import (
    PackDiagnostic,
    compile_declarations,
    load_command_packs,
    read_pack_file,
    read_pack_tree,
)
from voice_muffin.directives.catalog import load_default_directive_catalog


def _pack(path: Path, category: str, commands: str, formatters: str = "") -> Path:
    text = (
        f"schema_version: 1\ncategory: {{ id: {category}, label: {category.title()} }}\n"
        f"commands:\n{commands}"
    )
    if formatters:
        text += f"formatters:\n{formatters}"
    path.write_text(text, encoding="utf-8")
    return path


def _errors(diagnostics: tuple[PackDiagnostic, ...]) -> list[PackDiagnostic]:
    return [value for value in diagnostics if value.severity == "error"]


def test_reading_keeps_kind_category_and_merged_pack_defaults(tmp_path: Path) -> None:
    path = tmp_path / "editing.yaml"
    path.write_text(
        """schema_version: 1
category: { id: editing, label: Editing }
slot_defaults:
  n: { type: integer, min: 1, max: 9, default: 1 }
commands:
  format.bullet:
    spoken: ["bullet"]
    do: [ { text: "- " } ]
formatters:
  shout.it:
    spoken: ["shout <dictation>"]
    style: { case: upper }
""",
        encoding="utf-8",
    )

    pack = read_pack_file(path)

    assert pack.diagnostics == ()
    assert pack.category is not None and pack.category.id == "editing"
    kinds = {value.id: value.kind for value in pack.declarations}
    # The kind comes from the section, never from an id prefix.
    assert kinds == {"format.bullet": "command", "shout.it": "formatter"}
    command = next(value for value in pack.declarations if value.id == "format.bullet")
    assert set(command.slot_defaults) == {"n"}
    assert all(value.category == "editing" for value in pack.declarations)


def test_a_failing_declaration_does_not_hide_other_problems(tmp_path: Path) -> None:
    _pack(
        tmp_path / "a.yaml",
        "a",
        """  bad.pattern:
    spoken: ["open (paren"]
    do: [ { text: "x" } ]
  first.owner:
    spoken: ["same words"]
    do: [ { text: "1" } ]
""",
    )
    _pack(
        tmp_path / "b.yaml",
        "b",
        """  second.owner:
    spoken: ["same words"]
    do: [ { text: "2" } ]
""",
    )
    tree = read_pack_tree(tmp_path)

    compiled = compile_declarations(tree.declarations, load_default_directive_catalog())

    codes = {value.code for value in _errors(compiled.diagnostics)}
    assert codes == {"pattern", "duplicate_pattern"}
    # Every declaration that compiled keeps its specs for an editor to inspect.
    assert {spec.id for spec in compiled.specs} == {"first.owner", "second.owner"}
    # The runtime view stays all or nothing.
    assert load_command_packs(tmp_path).specs == ()


def test_duplicate_names_both_declarations_and_blames_the_later(tmp_path: Path) -> None:
    _pack(
        tmp_path / "a.yaml",
        "a",
        '  first.owner:\n    spoken: ["same words"]\n    do: [ { text: "1" } ]\n',
    )
    _pack(
        tmp_path / "b.yaml",
        "b",
        '  second.owner:\n    spoken: ["other", "same words"]\n    do: [ { text: "2" } ]\n',
    )

    result = load_command_packs(tmp_path)

    (duplicate,) = _errors(result.diagnostics)
    assert duplicate.code == "duplicate_pattern"
    assert duplicate.command_id == "second.owner"
    assert duplicate.ids == ("second.owner", "first.owner")
    assert duplicate.field == "spoken[1]"


def test_diagnostics_locate_the_faulty_field(tmp_path: Path) -> None:
    path = _pack(
        tmp_path / "fields.yaml",
        "fields",
        """  bad.action:
    spoken: ["act"]
    do:
      - { text: "fine" }
      - { key: { chord: "not a chord at all" } }
  bad.variant:
    spoken: ["vary"]
    variants:
      - when: { app: code }
        do: [ { text: "code" } ]
      - do: [ { key: { chord: "nope nope" } } ]
  bad.condition:
    spoken: ["cond"]
    when: { colour: blue }
    do: [ { text: "c" } ]
""",
    )

    result = load_command_packs(path.parent)

    fields = {(value.command_id, value.field, value.code) for value in _errors(result.diagnostics)}
    assert ("bad.action", "do[1]", "action") in fields
    assert ("bad.variant", "variants[1].do[0]", "action") in fields
    assert ("bad.condition", "when", "condition") in fields


def test_schema_errors_carry_the_field_path(tmp_path: Path) -> None:
    path = _pack(
        tmp_path / "schema.yaml",
        "schema",
        """  bad.slot:
    spoken: ["pick <n>"]
    slots: { n: { type: integer, max: "many" } }
    do: [ { text: "{n}" } ]
""",
    )

    pack = read_pack_file(path)

    (error,) = _errors(pack.diagnostics)
    assert error.code == "schema"
    assert error.command_id == "bad.slot"
    assert error.field == "slots.n.max"
    assert error.ids == ("bad.slot",)
