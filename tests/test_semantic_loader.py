# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from pathlib import Path

import pytest

from voice_muffin.commands.loader import load_pack_file
from voice_muffin.commands.model import (
    ActivateWindowStep,
    DeleteLastDictationStep,
    SelectLastDictationStep,
    SelectTextRangeStep,
    TransformLastDictationStep,
)


def test_loader_activates_window_and_selection_commands(
    tmp_path: Path,
) -> None:
    loaded = load_pack_file(
        _write(
            tmp_path,
            """
schema_version: 1
category:
  id: test_1
  label: Test 1
commands:
  window.switch:
    spoken: ["switch to <target>"]
    slots: { target: { type: open_window } }
    auto_release: false
    window_precondition: false
    do: [{ activate_window: target }]
  text.select:
    spoken: ["select <phrase>"]
    slots: { phrase: { type: document_text } }
    auto_release: false
    do: [{ select_text_range: phrase }]
""",
        )
    )

    assert not loaded.has_errors
    activate, select = loaded.specs
    assert activate.steps == (ActivateWindowStep("target"),)
    assert activate.active
    assert activate.inactive_reason is None
    assert select.steps == (SelectTextRangeStep("phrase"),)
    assert select.active
    assert select.inactive_reason is None
    messages = "\n".join(item.message for item in loaded.diagnostics)
    assert "available in Phase 2" not in messages


def test_loader_activates_closed_select_last_dictation_command(
    tmp_path: Path,
) -> None:
    loaded = load_pack_file(
        _write(
            tmp_path,
            """
schema_version: 1
category:
  id: test_2
  label: Test 2
commands:
  text.select_that:
    spoken: ["select that"]
    auto_release: false
    sequence_policy: single_only
    window_precondition: true
    do: [{ select_last_dictation: {} }]
""",
        )
    )

    assert not loaded.has_errors
    assert loaded.specs[0].steps == (SelectLastDictationStep(),)
    assert loaded.specs[0].active


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        (
            (
                "auto_release: true\n    sequence_policy: single_only\n"
                "    window_precondition: true"
            ),
            "explicitly set auto_release: false",
        ),
        (
            (
                "auto_release: false\n    sequence_policy: sequence_safe\n"
                "    window_precondition: true"
            ),
            "select_last_dictation is single_only",
        ),
        (
            (
                "auto_release: false\n    sequence_policy: single_only\n"
                "    window_precondition: false"
            ),
            "requires window_precondition: true",
        ),
    ],
)
def test_loader_rejects_unsafe_select_last_dictation_contracts(
    tmp_path: Path,
    fields: str,
    message: str,
) -> None:
    loaded = load_pack_file(
        _write(
            tmp_path,
            f"""
schema_version: 1
category:
  id: test_3
  label: Test 3
commands:
  text.select_that:
    spoken: ["select that"]
    {fields}
    do: [{{ select_last_dictation: {{}} }}]
""",
        )
    )

    assert loaded.has_errors
    assert message in "\n".join(
        diagnostic.message for diagnostic in loaded.diagnostics
    )


@pytest.mark.parametrize(
    ("command", "message"),
    [
        (
            """
    spoken: ["switch to <target>"]
    slots: { target: { type: open_window } }
    auto_release: false
    window_precondition: false
    do: [{ activate_window: missing }]
""",
            "undeclared slot 'missing'",
        ),
        (
            """
    spoken: ["switch to <target>"]
    slots: { target: { type: document_text } }
    auto_release: false
    window_precondition: false
    do: [{ activate_window: target }]
""",
            "must be type 'open_window'",
        ),
        (
            """
    spoken: ["switch to <target>"]
    slots: { target: { type: open_window } }
    auto_release: false
    window_precondition: false
    do: [{ activate_window: target }, { text: x }]
""",
            "must be the command's only step",
        ),
        (
            """
    spoken: ["switch to <target>"]
    slots: { target: { type: open_window } }
    window_precondition: false
    do: [{ activate_window: target }]
""",
            "must set auto_release: false",
        ),
        (
            """
    spoken: ["switch to <target>"]
    slots: { target: { type: open_window } }
    auto_release: false
    do: [{ activate_window: target }]
""",
            "must set window_precondition: false",
        ),
        (
            """
    spoken: ["select <phrase>"]
    slots: { phrase: { type: document_text } }
    auto_release: false
    window_precondition: false
    do: [{ select_text_range: phrase }]
""",
            "must retain window_precondition: true",
        ),
        (
            """
    spoken: ["switch [to <target>]"]
    slots: { target: { type: open_window } }
    auto_release: false
    window_precondition: false
    do: [{ activate_window: target }]
""",
            "must occur in every concrete spoken alternative",
        ),
        (
            """
    spoken: ["type <target>"]
    slots: { target: { type: open_window } }
    do: [{ text: "{target}" }]
""",
            "may only be consumed by its matching semantic action",
        ),
    ],
)
def test_loader_rejects_unsafe_semantic_authoring(
    tmp_path: Path,
    command: str,
    message: str,
) -> None:
    path = _write(
        tmp_path,
        f"""
schema_version: 1
category:
  id: test_4
  label: Test 4
commands:
  bad.semantic:
{command}
""",
    )

    loaded = load_pack_file(path)

    assert loaded.has_errors
    assert any(
        item.file == path
        and item.command_id == "bad.semantic"
        and message in item.message
        for item in loaded.diagnostics
    ), loaded.diagnostics


def test_loader_activates_last_dictation_mutation_verbs(
    tmp_path: Path,
) -> None:
    loaded = load_pack_file(
        _write(
            tmp_path,
            """
schema_version: 1
category:
  id: test_5
  label: Test 5
commands:
  text.cap_that:
    spoken: ["cap that"]
    auto_release: false
    sequence_policy: single_only
    window_precondition: true
    do: [{ transform_last_dictation: { transform: cap } }]
  text.delete_that:
    spoken: ["delete that"]
    auto_release: false
    sequence_policy: single_only
    window_precondition: true
    do: [{ delete_last_dictation: {} }]
""",
        )
    )

    assert not loaded.has_errors
    assert loaded.specs[0].steps == (
        TransformLastDictationStep("cap"),
    )
    assert loaded.specs[1].steps == (DeleteLastDictationStep(),)
    assert all(spec.active for spec in loaded.specs)


@pytest.mark.parametrize(
    "action",
    [
        "{ transform_last_dictation: {} }",
        "{ transform_last_dictation: { transform: reverse } }",
        "{ transform_last_dictation: { transform: cap, extra: true } }",
        "{ delete_last_dictation: { extra: true } }",
    ],
)
def test_loader_rejects_invalid_last_dictation_mutation_payloads(
    tmp_path: Path,
    action: str,
) -> None:
    loaded = load_pack_file(
        _write(
            tmp_path,
            f"""
schema_version: 1
category:
  id: test_6
  label: Test 6
commands:
  bad.mutation:
    spoken: ["mutate that"]
    auto_release: false
    sequence_policy: single_only
    window_precondition: true
    do: [{action}]
""",
        )
    )

    assert loaded.has_errors
    assert loaded.specs == ()


def _write(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "commands.yaml"
    path.write_text(body, encoding="utf-8")
    return path
