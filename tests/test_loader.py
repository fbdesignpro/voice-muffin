# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from voice_muffin.commands.loader import load_command_packs, load_pack_file
from voice_muffin.commands.model import (
    Chord,
    EmitTokenStep,
    InsertDictationStep,
    InsertIdentifierStep,
    KeysStep,
    KeyStep,
    ModifierStep,
    MouseStep,
    PauseStep,
    SetMicStateStep,
    SnippetStep,
    TextStep,
)


def write_pack(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


def by_id(specs: tuple[Any, ...], command_id: str) -> Any:
    return next(spec for spec in specs if spec.id == command_id)


def test_loads_milestone_three_example_pack(tmp_path: Path) -> None:
    pack = write_pack(
        tmp_path / "example.yaml",
        """
schema_version: 1
category:
  id: test_1
  label: Test 1
slot_defaults:
  n: { type: integer, min: 1, max: 99, default: 1 }
commands:
  cursor.up:
    spoken: ["up [<n>]"]
    do: [ { key: { chord: up, repeat: "{n}", interval_ms: 20 } } ]
  edit.delete_lines:
    spoken: ["delete [<n> | this] (line | lines)"]
    risk: medium
    do: [ { keys: "home, s-down:{n}, del" } ]
  code.ec_assert:
    spoken: ["e c assert"]
    do: [ { snippet: "EC_ASSERT($0);" } ]
  edit.semi_continue:
    spoken: ["semi [<text>]"]
    slots: { text: { type: dictation } }
    do: [ { text: ";" }, { insert_dictation: text } ]
  mod.hold_shift:
    spoken: ["[hold] shift"]
    auto_release: false
    do: [ { modifier: { hold: shift } } ]
  key.press:
    spoken: ["press <keys>"]
    slots: { keys: { type: key_chord } }
    risk: medium
    auto_release: false
    do: [ { key: { chord: "{keys}" } } ]
  meta.sleep:
    spoken: ["go to sleep", "stop listening"]
    do: [ { set_mic_state: asleep } ]
  meta.wake:
    spoken: ["wake up", "listen to me"]
    listens_when: asleep
    do: [ { set_mic_state: awake } ]
formatters:
  format.var:   { spoken: ["var <dictation>"],  style: { case: camel } }
  format.score: { spoken: ["score <dictation>"], style: { case: lower, join: "_" } }
  format.mps:   { spoken: ["m p s <dictation>"], style: { prefix: "mp_s", case: pascal } }
""",
    )

    result = load_pack_file(pack)

    assert result.diagnostics == ()
    assert len(result.specs) == 11

    cursor_up = by_id(result.specs, "cursor.up")
    assert cursor_up.slots["n"].default == 1
    assert cursor_up.steps == (KeyStep(Chord(key="up"), repeat_expr="{n}", interval_ms=20),)

    delete_lines = by_id(result.specs, "edit.delete_lines")
    assert delete_lines.risk == "medium"
    assert delete_lines.steps == (KeysStep(sequence="home, s-down:{n}, del"),)

    semi = by_id(result.specs, "edit.semi_continue")
    assert semi.steps == (TextStep(text=";"), InsertDictationStep(slot="text"))

    press = by_id(result.specs, "key.press")
    assert press.steps == (KeyStep(chord="{keys}"),)

    wake = by_id(result.specs, "meta.wake")
    assert wake.listens_when == "asleep"
    assert wake.steps == (SetMicStateStep(state="awake"),)

    formatter = by_id(result.specs, "format.mps")
    assert formatter.steps == (
        InsertIdentifierStep(
            slot="dictation",
            style=formatter.steps[0].style,
        ),
    )
    assert formatter.steps[0].style.join == ""
    assert formatter.steps[0].style.prefix == "mp_s"


def test_slot_defaults_merge_and_command_slots_override(tmp_path: Path) -> None:
    pack = write_pack(
        tmp_path / "override.yaml",
        """
schema_version: 1
category:
  id: test_2
  label: Test 2
slot_defaults:
  n: { type: integer, min: 1, max: 99, default: 1 }
commands:
  cursor.down:
    spoken: ["down [<n>]"]
    slots:
      n: { type: integer, min: 1, max: 10, default: 2 }
    do: [ { key: { chord: down, repeat: "{n}" } } ]
""",
    )

    result = load_pack_file(pack)

    assert not result.has_errors
    spec = result.specs[0]
    assert spec.slots["n"].max == 10
    assert spec.slots["n"].default == 2


def test_integer_homophone_repair_defaults_on_and_can_opt_out(tmp_path: Path) -> None:
    pack = write_pack(
        tmp_path / "homophones.yaml",
        """
schema_version: 1
category:
  id: test_3
  label: Test 3
commands:
  default.on:
    spoken: ["on <n>"]
    slots: {n: {type: integer}}
    do: [{text: "{n}"}]
  explicit.off:
    spoken: ["off <n>"]
    slots: {n: {type: integer, homophone_repair: false}}
    do: [{text: "{n}"}]
""",
    )

    result = load_pack_file(pack)

    assert not result.has_errors
    assert by_id(result.specs, "default.on").slots["n"].homophone_repair is True
    assert by_id(result.specs, "explicit.off").slots["n"].homophone_repair is False


@pytest.mark.parametrize(
    "slot_type",
    ["choice", "dictation", "key_chord", "open_window", "document_text"],
)
def test_loader_rejects_homophone_policy_on_non_integer_slots(
    tmp_path: Path,
    slot_type: str,
) -> None:
    choices = ", choices: {one: 1}" if slot_type == "choice" else ""
    pack = write_pack(
        tmp_path / f"bad-{slot_type}.yaml",
        f"""
schema_version: 1
category:
  id: test_4
  label: Test 4
commands:
  invalid.slot:
    spoken: ["value <value>"]
    slots: {{value: {{type: {slot_type}, homophone_repair: false{choices}}}}}
    do: [{{text: value}}]
""",
    )

    result = load_pack_file(pack)

    assert result.has_errors
    assert "homophone_repair is only valid for integer slots" in "\n".join(
        diagnostic.message for diagnostic in result.diagnostics
    )


def test_loader_requires_strict_boolean_homophone_policy(tmp_path: Path) -> None:
    pack = write_pack(
        tmp_path / "bad-policy.yaml",
        """
schema_version: 1
category:
  id: test_5
  label: Test 5
commands:
  invalid.policy:
    spoken: ["pick <n>"]
    slots: {n: {type: integer, homophone_repair: "false"}}
    do: [{text: "{n}"}]
""",
    )

    result = load_pack_file(pack)

    assert result.has_errors
    assert "homophone_repair" in "\n".join(
        diagnostic.message for diagnostic in result.diagnostics
    )


def key_chord_pack(tmp_path: Path, name: str, chord_slot: str) -> Path:
    return write_pack(
        tmp_path / f"{name}.yaml",
        f"""
schema_version: 1
category:
  id: test_6
  label: Test 6
slot_defaults:
  n: {{ type: integer, min: 1, max: 99, default: 1 }}
commands:
  nav.modified:
    spoken: ["<chord> [<n>]"]
    slots: {{ chord: {chord_slot} }}
    auto_release: false
    do: [ {{ key: {{ chord: "{{chord}}", repeat: "{{n}}" }} }} ]
""",
    )


def test_key_chord_slot_constraints_load_and_canonicalize_key_names(tmp_path: Path) -> None:
    pack = key_chord_pack(
        tmp_path,
        "constrained",
        "{ type: key_chord, allowed_keys: [up, pagedown, pgdown], "
        "allowed_modifiers: [ctrl, shift, ctrl], require_modifier: true }",
    )

    result = load_pack_file(pack)

    assert not result.has_errors
    chord = by_id(result.specs, "nav.modified").slots["chord"]
    assert chord.allowed_keys == frozenset({"up", "pgdown"})
    assert chord.allowed_modifiers == frozenset({"ctrl", "shift"})
    assert chord.require_modifier is True


def test_key_chord_slot_constraints_are_absent_by_default(tmp_path: Path) -> None:
    pack = key_chord_pack(tmp_path, "unconstrained", "{ type: key_chord }")

    result = load_pack_file(pack)

    assert not result.has_errors
    chord = by_id(result.specs, "nav.modified").slots["chord"]
    assert chord.allowed_keys is None
    assert chord.allowed_modifiers is None
    assert chord.require_modifier is False


@pytest.mark.parametrize(
    ("constraint", "message"),
    [
        ("allowed_keys: [zzz]", "Unknown key name: 'zzz'"),
        ("allowed_keys: [shift, up]", "allowed_keys cannot name modifiers (shift)"),
        ("allowed_keys: []", "allowed_keys must not be empty"),
        ("allowed_modifiers: []", "allowed_modifiers must not be empty"),
        ("allowed_modifiers: [hyper]", "allowed_modifiers"),
        ("require_modifier: \"true\"", "require_modifier"),
    ],
)
def test_loader_rejects_malformed_key_chord_constraints(
    tmp_path: Path,
    constraint: str,
    message: str,
) -> None:
    pack = key_chord_pack(tmp_path, "bad", f"{{ type: key_chord, {constraint} }}")

    result = load_pack_file(pack)

    assert result.has_errors
    assert message in "\n".join(diagnostic.message for diagnostic in result.diagnostics)


@pytest.mark.parametrize(
    "constraint",
    ["allowed_keys: [up]", "allowed_modifiers: [ctrl]", "require_modifier: true"],
)
def test_loader_rejects_key_chord_constraints_on_other_slot_types(
    tmp_path: Path,
    constraint: str,
) -> None:
    pack = write_pack(
        tmp_path / "wrong-type.yaml",
        f"""
schema_version: 1
category:
  id: test_7
  label: Test 7
commands:
  invalid.slot:
    spoken: ["value <value>"]
    slots: {{ value: {{ type: dictation, {constraint} }} }}
    do: [ {{ insert_dictation: value }} ]
""",
    )

    result = load_pack_file(pack)

    assert result.has_errors
    assert "is only valid for key_chord slots" in "\n".join(
        diagnostic.message for diagnostic in result.diagnostics
    )


def test_action_conversion_for_each_active_verb_shape(tmp_path: Path) -> None:
    pack = write_pack(
        tmp_path / "actions.yaml",
        """
schema_version: 1
category:
  id: test_8
  label: Test 8
commands:
  every.action:
    spoken: ["do everything <keys> <text>"]
    slots:
      text: { type: dictation }
      keys: { type: key_chord }
    do:
      - { key: { chord: c-z, repeat: 2, interval_ms: 10 } }
      - { keys: "ctrl:down, tab/50ms, ctrl:up" }
      - { text: "hello {text}" }
      - { snippet: "call($0)" }
      - { pause: { ms: 25 } }
      - { mouse: { button: left } }
      - { modifier: { release: ctrl } }
      - { insert_dictation: text }
      - { insert_identifier: { slot: text, style: { case: pascal, suffix: "Id" } } }
      - { emit_token: { kind: operator, value: "=" } }
      - { set_mic_state: asleep }
""",
    )

    result = load_pack_file(pack)

    assert not result.has_errors
    steps = result.specs[0].steps
    assert isinstance(steps[0], KeyStep)
    assert steps[0].chord == Chord(key="z", mods=frozenset({"ctrl"}))
    assert steps[0].repeat_expr == 2
    assert steps[1] == KeysStep(sequence="ctrl:down, tab/50ms, ctrl:up")
    assert steps[2] == TextStep(text="hello {text}")
    assert steps[3] == SnippetStep(template="call($0)")
    assert steps[4] == PauseStep(ms=25)
    assert steps[5] == MouseStep(action="click", button="left")
    assert steps[6] == ModifierStep(release="ctrl")
    assert steps[7] == InsertDictationStep(slot="text")
    assert isinstance(steps[8], InsertIdentifierStep)
    assert steps[8].style.join == ""
    assert steps[8].style.suffix == "Id"
    assert steps[9] == EmitTokenStep(kind="operator", value="=")
    assert steps[10] == SetMicStateStep(state="asleep")


def test_mouse_click_count_loads_and_defaults_to_one(tmp_path: Path) -> None:
    pack = write_pack(
        tmp_path / "clicks.yaml",
        """
schema_version: 1
category:
  id: test_9
  label: Test 9
commands:
  single.click:
    spoken: ["single"]
    do: [ { mouse: { button: right } } ]
  double.click:
    spoken: ["twice"]
    do: [ { mouse: { button: left, count: 2 } } ]
""",
    )

    result = load_pack_file(pack)

    assert not result.has_errors
    by_id = {spec.id: spec for spec in result.specs}
    assert by_id["single.click"].steps[0] == MouseStep(
        action="click", button="right", click_count=1
    )
    assert by_id["double.click"].steps[0] == MouseStep(
        action="click", button="left", click_count=2
    )


@pytest.mark.parametrize("count", [0, 3])
def test_loader_rejects_mouse_click_counts_outside_one_or_two(
    tmp_path: Path, count: int
) -> None:
    pack = write_pack(
        tmp_path / "bad-clicks.yaml",
        f"""
schema_version: 1
category:
  id: test_10
  label: Test 10
commands:
  bad.click:
    spoken: ["bad"]
    do: [ {{ mouse: {{ button: left, count: {count} }} }} ]
""",
    )

    result = load_pack_file(pack)

    assert result.has_errors
    assert "Unsupported mouse click count" in "\n".join(
        diagnostic.message for diagnostic in result.diagnostics
    )


def test_snippet_cursor_marker_validation(tmp_path: Path) -> None:
    pack = write_pack(
        tmp_path / "bad-snippets.yaml",
        """
schema_version: 1
category:
  id: test_11
  label: Test 11
commands:
  too.many.markers:
    spoken: ["too many"]
    do: [ { snippet: "call($0, $0)" } ]
  multiline.marker:
    spoken: ["multiline marker"]
    do:
      - snippet: |
          first line
          $0
""",
    )

    result = load_pack_file(pack)

    assert result.has_errors
    messages = "\n".join(d.message for d in result.diagnostics)
    assert "at most one $0 cursor marker" in messages
    assert "$0 cursor marker is only valid in single-line snippets" in messages


def test_multiline_snippet_without_cursor_marker_is_valid(tmp_path: Path) -> None:
    pack = write_pack(
        tmp_path / "multiline-snippet.yaml",
        """
schema_version: 1
category:
  id: test_12
  label: Test 12
commands:
  multiline.snippet:
    spoken: ["multiline"]
    do:
      - snippet: |
          first line
          second line
""",
    )

    result = load_pack_file(pack)

    assert not result.has_errors
    assert result.specs[0].steps == (SnippetStep(template="first line\nsecond line\n"),)


def test_formatter_desugars_with_style_join_defaults(tmp_path: Path) -> None:
    pack = write_pack(
        tmp_path / "formatters.yaml",
        """
schema_version: 1
category:
  id: test_13
  label: Test 13
formatters:
  format.camel: { spoken: ["camel <dictation>"], style: { case: camel } }
  format.lower: { spoken: ["lower <dictation>"], style: { case: lower } }
""",
    )

    result = load_pack_file(pack)

    assert not result.has_errors
    camel = by_id(result.specs, "format.camel")
    lower = by_id(result.specs, "format.lower")
    assert camel.slots["dictation"].type == "dictation"
    assert camel.steps[0].style.join == ""
    assert lower.steps[0].style.join == " "


def test_duplicate_command_ids_across_files_are_errors(tmp_path: Path) -> None:
    write_pack(
        tmp_path / "one.yaml",
        """
schema_version: 1
category:
  id: test_14
  label: Test 14
commands:
  dup.command:
    spoken: ["one"]
    do: [ { text: "one" } ]
""",
    )
    write_pack(
        tmp_path / "two.yaml",
        """
schema_version: 1
category:
  id: test_15
  label: Test 15
commands:
  dup.command:
    spoken: ["two"]
    do: [ { text: "two" } ]
""",
    )

    result = load_command_packs(tmp_path)

    assert result.has_errors
    assert result.specs == ()
    assert any("Duplicate command id" in diagnostic.message for diagnostic in result.diagnostics)


def test_duplicate_byte_identical_spoken_patterns_are_errors(tmp_path: Path) -> None:
    pack = write_pack(
        tmp_path / "duplicates.yaml",
        """
schema_version: 1
category:
  id: test_16
  label: Test 16
commands:
  one:
    spoken: ["same"]
    do: [ { text: "one" } ]
  two:
    spoken: ["same"]
    do: [ { text: "two" } ]
""",
    )

    result = load_pack_file(pack)

    assert result.has_errors
    assert result.specs == ()
    assert any("Spoken pattern 'same' duplicates one" in d.message for d in result.diagnostics)


def test_pattern_errors_are_reported(tmp_path: Path) -> None:
    pack = write_pack(
        tmp_path / "bad-pattern.yaml",
        """
schema_version: 1
category:
  id: test_17
  label: Test 17
commands:
  unknown.slot:
    spoken: ["up <n>"]
    do: [ { text: "x" } ]
  bad.dictation:
    spoken: ["say <text> now"]
    slots: { text: { type: dictation } }
    do: [ { insert_dictation: text } ]
""",
    )

    result = load_pack_file(pack)

    assert result.has_errors
    messages = "\n".join(d.message for d in result.diagnostics)
    assert "Unknown slot reference <n>" in messages
    assert "Free-text slot must be the final term" in messages


def test_unknown_verb_malformed_chord_and_invalid_key_sequence_are_errors(
    tmp_path: Path,
) -> None:
    pack = write_pack(
        tmp_path / "bad-actions.yaml",
        """
schema_version: 1
category:
  id: test_18
  label: Test 18
commands:
  bad.verb:
    spoken: ["bad verb"]
    do: [ { frobnicate: true } ]
  bad.chord:
    spoken: ["bad chord"]
    do: [ { key: { chord: frobnicate } } ]
  bad.keys:
    spoken: ["bad keys"]
    do: [ { keys: "tab/5" } ]
""",
    )

    result = load_pack_file(pack)

    assert result.has_errors
    messages = "\n".join(d.message for d in result.diagnostics)
    assert "unknown verb 'frobnicate'" in messages
    assert "Malformed chord 'frobnicate'" in messages
    assert "Invalid key sequence 'tab/5'" in messages


def test_interpolation_errors_are_reported(tmp_path: Path) -> None:
    pack = write_pack(
        tmp_path / "bad-interpolation.yaml",
        """
schema_version: 1
category:
  id: test_19
  label: Test 19
commands:
  bad.text:
    spoken: ["bad text"]
    do: [ { text: "{missing}" } ]
  bad.repeat:
    spoken: ["bad repeat"]
    slots: { text: { type: dictation } }
    do: [ { key: { chord: up, repeat: "{text}" } } ]
  bad.chord.slot:
    spoken: ["bad chord slot"]
    slots: { text: { type: dictation } }
    do: [ { key: { chord: "{text}" } } ]
  bad.keys.repeat:
    spoken: ["bad keys repeat"]
    slots: { text: { type: dictation } }
    do: [ { keys: "up:{text}" } ]
""",
    )

    result = load_pack_file(pack)

    assert result.has_errors
    messages = "\n".join(d.message for d in result.diagnostics)
    assert "undeclared slot 'missing'" in messages
    assert "Slot 'text' must be type 'integer'" in messages
    assert "Slot 'text' must be type 'key_chord'" in messages


def test_open_window_slot_and_activation_verb_load_active(tmp_path: Path) -> None:
    pack = write_pack(
        tmp_path / "reserved.yaml",
        """
schema_version: 1
category:
  id: test_20
  label: Test 20
commands:
  future.window:
    spoken: ["switch to <target>"]
    slots: { target: { type: open_window } }
    auto_release: false
    window_precondition: false
    do: [ { activate_window: target } ]
""",
    )

    result = load_pack_file(pack)

    assert not result.has_errors
    assert len(result.specs) == 1
    spec = result.specs[0]
    assert spec.active
    assert spec.inactive_reason is None
    assert spec.steps[0].slot == "target"
    assert result.diagnostics == ()


def test_invalid_set_mic_state_and_listens_when_are_errors(tmp_path: Path) -> None:
    pack = write_pack(
        tmp_path / "bad-state.yaml",
        """
schema_version: 1
category:
  id: test_21
  label: Test 21
commands:
  bad.mic:
    spoken: ["bad mic"]
    do: [ { set_mic_state: muted } ]
  bad.listen:
    spoken: ["bad listen"]
    listens_when: muted
    do: [ { text: "x" } ]
""",
    )

    result = load_pack_file(pack)

    assert result.has_errors
    messages = "\n".join(d.message for d in result.diagnostics)
    assert "set_mic_state" in messages
    assert "listens_when" in messages


def test_choice_slot_with_multi_token_spoken_choices(tmp_path: Path) -> None:
    pack = write_pack(
        tmp_path / "choices.yaml",
        """
schema_version: 1
category:
  id: test_22
  label: Test 22
commands:
  file.open:
    spoken: ["open <target>"]
    slots:
      target:
        type: choice
        choices:
          new file: new
          settings panel: settings
    do: [ { text: "{target}" } ]
""",
    )

    result = load_pack_file(pack)

    assert not result.has_errors
    assert result.specs[0].slots["target"].choices == {
        "new file": "new",
        "settings panel": "settings",
    }


def test_port_manifest_is_skipped_during_pack_discovery(tmp_path: Path) -> None:
    write_pack(
        tmp_path / "commands.yaml",
        """
schema_version: 1
category:
  id: test_23
  label: Test 23
commands:
  ok:
    spoken: ["ok"]
    do: [ { text: "ok" } ]
""",
    )
    write_pack(
        tmp_path / "port_manifest.yaml",
        """
this: is not a command pack
""",
    )

    result = load_command_packs(tmp_path)

    assert not result.has_errors
    assert [spec.id for spec in result.specs] == ["ok"]


def test_window_precondition_is_a_strict_boolean_command_field(tmp_path: Path) -> None:
    disabled = write_pack(
        tmp_path / "disabled.yaml",
        """
schema_version: 1
category:
  id: test_24
  label: Test 24
commands:
  global.command:
    spoken: ["global"]
    window_precondition: false
    do: [ { text: "global" } ]
""",
    )
    invalid = write_pack(
        tmp_path / "invalid.yaml",
        """
schema_version: 1
category:
  id: test_25
  label: Test 25
commands:
  invalid.command:
    spoken: ["invalid"]
    window_precondition: "false"
    do: [ { text: "invalid" } ]
""",
    )

    loaded = load_pack_file(disabled)
    rejected = load_pack_file(invalid)

    assert not loaded.has_errors
    assert loaded.specs[0].window_precondition is False
    assert rejected.has_errors
    assert "window_precondition" in "\n".join(item.message for item in rejected.diagnostics)


def test_sequence_safe_key_command_loads_explicit_composition(tmp_path: Path) -> None:
    pack = write_pack(
        tmp_path / "sequence.yaml",
        """
schema_version: 1
category:
  id: test_26
  label: Test 26
commands:
  cursor.up:
    spoken: ["up"]
    sequence_policy: sequence_safe
    do: [{key: {chord: up}}]
""",
    )

    result = load_pack_file(pack)

    assert not result.has_errors
    assert result.specs[0].composition.sequence_policy == "sequence_safe"
    assert not result.specs[0].composition.requires_followup_observation


@pytest.mark.parametrize(
    ("fields", "slots", "action", "message"),
    [
        (
            "",
            "slots: {text: {type: dictation}}",
            "{key: {chord: up}}",
            "open-tail slot",
        ),
        ("risk: high", "", "{key: {chord: up}}", "cannot be high risk"),
        (
            "requires_followup_observation: true",
            "",
            "{key: {chord: up}}",
            "follow-up observation",
        ),
        ("", "", "{set_mic_state: asleep}", "change microphone state"),
        ("", "", "{modifier: {hold: shift}}", "persistent modifiers"),
        ("", "", "{text: hello}", "sequence behavior is not classified"),
        (
            "listens_when: asleep",
            "",
            "{key: {chord: up}}",
            "terminal microphone interaction",
        ),
    ],
)
def test_loader_rejects_unsafe_sequence_composition(
    tmp_path: Path,
    fields: str,
    slots: str,
    action: str,
    message: str,
) -> None:
    pack = write_pack(
        tmp_path / "unsafe-sequence.yaml",
        f"""
schema_version: 1
category:
  id: test_27
  label: Test 27
commands:
  unsafe.command:
    spoken: ["unsafe"]
    sequence_policy: sequence_safe
    {fields}
    {slots}
    do: [{action}]
""",
    )

    result = load_pack_file(pack)

    assert result.has_errors
    assert message in "\n".join(item.message for item in result.diagnostics)


@pytest.mark.parametrize(
    ("command_body", "message"),
    [
        (
            """
    spoken: ["switch to <target>"]
    slots: {target: {type: open_window}}
    auto_release: false
    window_precondition: false
    sequence_policy: sequence_safe
    do: [{activate_window: target}]
""",
            "cannot activate a window",
        ),
        (
            """
    spoken: ["transform that"]
    auto_release: false
    window_precondition: true
    sequence_policy: sequence_safe
    do: [{transform_last_dictation: {transform: cap}}]
""",
            "single_only",
        ),
        (
            """
    spoken: ["select <target>"]
    slots: {target: {type: document_text}}
    auto_release: false
    sequence_policy: sequence_safe
    do: [{select_text_range: target}]
""",
            "open-tail slot",
        ),
    ],
)
def test_loader_rejects_semantic_and_inactive_sequence_commands(
    tmp_path: Path,
    command_body: str,
    message: str,
) -> None:
    pack = write_pack(
        tmp_path / "unsafe-semantic-sequence.yaml",
        f"""
schema_version: 1
category:
  id: test_28
  label: Test 28
commands:
  unsafe.command:
{command_body}
""",
    )

    result = load_pack_file(pack)

    assert result.has_errors
    assert message in "\n".join(item.message for item in result.diagnostics)


def _categorized(category_id: str, label: str, commands: str) -> str:
    return (
        f"schema_version: 1\ncategory: {{ id: {category_id}, label: {label} }}\n"
        f"commands:\n{commands}"
    )


def test_repeated_yaml_key_is_an_error_not_a_silent_override(tmp_path: Path) -> None:
    pack = write_pack(
        tmp_path / "repeated.yaml",
        _categorized(
            "repeated",
            "Repeated",
            """  same.id:
    spoken: ["first"]
    do: [ { text: "first" } ]
  same.id:
    spoken: ["second"]
    do: [ { text: "second" } ]
""",
        ),
    )

    result = load_pack_file(pack)

    assert result.has_errors
    assert result.specs == ()
    assert "duplicate key: 'same.id'" in "\n".join(item.message for item in result.diagnostics)


@pytest.mark.parametrize(
    ("second_id", "second_label", "message"),
    [
        ("editing", "Other", "Category id 'editing' is already declared"),
        ("other", "EDITING", "Category label 'EDITING' is already declared"),
    ],
)
def test_category_ids_and_labels_are_unique_across_packs(
    tmp_path: Path, second_id: str, second_label: str, message: str
) -> None:
    write_pack(
        tmp_path / "a.yaml",
        _categorized("editing", "Editing", '  a.one:\n    spoken: ["one"]\n    do: [ { text: "1" } ]\n'),
    )
    write_pack(
        tmp_path / "b.yaml",
        _categorized(second_id, second_label, '  b.two:\n    spoken: ["two"]\n    do: [ { text: "2" } ]\n'),
    )

    result = load_command_packs(tmp_path)

    assert result.has_errors
    assert message in "\n".join(item.message for item in result.diagnostics)


@pytest.mark.parametrize(
    ("header", "message"),
    [
        ("schema_version: 1\n", "category"),
        ("schema_version: 2\ncategory: { id: x, label: X }\n", "schema version 1"),
        ("version: 1\ncategory: { id: x, label: X }\n", "schema_version"),
        ("schema_version: 1\ncategory: { id: general, label: Mine }\n", "reserved"),
        ("schema_version: 1\ncategory: { id: Bad-Id, label: X }\n", "stable"),
    ],
)
def test_pack_header_is_strict(tmp_path: Path, header: str, message: str) -> None:
    pack = write_pack(
        tmp_path / "header.yaml",
        header + 'commands:\n  x.one:\n    spoken: ["one"]\n    do: [ { text: "1" } ]\n',
    )

    result = load_pack_file(pack)

    assert result.has_errors
    assert message in "\n".join(item.message for item in result.diagnostics)


def test_shipped_packs_each_declare_a_distinct_category() -> None:
    result = load_command_packs(Path("config/commands"))

    assert not result.has_errors
