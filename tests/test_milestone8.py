# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from pathlib import Path

import pytest
import typer

from voice_muffin.commands.model import (
    Chord,
    CommandSpec,
    KeyStep,
    OpKeyTap,
    OpModifierUp,
)
from voice_muffin.commands.resolver import resolve_text
from voice_muffin.core.config import CommandsConfig, load_config
from voice_muffin.devtools import validate_packs


def test_commands_config_defaults_when_section_is_absent(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text("", encoding="utf-8")

    config = load_config(config_path)

    assert config.commands == CommandsConfig()


def test_commands_config_loads_and_coerces_modifier_list(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        """
[commands]
packs_dir = "custom/packs"
auto_release_modifiers = ["alt", "win"]
""".strip(),
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.commands == CommandsConfig(
        packs_dir="custom/packs",
        auto_release_modifiers=("alt", "win"),
    )


def test_commands_config_rejects_unknown_modifier_at_load(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        """
[commands]
auto_release_modifiers = ["ctrl", "hyper"]
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unknown modifier.*hyper"):
        load_config(config_path)


def test_explicit_packs_directory_beats_devtool_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configured_packs = tmp_path / "configured"
    explicit_packs = tmp_path / "explicit"
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        f'[commands]\npacks_dir = "{configured_packs.as_posix()}"\n',
        encoding="utf-8",
    )
    loaded: list[object] = []
    real = validate_packs.load_commands_config

    def spy(path: Path, **overrides: object) -> object:
        loaded.append(overrides["packs_dir"])
        return real(path, **overrides)  # type: ignore[arg-type]

    monkeypatch.setattr(validate_packs, "load_commands_config", spy)

    with pytest.raises(typer.Exit):
        # The explicit folder does not exist either, so validation fails on it.
        validate_packs.main(
            packs_dir=explicit_packs, config_path=config_path, command_data_dir=None
        )

    assert loaded == [explicit_packs]


def test_resolver_forwards_non_default_auto_release_modifiers() -> None:
    spec = CommandSpec(
        id="cursor.up",
        spoken_patterns=("up",),
        slots={},
        steps=(KeyStep(Chord(key="up")),),
    )

    resolution = resolve_text(
        "up",
        (spec,),
        utterance_id="utt-1",
        auto_release_modifiers=("alt", "win"),
    )

    assert resolution.plan is not None
    assert resolution.plan.ops == (
        OpModifierUp("alt"),
        OpModifierUp("win"),
        OpKeyTap(Chord(key="up")),
    )


def test_validate_packs_detailed_slots_prints_effective_homophone_policy(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text("", encoding="utf-8")
    packs = tmp_path / "packs"
    packs.mkdir()
    (packs / "slots.yaml").write_text(
        """schema_version: 1
category: { id: slots, label: Slots }
commands:
  enabled:
    spoken: ["up <n>"]
    slots: { n: { type: integer } }
    do: [ { key: up } ]
  disabled:
    spoken: ["down <n>"]
    slots: { n: { type: integer, homophone_repair: false } }
    do: [ { key: down } ]
""",
        encoding="utf-8",
    )

    validate_packs.main(
        packs_dir=packs,
        config_path=config_path,
        show_slots=True,
    )

    output = capsys.readouterr().out
    assert "Effective Slot Policies" in output
    assert "Integer Homophone Repair" in output
    assert "enabled" in output and "true" in output
    assert "disabled" in output and "false" in output
