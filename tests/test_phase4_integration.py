# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path
from typing import get_args

import pytest

from voice_muffin.commands.characters import CHARACTER_VOCABULARY_LOCALE
from voice_muffin.core.config import CommandsConfig, load_config
from voice_muffin.recognition.arbitration import (
    CandidateArbitrator,
    Phase3CandidateArbitrator,
)
from voice_muffin.runtime.events import ProgramTerminalStage


@pytest.mark.parametrize(
    ("toml", "message"),
    (
        ("[audio]\nchannels = \"one\"\n", "audio.channels must be an integer"),
        ("[audio]\nmystery = 1\n", "unexpected keyword argument 'mystery'"),
        (
            "[endpointing]\nvad_aggressiveness = 4\n",
            "endpointing.vad_aggressiveness must be between 0 and 3",
        ),
        (
            "[debug]\nsave_event_log = \"yes\"\n",
            "debug.save_event_log must be a boolean",
        ),
        (
            "[models]\nvosk_small_path = \"\"\n",
            "models.vosk_small_path must not be empty",
        ),
        (
            "[commands]\nauto_release_modifiers = [\"ctrl\", \"ctrl\"]\n",
            "must not contain duplicates",
        ),
        (
            "[directives]\nlocale = \"fr-CA\"\n",
            "differs from the loaded catalog locale",
        ),
        (
            "[insertion]\nallow_unknown_editability = \"yes\"\n",
            "insertion.allow_unknown_editability must be a boolean",
        ),
        (
            "[insertion]\ndictation_context_fallback = \"yes\"\n",
            "insertion.dictation_context_fallback must be a boolean",
        ),
        (
            "[transcription]\nmax_render_chars = 1024\n",
            "max_live_text_utf16_units must not exceed",
        ),
        (
            "[context]\nspeculative = true\nmax_capture_threads = 1\n",
            "max_capture_threads must be at least 2",
        ),
        (
            "[actions]\ntext_cancel_chunk_utf16_units = 2049\n",
            "text_cancel_chunk_utf16_units must not exceed",
        ),
        (
            "[recognition]\nprogram_max_steps = 9\n",
            "program_max_steps exceeds the reviewed maximum",
        ),
        (
            "[recognition.quality]\nlate_result_policy = \"accept\"\n",
            "late_result_policy must be discard",
        ),
    ),
)
def test_complete_config_surface_rejects_invalid_values(
    tmp_path: Path,
    toml: str,
    message: str,
) -> None:
    path = tmp_path / "invalid.toml"
    path.write_text(toml, encoding="utf-8")

    with pytest.raises((TypeError, ValueError), match=message):
        load_config(path)


def test_configuration_generation_is_deterministic_and_content_addressed(
    tmp_path: Path,
) -> None:
    first = load_config()
    second = load_config()

    assert first.configuration_generation == second.configuration_generation
    assert first.command_pack_digest == second.command_pack_digest
    assert first.configuration_generation.startswith("config-generation:")
    assert len(first.configuration_generation.removeprefix("config-generation:")) == 64

    packs = tmp_path / "commands"
    shutil.copytree(Path("config/commands"), packs)
    copied = CommandsConfig(packs_dir=packs.as_posix())
    before = replace(
        first,
        commands=copied,
        command_pack_digest="",
        configuration_generation="",
    )
    repeated = replace(
        first,
        commands=copied,
        command_pack_digest="",
        configuration_generation="",
    )
    changed_pack = packs / "core.text.yaml"
    changed_pack.write_text(
        changed_pack.read_text(encoding="utf-8") + "\n# m21 identity change\n",
        encoding="utf-8",
    )
    after = replace(
        first,
        commands=copied,
        command_pack_digest="",
        configuration_generation="",
    )

    assert before.configuration_generation == repeated.configuration_generation
    assert before.command_pack_digest == repeated.command_pack_digest
    assert after.command_pack_digest != before.command_pack_digest
    assert after.configuration_generation != before.configuration_generation
    nested = packs / "nested"
    nested.mkdir()
    (nested / "identity.yaml").write_text(
        "# nested command-pack identity\n",
        encoding="utf-8",
    )
    after_nested = replace(
        first,
        commands=copied,
    )
    assert after_nested.command_pack_digest != after.command_pack_digest
    assert after_nested.configuration_generation != after.configuration_generation
    assert (
        replace(first, configuration_generation="caller-controlled")
        .configuration_generation
        == first.configuration_generation
    )


def test_config_rejects_unknown_root_and_legacy_topology_selection(
    tmp_path: Path,
) -> None:
    base = Path("config/default.toml").read_text(encoding="utf-8")
    unknown = tmp_path / "unknown.toml"
    unknown.write_text(f"mystery_setting = true\n{base}", encoding="utf-8")
    other_topology = tmp_path / "other-topology.toml"
    other_topology.write_text(
        f'voice_mode = "command"\n{base}',
        encoding="utf-8",
    )
    wrong_type = tmp_path / "wrong-type.toml"
    wrong_type.write_text(f"voice_mode = 1\n{base}", encoding="utf-8")

    with pytest.raises(ValueError, match="Unknown top-level config key"):
        load_config(unknown)
    with pytest.raises(ValueError, match="cannot select another topology"):
        load_config(other_topology)
    with pytest.raises(TypeError, match="legacy voice_mode must be a string"):
        load_config(wrong_type)


def test_legacy_mixed_topology_is_a_no_op_and_locale_authorities_agree(
    tmp_path: Path,
) -> None:
    base = Path("config/default.toml").read_text(encoding="utf-8")
    legacy = tmp_path / "legacy.toml"
    legacy.write_text(f'voice_mode = "mixed"\n{base}', encoding="utf-8")

    canonical = load_config()
    migrated = load_config(legacy)

    assert migrated.configuration_generation == canonical.configuration_generation
    assert migrated.directives.locale == migrated.directive_catalog.locale
    assert (
        migrated.directives.locale
        == migrated.transcription_guidelines.baseline.locale
        == migrated.spoken_punctuation_catalog.locale
        == CHARACTER_VOCABULARY_LOCALE
    )

    mismatched_baseline = replace(
        canonical.transcription_guidelines,
        baseline=replace(
            canonical.transcription_guidelines.baseline,
            locale="fr-CA",
        ),
        fallback_locale="fr-CA",
    )
    with pytest.raises(
        ValueError,
        match="differs from the loaded transcription-guideline baseline",
    ):
        replace(
            canonical,
            transcription_guidelines=mismatched_baseline,
        )


def test_terminal_stages_and_arbitrator_are_phase_neutral() -> None:
    assert get_args(ProgramTerminalStage) == (
        "admission",
        "commands",
        "observation",
        "payload",
        "render",
        "text_effect",
        "state_commit",
        "consumer",
        "complete",
    )
    assert Phase3CandidateArbitrator is CandidateArbitrator
