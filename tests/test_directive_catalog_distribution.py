# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import os
import subprocess
import sys
import sysconfig
from pathlib import Path, PurePosixPath
from typing import Any

from voice_muffin.core.config import load_config
from voice_muffin.directives import catalog as catalog_module
from voice_muffin.directives.catalog import load_default_directive_catalog
from voice_muffin.gui.assets import application_icon_path
from voice_muffin.gui.fonts import GUI_FONT_ASSETS, locate_gui_font_asset
from voice_muffin.insertion.policy import load_default_insertion_policy
from voice_muffin.lexicon.word_frequencies import load_default_word_frequencies
from voice_muffin.number_parsing import load_default_number_catalog
from voice_muffin.platform.grid_text import locate_grid_font
from voice_muffin.transcription.guidelines import (
    load_default_transcription_guidelines,
)
from voice_muffin.transcription.homophones import locate_default_homophone_catalog
from voice_muffin.transcription.punctuation import (
    load_default_spoken_punctuation_catalog,
)
from voice_muffin.transcription.replacements import (
    load_default_replacement_catalog,
)


def test_installed_catalog_discovery_uses_wheel_data_manifest(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    manifest_path = PurePosixPath("../../../config/directives/en-US.yaml")
    installed_catalog = tmp_path / "prefix" / "config" / "directives" / "en-US.yaml"
    installed_catalog.parent.mkdir(parents=True)
    installed_catalog.write_text("installed catalog", encoding="utf-8")
    missing_direct_path = tmp_path / "site-packages" / "config" / "directives" / "en-US.yaml"
    located: list[PurePosixPath] = []

    class FakeDistribution:
        files = (
            PurePosixPath("voice_muffin/directives/catalog.py"),
            manifest_path,
        )

        def locate_file(self, path: str | PurePosixPath) -> Path:
            normalized = PurePosixPath(path)
            located.append(normalized)
            if normalized == manifest_path:
                return installed_catalog
            return missing_direct_path

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        catalog_module,
        "__file__",
        str(tmp_path / "site-packages" / "voice_muffin" / "directives" / "catalog.py"),
    )
    monkeypatch.setattr(catalog_module, "distribution", lambda name: FakeDistribution())

    assert catalog_module.locate_default_directive_catalog() == installed_catalog
    assert located == [
        PurePosixPath("config/directives/en-US.yaml"),
        manifest_path,
    ]


def test_isolated_wheel_install_loads_authoritative_directive_catalog(
    tmp_path: Path,
) -> None:
    repository = Path(__file__).resolve().parents[1]
    wheelhouse = tmp_path / "wheelhouse"
    subprocess.run(
        (
            sys.executable,
            "-m",
            "build",
            "--wheel",
            "--no-isolation",
            "--outdir",
            str(wheelhouse),
        ),
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    )
    wheels = tuple(wheelhouse.glob("voice_muffin-*.whl"))
    assert len(wheels) == 1

    installed = tmp_path / "installed"
    subprocess.run(
        (
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--no-index",
            "--ignore-installed",
            "--prefix",
            str(installed),
            str(wheels[0]),
        ),
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    probe = """
import json
from voice_muffin.commands.characters import DEFAULT_CHARACTER_VOCABULARY
from voice_muffin.commands.loader import (
    load_command_packs,
    locate_default_command_packs,
)
from voice_muffin.core.config import load_config, locate_default_config
from voice_muffin.devtools.export_vosk_grammar import grammar_words_for_specs
from voice_muffin.directives.catalog import (
    load_default_directive_catalog,
    locate_default_directive_catalog,
)
from voice_muffin.gui.assets import REFERENCE_SHEET_PATH, application_icon_path, locate_gui_asset
from voice_muffin.gui.fonts import GUI_FONT_ASSETS, locate_gui_font_asset
from voice_muffin.insertion.policy import (
    load_default_insertion_policy,
    locate_default_insertion_policy,
)
from voice_muffin.number_parsing import (
    load_default_number_catalog,
    locate_default_number_catalog,
)
from voice_muffin.platform.grid_text import locate_grid_font
from voice_muffin.transcription.guidelines import (
    load_default_transcription_guidelines,
    locate_default_transcription_guidelines,
)
from voice_muffin.transcription.homophones import locate_default_homophone_catalog
from voice_muffin.transcription.punctuation import (
    load_default_spoken_punctuation_catalog,
    locate_default_spoken_punctuation_catalog,
)
from voice_muffin.lexicon.word_frequencies import (
    load_default_word_frequencies,
    locate_default_word_frequencies,
)
from voice_muffin.transcription.replacements import (
    load_default_replacement_catalog,
    locate_default_replacement_catalog,
)

catalog = load_default_directive_catalog()
word_frequencies = load_default_word_frequencies()
policy = load_default_insertion_policy()
guidelines = load_default_transcription_guidelines()
punctuation = load_default_spoken_punctuation_catalog()
numbers = load_default_number_catalog()
replacements = load_default_replacement_catalog()
config = load_config()
packs = load_command_packs(
    locate_default_command_packs(),
    directive_catalog=catalog,
)
print(json.dumps({
    "catalog_path": str(locate_default_directive_catalog()),
    "command_path": str(locate_default_command_packs()),
    "policy_path": str(locate_default_insertion_policy()),
    "guidelines_path": str(locate_default_transcription_guidelines()),
    "punctuation_path": str(locate_default_spoken_punctuation_catalog()),
    "number_path": str(locate_default_number_catalog()),
    "replacement_path": str(locate_default_replacement_catalog()),
    "homophone_path": str(locate_default_homophone_catalog()),
    "word_frequencies_path": str(locate_default_word_frequencies()),
    "config_path": str(locate_default_config()),
    "grid_font_path": str(locate_grid_font()),
    "icon_path": str(application_icon_path()),
    "sheet_path": str(locate_gui_asset(REFERENCE_SHEET_PATH)),
    "gui_font_paths": {
        name.as_posix(): str(locate_gui_font_asset(name)) for name in GUI_FONT_ASSETS
    },
    "configuration_generation": config.configuration_generation,
    "command_pack_digest": config.command_pack_digest,
    "digest": catalog.identity.semantic_digest,
    "policy_digest": policy.semantic_digest,
    "guideline_digest": guidelines.semantic_digest,
    "punctuation_digest": punctuation.identity.semantic_digest,
    "number_digest": numbers.identity.semantic_digest,
    "replacement_digest": replacements.identity.semantic_digest,
    "word_frequencies_digest": word_frequencies.semantic_digest,
    "word_frequencies_count": len(word_frequencies),
    "common_words_count": len(config.common_words),
    "replacement_ids": sorted(value.id for value in replacements.entries),
    "has_period": any(value.id == "period" for value in punctuation.entries),
    "command_count": len(packs.specs),
    "command_errors": packs.has_errors,
    "character_count": len(DEFAULT_CHARACTER_VOCABULARY),
    "directive_count": len(catalog.recognition_specs),
    "grammar_count": len(
        grammar_words_for_specs(packs.specs, directive_catalog=catalog)
    ),
}))
"""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = sysconfig.get_path(
        "purelib",
        vars={"base": str(installed), "platbase": str(installed)},
    )
    completed = subprocess.run(
        (sys.executable, "-c", probe),
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    observed = json.loads(completed.stdout)
    source_catalog = load_default_directive_catalog()
    source_policy = load_default_insertion_policy()
    source_guidelines = load_default_transcription_guidelines()
    source_punctuation = load_default_spoken_punctuation_catalog()
    source_numbers = load_default_number_catalog()
    source_replacements = load_default_replacement_catalog()
    source_config = load_config()
    assert Path(observed["catalog_path"]).is_relative_to(installed)
    assert Path(observed["command_path"]).is_relative_to(installed)
    assert Path(observed["policy_path"]).is_relative_to(installed)
    assert Path(observed["guidelines_path"]).is_relative_to(installed)
    assert Path(observed["punctuation_path"]).is_relative_to(installed)
    assert Path(observed["number_path"]).is_relative_to(installed)
    assert Path(observed["replacement_path"]).is_relative_to(installed)
    installed_homophones = Path(observed["homophone_path"])
    assert installed_homophones.is_relative_to(installed)
    assert installed_homophones.read_bytes() == locate_default_homophone_catalog().read_bytes()
    assert Path(observed["word_frequencies_path"]).is_relative_to(installed)
    assert Path(observed["config_path"]).is_relative_to(installed)
    installed_icon = Path(observed["icon_path"])
    assert installed_icon.is_relative_to(installed)
    assert installed_icon.read_bytes() == application_icon_path().read_bytes()
    sheet = Path(observed["sheet_path"])
    assert sheet.is_relative_to(installed)
    assert sheet.read_bytes() == (repository / "manual/reference-sheet.html").read_bytes()
    assert (sheet.parent / "assets/muffin.png").read_bytes() == (
        repository / "manual/assets/muffin.png"
    ).read_bytes()
    installed_font = Path(observed["grid_font_path"])
    assert installed_font.is_relative_to(installed)
    assert installed_font.read_bytes() == locate_grid_font().read_bytes()
    for relative in GUI_FONT_ASSETS:
        installed_font = Path(observed["gui_font_paths"][relative.as_posix()])
        assert installed_font.is_relative_to(installed)
        assert installed_font.read_bytes() == locate_gui_font_asset(relative).read_bytes()
    assert (
        observed["configuration_generation"]
        == source_config.configuration_generation
    )
    assert observed["command_pack_digest"] == source_config.command_pack_digest
    assert observed["digest"] == source_catalog.identity.semantic_digest
    assert observed["policy_digest"] == source_policy.semantic_digest
    assert observed["guideline_digest"] == source_guidelines.semantic_digest
    assert (
        observed["punctuation_digest"]
        == source_punctuation.identity.semantic_digest
    )
    assert observed["number_digest"] == source_numbers.identity.semantic_digest
    assert (
        observed["replacement_digest"]
        == source_replacements.identity.semantic_digest
    )
    assert observed["replacement_ids"] == sorted(
        value.id for value in source_replacements.entries
    )
    source_word_frequencies = load_default_word_frequencies()
    assert (
        observed["word_frequencies_digest"]
        == source_word_frequencies.semantic_digest
    )
    assert observed["word_frequencies_count"] == len(source_word_frequencies)
    # The installed configuration derives its common words from the installed list.
    assert observed["common_words_count"] == len(source_config.common_words)
    # Catalog wording is expected to evolve; these sentinels only prove useful data loaded.
    assert observed["has_period"] is True
    assert observed["command_count"] > 0
    assert observed["command_errors"] is False
    assert observed["character_count"] > 0
    assert observed["directive_count"] > 0
    assert observed["grammar_count"] > 0
