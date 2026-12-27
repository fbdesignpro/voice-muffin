# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Check the public reference against the Windows distribution's actual vocabulary."""

import re
from pathlib import Path

import yaml

from voice_muffin.devtools.build_release import _CONFIG_FILES
from voice_muffin.devtools.release_disclosure import PUBLIC_GUIDES

_ROOT = Path(__file__).resolve().parents[1]
_MANUAL = _ROOT / "manual"


def test_command_reference_covers_shipped_patterns_and_chaining() -> None:
    # Read only the release packs. A checkout can also have personal macros.
    shipped = {}
    for path in _CONFIG_FILES:
        if path.parent != Path("config/commands"):
            continue
        pack = yaml.safe_load((_ROOT / path).read_text(encoding="utf-8"))
        for command in pack["commands"].values():
            for pattern in command["spoken"]:
                # A slash keeps alternatives readable inside Markdown table cells.
                shipped[pattern.replace(" | ", " / ")] = command.get("sequence_policy") == "sequence_safe"

    documented = {}
    for row in (_MANUAL / "commands.md").read_text(encoding="utf-8").splitlines():
        if row.startswith("| `"):
            for phrase in re.findall(r"`([^`]+)`", row.split("|")[1]):
                # Single punctuation marks are examples for the press-symbol slot.
                if len(phrase) > 1:
                    documented[phrase] = row.endswith("| Yes |")

    assert shipped
    assert documented == shipped


def test_dictation_reference_includes_inline_directives() -> None:
    catalog = yaml.safe_load((_ROOT / "config/directives/en-US.yaml").read_text(encoding="utf-8"))
    text = (_MANUAL / "dictation.md").read_text(encoding="utf-8")
    for directive in catalog["transcription_directives"].values():
        for phrase in directive["spoken"]["en-US"]:
            assert f"`{phrase}`" in text


def test_public_manual_is_in_the_windows_source_inventory() -> None:
    assets = {path.relative_to(_ROOT).as_posix() for path in _MANUAL.rglob("*") if path.is_file()}
    assert assets == {name for name in PUBLIC_GUIDES if name.startswith("manual/")}
    for name in PUBLIC_GUIDES:
        assert (_ROOT / name).is_file(), name
