# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from voice_muffin.commands.loader import load_command_packs
from voice_muffin.commands.model import Chord, CommandSpec, KeyStep
from voice_muffin.commands.resolver import CommandResolver
from voice_muffin.core.config import load_config
from voice_muffin.devtools.export_vosk_grammar import grammar_words_for_specs
from voice_muffin.directives.catalog import (
    SetLiteralNextEffect,
    SetNextNumberStyleEffect,
    SetNextTokenCaseEffect,
    SetPersistentCapsEffect,
    SuppressNextBoundaryEffect,
    directive_catalog_from_data,
    load_default_directive_catalog,
    load_directive_catalog,
)
from voice_muffin.directives.model import DirectiveHomophone
from voice_muffin.recognition.window_vocabulary import (
    WindowVocabularyInput,
    initial_prepared_bias_vocabulary,
    prepare_bias_vocabulary,
)


def test_default_catalog_has_one_recognition_and_typed_effect_per_live_id() -> None:
    catalog = load_default_directive_catalog()

    assert catalog.identity.schema_version == 1
    assert catalog.identity.locale == "en-US"
    assert len(catalog.identity.semantic_digest) == 64
    assert catalog.homophones == (DirectiveHomophone("know", "no"),)
    assert tuple(spec.id for spec in catalog.recognition_specs) == (
        "initial_cap_next",
        "initial_caps_on",
        "all_caps_next",
        "all_caps_on",
        "no_caps_next",
        "no_caps_on",
        "caps_off",
        "no_space",
        "numeral_next",
        "literal_next",
    )
    assert tuple(spec.directive_id for spec in catalog.effects) == (
        "initial_cap_next",
        "initial_caps_on",
        "all_caps_next",
        "all_caps_on",
        "no_caps_next",
        "no_caps_on",
        "caps_off",
        "no_space",
        "numeral_next",
        "literal_next",
    )
    assert catalog.recognition_for("caps_off").spoken_patterns == (
        "caps off",
        "all caps off",
        "no caps off",
    )
    assert catalog.effect_for("initial_caps_on").effect == (
        SetPersistentCapsEffect("initial")
    )
    assert catalog.effect_for("all_caps_on").effect == (
        SetPersistentCapsEffect("upper")
    )
    assert catalog.effect_for("no_caps_on").effect == (
        SetPersistentCapsEffect("lower")
    )
    assert catalog.effect_for("caps_off").effect == SetPersistentCapsEffect("normal")
    assert catalog.effect_for("no_space").effect == SuppressNextBoundaryEffect()
    assert catalog.effect_for("initial_cap_next").effect == SetNextTokenCaseEffect(
        "capitalized"
    )
    assert catalog.effect_for("all_caps_next").effect == SetNextTokenCaseEffect(
        "upper"
    )
    assert catalog.effect_for("no_caps_next").effect == SetNextTokenCaseEffect(
        "lower"
    )
    assert catalog.effect_for("numeral_next").effect == SetNextNumberStyleEffect(
        "digits"
    )
    assert catalog.effect_for("literal_next").effect == SetLiteralNextEffect()
    assert all(spec.inline for spec in catalog.recognition_specs)
    assert {"caps_on", "cap_next"}.isdisjoint(
        spec.id for spec in catalog.recognition_specs
    )
    assert "spell" not in {spec.id for spec in catalog.recognition_specs}


def test_semantic_digest_ignores_mapping_and_format_order_but_changes_semantics() -> None:
    raw = _catalog_data()
    raw["homophones"]["en-US"]["of"] = "off"
    reordered = {
        "homophones": {
            "en-US": {
                key: raw["homophones"]["en-US"][key]
                for key in ("of", "know")
            }
        },
        "transcription_directives": {
            key: raw["transcription_directives"][key]
            for key in ("no_space", "caps_off", "all_caps_on")
        },
        "locale": "en-US",
        "schema_version": 1,
    }

    baseline = directive_catalog_from_data(raw)
    equivalent = directive_catalog_from_data(reordered)
    changed_raw = deepcopy(raw)
    changed_raw["transcription_directives"]["all_caps_on"]["spoken"]["en-US"] = [
        "enable caps"
    ]
    changed = directive_catalog_from_data(changed_raw)
    changed_homophone_raw = deepcopy(raw)
    changed_homophone_raw["homophones"]["en-US"]["know"] = "off"
    changed_homophone = directive_catalog_from_data(changed_homophone_raw)
    changed_inline_raw = deepcopy(raw)
    changed_inline_raw["transcription_directives"]["no_space"]["inline"] = False
    changed_inline = directive_catalog_from_data(changed_inline_raw)

    assert equivalent.identity.semantic_digest == baseline.identity.semantic_digest
    assert changed.identity.semantic_digest != baseline.identity.semantic_digest
    assert changed_homophone.identity.semantic_digest != baseline.identity.semantic_digest
    assert changed_inline.identity.semantic_digest != baseline.identity.semantic_digest

    baseline_words = grammar_words_for_specs((), directive_catalog=baseline)
    changed_homophone_words = grammar_words_for_specs(
        (),
        directive_catalog=changed_homophone,
    )
    assert changed_homophone_words == baseline_words
    assert {"know", "of"}.isdisjoint(baseline_words)
    assert initial_prepared_bias_vocabulary(
        baseline_words,
        prepared_at_ns=1,
    ) == initial_prepared_bias_vocabulary(
        changed_homophone_words,
        prepared_at_ns=1,
    )


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda raw: raw.update(schema_version=2),
            "schema version",
        ),
        (
            lambda raw: raw.update(extra=True),
            "unknown key",
        ),
        (
            lambda raw: raw["transcription_directives"]["all_caps_on"].update(
                axis="mode"
            ),
            "axis",
        ),
        (
            lambda raw: raw["transcription_directives"]["all_caps_on"].update(
                lifetime="session"
            ),
            "lifetime",
        ),
        (
            lambda raw: raw["transcription_directives"]["all_caps_on"]["effect"].update(
                kind="python_callback"
            ),
            "effect kind",
        ),
        (
            lambda raw: raw["transcription_directives"]["no_space"]["effect"].update(
                value=False
            ),
            "unknown key",
        ),
        (
            lambda raw: raw["transcription_directives"]["no_space"].pop(
                "inline"
            ),
            "missing key",
        ),
    ],
)
def test_catalog_rejects_unknown_or_open_ended_declarations(
    mutate: object,
    message: str,
) -> None:
    raw = _catalog_data()
    mutate(raw)  # type: ignore[operator]
    with pytest.raises((TypeError, ValueError), match=message):
        directive_catalog_from_data(raw)


def test_catalog_rejects_duplicate_yaml_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.yaml"
    path.write_text(
        """
schema_version: 1
locale: en-US
locale: en-CA
transcription_directives: {}
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate"):
        load_directive_catalog(path)


def test_catalog_rejects_non_equivalent_spoken_tie() -> None:
    raw = _catalog_data()
    raw["transcription_directives"]["no_space"]["spoken"]["en-US"] = [
        "all caps on"
    ]
    raw["transcription_directives"]["no_space"]["priority"] = 0

    with pytest.raises(ValueError, match="ambiguity"):
        directive_catalog_from_data(raw)


def test_catalog_rejects_repair_expanded_directive_tie() -> None:
    raw = _catalog_data()
    raw["transcription_directives"]["no_space"]["spoken"]["en-US"] = [
        "know caps off"
    ]

    with pytest.raises(ValueError, match="repair ambiguity"):
        directive_catalog_from_data(raw)


@pytest.mark.parametrize(
    ("homophones", "message"),
    [
        ({"new word": "no"}, "normalized token"),
        ({"no": "no"}, "must change"),
        ({"know": "no", "no": "off"}, "non-recursive"),
        ({"won": "one"}, "unused"),
        ({"know": ["no"]}, "string tokens"),
    ],
)
def test_catalog_rejects_invalid_homophone_maps(
    homophones: object,
    message: str,
) -> None:
    raw = _catalog_data()
    raw["homophones"]["en-US"] = homophones

    with pytest.raises((TypeError, ValueError), match=message):
        directive_catalog_from_data(raw)


def test_catalog_rejects_duplicate_homophone_yaml_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate-homophone.yaml"
    path.write_text(
        """
schema_version: 1
locale: en-US
homophones:
  en-US:
    know: "no"
    know: off
transcription_directives: {}
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate"):
        load_directive_catalog(path)


def test_command_collision_validation_belongs_to_resolver_construction(
    tmp_path: Path,
) -> None:
    catalog_path = tmp_path / "directives.yaml"
    catalog_path.write_text(
        Path("config/directives/en-US.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    command = CommandSpec(
        id="collision",
        spoken_patterns=("caps on",),
        slots={},
        steps=(KeyStep(Chord("c")),),
    )

    catalog = load_directive_catalog(catalog_path)

    with pytest.raises(ValueError, match="collision"):
        CommandResolver((command,), directive_catalog=catalog)


def test_configuration_injects_one_catalog_identity_everywhere() -> None:
    config = load_config()
    resolver = CommandResolver((), directive_catalog=config.directive_catalog)
    packs = load_command_packs(
        config.commands.packs_dir,
        directive_catalog=config.directive_catalog,
    )
    words = grammar_words_for_specs(
        (),
        directive_catalog=config.directive_catalog,
    )

    assert resolver.directive_catalog is config.directive_catalog
    assert resolver.directive_specs is config.directive_catalog.recognition_specs
    assert packs.directive_catalog_identity == config.directive_catalog.identity
    assert {"caps", "on", "off", "no", "now", "space"} <= set(words)
    assert "know" not in words
    assert config.configuration_generation.startswith("config-generation:")


def test_repair_surface_is_not_fixed_bias_but_remains_valid_dynamic_context() -> None:
    catalog = load_default_directive_catalog()
    fixed_words = grammar_words_for_specs((), directive_catalog=catalog)
    initial = initial_prepared_bias_vocabulary(
        fixed_words,
        prepared_at_ns=1,
    )

    prepared = prepare_bias_vocabulary(
        WindowVocabularyInput(("know",), 1, 2),
        initial,
        fixed_words,
        _KnowLexicon(),
        mode="command_plus_context",
        prepared_at_ns=3,
    )

    assert "know" not in initial.grammar_words
    assert prepared.dynamic_words == ("know",)
    assert "know" in prepared.grammar_words
    assert prepared.version == initial.version + 1


class _KnowLexicon:
    def contains(self, word: str) -> bool:
        return word == "know"


def _catalog_data() -> dict[str, object]:
    return {
        "schema_version": 1,
        "locale": "en-US",
        "homophones": {"en-US": {"know": "no"}},
        "transcription_directives": {
            "all_caps_on": {
                "spoken": {"en-US": ["all caps on"]},
                "axis": "capitalization",
                "lifetime": "persistent",
                "inline": True,
                "effect": {
                    "kind": "set_persistent_caps",
                    "value": "upper",
                },
            },
            "caps_off": {
                "spoken": {
                    "en-US": [
                        "caps off",
                        "all caps off",
                        "no caps off",
                    ]
                },
                "axis": "capitalization",
                "lifetime": "persistent",
                "inline": True,
                "effect": {
                    "kind": "set_persistent_caps",
                    "value": "normal",
                },
            },
            "no_space": {
                "spoken": {"en-US": ["no space"]},
                "axis": "spacing",
                "lifetime": "one_shot",
                "inline": True,
                "effect": {"kind": "suppress_next_boundary"},
            },
        },
    }
