# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import pytest

from voice_muffin.core.config import (
    TRANSCRIPTION_MAX_RENDER_CHARS_LIMIT,
    InsertionConfig,
    TranscriptionConfig,
    load_config,
    locate_default_config,
)
from voice_muffin.insertion.policy import (
    load_default_insertion_policy,
    locate_default_insertion_policy,
)
from voice_muffin.number_parsing import (
    load_default_number_catalog,
    locate_default_number_catalog,
)
from voice_muffin.transcription.guidelines import (
    guideline_configuration_from_data,
    load_default_transcription_guidelines,
    locate_default_transcription_guidelines,
)


def test_startup_loads_all_immutable_formatting_catalogs() -> None:
    config = load_config()
    with locate_default_config().open("rb") as handle:
        authored = tomllib.load(handle)
    policy = load_default_insertion_policy()
    guidelines = load_default_transcription_guidelines()
    numbers = load_default_number_catalog()

    assert config.insertion_policy == policy
    assert config.transcription_guidelines == guidelines
    assert config.number_catalog == numbers
    assert locate_default_insertion_policy().is_file()
    assert locate_default_transcription_guidelines().is_file()
    assert locate_default_number_catalog().is_file()
    assert policy.semantic_digest == load_default_insertion_policy().semantic_digest
    assert (
        guidelines.semantic_digest
        == load_default_transcription_guidelines().semantic_digest
    )
    assert config.insertion == InsertionConfig(**authored.get("insertion", {}))
    assert config.transcription == TranscriptionConfig(
        **authored.get("transcription", {})
    )
    assert numbers.identity.semantic_digest == (
        load_default_number_catalog().identity.semantic_digest
    )


def test_dictation_context_fallback_accepts_explicit_values(
    tmp_path: Path,
) -> None:
    enabled_path = tmp_path / "fallback-enabled.toml"
    enabled_path.write_text(
        "[insertion]\ndictation_context_fallback = true\n",
        encoding="utf-8",
    )
    disabled_path = tmp_path / "fallback-disabled.toml"
    disabled_path.write_text(
        "[insertion]\ndictation_context_fallback = false\n",
        encoding="utf-8",
    )

    enabled = load_config(enabled_path)
    disabled = load_config(disabled_path)

    assert enabled.insertion.dictation_context_fallback is True
    assert disabled.insertion.dictation_context_fallback is False
    assert (
        enabled.configuration_generation
        != disabled.configuration_generation
    )


@pytest.mark.parametrize(
    ("mutation", "error"),
    [
        (
            lambda data: data["context_overlays"]["endpoint"][0].update(
                {"unexpected": True}
            ),
            "unknown keys",
        ),
        (
            lambda data: data["context_overlays"]["endpoint"][0].update(
                {"when": {"window_title": "private"}}
            ),
            "unknown predicate",
        ),
        (
            lambda data: data["baseline"]["capitalization"].update(
                {"sentence_initial_caps": "yes"}
            ),
            "boolean",
        ),
        (
            lambda data: data["context_overlays"]["endpoint"].append(
                {
                    "id": "endpoint-code",
                    "when": {"app": "other"},
                    "values": {
                        "spacing": {"smart_word_boundary": " "}
                    },
                }
            ),
            "unique",
        ),
        (
            lambda data: data.update({"fallback_locale": "fr-CA"}),
            "fallback",
        ),
        (
            lambda data: data["context_overlays"]["endpoint"][0].update(
                {"id": "a" * 65}
            ),
            "stable and nonempty",
        ),
    ],
)
def test_guideline_loader_rejects_unknown_types_keys_and_duplicate_ids(
    mutation,  # type: ignore[no-untyped-def]
    error: str,
) -> None:
    data = valid_data()
    mutation(data)
    with pytest.raises((TypeError, ValueError), match=error):
        guideline_configuration_from_data(data)


def test_configured_paths_are_local_and_missing_files_fail_startup(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing-policy.yaml"
    path = tmp_path / "config.toml"
    path.write_text(
        f'[insertion]\ncontext_rules_path = "{missing.as_posix()}"\n',
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError):
        load_config(path)


@pytest.mark.parametrize(
    ("value", "error"),
    [
        (0, "must be positive"),
        (-1, "must be positive"),
        (True, "must be an integer"),
        (
            TRANSCRIPTION_MAX_RENDER_CHARS_LIMIT + 1,
            "exceeds the reviewed maximum",
        ),
    ],
)
def test_render_bound_rejects_nonpositive_noninteger_and_excessive_values(
    value: object,
    error: str,
) -> None:
    with pytest.raises((TypeError, ValueError), match=error):
        TranscriptionConfig(max_render_chars=value)  # type: ignore[arg-type]


def test_shipped_toml_is_bom_free() -> None:
    assert not Path("config/default.toml").read_bytes().startswith(
        b"\xef\xbb\xbf"
    )


def valid_data() -> dict[str, Any]:
    return {
        "schema_version": 2,
        "locale": "en-US",
        "fallback_locale": "en-US",
        "baseline": {
            "id": "baseline",
            "capitalization": {
                "sentence_initial_caps": True,
                "after_terminal_punctuation": True,
            },
            "spacing": {"smart_word_boundary": " "},
            "numbers": {
                "automatic": True,
                "cardinal": {
                    "style": "mixed",
                    "mixed_minimum": 10,
                    "maximum_scale": "million",
                },
                "decimal": {
                    "style": "digits",
                    "separator": ".",
                    "maximum_fraction_digits": 12,
                },
                "grouping": {
                    "enabled": True,
                    "separator": ",",
                    "sizes": [3],
                    "minimum_integer_digits": 4,
                },
                "year": {
                    "style": "digits",
                    "minimum": 1900,
                    "maximum": 2100,
                    "grouping": False,
                },
            },
            "punctuation": {"spoken_punctuation_enabled": True},
        },
        "context_overlays": {
            "endpoint": [
                {
                    "id": "endpoint-code",
                    "when": {"app": "code"},
                    "values": {
                        "spacing": {"smart_word_boundary": " "}
                    },
                }
            ],
            "execution_observation": [],
        },
    }
