# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

import tomllib
from pathlib import Path

import pytest

from voice_muffin.core.config import (
    CasingRepairConfig,
    QualityRecognitionConfig,
    RecognitionConfig,
    load_config,
    locate_default_config,
    normalize_bias_vocabulary,
)


def test_recognition_omitted_settings_use_fallbacks(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("", encoding="utf-8")

    assert load_config(path).recognition == RecognitionConfig()


def test_shipped_recognition_config_honors_authored_preferences() -> None:
    # Shipped tuning may override the fallback used when settings are omitted.
    with locate_default_config().open("rb") as handle:
        authored_recognition = dict(tomllib.load(handle).get("recognition", {}))
    authored_quality = authored_recognition.pop("quality", {})
    authored_casing = authored_recognition.pop("casing", {})
    if "bias_vocabulary" in authored_recognition:
        authored_recognition["bias_vocabulary"] = normalize_bias_vocabulary(
            authored_recognition["bias_vocabulary"]
        )

    expected = RecognitionConfig(
        **authored_recognition,
        casing=CasingRepairConfig(**authored_casing),
        quality=QualityRecognitionConfig(**authored_quality),
    )
    assert load_config().recognition == expected


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("0", "must be positive"),
        ("-1", "must be positive"),
        ("false", "must be an integer"),
        ('"500"', "must be an integer"),
    ],
)
def test_stream_finalize_timeout_is_a_positive_integer(
    tmp_path: Path,
    value: str,
    message: str,
) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        f"[recognition]\nstream_finalize_timeout_ms = {value}\n",
        encoding="utf-8",
    )

    with pytest.raises((TypeError, ValueError), match=message):
        load_config(path)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("off", "off"),
        ("command", "command"),
        ("command-plus-context", "command_plus_context"),
    ],
)
def test_bias_vocabulary_values_normalize_once(
    tmp_path: Path,
    value: str,
    expected: str,
) -> None:
    path = tmp_path / "config.toml"
    path.write_text(f'[recognition]\nbias_vocabulary = "{value}"\n', encoding="utf-8")

    assert load_config(path).recognition.bias_vocabulary == expected


def test_invalid_bias_vocabulary_and_bootstrap_timeout_fail_loading(tmp_path: Path) -> None:
    invalid_mode = tmp_path / "invalid-mode.toml"
    invalid_mode.write_text(
        '[recognition]\nbias_vocabulary = "contextual"\n',
        encoding="utf-8",
    )
    invalid_timeout = tmp_path / "invalid-timeout.toml"
    invalid_timeout.write_text(
        "[recognition]\ncatalog_bootstrap_timeout_ms = 0\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="bias vocabulary"):
        load_config(invalid_mode)
    with pytest.raises(ValueError, match="catalog_bootstrap_timeout_ms must be positive"):
        load_config(invalid_timeout)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("0", "must be positive"),
        ("-1", "must be positive"),
        ("false", "must be an integer"),
        ('"512"', "must be an integer"),
    ],
)
def test_bias_context_word_cap_is_a_positive_integer(
    tmp_path: Path,
    value: str,
    message: str,
) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        f"[recognition]\nbias_context_max_dynamic_words = {value}\n",
        encoding="utf-8",
    )

    with pytest.raises((TypeError, ValueError), match=message):
        load_config(path)


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("program_max_steps", "0", "must be positive"),
        ("program_max_steps", "9", "reviewed maximum of 8"),
        ("program_max_steps", "false", "must be an integer"),
        ("program_max_segmentations", "0", "must be positive"),
        ("program_max_segmentations", "65", "reviewed maximum of 64"),
        ("program_max_segmentations", '"64"', "must be an integer"),
    ],
)
def test_program_bounds_are_positive_integers_with_reviewed_caps(
    tmp_path: Path,
    name: str,
    value: str,
    message: str,
) -> None:
    path = tmp_path / "config.toml"
    path.write_text(f"[recognition]\n{name} = {value}\n", encoding="utf-8")

    with pytest.raises((TypeError, ValueError), match=message):
        load_config(path)


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("enabled", "1", "must be a boolean"),
        ("eager_local", '"yes"', "must be a boolean"),
        ("eager_remote", "1", "must be a boolean"),
        ("remote_audio_consent", "0", "must be a boolean"),
        ("payload_lead_in_ms", "0", "must be positive"),
        ("payload_lead_in_ms", "151", "reviewed maximum"),
        ("payload_replay_chunk_ms", "false", "must be an integer"),
        ("payload_replay_chunk_ms", "1001", "reviewed maximum"),
        ("frame_queue_capacity", "false", "must be an integer"),
        ("frame_queue_capacity", "4097", "reviewed maximum"),
        ("late_result_policy", '"revise"', "must be discard"),
    ],
)
def test_quality_settings_are_typed_positive_and_bounded(
    tmp_path: Path,
    name: str,
    value: str,
    message: str,
) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        f"[recognition.quality]\n{name} = {value}\n",
        encoding="utf-8",
    )

    with pytest.raises((TypeError, ValueError), match=message):
        load_config(path)


def test_removed_quality_provider_and_nested_table_are_validated(tmp_path: Path) -> None:
    unknown = tmp_path / "unknown.toml"
    unknown.write_text(
        '[recognition.quality]\nprovider = "cloud-magic"\n',
        encoding="utf-8",
    )
    not_table = tmp_path / "not-table.toml"
    not_table.write_text(
        'recognition = { quality = "vosk" }\n',
        encoding="utf-8",
    )

    with pytest.raises(TypeError, match="unexpected keyword argument 'provider'"):
        load_config(unknown)
    with pytest.raises(TypeError, match="recognition.quality"):
        load_config(not_table)
