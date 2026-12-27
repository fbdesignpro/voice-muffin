# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from pathlib import Path

import pytest

from voice_muffin.core.config import AppConfig, WhisperConfig, load_config


def test_whisper_quality_model_configuration_loads(tmp_path: Path) -> None:
    config = _load_toml(
        tmp_path,
        """
[models]
quality_model = "whisper-base"
vosk_small_path = "models/vosk/small"
vosk_big_path = "models/vosk/big"
whisper_base_path = "models/whisper/base.en"
whisper_small_path = "models/whisper/small.en"

[whisper]
device = "cpu"
compute_type = "int8"
cpu_threads_quality = 0
beam_size = 5
quality_initial_prompt = ""
""",
    )

    assert config.models.quality_model == "whisper-base"
    assert config.models.selected_definition.provider_id == "whisper"
    assert config.models.selected_path == "models/whisper/base.en"
    assert config.whisper == WhisperConfig()


@pytest.mark.parametrize(
    ("toml", "error_type", "message"),
    (
        (
            '[models]\nquality_model = "cloud-magic"\n',
            ValueError,
            "models.quality_model must be one of",
        ),
        (
            '[models]\nquality_model = "WHISPER-BASE"\n',
            ValueError,
            "models.quality_model must be one of",
        ),
        (
            '[models]\nquality_model = " whisper-base "\n',
            ValueError,
            "models.quality_model must be one of",
        ),
        (
            '[models]\nquality_model = 3\n',
            TypeError,
            "models.quality_model must be a string",
        ),
        (
            '[models]\nwhisper_base_path = ""\n',
            ValueError,
            "models.whisper_base_path must not be empty",
        ),
        (
            '[models]\nvosk_big_path = false\n',
            TypeError,
            "models.vosk_big_path must be a string",
        ),
        (
            '[vosk]\nmodel_path = "models/vosk/small"\n',
            ValueError,
            "Unknown top-level config key.*vosk",
        ),
        (
            '[whisper]\nquality_model_path = "models/whisper/base.en"\n',
            TypeError,
            "unexpected keyword argument 'quality_model_path'",
        ),
        (
            '[recognition.quality]\nprovider = "whisper"\n',
            TypeError,
            "unexpected keyword argument 'provider'",
        ),
        (
            '[recognition.quality]\nmodel_path = "models/whisper/base.en"\n',
            TypeError,
            "unexpected keyword argument 'model_path'",
        ),
        (
            '[recognition.quality]\nfast_finalize_timeout_ms = 1000\n',
            TypeError,
            "unexpected keyword argument 'fast_finalize_timeout_ms'",
        ),
        (
            '[recognition.quality]\npayload_finalize_timeout_ms = 1000\n',
            TypeError,
            "unexpected keyword argument 'payload_finalize_timeout_ms'",
        ),
    ),
)
def test_removed_and_invalid_model_settings_fail_clearly(
    tmp_path: Path,
    toml: str,
    error_type: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error_type, match=message):
        _load_toml(tmp_path, toml)


@pytest.mark.parametrize(
    ("name", "value", "error_type", "message"),
    (
        ("device", '"metal"', ValueError, "whisper.device"),
        ("compute_type", '"float16"', ValueError, "whisper.compute_type"),
        (
            "cpu_threads_quality",
            "false",
            TypeError,
            "whisper.cpu_threads_quality must be an integer",
        ),
        (
            "cpu_threads_quality",
            "-1",
            ValueError,
            "whisper.cpu_threads_quality must be non-negative",
        ),
        ("beam_size", "false", TypeError, "whisper.beam_size must be an integer"),
        ("beam_size", "0", ValueError, "whisper.beam_size must be positive"),
    ),
)
def test_whisper_scalar_configuration_is_always_validated(
    tmp_path: Path,
    name: str,
    value: str,
    error_type: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error_type, match=message):
        _load_toml(tmp_path, f"[whisper]\n{name} = {value}\n")


def test_generation_excludes_inactive_model_paths_and_provider_settings(
    tmp_path: Path,
) -> None:
    baseline = _load_toml(
        tmp_path,
        '[models]\nquality_model = "vosk-big"\n',
        name="baseline.toml",
    )
    inactive = _load_toml(
        tmp_path,
        """
[models]
quality_model = "vosk-big"
whisper_base_path = "ignored/base"
whisper_small_path = "ignored/small"

[whisper]
device = "cuda"
compute_type = "float32"
cpu_threads_quality = 3
beam_size = 2
quality_initial_prompt = "ignored prompt"
""",
        name="inactive.toml",
    )
    active_path = _load_toml(
        tmp_path,
        """
[models]
quality_model = "vosk-big"
vosk_big_path = "models/vosk/different"
""",
        name="active-path.toml",
    )
    selected = _load_toml(
        tmp_path,
        '[models]\nquality_model = "whisper-base"\n',
        name="selected.toml",
    )

    assert inactive.configuration_generation == baseline.configuration_generation
    assert active_path.configuration_generation != baseline.configuration_generation
    assert selected.configuration_generation != baseline.configuration_generation


def _load_toml(
    directory: Path,
    source: str,
    *,
    name: str = "config.toml",
) -> AppConfig:
    path = directory / name
    path.write_text(source, encoding="utf-8")
    return load_config(path)
