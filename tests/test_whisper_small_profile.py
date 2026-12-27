# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import cast

import pytest

from voice_muffin.core.config import ModelsConfig, load_config
from voice_muffin.core.quality_models import QUALITY_MODELS, QualityModelId


@pytest.mark.parametrize(
    ("model_id", "provider", "path", "deadline_ms"),
    (
        ("vosk-big", "vosk", "models/vosk/big", 1_000),
        ("whisper-base", "whisper", "models/whisper/base", 1_000),
        ("whisper-small", "whisper", "models/whisper/small", 3_000),
    ),
)
def test_hard_coded_quality_model_policy(
    model_id: str,
    provider: str,
    path: str,
    deadline_ms: int,
) -> None:
    config = ModelsConfig(
        quality_model=cast(QualityModelId, model_id),
        vosk_big_path="models/vosk/big",
        whisper_base_path="models/whisper/base",
        whisper_small_path="models/whisper/small",
    )
    definition = config.selected_definition

    assert config.selected_path == path
    assert definition.provider_id == provider
    assert definition.fast_finalize_timeout_ms == deadline_ms
    assert definition.payload_finalize_timeout_ms == deadline_ms


def test_single_shipped_profile_is_valid_and_launcher_selects_it() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    profile = repo_root / "config" / "default.toml"
    launcher = (repo_root / "start-gui.bat").read_text(encoding="utf-8")
    config = load_config(profile)
    authored = tomllib.loads(profile.read_text(encoding="utf-8"))

    assert config.models.quality_model == authored["models"]["quality_model"]
    assert tuple(definition.model_id for definition in QUALITY_MODELS) == (
        "vosk-big",
        "whisper-base",
        "whisper-small",
    )
    assert not profile.read_bytes().startswith(b"\xef\xbb\xbf")
    assert 'set "CONFIG=%PROJECT_ROOT%config\\default.toml"' in launcher
    assert not (repo_root / "config" / "whisper.toml").exists()
    assert not (repo_root / "config" / "whisper-small.toml").exists()
    assert not (repo_root / "start-default-gui.bat").exists()
    assert not (repo_root / "start-whisper-gui.bat").exists()
    assert not (repo_root / "start-whisper-small-gui.bat").exists()
