# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest

from voice_muffin.core.config import load_config_text
from voice_muffin.gui.workers import _display_info, _format_quality_status
from voice_muffin.runtime.bootstrap import SessionBundle


@pytest.mark.parametrize(
    ("provider_id", "model_id", "policy_status", "enabled", "expected"),
    (
        ("whisper", "small.en", None, True, "whisper (small.en) · CUDA disabled (CPU)"),
        (
            "vosk",
            "models/vosk/vosk-model-small-en-us-0.15",
            None,
            True,
            "vosk (vosk-model-small-en-us-0.15)",
        ),
        ("vosk", r"D:\models\vosk-quality", None, True, "vosk (vosk-quality)"),
        ("whisper", None, None, True, "whisper · CUDA disabled (CPU)"),
        (None, None, "not_permitted", True, "not_permitted"),
        (None, None, None, True, "enabled"),
        (None, None, None, False, "disabled"),
    ),
)
def test_quality_status_identifies_the_active_model_without_a_full_path(
    provider_id: str | None,
    model_id: str | None,
    policy_status: str | None,
    enabled: bool,
    expected: str,
) -> None:
    assert _format_quality_status(
        provider_id=provider_id,
        model_id=model_id,
        policy_status=policy_status,
        enabled=enabled,
        whisper_device="cpu",
    ) == expected


@pytest.mark.parametrize(
    ("provider_id", "enabled", "expected"),
    (
        ("whisper", True, "whisper (small.en) · CUDA enabled"),
        ("vosk", True, "vosk (small.en)"),
        (None, False, "disabled"),
        (None, True, "not_permitted"),
    ),
)
def test_cuda_is_only_advertised_for_a_loaded_whisper_provider(
    provider_id: str | None, enabled: bool, expected: str,
) -> None:
    assert _format_quality_status(
        provider_id=provider_id,
        model_id="small.en",
        policy_status="not_permitted" if enabled else "disabled",
        enabled=enabled,
        whisper_device="cuda",
    ) == expected


@pytest.mark.parametrize("device", ["cuda", "cpu"])
def test_home_display_uses_the_loaded_environment_device(device: str) -> None:
    config = load_config_text(f'[whisper]\ndevice = "{device}"\ncompute_type = "int8"\n')
    quality = SimpleNamespace(
        provider_id="whisper", model_id="models/whisper/base.en",
        policy_status=None, enabled=True,
    )
    bundle = cast(SessionBundle, SimpleNamespace(
        environment=SimpleNamespace(
            config=config, selected_bias="off", quality_model_availability=(),
        ),
        quality_manager=SimpleNamespace(diagnostics=lambda: quality),
        recognition_manager=SimpleNamespace(configured_sources=("general",)),
        session=SimpleNamespace(mic_state="awake"),
        mixed_text_mode="live", quality_unavailable_detail=None, pack_diagnostics=(),
    ))

    status = _display_info(bundle).quality_status

    assert "whisper (base.en)" in status
    assert ("CUDA enabled" if device == "cuda" else "CUDA disabled (CPU)") in status
