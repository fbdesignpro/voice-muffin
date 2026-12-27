# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import importlib.util
import wave
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from tests.m18_helpers import render_case
from voice_muffin.core.config import AppConfig, load_config
from voice_muffin.recognition.model import RecognizerProfile
from voice_muffin.recognition.quality import QualityAdapterResult
from voice_muffin.recognition.quality_whisper import (
    WhisperQualityRecognitionProvider,
    create_whisper_quality_provider,
    load_whisper_quality_model,
)
from voice_muffin.recognition.whisper_tokens import (
    QUALITY_BANNED_CHARACTERS,
    preflight_whisper_model,
)
from voice_muffin.transcription.model import TextInsertionProposal

_MODEL_PATH = Path("models/whisper/base.en")
_SHORT_FIXTURE = Path("tests/fixtures/audio/voice-muffin.wav")
_NUMBER_FIXTURE = Path(
    "debug_runs/m115-whisper-corpus-01/short-run/utterances/"
    "dictation_short_utt_0002.wav"
)


@pytest.fixture(scope="module")
def real_provider() -> Iterator[WhisperQualityRecognitionProvider]:
    if importlib.util.find_spec("faster_whisper") is None:
        pytest.skip("the optional whisper extra is not installed")
    try:
        preflight_whisper_model(_MODEL_PATH)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    config = _config()
    model = load_whisper_quality_model(config)
    provider = create_whisper_quality_provider(config, model)
    try:
        yield provider
    finally:
        provider.close()


@pytest.mark.model
def test_real_whisper_provider_decodes_nonempty_punctuation_free_text(
    real_provider: WhisperQualityRecognitionProvider,
) -> None:
    result = _decode_wav(real_provider, _SHORT_FIXTURE, "real-short")

    assert result.status == "success"
    assert result.text
    assert not (set(result.text) & QUALITY_BANNED_CHARACTERS)


@pytest.mark.model
def test_real_whisper_number_decode_flows_through_automatic_rendering(
    real_provider: WhisperQualityRecognitionProvider,
) -> None:
    if not _NUMBER_FIXTURE.is_file():
        pytest.skip(f"recorded M115 number fixture is absent: {_NUMBER_FIXTURE}")
    result = _decode_wav(real_provider, _NUMBER_FIXTURE, "real-number")

    assert result.status == "success"
    rendered = render_case(result.text).result
    assert isinstance(rendered, TextInsertionProposal)
    assert "3.5" in rendered.rendered_text
    assert any(
        decision.source == "automatic"
        and decision.outcome == "converted"
        and decision.rendered == "3.5"
        for decision in rendered.number_decisions
    )


def _decode_wav(
    provider: WhisperQualityRecognitionProvider,
    path: Path,
    utterance_id: str,
) -> QualityAdapterResult:
    with wave.open(str(path), "rb") as wav:
        assert wav.getframerate() == 16000
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        pcm = wav.readframes(wav.getnframes())
    session = provider.start_session(
        utterance_id=utterance_id,
        purpose="whole_utterance",
        profile=RecognizerProfile(),
        origin_sample=0,
    )
    try:
        session.accept_audio(pcm)
        return session.finish()
    finally:
        session.close()


def _config() -> AppConfig:
    loaded = load_config()
    return replace(
        loaded,
        recognition=replace(
            loaded.recognition,
            quality=replace(
                loaded.recognition.quality,
                enabled=True,
            ),
        ),
        models=replace(
            loaded.models,
            quality_model="whisper-base",
            whisper_base_path=str(_MODEL_PATH),
        ),
    )
