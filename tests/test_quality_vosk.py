# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from voice_muffin.core.config import (
    AppConfig,
    AudioConfig,
    DebugConfig,
    EndpointingConfig,
    ModelsConfig,
    load_config,
)
from voice_muffin.recognition.model import RecognizerProfile
from voice_muffin.recognition.quality_vosk import (
    VoskQualityRecognitionProvider,
    create_vosk_quality_provider,
)
from voice_muffin.recognition.vosk import load_vosk_model


def test_vosk_quality_provider_uses_independent_unconstrained_decoder_states() -> None:
    constructor = FakeRecognizerConstructor(
        ({"text": "first quality"}, {"text": "second quality"})
    )
    provider = VoskQualityRecognitionProvider(
        object(),
        model_id="small-model",
        sample_rate=16000,
        recognizer_constructor=constructor,
    )

    first = provider.start_session(
        utterance_id="first",
        purpose="whole_utterance",
        profile=RecognizerProfile(),
        origin_sample=0,
    )
    second = provider.start_session(
        utterance_id="second",
        purpose="whole_utterance",
        profile=RecognizerProfile(),
        origin_sample=0,
    )
    first.accept_audio(b"\x01\x00" * 80)
    second.accept_audio(b"\x02\x00" * 80)

    first_result = first.finish()
    second_result = second.finish()

    assert first.session_id != second.session_id
    assert first_result.status == "success"
    assert first_result.text == "first quality"
    assert second_result.text == "second quality"
    assert provider.created_session_count == 2
    assert all(len(call) == 2 for call in constructor.calls)
    assert constructor.instances[0].accepted == [b"\x01\x00" * 80]
    assert constructor.instances[1].accepted == [b"\x02\x00" * 80]
    assert all(instance.words for instance in constructor.instances)
    assert all(not instance.partial_words for instance in constructor.instances)
    first.close()
    second.close()
    provider.close()


def test_vosk_provider_reuses_one_resident_model_for_q0_then_qpayload() -> None:
    resident_model = object()
    constructor = FakeRecognizerConstructor(
        ({"text": "whole"}, {"text": "payload"})
    )
    provider = VoskQualityRecognitionProvider(
        resident_model,
        model_id="resident-model",
        sample_rate=16000,
        recognizer_constructor=constructor,
    )

    q0 = provider.start_session(
        utterance_id="utt",
        purpose="whole_utterance",
        profile=RecognizerProfile(),
        origin_sample=0,
    )
    q0.accept_audio(b"\0\0" * 80)
    assert q0.finish().text == "whole"
    q0.close()
    qpayload = provider.start_session(
        utterance_id="utt",
        purpose="explicit_payload",
        profile=RecognizerProfile(),
        origin_sample=640,
    )
    qpayload.accept_audio(b"\1\0" * 40)

    assert qpayload.finish().text == "payload"
    assert provider.created_session_count == 2
    assert all(call[0] is resident_model for call in constructor.calls)
    qpayload.close()
    provider.close()


@pytest.mark.parametrize(
    ("raw", "status", "text"),
    [
        ({"text": ""}, "no_text", ""),
        ("not json", "provider_error", ""),
    ],
)
def test_vosk_quality_maps_empty_and_malformed_results(
    raw: object,
    status: str,
    text: str,
) -> None:
    constructor = FakeRecognizerConstructor((raw,), raw=isinstance(raw, str))
    provider = VoskQualityRecognitionProvider(
        object(),
        model_id="model",
        sample_rate=16000,
        recognizer_constructor=constructor,
    )
    session = provider.start_session(
        utterance_id="mapping",
        purpose="whole_utterance",
        profile=RecognizerProfile(),
        origin_sample=0,
    )

    result = session.finish()

    assert result.status == status
    assert result.text == text


def test_vosk_quality_cancel_and_close_are_idempotent() -> None:
    constructor = FakeRecognizerConstructor(({"text": "unused"},))
    provider = VoskQualityRecognitionProvider(
        object(),
        model_id="model",
        sample_rate=16000,
        recognizer_constructor=constructor,
    )
    session = provider.start_session(
        utterance_id="cancel",
        purpose="whole_utterance",
        profile=RecognizerProfile(),
        origin_sample=0,
    )

    session.cancel()
    session.cancel()
    session.close()
    session.close()

    assert constructor.instances[0].reset_count == 1


def test_inherited_vosk_path_reuses_reviewed_immediate_model_without_loading() -> None:
    config = app_config()
    shared = object()
    loader_calls: list[AppConfig] = []

    def loader(value: AppConfig) -> object:
        loader_calls.append(value)
        return object()

    provider = create_vosk_quality_provider(
        config,
        shared_immediate_model=shared,
        model_loader=loader,
    )

    assert provider.shares_immediate_model
    assert provider.info.model_id == config.models.vosk_small_path
    assert loader_calls == []


def test_explicit_quality_path_loads_exactly_one_resident_model() -> None:
    quality_path = "models/quality/large"
    config = replace(
        app_config(),
        models=replace(app_config().models, vosk_big_path=quality_path),
    )
    loaded_model = object()
    loader_calls: list[AppConfig] = []

    def loader(value: AppConfig) -> object:
        loader_calls.append(value)
        return loaded_model

    provider = create_vosk_quality_provider(
        config,
        shared_immediate_model=object(),
        model_loader=loader,
        recognizer_constructor=FakeRecognizerConstructor(
            ({"text": "unused"}, {"text": "unused"})
        ),
    )

    assert not provider.shares_immediate_model
    assert provider.info.model_id == quality_path
    assert len(loader_calls) == 1
    assert loader_calls[0].models.vosk_small_path == quality_path
    first = provider.start_session(
        utterance_id="one",
        purpose="whole_utterance",
        profile=RecognizerProfile(),
        origin_sample=0,
    )
    first.cancel()
    second = provider.start_session(
        utterance_id="two",
        purpose="whole_utterance",
        profile=RecognizerProfile(),
        origin_sample=0,
    )
    second.cancel()
    assert len(loader_calls) == 1


def test_quality_provider_validates_profile_and_never_accepts_command_grammar() -> None:
    provider = VoskQualityRecognitionProvider(
        object(),
        model_id="model",
        sample_rate=16000,
        recognizer_constructor=FakeRecognizerConstructor(({"text": "unused"},)),
    )

    with pytest.raises(ValueError, match="unconstrained"):
        provider.start_session(
            utterance_id="bias",
            purpose="whole_utterance",
            profile=RecognizerProfile(source="command_bias"),
            origin_sample=0,
        )
    with pytest.raises(ValueError, match="profile differs"):
        provider.start_session(
            utterance_id="rate",
            purpose="whole_utterance",
            profile=RecognizerProfile(sample_rate=8000),
            origin_sample=0,
        )


@pytest.mark.model
def test_installed_immediate_model_supports_three_independent_decoder_states() -> None:
    config = load_config()
    if not Path(config.models.vosk_small_path).is_dir():
        pytest.skip("configured Vosk model is not installed")
    model = load_vosk_model(config)
    shared_config = replace(
        config,
        models=replace(
            config.models,
            quality_model="vosk-big",
            vosk_big_path=config.models.vosk_small_path,
        ),
    )
    provider = create_vosk_quality_provider(
        shared_config,
        shared_immediate_model=model,
    )
    sessions = tuple(
        provider.start_session(
            utterance_id=f"triple-{index}",
            purpose="whole_utterance",
            profile=RecognizerProfile(),
            origin_sample=0,
        )
        for index in range(3)
    )
    pcm = b"\0\0" * 1600
    for session in sessions:
        session.accept_audio(pcm)

    results = tuple(session.finish() for session in sessions)

    assert provider.shares_immediate_model
    assert provider.created_session_count == 3
    assert all(result.status in {"success", "no_text"} for result in results)
    provider.close()


def app_config() -> AppConfig:
    return AppConfig(
        audio=AudioConfig(),
        endpointing=EndpointingConfig(),
        debug=DebugConfig(),
        models=ModelsConfig(
            quality_model="vosk-big",
            vosk_big_path="models/vosk/vosk-model-small-en-us-0.15",
        ),
    )


class FakeRecognizerConstructor:
    def __init__(self, results: tuple[object, ...], *, raw: bool = False) -> None:
        self.results = iter(results)
        self.raw = raw
        self.calls: list[tuple[Any, ...]] = []
        self.instances: list[FakeKaldiRecognizer] = []

    def __call__(self, *args: Any) -> FakeKaldiRecognizer:
        self.calls.append(args)
        result = next(self.results)
        encoded = result if self.raw else json.dumps(result)
        instance = FakeKaldiRecognizer(encoded)
        self.instances.append(instance)
        return instance


class FakeKaldiRecognizer:
    def __init__(self, result: object) -> None:
        self.result = result
        self.accepted: list[bytes] = []
        self.words = False
        self.partial_words = True
        self.reset_count = 0

    def SetWords(self, value: bool) -> None:
        self.words = value

    def SetPartialWords(self, value: bool) -> None:
        self.partial_words = value

    def SetMaxAlternatives(self, value: int) -> None:
        del value

    def AcceptWaveform(self, pcm: bytes) -> bool:
        self.accepted.append(pcm)
        return True

    def FinalResult(self) -> object:
        return self.result

    def Reset(self) -> None:
        self.reset_count += 1
