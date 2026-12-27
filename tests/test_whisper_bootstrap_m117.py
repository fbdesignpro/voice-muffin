# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest

from tests.model_fakes import assume_models_present, serve_config
from voice_muffin.core.config import AppConfig, load_config
from voice_muffin.core.events import AudioChunk, AudioFormat, SpeechEnd, SpeechFrame, SpeechStart
from voice_muffin.recognition import quality_whisper
from voice_muffin.recognition.quality_manager import QualityRecognitionManager
from voice_muffin.runtime import bootstrap
from voice_muffin.runtime.bootstrap import (
    EnvironmentOptions,
    SessionOptions,
    build_session,
    load_runtime_environment,
)

_FORMAT = AudioFormat(16000, 1, 2)


def test_whisper_model_loads_and_warms_once_then_survives_provider_close(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model_path = _complete_model_directory(tmp_path / "base.en")
    config = _whisper_config(model_path)
    module = _FakeWhisperModule()
    _install_environment(monkeypatch, config)
    monkeypatch.setattr(quality_whisper, "load_faster_whisper", lambda: module)
    monkeypatch.setattr(
        quality_whisper,
        "_silence_waveform",
        lambda sample_rate: ("silence", sample_rate),
    )
    monkeypatch.setattr(
        quality_whisper,
        "_pcm_s16le_to_float32",
        lambda pcm: tuple(pcm),
    )

    environment = load_runtime_environment(EnvironmentOptions())

    assert len(module.models) == 1
    model = module.models[0]
    assert environment.quality_model is model
    assert model.transcribe_calls == 1
    assert model.generators_exhausted == 1
    assert model.last_options["suppress_tokens"] == [-1, 1, 2]
    assert model.last_options["condition_on_previous_text"] is False
    assert model.last_options["without_timestamps"] is True
    assert "hotwords" not in model.last_options
    first = build_session(environment, SessionOptions(transcribe_only=True))
    second = build_session(environment, SessionOptions(transcribe_only=True))
    assert len(module.models) == 1
    assert model.transcribe_calls == 1
    assert model.generators_exhausted == 1

    first_outcome = _decode(first.quality_manager, "first")
    assert first_outcome == "Hello there"
    assert first.quality_manager.stop(time.monotonic() + 1)

    second_outcome = _decode(second.quality_manager, "second")
    assert second_outcome == "Hello there"
    assert second.quality_manager.stop(time.monotonic() + 1)
    assert model.transcribe_calls == 3
    assert model.generators_exhausted == 3
    assert len(module.models) == 1


@pytest.mark.parametrize(
    ("failure", "expected"),
    (
        (
            RuntimeError(
                "faster-whisper is not installed; install the 'whisper' extra"
            ),
            "whisper' extra",
        ),
        (
            FileNotFoundError(
                "model is incomplete; run voice_muffin.devtools.fetch_whisper_model"
            ),
            "fetch_whisper_model",
        ),
        (RuntimeError("warm-up exploded"), "warm-up exploded"),
    ),
)
def test_expected_whisper_load_failures_degrade_without_killing_bootstrap(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure: Exception,
    expected: str,
) -> None:
    config = _whisper_config(tmp_path / "base.en")
    _install_environment(monkeypatch, config)

    def fail_load(selected: AppConfig, **_options: object) -> object:
        del selected
        raise failure

    monkeypatch.setattr(bootstrap, "load_whisper_quality_model", fail_load)

    environment = load_runtime_environment(EnvironmentOptions())
    bundle = build_session(environment, SessionOptions(transcribe_only=True))

    assert environment.quality_model is None
    assert environment.quality_unavailable_detail is not None
    assert expected in environment.quality_unavailable_detail
    assert "whisper" in environment.quality_unavailable_detail.casefold()
    assert "fetch_whisper_model" in environment.quality_unavailable_detail
    assert bundle.session is not None
    assert bundle.quality_manager.diagnostics().provider_id is None
    assert bundle.quality_manager.stop(time.monotonic() + 1)


def test_vosk_quality_configuration_never_imports_faster_whisper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = load_config()
    config = replace(
        loaded,
        models=replace(
            loaded.models,
            quality_model="vosk-big",
            vosk_big_path=loaded.models.vosk_small_path,
        ),
        recognition=replace(
            loaded.recognition,
            quality=replace(
                loaded.recognition.quality,
                enabled=True,
            ),
        ),
    )
    _install_environment(monkeypatch, config)

    def forbidden_import() -> object:
        raise AssertionError("faster-whisper import must remain lazy")

    monkeypatch.setattr(quality_whisper, "load_faster_whisper", forbidden_import)

    environment = load_runtime_environment(EnvironmentOptions())

    assert environment.quality_unavailable_detail is None
    assert environment.quality_model is not None


def _decode(manager: QualityRecognitionManager, utterance_id: str) -> str | None:
    manager.start()
    started = time.monotonic()
    pcm = b"\x01\x00" * 80
    manager.begin_utterance(SpeechStart(utterance_id, started, 0))
    assert manager.accept_frame(
        SpeechFrame(
            utterance_id,
            AudioChunk(pcm, _FORMAT, started, 0),
            True,
        )
    )
    ended = time.monotonic()
    manager.finalize_utterance(
        SpeechEnd(
            utterance_id,
            started,
            ended,
            pcm,
            _FORMAT,
            "end_silence",
        )
    )
    outcome = manager.select_plain_payload(utterance_id, "general fallback")
    assert outcome is not None
    assert outcome.status == "success"
    assert outcome.provider_id == "whisper"
    return outcome.text


def _install_environment(
    monkeypatch: pytest.MonkeyPatch,
    config: AppConfig,
) -> None:
    serve_config(monkeypatch, config)
    assume_models_present(monkeypatch)


def _whisper_config(model_path: Path) -> AppConfig:
    loaded = load_config()
    return replace(
        loaded,
        recognition=replace(
            loaded.recognition,
            bias_vocabulary="off",
            quality=replace(
                loaded.recognition.quality,
                enabled=True,
            ),
        ),
        models=replace(
            loaded.models,
            quality_model="whisper-base",
            whisper_base_path=str(model_path),
        ),
    )


def _complete_model_directory(path: Path) -> Path:
    path.mkdir()
    for name in ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt"):
        (path / name).write_bytes(b"test")
    return path


class _FakeTokenizer:
    _text_by_id: ClassVar[dict[int, str]] = {
        0: "hello",
        1: ",",
        2: "!",
        10: "<|endoftext|>",
    }

    def get_vocab(self) -> dict[str, int]:
        return {text: token_id for token_id, text in self._text_by_id.items()}

    def token_to_id(self, token: str) -> int | None:
        return 10 if token == "<|endoftext|>" else None

    def decode(
        self,
        token_ids: list[int],
        skip_special_tokens: bool = False,
    ) -> str:
        del skip_special_tokens
        return "".join(self._text_by_id[token_id] for token_id in token_ids)


class _FakeResidentModel:
    def __init__(self) -> None:
        self.hf_tokenizer = _FakeTokenizer()
        self.transcribe_calls = 0
        self.generators_exhausted = 0
        self.last_options: dict[str, Any] = {}

    def transcribe(
        self,
        waveform: object,
        **options: Any,
    ) -> tuple[Iterator[SimpleNamespace], object]:
        del waveform
        self.last_options = options
        self.transcribe_calls += 1
        text = "" if self.transcribe_calls == 1 else "Hello there"

        def segments() -> Iterator[SimpleNamespace]:
            if text:
                yield SimpleNamespace(text=text)
            self.generators_exhausted += 1

        return segments(), object()


class _FakeWhisperModule:
    def __init__(self) -> None:
        self.models: list[_FakeResidentModel] = []

    def WhisperModel(self, model_path: str, **options: object) -> _FakeResidentModel:
        del model_path, options
        model = _FakeResidentModel()
        self.models.append(model)
        return model
