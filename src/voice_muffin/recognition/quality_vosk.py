# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from voice_muffin.core.config import AppConfig
from voice_muffin.recognition.model import RecognizerProfile
from voice_muffin.recognition.quality import (
    QualityAdapterResult,
    QualityProviderInfo,
    QualityPurpose,
)
from voice_muffin.recognition.vosk import VoskStreamingAdapter, load_vosk_model


class VoskQualityRecognitionSession:
    """One disposable unconstrained KaldiRecognizer state."""

    def __init__(
        self,
        session_id: str,
        adapter: VoskStreamingAdapter,
        profile: RecognizerProfile,
    ) -> None:
        self._session_id = session_id
        self._adapter = adapter
        self._lock = threading.Lock()
        self._active = True
        self._closed = False
        adapter.start_utterance(profile)

    @property
    def session_id(self) -> str:
        return self._session_id

    def accept_audio(self, pcm: bytes) -> None:
        with self._lock:
            if not self._active or self._closed:
                raise RuntimeError("Vosk quality session is not active")
            self._adapter.accept_audio(pcm)

    def finish(self) -> QualityAdapterResult:
        with self._lock:
            if not self._active or self._closed:
                raise RuntimeError("Vosk quality session is not active")
            try:
                result = self._adapter.finish_utterance()
            finally:
                self._active = False
        if result.status == "success" and result.text:
            return QualityAdapterResult("success", result.text, result.detail)
        if result.status in {"no_speech", "no_text"}:
            return QualityAdapterResult("no_text", detail=result.detail)
        return QualityAdapterResult(
            "provider_error",
            detail=result.detail or "Vosk quality recognition failed",
        )

    def cancel(self) -> None:
        with self._lock:
            if not self._active or self._closed:
                return
            try:
                self._adapter.abort_utterance()
            finally:
                self._active = False

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            try:
                if self._active:
                    self._adapter.abort_utterance()
                    self._active = False
                self._adapter.close()
            finally:
                self._closed = True


class VoskQualityRecognitionProvider:
    """One resident Vosk model producing independent unconstrained sessions."""

    def __init__(
        self,
        model: object,
        *,
        model_id: str,
        sample_rate: int,
        channels: int = 1,
        sample_width_bytes: int = 2,
        shares_immediate_model: bool = False,
        recognizer_constructor: Callable[..., Any] | None = None,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("quality Vosk sample_rate must be positive")
        self._model: object | None = model
        self._sample_rate = sample_rate
        self._channels = channels
        self._sample_width_bytes = sample_width_bytes
        self._recognizer_constructor = recognizer_constructor
        self._info = QualityProviderInfo(
            provider_id="vosk",
            model_id=model_id,
            transport="local",
            supports_streaming=True,
            supports_cancel=True,
            supports_replay=True,
            # Kaldi lexicons hold lowercase word forms only.
            emits_cased_text=False,
            device="cpu",
        )
        self.shares_immediate_model = shares_immediate_model
        self._lock = threading.Lock()
        self._closed = False
        self._next_session = 1
        self._created_session_count = 0

    @property
    def info(self) -> QualityProviderInfo:
        return self._info

    @property
    def created_session_count(self) -> int:
        with self._lock:
            return self._created_session_count

    def start_session(
        self,
        *,
        utterance_id: str,
        purpose: QualityPurpose,
        profile: RecognizerProfile,
        origin_sample: int,
    ) -> VoskQualityRecognitionSession:
        if not utterance_id:
            raise ValueError("quality Vosk utterance_id must not be empty")
        if purpose not in {"whole_utterance", "explicit_payload"}:
            raise ValueError(f"unsupported quality purpose: {purpose!r}")
        if not isinstance(origin_sample, int) or isinstance(origin_sample, bool):
            raise TypeError("quality Vosk origin_sample must be an integer")
        if origin_sample < 0:
            raise ValueError("quality Vosk origin_sample must be non-negative")
        if (
            profile.sample_rate != self._sample_rate
            or profile.channels != self._channels
            or profile.sample_width_bytes != self._sample_width_bytes
        ):
            raise ValueError("quality Vosk profile differs from resident configuration")
        if profile.source != "general":
            raise ValueError("quality Vosk sessions must remain unconstrained")

        with self._lock:
            if self._closed:
                raise RuntimeError("quality Vosk provider is closed")
            model = self._model
            if model is None:
                raise RuntimeError("quality Vosk provider model was released")
            sequence = self._next_session
            self._next_session += 1
        session_id = f"{utterance_id}:{purpose}:q{sequence}"
        adapter = VoskStreamingAdapter(
            model,
            self._sample_rate,
            expected_channels=self._channels,
            expected_sample_width_bytes=self._sample_width_bytes,
            recognizer_constructor=self._recognizer_constructor,
        )
        session = VoskQualityRecognitionSession(session_id, adapter, profile)
        with self._lock:
            self._created_session_count += 1
        return session

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._model = None


def create_vosk_quality_provider(
    config: AppConfig,
    *,
    shared_immediate_model: object | None = None,
    model_loader: Callable[[AppConfig], object] = load_vosk_model,
    recognizer_constructor: Callable[..., Any] | None = None,
    immediate_path: Path | None = None,
    quality_path: Path | None = None,
) -> VoskQualityRecognitionProvider:
    """Build one resident provider; never download or silently replace a model.

    `immediate_path` and `quality_path` are the trees lookup selected; the
    immediate model is shared only when both resolved to the same tree.
    """

    selected = config.models.selected_definition
    if selected.provider_id != "vosk":
        raise ValueError(f"unsupported quality provider: {selected.provider_id!r}")
    configured_path = config.models.selected_path
    if immediate_path is not None and quality_path is not None:
        inherited_path = _same_path(str(quality_path), str(immediate_path))
    else:
        inherited_path = _same_path(configured_path, config.models.vosk_small_path)
    shares_model = inherited_path and shared_immediate_model is not None
    if shares_model:
        model = shared_immediate_model
    else:
        quality_config = replace(
            config,
            models=replace(config.models, vosk_small_path=configured_path),
        )
        if model_loader is load_vosk_model and quality_path is not None:
            model = load_vosk_model(quality_config, model_path=quality_path)
        else:
            model = model_loader(quality_config)
    return VoskQualityRecognitionProvider(
        model,
        model_id=configured_path,
        sample_rate=config.audio.sample_rate,
        channels=config.audio.channels,
        sample_width_bytes=config.audio.sample_width_bytes,
        shares_immediate_model=shares_model,
        recognizer_constructor=recognizer_constructor,
    )


def _same_path(left: str, right: str) -> bool:
    try:
        return Path(left).resolve(strict=False) == Path(right).resolve(strict=False)
    except OSError:
        return Path(left) == Path(right)


__all__ = [
    "VoskQualityRecognitionProvider",
    "VoskQualityRecognitionSession",
    "create_vosk_quality_provider",
]
