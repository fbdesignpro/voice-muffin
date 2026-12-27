# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import importlib
import threading
from collections.abc import Collection
from pathlib import Path
from typing import Any

from muffin_whisper.engine import (
    WHISPER_QUALITY_INITIAL_PROMPT,
    local_model,
)
from muffin_whisper.engine import suppression as _quality_suppress_token_ids
from muffin_whisper.engine import transcribe_text as _transcribe_text
from muffin_whisper.engine import waveform as _pcm_s16le_to_float32
from voice_muffin.core.config import AppConfig
from voice_muffin.recognition.case_normalization import analyze_positional_case
from voice_muffin.recognition.casing import CasingLexicon
from voice_muffin.recognition.cuda_runtime import cuda_setup_hint, prepare_cuda_runtime
from voice_muffin.recognition.model import (
    RecognitionTextRemoval,
    RecognitionTextTrace,
    RecognitionTextTransform,
    RecognizerProfile,
    canonicalize_recognition_text,
)
from voice_muffin.recognition.quality import (
    QualityAdapterResult,
    QualityProviderInfo,
    QualityPurpose,
)
from voice_muffin.recognition.whisper_tokens import (
    QUALITY_BANNED_CHARACTERS,
    guard_banned_characters,
    load_faster_whisper,
    preflight_whisper_model,
    production_decode_options,
)


class WhisperQualityRecognitionSession:
    """Buffer one utterance and decode it only when finish is requested."""

    def __init__(
        self,
        session_id: str,
        model: object,
        decode_options: dict[str, Any],
        casing_lexicon: CasingLexicon,
    ) -> None:
        self._session_id = session_id
        self._model = model
        self._decode_options = dict(decode_options)
        self._casing_lexicon = casing_lexicon
        self._buffer = bytearray()
        self._lock = threading.Lock()
        self._active = True
        self._closed = False

    @property
    def session_id(self) -> str:
        return self._session_id

    def accept_audio(self, pcm: bytes) -> None:
        if not isinstance(pcm, bytes):
            raise TypeError("Whisper quality audio must be bytes")
        with self._lock:
            if not self._active or self._closed:
                raise RuntimeError("Whisper quality session is not active")
            self._buffer.extend(pcm)

    def finish(self) -> QualityAdapterResult:
        with self._lock:
            if not self._active or self._closed:
                raise RuntimeError("Whisper quality session is not active")
            pcm = bytes(self._buffer)
            self._buffer.clear()
            # CTranslate2 cannot cancel an in-flight decode. Marking the session
            # terminal before inference keeps later cancel/close calls idempotent.
            self._active = False
        try:
            decode = getattr(self._model, "decode_pcm", None)
            if decode is not None:
                # The peer returns exact segment text. Both paths map it here, once.
                return _map_transcript(decode(pcm), self._casing_lexicon)
            waveform = _pcm_s16le_to_float32(pcm)
            raw_text = _transcribe_text(
                self._model,
                waveform,
                self._decode_options,
            )
            return _map_transcript(raw_text, self._casing_lexicon)
        except Exception as exc:
            return QualityAdapterResult(
                "provider_error",
                detail=f"Whisper quality decode failed: {_exception_detail(exc)}",
            )

    def cancel(self) -> None:
        with self._lock:
            if self._closed or not self._active:
                return
            self._buffer.clear()
            self._active = False

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._buffer.clear()
            self._active = False
            self._closed = True


class WhisperQualityRecognitionProvider:
    """Disposable session factory over one environment-owned Whisper model."""

    def __init__(
        self,
        model: object,
        *,
        model_id: str,
        sample_rate: int,
        channels: int,
        sample_width_bytes: int,
        beam_size: int,
        initial_prompt: str,
        casing_lexicon: CasingLexicon,
        suppress_token_ids: Collection[int] | None = None,
        device: str | None = None,
        compute_type: str | None = None,
    ) -> None:
        if sample_rate != 16000 or channels != 1 or sample_width_bytes != 2:
            raise ValueError(
                "quality Whisper requires 16000 Hz mono pcm_s16le audio"
            )
        if not isinstance(casing_lexicon, CasingLexicon):
            raise TypeError("quality Whisper requires a casing lexicon")
        selected_suppression = (
            _quality_suppress_token_ids(model)
            if suppress_token_ids is None
            else tuple(suppress_token_ids)
        )
        self._model = model
        self._sample_rate = sample_rate
        self._channels = channels
        self._sample_width_bytes = sample_width_bytes
        self._casing_lexicon = casing_lexicon
        self._decode_options = production_decode_options(
            beam_size=beam_size,
            suppress_token_ids=selected_suppression,
            initial_prompt=initial_prompt,
        )
        self._info = QualityProviderInfo(
            provider_id="whisper",
            model_id=model_id,
            transport="local",
            supports_streaming=True,
            supports_cancel=True,
            supports_replay=True,
            emits_cased_text=True,
            device=device,
            compute_type=compute_type,
        )
        self._lock = threading.Lock()
        self._closed = False
        self._next_session = 1

    @property
    def info(self) -> QualityProviderInfo:
        return self._info

    def start_session(
        self,
        *,
        utterance_id: str,
        purpose: QualityPurpose,
        profile: RecognizerProfile,
        origin_sample: int,
    ) -> WhisperQualityRecognitionSession:
        if not utterance_id:
            raise ValueError("quality Whisper utterance_id must not be empty")
        if purpose not in {"whole_utterance", "explicit_payload"}:
            raise ValueError(f"unsupported quality purpose: {purpose!r}")
        if not isinstance(origin_sample, int) or isinstance(origin_sample, bool):
            raise TypeError("quality Whisper origin_sample must be an integer")
        if origin_sample < 0:
            raise ValueError("quality Whisper origin_sample must be non-negative")
        if (
            profile.sample_rate != self._sample_rate
            or profile.channels != self._channels
            or profile.sample_width_bytes != self._sample_width_bytes
        ):
            raise ValueError(
                "quality Whisper profile differs from resident configuration"
            )
        if profile.source != "general":
            raise ValueError("quality Whisper sessions must remain unconstrained")

        with self._lock:
            if self._closed:
                raise RuntimeError("quality Whisper provider is closed")
            sequence = self._next_session
            self._next_session += 1
        return WhisperQualityRecognitionSession(
            f"{utterance_id}:{purpose}:q{sequence}",
            self._model,
            self._decode_options,
            self._casing_lexicon,
        )

    def close(self) -> None:
        with self._lock:
            # The model belongs to RuntimeEnvironment and must survive this
            # per-session provider wrapper closing.
            self._closed = True


def load_whisper_quality_model(config: AppConfig, *, model_path: Path | None = None) -> object:
    """Construct and warm the one environment-owned local Whisper model.

    `model_path` is the tree the runtime's lookup selected; without it the
    configured path is used from the working directory. Only that local
    directory reaches the constructor, offline.
    """

    if config.models.selected_definition.provider_id != "whisper":
        raise ValueError("Whisper quality model loading requires provider=whisper")
    model_path = preflight_whisper_model(
        config.models.selected_path if model_path is None else model_path
    )
    use_cuda = config.whisper.device == "cuda"
    if use_cuda:
        # CTranslate2 resolves cuBLAS/cuDNN by name at the first GPU decode, so
        # the pip-installed NVIDIA folders must be on PATH before warm-up.
        prepare_cuda_runtime()
    faster_whisper = load_faster_whisper()
    try:
        model = local_model(faster_whisper, model_path, config.whisper.device,
                            config.whisper.compute_type, config.whisper.cpu_threads_quality)
        options = production_decode_options(
            beam_size=config.whisper.beam_size,
            suppress_token_ids=_quality_suppress_token_ids(model),
            initial_prompt=_selected_initial_prompt(config),
        )
        silence = _silence_waveform(config.audio.sample_rate)
        segments, _info = model.transcribe(silence, **options)
        # faster-whisper inference is lazy; complete exhaustion is the warm-up.
        for _segment in segments:
            pass
    except (RuntimeError, ValueError) as exc:
        if not use_cuda:
            raise
        # Missing DLLs surface here as a bare CTranslate2 RuntimeError; keep the
        # original text and add the remediation so the log is self-explanatory.
        raise RuntimeError(f"Whisper CUDA load failed ({exc}). {cuda_setup_hint()}") from exc
    return model


def create_whisper_quality_provider(
    config: AppConfig,
    model: object,
) -> WhisperQualityRecognitionProvider:
    """Wrap the retained model without taking ownership of its lifetime."""

    provider_id = config.models.selected_definition.provider_id
    if provider_id != "whisper":
        raise ValueError(f"unsupported quality provider: {provider_id!r}")
    return WhisperQualityRecognitionProvider(
        model,
        model_id=Path(config.models.selected_path).name,
        sample_rate=config.audio.sample_rate,
        channels=config.audio.channels,
        sample_width_bytes=config.audio.sample_width_bytes,
        beam_size=config.whisper.beam_size,
        initial_prompt=_selected_initial_prompt(config),
        casing_lexicon=config.casing_lexicon,
        # The same settings load_whisper_quality_model passed to the model.
        device=config.whisper.device,
        compute_type=config.whisper.compute_type,
    )


def _selected_initial_prompt(config: AppConfig) -> str:
    return config.whisper.quality_initial_prompt or WHISPER_QUALITY_INITIAL_PROMPT


def _map_transcript(
    raw_text: str,
    casing_lexicon: CasingLexicon,
) -> QualityAdapterResult:
    """Apply ordered provider transforms and retain a valid exact trace."""

    canonical_before_guard = canonicalize_recognition_text(raw_text)
    if not canonical_before_guard:
        return QualityAdapterResult(
            "no_text",
            detail="Whisper quality decode returned no text",
            raw_text=raw_text,
        )

    guarded = guard_banned_characters(
        canonical_before_guard,
        QUALITY_BANNED_CHARACTERS,
    )
    guarded_text = canonicalize_recognition_text(guarded.text)
    removals = tuple(
        RecognitionTextRemoval(index, character)
        for index, character in enumerate(canonical_before_guard)
        if character in QUALITY_BANNED_CHARACTERS
    )
    if not guarded_text:
        removal_detail = tuple(
            (removal.character_index, removal.character) for removal in removals
        )
        return QualityAdapterResult(
            "no_text",
            detail=(
                "Whisper quality decode contained only banned characters; "
                f"raw_text={raw_text!r}; removed={removal_detail!r}"
            ),
        )

    transforms: list[RecognitionTextTransform] = []
    if removals:
        transforms.append(
            RecognitionTextTransform(
                "punctuation_guard",
                canonical_before_guard,
                guarded_text,
                removed_characters=removals,
            )
        )
    published_text, repairs, positional_case_candidate = analyze_positional_case(
        guarded_text,
        casing_lexicon,
    )
    if not transforms and not repairs and positional_case_candidate is None:
        return QualityAdapterResult(
            "success",
            published_text,
            raw_text=raw_text,
        )
    trace = RecognitionTextTrace(
        raw_text=raw_text,
        canonical_text=guarded_text,
        published_text=published_text,
        casing_repairs=repairs,
        transforms=tuple(transforms),
        positional_case_candidate=positional_case_candidate,
    )
    return QualityAdapterResult(
        "success",
        published_text,
        raw_text=raw_text,
        text_trace=trace,
    )


def _silence_waveform(sample_rate: int) -> object:
    numpy = importlib.import_module("numpy")
    return numpy.zeros(sample_rate, dtype=numpy.float32)


def _exception_detail(exc: BaseException) -> str:
    detail = str(exc).strip()
    return f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__


__all__ = [
    "WHISPER_QUALITY_INITIAL_PROMPT",
    "WhisperQualityRecognitionProvider",
    "WhisperQualityRecognitionSession",
    "create_whisper_quality_provider",
    "load_whisper_quality_model",
]
