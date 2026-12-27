# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from voice_muffin.audio.spans import SampleSpan
from voice_muffin.core.config import AppConfig
from voice_muffin.recognition.model import (
    AdapterFinalResult,
    AdapterTiming,
    RecognitionOption,
    RecognizerProfile,
    RecognizerSourceCapabilities,
    TimedWord,
    TimingUnavailableReason,
)
from voice_muffin.recognition.window_vocabulary import PreparedBiasVocabulary


class VoskModelLexicon:
    def __init__(self, model: Any) -> None:
        self._model = model

    def contains(self, word: str) -> bool:
        find_word = getattr(self._model, "vosk_model_find_word", None)
        if not callable(find_word):
            raise RuntimeError(  # noqa: TRY004 -- reports a missing provider capability
                "loaded Vosk model does not expose lexicon lookup"
            )
        return int(find_word(word)) >= 0


def missing_model_words(model: Any, words: tuple[str, ...]) -> tuple[str, ...] | None:
    """The words the loaded model cannot recognize; None when it cannot be asked.

    A read-only lookup in the model's own word list: recognizers share the
    model, so it may run beside them on another thread.
    """

    lexicon = VoskModelLexicon(model)
    try:
        return tuple(word for word in dict.fromkeys(words) if not lexicon.contains(word))
    except RuntimeError:
        return None


class VoskStreamingAdapter:
    """One-source Vosk adapter whose mutable recognizer stays on its owner worker."""

    def __init__(
        self,
        model: Any,
        expected_sample_rate: int,
        *,
        expected_channels: int = 1,
        expected_sample_width_bytes: int = 2,
        grammar: Sequence[str] | None = None,
        max_alternatives: int = 5,
        recognizer_constructor: Callable[..., Any] | None = None,
    ) -> None:
        if expected_sample_rate <= 0:
            raise ValueError("expected_sample_rate must be positive")
        if expected_channels != 1 or expected_sample_width_bytes != 2:
            raise ValueError("Vosk streaming requires mono 16-bit PCM")
        if max_alternatives < 0:
            raise ValueError("max_alternatives must be non-negative")
        self._model = model
        self._expected_sample_rate = expected_sample_rate
        self._expected_channels = expected_channels
        self._expected_sample_width_bytes = expected_sample_width_bytes
        self._grammar = None if grammar is None else tuple(grammar)
        self._max_alternatives = max_alternatives
        self._recognizer_constructor = recognizer_constructor
        self._recognizer: Any | None = None
        self._active_profile: RecognizerProfile | None = None
        self._accepted_audio_bytes = 0
        self._model_lexicon = VoskModelLexicon(model)

    @property
    def capabilities(self) -> RecognizerSourceCapabilities:
        return RecognizerSourceCapabilities(
            unconstrained_decoding=True,
            fixed_command_bias=True,
            dynamic_context_bias=True,
            model_lexicon=True,
            # Kaldi lexicons hold lowercase word forms only, so this adapter
            # can never restore word-intrinsic capitalization on its own.
            emits_cased_text=False,
        )

    @property
    def model_lexicon(self) -> VoskModelLexicon:
        return self._model_lexicon

    def apply_bias_vocabulary(self, vocabulary: PreparedBiasVocabulary) -> None:
        self.apply_grammar(vocabulary.grammar_words)

    def apply_grammar(self, grammar: tuple[str, ...]) -> None:
        if self._recognizer is not None:
            raise RuntimeError("cannot replace Vosk grammar during an active utterance")
        self._grammar = grammar

    def start_utterance(self, profile: RecognizerProfile) -> None:
        if self._recognizer is not None:
            raise RuntimeError("a Vosk utterance is already active")
        if profile.sample_rate != self._expected_sample_rate:
            raise ValueError(
                "recognizer profile sample rate does not match the loaded Vosk model "
                f"configuration ({profile.sample_rate} != {self._expected_sample_rate})"
            )
        if (
            profile.channels != self._expected_channels
            or profile.sample_width_bytes != self._expected_sample_width_bytes
        ):
            raise ValueError("recognizer profile format changed after Vosk startup")
        if self._grammar is not None and profile.source not in {
            "command_bias",
            "show_number",
            "grid_label",
            "correction_number",
        }:
            raise ValueError(
                "a Vosk grammar profile must use command_bias, show_number, grid_label, "
                "or correction_number"
            )

        constructor = self._recognizer_constructor or _load_recognizer_constructor()
        if self._grammar is None:
            recognizer = constructor(self._model, profile.sample_rate)
        else:
            recognizer = constructor(
                self._model,
                profile.sample_rate,
                json.dumps(list(self._grammar)),
            )
        recognizer.SetWords(True)
        recognizer.SetPartialWords(False)
        if self._max_alternatives:
            set_max_alternatives = getattr(recognizer, "SetMaxAlternatives", None)
            if callable(set_max_alternatives):
                set_max_alternatives(self._max_alternatives + 1)
        self._recognizer = recognizer
        self._active_profile = profile
        self._accepted_audio_bytes = 0

    def accept_audio(self, pcm: bytes) -> None:
        if not isinstance(pcm, bytes):
            raise TypeError("Vosk adapter audio must be immutable bytes")
        self._require_active().AcceptWaveform(pcm)
        self._accepted_audio_bytes += len(pcm)

    def finish_utterance(self) -> AdapterFinalResult:
        recognizer = self._require_active()
        profile = self._active_profile
        if profile is None:
            raise RuntimeError("Vosk utterance profile is unavailable")
        frame_bytes = profile.channels * profile.sample_width_bytes
        sample_count = (
            None
            if self._accepted_audio_bytes % frame_bytes
            else self._accepted_audio_bytes // frame_bytes
        )
        try:
            raw = recognizer.FinalResult()
        finally:
            # A fresh KaldiRecognizer is constructed at every start boundary.
            # Clearing this reference makes a late result incapable of being reused.
            self._recognizer = None
            self._active_profile = None
            self._accepted_audio_bytes = 0
        return _decode_final_result(
            raw,
            max_alternatives=self._max_alternatives,
            sample_rate=profile.sample_rate,
            sample_count=sample_count,
        )

    def abort_utterance(self) -> None:
        recognizer = self._recognizer
        if recognizer is None:
            return
        try:
            recognizer.Reset()
        finally:
            self._recognizer = None
            self._active_profile = None
            self._accepted_audio_bytes = 0

    def close(self) -> None:
        self.abort_utterance()

    def _require_active(self) -> Any:
        if self._recognizer is None:
            raise RuntimeError("no Vosk utterance is active")
        return self._recognizer


def load_vosk_model(
    config: AppConfig, *, quiet: bool = True, model_path: Path | None = None
) -> Any:
    """Load one Vosk tree without importing a developer CLI into runtime code.

    `model_path` is the tree the runtime's lookup selected. Without it, the
    configured immediate path is looked up from the working directory, as
    developer tools always have.
    """

    if model_path is None:
        from voice_muffin.core.model_paths import resolve_model

        model_path = resolve_model(config.models.vosk_small_path, "vosk").require()
    else:
        # The same whole-tree check as lookup, so availability and load agree.
        from voice_muffin.core.model_paths import model_missing_components

        missing = model_missing_components("vosk", model_path)
        if missing:
            raise FileNotFoundError(
                f"Vosk model at {model_path} is incomplete; missing {', '.join(missing)}"
            )
    try:
        from vosk import Model, SetLogLevel
    except ImportError as exc:
        raise RuntimeError(f"Vosk package import failed: {exc}") from exc

    SetLogLevel(-1 if quiet else 0)
    return _construct_interrupt_safe_model(Model, model_path)


def _construct_interrupt_safe_model(model_type: type[Any], model_path: Path) -> Any:
    base_destructor = getattr(model_type, "__del__", None)

    def _delete_initialized_model(instance: Any) -> None:
        # Vosk 0.3.45 leaves _handle unset when Ctrl+C interrupts native model
        # loading, but its destructor assumes the attribute always exists.
        if hasattr(instance, "_handle") and callable(base_destructor):
            base_destructor(instance)

    interrupt_safe_model_type = type(
        "_InterruptSafeVoskModel",
        (model_type,),
        {"__del__": _delete_initialized_model},
    )
    return interrupt_safe_model_type(str(model_path))


def normalize_transcript(text: str) -> str:
    return " ".join(text.strip().split())


def _decode_final_result(
    raw_json: object,
    *,
    max_alternatives: int,
    sample_rate: int = 16000,
    sample_count: int | None = None,
) -> AdapterFinalResult:
    if not isinstance(raw_json, str):
        return AdapterFinalResult(
            "recognizer_error",
            detail="Vosk FinalResult returned a non-string value",
        )
    try:
        value = json.loads(raw_json)
    except (TypeError, ValueError) as exc:
        return AdapterFinalResult(
            "recognizer_error",
            detail=f"malformed Vosk final JSON: {type(exc).__name__}: {exc}",
        )
    if not isinstance(value, dict):
        return AdapterFinalResult(
            "recognizer_error",
            detail=f"expected a Vosk result object, got {type(value).__name__}",
        )

    primary = value
    raw_alternatives = value.get("alternatives")
    alternative_rows: list[dict[str, Any]] = []
    if isinstance(raw_alternatives, list):
        alternative_rows = [row for row in raw_alternatives if isinstance(row, dict)]
        if alternative_rows:
            primary = alternative_rows[0]

    raw_text = primary.get("text", "")
    if not isinstance(raw_text, str):
        return AdapterFinalResult(
            "recognizer_error",
            detail="Vosk final result text is not a string",
        )
    text = normalize_transcript(raw_text)
    if not text:
        return AdapterFinalResult("no_text", detail="Vosk returned no final text")

    confidence = _result_confidence(primary)
    alternatives: list[str] = []
    model_options = [RecognitionOption(text, confidence)]
    for row in alternative_rows[1:]:
        if len(alternatives) >= max_alternatives:
            break
        alternative_text = row.get("text")
        if not isinstance(alternative_text, str):
            continue
        normalized = normalize_transcript(alternative_text)
        if normalized and normalized != text and normalized not in alternatives:
            alternatives.append(normalized)
            model_options.append(
                RecognitionOption(normalized, _result_confidence(row))
            )

    timing = _decode_word_timing(
        primary,
        text,
        sample_rate=sample_rate,
        sample_count=sample_count,
    )
    return AdapterFinalResult(
        "success",
        text=text,
        confidence=confidence,
        alternatives=tuple(alternatives),
        contains_unknown="[unk]" in text.split(),
        timing=timing,
        model_options=tuple(model_options),
    )


def _decode_word_timing(
    result: dict[str, Any],
    text: str,
    *,
    sample_rate: int,
    sample_count: int | None,
) -> AdapterTiming:
    raw_words = result.get("result")
    if not isinstance(raw_words, list) or not raw_words:
        return _unavailable_timing(sample_rate, "missing_word_results")
    if sample_count is None:
        return _unavailable_timing(sample_rate, "audio_format_mismatch")

    words: list[TimedWord] = []
    previous_end_seconds = 0.0
    previous_end_sample = 0
    duration_seconds = sample_count / sample_rate
    for raw_word in raw_words:
        if not isinstance(raw_word, dict):
            return _unavailable_timing(sample_rate, "missing_word_results")
        raw_text = raw_word.get("word")
        if not isinstance(raw_text, str):
            return _unavailable_timing(sample_rate, "missing_word_results")
        word_text = normalize_transcript(raw_text)
        if not word_text or " " in word_text:
            return _unavailable_timing(sample_rate, "missing_word_results")

        start = _finite_number(raw_word.get("start"))
        end = _finite_number(raw_word.get("end"))
        if start is None or end is None:
            return _unavailable_timing(sample_rate, "non_finite_time")
        if start < 0 or end < 0 or end <= start or start < previous_end_seconds:
            return _unavailable_timing(sample_rate, "invalid_word_order")

        if start > duration_seconds:
            return _unavailable_timing(sample_rate, "outside_canonical_audio")
        if end > duration_seconds:
            overrun_samples = (end - duration_seconds) * sample_rate
            if overrun_samples >= 1.0 + 1e-9:
                return _unavailable_timing(sample_rate, "outside_canonical_audio")

        start_sample = math.floor(start * sample_rate)
        end_sample = math.ceil(end * sample_rate)
        end_sample = min(end_sample, sample_count)
        if (
            start_sample < 0
            or end_sample <= start_sample
            or start_sample < previous_end_sample
        ):
            return _unavailable_timing(sample_rate, "invalid_word_order")
        if end_sample > sample_count:
            return _unavailable_timing(sample_rate, "outside_canonical_audio")

        confidence, confidence_valid = _word_confidence(raw_word)
        if not confidence_valid:
            return _unavailable_timing(sample_rate, "invalid_word_metadata")
        words.append(
            TimedWord(
                text=word_text,
                normalized_token=word_text.casefold(),
                span=SampleSpan(start_sample, end_sample),
                confidence=confidence,
            )
        )
        previous_end_seconds = end
        previous_end_sample = end_sample

    if tuple(word.normalized_token for word in words) != tuple(
        token.casefold() for token in text.split()
    ):
        return _unavailable_timing(sample_rate, "text_word_mismatch")
    return AdapterTiming(
        sample_rate=sample_rate,
        words=tuple(words),
        complete=True,
    )


def _unavailable_timing(
    sample_rate: int,
    reason: TimingUnavailableReason,
) -> AdapterTiming:
    return AdapterTiming(
        sample_rate=sample_rate,
        words=(),
        complete=False,
        unavailable_reason=reason,
    )


def _finite_number(value: object) -> float | None:
    if (
        not isinstance(value, int | float)
        or isinstance(value, bool)
        or not math.isfinite(float(value))
    ):
        return None
    return float(value)


def _word_confidence(result: dict[str, Any]) -> tuple[float | None, bool]:
    value = result.get("conf")
    if value is None:
        return None, True
    confidence = _finite_number(value)
    return confidence, confidence is not None


def _result_confidence(result: dict[str, Any]) -> float | None:
    confidence = result.get("confidence")
    if (
        isinstance(confidence, int | float)
        and not isinstance(confidence, bool)
        and math.isfinite(float(confidence))
    ):
        return float(confidence)
    words = result.get("result")
    if not isinstance(words, list):
        return None
    confidences = [
        float(row["conf"])
        for row in words
        if isinstance(row, dict)
        and isinstance(row.get("conf"), int | float)
        and not isinstance(row.get("conf"), bool)
        and math.isfinite(float(row["conf"]))
    ]
    if not confidences:
        return None
    return sum(confidences) / len(confidences)


def _load_recognizer_constructor() -> Callable[..., Any]:
    try:
        from vosk import KaldiRecognizer
    except ImportError as exc:
        raise RuntimeError(f"Vosk package import failed: {exc}") from exc
    return KaldiRecognizer


__all__ = [
    "VoskModelLexicon",
    "VoskStreamingAdapter",
    "load_vosk_model",
    "missing_model_words",
    "normalize_transcript",
]
