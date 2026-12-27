# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import gc
import json
import sys
import time
import wave
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from tests.model_fakes import complete_model_tree
from voice_muffin.core.config import ModelsConfig, load_config
from voice_muffin.core.events import AudioChunk, AudioFormat, SpeechEnd, SpeechFrame, SpeechStart
from voice_muffin.recognition.model import RecognitionTicket, RecognizerProfile
from voice_muffin.recognition.streaming import (
    MultiSourceStreamingRecognitionManager,
    StreamingRecognitionManager,
)
from voice_muffin.recognition.vosk import (
    VoskModelLexicon,
    VoskStreamingAdapter,
    load_vosk_model,
)
from voice_muffin.recognition.window_vocabulary import (
    PreparedBiasVocabulary,
    WindowVocabularyInput,
)

_VOICE_MUFFIN_FIXTURE = (
    Path(__file__).parent / "fixtures" / "audio" / "voice-muffin.wav"
)


def test_vosk_adapter_streams_normalizes_and_bounds_alternatives() -> None:
    constructor = FakeRecognizerConstructor(
        {
            "alternatives": [
                {"text": "  hello   world ", "confidence": 0.9},
                {"text": "yellow world", "confidence": 0.7},
                {"text": "hello word"},
                {"text": "extra", "confidence": 0.5},
            ]
        }
    )
    adapter = VoskStreamingAdapter(
        object(),
        16000,
        max_alternatives=2,
        recognizer_constructor=constructor,
    )

    adapter.start_utterance(RecognizerProfile())
    adapter.accept_audio(b"first")
    adapter.accept_audio(b"second")
    result = adapter.finish_utterance()

    assert constructor.instances[0].accepted == [b"first", b"second"]
    assert result.status == "success"
    assert result.text == "hello world"
    assert result.confidence == 0.9
    assert result.alternatives == ("yellow world", "hello word")
    assert [
        (option.text, option.weight)
        for option in result.model_options
    ] == [
        ("hello world", 0.9),
        ("yellow world", 0.7),
        ("hello word", None),
    ]
    assert constructor.instances[0].words is True
    assert constructor.instances[0].partial_words is False
    assert constructor.instances[0].max_alternatives == 3


def test_vosk_final_words_map_fractional_seconds_to_half_open_samples() -> None:
    constructor = FakeRecognizerConstructor(
        {
            "text": "hello world",
            "result": [
                {
                    "word": "hello",
                    "start": 0.00003125,
                    "end": 0.10001,
                    "conf": 0.75,
                },
                {
                    "word": "world",
                    "start": 0.1000625,
                    "end": 1.0,
                    "conf": 0.875,
                },
            ],
        }
    )
    adapter = VoskStreamingAdapter(
        object(),
        16000,
        recognizer_constructor=constructor,
    )
    adapter.start_utterance(RecognizerProfile())
    adapter.accept_audio(b"\0\0" * 16000)

    result = adapter.finish_utterance()

    assert result.status == "success"
    assert result.confidence == pytest.approx(0.8125)
    assert result.timing is not None
    assert result.timing.complete
    assert result.timing.unavailable_reason is None
    assert [word.normalized_token for word in result.timing.words] == [
        "hello",
        "world",
    ]
    assert [
        (word.span.start_sample, word.span.end_sample)
        for word in result.timing.words
    ] == [(0, 1601), (1601, 16000)]
    assert [word.confidence for word in result.timing.words] == [0.75, 0.875]


def test_vosk_clamps_only_sub_sample_final_endpoint_overrun() -> None:
    constructor = FakeRecognizerConstructor(
        {
            "text": "bounded",
            "result": [
                {
                    "word": "bounded",
                    "start": 0.5,
                    "end": 1.0 + 0.5 / 16000,
                }
            ],
        }
    )
    adapter = VoskStreamingAdapter(
        object(),
        16000,
        recognizer_constructor=constructor,
    )
    adapter.start_utterance(RecognizerProfile())
    adapter.accept_audio(b"\0\0" * 16000)

    result = adapter.finish_utterance()

    assert result.timing is not None
    assert result.timing.complete
    assert result.timing.words[0].span.end_sample == 16000


@pytest.mark.parametrize(
    ("result_rows", "text", "reason"),
    [
        (None, "hello", "missing_word_results"),
        ([], "hello", "missing_word_results"),
        ([{"start": 0.0, "end": 0.5}], "hello", "missing_word_results"),
        ([{"word": "hello", "end": 0.5}], "hello", "non_finite_time"),
        (
            [{"word": "hello", "start": float("nan"), "end": 0.5}],
            "hello",
            "non_finite_time",
        ),
        (
            [{"word": "hello", "start": -0.1, "end": 0.5}],
            "hello",
            "invalid_word_order",
        ),
        (
            [{"word": "hello", "start": 0.5, "end": 0.25}],
            "hello",
            "invalid_word_order",
        ),
        (
            [
                {"word": "hello", "start": 0.0, "end": 0.6},
                {"word": "world", "start": 0.5, "end": 0.9},
            ],
            "hello world",
            "invalid_word_order",
        ),
        (
            [{"word": "different", "start": 0.0, "end": 0.5}],
            "hello",
            "text_word_mismatch",
        ),
        (
            [{"word": "hello", "start": 0.0, "end": 1.001}],
            "hello",
            "outside_canonical_audio",
        ),
        (
            [
                {
                    "word": "hello",
                    "start": 0.0,
                    "end": 0.5,
                    "conf": float("inf"),
                }
            ],
            "hello",
            "invalid_word_metadata",
        ),
    ],
)
def test_vosk_malformed_optional_word_timing_degrades_without_losing_text(
    result_rows: object,
    text: str,
    reason: str,
) -> None:
    raw: dict[str, object] = {"text": text}
    if result_rows is not None:
        raw["result"] = result_rows
    constructor = FakeRecognizerConstructor(raw)
    adapter = VoskStreamingAdapter(
        object(),
        16000,
        recognizer_constructor=constructor,
    )
    adapter.start_utterance(RecognizerProfile())
    adapter.accept_audio(b"\0\0" * 16000)

    result = adapter.finish_utterance()

    assert result.status == "success"
    assert result.text == text
    assert result.timing is not None
    assert not result.timing.complete
    assert result.timing.words == ()
    assert result.timing.unavailable_reason == reason


def test_vosk_alternatives_never_inherit_primary_word_spans() -> None:
    constructor = FakeRecognizerConstructor(
        {
            "alternatives": [
                {
                    "text": "top result",
                    "result": [
                        {"word": "top", "start": 0.0, "end": 0.25},
                        {"word": "result", "start": 0.25, "end": 0.5},
                    ],
                },
                {
                    "text": "other result",
                    "result": [
                        {"word": "other", "start": 0.0, "end": 0.25},
                        {"word": "result", "start": 0.25, "end": 0.5},
                    ],
                },
            ]
        }
    )
    adapter = VoskStreamingAdapter(
        object(),
        16000,
        recognizer_constructor=constructor,
    )
    adapter.start_utterance(RecognizerProfile())
    adapter.accept_audio(b"\0\0" * 16000)

    result = adapter.finish_utterance()

    assert result.text == "top result"
    assert result.alternatives == ("other result",)
    assert result.timing is not None
    assert [word.normalized_token for word in result.timing.words] == ["top", "result"]


def test_vosk_grammar_profile_is_explicitly_command_bias() -> None:
    constructor = FakeRecognizerConstructor({"text": "up"})
    adapter = VoskStreamingAdapter(
        object(),
        16000,
        grammar=("up", "[unk]"),
        recognizer_constructor=constructor,
    )

    with pytest.raises(ValueError, match="command_bias"):
        adapter.start_utterance(RecognizerProfile(source="general"))

    adapter.start_utterance(RecognizerProfile(source="command_bias"))
    assert json.loads(constructor.calls[0][2]) == ["up", "[unk]"]
    adapter.abort_utterance()
    assert constructor.instances[0].reset_count == 1


@pytest.mark.parametrize("source", ["command_bias"])
def test_vosk_dynamic_grammar_lexicon_and_unknown_metadata_stay_in_adapter(source) -> None:
    model = FakeModel({"notepad"})
    constructor = FakeRecognizerConstructor({"text": "switch to [unk]"})
    adapter = VoskStreamingAdapter(
        model,
        16000,
        recognizer_constructor=constructor,
    )
    vocabulary = PreparedBiasVocabulary(
        source_candidate_words=("notepad",),
        dynamic_words=("notepad",),
        grammar_words=("notepad", "switch", "to", "[unk]"),
        version=1,
        prepared_at_ns=1,
        source_window_count=1,
        omitted_oov_count=0,
        truncated_count=0,
    )

    assert adapter.model_lexicon.contains("notepad")
    assert not adapter.model_lexicon.contains("private")
    adapter.apply_bias_vocabulary(vocabulary)
    adapter.start_utterance(RecognizerProfile(source=source))
    result = adapter.finish_utterance()

    assert json.loads(constructor.calls[0][2]) == list(vocabulary.grammar_words)
    assert result.contains_unknown


def test_vosk_model_lexicon_accepts_index_zero_and_rejects_negative_indices() -> None:
    lexicon = VoskModelLexicon(ZeroIndexModel())

    assert lexicon.contains("first")
    assert not lexicon.contains("missing")


def test_vosk_model_load_interruption_skips_uninitialized_destructor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    destructor_handles: list[object] = []

    class InterruptingModel:
        def __init__(self, model_path: str) -> None:
            del model_path
            raise KeyboardInterrupt

        def __del__(self) -> None:
            destructor_handles.append(self._handle)

    fake_vosk = ModuleType("vosk")
    fake_vosk.Model = InterruptingModel
    fake_vosk.SetLogLevel = lambda level: None
    monkeypatch.setitem(sys.modules, "vosk", fake_vosk)
    complete_model_tree(tmp_path, "vosk")
    config = replace(
        load_config(),
        models=replace(ModelsConfig(), vosk_small_path=str(tmp_path)),
    )

    with pytest.raises(KeyboardInterrupt):
        load_vosk_model(config)

    assert destructor_handles == []


def test_vosk_model_load_preserves_initialized_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handle = object()
    destructor_handles: list[object] = []
    log_levels: list[int] = []

    class TrackingModel:
        def __init__(self, model_path: str) -> None:
            assert model_path == str(tmp_path)
            self._handle = handle

        def __del__(self) -> None:
            destructor_handles.append(self._handle)

    fake_vosk = ModuleType("vosk")
    fake_vosk.Model = TrackingModel
    fake_vosk.SetLogLevel = log_levels.append
    monkeypatch.setitem(sys.modules, "vosk", fake_vosk)
    complete_model_tree(tmp_path, "vosk")
    config = replace(
        load_config(),
        models=replace(ModelsConfig(), vosk_small_path=str(tmp_path)),
    )

    model = load_vosk_model(config)

    assert isinstance(model, TrackingModel)
    assert log_levels == [-1]
    del model
    gc.collect()
    assert destructor_handles == [handle]


@pytest.mark.parametrize(
    ("raw", "status"),
    [
        ("not json", "recognizer_error"),
        (json.dumps([]), "recognizer_error"),
        (json.dumps({"text": 123}), "recognizer_error"),
        (json.dumps({"text": "   "}), "no_text"),
    ],
)
def test_vosk_malformed_and_empty_results_are_structured(raw: str, status: str) -> None:
    constructor = FakeRecognizerConstructor(raw, raw=True)
    adapter = VoskStreamingAdapter(
        object(),
        16000,
        recognizer_constructor=constructor,
    )

    adapter.start_utterance(RecognizerProfile())
    result = adapter.finish_utterance()

    assert result.status == status
    assert result.text == ""


def test_vosk_adapter_validates_audio_profile_before_native_state_creation() -> None:
    constructor = FakeRecognizerConstructor({"text": "unused"})
    adapter = VoskStreamingAdapter(
        object(),
        16000,
        recognizer_constructor=constructor,
    )

    with pytest.raises(ValueError, match="sample rate"):
        adapter.start_utterance(RecognizerProfile(sample_rate=8000))
    assert constructor.calls == []


def test_vosk_adapter_rejects_unsupported_startup_audio_format() -> None:
    with pytest.raises(ValueError, match="mono 16-bit PCM"):
        VoskStreamingAdapter(object(), 16000, expected_channels=2)


def test_committed_voice_muffin_fixture_uses_project_audio_format() -> None:
    pcm = _read_mono_pcm(_VOICE_MUFFIN_FIXTURE)

    assert pcm
    assert len(pcm) % 2 == 0


@pytest.mark.model
def test_installed_model_streams_committed_fixture(
    record_property: Any,
) -> None:
    config = load_config()
    if not Path(config.models.vosk_small_path).is_dir():
        pytest.skip("configured Vosk model is not installed")
    pcm = _read_mono_pcm(_VOICE_MUFFIN_FIXTURE)

    manager = StreamingRecognitionManager(
        VoskStreamingAdapter(
            load_vosk_model(config),
            config.audio.sample_rate,
        ),
        RecognizerProfile(sample_rate=config.audio.sample_rate),
        finalize_timeout_ms=1000,
    )
    manager.start()
    utterance_id = "model-gated"
    started = time.monotonic()
    ticket = manager.begin_utterance(SpeechStart(utterance_id, started, 0))
    frame_bytes = config.audio.sample_rate * config.audio.sample_width_bytes // 50
    for sequence, offset in enumerate(range(0, len(pcm), frame_bytes)):
        frame = pcm[offset : offset + frame_bytes]
        assert manager.accept_frame(
            SpeechFrame(
                utterance_id,
                AudioChunk(
                    frame,
                    AudioFormat(config.audio.sample_rate, 1, 2),
                    time.monotonic(),
                    sequence,
                ),
                True,
            )
        )
        target = started + (sequence + 1) * 0.02
        time.sleep(max(0.0, target - time.monotonic()))

    ended = time.monotonic()
    manager.finalize_utterance(
        SpeechEnd(
            utterance_id,
            started,
            ended,
            pcm,
            AudioFormat(config.audio.sample_rate, 1, 2),
            "end_silence",
        )
    )
    outcome = _require_outcome(ticket)
    source = outcome.sources[0]
    completed = ticket.completed_monotonic
    assert completed is not None
    rtf = (source.decode_duration_ms + source.finalize_duration_ms) / max(
        source.audio_duration_ms,
        1.0,
    )
    endpoint_to_final_ms = max(0.0, (completed - ended) * 1000.0)
    diagnostics = manager.diagnostics()
    record_property("recognition_rtf", rtf)
    record_property("queue_high_water_mark", diagnostics.queue_high_water_mark)
    record_property("producer_delay_ms_max", diagnostics.producer_delay_ms_max)
    record_property("endpoint_to_final_ms", endpoint_to_final_ms)

    candidate = outcome.candidates[0]
    assert candidate.text == "voice muffin"
    assert candidate.timing is not None
    assert candidate.timing.complete
    assert tuple(word.normalized_token for word in candidate.timing.words) == candidate.tokens
    assert candidate.timing.words[-1].span.end_sample <= len(pcm) // 2
    assert diagnostics.frame_admission_failures == 0
    assert manager.stop(time.monotonic() + 1)


@pytest.mark.model
def test_installed_model_supports_two_concurrent_states_sharing_one_model(
    record_property: Any,
) -> None:
    config = load_config()
    if not Path(config.models.vosk_small_path).is_dir():
        pytest.skip("configured Vosk model is not installed")
    pcm = _read_mono_pcm(_VOICE_MUFFIN_FIXTURE)
    model = load_vosk_model(config)
    general = StreamingRecognitionManager(
        VoskStreamingAdapter(model, config.audio.sample_rate),
        RecognizerProfile(sample_rate=config.audio.sample_rate),
        finalize_timeout_ms=1000,
    )
    bias = StreamingRecognitionManager(
        VoskStreamingAdapter(model, config.audio.sample_rate),
        RecognizerProfile(source="command_bias", sample_rate=config.audio.sample_rate),
        finalize_timeout_ms=1000,
        bias_vocabulary_mode="command_plus_context",
        fixed_bias_words=("muffin", "[unk]"),
        overflow_status="source_overloaded",
    )
    manager = MultiSourceStreamingRecognitionManager(
        (general, bias),
        bias_vocabulary_mode="command_plus_context",
    )
    manager.start()
    vocabulary_source = WindowVocabularyInput(("voice",), 1, time.monotonic_ns())
    assert manager.offer_window_vocabulary(vocabulary_source)
    assert manager.wait_for_window_vocabulary(
        vocabulary_source.source_candidate_words,
        time.monotonic() + 1,
    )
    prepared = manager.prepared_bias_vocabulary
    assert prepared is not None
    assert prepared.dynamic_words == ("voice",)
    utterance_id = "model-gated-dual"
    started = time.monotonic()
    ticket = manager.begin_utterance(SpeechStart(utterance_id, started, 0))
    frame_bytes = config.audio.sample_rate * config.audio.sample_width_bytes // 50
    for sequence, offset in enumerate(range(0, len(pcm), frame_bytes)):
        frame = pcm[offset : offset + frame_bytes]
        admission = manager.admit_frame(
            SpeechFrame(
                utterance_id,
                AudioChunk(
                    frame,
                    AudioFormat(config.audio.sample_rate, 1, 2),
                    time.monotonic(),
                    sequence,
                ),
                True,
            )
        )
        assert all(admitted for _, admitted in admission.results)
        target = started + (sequence + 1) * 0.02
        time.sleep(max(0.0, target - time.monotonic()))

    ended = time.monotonic()
    manager.finalize_utterance(
        SpeechEnd(
            utterance_id,
            started,
            ended,
            pcm,
            AudioFormat(config.audio.sample_rate, 1, 2),
            "end_silence",
        )
    )
    outcome = _require_outcome(ticket)
    assert [source.status for source in outcome.sources] == ["success", "success"]
    assert [candidate.text for candidate in outcome.candidates] == [
        "voice muffin",
        "voice muffin",
    ]
    for source in outcome.sources:
        rtf = (source.decode_duration_ms + source.finalize_duration_ms) / max(
            source.audio_duration_ms,
            1.0,
        )
        record_property(f"{source.source}_recognition_rtf", rtf)
        assert rtf < 1.0
    diagnostics = manager.diagnostics()
    assert diagnostics.frame_admission_failures == 0
    assert manager.stop(time.monotonic() + 1)


class FakeRecognizerConstructor:
    def __init__(self, result: object, *, raw: bool = False) -> None:
        self.result = result if raw else json.dumps(result)
        self.calls: list[tuple[Any, ...]] = []
        self.instances: list[FakeKaldiRecognizer] = []

    def __call__(self, *args: Any) -> FakeKaldiRecognizer:
        self.calls.append(args)
        instance = FakeKaldiRecognizer(self.result)
        self.instances.append(instance)
        return instance


class FakeKaldiRecognizer:
    def __init__(self, result: object) -> None:
        self.result = result
        self.accepted: list[bytes] = []
        self.words = False
        self.partial_words = True
        self.max_alternatives = 0
        self.reset_count = 0

    def SetWords(self, value: bool) -> None:
        self.words = value

    def SetPartialWords(self, value: bool) -> None:
        self.partial_words = value

    def SetMaxAlternatives(self, value: int) -> None:
        self.max_alternatives = value

    def AcceptWaveform(self, pcm: bytes) -> bool:
        self.accepted.append(pcm)
        return True

    def FinalResult(self) -> object:
        return self.result

    def Reset(self) -> None:
        self.reset_count += 1


class FakeModel:
    def __init__(self, words: set[str]) -> None:
        self.words = words

    def vosk_model_find_word(self, word: str) -> int:
        return 1 if word in self.words else -1


class ZeroIndexModel:
    def vosk_model_find_word(self, word: str) -> int:
        return 0 if word == "first" else -1


def _read_mono_pcm(path: Path) -> bytes:
    with wave.open(str(path), "rb") as handle:
        assert handle.getframerate() == 16000
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        assert handle.getcomptype() == "NONE"
        return handle.readframes(handle.getnframes())


def _require_outcome(ticket: RecognitionTicket) -> Any:
    outcome = ticket.wait(timeout=2)
    assert outcome is not None
    return outcome
