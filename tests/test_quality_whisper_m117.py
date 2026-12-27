# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest

from voice_muffin.devtools.run_commands import _format_event
from voice_muffin.recognition.casing import load_default_casing_lexicon
from voice_muffin.recognition.model import RecognizerProfile
from voice_muffin.recognition.quality_whisper import (
    WHISPER_QUALITY_INITIAL_PROMPT,
    WhisperQualityRecognitionProvider,
)
from voice_muffin.runtime.events import QualityRecognitionResolved


def test_whisper_provider_maps_success_and_passes_fixed_decode_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _FakeModel("  Hello, there!  ")
    provider = _provider(monkeypatch, model)
    session = provider.start_session(
        utterance_id="success",
        purpose="whole_utterance",
        profile=RecognizerProfile(),
        origin_sample=0,
    )
    session.accept_audio(b"\x00\x00" * 80)

    result = session.finish()

    assert result.status == "success"
    assert result.raw_text == "  Hello, there!  "
    assert result.text == "Hello there"
    assert result.text_trace is not None
    assert tuple(transform.stage for transform in result.text_trace.transforms) == (
        "punctuation_guard",
    )
    (guard,) = result.text_trace.transforms
    assert guard.before == "Hello, there!"
    assert guard.after == "Hello there"
    assert tuple(
        (removal.character_index, removal.character)
        for removal in guard.removed_characters
    ) == ((5, ","), (12, "!"))
    candidate = result.text_trace.positional_case_candidate
    assert candidate is not None
    assert (candidate.token_index, candidate.before, candidate.continuation) == (
        0,
        "Hello",
        "hello",
    )
    assert model.options == {
        "language": "en",
        "task": "transcribe",
        "condition_on_previous_text": False,
        "without_timestamps": True,
        "vad_filter": False,
        "beam_size": 5,
        "suppress_tokens": [-1, 2, 7],
        "initial_prompt": WHISPER_QUALITY_INITIAL_PROMPT,
    }
    assert "hotwords" not in model.options


def test_whisper_provider_marks_unknown_title_case_without_changing_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _FakeModel("  Paris in spring  ")
    session = _provider(monkeypatch, model).start_session(
        utterance_id="proper-noun",
        purpose="whole_utterance",
        profile=RecognizerProfile(),
        origin_sample=0,
    )

    result = session.finish()

    assert result.status == "success"
    assert result.raw_text == "  Paris in spring  "
    assert result.text == "Paris in spring"
    assert result.text_trace is not None
    assert result.text_trace.transforms == ()
    assert result.text_trace.positional_case_candidate is not None
    assert result.text_trace.positional_case_candidate.continuation == "paris"


@pytest.mark.parametrize("decoded", ("", "   \n "))
def test_whisper_provider_maps_empty_or_whitespace_decode_to_no_text(
    monkeypatch: pytest.MonkeyPatch,
    decoded: str,
) -> None:
    session = _provider(monkeypatch, _FakeModel(decoded)).start_session(
        utterance_id="empty",
        purpose="whole_utterance",
        profile=RecognizerProfile(),
        origin_sample=0,
    )

    result = session.finish()

    assert result.status == "no_text"
    assert result.text == ""
    assert result.text_trace is None


def test_whisper_provider_retains_guard_evidence_when_only_punctuation_leaks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _provider(monkeypatch, _FakeModel(" ,.! ")).start_session(
        utterance_id="punctuation-only",
        purpose="whole_utterance",
        profile=RecognizerProfile(),
        origin_sample=0,
    )

    result = session.finish()

    assert result.status == "no_text"
    assert result.text == ""
    assert result.text_trace is None
    assert result.detail is not None
    assert "raw_text=' ,.! '" in result.detail
    assert "removed=((0, ','), (1, '.'), (2, '!'))" in result.detail


def test_whisper_provider_converts_decode_exceptions_to_provider_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _provider(
        monkeypatch,
        _FakeModel(RuntimeError("decoder exploded")),
    ).start_session(
        utterance_id="error",
        purpose="whole_utterance",
        profile=RecognizerProfile(),
        origin_sample=0,
    )

    result = session.finish()

    assert result.status == "provider_error"
    assert result.text == ""
    assert result.text_trace is None
    assert result.detail == (
        "Whisper quality decode failed: RuntimeError: decoder exploded"
    )


def test_whisper_provider_info_and_close_do_not_mutate_the_resident_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _FakeModel("hello")
    provider = _provider(monkeypatch, model)

    assert provider.info.provider_id == "whisper"
    assert provider.info.model_id == "base.en"
    assert provider.info.transport == "local"
    assert provider.info.supports_streaming
    assert provider.info.supports_cancel
    assert provider.info.supports_replay
    assert provider.info.emits_cased_text

    provider.close()

    assert model.output == "hello"
    with pytest.raises(RuntimeError, match="closed"):
        provider.start_session(
            utterance_id="closed",
            purpose="whole_utterance",
            profile=RecognizerProfile(),
            origin_sample=0,
        )


def test_verbose_quality_formatter_shows_raw_text_transform_and_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _provider(monkeypatch, _FakeModel("What's, next")).start_session(
        utterance_id="format",
        purpose="whole_utterance",
        profile=RecognizerProfile(),
        origin_sample=0,
    )
    result = session.finish()
    assert result.text_trace is not None
    event = QualityRecognitionResolved(
        utterance_id="format",
        quality_session_id="format:q1",
        provider_id="whisper",
        model_id="base.en",
        purpose="whole_utterance",
        status="success",
        use="fast_plain_payload",
        text=result.text,
        canonical_start_sample=0,
        canonical_end_sample=160,
        started_monotonic=1.0,
        completed_monotonic=1.1,
        decode_duration_ms=100.0,
        provider_text_trace=result.text_trace,
    )

    rendered = _format_event(event)

    assert 'raw_text="What\'s, next"' in rendered
    assert 'text="What\'s next"' in rendered
    assert "trace=[punctuation_guard(" in rendered
    assert "; positional_case_candidate(" in rendered
    assert (
        "positional_case_candidate(token=0,before='What\\'s',"
        "continuation='what\\'s')"
    ) in rendered


def _provider(
    monkeypatch: pytest.MonkeyPatch,
    model: _FakeModel,
) -> WhisperQualityRecognitionProvider:
    monkeypatch.setattr(
        "voice_muffin.recognition.quality_whisper._pcm_s16le_to_float32",
        lambda pcm: tuple(pcm),
    )
    return WhisperQualityRecognitionProvider(
        model,
        model_id="base.en",
        sample_rate=16000,
        channels=1,
        sample_width_bytes=2,
        beam_size=5,
        initial_prompt=WHISPER_QUALITY_INITIAL_PROMPT,
        casing_lexicon=load_default_casing_lexicon(),
        suppress_token_ids=(7, 2, 7),
    )


class _FakeModel:
    def __init__(self, output: str | Exception) -> None:
        self.output = output
        self.options: dict[str, Any] = {}

    def transcribe(
        self,
        waveform: object,
        **options: Any,
    ) -> tuple[Iterator[SimpleNamespace], object]:
        del waveform
        self.options = options
        if isinstance(self.output, Exception):
            raise self.output

        def segments() -> Iterator[SimpleNamespace]:
            yield SimpleNamespace(text=self.output)

        return segments(), object()
