# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import time
from dataclasses import replace

import pytest

from voice_muffin.context.model import ContextSnapshot, FocusContext
from voice_muffin.core.config import SensitiveDebugPolicy
from voice_muffin.core.events import (
    AudioChunk,
    AudioFormat,
    SpeechEnd,
    SpeechFrame,
    SpeechStart,
)
from voice_muffin.recognition.casing import (
    CasingRepair,
    casing_lexicon_from_data,
)
from voice_muffin.recognition.model import (
    AdapterFinalResult,
    RecognitionCasingRepair,
    RecognitionTextTrace,
    RecognizerProfile,
    RecognizerSourceCapabilities,
    apply_recognition_casing_repairs,
)
from voice_muffin.recognition.streaming import StreamingRecognitionManager
from voice_muffin.runtime.events import UtteranceRecognized
from voice_muffin.runtime.session import _privacy_safe_runtime_event

_FORMAT = AudioFormat(16000, 1, 2)


@pytest.mark.parametrize("source", ("general", "command_bias"))
def test_each_immediate_source_preserves_exact_text_stages_and_casing_edits(
    source: str,
) -> None:
    adapter = _TraceAdapter(
        AdapterFinalResult("success", text="  i   went monday  ")
    )
    manager = StreamingRecognitionManager(
        adapter,
        RecognizerProfile(source=source),  # type: ignore[arg-type]
        bias_vocabulary_mode=("command" if source == "command_bias" else None),
        fixed_bias_words=("i", "went", "monday"),
        casing_repair=_casing_repair(),
    )
    manager.start()
    utterance_id = f"trace-{source}"
    ticket = manager.begin_utterance(
        SpeechStart(utterance_id, time.monotonic(), 0)
    )
    pcm = b"\0\0" * 80
    manager.accept_frame(
        SpeechFrame(
            utterance_id,
            AudioChunk(pcm, _FORMAT, time.monotonic(), 0),
            True,
        )
    )
    now = time.monotonic()
    manager.finalize_utterance(
        SpeechEnd(
            utterance_id,
            now - 0.1,
            now,
            pcm,
            _FORMAT,
            "end_silence",
        )
    )

    outcome = ticket.wait(timeout=2)

    assert outcome is not None
    candidate = outcome.candidates[0]
    source_outcome = outcome.sources[0]
    trace = source_outcome.text_trace
    assert candidate.source == source
    assert candidate.text == "I went Monday"
    assert candidate.tokens == ("I", "went", "Monday")
    assert source_outcome.casing_repairs == 2
    assert trace is not None
    assert trace.raw_text == "  i   went monday  "
    assert trace.canonical_text == "i went monday"
    assert trace.published_text == "I went Monday"
    assert tuple(
        (repair.token_index, repair.before, repair.after)
        for repair in trace.casing_repairs
    ) == ((0, "i", "I"), (2, "monday", "Monday"))
    assert (
        apply_recognition_casing_repairs(
            trace.canonical_text,
            trace.casing_repairs,
        )
        == trace.published_text
    )
    # Removing or redacting the diagnostic trace cannot change recognition.
    assert replace(source_outcome, text_trace=None).candidate == candidate
    assert trace.redacted_copy().published_length == len(candidate.text)
    assert manager.stop(time.monotonic() + 1)


def test_trace_validation_rejects_reconstructed_or_inconsistent_evidence() -> None:
    repairs = (
        RecognitionCasingRepair(0, "i", "I"),
        RecognitionCasingRepair(2, "monday", "Monday"),
    )
    trace = RecognitionTextTrace(
        "  i   went monday  ",
        "i went monday",
        "I went Monday",
        repairs,
    )

    assert trace.raw_length == 19
    assert trace.canonical_length == 13
    assert trace.published_length == 13
    assert trace.casing_repair_count == 2
    with pytest.raises(ValueError, match="raw text"):
        RecognitionTextTrace(
            "different",
            "i went monday",
            "I went Monday",
            repairs,
        )
    with pytest.raises(ValueError, match="casing edits"):
        RecognitionTextTrace(
            "i went monday",
            "i went monday",
            "i went monday",
            repairs,
        )
    with pytest.raises(ValueError, match="unique and ordered"):
        RecognitionTextTrace(
            "i went monday",
            "i went monday",
            "I went Monday",
            tuple(reversed(repairs)),
        )


@pytest.mark.parametrize(
    ("allow_sensitive", "snapshot_present"),
    ((False, True), (False, False)),
)
def test_trace_privacy_redacts_all_stages_together_and_keeps_only_counts(
    allow_sensitive: bool,
    snapshot_present: bool,
) -> None:
    trace = RecognitionTextTrace(
        "  i   went monday  ",
        "i went monday",
        "I went Monday",
        (
            RecognitionCasingRepair(0, "i", "I"),
            RecognitionCasingRepair(2, "monday", "Monday"),
        ),
    )
    event = UtteranceRecognized(
        "privacy",
        "I went Monday",
        2.0,
        text_trace=trace,
        casing_repairs=2,
    )

    safe = _privacy_safe_runtime_event(
        event,
        policy=SensitiveDebugPolicy(
            allow_sensitive_transcript_text=allow_sensitive
        ),
        snapshot=(
            ContextSnapshot(snapshot_id="ctx", utterance_id="privacy")
            if snapshot_present
            else None
        ),
    )

    assert isinstance(safe, UtteranceRecognized)
    assert safe.text == ""
    assert safe.text_length == len("I went Monday")
    assert safe.casing_repairs == 2
    assert safe.text_trace is not None
    assert safe.text_trace.redacted
    assert safe.text_trace.raw_text == ""
    assert safe.text_trace.canonical_text == ""
    assert safe.text_trace.published_text == ""
    assert safe.text_trace.casing_repairs == ()
    assert safe.text_trace.raw_length == len("  i   went monday  ")
    assert safe.text_trace.casing_repair_count == 2


@pytest.mark.parametrize("allow_sensitive", (False, True))
def test_password_classification_is_observe_only_for_trace_privacy(
    allow_sensitive: bool,
) -> None:
    trace = RecognitionTextTrace(
        "  i   went monday  ",
        "i went monday",
        "I went Monday",
        (
            RecognitionCasingRepair(0, "i", "I"),
            RecognitionCasingRepair(2, "monday", "Monday"),
        ),
    )
    event = UtteranceRecognized(
        "password-observe-only",
        "I went Monday",
        1.0,
        text_trace=trace,
        casing_repairs=2,
    )
    policy = SensitiveDebugPolicy(
        allow_sensitive_transcript_text=allow_sensitive
    )
    outputs = tuple(
        _privacy_safe_runtime_event(
            event,
            policy=policy,
            snapshot=ContextSnapshot(
                snapshot_id="ctx",
                utterance_id=event.utterance_id,
                focus=FocusContext(is_password=value),
            ),
        )
        for value in (False, True, None)
    )

    assert outputs[0] == outputs[1] == outputs[2]
    if allow_sensitive:
        assert isinstance(outputs[0], UtteranceRecognized)
        assert outputs[0].text == event.text
        assert outputs[0].text_trace == event.text_trace
    else:
        assert isinstance(outputs[0], UtteranceRecognized)
        assert outputs[0].text_trace is not None
        assert outputs[0].text_trace.redacted


class _TraceAdapter:
    capabilities = RecognizerSourceCapabilities(
        unconstrained_decoding=True,
        fixed_command_bias=True,
        dynamic_context_bias=True,
        model_lexicon=True,
        emits_cased_text=False,
    )

    def __init__(self, result: AdapterFinalResult) -> None:
        self.result = result

    @property
    def model_lexicon(self) -> _TraceAdapter:
        return self

    def contains(self, word: str) -> bool:
        del word
        return True

    def apply_bias_vocabulary(self, vocabulary: object) -> None:
        del vocabulary

    def start_utterance(self, profile: RecognizerProfile) -> None:
        del profile

    def accept_audio(self, pcm: bytes) -> None:
        del pcm

    def finish_utterance(self) -> AdapterFinalResult:
        return self.result

    def abort_utterance(self) -> None:
        return None

    def close(self) -> None:
        return None


def _casing_repair() -> CasingRepair:
    return CasingRepair(
        casing_lexicon_from_data(
            {
                "schema_version": 1,
                "locale": "en-US",
                "entries": {"i": "I", "monday": "Monday"},
            }
        )
    )
