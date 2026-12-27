# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace

import pytest

from voice_muffin.audio.spans import CanonicalUtteranceAudio, SampleSpan
from voice_muffin.commands.model import (
    Chord,
    CommandComposition,
    CommandSpec,
    KeyStep,
    SlotSpec,
)
from voice_muffin.commands.resolver import CommandResolver
from voice_muffin.context.model import ContextSnapshot
from voice_muffin.core.events import AudioFormat
from voice_muffin.recognition.model import (
    CandidateTiming,
    RecognitionCandidate,
    TimedWord,
    unavailable_candidate_timing,
)
from voice_muffin.recognition.payload import resolve_payload_boundary


def test_open_tail_boundary_uses_selected_words_and_prefix_free_lead_in() -> None:
    program = open_tail_program(
        (
            SampleSpan(0, 100),
            SampleSpan(120, 220),
            SampleSpan(240, 340),
            SampleSpan(1000, 1200),
            SampleSpan(1300, 1500),
        )
    )
    audio = canonical_audio("utt", 2000)

    result = resolve_payload_boundary(program, audio, lead_in_ms=80)

    assert result.valid
    assert result.prefix_end_sample == 340
    assert result.payload_start_sample == 1000
    assert result.replay_start_sample == 920
    assert result.lead_in_samples == 80
    assert result.declared_payload.payload_word_span == SampleSpan(1000, 2000)
    assert result.declared_payload.recognizer_input_span == SampleSpan(920, 2000)
    assert result.declared_payload.boundary_status == "validated"


def test_lead_in_shrinks_to_gap_and_never_enters_final_prefix_word() -> None:
    program = open_tail_program(
        (
            SampleSpan(0, 100),
            SampleSpan(110, 200),
            SampleSpan(210, 340),
            SampleSpan(350, 500),
            SampleSpan(510, 700),
        )
    )

    result = resolve_payload_boundary(program, canonical_audio("utt", 900))

    assert result.prefix_end_sample == 340
    assert result.payload_start_sample == 350
    assert result.replay_start_sample == 340
    assert result.lead_in_samples == 10
    assert result.declared_payload.recognizer_input_span == SampleSpan(340, 900)


def test_lead_in_has_a_reviewed_150_ms_cap() -> None:
    with pytest.raises(ValueError, match="reviewed maximum"):
        resolve_payload_boundary(
            open_tail_program(default_word_spans()),
            canonical_audio("utt", 2000),
            lead_in_ms=151,
        )


def test_missing_timing_and_wrong_canonical_provenance_fail_without_estimation() -> None:
    program = open_tail_program(default_word_spans())
    unavailable = replace(
        program,
        candidate_timing=unavailable_candidate_timing(
            "utt",
            "general",
            1000,
            "missing_word_results",
        ),
    )

    missing = resolve_payload_boundary(unavailable, canonical_audio("utt", 2000))
    wrong_audio = resolve_payload_boundary(program, canonical_audio("other", 2000))

    assert missing.fallback_reason == "timing_unavailable"
    assert missing.declared_payload.boundary_status == "timing_unavailable"
    assert missing.declared_payload.payload_word_span is None
    assert missing.declared_payload.recognizer_input_span is None
    assert "missing_word_results" in (missing.detail or "")
    assert wrong_audio.fallback_reason == "invalid_boundary"
    assert wrong_audio.declared_payload.boundary_status == "invalid_boundary"


def test_timed_words_must_align_with_the_selected_candidate_only() -> None:
    program = open_tail_program(default_word_spans())
    assert program.candidate_timing is not None
    words = list(program.candidate_timing.words)
    words[3] = TimedWord("other", "other", words[3].span)
    mismatched = replace(
        program,
        candidate_timing=replace(program.candidate_timing, words=tuple(words)),
    )

    result = resolve_payload_boundary(mismatched, canonical_audio("utt", 2000))

    assert result.fallback_reason == "invalid_boundary"
    assert "tokens and timed words" in (result.detail or "")


def test_directive_payload_uses_the_final_directive_word_as_its_prefix() -> None:
    tokens = ("caps", "on", "no", "space", "hello")
    spans = (
        SampleSpan(0, 100),
        SampleSpan(110, 200),
        SampleSpan(220, 300),
        SampleSpan(310, 400),
        SampleSpan(600, 800),
    )
    candidate = timed_candidate("directive", tokens, spans)
    resolution = CommandResolver(()).resolve_program(
        candidate,
        "directive",
        ContextSnapshot(snapshot_id="ctx", utterance_id="directive"),
    )
    assert resolution.program is not None
    assert resolution.program.payload is not None
    assert resolution.program.payload.owner == "directive_prefix"

    result = resolve_payload_boundary(
        resolution.program,
        canonical_audio("directive", 1000),
    )

    assert result.prefix_end_sample == 400
    assert result.payload_start_sample == 600
    assert result.declared_payload.recognizer_input_span == SampleSpan(520, 1000)


def test_repaired_integer_prefix_keeps_raw_timing_and_directive_payload_boundary() -> None:
    tokens = ("up", "to", "caps", "on", "hello")
    spans = (
        SampleSpan(0, 100),
        SampleSpan(110, 200),
        SampleSpan(220, 300),
        SampleSpan(310, 400),
        SampleSpan(600, 800),
    )
    candidate = timed_candidate("repair", tokens, spans)
    command = CommandSpec(
        id="up",
        spoken_patterns=("up <n>",),
        slots={"n": SlotSpec("n", "integer", min=1, max=99)},
        steps=(KeyStep(Chord("up"), repeat_expr="{n}"),),
        auto_release=False,
        composition=CommandComposition("sequence_safe"),
    )

    resolution = CommandResolver((command,)).resolve_program(
        candidate,
        "repair",
        ContextSnapshot(snapshot_id="ctx", utterance_id="repair"),
    )

    assert resolution.program is not None
    program = resolution.program
    assert program.normalized_tokens == tokens
    assert program.candidate_timing is candidate.timing
    assert program.closed_commands[0].repairs[0].token_span.start == 1
    assert program.closed_commands[0].repairs[0].observed_tokens == ("to",)
    assert program.payload is not None
    assert program.payload.fallback_text == "hello"

    result = resolve_payload_boundary(program, canonical_audio("repair", 1000))

    assert result.prefix_end_sample == 400
    assert result.payload_start_sample == 600
    assert result.declared_payload.recognizer_input_span == SampleSpan(520, 1000)


def open_tail_program(spans: tuple[SampleSpan, ...]):
    tokens = ("m", "p", "s", "player", "velocity")
    candidate = timed_candidate("utt", tokens, spans)
    formatter = CommandSpec(
        id="format.mps",
        spoken_patterns=("m p s <dictation>",),
        slots={"dictation": SlotSpec("dictation", "dictation")},
        steps=(KeyStep(Chord("space")),),
    )
    resolution = CommandResolver((formatter,)).resolve_program(
        candidate,
        "utt",
        ContextSnapshot(snapshot_id="ctx", utterance_id="utt"),
    )
    assert resolution.program is not None
    return resolution.program


def timed_candidate(
    utterance_id: str,
    tokens: tuple[str, ...],
    spans: tuple[SampleSpan, ...],
) -> RecognitionCandidate:
    words = tuple(
        TimedWord(token, token, span)
        for token, span in zip(tokens, spans, strict=True)
    )
    return RecognitionCandidate(
        "general",
        " ".join(tokens),
        tokens,
        candidate_id=f"{utterance_id}:general",
        utterance_id=utterance_id,
        timing=CandidateTiming(utterance_id, "general", 1000, words, True),
    )


def canonical_audio(utterance_id: str, sample_count: int) -> CanonicalUtteranceAudio:
    return CanonicalUtteranceAudio(
        utterance_id,
        AudioFormat(1000, 1, 2),
        b"\0\0" * sample_count,
        sample_count,
    )


def default_word_spans() -> tuple[SampleSpan, ...]:
    return (
        SampleSpan(0, 100),
        SampleSpan(120, 220),
        SampleSpan(240, 340),
        SampleSpan(1000, 1200),
        SampleSpan(1300, 1500),
    )
