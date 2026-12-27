# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace

import pytest

from voice_muffin.audio.spans import SampleSpan
from voice_muffin.commands.model import TokenSpan, UtteranceProgram
from voice_muffin.commands.resolver import CommandResolver
from voice_muffin.context.model import ContextSnapshot
from voice_muffin.recognition.model import (
    RecognitionCandidate,
    RecognitionPositionalCaseCandidate,
    RecognitionTextTrace,
    RecognizerProfile,
    SourceRecognitionOutcome,
    candidate_id,
)
from voice_muffin.recognition.payload import PayloadRecognition, project_quality_payload
from voice_muffin.recognition.quality import QualityRecognitionOutcome


def quality_program(
    positional: RecognitionPositionalCaseCandidate | None = None,
) -> tuple[UtteranceProgram, QualityRecognitionOutcome]:
    text = "Caps on Hello World"
    candidate = RecognitionCandidate(
        "quality", text, tuple(text.split()),
        candidate_id=candidate_id("q0", "quality"), utterance_id="q0",
    )
    resolution = CommandResolver(()).resolve_program(candidate, "q0", ContextSnapshot(snapshot_id="ctx"))
    assert resolution.program is not None
    outcome = QualityRecognitionOutcome(
        utterance_id="q0", quality_session_id="q0:session", provider_id="fake", model_id="fake",
        purpose="whole_utterance", status="success", canonical_audio_span=SampleSpan(0, 1000),
        text=text, use="whole_utterance_candidate", started_monotonic=0, completed_monotonic=1,
        decode_duration_ms=1, decode_duration_known=True,
        provider_text_trace=RecognitionTextTrace(text, text, text, positional_case_candidate=positional),
    )
    return resolution.program, outcome


def test_projection_keeps_original_q0_evidence_without_inventing_audio_timing() -> None:
    program, outcome = quality_program()
    payload = project_quality_payload(program, outcome)

    assert payload.text == "Hello World"
    assert payload.quality_token_span == TokenSpan(2, 4)
    assert payload.quality_outcome is outcome
    assert outcome.text == "Caps on Hello World"
    assert outcome.purpose == "whole_utterance"
    assert payload.identity == program.identity
    assert payload.identity.program_source == "quality"
    assert payload.declared_payload.payload_word_span is None
    assert payload.declared_payload.recognizer_input_span is None
    assert program.candidate_timing is None


@pytest.mark.parametrize(
    ("candidate", "expected"),
    [
        (RecognitionPositionalCaseCandidate(0, "Caps", "caps"), None),
        (None, None),
    ],
)
def test_projection_omits_casing_evidence_outside_the_argument(candidate, expected) -> None:
    program, outcome = quality_program(candidate)

    assert project_quality_payload(program, outcome).positional_case_candidate == expected


@pytest.mark.parametrize("mismatch", ["utterance", "candidate", "source", "span", "text", "missing_span", "purpose", "audio_timing"])
def test_projection_rejects_mismatched_identity_text_and_ranges(mismatch: str) -> None:
    program, outcome = quality_program()
    payload = project_quality_payload(program, outcome)

    with pytest.raises(ValueError):
        if mismatch == "utterance":
            replace(payload, quality_outcome=replace(outcome, utterance_id="different"))
        elif mismatch == "candidate":
            replace(payload, identity=replace(payload.identity, candidate_id="another-candidate"))
        elif mismatch == "source":
            replace(payload, identity=replace(payload.identity, program_source="general"))
        elif mismatch == "span":
            replace(payload, quality_token_span=TokenSpan(1, 4))
        elif mismatch == "text":
            replace(payload, text="Different World")
        elif mismatch == "missing_span":
            replace(payload, quality_token_span=None)
        elif mismatch == "audio_timing":
            replace(payload, declared_payload=replace(
                payload.declared_payload, payload_word_span=SampleSpan(20, 100),
                recognizer_input_span=SampleSpan(10, 100), boundary_status="valid",
            ))
        else:
            replace(payload, quality_outcome=replace(outcome, purpose="explicit_payload", use="timely_quality_payload"))


def test_projection_checks_the_whole_candidate_not_only_the_matching_suffix() -> None:
    program, outcome = quality_program()
    different = "Never on Hello World"
    with pytest.raises(ValueError, match="program tokens differ"):
        project_quality_payload(program, replace(
            outcome, text=different, provider_text_trace=RecognitionTextTrace(different, different, different)
        ))


def test_quality_candidate_cannot_be_used_as_an_immediate_worker_result() -> None:
    candidate = RecognitionCandidate("quality", "up", ("up",))
    with pytest.raises(ValueError, match="unsupported recognition source"):
        RecognizerProfile(source="quality")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="immediate source"):
        SourceRecognitionOutcome("quality", "success", candidate, 1, 1, 1, 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="complete an immediate source"):
        SourceRecognitionOutcome("general", "success", candidate, 1, 1, 1, 1)


def test_ordinary_quality_dictation_keeps_general_program_identity_and_full_text() -> None:
    _program, outcome = quality_program(RecognitionPositionalCaseCandidate(0, "Caps", "caps"))
    candidate = RecognitionCandidate("general", "fast phrase", ("fast", "phrase"))
    result = CommandResolver(()).resolve_program(candidate, "q0", ContextSnapshot(snapshot_id="ctx"))
    assert result.program is not None and result.program.payload is not None
    payload = PayloadRecognition(
        text=outcome.text, source="quality", quality_outcome=outcome,
        declared_payload=result.program.payload, identity=result.program.identity,
    )

    assert payload.quality_token_span is None
    assert payload.identity.program_source == "general"
    assert payload.positional_case_candidate == outcome.provider_text_trace.positional_case_candidate
