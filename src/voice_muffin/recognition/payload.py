# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal, TypeAlias

from voice_muffin.audio.spans import CanonicalUtteranceAudio, SampleSpan
from voice_muffin.commands.model import (
    DeclaredPayload,
    ProgramExecutionIdentity,
    TokenSpan,
    UtteranceProgram,
)
from voice_muffin.recognition.model import (
    RecognitionPositionalCaseCandidate,
    candidate_id,
    is_canonical_recognition_text,
)
from voice_muffin.recognition.quality import (
    PayloadFallbackDisposition,
    PayloadFallbackReason,
    QualityRecognitionOutcome,
    validate_payload_fallback_pair,
)

PayloadRecognitionSource: TypeAlias = Literal["quality", "general_fallback"]


@dataclass(frozen=True)
class PayloadBoundaryResult:
    """Pure selected-candidate boundary result with bounded diagnostics."""

    declared_payload: DeclaredPayload
    fallback_reason: PayloadFallbackReason | None
    detail: str | None
    prefix_end_sample: int | None = None
    payload_start_sample: int | None = None
    replay_start_sample: int | None = None
    lead_in_samples: int = 0

    @property
    def valid(self) -> bool:
        return self.fallback_reason is None


@dataclass(frozen=True)
class PayloadRecognition:
    """The text selected for exactly one immutable declared payload."""

    text: str
    source: PayloadRecognitionSource
    quality_outcome: QualityRecognitionOutcome | None
    declared_payload: DeclaredPayload
    identity: ProgramExecutionIdentity
    fallback_reason: PayloadFallbackReason | None = None
    fallback_disposition: PayloadFallbackDisposition | None = None
    quality_token_span: TokenSpan | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError("payload recognition text must be a string")
        if not is_canonical_recognition_text(self.text):
            raise ValueError(
                "payload recognition text must be nonempty canonical recognition text"
            )
        if self.source not in {"quality", "general_fallback"}:
            raise ValueError(f"unsupported payload recognition source: {self.source!r}")
        if not isinstance(self.declared_payload, DeclaredPayload):
            raise TypeError("declared_payload must be a DeclaredPayload")
        if not isinstance(self.identity, ProgramExecutionIdentity):
            raise TypeError("payload identity must be a ProgramExecutionIdentity")
        if (
            self.declared_payload.owner == "plain"
            and self.identity.program_source not in {"general", "quality"}
        ):
            raise ValueError("plain payload identity must belong to an unconstrained source")
        if self.identity.program_source == "quality" and self.source != "quality":
            raise ValueError("quality program payloads cannot use general fallback text")
        if (
            self.declared_payload.owner == "plain"
            and (
                self.declared_payload.token_span.start != 0
                or self.declared_payload.token_span.end
                != self.declared_payload.fallback_text.count(" ") + 1
            )
        ):
            raise ValueError("a plain payload must cover the whole candidate")
        if (
            self.declared_payload.text_policy == "quality_required"
            and self.source != "quality"
        ):
            raise ValueError("quality-required payload text must come from quality")
        if self.source == "quality":
            if self.quality_outcome is None:
                raise ValueError("quality payload text requires a quality outcome")
            if self.quality_outcome.status != "success":
                raise ValueError("quality payload text requires a successful outcome")
            if self.quality_token_span is not None:
                self._validate_quality_projection()
            elif self.identity.program_source == "quality":
                raise ValueError("quality program payloads require a Q0 token projection")
            elif self.quality_outcome.text != self.text:
                raise ValueError(
                    "quality payload text differs from its quality outcome"
                )
            if self.fallback_reason is not None:
                raise ValueError("quality payload text cannot have a fallback reason")
            if self.fallback_disposition is not None:
                raise ValueError(
                    "quality payload text cannot have a fallback disposition"
                )
        else:
            if self.quality_token_span is not None:
                raise ValueError("only quality payloads may project Q0 tokens")
            if self.text != self.declared_payload.fallback_text:
                raise ValueError(
                    "general-fallback payload text must equal its declared fallback"
                )
            if self.fallback_reason is None:
                raise ValueError(
                    "general-fallback payload text requires a fallback reason"
                )
            if self.fallback_disposition is None:
                raise ValueError(
                    "general-fallback payload text needs a typed disposition"
                )
            validate_payload_fallback_pair(
                self.fallback_reason,
                self.fallback_disposition,
            )

        outcome = self.quality_outcome
        if outcome is not None:
            if outcome.utterance_id != self.identity.utterance_id:
                raise ValueError(
                    "payload quality outcome belongs to another utterance"
                )
            owner = self.declared_payload.owner
            expected_purpose = (
                "whole_utterance"
                if owner == "plain" or self.quality_token_span is not None
                else "explicit_payload"
            )
            if outcome.purpose != expected_purpose:
                raise ValueError(
                    "payload quality purpose disagrees with its declared owner"
                )
            if self.source == "quality":
                expected_uses = (
                    {"whole_utterance_candidate"}
                    if self.quality_token_span is not None
                    else {"fast_plain_payload", "whole_utterance_candidate"}
                    if owner == "plain"
                    else {"timely_quality_payload"}
                )
                if outcome.use not in expected_uses:
                    raise ValueError(
                        "payload quality use disagrees with its declared owner"
                    )
            elif outcome.use != "general_fallback":
                raise ValueError(
                    "general-fallback payload needs a general-fallback quality outcome"
                )
            if (
                self.source == "general_fallback"
                and outcome.text is not None
                and outcome.text != self.text
            ):
                raise ValueError(
                    "general-fallback text differs from its quality outcome"
                )
            if (
                self.source == "general_fallback"
                and outcome.fallback_reason != self.fallback_reason
            ):
                raise ValueError(
                    "payload and quality outcome fallback reasons differ"
                )
            if (
                self.source == "general_fallback"
                and outcome.fallback_disposition != self.fallback_disposition
            ):
                raise ValueError(
                    "payload and quality outcome fallback dispositions differ"
                )

    def _validate_quality_projection(self) -> None:
        # A Q0 argument is a text slice, not a second decode or an inferred audio span.
        span = self.quality_token_span
        outcome = self.quality_outcome
        if not isinstance(span, TokenSpan) or outcome is None or outcome.text is None:
            raise ValueError("Q0 projection requires a token span and recognized text")
        if (
            self.identity.program_source != "quality"
            or self.identity.candidate_id != candidate_id(self.identity.utterance_id, "quality")
            or span != self.declared_payload.token_span
        ):
            raise ValueError("Q0 projection differs from the declared quality candidate")
        if (
            self.declared_payload.payload_word_span is not None
            or self.declared_payload.recognizer_input_span is not None
        ):
            raise ValueError("Q0 token projections cannot carry payload audio timing")
        tokens = outcome.text.split(" ")
        # HQ owns the entire phrase when the dispute resolves to plain dictation.
        expected_minimum = 0 if self.declared_payload.owner == "plain" else 1
        if span.start < expected_minimum or span.end != len(tokens):
            raise ValueError("Q0 projection must cover exactly the declared terminal argument")
        if (
            self.text != " ".join(tokens[span.start:span.end])
            or self.text != self.declared_payload.fallback_text
        ):
            raise ValueError("Q0 projection text differs from its declared token range")

    @property
    def positional_case_candidate(self) -> RecognitionPositionalCaseCandidate | None:
        # Prefix capitalization belongs to the command, not its projected argument.
        outcome = self.quality_outcome
        trace = None if outcome is None else outcome.provider_text_trace
        candidate = None if trace is None or self.source != "quality" else trace.positional_case_candidate
        span = self.quality_token_span
        if candidate is None or span is None:
            return candidate
        if not span.start <= candidate.token_index < span.end:
            return None
        return replace(candidate, token_index=candidate.token_index - span.start)


def project_quality_payload(
    program: UtteranceProgram,
    outcome: QualityRecognitionOutcome,
) -> PayloadRecognition:
    """Bind a selected Q0 program's argument without re-decoding or borrowing timing."""

    payload = program.payload
    if payload is None or program.source != "quality" or outcome.text is None:
        raise ValueError("Q0 projection requires a quality program with an argument")
    tokens = outcome.text.split(" ")
    if tuple(token.casefold() for token in tokens) != program.normalized_tokens:
        raise ValueError("Q0 projection and selected program tokens differ")
    return PayloadRecognition(
        text=" ".join(tokens[payload.token_span.start:payload.token_span.end]),
        source="quality",
        quality_outcome=outcome,
        declared_payload=payload,
        identity=program.identity,
        quality_token_span=payload.token_span,
    )


@dataclass(frozen=True)
class UnavailablePayload:
    """A quality-required declared payload for which no text was selected."""

    declared_payload: DeclaredPayload
    fallback_reason: PayloadFallbackReason
    quality_outcome: QualityRecognitionOutcome | None
    fallback_disposition: PayloadFallbackDisposition | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.declared_payload, DeclaredPayload):
            raise TypeError("declared_payload must be a DeclaredPayload")
        if self.declared_payload.text_policy != "quality_required":
            raise ValueError("unavailable payloads require a quality-required policy")
        validate_payload_fallback_pair(
            self.fallback_reason,
            self.fallback_disposition,
        )
        if self.quality_outcome is not None:
            if self.quality_outcome.purpose != "explicit_payload":
                raise ValueError("unavailable payload quality must be explicit-payload work")
            if self.quality_outcome.use != "quality_required_unavailable":
                raise ValueError(
                    "unavailable payload quality must report required unavailability"
                )
            if self.quality_outcome.text is not None:
                raise ValueError("an unavailable payload cannot expose selected text")
            if self.quality_outcome.fallback_reason != self.fallback_reason:
                raise ValueError(
                    "unavailable payload and quality outcome reasons differ"
                )
            if (
                self.quality_outcome.fallback_disposition
                != self.fallback_disposition
            ):
                raise ValueError(
                    "unavailable payload and quality outcome dispositions differ"
                )


PayloadSelection: TypeAlias = PayloadRecognition | UnavailablePayload


def resolve_payload_boundary(
    program: UtteranceProgram,
    audio: CanonicalUtteranceAudio,
    *,
    lead_in_ms: int = 80,
    max_lead_in_ms: int = 150,
) -> PayloadBoundaryResult:
    """Bind one D4a payload declaration to its selected candidate's PCM.

    No transcript, timing, or sample coordinate from another candidate is
    accepted.  Invalid evidence remains a deterministic general fallback.
    """

    if not isinstance(program, UtteranceProgram):
        raise TypeError("program must be an UtteranceProgram")
    if not isinstance(audio, CanonicalUtteranceAudio):
        raise TypeError("audio must be CanonicalUtteranceAudio")
    _validate_milliseconds(lead_in_ms, "lead_in_ms")
    _validate_milliseconds(max_lead_in_ms, "max_lead_in_ms")
    if lead_in_ms > max_lead_in_ms:
        raise ValueError("payload lead-in exceeds the reviewed maximum")

    payload = program.payload
    if payload is None:
        raise ValueError("program does not declare a payload")
    if audio.utterance_id != program.utterance_id:
        return _failed_boundary(
            payload,
            "invalid_boundary",
            "program and canonical audio utterance ids differ",
        )
    if audio.sample_count <= 0:
        return _failed_boundary(
            payload,
            "invalid_boundary",
            "canonical payload audio is empty",
        )

    if payload.owner == "plain":
        whole = SampleSpan(0, audio.sample_count)
        declared = replace(
            payload,
            payload_word_span=whole,
            recognizer_input_span=whole,
            boundary_status="whole_utterance",
        )
        return PayloadBoundaryResult(declared, None, None, replay_start_sample=0)

    timing = program.candidate_timing
    if timing is None:
        return _failed_boundary(
            payload,
            "timing_unavailable",
            "selected candidate did not publish word timing",
        )
    if not timing.complete:
        reason = timing.unavailable_reason or "unknown"
        return _failed_boundary(
            payload,
            "timing_unavailable",
            f"selected candidate timing is unavailable: {reason}",
        )
    if timing.utterance_id != program.utterance_id or timing.source != program.source:
        return _failed_boundary(
            payload,
            "invalid_boundary",
            "candidate timing provenance differs from the selected program",
        )
    if timing.sample_rate != audio.format.sample_rate:
        return _failed_boundary(
            payload,
            "invalid_boundary",
            "candidate timing sample rate differs from canonical audio",
        )
    if tuple(
        word.normalized_token.casefold() for word in timing.words
    ) != program.normalized_tokens:
        return _failed_boundary(
            payload,
            "invalid_boundary",
            "selected candidate tokens and timed words do not align",
        )
    try:
        timing.validate_audio(audio)
    except (TypeError, ValueError) as exc:
        return _failed_boundary(
            payload,
            "invalid_boundary",
            f"candidate timing is outside canonical audio: {exc}",
        )

    token_span = payload.token_span
    if (
        token_span.start <= 0
        or token_span.end > len(timing.words)
        or token_span.end != len(program.normalized_tokens)
    ):
        return _failed_boundary(
            payload,
            "invalid_boundary",
            "explicit payload token range is not a nonempty trailing range",
        )

    prefix_word = timing.words[token_span.start - 1]
    payload_word = timing.words[token_span.start]
    prefix_end = prefix_word.span.end_sample
    payload_start = payload_word.span.start_sample
    if prefix_end > payload_start:
        return _failed_boundary(
            payload,
            "invalid_boundary",
            "final prefix word overlaps the first payload word",
        )
    if payload_start >= audio.sample_count:
        return _failed_boundary(
            payload,
            "invalid_boundary",
            "payload starts at or beyond the canonical endpoint",
        )

    requested_lead_in = _milliseconds_to_samples(
        min(lead_in_ms, max_lead_in_ms),
        audio.format.sample_rate,
    )
    available_gap = payload_start - prefix_end
    lead_in_samples = min(requested_lead_in, available_gap)
    replay_start = payload_start - lead_in_samples
    if replay_start < prefix_end or replay_start > payload_start:
        return _failed_boundary(
            payload,
            "invalid_boundary",
            "computed replay start crossed the final prefix word",
        )

    payload_span = SampleSpan(payload_start, audio.sample_count)
    recognizer_span = SampleSpan(replay_start, audio.sample_count)
    declared = replace(
        payload,
        payload_word_span=payload_span,
        recognizer_input_span=recognizer_span,
        boundary_status="validated",
    )
    return PayloadBoundaryResult(
        declared,
        None,
        None,
        prefix_end_sample=prefix_end,
        payload_start_sample=payload_start,
        replay_start_sample=replay_start,
        lead_in_samples=lead_in_samples,
    )


compute_payload_boundary = resolve_payload_boundary


def unavailable_payload_boundary(
    payload: DeclaredPayload,
    reason: Literal["timing_unavailable", "invalid_boundary"],
    detail: str,
) -> PayloadBoundaryResult:
    """Create a span-free boundary result when canonical audio is unavailable."""

    return _failed_boundary(payload, reason, detail)


def _failed_boundary(
    payload: DeclaredPayload,
    reason: Literal["timing_unavailable", "invalid_boundary"],
    detail: str,
) -> PayloadBoundaryResult:
    declared = replace(
        payload,
        payload_word_span=None,
        recognizer_input_span=None,
        boundary_status=reason,
    )
    return PayloadBoundaryResult(declared, reason, detail)


def _milliseconds_to_samples(milliseconds: int, sample_rate: int) -> int:
    # Integer half-up rounding keeps this coordinate on the canonical timeline.
    return (sample_rate * milliseconds + 500) // 1000


def _validate_milliseconds(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"payload {name} must be an integer")
    if value <= 0:
        raise ValueError(f"payload {name} must be positive")


__all__ = [
    "PayloadBoundaryResult",
    "PayloadRecognition",
    "PayloadRecognitionSource",
    "PayloadSelection",
    "UnavailablePayload",
    "compute_payload_boundary",
    "project_quality_payload",
    "resolve_payload_boundary",
    "unavailable_payload_boundary",
]
