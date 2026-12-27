# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Protocol, TypeAlias

from voice_muffin.audio.spans import SampleSpan
from voice_muffin.recognition.model import (
    RecognitionTextTrace,
    RecognizerProfile,
    canonicalize_recognition_text,
    is_canonical_recognition_text,
)

QualityTransport: TypeAlias = Literal["local", "remote"]
QualityPurpose: TypeAlias = Literal["whole_utterance", "explicit_payload"]
QualityAdapterStatus: TypeAlias = Literal["success", "no_text", "provider_error"]
QualityStatus: TypeAlias = Literal[
    "success",
    "no_text",
    "disabled",
    "not_permitted",
    "overflow",
    "deadline_exceeded",
    "cancelled",
    "provider_error",
    "stopped",
]
QualityUse: TypeAlias = Literal[
    "whole_utterance_candidate",
    "fast_plain_payload",
    "timely_quality_payload",
    "general_fallback",
    "quality_required_unavailable",
    "revision_eligible",
    "discarded_q0",
    "discarded_because_payload",
]
PayloadFallbackReason: TypeAlias = Literal[
    "timing_unavailable",
    "invalid_boundary",
    "provider_unavailable",
    "q0_not_releasable",
    "quality_overflow",
    "quality_no_text",
    "quality_deadline",
    "quality_error",
    "quality_not_formatting",
    "cancelled",
]
PayloadFallbackDisposition: TypeAlias = Literal[
    "provider_absent",
    "ticket_unavailable",
    "decoder_busy",
    "quarantined",
    "late_suppressed",
    "boundary_unavailable",
    "selection_error",
    "cancelled_before_selection",
]


@dataclass(frozen=True)
class QualityProviderInfo:
    provider_id: str
    model_id: str
    transport: QualityTransport
    supports_streaming: bool
    supports_cancel: bool
    supports_replay: bool
    emits_cased_text: bool
    # Where decoding runs, for timing diagnostics only; None when unknown.
    device: str | None = None
    compute_type: str | None = None

    def __post_init__(self) -> None:
        for name in ("provider_id", "model_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"quality provider {name} must not be empty")
        for name in ("device", "compute_type"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"quality provider {name} must be nonempty text or None")
        if self.transport not in {"local", "remote"}:
            raise ValueError("quality provider transport must be local or remote")
        for name in (
            "supports_streaming",
            "supports_cancel",
            "supports_replay",
            "emits_cased_text",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"quality provider {name} must be a boolean")


@dataclass(frozen=True)
class QualityAdapterResult:
    """Engine-neutral terminal result produced by one disposable decoder."""

    status: QualityAdapterStatus
    text: str = ""
    detail: str | None = None
    raw_text: str | None = None
    text_trace: RecognitionTextTrace | None = None

    def __post_init__(self) -> None:
        if self.status not in {"success", "no_text", "provider_error"}:
            raise ValueError(f"unsupported quality adapter status: {self.status!r}")
        if not isinstance(self.text, str):
            raise TypeError("quality adapter text must be a string")
        if self.raw_text is not None and not isinstance(self.raw_text, str):
            raise TypeError("quality adapter raw_text must be a string or None")
        trace = self.text_trace
        if trace is not None:
            if not isinstance(trace, RecognitionTextTrace) or trace.redacted:
                raise TypeError(
                    "quality adapter text_trace must be an unredacted recognition trace"
                )
            if self.status != "success":
                raise ValueError(
                    "a failed quality adapter result cannot carry a text trace"
                )
            if self.text != trace.published_text:
                raise ValueError(
                    "quality adapter text differs from its published trace stage"
                )
            if self.raw_text not in {None, trace.raw_text}:
                raise ValueError(
                    "quality adapter raw text differs from its trace"
                )
            object.__setattr__(self, "raw_text", trace.raw_text)
            normalized = self.text
        else:
            raw_text = self.text if self.raw_text is None else self.raw_text
            normalized = canonicalize_recognition_text(self.text)
            if canonicalize_recognition_text(raw_text) != normalized:
                raise ValueError(
                    "quality adapter raw text does not produce its canonical text"
                )
            object.__setattr__(self, "raw_text", raw_text)
            object.__setattr__(self, "text", normalized)
        if self.status == "success" and not normalized:
            raise ValueError("a successful quality adapter result needs text")
        if self.status != "success" and normalized:
            raise ValueError("a failed quality adapter result cannot expose text")


class QualityRecognitionSession(Protocol):
    """Disposable decoder state owned by the quality worker."""

    @property
    def session_id(self) -> str: ...

    def accept_audio(self, pcm: bytes) -> None: ...

    def finish(self) -> QualityAdapterResult: ...

    def cancel(self) -> None: ...

    def close(self) -> None: ...


class QualityRecognitionProvider(Protocol):
    """One resident engine/model resource shared by disposable sessions."""

    @property
    def info(self) -> QualityProviderInfo: ...

    def start_session(
        self,
        *,
        utterance_id: str,
        purpose: QualityPurpose,
        profile: RecognizerProfile,
        origin_sample: int,
    ) -> QualityRecognitionSession: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class QualityRecognitionOutcome:
    """One provenance-rich Q0 or Qpayload terminal disposition."""

    utterance_id: str
    quality_session_id: str | None
    provider_id: str | None
    model_id: str | None
    purpose: QualityPurpose
    status: QualityStatus
    canonical_audio_span: SampleSpan | None
    text: str | None
    use: QualityUse
    started_monotonic: float | None
    completed_monotonic: float | None
    decode_duration_ms: float
    decode_duration_known: bool
    detail: str | None = None
    generation: int = 0
    replayed_sample_count: int = 0
    live_sample_count: int = 0
    handoff_sample: int | None = None
    fallback_reason: PayloadFallbackReason | None = None
    fallback_disposition: PayloadFallbackDisposition | None = None
    provider_text_trace: RecognitionTextTrace | None = None
    # Handshake stamps on the ticket's monotonic clock: routing asked for the
    # whole phrase, then the worker began finish(). None when never reached.
    finish_requested_monotonic: float | None = None
    finish_started_monotonic: float | None = None
    casing_repair_ms: float | None = None
    device: str | None = None
    compute_type: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.utterance_id, str) or not self.utterance_id:
            raise ValueError("quality outcome utterance_id must not be empty")
        if self.purpose not in {"whole_utterance", "explicit_payload"}:
            raise ValueError(f"unsupported quality purpose: {self.purpose!r}")
        if self.status not in {
            "success",
            "no_text",
            "disabled",
            "not_permitted",
            "overflow",
            "deadline_exceeded",
            "cancelled",
            "provider_error",
            "stopped",
        }:
            raise ValueError(f"unsupported quality status: {self.status!r}")
        if self.use not in {
            "whole_utterance_candidate",
            "fast_plain_payload",
            "timely_quality_payload",
            "general_fallback",
            "quality_required_unavailable",
            "revision_eligible",
            "discarded_q0",
            "discarded_because_payload",
        }:
            raise ValueError(f"unsupported quality use: {self.use!r}")
        if self.canonical_audio_span is not None and not isinstance(
            self.canonical_audio_span, SampleSpan
        ):
            raise TypeError("canonical_audio_span must be a SampleSpan or None")
        if self.text is not None:
            if not isinstance(self.text, str):
                raise TypeError("quality outcome text must be a string or None")
            if not is_canonical_recognition_text(self.text):
                raise ValueError(
                    "quality outcome text must be nonempty canonical recognition text"
                )
        if self.provider_text_trace is not None:
            if (
                not isinstance(self.provider_text_trace, RecognitionTextTrace)
                or self.provider_text_trace.redacted
            ):
                raise TypeError(
                    "quality provider trace must be an unredacted recognition trace"
                )
            if (
                self.status == "success"
                and self.use in {
                    "whole_utterance_candidate", "fast_plain_payload", "timely_quality_payload"
                }
                and self.text != self.provider_text_trace.published_text
            ):
                raise ValueError(
                    "selected quality text differs from its provider trace"
                )
        if self.use in {
            "whole_utterance_candidate", "fast_plain_payload", "timely_quality_payload"
        }:
            if self.status != "success" or self.text is None:
                raise ValueError("fast quality requires successful nonempty text")
            if self.canonical_audio_span is None:
                raise ValueError("successful quality text needs a canonical audio span")
            expected_purpose: QualityPurpose = (
                "whole_utterance"
                if self.use in {"whole_utterance_candidate", "fast_plain_payload"}
                else "explicit_payload"
            )
            if self.purpose != expected_purpose:
                raise ValueError(
                    "selected quality use disagrees with its recognition purpose"
                )
        elif self.use in {
            "discarded_q0",
            "discarded_because_payload",
            "quality_required_unavailable",
        } and self.text is not None:
            raise ValueError("discarded quality outcomes cannot expose text")
        if self.use == "quality_required_unavailable" and (
            self.purpose != "explicit_payload" or self.status == "success"
        ):
            raise ValueError(
                "required payload unavailability needs failed explicit-payload work"
            )
        if self.use == "general_fallback" and self.status == "success":
            raise ValueError(
                "general fallback cannot report successful quality selection"
            )
        for name in (
            "started_monotonic",
            "completed_monotonic",
            "finish_requested_monotonic",
            "finish_started_monotonic",
            "casing_repair_ms",
        ):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, int | float)
                or isinstance(value, bool)
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"quality outcome {name} must be finite")
        if self.casing_repair_ms is not None and self.casing_repair_ms < 0:
            raise ValueError("quality casing_repair_ms must be non-negative")
        if (
            not isinstance(self.decode_duration_ms, int | float)
            or isinstance(self.decode_duration_ms, bool)
            or not math.isfinite(float(self.decode_duration_ms))
            or self.decode_duration_ms < 0
        ):
            raise ValueError("quality decode_duration_ms must be finite and non-negative")
        if not isinstance(self.decode_duration_known, bool):
            raise TypeError("quality decode_duration_known must be a boolean")
        for name in ("generation", "replayed_sample_count", "live_sample_count"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"quality outcome {name} must be an integer")
            if value < 0:
                raise ValueError(f"quality outcome {name} must be non-negative")
        if self.handoff_sample is not None and (
            not isinstance(self.handoff_sample, int)
            or isinstance(self.handoff_sample, bool)
            or self.handoff_sample < 0
        ):
            raise ValueError("quality outcome handoff_sample must be non-negative")
        validate_payload_fallback_pair(
            self.fallback_reason,
            self.fallback_disposition,
        )
        if (
            self.use in {
                "whole_utterance_candidate", "fast_plain_payload", "timely_quality_payload"
            }
            and self.fallback_reason is not None
        ):
            raise ValueError("successful selected quality cannot have a fallback reason")


_FALLBACK_DISPOSITIONS_BY_REASON: dict[
    PayloadFallbackReason,
    frozenset[PayloadFallbackDisposition],
] = {
    "timing_unavailable": frozenset({"boundary_unavailable"}),
    "invalid_boundary": frozenset({"boundary_unavailable"}),
    "provider_unavailable": frozenset({"provider_absent"}),
    "q0_not_releasable": frozenset(
        {"ticket_unavailable", "decoder_busy", "quarantined"}
    ),
    "quality_overflow": frozenset({"selection_error"}),
    "quality_no_text": frozenset({"selection_error"}),
    "quality_deadline": frozenset({"late_suppressed"}),
    "quality_error": frozenset({"selection_error"}),
    "quality_not_formatting": frozenset({"selection_error"}),
    "cancelled": frozenset({"cancelled_before_selection"}),
}


def validate_payload_fallback_pair(
    reason: PayloadFallbackReason | None,
    disposition: PayloadFallbackDisposition | None,
) -> None:
    """Reject absent, unknown, or inconsistent typed fallback evidence."""

    if (reason is None) != (disposition is None):
        raise ValueError(
            "payload fallback reason and disposition must be present together"
        )
    if reason is None:
        return
    if reason not in _FALLBACK_DISPOSITIONS_BY_REASON:
        raise ValueError(f"unsupported payload fallback reason: {reason!r}")
    if disposition not in _FALLBACK_DISPOSITIONS_BY_REASON[reason]:
        raise ValueError(
            "payload fallback disposition is inconsistent with its reason"
        )


__all__ = [
    "PayloadFallbackDisposition",
    "PayloadFallbackReason",
    "QualityAdapterResult",
    "QualityAdapterStatus",
    "QualityProviderInfo",
    "QualityPurpose",
    "QualityRecognitionOutcome",
    "QualityRecognitionProvider",
    "QualityRecognitionSession",
    "QualityStatus",
    "QualityTransport",
    "QualityUse",
    "validate_payload_fallback_pair",
]
