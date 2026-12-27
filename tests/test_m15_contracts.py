# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, cast

import pytest

from voice_muffin.audio.spans import SampleSpan
from voice_muffin.commands.model import (
    DeclaredPayload,
    ProgramExecutionIdentity,
    TokenSpan,
)
from voice_muffin.commands.resolver import CommandResolver
from voice_muffin.context.model import (
    ContextCaptureReceipt,
    ContextSnapshot,
    VoiceMuffinContext,
)
from voice_muffin.core.config import DebugConfig, EndpointingConfig, load_config
from voice_muffin.core.events import AudioFormat, SpeechEnd
from voice_muffin.devtools.output import UtteranceDebugWriter
from voice_muffin.directives.model import DirectiveStep
from voice_muffin.platform.base import CaptureGroup
from voice_muffin.recognition.model import (
    RecognitionCandidate,
    RecognizerProfile,
    successful_recognition_outcome,
)
from voice_muffin.recognition.payload import PayloadRecognition
from voice_muffin.recognition.quality import (
    QualityAdapterResult,
    QualityRecognitionOutcome,
)
from voice_muffin.recognition.quality_manager import QualityRecognitionTicket
from voice_muffin.runtime.mixed_text import MixedTextHandoff


def test_recognition_publication_is_the_only_text_canonicalization_boundary() -> None:
    outcome = successful_recognition_outcome(
        "utt",
        RecognizerProfile(),
        "  hello \t world  ",
    )
    candidate = outcome.candidates[0]

    assert candidate.text == "hello world"
    assert candidate.tokens == ("hello", "world")
    assert QualityAdapterResult("success", "  quality \n text ").text == (
        "quality text"
    )

    with pytest.raises(ValueError, match="canonical"):
        RecognitionCandidate(
            source="general",
            text=" hello  world ",
            tokens=("hello", "world"),
        )
    with pytest.raises(ValueError, match="canonical"):
        replace(plain_payload(), text=" hello  world ")
    with pytest.raises(ValueError, match="canonical"):
        DeclaredPayload(
            owner="plain",
            slot_name=None,
            token_span=TokenSpan(0, 2),
            fallback_text=" hello  world ",
        )
    ticket = QualityRecognitionTicket(
        "utt",
        "whole_utterance",
        None,
        created_monotonic=1.0,
        monotonic=lambda: 2.0,
    )
    ticket.publish_endpoint(3.0, 160)
    with pytest.raises(ValueError, match="canonical"):
        ticket.record_failure_or_result(
            "success",
            text=" quality  text ",
            completed_monotonic=1.5,
        )
    with pytest.raises(ValueError, match="inconsistent"):
        ticket.record_failure_or_result(
            "cancelled",
            fallback_reason="provider_unavailable",
            fallback_disposition="decoder_busy",
            completed_monotonic=1.5,
        )


def test_quality_fallback_disposition_is_typed_and_reason_consistent() -> None:
    base = quality_outcome("fallback")
    general_fallback = replace(
        base,
        status="cancelled",
        use="general_fallback",
        fallback_reason="q0_not_releasable",
        fallback_disposition="quarantined",
    )

    assert general_fallback.fallback_disposition == "quarantined"
    with pytest.raises(ValueError, match="present together"):
        replace(general_fallback, fallback_disposition=None)
    with pytest.raises(ValueError, match="inconsistent"):
        replace(general_fallback, fallback_disposition="provider_absent")
    with pytest.raises(ValueError, match="cannot report successful"):
        replace(general_fallback, status="success")
    with pytest.raises(ValueError, match="inconsistent"):
        replace(
            plain_payload(),
            fallback_reason="q0_not_releasable",
            fallback_disposition="provider_absent",
        )
    with pytest.raises(ValueError, match="inconsistent"):
        replace(
            plain_payload(),
            fallback_disposition=cast(Any, "unbounded_detail_string"),
        )

    ticket = QualityRecognitionTicket(
        "utt",
        "whole_utterance",
        None,
        created_monotonic=1.0,
        monotonic=lambda: 2.0,
    )
    ticket.publish_endpoint(3.0, 160)
    assert ticket.record_failure_or_result(
        "cancelled",
        fallback_reason="q0_not_releasable",
        fallback_disposition="decoder_busy",
        completed_monotonic=1.5,
    )
    selected = ticket.select_plain_payload("fallback")

    assert selected.fallback_reason == "q0_not_releasable"
    assert selected.fallback_disposition == "decoder_busy"


def test_plain_payload_requires_whole_candidate_span_and_unconstrained_identity() -> None:
    declared = DeclaredPayload(
        owner="plain",
        slot_name=None,
        token_span=TokenSpan(0, 1),
        fallback_text="hello world",
    )
    with pytest.raises(ValueError, match="whole candidate"):
        PayloadRecognition(
            text="hello world",
            source="general_fallback",
            quality_outcome=None,
            declared_payload=declared,
            fallback_reason="provider_unavailable",
            identity=identity(),
            fallback_disposition="provider_absent",
        )

    bias_identity = replace(identity(), program_source="command_bias")
    with pytest.raises(ValueError, match="unconstrained source"):
        replace(plain_payload(), identity=bias_identity)


def test_program_identity_object_survives_immutable_program_refinement() -> None:
    resolution = CommandResolver(()).resolve_program(
        RecognitionCandidate(
            source="general",
            text="hello world",
            tokens=("hello", "world"),
        ),
        "utt",
        ContextSnapshot(
            snapshot_id="ctx",
            utterance_id="utt",
            environment_generation=1,
        ),
    )
    program = resolution.program
    assert program is not None

    refined = replace(program, payload=program.payload)

    assert refined.identity is program.identity


def test_widened_handoff_accepts_all_four_m15_shapes() -> None:
    selected_identity = identity()
    context, receipt = endpoint_evidence()
    persistent = directive(0, "all_caps_on", "persistent")
    one_shot = directive(1, "no_space", "one_shot")

    plain = MixedTextHandoff(
        identity=selected_identity,
        endpoint_context=context,
        endpoint_capture=receipt,
        payload=plain_payload(selected_identity),
    )
    directive_only = MixedTextHandoff(
        identity=selected_identity,
        endpoint_context=context,
        endpoint_capture=receipt,
        directives=(persistent, one_shot),
    )
    directive_payload = MixedTextHandoff(
        identity=selected_identity,
        endpoint_context=context,
        endpoint_capture=receipt,
        directives=(persistent,),
        payload=directive_prefix_payload(selected_identity),
    )
    persistent_failure = MixedTextHandoff(
        identity=selected_identity,
        endpoint_context=context,
        endpoint_capture=receipt,
        directives=(persistent,),
        handoff_kind="persistent_after_payload_failure",
    )

    assert plain.directives == ()
    assert directive_only.payload is None
    assert directive_payload.payload is not None
    assert persistent_failure.handoff_kind == "persistent_after_payload_failure"


@pytest.mark.parametrize(
    "changes, error",
    [
        ({}, "needs directives or a plain payload"),
        ({"payload": "directive"}, "require directives"),
        ({"directives": "persistent", "payload": "plain"}, "cannot contain directives"),
        (
            {"kind": "persistent_after_payload_failure", "payload": "plain"},
            "cannot include a payload",
        ),
        (
            {"kind": "persistent_after_payload_failure", "directives": "one_shot"},
            "only persistent directives",
        ),
    ],
)
def test_widened_handoff_rejects_invalid_shape_families(
    changes: dict[str, str],
    error: str,
) -> None:
    selected_identity = identity()
    context, receipt = endpoint_evidence()
    values: dict[str, Any] = {
        "identity": selected_identity,
        "endpoint_context": context,
        "endpoint_capture": receipt,
    }
    if changes.get("directives") == "persistent":
        values["directives"] = (directive(0, "all_caps_on", "persistent"),)
    elif changes.get("directives") == "one_shot":
        values["directives"] = (directive(0, "no_space", "one_shot"),)
    if changes.get("payload") == "plain":
        values["payload"] = plain_payload(selected_identity)
    elif changes.get("payload") == "directive":
        values["payload"] = directive_prefix_payload(selected_identity)
    if "kind" in changes:
        values["handoff_kind"] = changes["kind"]

    with pytest.raises(ValueError, match=error):
        MixedTextHandoff(**values)


def test_handoff_requires_the_carried_identity_object_and_capture_receipt() -> None:
    selected_identity = identity()
    equal_but_distinct = replace(selected_identity)
    context, receipt = endpoint_evidence()

    with pytest.raises(ValueError, match="selected identity object"):
        MixedTextHandoff(
            identity=selected_identity,
            endpoint_context=context,
            endpoint_capture=receipt,
            payload=plain_payload(equal_but_distinct),
        )
    with pytest.raises(ValueError, match="capture receipt"):
        MixedTextHandoff(
            identity=selected_identity,
            endpoint_context=context,
            endpoint_capture=replace(receipt, environment_generation=2),
            payload=plain_payload(selected_identity),
        )
    with pytest.raises(TypeError, match="immutable tuple"):
        MixedTextHandoff(
            identity=selected_identity,
            endpoint_context=context,
            endpoint_capture=receipt,
            directives=cast(Any, [directive(0, "all_caps_on", "persistent")]),
        )
    with pytest.raises(ValueError, match="obtained groups"):
        replace(
            receipt,
            requested_groups=frozenset(),
            obtained_groups=frozenset({CaptureGroup.TEXT}),
        )


def test_quality_payload_identity_purpose_use_and_text_are_validated() -> None:
    selected_identity = identity()
    declared = DeclaredPayload(
        owner="plain",
        slot_name=None,
        token_span=TokenSpan(0, 2),
        fallback_text="general words",
    )
    quality = quality_outcome("quality words")

    payload = PayloadRecognition(
        text="quality words",
        source="quality",
        quality_outcome=quality,
        declared_payload=declared,
        identity=selected_identity,
    )
    assert payload.quality_outcome is quality

    with pytest.raises(ValueError, match="differs"):
        replace(payload, text="different words")
    with pytest.raises(ValueError, match="purpose"):
        replace(
            payload,
            quality_outcome=replace(
                quality,
                purpose="explicit_payload",
                use="timely_quality_payload",
            ),
        )
    with pytest.raises(ValueError, match="utterance"):
        replace(
            payload,
            quality_outcome=replace(quality, utterance_id="other"),
        )
    mismatched_fallback = replace(
        quality_outcome("different fallback"),
        status="cancelled",
        use="general_fallback",
        fallback_reason="cancelled",
        fallback_disposition="cancelled_before_selection",
    )
    with pytest.raises(ValueError, match="differs"):
        replace(
            plain_payload(),
            quality_outcome=mismatched_fallback,
            fallback_reason="cancelled",
            fallback_disposition="cancelled_before_selection",
        )


def test_recognition_strategy_has_one_fixed_value_and_legacy_alias() -> None:
    context = VoiceMuffinContext()

    assert context.recognition_strategy == "mixed"
    assert context.voice_mode == "mixed"
    with pytest.raises(ValueError, match="single supported value"):
        VoiceMuffinContext(recognition_strategy=cast(Any, "command"))


def test_audio_persistence_requires_its_independent_default_off_grant(
    tmp_path,
) -> None:  # type: ignore[no-untyped-def]
    defaults = DebugConfig()
    assert defaults.allow_sensitive_transcript_text
    assert not defaults.save_stream_wav
    assert not defaults.save_utterance_wavs
    assert not defaults.allow_sensitive_audio_persistence
    # Diagnostic-first local text is a current project contract, not cosmetic tuning.
    assert load_config().debug.allow_sensitive_transcript_text

    with pytest.raises(ValueError, match="audio saving requires"):
        DebugConfig(save_utterance_wavs=True)
    with pytest.raises(ValueError, match="audio saving requires"):
        DebugConfig(
            save_stream_wav=True,
            allow_sensitive_transcript_text=True,
        )
    enabled = DebugConfig(
        save_utterance_wavs=True,
        allow_sensitive_audio_persistence=True,
    )
    assert enabled.save_utterance_wavs
    with pytest.raises(ValueError, match="sensitive-audio grant"):
        UtteranceDebugWriter(
            tmp_path / "refused",
            AudioFormat(16000, 1, 2),
            EndpointingConfig(),
            save_utterance_wavs=True,
        )

    writer = UtteranceDebugWriter(
        tmp_path,
        AudioFormat(16000, 1, 2),
        EndpointingConfig(),
    )
    writer.handle(
        SpeechEnd(
            "private",
            1.0,
            1.1,
            b"\0" * 320,
            AudioFormat(16000, 1, 2),
            "end_silence",
        )
    )
    assert not (tmp_path / "utterances" / "private.wav").exists()
    metadata = json.loads(
        (tmp_path / "utterances" / "private.json").read_text(encoding="utf-8")
    )
    assert metadata["wav"] is None


def identity() -> ProgramExecutionIdentity:
    return ProgramExecutionIdentity(
        utterance_id="utt",
        program_id="utt:program:general:candidate:plain",
        candidate_id="candidate",
        program_source="general",
        endpoint_context_id="ctx",
        endpoint_generation=1,
    )


def endpoint_evidence() -> tuple[ContextSnapshot, ContextCaptureReceipt]:
    requested = frozenset({CaptureGroup.WINDOWS})
    context = ContextSnapshot(
        snapshot_id="ctx",
        utterance_id="utt",
        environment_generation=1,
    )
    receipt = ContextCaptureReceipt(
        snapshot_id="ctx",
        environment_generation=1,
        requested_groups=requested,
        obtained_groups=requested,
        foreground_consistent=True,
        active_window=None,
    )
    return context, receipt


def plain_payload(
    selected_identity: ProgramExecutionIdentity | None = None,
) -> PayloadRecognition:
    return PayloadRecognition(
        text="hello world",
        source="general_fallback",
        quality_outcome=None,
        declared_payload=DeclaredPayload(
            owner="plain",
            slot_name=None,
            token_span=TokenSpan(0, 2),
            fallback_text="hello world",
        ),
        fallback_reason="provider_unavailable",
        identity=selected_identity or identity(),
        fallback_disposition="provider_absent",
    )


def directive_prefix_payload(
    selected_identity: ProgramExecutionIdentity,
) -> PayloadRecognition:
    return PayloadRecognition(
        text="hello world",
        source="general_fallback",
        quality_outcome=None,
        declared_payload=DeclaredPayload(
            owner="directive_prefix",
            slot_name=None,
            token_span=TokenSpan(2, 4),
            fallback_text="hello world",
        ),
        fallback_reason="provider_unavailable",
        identity=selected_identity,
        fallback_disposition="provider_absent",
    )


def directive(
    index: int,
    directive_id: str,
    lifetime: str,
) -> DirectiveStep:
    return DirectiveStep(
        index=index,
        token_span=TokenSpan(index * 2, index * 2 + 2),
        directive_id=directive_id,
        axis="capitalization" if directive_id == "all_caps_on" else "spacing",
        lifetime=cast(Any, lifetime),
    )


def quality_outcome(text: str) -> QualityRecognitionOutcome:
    return QualityRecognitionOutcome(
        utterance_id="utt",
        quality_session_id="quality",
        provider_id="provider",
        model_id="model",
        purpose="whole_utterance",
        status="success",
        canonical_audio_span=SampleSpan(0, 160),
        text=text,
        use="fast_plain_payload",
        started_monotonic=1.0,
        completed_monotonic=1.1,
        decode_duration_ms=1.0,
        decode_duration_known=True,
    )
