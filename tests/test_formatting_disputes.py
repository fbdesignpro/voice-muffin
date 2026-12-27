# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
import time
from dataclasses import replace

import pytest
from test_quality_command_fallback import fallback_harness
from test_session_quality import (
    RestartQualityProvider,
    closed_program_specs,
    config,
    drain,
    precedence_explanation,
    precedence_ticket,
    prepare_restart_quality,
    timed_speech_end,
)

from tests.test_execution_observation_m17 import rich_backend
from voice_muffin.commands.model import TokenSpan
from voice_muffin.core.config import SensitiveDebugPolicy
from voice_muffin.devtools.run_commands import _format_event
from voice_muffin.gui.logs import build_gui_log_record, curate_log_card
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.recognition.quality import QualityAdapterResult
from voice_muffin.runtime.events import (
    CommandProgramAdmission,
    FormattingDisputeResolved,
    QualityCommandFallbackResolved,
    QualityRecognitionResolved,
    RecognitionArbitrated,
)
from voice_muffin.runtime.mixed_text import RecordingMixedTextConsumer
from voice_muffin.runtime.session import CommandSession

GENERAL = "no space camp player abilities"
BIAS = "no space cap [unk]"


@pytest.mark.parametrize(
    ("quality_text", "directives", "payload_text", "start"),
    [
        ("no space cap player abilities", ("no_space", "initial_cap_next"), "player abilities", 3),
        (GENERAL, ("no_space",), "camp player abilities", 2),
        ("all caps on player abilities", ("all_caps_on",), "player abilities", 3),
        ("ordinary player abilities", (), "ordinary player abilities", 0),
        ("caps on", ("initial_caps_on",), None, None),
    ],
)
def test_whole_hq_owns_the_complete_formatting_interpretation(
    quality_text, directives, payload_text, start,
) -> None:
    with fallback_harness(quality_text, specs=()) as harness:
        outcome = harness.session.process_speech_end(
            harness.event, precedence_ticket(harness.event, (("general", GENERAL), ("command_bias", BIAS)))
        )
        events = drain(harness.session)

        assert outcome.status == "success"
        assert harness.backend.ops == []
        assert len(harness.consumer.handoffs) == 1
        handoff = harness.consumer.handoffs[0]
        assert tuple(step.directive_id for step in handoff.directives) == directives
        assert handoff.identity.program_source == "quality"
        if payload_text is None:
            assert handoff.payload is None
        else:
            payload = handoff.payload
            assert payload is not None
            assert payload.text == payload_text
            assert payload.quality_token_span == TokenSpan(start, len(quality_text.split()))
            assert payload.quality_outcome.text == quality_text
            assert payload.declared_payload.recognizer_input_span is None
            assert payload.declared_payload.payload_word_span is None
        dispute = next(event for event in events if isinstance(event, FormattingDisputeResolved))
        assert dispute.decision == "quality"
        assert dispute.general_text == GENERAL and dispute.bias_text == BIAS
        assert dispute.quality_text == quality_text
        assert dispute.payload_text == payload_text
        assert dispute.directive_ids == directives
        assert events.index(dispute) < next(
            index for index, event in enumerate(events) if isinstance(event, CommandProgramAdmission)
        )
        assert next(event for event in events if isinstance(event, RecognitionArbitrated)).selected_source == "quality"
        assert not any(isinstance(event, QualityCommandFallbackResolved) for event in events)
        quality_events = [event for event in events if isinstance(event, QualityRecognitionResolved)]
        assert len(quality_events) == 1
        assert quality_events[0].use == "whole_utterance_candidate"
        assert harness.provider.starts == [(harness.event.utterance_id, "whole_utterance", 0)]
        assert harness.manager.ticket_for(harness.event.utterance_id) is None
        assert harness.session.canonical_audio_diagnostics().retained_utterance_count == 0
        explanation = precedence_explanation(events, outcome)
        assert not explanation.to_gui().integrity_messages
        assert "Resolved the formatting dispute" in explanation.render_gui()
        assert "arbitration.formatting_dispute" in explanation.render_detailed()
        assert "formatting_dispute decision=quality" in _format_event(dispute)
        card = curate_log_card(build_gui_log_record(explanation, session_generation=1, ordinal=1))
        quality_section = next(section for section in card.sections if section.section_id == "quality")
        assert any("Resolved the formatting dispute" in line.sentence for line in quality_section.lines)


@pytest.mark.parametrize(
    ("general", "bias"),
    [
        ("ordinary words", "no space [unk]"),
        ("no space cap hello", "no space cap"),
        ("caps on", "caps off"),
    ],
)
def test_hq_handles_plain_directive_and_payload_presence_disputes(general, bias) -> None:
    with fallback_harness("ordinary quality words", specs=()) as harness:
        outcome = harness.session.process_speech_end(
            harness.event, precedence_ticket(harness.event, (("general", general), ("command_bias", bias)))
        )
        assert outcome.status == "success"
        handoff = harness.consumer.handoffs[0]
        assert handoff.directives == ()
        assert handoff.payload.text == "ordinary quality words"
        assert len(harness.provider.starts) == 1


@pytest.mark.parametrize("status", ["no_text", "provider_error"])
def test_failed_hq_uses_general_directives_and_suffix_without_restarting(status) -> None:
    with fallback_harness("unused", specs=(), result=QualityAdapterResult(status)) as harness:
        outcome = harness.session.process_speech_end(
            harness.event, precedence_ticket(harness.event, (("general", GENERAL), ("command_bias", BIAS)))
        )
        assert outcome.status == "success"
        handoff = harness.consumer.handoffs[0]
        assert handoff.identity.program_source == "general"
        assert tuple(step.directive_id for step in handoff.directives) == ("no_space",)
        assert handoff.payload.text == "camp player abilities"
        assert handoff.payload.source == "general_fallback"
        events = drain(harness.session)
        dispute = next(event for event in events if isinstance(event, FormattingDisputeResolved))
        assert dispute.decision == "general_fallback"
        assert dispute.quality_text is None
        assert len(harness.provider.starts) == 1
        assert len([event for event in events if isinstance(event, QualityRecognitionResolved)]) == 1


@pytest.mark.parametrize("general", [GENERAL, "ordinary words", "caps on"])
def test_disabled_hq_uses_complete_general_interpretation(general) -> None:
    consumer = RecordingMixedTextConsumer()
    backend = DryRunBackend()
    session = CommandSession(config(), (), backend, mixed_text_consumer=consumer)
    event = timed_speech_end("disabled")
    outcome = session.process_speech_end(
        event, precedence_ticket(event, (("general", general), ("command_bias", BIAS)))
    )
    assert outcome.status == "success"
    assert backend.ops == []
    handoff = consumer.handoffs[0]
    assert handoff.identity.program_source == "general"
    dispute = next(value for value in drain(session) if isinstance(value, FormattingDisputeResolved))
    assert dispute.decision == "general_fallback"
    assert dispute.reason == "provider_unavailable"
    assert "Used general recognition" in precedence_explanation([dispute], outcome).render_gui()


def test_hq_cannot_turn_a_formatting_dispute_into_an_executable_command() -> None:
    with fallback_harness("up two", specs=closed_program_specs()) as harness:
        outcome = harness.session.process_speech_end(
            harness.event, precedence_ticket(harness.event, (("general", GENERAL), ("command_bias", BIAS)))
        )
        assert outcome.status == "success"
        assert harness.backend.ops == []
        assert harness.consumer.handoffs[0].payload.text == "camp player abilities"
        dispute = next(value for value in drain(harness.session) if isinstance(value, FormattingDisputeResolved))
        assert dispute.decision == "general_fallback"
        assert dispute.reason == "quality_not_formatting"


def test_disputed_programs_with_executable_commands_remain_rejected() -> None:
    with fallback_harness("caps on hello", specs=closed_program_specs()) as harness:
        outcome = harness.session.process_speech_end(
            harness.event, precedence_ticket(harness.event, (
                ("general", "up two " + GENERAL), ("command_bias", "up two " + BIAS),
            ))
        )
        assert outcome.status == "rejected"
        assert outcome.primary_failure_reason == "recognition_ambiguous"
        assert harness.backend.ops == []
        assert harness.consumer.handoffs == ()
        events = drain(harness.session)
        assert not any(isinstance(value, FormattingDisputeResolved) for value in events)
        assert next(value for value in events if isinstance(value, QualityRecognitionResolved)).use == "discarded_q0"


@pytest.mark.parametrize("invalidation", ["stop", "generation"])
def test_context_invalidated_while_hq_finishes_prevents_all_effects(invalidation, monkeypatch) -> None:
    with fallback_harness("caps on hello", specs=()) as harness:
        original = harness.manager.select_whole_utterance

        def select(*args):
            assert harness.consumer.handoffs == ()
            result = original(*args)
            if invalidation == "stop":
                harness.session._stop_requested.set()
            else:
                harness.session._generation.increment("test-formatting-dispute")
            return result

        monkeypatch.setattr(harness.manager, "select_whole_utterance", select)
        outcome = harness.session.process_speech_end(
            harness.event, precedence_ticket(harness.event, (("general", GENERAL), ("command_bias", BIAS)))
        )
        assert outcome.status != "success"
        assert harness.backend.ops == []
        assert harness.consumer.handoffs == ()
        dispute = next(value for value in drain(harness.session) if isinstance(value, FormattingDisputeResolved))
        assert dispute.decision == "aborted"


def test_agreeing_directives_keep_the_existing_payload_route() -> None:
    with fallback_harness("no space cap player abilities", specs=()) as harness:
        harness.provider.results.append(QualityAdapterResult("success", "player abilities"))
        outcome = harness.session.process_speech_end(
            harness.event, precedence_ticket(harness.event, (
                ("general", "no space cap player abilities"), ("command_bias", BIAS),
            ))
        )
        assert outcome.status == "success"
        assert harness.consumer.handoffs[0].identity.program_source == "general"
        assert not any(isinstance(value, FormattingDisputeResolved) for value in drain(harness.session))
        assert [purpose for _, purpose, _ in harness.provider.starts] == ["whole_utterance", "explicit_payload"]


def test_hq_deadline_falls_back_once_and_late_text_cannot_change_the_result() -> None:
    release = threading.Event()
    started = threading.Event()

    class BlockingProvider(RestartQualityProvider):
        def start_session(self, **kwargs):
            value = super().start_session(**kwargs)
            value.finish_release = release
            value.finish_started = started
            return value

    event = timed_speech_end("formatting-deadline")
    provider = BlockingProvider((QualityAdapterResult("success", "caps on late words"),))
    manager = prepare_restart_quality(
        event,
        provider,
        fast_finalize_timeout_ms=100,
        # The deadline runs from SpeechEnd, and HQ's finish is only requested
        # once the dispute is reached. On a busy runner 100 ms of real time
        # had already passed by then, so the fallback happened before the
        # decode started. This clock passes the deadline only once it has.
        monotonic=lambda: (
            event.ended_at_monotonic + 1.0
            if started.is_set()
            else event.ended_at_monotonic
        ),
    )
    consumer = RecordingMixedTextConsumer()
    backend = DryRunBackend()
    session = CommandSession(config(), (), backend, mixed_text_consumer=consumer, quality_manager=manager)
    try:
        outcome = session.process_speech_end(
            event, precedence_ticket(event, (("general", GENERAL), ("command_bias", BIAS)))
        )
        assert outcome.status == "success"
        assert started.is_set()
        assert len(consumer.handoffs) == 1
        assert consumer.handoffs[0].payload.text == "camp player abilities"
        assert consumer.handoffs[0].payload.fallback_reason == "quality_deadline"
        events = drain(session)
        assert next(value for value in events if isinstance(value, FormattingDisputeResolved)).reason == "quality_deadline"
        assert len([value for value in events if isinstance(value, QualityRecognitionResolved)]) == 1
        release.set()
        assert manager.stop(time.monotonic() + 2)
        assert len(consumer.handoffs) == 1
        assert consumer.handoffs[0].payload.text == "camp player abilities"
        assert backend.ops == []
        assert len(provider.starts) == 1
        assert session.canonical_audio_diagnostics().retained_utterance_count == 0
    finally:
        release.set()
        assert manager.stop(time.monotonic() + 2)


@pytest.mark.parametrize("failure", ["exception", "no_ticket"])
def test_missing_or_broken_hq_selection_keeps_general_text(failure, monkeypatch) -> None:
    with fallback_harness("unused", specs=()) as harness:
        def select(*args):
            if failure == "exception":
                raise RuntimeError("injected HQ failure")

        monkeypatch.setattr(harness.manager, "select_whole_utterance", select)
        outcome = harness.session.process_speech_end(
            harness.event, precedence_ticket(harness.event, (("general", GENERAL), ("command_bias", BIAS)))
        )
        assert outcome.status == "success"
        assert harness.consumer.handoffs[0].payload.text == "camp player abilities"
        dispute = next(value for value in drain(harness.session) if isinstance(value, FormattingDisputeResolved))
        assert dispute.reason == ("quality_error" if failure == "exception" else "q0_not_releasable")


def test_failed_hq_with_directive_only_general_publishes_q0_once() -> None:
    with fallback_harness("unused", specs=(), result=QualityAdapterResult("no_text")) as harness:
        outcome = harness.session.process_speech_end(
            harness.event, precedence_ticket(harness.event, (("general", "caps on"), ("command_bias", "caps off")))
        )
        assert outcome.status == "success"
        assert harness.consumer.handoffs[0].payload is None
        events = drain(harness.session)
        assert len([value for value in events if isinstance(value, QualityRecognitionResolved)]) == 1


@pytest.mark.parametrize("is_password", [True, False, None])
def test_formatting_evidence_observes_password_and_explicit_transcript_preferences(is_password) -> None:
    with fallback_harness("no space cap player abilities", specs=()) as harness:
        platform_context = harness.backend.platform_context
        harness.backend.platform_context = replace(
            platform_context, focus=replace(platform_context.focus, is_password=is_password),
        )
        diagnostics = []
        session = CommandSession(
            config(), (), harness.backend, quality_manager=harness.manager,
            mixed_text_consumer=harness.consumer,
            diagnostic_event_sink=diagnostics.append,
            public_event_policy=SensitiveDebugPolicy(allow_sensitive_transcript_text=False),
        )
        outcome = session.process_speech_end(
            harness.event, precedence_ticket(harness.event, (("general", GENERAL), ("command_bias", BIAS)))
        )
        assert outcome.status == "success"
        diagnostic = next(value for value in diagnostics if isinstance(value, FormattingDisputeResolved))
        assert diagnostic.general_text == GENERAL and diagnostic.bias_text == BIAS
        assert diagnostic.payload_text == "player abilities"
        public = next(value for value in drain(session) if isinstance(value, FormattingDisputeResolved))
        assert public.general_text == public.bias_text == ""
        assert public.quality_text is public.payload_text is None


@pytest.mark.parametrize("status", ["success", "no_text"])
def test_missing_consumer_still_rejects_after_hq_selection_without_duplicate_evidence(status) -> None:
    result = QualityAdapterResult(status, "caps on" if status == "success" else "")
    with fallback_harness("unused", specs=(), result=result) as harness:
        harness.session._mixed_text_consumer = None
        outcome = harness.session.process_speech_end(
            harness.event, precedence_ticket(harness.event, (("general", "caps on"), ("command_bias", "caps off")))
        )
        assert outcome.status == "unsupported"
        assert outcome.primary_failure_reason == "directive_consumer_unavailable"
        assert harness.consumer.handoffs == ()
        events = drain(harness.session)
        assert len([value for value in events if isinstance(value, QualityRecognitionResolved)]) == 1


@pytest.mark.parametrize(
    ("phrase", "rendered"),
    [("no space cap player abilities", "Player abilities"), ("ordinary words", "ordinary words")],
)
def test_selected_hq_interpretation_reaches_normal_text_rendering(phrase, rendered) -> None:
    app_config = config()
    consumer = RecordingMixedTextConsumer(
        insertion_policy=app_config.insertion_policy,
        transcription_guidelines=app_config.transcription_guidelines,
        configuration_generation=app_config.configuration_generation,
    )
    with fallback_harness(
        phrase, specs=(), backend=rich_backend(), consumer=consumer,
    ) as harness:
        outcome = harness.session.process_speech_end(
            harness.event, precedence_ticket(harness.event, (("general", GENERAL), ("command_bias", BIAS)))
        )
        assert outcome.status == "success"
        assert len(consumer.proposal_records) == 1
        assert consumer.proposal_records[0].application.rendered_text == rendered
