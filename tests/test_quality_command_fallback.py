# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace

import pytest
from test_session_quality import (
    RestartQualityProvider,
    SecondExecutionFailsBackend,
    SelectionPrecedenceBackend,
    closed_program_specs,
    config,
    drain,
    formatter_spec,
    precedence_explanation,
    precedence_session,
    precedence_ticket,
    prepare_restart_quality,
    timed_speech_end,
    up_spec,
)

from tests.test_command_session_m19 import DeterministicLiveBackend
from tests.test_execution_observation_m17 import rich_backend
from voice_muffin.commands.loader import load_pack_file
from voice_muffin.commands.model import (
    ActivateWindowStep,
    Chord,
    CommandComposition,
    CommandSpec,
    ContextCondition,
    KeyStep,
    OpActivateWindow,
    OpKeyTap,
    OpSelectText,
    OpText,
    SlotSpec,
)
from voice_muffin.context.model import WindowInfo, WindowRef
from voice_muffin.core.config import SensitiveDebugPolicy
from voice_muffin.core.events import SpeechEnd
from voice_muffin.devtools.run_commands import _format_event
from voice_muffin.gui.logs import build_gui_log_record, curate_log_card
from voice_muffin.platform.base import ExecutionResult
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.recognition.model import (
    RecognitionPositionalCaseCandidate,
    RecognitionTextTrace,
    RecognitionTicket,
    RecognizerProfile,
    completed_recognition_ticket,
    failed_recognition_outcome,
)
from voice_muffin.recognition.quality import QualityAdapterResult
from voice_muffin.recognition.quality_manager import QualityRecognitionManager
from voice_muffin.runtime.events import (
    CommandMatched,
    CommandProgramAdmission,
    CommandProgramResolved,
    CommandRejected,
    PlanExecuted,
    QualityCommandFallbackResolved,
    QualityRecognitionResolved,
    RecognitionArbitrated,
    RuntimeEvent,
    UtteranceOutcome,
)
from voice_muffin.runtime.explanation_gui import render_gui
from voice_muffin.runtime.live_mixed_text import LiveMixedTextConsumer
from voice_muffin.runtime.mixed_text import MixedTextConsumerAdmission, RecordingMixedTextConsumer
from voice_muffin.runtime.session import CommandSession


@dataclass
class Harness:
    session: CommandSession
    event: SpeechEnd
    provider: RestartQualityProvider
    manager: QualityRecognitionManager
    backend: DryRunBackend
    consumer: RecordingMixedTextConsumer

    def run(self, fast: str = "ordinary words") -> tuple[UtteranceOutcome, list[RuntimeEvent]]:
        ticket = (
            completed_recognition_ticket(self.event.utterance_id, fast)
            if self.session._recognition_manager is None
            else precedence_ticket(self.event, (("general", fast), ("command_bias", fast)))
        )
        outcome = self.session.process_speech_end(
            self.event, ticket
        )
        assert self.manager.ticket_for(self.event.utterance_id) is None
        assert self.session.canonical_audio_diagnostics().retained_utterance_count == 0
        return outcome, drain(self.session)


@contextmanager
def fallback_harness(
    text: str,
    *,
    specs: tuple[CommandSpec, ...] | None = None,
    backend: DryRunBackend | None = None,
    consumer: RecordingMixedTextConsumer | None = None,
    result: QualityAdapterResult | None = None,
) -> Iterator[Harness]:
    event = timed_speech_end("quality-fallback")
    provider = RestartQualityProvider((result or QualityAdapterResult("success", text),))
    manager = prepare_restart_quality(event, provider)
    backend = backend or DryRunBackend()
    consumer = consumer or RecordingMixedTextConsumer()
    if specs is None:
        session = precedence_session(backend, manager, mixed_text_consumer=consumer)
    else:
        app_config = config()
        session = CommandSession(
            app_config, specs, backend, quality_manager=manager,
            mixed_text_consumer=consumer, public_event_policy=app_config.debug.sensitive_policy,
        )
    try:
        yield Harness(session, event, provider, manager, backend, consumer)
    finally:
        assert manager.stop(time.monotonic() + 1)
        assert all(session.closed and session.finish_calls <= 1 for session in provider.sessions)


@pytest.mark.parametrize("phrase", ["up two down three", "up two caps on no space hello"])
def test_quality_sequence_is_prepared_once_and_uses_no_payload_decoder(phrase: str) -> None:
    with fallback_harness(phrase, specs=closed_program_specs()) as harness:
        outcome, events = harness.run()

        assert outcome.status == "success"
        fallback = next(event for event in events if isinstance(event, QualityCommandFallbackResolved))
        assert fallback.decision == "command"
        assert not any(isinstance(event, CommandRejected) for event in events)
        assert harness.provider.starts == [(harness.event.utterance_id, "whole_utterance", 0)]
        assert harness.provider.sessions[0].finish_calls == 1
        assert len([event for event in events if isinstance(event, QualityRecognitionResolved)]) == 1
        program = next(event for event in events if isinstance(event, CommandProgramResolved))
        assert program.source == "quality"
        assert program.payload_word_start_sample is None
        assert program.recognizer_input_start_sample is None
        keys = [op.chord.key for op in harness.backend.ops if isinstance(op, OpKeyTap) for _ in range(op.repeat)]
        assert keys == (["up", "up", "down", "down", "down"] if "down" in phrase else ["up", "up"])
        if "hello" in phrase:
            handoff = harness.consumer.handoffs[0]
            assert handoff.payload is not None
            assert handoff.payload.text == "hello"
            assert handoff.payload.quality_token_span == handoff.payload.declared_payload.token_span
            assert handoff.identity.program_source == "quality"
            assert handoff.payload.quality_outcome is not None
            assert handoff.payload.quality_outcome.text == phrase
        else:
            assert not harness.consumer.handoffs


@pytest.mark.parametrize("phrase", ["caps on", "caps on no space hello"])
def test_quality_directives_use_the_normal_consumer(phrase: str) -> None:
    with fallback_harness(phrase, specs=()) as harness:
        outcome, events = harness.run()

        assert outcome.status == "success"
        assert not harness.backend.ops
        assert len(harness.consumer.handoffs) == 1
        handoff = harness.consumer.handoffs[0]
        assert handoff.directives[0].directive_id == "initial_caps_on"
        assert handoff.identity.program_source == "quality"
        assert (None if handoff.payload is None else handoff.payload.text) == (
            "hello" if "hello" in phrase else None
        )
        assert next(event for event in events if isinstance(event, RecognitionArbitrated)).selected_source == "quality"
        assert len(harness.provider.starts) == 1


def test_quality_text_formatter_preserves_its_argument_and_reports_its_source() -> None:
    with fallback_harness("m p s player velocity", specs=(formatter_spec(),)) as harness:
        outcome, events = harness.run()

        assert outcome.status == "success"
        assert [op.text for op in harness.backend.ops if isinstance(op, OpText)] == ["mp_sPlayerVelocity"]
        matched = next(event for event in events if isinstance(event, CommandMatched))
        assert matched.source == "quality"
        assert next(event for event in events if isinstance(event, QualityCommandFallbackResolved)).payload_text == "player velocity"
        assert not harness.consumer.handoffs
        assert harness.provider.starts == [(harness.event.utterance_id, "whole_utterance", 0)]
        model = precedence_explanation(events, outcome).to_gui()
        assert not model.integrity_messages
        rendered = render_gui(model)
        assert "player velocity" in rendered
        assert "high-accuracy" in rendered


def test_quality_document_text_is_bound_before_promotion() -> None:
    with fallback_harness("select alpha", backend=SelectionPrecedenceBackend()) as harness:
        outcome, events = harness.run()

        assert outcome.status == "success"
        assert any(isinstance(op, OpSelectText) for op in harness.backend.ops)
        assert not harness.consumer.handoffs
        assert next(event for event in events if isinstance(event, QualityCommandFallbackResolved)).decision == "command"
        assert len(harness.provider.starts) == 1


@pytest.mark.parametrize("can_send_keys", [True, False])
def test_quality_window_argument_uses_unconstrained_matching(can_send_keys, monkeypatch) -> None:
    backend = DryRunBackend()
    backend_info = backend.info()
    monkeypatch.setattr(backend, "info", lambda: replace(
        backend_info, capabilities=replace(backend_info.capabilities, can_send_keys=can_send_keys)
    ))
    target = WindowInfo(WindowRef("dryrun", "editor"), title="Editor", app_name="Editor", is_visible=True)
    backend.platform_context = replace(
        backend.platform_context,
        windows=replace(backend.platform_context.windows, windows=(*backend.platform_context.windows.windows, target)),
    )
    spec = CommandSpec(
        id="test.window", spoken_patterns=("switch to <target>",),
        slots={"target": SlotSpec("target", "open_window")}, steps=(ActivateWindowStep("target"),),
        auto_release=False,
        window_precondition=False,
    )
    with fallback_harness("switch to editor", specs=(spec,), backend=backend) as harness:
        outcome, events = harness.run()

        assert outcome.status == "success"
        assert any(isinstance(op, OpActivateWindow) for op in backend.ops)
        assert not harness.consumer.handoffs
        assert next(event for event in events if isinstance(event, CommandMatched)).source == "quality"


@pytest.mark.parametrize("phrase", ["ordinary quality words", "up two extra words", "select unicorn"])
def test_unmatched_or_unresolved_quality_phrase_is_dictated_whole(phrase: str) -> None:
    with fallback_harness(phrase, backend=SelectionPrecedenceBackend()) as harness:
        outcome, events = harness.run()

        assert outcome.status == "success"
        assert not harness.backend.ops
        assert len(harness.consumer.handoffs) == 1
        payload = harness.consumer.handoffs[0].payload
        assert payload is not None and payload.text == phrase
        assert payload.identity.program_source == "general"
        assert payload.quality_token_span is None
        assert next(event for event in events if isinstance(event, QualityCommandFallbackResolved)).decision == "dictation"
        assert not any(isinstance(event, (CommandMatched, CommandRejected)) for event in events)


def test_ambiguous_quality_sequence_never_executes_a_prefix() -> None:
    composition = CommandComposition(sequence_policy="sequence_safe")
    specs = tuple(
        CommandSpec(id=f"test.{index}", spoken_patterns=(spoken,), slots={},
                    steps=(KeyStep(Chord(key)),), composition=composition)
        for index, (spoken, key) in enumerate((("go", "up"), ("go go", "down")))
    )
    with fallback_harness("go go go", specs=specs) as harness:
        outcome, events = harness.run()

        assert outcome.status == "success"
        assert not harness.backend.ops
        fallback = next(event for event in events if isinstance(event, QualityCommandFallbackResolved))
        assert fallback.decision == "dictation"
        assert "ambiguous" in fallback.reason
        assert harness.consumer.handoffs[0].payload.text == "go go go"


def test_inactive_quality_command_is_dictated_without_a_terminal_rejection() -> None:
    inactive = replace(up_spec(), active=False, inactive_reason="not available")
    with fallback_harness("up", specs=(inactive,)) as harness:
        outcome, events = harness.run()

        assert outcome.status == "success"
        assert not harness.backend.ops
        assert harness.consumer.handoffs[0].payload.text == "up"
        assert not any(isinstance(event, CommandRejected) for event in events)


def test_quality_conditions_refusal_records_the_considered_command() -> None:
    spec = replace(up_spec(), conditions=(ContextCondition("app", "other-application"),))
    with fallback_harness("up", specs=(spec,)) as harness:
        outcome, events = harness.run()

        assert outcome.status == "success"
        assert not harness.backend.ops
        fallback = next(event for event in events if isinstance(event, QualityCommandFallbackResolved))
        assert fallback.decision == "dictation" and fallback.reason == "conditions_not_met"
        assert spec.id in fallback.command_ids
        assert harness.consumer.handoffs[0].payload.text == "up"


def test_consumer_admission_can_decline_quality_controls_but_accept_dictation() -> None:
    class PlainOnlyConsumer(RecordingMixedTextConsumer):
        def __init__(self) -> None:
            super().__init__()
            self.sources: list[str] = []

        def admit(self, program):
            self.sources.append(program.source)
            if program.has_controls:
                return MixedTextConsumerAdmission("unsupported", "controls unavailable")
            return super().admit(program)

    consumer = PlainOnlyConsumer()
    with fallback_harness("caps on hello", specs=(), consumer=consumer) as harness:
        outcome, events = harness.run()

        assert outcome.status == "success"
        assert consumer.sources == ["quality", "general"]
        assert consumer.handoffs[0].payload.text == "caps on hello"
        assert not consumer.handoffs[0].directives
        assert not harness.backend.ops
        assert [event.status for event in events if isinstance(event, CommandProgramAdmission)] == ["admitted"]


def test_execution_failure_never_revives_quality_dictation() -> None:
    with fallback_harness("up two down three", specs=closed_program_specs(), backend=SecondExecutionFailsBackend()) as harness:
        outcome, events = harness.run()

        assert outcome.status != "success"
        assert len(harness.backend.plans) == 2
        assert not harness.consumer.handoffs
        assert next(event for event in events if isinstance(event, QualityCommandFallbackResolved)).decision == "command"
        assert len([event for event in events if isinstance(event, PlanExecuted)]) == 2


@pytest.mark.parametrize("change", ["cancel", "context", "microphone"])
def test_transaction_change_during_quality_wait_aborts_without_effects(change: str, monkeypatch) -> None:
    with fallback_harness("up", specs=(up_spec(),)) as harness:
        original = harness.manager.select_whole_utterance

        def select(*args):
            outcome = original(*args)
            if change == "cancel":
                harness.session._stop_requested.set()
            elif change == "context":
                harness.session._generation.increment("test_external_input")
            else:
                # Simulate a concurrent mic transition after the endpoint snapshot was frozen.
                root = harness.session.state_store.snapshot()
                monkeypatch.setattr(harness.session.state_store, "_root", replace(
                    root, voice_muffin=replace(root.voice_muffin, mic_state="asleep")
                ))
            return outcome

        monkeypatch.setattr(harness.manager, "select_whole_utterance", select)
        outcome, events = harness.run()

        assert outcome.status != "success"
        assert not harness.backend.ops
        assert not harness.consumer.handoffs
        assert next(event for event in events if isinstance(event, QualityCommandFallbackResolved)).decision == "aborted"


@pytest.mark.parametrize("result", [QualityAdapterResult("no_text"), QualityAdapterResult("provider_error", detail="decoder failed")])
def test_failed_quality_keeps_fast_plain_text(result: QualityAdapterResult) -> None:
    with fallback_harness("unused", specs=(up_spec(),), result=result) as harness:
        outcome, events = harness.run()

        assert outcome.status == "success"
        assert not harness.backend.ops
        assert harness.consumer.handoffs[0].payload.text == "ordinary words"
        assert harness.consumer.handoffs[0].payload.source == "general_fallback"
        assert len([event for event in events if isinstance(event, QualityRecognitionResolved)]) == 1


def test_transcription_only_never_probes_quality_as_a_command() -> None:
    with fallback_harness("up", specs=(up_spec(),)) as harness:
        harness.session.transcribe_only = True
        outcome, events = harness.run()

        assert outcome.status == "transcribed" and outcome.text == "up"
        assert not harness.backend.ops
        assert not harness.consumer.handoffs
        assert not any(isinstance(event, QualityCommandFallbackResolved) for event in events)


@pytest.mark.parametrize("is_password", [False, True, None])
def test_password_signal_does_not_change_quality_command_fallback(is_password: bool | None) -> None:
    backend = DryRunBackend()
    backend.platform_context = replace(backend.platform_context, focus=replace(backend.platform_context.focus, is_password=is_password))
    with fallback_harness("up", specs=(up_spec(),), backend=backend) as harness:
        outcome, events = harness.run()

        assert outcome.status == "success"
        fallback = next(event for event in events if isinstance(event, QualityCommandFallbackResolved))
        assert fallback.decision == "command" and fallback.quality_text == "up"


def test_quality_command_gui_card_and_copy_share_the_actual_source() -> None:
    with fallback_harness("up", specs=(up_spec(),)) as harness:
        outcome, events = harness.run()
        explanation = precedence_explanation(events, outcome)
        record = build_gui_log_record(explanation, session_generation=1, ordinal=1)
        card = curate_log_card(record)

        assert not record.explanation.integrity_messages
        quality = next(section for section in card.sections if section.section_id == "quality")
        assert any("Recognized as a command" in line.sentence for line in quality.lines)
        assert "quality_command_selected" in record.concise_text


def test_whole_utterance_selection_is_cached_across_both_manager_apis() -> None:
    with fallback_harness("up", specs=(up_spec(),)) as harness:
        first = harness.manager.select_whole_utterance(harness.event.utterance_id, "ordinary words")
        second = harness.manager.select_plain_payload(harness.event.utterance_id, "different fallback")
        assert first is second
        assert first is not None and first.use == "whole_utterance_candidate"
        assert len(harness.provider.starts) == 1


@pytest.mark.parametrize("phrase", ["up", "up two down three", "caps on hello"])
@pytest.mark.parametrize("change", ["cancel", "context", "microphone"])
def test_quality_command_rechecks_freshness_after_final_arbitration(phrase, change, monkeypatch) -> None:
    specs = (up_spec(),) if phrase == "up" else closed_program_specs()
    with fallback_harness(phrase, specs=specs) as harness:
        def invalidate(event):
            if isinstance(event, RecognitionArbitrated):
                if change == "cancel":
                    harness.session._stop_requested.set()
                elif change == "context":
                    harness.session._generation.increment("external_input_after_arbitration")
                else:
                    root = harness.session.state_store.snapshot()
                    monkeypatch.setattr(harness.session.state_store, "_root", replace(
                        root, voice_muffin=replace(root.voice_muffin, mic_state="asleep")
                    ))

        monkeypatch.setattr(harness.session, "_diagnostic_event_sink", invalidate)
        outcome, events = harness.run()

        assert outcome.status != "success"
        assert not harness.backend.ops
        assert not harness.consumer.handoffs
        assert next(event for event in events if isinstance(event, QualityCommandFallbackResolved)).decision == "command"


def test_context_change_after_first_quality_command_stops_the_remaining_sequence() -> None:
    with fallback_harness("up two down three", specs=closed_program_specs()) as harness:
        original = harness.backend.execute

        def execute(plan, cancel=None):
            result = original(plan, cancel)
            harness.session._generation.increment("external_input_between_commands")
            return result

        harness.backend.execute = execute
        outcome, events = harness.run()

        assert outcome.status != "success"
        assert len(harness.backend.plans) == 1
        assert [op.chord.key for op in harness.backend.ops if isinstance(op, OpKeyTap)] == ["up"]
        assert not harness.consumer.handoffs
        assert len([event for event in events if isinstance(event, QualityCommandFallbackResolved)]) == 1


def test_failed_single_quality_command_is_never_retried_as_dictation() -> None:
    class RefusingBackend(DryRunBackend):
        def execute(self, plan, cancel=None):
            self.plans.append(plan)
            return ExecutionResult("error", "fake execution failed", executed_ops=0, total_ops=1)

    with fallback_harness("up", specs=(up_spec(),), backend=RefusingBackend()) as harness:
        outcome, events = harness.run()

        assert outcome.status == "error"
        assert len(harness.backend.plans) == 1
        assert not harness.consumer.handoffs
        assert len([event for event in events if isinstance(event, PlanExecuted)]) == 1


def test_quality_rescue_does_not_require_a_dictation_consumer() -> None:
    with fallback_harness("up", specs=(up_spec(),)) as harness:
        harness.session._mixed_text_consumer = None
        outcome, events = harness.run()

        assert outcome.status == "success"
        assert any(isinstance(op, OpKeyTap) for op in harness.backend.ops)
        assert next(event for event in events if isinstance(event, QualityCommandFallbackResolved)).decision == "command"


def test_fast_rejection_cannot_be_reconsidered_using_quality() -> None:
    spec = replace(up_spec(), conditions=(ContextCondition("app", "other-application"),))
    with fallback_harness("caps on hello", specs=(spec,)) as harness:
        outcome, events = harness.run("up")

        assert outcome.status == "rejected"
        assert not harness.backend.ops
        assert not harness.consumer.handoffs
        assert not any(isinstance(event, QualityCommandFallbackResolved) for event in events)


def test_missing_immediate_candidate_cannot_be_rescued_by_quality() -> None:
    with fallback_harness("up", specs=(up_spec(),)) as harness:
        profiles = (RecognizerProfile(),)
        ticket = RecognitionTicket(harness.event.utterance_id, profiles)
        ticket.complete(failed_recognition_outcome(harness.event.utterance_id, profiles, "no_text"))
        outcome = harness.session.process_speech_end(harness.event, ticket)
        events = drain(harness.session)

        assert outcome.status != "success"
        assert not harness.backend.ops
        assert not harness.consumer.handoffs
        assert not any(isinstance(event, QualityCommandFallbackResolved) for event in events)


def test_sleeping_microphone_cannot_be_woken_by_quality_fallback(monkeypatch) -> None:
    with fallback_harness("microphone on") as harness:
        root = harness.session.state_store.snapshot()
        monkeypatch.setattr(harness.session.state_store, "_root", replace(
            root, voice_muffin=replace(root.voice_muffin, mic_state="asleep")
        ))
        outcome, events = harness.run()

        assert outcome.status == "mic_asleep"
        assert harness.session.state_store.snapshot().voice_muffin.mic_state == "asleep"
        assert not any(isinstance(event, QualityCommandFallbackResolved) for event in events)


def test_quality_probe_has_no_command_effect_or_state_publication(monkeypatch) -> None:
    class RejectingConsumer(RecordingMixedTextConsumer):
        def admit(self, program):
            if program.has_controls:
                return MixedTextConsumerAdmission("unsupported", "quality controls unavailable")
            return super().admit(program)

    with fallback_harness("up two caps on hello", specs=closed_program_specs(), consumer=RejectingConsumer()) as harness:
        before = harness.session.state_store.snapshot()
        reconciliations = []
        original = harness.session._resolve_mixed_text_quarantine
        observed = []

        def reconcile():
            reconciliations.append(True)
            return original()

        def observe(event):
            if isinstance(event, QualityCommandFallbackResolved):
                observed.append((
                    event, harness.session.state_store.snapshot(), tuple(harness.backend.ops),
                    harness.consumer.handoffs, tuple(reconciliations),
                ))

        monkeypatch.setattr(harness.session, "_resolve_mixed_text_quarantine", reconcile)
        monkeypatch.setattr(harness.session, "_diagnostic_event_sink", observe)
        outcome, _events = harness.run()

        assert outcome.status == "success" and len(observed) == 1
        decision, root, ops, handoffs, resolved_receipts = observed[0]
        assert decision.decision == "dictation"
        assert root is before and not ops and not handoffs and not resolved_receipts
        assert harness.consumer.handoffs[0].payload.text == "up two caps on hello"
        assert not harness.backend.ops


@pytest.mark.parametrize("phrase", ["select that", "upper that", "delete that"])
def test_quality_last_dictation_commands_decline_before_target_selection(phrase) -> None:
    specs = load_pack_file("config/commands/core.text.yaml").specs
    with fallback_harness(phrase, specs=specs) as harness:
        outcome, events = harness.run()

        assert outcome.status == "success"
        assert not harness.backend.ops
        assert harness.consumer.handoffs[0].payload.text == phrase
        fallback = next(event for event in events if isinstance(event, QualityCommandFallbackResolved))
        assert fallback.decision == "dictation" and fallback.reason == "selection_state_unknown"
        assert not any(isinstance(event, (CommandMatched, CommandRejected, PlanExecuted)) for event in events)


@pytest.mark.parametrize("phrase", ["spell alpha bravo", "acronym alpha bravo"])
def test_quality_spelling_uses_the_existing_guarded_command_path(phrase) -> None:
    specs = load_pack_file("config/commands/core.text.yaml").specs
    with fallback_harness(phrase, specs=specs) as harness:
        harness.session._mixed_text_consumer = None
        outcome, events = harness.run()

        assert outcome.status == "success"
        assert [op.text for op in harness.backend.ops if isinstance(op, OpText)] == [
            "AB" if phrase.startswith("acronym") else "ab"
        ]
        assert not harness.consumer.handoffs
        assert next(event for event in events if isinstance(event, CommandMatched)).source == "quality"
        assert len(harness.provider.starts) == 1


def test_quality_spelling_with_unavailable_target_remains_whole_phrase_dictation() -> None:
    backend = DryRunBackend()
    backend.platform_context = replace(backend.platform_context, focus=replace(backend.platform_context.focus, is_editable=False))
    specs = load_pack_file("config/commands/core.text.yaml").specs
    with fallback_harness("spell alpha", specs=specs, backend=backend) as harness:
        outcome, events = harness.run()

        assert outcome.status == "success"
        assert not backend.ops
        assert harness.consumer.handoffs[0].payload.text == "spell alpha"
        fallback = next(event for event in events if isinstance(event, QualityCommandFallbackResolved))
        assert fallback.decision == "dictation"
        assert "noneditable" in fallback.reason


def test_quality_argument_compilation_omits_command_prefix_casing() -> None:
    phrase = "No space Hello"
    trace = RecognitionTextTrace(phrase, phrase, phrase, positional_case_candidate=RecognitionPositionalCaseCandidate(0, "No", "no"))
    app_config = config()
    consumer = RecordingMixedTextConsumer(
        insertion_policy=app_config.insertion_policy,
        transcription_guidelines=app_config.transcription_guidelines,
        configuration_generation=app_config.configuration_generation,
    )
    with fallback_harness(phrase, specs=(), consumer=consumer, backend=rich_backend(), result=QualityAdapterResult("success", phrase, text_trace=trace)) as harness:
        outcome, _events = harness.run()

        assert outcome.status == "success"
        assert consumer.handoffs[0].payload.text == "Hello"
        record = consumer.proposal_records[0]
        assert record.plan.positional_case_candidate is None
        assert record.application.rendered_text == "Hello"


def test_quality_fallback_terminal_output_and_explicit_transcript_opt_out() -> None:
    with fallback_harness("up", specs=(up_spec(),)) as harness:
        harness.session._public_event_policy = SensitiveDebugPolicy()
        diagnostic = []
        harness.session._diagnostic_event_sink = diagnostic.append
        _outcome, public = harness.run("cup")

        fallback = next(event for event in diagnostic if isinstance(event, QualityCommandFallbackResolved))
        rendered = _format_event(fallback)
        assert "decision=command" in rendered and "fast_text='cup' quality_text='up'" in rendered
        assert "candidate=quality-fallback:quality:top" in rendered
        arbitration = next(event for event in diagnostic if isinstance(event, RecognitionArbitrated))
        assert "source=quality" in _format_event(arbitration)
        redacted = next(event for event in public if isinstance(event, QualityCommandFallbackResolved))
        assert redacted.fast_text == "" and redacted.quality_text is None


def test_refused_quality_command_is_explained_as_successful_dictation() -> None:
    with fallback_harness("select unicorn", backend=SelectionPrecedenceBackend()) as harness:
        outcome, events = harness.run()
        explanation = precedence_explanation(events, outcome)
        gui = explanation.to_gui()

        assert outcome.status == "success"
        assert not gui.integrity_messages
        assert "Used as dictation (command fallback:" in render_gui(gui)
        assert not any(isinstance(event, (CommandRejected, PlanExecuted)) for event in events)
        assert harness.consumer.handoffs[0].payload.text == "select unicorn"


def test_unpromoted_quality_dictation_still_checks_editability() -> None:
    app_config = config()
    backend = DeterministicLiveBackend()
    backend.platform_context = replace(backend.platform_context, focus=replace(backend.platform_context.focus, is_editable=False))
    with fallback_harness("ordinary quality words", specs=(), backend=backend) as harness:
        harness.session._mixed_text_consumer = LiveMixedTextConsumer(app_config, backend.info())
        outcome, events = harness.run()

        assert outcome.status != "success"
        assert "known_noneditable" in outcome.details
        assert not backend.ops
        assert next(event for event in events if isinstance(event, QualityCommandFallbackResolved)).decision == "dictation"
