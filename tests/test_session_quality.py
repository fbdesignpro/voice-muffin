# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from voice_muffin.audio.spans import SampleSpan
from voice_muffin.commands.loader import load_command_packs
from voice_muffin.commands.model import (
    ActionPlan,
    Chord,
    CommandComposition,
    CommandSpec,
    ExecutionStatus,
    IdentifierStyle,
    InsertIdentifierStep,
    KeyStep,
    OpKeyTap,
    OpModifierUp,
    OpMoveCaretToText,
    OpSelectText,
    OpText,
    SlotSpec,
    TextStep,
)
from voice_muffin.context.model import (
    CapabilityReport,
    SelectionContext,
    SurroundingTextContext,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.core.config import (
    AppConfig,
    AudioConfig,
    DebugConfig,
    EndpointingConfig,
)
from voice_muffin.core.events import AudioChunk, AudioFormat, SpeechEnd, SpeechFrame, SpeechStart
from voice_muffin.devtools.run_commands import _format_event
from voice_muffin.platform.base import BackendInfo, ExecutionResult, PlatformContextSnapshot
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.platform.effects import platform_effect_count
from voice_muffin.recognition.model import (
    AdapterFinalResult,
    CandidateTiming,
    RecognitionSource,
    RecognitionTicket,
    RecognizerProfile,
    StreamingRecognitionOutcome,
    TimedWord,
    completed_recognition_ticket,
    successful_recognition_outcome,
)
from voice_muffin.recognition.quality import (
    QualityAdapterResult,
    QualityProviderInfo,
    QualityPurpose,
)
from voice_muffin.recognition.quality_manager import QualityRecognitionManager
from voice_muffin.recognition.streaming import (
    MultiSourceStreamingRecognitionManager,
    StreamingRecognitionManager,
)
from voice_muffin.runtime.events import (
    CommandMatched,
    CommandProgramAdmission,
    CommandProgramOutcome,
    CommandProgramResolved,
    CommandRejected,
    ExecutionObservationCaptured,
    MixedTextConsumed,
    PlanExecuted,
    QualityCommandFallbackResolved,
    QualityRecognitionResolved,
    QualityRecognitionSuppressed,
    RecognitionArbitrated,
    RuntimeEvent,
    TextTargetResolutionObserved,
    UtteranceOutcome,
    UtteranceRecognized,
)
from voice_muffin.runtime.explanation import (
    ExplanationEntry,
    UtteranceExplanation,
    project_runtime_event,
)
from voice_muffin.runtime.mixed_text import RecordingMixedTextConsumer
from voice_muffin.runtime.session import CommandSession


@pytest.mark.parametrize(
    ("transcripts", "symbol", "selected_source", "deduplicated"),
    (
        ((("general", "press at sign"),), "@", "general", False),
        ((("command_bias", "press pound"),), "#", "command_bias", False),
        (
            (("general", "press pound"), ("command_bias", "press pound")),
            "#",
            "command_bias",
            True,
        ),
        (
            (("general", "press pound"), ("command_bias", "press hash")),
            "#",
            "command_bias",
            True,
        ),
        (
            (("general", "the press reported it"), ("command_bias", "press pound")),
            "#",
            "command_bias",
            False,
        ),
        (
            (("general", "press at sign"), ("command_bias", "ordinary words")),
            "@",
            "general",
            False,
        ),
        ((("general", "press back slash"),), "\\", "general", False),
    ),
)
def test_symbol_press_discards_ready_quality_and_delivers_one_literal_character(
    transcripts: tuple[tuple[RecognitionSource, str], ...],
    symbol: str,
    selected_source: RecognitionSource,
    deduplicated: bool,
) -> None:
    event = timed_speech_end("press-symbol")
    provider = RestartQualityProvider(
        (
            QualityAdapterResult("success", "wrong whole utterance"),
            QualityAdapterResult("success", "wrong payload"),
        )
    )
    manager = prepare_restart_quality(event, provider)
    backend = SelectionPrecedenceBackend(semantic_selection=False)
    consumer = RecordingMixedTextConsumer()
    # Terminal/GUI diagnostics consume this exact-text sink, not the public event mirror.
    events: list[RuntimeEvent] = []
    session = precedence_session(
        backend,
        manager,
        mixed_text_consumer=consumer,
        diagnostic_event_sink=events.append,
    )
    try:
        # Make the contradictory result genuinely ready, not merely pending in Q0.
        ticket = manager.ticket_for(event.utterance_id)
        assert ticket is not None and ticket.request_q0_finish()
        assert wait_for(lambda: ticket.provider_result_ready)
        outcome = session.process_speech_end(event, precedence_ticket(event, transcripts))

        assert outcome.status == "success"
        assert len(backend.plans) == 1
        assert backend.ops == [OpModifierUp("shift"), OpModifierUp("ctrl"), OpText(symbol)]
        assert backend.selection_mutations == []
        assert consumer.handoffs == ()
        assert not any(isinstance(value, MixedTextConsumed) for value in events)
        assert not any(isinstance(value, CommandProgramResolved) for value in events)

        quality = [value for value in events if isinstance(value, QualityRecognitionResolved)]
        assert [(value.purpose, value.status, value.use) for value in quality] == [
            ("whole_utterance", "cancelled", "discarded_q0"),
        ]
        assert quality[0].text is None
        assert provider.starts == [(event.utterance_id, "whole_utterance", 0)]
        assert len(provider.results) == 1
        assert manager.ticket_for(event.utterance_id) is None

        arbitration = next(value for value in events if isinstance(value, RecognitionArbitrated))
        assert arbitration.selected_shape == "closed"
        assert arbitration.selected_source == selected_source
        assert arbitration.deduplicated is deduplicated
        matches = [value for value in events if isinstance(value, CommandMatched)]
        assert len(matches) == 1
        assert matches[0].command_id == "key.press_symbol"
        assert matches[0].slot_values == {"symbol": symbol}
        assert matches[0].source == selected_source
        executed = [value for value in events if isinstance(value, PlanExecuted)]
        assert len(executed) == 1 and executed[0].command_id == "key.press_symbol"
        assert executed[0].status == "success"
        assert f"text({symbol!r})" in executed[0].ops_summary
        assert events.index(arbitration) < events.index(matches[0]) < events.index(executed[0])
        assert [
            (value.source, value.text)
            for value in events
            if isinstance(value, UtteranceRecognized)
        ] == list(transcripts)

        terminal = "\n".join(_format_event(value) for value in events)
        assert "shape=closed" in terminal
        assert f"command=key.press_symbol slots={{'symbol': {symbol!r}}}" in terminal
        assert "executed command=key.press_symbol status=success" in terminal
        explanation = precedence_explanation(events, outcome)
        for rendered in (
            explanation.render_concise(),
            explanation.render_detailed(),
            explanation.render_gui(),
        ):
            assert "key.press_symbol" in rendered
            assert "Qpayload" not in rendered
            for _source, text in transcripts:
                assert text in rendered
        assert "Exact command" in explanation.render_gui()
    finally:
        assert manager.stop(time.monotonic() + 1)


@pytest.mark.parametrize("execution_status", ("error", "interrupted", "precondition_failed"))
def test_failed_or_cancelled_symbol_press_never_retries_or_dictates(
    execution_status: ExecutionStatus,
) -> None:
    event = timed_speech_end("failed-press-symbol")
    provider = RestartQualityProvider((QualityAdapterResult("success", "press pound"),))
    manager = prepare_restart_quality(event, provider)
    backend = FailingSymbolBackend(execution_status)
    consumer = RecordingMixedTextConsumer()
    session = precedence_session(backend, manager, mixed_text_consumer=consumer)
    try:
        outcome = session.process_speech_end(
            event,
            precedence_ticket(event, (("command_bias", "press pound"),)),
        )
        events = drain(session)

        assert outcome.status == execution_status
        assert outcome.primary_failure_reason == f"command_{execution_status}"
        assert len(backend.plans) == 1
        assert not any(isinstance(op, OpText | OpSelectText) for op in backend.ops)
        assert consumer.handoffs == ()
        assert not any(isinstance(value, MixedTextConsumed) for value in events)
        executed = [value for value in events if isinstance(value, PlanExecuted)]
        assert len(executed) == 1
        assert executed[0].command_id == "key.press_symbol"
        assert executed[0].status == execution_status
        assert provider.starts == [(event.utterance_id, "whole_utterance", 0)]
        quality = [value for value in events if isinstance(value, QualityRecognitionResolved)]
        assert [(value.purpose, value.use) for value in quality] == [
            ("whole_utterance", "discarded_q0"),
        ]
    finally:
        assert manager.stop(time.monotonic() + 1)


@pytest.mark.parametrize("source", ("general", "command_bias"))
def test_rejected_symbol_chain_executes_no_prefix_or_dictation(
    source: RecognitionSource,
) -> None:
    event = timed_speech_end("rejected-press-symbol-chain")
    provider = RestartQualityProvider((QualityAdapterResult("success", "wrong q0"),))
    manager = prepare_restart_quality(event, provider)
    backend = DryRunBackend()
    consumer = RecordingMixedTextConsumer()
    session = precedence_session(backend, manager, mixed_text_consumer=consumer)
    try:
        outcome = session.process_speech_end(
            event,
            precedence_ticket(event, ((source, "press at sign press pound"),)),
        )
        events = drain(session)

        assert outcome.status == "rejected"
        assert outcome.primary_failure_reason == "program_step_not_sequence_safe"
        assert backend.plans == [] and backend.ops == []
        assert consumer.handoffs == ()
        assert not any(isinstance(value, PlanExecuted | MixedTextConsumed) for value in events)
        assert provider.starts == [(event.utterance_id, "whole_utterance", 0)]
        quality = [value for value in events if isinstance(value, QualityRecognitionResolved)]
        assert [(value.purpose, value.use) for value in quality] == [
            ("whole_utterance", "discarded_q0"),
        ]
    finally:
        assert manager.stop(time.monotonic() + 1)


@pytest.mark.parametrize(
    "transcripts",
    (
        (("general", "select all back"),),
        (("command_bias", "select all back"),),
        (("general", "select all back"), ("command_bias", "select all back")),
        (("general", "select chapter title"), ("command_bias", "select all back")),
        (("general", "select all back"), ("command_bias", "select text all back")),
    ),
)
@pytest.mark.parametrize("semantic_selection", (False, True))
def test_selected_chain_owns_execution_quality_and_explanations(
    transcripts: tuple[tuple[RecognitionSource, str], ...],
    semantic_selection: bool,
) -> None:
    event = timed_speech_end("selection-chain")
    provider = RestartQualityProvider(
        (
            QualityAdapterResult("success", "wrong whole utterance"),
            QualityAdapterResult("success", "and all back"),
        )
    )
    manager = prepare_restart_quality(event, provider)
    backend = SelectionPrecedenceBackend(semantic_selection=semantic_selection)
    session = precedence_session(backend, manager)
    try:
        ticket = manager.ticket_for(event.utterance_id)
        assert ticket is not None and ticket.request_q0_finish()
        outcome = session.process_speech_end(event, precedence_ticket(event, transcripts))
        events = drain(session)

        assert outcome.status == "success"
        assert [op for op in backend.ops if isinstance(op, OpKeyTap)] == [
            OpKeyTap(Chord("a", frozenset({"ctrl"}))),
            OpKeyTap(Chord("backspace")),
        ]
        assert len(backend.plans) == 2
        assert not any(isinstance(op, OpSelectText | OpText) for op in backend.ops)
        assert backend.selection_mutations == []
        assert not any(isinstance(value, CommandMatched) for value in events)
        assert [value.command_id for value in events if isinstance(value, PlanExecuted)] == [
            "core.editing.select_all",
            "core.editing.backspace",
        ]
        quality = [value for value in events if isinstance(value, QualityRecognitionResolved)]
        assert [(value.purpose, value.status, value.use) for value in quality] == [
            ("whole_utterance", "cancelled", "discarded_q0"),
        ]
        assert quality[0].text is None
        assert provider.starts == [(event.utterance_id, "whole_utterance", 0)]
        assert len(provider.results) == 1

        arbitration = next(value for value in events if isinstance(value, RecognitionArbitrated))
        assert arbitration.selected_shape == "closed"
        assert arbitration.deduplicated == (
            len(transcripts) == 2 and transcripts[0][1] == transcripts[1][1]
        )
        program = next(value for value in events if isinstance(value, CommandProgramResolved))
        assert program.status == "selected"
        assert program.program_form == "closed_commands"
        assert program.reason == "closed_over_open_tail_preferred"
        assert program.payload_owner is None
        assert [step.command_id for step in program.steps] == [
            "core.editing.select_all",
            "core.editing.backspace",
        ]
        admission = next(value for value in events if isinstance(value, CommandProgramAdmission))
        assert events.index(arbitration) < events.index(program) < events.index(admission)
        terminal = next(value for value in events if isinstance(value, CommandProgramOutcome))
        assert terminal.status == "success" and terminal.completed_steps == 2
        assert terminal.payload_source is None
        assert [
            (value.source, value.text)
            for value in events
            if isinstance(value, UtteranceRecognized)
        ] == list(transcripts)

        explanation = precedence_explanation(events, outcome)
        concise = explanation.render_concise()
        detailed = explanation.render_detailed()
        gui = explanation.render_gui()
        assert "selected closed_commands program" in concise
        assert "reason=closed_over_open_tail_preferred" in detailed
        assert "Command chain: core.editing.select_all → core.editing.backspace" in gui
        for rendered in (concise, detailed, gui):
            assert "edit.select_text" not in rendered
            assert "Qpayload" not in rendered
            assert "select all back" in rendered
    finally:
        assert manager.stop(time.monotonic() + 1)


@pytest.mark.parametrize("text", ("select all press enter", "copy press enter"))
def test_rejected_superseding_chain_never_revives_the_discarded_open_tail(text: str) -> None:
    event = timed_speech_end("rejected-selection-chain")
    provider = RestartQualityProvider((QualityAdapterResult("success", "wrong q0"),))
    manager = prepare_restart_quality(event, provider)
    backend = SelectionPrecedenceBackend()
    session = precedence_session(backend, manager, extra_specs=(copy_text_spec(),))
    try:
        outcome = session.process_speech_end(
            event,
            precedence_ticket(event, (("general", text),)),
        )
        events = drain(session)

        assert outcome.status == "rejected"
        assert outcome.primary_failure_reason == "program_step_not_sequence_safe"
        assert backend.plans == [] and backend.ops == []
        assert not any(isinstance(value, CommandMatched | PlanExecuted) for value in events)
        program = next(value for value in events if isinstance(value, CommandProgramResolved))
        assert program.status == "rejected"
        assert program.reason == "program_step_not_sequence_safe"
        assert provider.starts == [(event.utterance_id, "whole_utterance", 0)]
        quality = [value for value in events if isinstance(value, QualityRecognitionResolved)]
        assert [(value.purpose, value.use) for value in quality] == [
            ("whole_utterance", "discarded_q0"),
        ]
    finally:
        assert manager.stop(time.monotonic() + 1)


@pytest.mark.parametrize(
    ("text", "first_key"),
    (("select all back", "a"), ("copy paste", "c")),
)
def test_failed_superseding_chain_never_executes_its_old_selection_or_dictation_plan(
    text: str,
    first_key: str,
) -> None:
    event = timed_speech_end("failed-selection-chain")
    provider = RestartQualityProvider((QualityAdapterResult("success", "wrong q0"),))
    manager = prepare_restart_quality(event, provider)
    backend = SelectionPrecedenceBackend(fail_at=2)
    session = precedence_session(backend, manager, extra_specs=(copy_text_spec(),))
    try:
        outcome = session.process_speech_end(
            event,
            precedence_ticket(event, (("command_bias", text),)),
        )
        events = drain(session)

        assert outcome.status == "partial_failure"
        assert len(backend.plans) == 2
        assert [op for op in backend.ops if isinstance(op, OpKeyTap)] == [
            OpKeyTap(Chord(first_key, frozenset({"ctrl"}))),
        ]
        assert not any(isinstance(op, OpSelectText | OpText) for op in backend.ops)
        assert not any(isinstance(value, CommandMatched) for value in events)
        terminal = next(value for value in events if isinstance(value, CommandProgramOutcome))
        assert terminal.completed_steps == 1
        assert terminal.failed_step_index == 1
        assert terminal.payload_source is None
        assert provider.starts == [(event.utterance_id, "whole_utterance", 0)]
        quality = [value for value in events if isinstance(value, QualityRecognitionResolved)]
        assert [(value.purpose, value.use) for value in quality] == [
            ("whole_utterance", "discarded_q0"),
        ]
    finally:
        assert manager.stop(time.monotonic() + 1)


def test_explicit_selection_alias_restarts_quality_after_the_entire_prefix() -> None:
    event = timed_speech_end("explicit-selection-alias")
    provider = RestartQualityProvider(
        (
            QualityAdapterResult("success", "wrong whole utterance"),
            QualityAdapterResult("success", "all back"),
        )
    )
    manager = prepare_restart_quality(event, provider)
    backend = SelectionPrecedenceBackend()
    session = precedence_session(backend, manager)
    try:
        outcome = session.process_speech_end(
            event,
            precedence_ticket(event, (("general", "select text all back"),)),
        )
        events = drain(session)

        assert outcome.status == "success"
        assert len(backend.plans) == 1
        assert len(backend.ops) == 1 and isinstance(backend.ops[0], OpSelectText)
        assert backend.ops[0].target.text == "all back"
        program = next(value for value in events if isinstance(value, CommandProgramResolved))
        assert program.program_form == "open_tail_command_payload"
        assert program.payload_token_start == 2
        assert program.payload_word_start_sample == 200
        assert provider.starts == [
            (event.utterance_id, "whole_utterance", 0),
            (event.utterance_id, "explicit_payload", 180),
        ]
        quality = [value for value in events if isinstance(value, QualityRecognitionResolved)]
        assert [(value.purpose, value.use) for value in quality] == [
            ("whole_utterance", "discarded_because_payload"),
            ("explicit_payload", "timely_quality_payload"),
        ]
        assert quality[1].text == "all back"
        explanation = precedence_explanation(events, outcome)
        assert "selected open_tail_command_payload program" in explanation.render_concise()
        assert "Command with text: edit.select_text" in explanation.render_gui()
        assert '"all back"' in explanation.render_gui()
    finally:
        assert manager.stop(time.monotonic() + 1)


def test_blocked_q0_cannot_delay_or_change_closed_program_execution() -> None:
    finish_release = threading.Event()
    provider = FakeQualityProvider(
        QualityAdapterResult("success", "wrong quality command"),
        finish_release=finish_release,
    )
    manager = prepare_quality("closed-program", provider)
    event = speech_end("closed-program")
    backend = DryRunBackend()
    session = CommandSession(
        config(),
        closed_program_specs(),
        backend,
        quality_manager=manager,
    )
    ticket = manager.ticket_for(event.utterance_id)
    assert ticket is not None
    assert ticket.request_q0_finish()
    assert provider.finish_started.wait(timeout=1)

    started = time.perf_counter()
    outcome = session.process_speech_end(
        event,
        completed_recognition_ticket(event.utterance_id, "up two down three"),
    )
    elapsed = time.perf_counter() - started

    events = drain(session)
    quality = next(value for value in events if isinstance(value, QualityRecognitionResolved))
    assert elapsed < 0.1
    assert outcome.status == "success"
    assert quality.status == "cancelled"
    assert quality.use == "discarded_q0"
    assert quality.text is None
    assert len([value for value in events if isinstance(value, PlanExecuted)]) == 2
    assert len(backend.plans) == 2
    finish_release.set()
    assert manager.stop(time.monotonic() + 1)


def test_quality_text_rescues_a_command_missed_by_fast_recognition() -> None:
    provider = FakeQualityProvider(QualityAdapterResult("success", "up"))
    manager = prepare_quality("plain", provider)
    event = speech_end("plain")
    backend = DryRunBackend()
    consumer = RecordingMixedTextConsumer()
    session = CommandSession(
        config(),
        (up_spec(),),
        backend,
        quality_manager=manager,
        mixed_text_consumer=consumer,
    )

    outcome = session.process_speech_end(
        event,
        completed_recognition_ticket(event.utterance_id, "cup"),
    )

    events = drain(session)
    quality = next(value for value in events if isinstance(value, QualityRecognitionResolved))
    assert outcome.status == "success"
    assert outcome.text == "up"
    assert quality.status == "success"
    assert quality.use == "whole_utterance_candidate"
    assert quality.text == "up"
    assert quality.text_length == 2
    assert quality.canonical_start_sample == 0
    assert quality.canonical_end_sample == 160
    assert not consumer.handoffs
    assert [op for op in backend.ops if isinstance(op, OpKeyTap)] == [OpKeyTap(Chord("up"))]
    fallback = next(value for value in events if isinstance(value, QualityCommandFallbackResolved))
    assert fallback.decision == "command"
    assert fallback.reason == "quality_command_selected"
    assert fallback.quality_candidate_id == "plain:quality:top"
    arbitration = next(value for value in events if isinstance(value, RecognitionArbitrated))
    assert arbitration.selected_source == "quality"
    assert arbitration.candidate_count == 2
    assert len([value for value in events if isinstance(value, QualityRecognitionResolved)]) == 1
    assert events.index(quality) < events.index(fallback) < events.index(arbitration)
    assert manager.stop(time.monotonic() + 1)


def test_existing_open_tail_command_discards_whole_audio_q0_and_uses_general() -> None:
    provider = FakeQualityProvider(
        QualityAdapterResult("success", "m p s entirely wrong payload")
    )
    manager = prepare_quality("open-tail", provider)
    event = speech_end("open-tail")
    backend = DryRunBackend()
    session = CommandSession(
        config(),
        (formatter_spec(),),
        backend,
        quality_manager=manager,
    )

    outcome = session.process_speech_end(
        event,
        completed_recognition_ticket(
            event.utterance_id,
            "m p s player velocity",
        ),
    )

    events = drain(session)
    quality = next(value for value in events if isinstance(value, QualityRecognitionResolved))
    assert outcome.status == "success"
    assert outcome.text == "m p s player velocity"
    assert quality.status == "cancelled"
    assert quality.use == "discarded_because_payload"
    assert quality.text is None
    assert [value.text for value in backend.ops if hasattr(value, "text")] == [
        "mp_sPlayerVelocity"
    ]
    assert manager.stop(time.monotonic() + 1)


def test_open_tail_qpayload_changes_only_the_declared_slot() -> None:
    event = timed_speech_end("open-tail-quality")
    provider = RestartQualityProvider(
        (
            QualityAdapterResult("success", "discarded whole utterance"),
            QualityAdapterResult("success", "speed vector"),
        )
    )
    manager = prepare_restart_quality(event, provider)
    backend = DryRunBackend()
    session = CommandSession(
        config(),
        (formatter_spec(),),
        backend,
        quality_manager=manager,
    )

    outcome = session.process_speech_end(event, timed_ticket(event, mps_timing(event)))

    events = drain(session)
    quality = [value for value in events if isinstance(value, QualityRecognitionResolved)]
    program = next(value for value in events if isinstance(value, CommandProgramResolved))
    matched = next(value for value in events if isinstance(value, CommandMatched))
    assert outcome.status == "success"
    assert outcome.text == "m p s player velocity"
    assert [(value.purpose, value.use) for value in quality] == [
        ("whole_utterance", "discarded_because_payload"),
        ("explicit_payload", "timely_quality_payload"),
    ]
    assert quality[1].fallback_reason is None
    assert quality[1].canonical_start_sample == 300
    assert quality[1].canonical_end_sample == 1000
    assert quality[1].replayed_sample_count == 700
    assert program.payload_boundary_status == "validated"
    assert program.payload_word_start_sample == 400
    assert program.recognizer_input_start_sample == 300
    assert matched.command_id == "format.mps"
    assert matched.slot_values["text"] == ("speed", "vector")
    assert [value.text for value in backend.ops if hasattr(value, "text")] == [
        "mp_sSpeedVector"
    ]
    assert provider.starts == [
        (event.utterance_id, "whole_utterance", 0),
        (event.utterance_id, "explicit_payload", 300),
    ]
    assert b"".join(provider.sessions[1].accepted) == event.pcm[600:]
    assert manager.stop(time.monotonic() + 1)


def test_bias_cursor_prefix_uses_quality_tail_when_general_misses_command() -> None:
    event = timed_speech_end("bias-cursor-quality")
    provider = RestartQualityProvider(
        (
            QualityAdapterResult("success", "cursor before player count"),
            QualityAdapterResult("success", "player count"),
        )
    )
    manager = prepare_restart_quality(event, provider)
    loaded = load_command_packs(Path("config/commands"))
    spec = next(
        value for value in loaded.specs if value.id == "edit.cursor_before_text"
    )
    platform_context = caret_platform_context("alpha player count omega")
    backend = DryRunBackend(
        platform_context=platform_context,
        current_foreground_stamp=platform_context.windows.active_window,
    )
    session = CommandSession(
        config(),
        (spec,),
        backend,
        quality_manager=manager,
    )

    outcome = session.process_speech_end(event, bias_cursor_ticket(event))

    events = drain(session)
    quality = [value for value in events if isinstance(value, QualityRecognitionResolved)]
    matched = next(value for value in events if isinstance(value, CommandMatched))
    assert outcome.status == "success"
    assert matched.command_id == "edit.cursor_before_text"
    assert matched.source == "command_bias"
    target = matched.slot_values["phrase"]
    assert target["kind"] == "resolved_text_target"
    assert target["target_text_length"] == len("player count")
    assert target["source"] in {"selection", "document", "surrounding"}
    assert target["target_text"] == "player count"
    assert [(value.purpose, value.use) for value in quality] == [
        ("whole_utterance", "discarded_because_payload"),
        ("explicit_payload", "timely_quality_payload"),
    ]
    assert provider.starts == [
        (event.utterance_id, "whole_utterance", 0),
        (event.utterance_id, "explicit_payload", 180),
    ]
    assert len(backend.plans) == 1
    assert len(backend.plans[0].ops) == 1
    op = backend.plans[0].ops[0]
    assert isinstance(op, OpMoveCaretToText)
    assert op.edge == "before"
    assert op.target.text == "player count"
    assert manager.stop(time.monotonic() + 1)


def test_quality_cursor_payload_repairs_confirmed_spurious_leading_to() -> None:
    event = timed_speech_end("cursor-quality-leading-to")
    provider = RestartQualityProvider(
        (
            QualityAdapterResult("success", "discarded whole utterance"),
            QualityAdapterResult("success", "to load"),
        )
    )
    manager = prepare_restart_quality(event, provider)
    loaded = load_command_packs(Path("config/commands"))
    spec = next(
        value for value in loaded.specs if value.id == "edit.cursor_after_text"
    )
    platform_context = caret_platform_context("the most load bearing essentials")
    backend = DryRunBackend(
        platform_context=platform_context,
        current_foreground_stamp=platform_context.windows.active_window,
    )
    diagnostic_events: list[RuntimeEvent] = []
    session = CommandSession(
        config(),
        (spec,),
        backend,
        quality_manager=manager,
        diagnostic_event_sink=diagnostic_events.append,
    )
    fast_text = "cursor after load"

    outcome = session.process_speech_end(
        event,
        timed_ticket(
            event,
            token_timing(event, tuple(fast_text.split())),
            text=fast_text,
        ),
    )

    drain(session)
    quality = [
        value
        for value in diagnostic_events
        if isinstance(value, QualityRecognitionResolved)
    ]
    target_event = next(
        value
        for value in diagnostic_events
        if isinstance(value, TextTargetResolutionObserved)
    )
    assert outcome.status == "success"
    assert quality[-1].text == "to load"
    assert quality[-1].use == "timely_quality_payload"
    assert target_event.diagnostics.query == "load"
    assert (
        target_event.diagnostics.detail_code
        == "matched_after_quality_leading_to_repair"
    )
    op = backend.plans[0].ops[0]
    assert isinstance(op, OpMoveCaretToText)
    assert op.edge == "after"
    assert op.target.text == "load"
    assert manager.stop(time.monotonic() + 1)


def test_bias_open_tail_rejects_when_quality_tail_is_unavailable() -> None:
    event = timed_speech_end("bias-cursor-no-quality")
    provider = RestartQualityProvider(
        (
            QualityAdapterResult("success", "cursor before player count"),
            QualityAdapterResult("no_text"),
        )
    )
    manager = prepare_restart_quality(event, provider)
    loaded = load_command_packs(Path("config/commands"))
    spec = next(
        value for value in loaded.specs if value.id == "edit.cursor_before_text"
    )
    platform_context = caret_platform_context("alpha player count omega")
    backend = DryRunBackend(
        platform_context=platform_context,
        current_foreground_stamp=platform_context.windows.active_window,
    )
    session = CommandSession(
        config(),
        (spec,),
        backend,
        quality_manager=manager,
    )

    outcome = session.process_speech_end(event, bias_cursor_ticket(event))

    events = drain(session)
    quality = [value for value in events if isinstance(value, QualityRecognitionResolved)]
    rejection = next(value for value in events if isinstance(value, CommandRejected))
    assert outcome.status == "rejected"
    assert rejection.reason == "quality_payload_required"
    assert "fallback_reason=quality_no_text" in rejection.details
    assert quality[-1].purpose == "explicit_payload"
    assert quality[-1].use == "quality_required_unavailable"
    assert quality[-1].text is None
    assert quality[-1].fallback_reason == "quality_no_text"
    assert backend.plans == []
    assert manager.stop(time.monotonic() + 1)


def test_bias_open_tail_rejects_missing_timing_before_target_or_backend() -> None:
    event = timed_speech_end("bias-cursor-no-timing")
    provider = RestartQualityProvider(
        (QualityAdapterResult("success", "discarded whole utterance"),)
    )
    manager = prepare_restart_quality(event, provider)
    loaded = load_command_packs(Path("config/commands"))
    spec = next(
        value for value in loaded.specs if value.id == "edit.cursor_before_text"
    )
    platform_context = caret_platform_context("alpha player count omega")
    backend = DryRunBackend(
        platform_context=platform_context,
        current_foreground_stamp=platform_context.windows.active_window,
    )
    session = CommandSession(
        config(),
        (spec,),
        backend,
        quality_manager=manager,
    )

    outcome = session.process_speech_end(
        event,
        bias_cursor_ticket(event, timing_unavailable=True),
    )

    events = drain(session)
    rejection = next(value for value in events if isinstance(value, CommandRejected))
    program = next(
        value for value in events if isinstance(value, CommandProgramResolved)
    )
    assert outcome.status == "rejected"
    assert rejection.reason == "quality_payload_required"
    assert "fallback_reason=timing_unavailable" in rejection.details
    assert program.payload_boundary_status == "timing_unavailable"
    assert backend.plans == []
    assert provider.starts == [
        (event.utterance_id, "whole_utterance", 0),
    ]
    assert manager.stop(time.monotonic() + 1)


def test_consumer_gated_directive_payload_never_starts_qpayload() -> None:
    event = timed_speech_end("directive-gated")
    provider = RestartQualityProvider(
        (QualityAdapterResult("success", "discarded directive q0"),)
    )
    manager = prepare_restart_quality(event, provider)
    session = CommandSession(
        config(),
        (),
        DryRunBackend(),
        quality_manager=manager,
    )
    tokens = ("caps", "on", "no", "space", "hello")
    timing = CandidateTiming(
        event.utterance_id,
        "general",
        16000,
        tuple(
            TimedWord(token, token, SampleSpan(index * 100, index * 100 + 80))
            for index, token in enumerate(tokens)
        ),
        True,
    )

    outcome = session.process_speech_end(
        event,
        timed_ticket(event, timing, text=" ".join(tokens)),
    )

    events = drain(session)
    quality = [value for value in events if isinstance(value, QualityRecognitionResolved)]
    program = next(value for value in events if isinstance(value, CommandProgramResolved))
    assert outcome.status == "unsupported"
    assert len(quality) == 1
    assert quality[0].use == "discarded_q0"
    assert provider.starts == [(event.utterance_id, "whole_utterance", 0)]
    assert program.payload_boundary_status == "not_computed"
    assert program.recognizer_input_start_sample is None
    assert manager.stop(time.monotonic() + 1)


def test_recording_consumer_activates_directive_qpayload_without_live_commit() -> None:
    event = timed_speech_end("directive-recording")
    provider = RestartQualityProvider(
        (
            QualityAdapterResult("success", "discarded directive q0"),
            QualityAdapterResult("success", "quality hello"),
        )
    )
    manager = prepare_restart_quality(event, provider)
    consumer = RecordingMixedTextConsumer()
    tokens = ("caps", "on", "no", "space", "hello")
    session = CommandSession(
        config(),
        (),
        DryRunBackend(),
        quality_manager=manager,
        mixed_text_consumer=consumer,
    )

    outcome = session.process_speech_end(
        event,
        timed_ticket(event, token_timing(event, tokens), text=" ".join(tokens)),
    )

    events = drain(session)
    quality = [value for value in events if isinstance(value, QualityRecognitionResolved)]
    consumed = next(value for value in events if isinstance(value, MixedTextConsumed))
    assert outcome.status == "success"
    assert [(value.purpose, value.use) for value in quality] == [
        ("whole_utterance", "discarded_because_payload"),
        ("explicit_payload", "timely_quality_payload"),
    ]
    assert provider.starts == [
        (event.utterance_id, "whole_utterance", 0),
        (event.utterance_id, "explicit_payload", 380),
    ]
    assert len(consumer.handoffs) == 1
    handoff = consumer.handoffs[0]
    assert handoff.payload is not None
    assert handoff.payload.text == "quality hello"
    assert handoff.payload.source == "quality"
    assert handoff.execution_observation is None
    assert consumed.consumed
    assert not consumed.committed
    assert manager.stop(time.monotonic() + 1)


def test_quality_completion_during_observation_cannot_race_a_second_handoff() -> None:
    event = timed_speech_end("quality-during-observation")
    provider = RestartQualityProvider(
        (
            QualityAdapterResult("success", "discarded q0"),
            QualityAdapterResult("success", "quality payload"),
        )
    )
    manager = prepare_restart_quality(event, provider)
    backend = WaitForPayloadObservationBackend(provider)
    consumer = RecordingMixedTextConsumer()
    tokens = ("up", "two", "down", "three", "no", "space", "hello")
    session = CommandSession(
        config(),
        closed_program_specs(),
        backend,
        quality_manager=manager,
        mixed_text_consumer=consumer,
    )

    outcome = session.process_speech_end(
        event,
        timed_ticket(event, token_timing(event, tokens), text=" ".join(tokens)),
    )

    events = drain(session)
    observations = [
        value for value in events if isinstance(value, ExecutionObservationCaptured)
    ]
    consumed = [value for value in events if isinstance(value, MixedTextConsumed)]
    assert outcome.status == "success"
    assert len(observations) == 1
    assert observations[0].status == "captured"
    assert len(consumed) == 1
    assert len(consumer.handoffs) == 1
    assert consumer.handoffs[0].payload is not None
    assert consumer.handoffs[0].payload.text == "quality payload"
    assert [request.reason for request in backend.capture_requests] == [
        "barrier",
        "execution_observation",
    ]
    assert manager.stop(time.monotonic() + 1)


def test_command_failure_cancels_started_qpayload_before_observation_or_handoff() -> None:
    event = timed_speech_end("command-fails-after-qpayload-start")
    payload_release = threading.Event()
    provider = RestartQualityProvider(
        (
            QualityAdapterResult("success", "discarded q0"),
            QualityAdapterResult("success", "must not be consumed"),
        ),
        payload_finish_release=payload_release,
    )
    manager = prepare_restart_quality(event, provider)
    backend = SecondExecutionFailsBackend()
    consumer = RecordingMixedTextConsumer()
    tokens = ("up", "two", "down", "three", "no", "space", "hello")
    session = CommandSession(
        config(),
        closed_program_specs(),
        backend,
        quality_manager=manager,
        mixed_text_consumer=consumer,
    )

    outcome = session.process_speech_end(
        event,
        timed_ticket(event, token_timing(event, tokens), text=" ".join(tokens)),
    )
    payload_release.set()

    events = drain(session)
    quality = [value for value in events if isinstance(value, QualityRecognitionResolved)]
    terminal = next(
        value for value in events if isinstance(value, CommandProgramOutcome)
    )
    assert outcome.status == "partial_failure"
    assert terminal.completed_steps == 1
    assert terminal.failed_step_index == 1
    assert [(value.purpose, value.use) for value in quality] == [
        ("whole_utterance", "discarded_because_payload"),
        ("explicit_payload", "general_fallback"),
    ]
    assert quality[1].fallback_reason == "cancelled"
    assert not any(isinstance(value, ExecutionObservationCaptured) for value in events)
    assert not any(isinstance(value, MixedTextConsumed) for value in events)
    assert consumer.handoffs == ()
    assert manager.stop(time.monotonic() + 1)


def test_late_qpayload_cannot_revise_an_executed_open_tail_command() -> None:
    event = timed_speech_end("open-tail-late")
    payload_release = threading.Event()
    provider = RestartQualityProvider(
        (
            QualityAdapterResult("success", "discarded q0"),
            QualityAdapterResult("success", "late replacement"),
        ),
        payload_finish_release=payload_release,
    )
    manager = prepare_restart_quality(
        event,
        provider,
        payload_finalize_timeout_ms=20,
        monotonic=lambda: (
            event.ended_at_monotonic + 1.0
            if provider.payload_finish_started.is_set()
            else event.ended_at_monotonic
        ),
    )
    backend = DryRunBackend()
    session = CommandSession(
        config(),
        (formatter_spec(),),
        backend,
        quality_manager=manager,
    )

    outcome = session.process_speech_end(event, timed_ticket(event, mps_timing(event)))
    events = drain(session)

    payload_quality = next(
        value
        for value in events
        if isinstance(value, QualityRecognitionResolved)
        and value.purpose == "explicit_payload"
    )
    assert outcome.status == "success"
    assert payload_quality.fallback_reason == "quality_deadline"
    assert [value.text for value in backend.ops if hasattr(value, "text")] == [
        "mp_sPlayerVelocity"
    ]

    assert provider.payload_finish_started.is_set()
    payload_release.set()
    late = session.events.get(timeout=1)
    assert isinstance(late, QualityRecognitionSuppressed)
    assert late.purpose == "explicit_payload"
    assert not hasattr(late, "text")
    assert [value.text for value in backend.ops if hasattr(value, "text")] == [
        "mp_sPlayerVelocity"
    ]
    assert manager.stop(event.ended_at_monotonic + 2.0)


def test_disabled_quality_emits_provenance_rich_general_fallback() -> None:
    manager = QualityRecognitionManager(
        None,
        RecognizerProfile(),
        unavailable_detail="quality model missing",
    )
    manager.start()
    event = speech_end("disabled")
    frame = speech_frame(event)
    manager.begin_utterance(
        SpeechStart(event.utterance_id, event.started_at_monotonic, 0)
    )
    assert not manager.accept_frame(frame)
    manager.finalize_utterance(event)
    consumer = RecordingMixedTextConsumer()
    session = CommandSession(
        config(),
        (up_spec(),),
        DryRunBackend(),
        quality_manager=manager,
        mixed_text_consumer=consumer,
    )

    outcome = session.process_speech_end(
        event,
        completed_recognition_ticket(event.utterance_id, "ordinary words"),
    )

    quality = next(
        value
        for value in drain(session)
        if isinstance(value, QualityRecognitionResolved)
    )
    assert outcome.text == "ordinary words"
    assert quality.status == "disabled"
    assert quality.use == "general_fallback"
    assert quality.provider_id is None
    assert quality.text == "ordinary words"
    assert quality.text_length == len("ordinary words")
    assert quality.detail == "quality model missing"
    assert len(consumer.handoffs) == 1
    assert manager.stop(time.monotonic() + 1)


def test_deadline_emits_unknown_then_diagnostic_only_late_timing() -> None:
    finish_release = threading.Event()
    provider = FakeQualityProvider(
        QualityAdapterResult("success", "up"),
        finish_release=finish_release,
    )
    event = speech_end("late-diagnostic")
    manager = QualityRecognitionManager(
        provider,
        RecognizerProfile(),
        fast_finalize_timeout_ms=20,
        monotonic=lambda: (
            event.ended_at_monotonic + 1.0
            if provider.finish_started.is_set()
            else event.ended_at_monotonic
        ),
    )
    manager.start()
    manager.begin_utterance(
        SpeechStart(event.utterance_id, event.started_at_monotonic, 0)
    )
    assert manager.accept_frame(speech_frame(event))
    manager.finalize_utterance(event)
    consumer = RecordingMixedTextConsumer()
    session = CommandSession(
        config(),
        (up_spec(),),
        DryRunBackend(),
        quality_manager=manager,
        mixed_text_consumer=consumer,
    )
    ticket = manager.ticket_for(event.utterance_id)
    assert ticket is not None
    assert ticket.request_q0_finish()
    assert provider.finish_started.wait(timeout=1)

    session.process_speech_end(
        event,
        completed_recognition_ticket(event.utterance_id, "general fallback"),
    )

    events = drain(session)
    resolved_events = [value for value in events if isinstance(value, QualityRecognitionResolved)]
    assert len(resolved_events) == 1
    resolved = resolved_events[0]
    assert resolved.status == "deadline_exceeded"
    assert not resolved.decode_duration_known
    assert resolved.finalize_budget_ms == 20
    assert len(consumer.handoffs) == 1
    assert consumer.handoffs[0].payload.text == "general fallback"
    assert not session.backend.ops
    assert next(value for value in events if isinstance(value, QualityCommandFallbackResolved)).decision == "dictation"

    finish_release.set()
    late = session.events.get(timeout=1)
    assert isinstance(late, QualityRecognitionSuppressed)
    assert late.status == "success"
    assert late.decode_duration_ms >= 0.0
    assert late.deadline_lateness_ms >= 0.0
    assert not hasattr(late, "text")
    assert not session.backend.ops
    assert len(consumer.handoffs) == 1
    assert manager.ticket_for(event.utterance_id) is None
    assert manager.stop(event.ended_at_monotonic + 2.0)


def test_audio_producer_offers_fast_lane_before_quality_lane() -> None:
    admission_order: list[str] = []
    event = speech_end("offer-order")
    source = OneUtteranceSource(event)
    immediate = RecordingStreamingManager(
        RecordingImmediateAdapter(),
        RecognizerProfile(),
        admission_order,
    )
    provider = FakeQualityProvider(QualityAdapterResult("success", "quality"))
    quality = RecordingQualityManager(
        provider,
        RecognizerProfile(),
        admission_order,
    )
    session = CommandSession(
        config(),
        (up_spec(),),
        DryRunBackend(),
        audio_source=source,
        recognition_manager=immediate,
        quality_manager=quality,
    )

    session.start()
    session.join(timeout=1)
    session.stop()

    assert admission_order == ["fast", "quality"]
    assert immediate.diagnostics().frame_admission_failures == 0
    assert quality.diagnostics().frame_admission_failures == 0


def test_quality_worker_startup_failure_does_not_disable_immediate_session() -> None:
    source = EmptySource()
    immediate = StreamingRecognitionManager(
        RecordingImmediateAdapter(),
        RecognizerProfile(),
    )
    quality = FailingQualityManager(None, RecognizerProfile())
    session = CommandSession(
        config(),
        (up_spec(),),
        DryRunBackend(),
        audio_source=source,
        recognition_manager=immediate,
        quality_manager=quality,
    )

    session.start()

    assert source.started
    assert session.quality_manager is None
    assert session.startup_diagnostics == (
        (
            "quality recognition unavailable; using general fallback: "
            "RuntimeError"
        ),
    )
    assert immediate.state == "running"
    session.stop()


def prepare_quality(
    utterance_id: str,
    provider: FakeQualityProvider,
) -> QualityRecognitionManager:
    manager = QualityRecognitionManager(provider, RecognizerProfile())
    manager.start()
    event = speech_end(utterance_id)
    manager.begin_utterance(
        SpeechStart(event.utterance_id, event.started_at_monotonic, 0)
    )
    assert manager.accept_frame(speech_frame(event))
    manager.finalize_utterance(event)
    return manager


def prepare_restart_quality(
    event: SpeechEnd,
    provider: RestartQualityProvider,
    *,
    fast_finalize_timeout_ms: int = 10_000,
    payload_finalize_timeout_ms: int = 1000,
    monotonic: Callable[[], float] = time.monotonic,
) -> QualityRecognitionManager:
    manager = QualityRecognitionManager(
        provider,
        RecognizerProfile(),
        # Behavior-focused restart tests must not race a busy CI runner's scheduler.
        fast_finalize_timeout_ms=fast_finalize_timeout_ms,
        payload_finalize_timeout_ms=payload_finalize_timeout_ms,
        monotonic=monotonic,
    )
    manager.start()
    manager.begin_utterance(
        SpeechStart(event.utterance_id, event.started_at_monotonic, 0)
    )
    assert manager.accept_frame(speech_frame(event))
    manager.finalize_utterance(event)
    return manager


def speech_end(utterance_id: str) -> SpeechEnd:
    now = time.monotonic()
    return SpeechEnd(
        utterance_id,
        now,
        now + 0.001,
        b"\0\0" * 160,
        AudioFormat(16000, 1, 2),
        "end_silence",
    )


def timed_speech_end(utterance_id: str) -> SpeechEnd:
    now = time.monotonic()
    return SpeechEnd(
        utterance_id,
        now,
        now + 0.001,
        b"\0\0" * 1000,
        AudioFormat(16000, 1, 2),
        "end_silence",
    )


def bias_cursor_ticket(
    event: SpeechEnd,
    *,
    timing_unavailable: bool = False,
) -> RecognitionTicket:
    general_profile = RecognizerProfile()
    bias_profile = RecognizerProfile(source="command_bias")
    general_text = "cursor me for player count"
    bias_text = "cursor before [unk] pound"
    general = successful_recognition_outcome(
        event.utterance_id,
        general_profile,
        general_text,
        timing=token_timing(event, tuple(general_text.split())),
    )
    bias = successful_recognition_outcome(
        event.utterance_id,
        bias_profile,
        bias_text,
        bias_vocabulary_mode="command_plus_context",
        contains_unknown=True,
        timing=(
            CandidateTiming(
                event.utterance_id,
                "command_bias",
                event.format.sample_rate,
                (),
                False,
                "missing_word_results",
            )
            if timing_unavailable
            else token_timing(
                event,
                tuple(bias_text.split()),
                source="command_bias",
            )
        ),
    )
    ticket = RecognitionTicket(
        event.utterance_id,
        (general_profile, bias_profile),
    )
    ticket.complete(
        StreamingRecognitionOutcome(
            event.utterance_id,
            (*general.sources, *bias.sources),
            (*general.candidates, *bias.candidates),
        )
    )
    return ticket


def caret_platform_context(text: str) -> PlatformContextSnapshot:
    active = WindowRef("dryrun", "active")
    info = WindowInfo(
        active,
        title="Editor",
        app_name="Notepad",
        is_active=True,
        is_visible=True,
    )
    return PlatformContextSnapshot(
        windows=WindowCatalog(active_window=active, windows=(info,)),
        selection=SelectionContext(text="", is_collapsed=True),
        surrounding_text=SurroundingTextContext(before="", after=text),
        capabilities=CapabilityReport(
            can_list_windows=True,
            can_get_selection_text=True,
            can_get_surrounding_text=True,
            can_move_caret_to_text=True,
        ),
    )


def mps_timing(event: SpeechEnd) -> CandidateTiming:
    tokens = ("m", "p", "s", "player", "velocity")
    spans = (
        SampleSpan(0, 50),
        SampleSpan(100, 150),
        SampleSpan(200, 300),
        SampleSpan(400, 500),
        SampleSpan(600, 700),
    )
    return CandidateTiming(
        event.utterance_id,
        "general",
        event.format.sample_rate,
        tuple(
            TimedWord(token, token, span)
            for token, span in zip(tokens, spans, strict=True)
        ),
        True,
    )


def token_timing(
    event: SpeechEnd,
    tokens: tuple[str, ...],
    *,
    source: RecognitionSource = "general",
) -> CandidateTiming:
    return CandidateTiming(
        event.utterance_id,
        source,
        event.format.sample_rate,
        tuple(
            TimedWord(
                token,
                token,
                SampleSpan(index * 100, index * 100 + 80),
            )
            for index, token in enumerate(tokens)
        ),
        True,
    )


def timed_ticket(
    event: SpeechEnd,
    timing: CandidateTiming,
    *,
    text: str = "m p s player velocity",
) -> RecognitionTicket:
    profile = RecognizerProfile()
    ticket = RecognitionTicket(event.utterance_id, (profile,))
    ticket.complete(
        successful_recognition_outcome(
            event.utterance_id,
            profile,
            text,
            timing=timing,
        )
    )
    return ticket


def wait_for(predicate: object, timeout: float = 1.0) -> bool:
    assert callable(predicate)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return bool(predicate())


def speech_frame(event: SpeechEnd) -> SpeechFrame:
    return SpeechFrame(
        event.utterance_id,
        AudioChunk(event.pcm, event.format, event.started_at_monotonic, 0),
        True,
    )


def config() -> AppConfig:
    return AppConfig(
        audio=AudioConfig(),
        endpointing=EndpointingConfig(),
        debug=DebugConfig(),
    )


def precedence_session(
    backend: DryRunBackend,
    quality_manager: QualityRecognitionManager,
    *,
    extra_specs: tuple[CommandSpec, ...] = (),
    mixed_text_consumer: RecordingMixedTextConsumer | None = None,
    diagnostic_event_sink: Callable[[RuntimeEvent], None] | None = None,
) -> CommandSession:
    # Real multi-source diagnostics and shipped packs exercise production routing.
    loaded = load_command_packs(Path("config/commands"))
    assert not loaded.has_errors
    recognition = MultiSourceStreamingRecognitionManager(
        tuple(
            StreamingRecognitionManager(
                RecordingImmediateAdapter(),
                RecognizerProfile(source=source),
            )
            for source in ("general", "command_bias")
        ),
        bias_vocabulary_mode="command",
    )
    app_config = config()
    return CommandSession(
        app_config,
        (*loaded.specs, *extra_specs),
        backend,
        quality_manager=quality_manager,
        recognition_manager=recognition,
        mixed_text_consumer=mixed_text_consumer,
        diagnostic_event_sink=diagnostic_event_sink,
        public_event_policy=app_config.debug.sensitive_policy,
    )


def precedence_ticket(
    event: SpeechEnd,
    transcripts: tuple[tuple[RecognitionSource, str], ...],
) -> RecognitionTicket:
    # Completed source lanes retain timings without starting recognizer workers.
    profiles = tuple(RecognizerProfile(source=source) for source, _text in transcripts)
    outcomes = tuple(
        successful_recognition_outcome(
            event.utterance_id,
            profile,
            text,
            bias_vocabulary_mode="command" if source == "command_bias" else None,
            timing=token_timing(event, tuple(text.split()), source=source),
        )
        for profile, (source, text) in zip(profiles, transcripts, strict=True)
    )
    ticket = RecognitionTicket(event.utterance_id, profiles)
    ticket.complete(
        StreamingRecognitionOutcome(
            event.utterance_id,
            tuple(source for outcome in outcomes for source in outcome.sources),
            tuple(candidate for outcome in outcomes for candidate in outcome.candidates),
        )
    )
    return ticket


def precedence_explanation(
    events: list[RuntimeEvent],
    outcome: UtteranceOutcome,
) -> UtteranceExplanation:
    # Project the actual session events so stale exact-match diagnostics cannot hide.
    entries: list[ExplanationEntry] = []
    for event in events:
        entries.extend(project_runtime_event(event, sequence_start=len(entries)))
    return UtteranceExplanation(
        utterance_id=outcome.utterance_id,
        entries=tuple(entries),
        terminal_status=outcome.status,
        terminal_stage=outcome.terminal_stage,
        primary_failure_reason=outcome.primary_failure_reason,
        secondary_failure_reason=outcome.secondary_failure_reason,
        gap_layers=(),
        truncated=False,
        projection_errors=0,
        terminal_text=outcome.text,
    )


def copy_text_spec() -> CommandSpec:
    return CommandSpec(
        id="test.copy_text",
        spoken_patterns=("copy <text>",),
        slots={"text": SlotSpec("text", "dictation")},
        steps=(TextStep("{text}"),),
        auto_release=False,
    )


def up_spec() -> CommandSpec:
    return CommandSpec(
        id="nav.up",
        spoken_patterns=("up",),
        slots={},
        steps=(KeyStep(Chord("up")),),
    )


def closed_program_specs() -> tuple[CommandSpec, ...]:
    composition = CommandComposition(sequence_policy="sequence_safe")
    return (
        CommandSpec(
            id="nav.up_two",
            spoken_patterns=("up two",),
            slots={},
            steps=(KeyStep(Chord("up"), repeat_expr=2),),
            composition=composition,
        ),
        CommandSpec(
            id="nav.down_three",
            spoken_patterns=("down three",),
            slots={},
            steps=(KeyStep(Chord("down"), repeat_expr=3),),
            composition=composition,
        ),
    )


def formatter_spec() -> CommandSpec:
    return CommandSpec(
        id="format.mps",
        spoken_patterns=("m p s <text>",),
        slots={"text": SlotSpec("text", "dictation")},
        steps=(
            InsertIdentifierStep(
                "text",
                IdentifierStyle(case="pascal", prefix="mp_s"),
            ),
        ),
    )


def drain(session: CommandSession) -> list[RuntimeEvent]:
    events: list[RuntimeEvent] = []
    while True:
        try:
            events.append(session.events.get_nowait())
        except queue.Empty:
            return events


class FakeQualityProvider:
    def __init__(
        self,
        result: QualityAdapterResult,
        *,
        finish_release: threading.Event | None = None,
    ) -> None:
        self.info = QualityProviderInfo(
            "fake",
            "fake-model",
            "local",
            True,
            True,
            True,
            emits_cased_text=False,
        )
        self.result = result
        self.finish_release = finish_release
        self.finish_started = threading.Event()
        self.session: FakeQualitySession | None = None

    def start_session(
        self,
        *,
        utterance_id: str,
        purpose: QualityPurpose,
        profile: RecognizerProfile,
        origin_sample: int,
    ) -> FakeQualitySession:
        del purpose, profile
        assert origin_sample == 0
        self.session = FakeQualitySession(
            f"{utterance_id}:q0",
            self.result,
            self.finish_release,
            self.finish_started,
        )
        return self.session

    def close(self) -> None:
        pass


class FakeQualitySession:
    def __init__(
        self,
        session_id: str,
        result: QualityAdapterResult,
        finish_release: threading.Event | None,
        finish_started: threading.Event,
    ) -> None:
        self.session_id = session_id
        self.result = result
        self.finish_release = finish_release
        self.finish_started = finish_started
        self.accepted: list[bytes] = []

    def accept_audio(self, pcm: bytes) -> None:
        self.accepted.append(pcm)

    def finish(self) -> QualityAdapterResult:
        self.finish_started.set()
        if self.finish_release is not None:
            assert self.finish_release.wait(timeout=2)
        return self.result

    def cancel(self) -> None:
        pass

    def close(self) -> None:
        pass


class RestartQualityProvider:
    def __init__(
        self,
        results: tuple[QualityAdapterResult, ...],
        *,
        payload_finish_release: threading.Event | None = None,
    ) -> None:
        self.info = QualityProviderInfo(
            "restart-fake",
            "one-resident-model",
            "local",
            True,
            True,
            True,
            emits_cased_text=False,
        )
        self.results = deque(results)
        self.payload_finish_release = payload_finish_release
        self.payload_finish_started = threading.Event()
        self.starts: list[tuple[str, QualityPurpose, int]] = []
        self.sessions: list[RestartQualitySession] = []

    def start_session(
        self,
        *,
        utterance_id: str,
        purpose: QualityPurpose,
        profile: RecognizerProfile,
        origin_sample: int,
    ) -> RestartQualitySession:
        del profile
        self.starts.append((utterance_id, purpose, origin_sample))
        session = RestartQualitySession(
            f"{utterance_id}:{purpose}:q{len(self.sessions) + 1}",
            self.results.popleft(),
            (
                self.payload_finish_release
                if purpose == "explicit_payload"
                else None
            ),
            (
                self.payload_finish_started
                if purpose == "explicit_payload"
                else None
            ),
        )
        self.sessions.append(session)
        return session

    def close(self) -> None:
        pass


class RestartQualitySession:
    def __init__(
        self,
        session_id: str,
        result: QualityAdapterResult,
        finish_release: threading.Event | None,
        finish_started: threading.Event | None,
    ) -> None:
        self.session_id = session_id
        self.result = result
        self.finish_release = finish_release
        self.finish_started = finish_started
        self.accepted: list[bytes] = []
        self.closed = False
        self.finish_calls = 0

    def accept_audio(self, pcm: bytes) -> None:
        self.accepted.append(pcm)

    def finish(self) -> QualityAdapterResult:
        self.finish_calls += 1
        if self.finish_started is not None:
            self.finish_started.set()
        if self.finish_release is not None:
            assert self.finish_release.wait(timeout=2)
        return self.result

    def cancel(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class WaitForPayloadObservationBackend(DryRunBackend):
    def __init__(self, provider: RestartQualityProvider) -> None:
        super().__init__()
        self._provider = provider

    def capture_context(self, request):  # type: ignore[no-untyped-def]
        if self.capture_call_count == 1:
            assert wait_for(
                lambda: len(self._provider.sessions) == 2
                and self._provider.sessions[1].closed
            )
        return super().capture_context(request)


class SelectionPrecedenceBackend(DryRunBackend):
    def __init__(
        self,
        *,
        semantic_selection: bool = True,
        fail_at: int | None = None,
    ) -> None:
        super().__init__()
        self.platform_context = replace(
            self.platform_context,
            selection=SelectionContext(text="", is_collapsed=True),
            surrounding_text=SurroundingTextContext(
                before="alpha all back omega chapter title",
                after="",
            ),
        )
        self._semantic_selection = semantic_selection
        self._fail_at = fail_at
        self._execute_calls = 0

    def info(self) -> BackendInfo:
        info = super().info()
        return replace(
            info,
            capabilities=replace(
                info.capabilities,
                can_select_text_range=self._semantic_selection,
            ),
        )

    def execute(
        self,
        plan: ActionPlan,
        cancel: threading.Event | None = None,
    ) -> ExecutionResult:
        # Inject a step failure without ever running its operations or a fallback.
        self._execute_calls += 1
        if self._execute_calls == self._fail_at:
            self.plans.append(plan)
            return ExecutionResult(
                "error",
                "injected chain-step failure",
                total_ops=platform_effect_count(plan.ops),
            )
        return super().execute(plan, cancel)


class FailingSymbolBackend(DryRunBackend):
    def __init__(self, status: ExecutionStatus) -> None:
        super().__init__()
        self._status = status

    def execute(
        self,
        plan: ActionPlan,
        cancel: threading.Event | None = None,
    ) -> ExecutionResult:
        # Change focus or cancel only after capture, exercising real effect-boundary guards.
        if self._status == "precondition_failed":
            self.current_foreground_stamp = WindowRef("dryrun", "different-window")
        elif self._status == "interrupted":
            assert cancel is not None
            cancel.set()
        else:
            self.plans.append(plan)
            return ExecutionResult(
                self._status,
                "injected symbol insertion failure",
                total_ops=platform_effect_count(plan.ops),
            )
        return super().execute(plan, cancel)


class SecondExecutionFailsBackend(DryRunBackend):
    def __init__(self) -> None:
        super().__init__()
        self._execute_calls = 0

    def execute(self, plan, cancel=None):  # type: ignore[no-untyped-def]
        self._execute_calls += 1
        if self._execute_calls == 2:
            self.plans.append(plan)
            return ExecutionResult(
                "error",
                "injected second-command failure",
                executed_ops=0,
                total_ops=3,
            )
        return super().execute(plan, cancel)


class RecordingImmediateAdapter:
    def start_utterance(self, profile: RecognizerProfile) -> None:
        del profile

    def accept_audio(self, pcm: bytes) -> None:
        del pcm

    def finish_utterance(self) -> AdapterFinalResult:
        return AdapterFinalResult("success", "up")

    def abort_utterance(self) -> None:
        pass

    def close(self) -> None:
        pass


class RecordingStreamingManager(StreamingRecognitionManager):
    def __init__(
        self,
        adapter: RecordingImmediateAdapter,
        profile: RecognizerProfile,
        admission_order: list[str],
    ) -> None:
        super().__init__(adapter, profile)
        self.admission_order = admission_order

    def accept_frame(self, event: SpeechFrame) -> bool:
        self.admission_order.append("fast")
        return super().accept_frame(event)


class RecordingQualityManager(QualityRecognitionManager):
    def __init__(
        self,
        provider: FakeQualityProvider,
        profile: RecognizerProfile,
        admission_order: list[str],
    ) -> None:
        super().__init__(provider, profile)
        self.admission_order = admission_order

    def accept_frame(self, event: SpeechFrame) -> bool:
        self.admission_order.append("quality")
        return super().accept_frame(event)


class OneUtteranceSource:
    def __init__(self, event: SpeechEnd) -> None:
        self.event = event

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def __iter__(self) -> Iterator[SpeechStart | SpeechFrame | SpeechEnd]:
        yield SpeechStart(
            self.event.utterance_id,
            self.event.started_at_monotonic,
            0,
        )
        yield speech_frame(self.event)
        yield self.event


class EmptySource:
    def __init__(self) -> None:
        self.started = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        pass

    def __iter__(self) -> Iterator[SpeechStart | SpeechFrame | SpeechEnd]:
        return iter(())


class FailingQualityManager(QualityRecognitionManager):
    def start(self) -> None:
        raise RuntimeError("quality worker could not start")
