# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue

import pytest
from test_session_quality import closed_program_specs

from tests.test_command_session_m13b2 import (
    completed_dual_ticket,
    config,
    idle_dual_manager,
    speech_end,
)
from voice_muffin.gui.explanation_watch import ExplanationWatchManager
from voice_muffin.gui.logs import build_gui_log_record, curate_log_card
from voice_muffin.gui.presenter import ExplanationUpdatedMsg, GuiMessage, Presenter
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.runtime.events import UtteranceOutcome, UtteranceStatus
from voice_muffin.runtime.explanation import ExplanationCollector
from voice_muffin.runtime.mixed_text import RecordingMixedTextConsumer
from voice_muffin.runtime.session import CommandSession


@pytest.mark.parametrize(
    ("general_text", "bias_text", "reason"),
    (
        (
            "up two no space cat hello",
            "up two no space cap hello",
            "incompatible_actionable_programs",
        ),
        (
            "up two no space cap hello",
            "up two no space cap",
            "incompatible_actionable_command_families",
        ),
    ),
)
def test_command_directive_conflict_reaches_logs_without_a_selected_transcript(
    general_text: str, bias_text: str, reason: str,
) -> None:
    collector = ExplanationCollector()
    messages: queue.Queue[GuiMessage] = queue.Queue()
    watcher = ExplanationWatchManager(
        collector, messages.put, session_generation=1, next_ordinal=lambda: 1,
    )
    backend = DryRunBackend()
    consumer = RecordingMixedTextConsumer()
    session = CommandSession(
        config(), closed_program_specs(), backend,
        recognition_manager=idle_dual_manager(),
        mixed_text_consumer=consumer,
        diagnostic_event_sink=collector.submit,
    )
    collector.start()
    try:
        event = speech_end("directive-conflict")
        outcome = session.process_speech_end(
            event,
            completed_dual_ticket(
                event.utterance_id, general_text=general_text, bias_text=bias_text,
            ),
        )
        assert outcome.status == "rejected"
        assert outcome.primary_failure_reason == "recognition_ambiguous"
        assert outcome.text == ""
        assert backend.ops == []
        assert consumer.handoffs == ()

        # Exercise both admission gates, not just the card projection in isolation.
        watcher.on_runtime_event(outcome)
        assert watcher.retained_count == 1
        message = messages.get(timeout=2.0)
        assert isinstance(message, ExplanationUpdatedMsg)
        presenter = Presenter()
        presenter.apply(message)
        assert len(presenter.state.log_records) == 1
        record = presenter.state.log_records[0]
        card = curate_log_card(record)
        lines = {line.line_id: line for section in card.sections for line in section.lines}
        assert general_text in lines["recognition.general"].sentence
        assert bias_text in lines["recognition.command_bias"].sentence
        assert lines["arbitration.headline"].sentence.startswith("No action:")
        assert "Rejected before any effect" in lines["outcome.terminal"].sentence
        assert card.terminal_status == "rejected"
        assert card.transcript is None
        assert reason in record.concise_text
        assert general_text in record.concise_text
        assert bias_text in record.concise_text
    finally:
        watcher.stop(timeout=1.0)
        assert collector.shutdown(timeout=1.0)


@pytest.mark.parametrize(
    ("status", "reason", "text", "text_length", "visible"),
    (
        ("rejected", "recognition_timeout", "", 0, True),
        ("internal_error", "internal_error", "", 0, True),
        ("rejected", "recognition_no_speech", "", 0, False),
        ("rejected", "recognition_no_text", "", 0, False),
        ("success", None, "", 0, False),
        ("success", None, "   ", 3, False),
        ("mic_asleep", "mic_asleep", "", 0, False),
        ("success", None, "", 8, True),
    ),
)
def test_watcher_and_presenter_distinguish_empty_failures_from_noise(
    status: UtteranceStatus,
    reason: str | None,
    text: str,
    text_length: int,
    visible: bool,
) -> None:
    collector = ExplanationCollector()
    messages: queue.Queue[GuiMessage] = queue.Queue()
    watcher = ExplanationWatchManager(
        collector, messages.put, session_generation=1, next_ordinal=lambda: 1,
    )
    outcome = UtteranceOutcome(
        "empty", text, status, "snapshot",
        text_length=text_length, primary_failure_reason=reason,
    )
    collector.start()
    try:
        assert collector.submit(outcome)
        snapshot = collector.wait_for_finalized("empty")
        assert snapshot is not None
        watcher.on_runtime_event(outcome)
        assert watcher.retained_count == int(visible)
        record = build_gui_log_record(snapshot, session_generation=1, ordinal=1)
        presenter = Presenter()
        presenter.apply(ExplanationUpdatedMsg(record))
        assert bool(presenter.state.log_records) is visible
        if visible:
            assert isinstance(messages.get(timeout=2.0), ExplanationUpdatedMsg)
            if text_length == 0:
                card = curate_log_card(record)
                assert any(
                    line.line_id == "outcome.terminal" and line.tone in {"warning", "error"}
                    for section in card.sections for line in section.lines
                )
    finally:
        watcher.stop(timeout=1.0)
        assert collector.shutdown(timeout=1.0)
