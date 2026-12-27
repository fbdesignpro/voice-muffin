# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
import time
from dataclasses import fields as dataclass_fields

import pytest

from tests.test_command_session_m19 import DeterministicLiveBackend
from tests.test_command_session_m19 import _run as run_utterance
from tests.test_mixed_programs import config, navigation_specs
from tests.test_session_quality import FakeQualityProvider, drain, prepare_quality
from voice_muffin.audio.spans import SampleSpan
from voice_muffin.core.events import AudioFormat, SpeechEnd
from voice_muffin.devtools.run_commands import _format_event
from voice_muffin.gui.logs import build_gui_log_record, curate_log_card
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.recognition.model import (
    RecognitionTicket,
    RecognizerProfile,
    completed_recognition_ticket,
)
from voice_muffin.recognition.quality import (
    QualityAdapterResult,
    QualityRecognitionOutcome,
)
from voice_muffin.runtime import timing_ledger
from voice_muffin.runtime.events import (
    TIMING_LEDGER_SPANS,
    QualityRecognitionResolved,
    RuntimeEvent,
    UtteranceOutcome,
    UtteranceTimingLedger,
)
from voice_muffin.runtime.explanation import (
    ExplanationCollector,
    UtteranceExplanation,
    project_runtime_event,
)
from voice_muffin.runtime.live_mixed_text import LiveMixedTextConsumer
from voice_muffin.runtime.session import CommandSession
from voice_muffin.runtime.timing_ledger import UtteranceStopwatch, ledger_summary

# -- stopwatch -----------------------------------------------------------------


def test_marks_are_endpoint_relative_and_the_first_arrival_wins() -> None:
    perf = FakeClock(50.0)
    stopwatch = UtteranceStopwatch(
        "marks",
        10.0,
        monotonic=lambda: 10.25,
        perf_counter=perf,
        enqueued_monotonic=10.2,
    )

    perf.now = 50.01
    stopwatch.mark("execution_start")
    perf.now = 50.02
    stopwatch.mark("execution_start")
    ledger = stopwatch.to_event("command")

    assert ledger.enqueued_ms == pytest.approx(200.0)
    assert ledger.transaction_start_ms == pytest.approx(250.0)
    assert ledger.execution_start_ms == pytest.approx(260.0)
    assert ledger.terminal_ms == pytest.approx(270.0)


def test_nested_spans_are_exclusive_and_unattributed_is_the_remainder() -> None:
    perf = FakeClock(0.0)
    stopwatch = UtteranceStopwatch(
        "spans", 0.0, monotonic=lambda: 0.0, perf_counter=perf
    )

    with stopwatch.span("render"):
        perf.now = 0.004
        with stopwatch.span("lexicon_wait"):
            perf.now = 0.010
        perf.now = 0.012
    with stopwatch.span("emit"):
        perf.now = 0.013
    perf.now = 0.020
    ledger = stopwatch.to_event("plain_dictation")

    assert ledger.render_ms == pytest.approx(6.0)
    assert ledger.lexicon_wait_ms == pytest.approx(6.0)
    assert ledger.emit_ms_total == pytest.approx(1.0)
    assert ledger.unattributed_ms == pytest.approx(7.0)
    assert ledger.unattributed_ms == pytest.approx(
        ledger.terminal_ms - ledger.transaction_start_ms - _span_total(ledger)
    )


def test_unreached_waypoints_are_none_rather_than_zero() -> None:
    stopwatch = UtteranceStopwatch(
        "unreached", 0.0, monotonic=lambda: 0.0, perf_counter=FakeClock(0.0)
    )

    ledger = stopwatch.to_event("failed")

    for name in (
        "enqueued_ms",
        "capture_wait_ms",
        "fast_final_available_ms",
        "q0_requested_ms",
        "q0_wait_ms",
        "render_ms",
        "execution_start_ms",
        "delivery_ms",
    ):
        assert getattr(ledger, name) is None, name
    assert ledger.unattributed_ms == pytest.approx(ledger.terminal_ms)


def test_ambient_ledger_is_thread_local_and_a_no_op_when_inactive() -> None:
    with timing_ledger.span("render"):
        timing_ledger.mark("execution_start")
    assert timing_ledger.active() is None

    stopwatch = UtteranceStopwatch(
        "ambient", 0.0, monotonic=lambda: 0.0, perf_counter=FakeClock(0.0)
    )
    seen_elsewhere: list[object] = []
    with timing_ledger.activated(stopwatch):
        assert timing_ledger.active() is stopwatch
        worker = threading.Thread(
            target=lambda: seen_elsewhere.append(timing_ledger.active())
        )
        worker.start()
        worker.join(timeout=1)
    assert seen_elsewhere == [None]
    assert timing_ledger.active() is None


def test_quality_outcome_supplies_the_worker_waypoints() -> None:
    stopwatch = UtteranceStopwatch(
        "worker", 10.0, monotonic=lambda: 10.0, perf_counter=FakeClock(0.0)
    )

    stopwatch.note_quality(_q0_outcome("worker", purpose="whole_utterance"))
    # A Qpayload never replaces the whole-utterance Q0 evidence.
    stopwatch.note_quality(_q0_outcome("worker", purpose="explicit_payload"))
    ledger = stopwatch.to_event("plain_dictation")

    assert ledger.q0_provider_id == "fake"
    assert ledger.q0_requested_ms == pytest.approx(100.0)
    assert ledger.q0_worker_started_ms == pytest.approx(150.0)
    assert ledger.q0_result_ready_ms == pytest.approx(400.0)
    assert ledger.q0_decode_ms == pytest.approx(200.0)
    assert ledger.q0_casing_repair_ms == pytest.approx(0.5)
    assert (ledger.q0_status, ledger.q0_use) == ("success", "fast_plain_payload")


# -- session -------------------------------------------------------------------


def test_plain_dictation_ledger_precedes_its_outcome_with_every_stage() -> None:
    session, _backend = _dictation_session("ledger-dictation", "ordinary words")

    outcome, events = run_utterance(
        session, "ledger-dictation", "ordinary words", diagnostic=True
    )

    ledger = _one_ledger(events)
    assert getattr(outcome, "status", None) == "success"
    assert isinstance(events[events.index(ledger) + 1], UtteranceOutcome)
    assert ledger.route == "plain_dictation"
    for name in (
        "capture_wait_ms",
        "fast_wait_ms",
        "fast_final_consumed_ms",
        "immediate_arbitration_ms",
        "q0_requested_ms",
        "q0_worker_started_ms",
        "q0_decode_ms",
        "q0_result_ready_ms",
        "q0_wait_ms",
        "q0_consumed_ms",
        "quality_arbitration_ms",
        "render_ms",
        "lexicon_wait_ms",
        "execution_start_ms",
        "delivery_ms",
        "state_commit_ms",
    ):
        assert getattr(ledger, name) is not None, name
    assert ledger.lexicon_status is not None
    assert ledger.q0_status == "success"
    # Session-thread waypoints share one clock and follow the pipeline order.
    assert (
        ledger.transaction_start_ms
        <= ledger.fast_final_consumed_ms
        <= ledger.q0_consumed_ms
        <= ledger.execution_start_ms
        <= ledger.terminal_ms
    )
    # Quality-worker waypoints share the ticket's clock.
    assert ledger.q0_requested_ms <= ledger.q0_worker_started_ms <= ledger.q0_result_ready_ms
    assert ledger.unattributed_ms == pytest.approx(
        ledger.terminal_ms - ledger.transaction_start_ms - _span_total(ledger)
    )
    assert ledger.unattributed_ms >= -1e-6


def test_closed_command_ledger_has_no_q0_wait_and_records_the_discard() -> None:
    session, _backend = _dictation_session("ledger-command", "up")

    _outcome, events = run_utterance(session, "ledger-command", "up", diagnostic=True)

    ledger = _one_ledger(events)
    assert ledger.route == "command"
    assert ledger.q0_use == "discarded_q0"
    assert ledger.q0_wait_ms is None
    assert ledger.execution_start_ms is not None
    assert ledger.delivery_ms is not None
    assert ledger.render_ms is None


def test_recognition_failure_ledger_is_routed_failed_without_execution() -> None:
    session = CommandSession(config(), navigation_specs(), DryRunBackend())
    ticket = RecognitionTicket("ledger-failed", (RecognizerProfile(),))
    ticket.fail("recognizer_error", detail="decode failed")
    diagnostic: list[RuntimeEvent] = []
    session._diagnostic_event_sink = diagnostic.append

    session.process_speech_end(_speech_end("ledger-failed"), ticket)

    ledger = _one_ledger(diagnostic)
    assert ledger.route == "failed"
    assert ledger.execution_start_ms is None
    assert isinstance(diagnostic[-1], UtteranceOutcome)
    assert diagnostic[-2] is ledger


def test_worker_handoff_records_the_enqueue_waypoint() -> None:
    session, _backend = _dictation_session("unused", "unused")
    # An endpoint safely in the past, so the transaction starts after handoff.
    event = _speech_end("queued", ended_ago_s=0.05)

    session._process_transaction(
        event,
        completed_recognition_ticket("queued", "up"),
        enqueued_monotonic=event.ended_at_monotonic + 0.002,
    )

    ledger = next(
        value for value in drain(session) if isinstance(value, UtteranceTimingLedger)
    )
    assert ledger.enqueued_ms == pytest.approx(2.0)
    assert ledger.transaction_start_ms is not None
    assert ledger.transaction_start_ms >= ledger.enqueued_ms


# -- projection ----------------------------------------------------------------


def test_explanation_places_one_timing_line_after_the_outcome() -> None:
    session, _backend = _dictation_session("ledger-explained", "ordinary words")
    _outcome, events = run_utterance(
        session, "ledger-explained", "ordinary words", diagnostic=True
    )

    explanation = _collected(events, "ledger-explained")
    concise = explanation.render_concise().splitlines()
    timing = [line for line in concise if line.startswith("  timing")]
    outcome_index = next(
        index for index, line in enumerate(concise) if line.startswith("  outcome")
    )
    detailed = explanation.render_detailed().splitlines()
    ledger_index = next(
        index for index, line in enumerate(detailed) if " timing.ledger " in line
    )
    utterance_index = next(
        index for index, line in enumerate(detailed) if " outcome.utterance " in line
    )
    gaps_index = next(
        index for index, line in enumerate(detailed) if line.startswith("gaps:")
    )

    assert len(timing) == 1
    assert concise.index(timing[0]) > outcome_index
    assert utterance_index < ledger_index < gaps_index
    assert "  route=plain_dictation" in detailed
    assert "timing" not in explanation.gap_layers
    assert any(" recognition.timing.q0 " in line for line in detailed)


def test_ledger_projection_lists_every_field_in_ledger_order() -> None:
    ledger = UtteranceTimingLedger(
        "projected",
        "command",
        transaction_start_ms=3.0,
        delivery_ms=2.5,
        terminal_ms=9.0,
        unattributed_ms=1.0,
    )

    (entry,) = project_runtime_event(ledger)

    assert (entry.layer, entry.level, entry.code, entry.outcome) == (
        "timing",
        "diagnostic",
        "timing.ledger",
        "info",
    )
    assert tuple(name for name, _value in entry.fields) == tuple(
        field.name for field in dataclass_fields(ledger) if field.name != "utterance_id"
    )
    assert entry.field("route") == "command"
    assert entry.field("render_ms") == "unavailable"


def test_q0_timing_entry_derives_handshake_intervals_and_device() -> None:
    event = QualityRecognitionResolved(
        utterance_id="q0-timing",
        quality_session_id="session",
        provider_id="whisper",
        model_id="small.en",
        purpose="whole_utterance",
        status="success",
        use="fast_plain_payload",
        text="words",
        canonical_start_sample=0,
        canonical_end_sample=160,
        started_monotonic=1.0,
        completed_monotonic=2.5,
        decode_duration_ms=250.0,
        finish_requested_monotonic=2.0,
        finish_started_monotonic=2.25,
        casing_repair_ms=0.5,
        device="cuda",
        compute_type="float16",
    )

    entries = project_runtime_event(event)
    decision = next(entry for entry in entries if entry.code == "recognition.quality.q0")
    timing = next(entry for entry in entries if entry.code == "recognition.timing.q0")

    assert decision.field("device") == "cuda"
    assert timing.level == "diagnostic"
    assert float(timing.field("decode_ms") or "nan") == pytest.approx(250.0)
    assert float(timing.field("request_to_start_ms") or "nan") == pytest.approx(250.0)
    assert float(timing.field("request_to_result_ms") or "nan") == pytest.approx(500.0)
    assert timing.field("device") == "cuda"
    assert timing.field("compute_type") == "float16"


def test_logs_card_shows_latency_in_the_header_and_includes_the_ledger_in_copy() -> None:
    session, _backend = _dictation_session("ledger-card", "up")
    _outcome, events = run_utterance(session, "ledger-card", "up", diagnostic=True)

    record = build_gui_log_record(
        _collected(events, "ledger-card"), session_generation=1, ordinal=1
    )
    card = curate_log_card(record)
    card_line_ids = {
        line.line_id for section in card.sections for line in section.lines
    }

    assert card.execution_start_latency_ms is not None
    assert all(section.section_id != "timing" for section in card.sections)
    assert not card_line_ids & {"timing.ledger", "arbitration.timing", "execution.program_timing"}
    assert not any(line_id.startswith("execution.plan_timing.") for line_id in card_line_ids)
    assert record.copy_text is not None
    assert "  timing " in record.copy_text
    assert "timing.ledger" in record.copy_text


def test_summary_names_only_reached_parts() -> None:
    fields = {
        name: value
        for name, value in project_runtime_event(
            UtteranceTimingLedger(
                "summary",
                "plain_dictation",
                transaction_start_ms=1.0,
                render_ms=4.0,
                execution_start_ms=20.0,
                terminal_ms=25.0,
                unattributed_ms=2.0,
            )
        )[0].fields
    }

    summary = ledger_summary(fields)

    assert "render" in summary
    assert "unattributed" in summary
    assert "deliver" not in summary
    assert "wait" not in summary


def test_text_runner_prints_every_ledger_field_on_one_line() -> None:
    ledger = UtteranceTimingLedger(
        "runner",
        "plain_dictation",
        transaction_start_ms=3.0,
        terminal_ms=9.0,
        unattributed_ms=1.0,
    )

    line = _format_event(ledger)

    assert "\n" not in line
    assert line.startswith("runner timing_ledger route=plain_dictation ")
    for field in dataclass_fields(ledger):
        if field.name != "utterance_id":
            assert f" {field.name}=" in line


# -- helpers -------------------------------------------------------------------


class FakeClock:
    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class SteppingClock:
    """Advance one millisecond per read, so every span has a nonzero width."""

    def __init__(self) -> None:
        self._now = 1_000.0
        self._lock = threading.Lock()

    def __call__(self) -> float:
        with self._lock:
            self._now += 0.001
            return self._now


def _dictation_session(
    utterance_id: str,
    quality_text: str,
) -> tuple[CommandSession, DeterministicLiveBackend]:
    backend = DeterministicLiveBackend()
    app_config = config()
    session = CommandSession(
        app_config,
        navigation_specs(),
        backend,
        mixed_text_consumer=LiveMixedTextConsumer(app_config, backend.info()),
        quality_manager=prepare_quality(
            utterance_id,
            FakeQualityProvider(QualityAdapterResult("success", quality_text)),
        ),
        # Spans read the injected high-resolution clock, never wall time.
        perf_counter=SteppingClock(),
    )
    return session, backend


def _span_total(ledger: UtteranceTimingLedger) -> float:
    total = 0.0
    for name in TIMING_LEDGER_SPANS:
        value = getattr(
            ledger, "emit_ms_total" if name == "emit" else f"{name}_ms"
        )
        total += 0.0 if value is None else value
    return total


def _one_ledger(events: list[RuntimeEvent]) -> UtteranceTimingLedger:
    ledgers = [value for value in events if isinstance(value, UtteranceTimingLedger)]
    assert len(ledgers) == 1
    return ledgers[0]


def _collected(events: list[RuntimeEvent], utterance_id: str) -> UtteranceExplanation:
    collector = ExplanationCollector()
    collector.start()
    try:
        for event in events:
            if getattr(event, "utterance_id", "") == utterance_id:
                assert collector.submit(event)
        explanation = collector.wait_for_finalized(utterance_id, timeout=2)
    finally:
        collector.shutdown(timeout=1)
    assert explanation is not None
    return explanation


def _q0_outcome(utterance_id: str, *, purpose: str) -> QualityRecognitionOutcome:
    return QualityRecognitionOutcome(
        utterance_id=utterance_id,
        quality_session_id="session",
        provider_id="fake",
        model_id="fake-model",
        purpose=purpose,  # type: ignore[arg-type]
        status="success",
        canonical_audio_span=SampleSpan(0, 160),
        text="words",
        use=(
            "fast_plain_payload"
            if purpose == "whole_utterance"
            else "timely_quality_payload"
        ),
        started_monotonic=9.9,
        completed_monotonic=10.4,
        decode_duration_ms=200.0,
        decode_duration_known=True,
        finish_requested_monotonic=10.1,
        finish_started_monotonic=10.15,
        casing_repair_ms=0.5,
    )


def _speech_end(utterance_id: str, *, ended_ago_s: float = 0.0) -> SpeechEnd:
    ended = time.monotonic() - ended_ago_s
    return SpeechEnd(
        utterance_id,
        ended - 0.001,
        ended,
        b"\0\0" * 160,
        AudioFormat(16000, 1, 2),
        "end_silence",
    )
