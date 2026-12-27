# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import threading
import time
from dataclasses import replace
from types import MappingProxyType
from typing import get_args

import pytest

from tests.test_session import (
    drain_events,
    make_config,
    speech_end,
    up_spec,
)
from voice_muffin.commands.model import InterpretationRepair, TokenSpan
from voice_muffin.commands.text_target_diagnostics import capture_text_target_diagnostics
from voice_muffin.context.model import ContextConsistency, ContextHint
from voice_muffin.lexicon.correction_candidates import CorrectionCandidate
from voice_muffin.lexicon.learning import KeyDelta
from voice_muffin.lexicon.model import LexiconLoadError
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.recognition.model import (
    RecognitionCasingRepair,
    RecognitionTextTrace,
    completed_recognition_ticket,
)
from voice_muffin.runtime.context_status import ContextStatus
from voice_muffin.runtime.events import (
    ApplicationInteractionEvent,
    ApplicationSwitchResolved,
    CommandMatched,
    CommandProgramAdmission,
    CommandProgramOutcome,
    CommandProgramResolved,
    CommandProgramStepOutcome,
    CommandRejected,
    ContextCaptured,
    ContextStatusChanged,
    CorrectionLearningUpdated,
    CorrectionNotice,
    CorrectionOffered,
    CorrectionPicksChanged,
    CorrectionRecognitionResolved,
    CorrectionResolved,
    DictationContinuity,
    EffectiveInsertionContextResolved,
    ExecutionObservationCaptured,
    FormattingDisputeResolved,
    GridEvent,
    LastDictationRecorded,
    LexiconChanged,
    LexiconPersistenceFailed,
    LexiconProposalDiscarded,
    MicStateChanged,
    MixedTextConsumed,
    MixedTextQuarantineChanged,
    PlanExecuted,
    PreviousDictationCommandResolved,
    QualityCommandFallbackResolved,
    QualityRecognitionResolved,
    QualityRecognitionSuppressed,
    RecognitionArbitrated,
    RuntimeEvent,
    ShowModeChanged,
    ShowRecognitionResolved,
    ShowTargetsChanged,
    ShowTransitionRefused,
    TextTargetResolutionObserved,
    UtteranceOutcome,
    UtteranceRecognized,
    UtteranceTimingLedger,
)
from voice_muffin.runtime.explanation import (
    PROJECTION_TABLE,
    ExplanationCollector,
    ExplanationEntry,
    UtteranceExplanation,
    project_runtime_event,
)
from voice_muffin.runtime.last_dictation import (
    LAST_DICTATION_REASON_CLASSIFICATIONS,
)
from voice_muffin.runtime.session import CommandSession


def test_projection_table_covers_every_runtime_event_with_exact_entries() -> None:
    samples = _sample_events()

    assert set(PROJECTION_TABLE) == set(get_args(RuntimeEvent))
    assert {type(event) for event, _ in samples} == set(get_args(RuntimeEvent))
    for event, expected_codes in samples:
        entries = project_runtime_event(event)
        assert tuple(entry.code for entry in entries) == expected_codes
        assert all(entry.source_event == type(event).__name__ for entry in entries)
        assert tuple(entry.sequence for entry in entries) == tuple(
            range(len(entries))
        )

    suppressed = project_runtime_event(
        next(
            event
            for event, _ in samples
            if isinstance(event, QualityRecognitionSuppressed)
        )
    )
    assert suppressed
    assert {entry.level for entry in suppressed} == {"diagnostic"}
    suppressed_event = next(
        event
        for event, _ in samples
        if isinstance(event, QualityRecognitionSuppressed)
    )
    suppressed_concise = _explanation_from_events(
        suppressed_event,
        _outcome("utt"),
    ).render_concise()
    assert (
        "Q0 late provider result status=success, "
        "use=unused_late_provider_result"
        in suppressed_concise
    )
    assert 'detected(raw)="  i   went monday  "' in suppressed_concise
    assert "casing edits=token 0" in suppressed_concise
    mixed_event = next(
        event
        for event, _ in samples
        if isinstance(event, MixedTextConsumed)
    )
    mixed = project_runtime_event(mixed_event)
    assert tuple(entry.layer for entry in mixed) == (
        "formatting",
        "effects",
        "state",
        "outcome",
    )
    mixed_explanation = _explanation_from_events(
        mixed_event,
        _outcome("utt"),
    )
    state_line = next(
        line
        for line in mixed_explanation.render_concise().splitlines()
        if line.lstrip().startswith("state")
    )
    assert state_line.strip() == (
        "state       Voice Muffin updated its internal state successfully"
    )
    assert "transaction" not in state_line
    detailed = mixed_explanation.render_detailed()
    assert "transaction_id=transaction" in detailed
    assert "resulting_epoch=1" in detailed


def test_immediate_and_quality_sources_never_conflate_codes_or_provider_trace() -> None:
    trace = _trace()
    events: tuple[RuntimeEvent, ...] = (
        UtteranceRecognized(
            "sources",
            trace.published_text,
            1.0,
            source="general",
            text_trace=trace,
        ),
        UtteranceRecognized(
            "sources",
            trace.published_text,
            1.0,
            source="command_bias",
            text_trace=trace,
        ),
        _quality_event("sources", "whole_utterance", trace),
        _quality_event("sources", "explicit_payload", trace),
        QualityRecognitionResolved(
            utterance_id="sources",
            quality_session_id="fallback",
            provider_id="provider",
            model_id="model",
            purpose="whole_utterance",
            status="deadline_exceeded",
            use="general_fallback",
            text="general fallback",
            canonical_start_sample=0,
            canonical_end_sample=10,
            started_monotonic=1.0,
            completed_monotonic=2.0,
            decode_duration_ms=0.0,
            fallback_reason="quality_deadline",
            fallback_disposition="late_suppressed",
        ),
    )
    entries = tuple(
        entry for event in events for entry in project_runtime_event(event)
    )

    assert {
        entry.code
        for entry in entries
        if entry.level == "decision"
    } == {
        "recognition.immediate.general",
        "recognition.immediate.command_bias",
        "recognition.quality.q0",
        "recognition.quality.qpayload",
    }
    trace_codes = {
        entry.code for entry in entries if "trace" in entry.code
    }
    assert trace_codes == {
        "recognition.trace.general",
        "recognition.trace.command_bias",
        "recognition.quality_trace.q0",
        "recognition.quality_trace.qpayload",
    }
    fallback_entry = next(
        entry
        for entry in entries
        if entry.group is not None
        and entry.group.startswith("q0:")
        and entry.field("use") == "general_fallback"
    )
    assert fallback_entry.field("selected_source") == "general_fallback"
    assert not any(
        entry.group == fallback_entry.group and "trace" in entry.code
        for entry in entries
    )
    concise = _explanation_from_events(
        *events,
        _outcome("sources", text=trace.published_text),
    ).render_concise()
    assert (
        'general recognition success; detected(raw)="  i   went monday  "; '
        'canonical="i went monday"; casing-published="I went Monday"; '
        'casing edits=token 0 "i" -> "I"; token 2 "monday" -> "Monday"'
        in concise
    )
    assert (
        'command bias recognition success; detected(raw)="  i   went monday  "'
        in concise
    )
    assert (
        "Q0 status=success, use=fast_plain_payload, "
        "selected source=quality_provider; "
        'detected(raw)="  i   went monday  "'
        in concise
    )
    assert (
        "Qpayload status=success, use=timely_quality_payload, "
        "selected source=quality_provider; "
        'detected(raw)="  i   went monday  "'
        in concise
    )
    assert (
        "Q0 status=deadline_exceeded, use=general_fallback, "
        "selected source=general_fallback; "
        'selected text="general fallback"; provider trace=unavailable'
        in concise
    )


@pytest.mark.parametrize(
    ("reason", "stage", "target"),
    (
        ("selection_state_unknown", "classify", "unresolved"),
        ("scope_unstable", "scope", "selection"),
        ("no_record", "resolve", "record"),
        ("scope_changed", "scope", "record"),
        ("target_not_editable", "capability", "selection"),
        ("target_is_password", "capability", "selection"),
        ("verification_unavailable", "readability", "selection"),
        ("span_not_tappable", "tappability", "record"),
        ("text_not_adjacent", "adjacency", "record"),
        ("selection_failed", "select", "record"),
        ("selection_mismatch", "readback", "record"),
        ("transform_no_op", "transform", "selection"),
        ("effect_failed", "effect", "selection"),
        ("state_publication_failed", "publish", "selection"),
    ),
)
def test_every_closed_m23_reason_has_safe_targeted_concise_wording(
    reason: str,
    stage: str,
    target: str,
) -> None:
    classification = LAST_DICTATION_REASON_CLASSIFICATIONS[reason]  # type: ignore[index]
    event = PreviousDictationCommandResolved(
        utterance_id=f"reason-{reason}",
        program_id="program",
        verb="cap",
        target_source=target,  # type: ignore[arg-type]
        stage=stage,  # type: ignore[arg-type]
        reason_code=reason,  # type: ignore[arg-type]
        reason_classification=classification,
        resolved=False,
        diagnostic_expected_text="expected secret text",
    )
    explanation = _explanation_from_events(
        event,
        _outcome(
            event.utterance_id,
            status=("error" if classification == "post_effect" else "rejected"),
            reason=reason,
            stage="commands",
        ),
    )

    rendered = explanation.render_concise()
    flat = " ".join(rendered.split())

    assert reason in rendered
    assert "target:" in rendered
    if classification == "post_effect":
        assert "document may have been modified" in flat
        assert "last-dictation record was cleared" in flat
        assert "made no document change" not in flat
    else:
        assert "refused before any effect" in flat
        assert "this utterance made no document change" in flat
    if reason == "text_not_adjacent":
        assert "application formatting may have changed" in flat


def test_adjacency_refusal_shows_the_captured_tail_before_the_caret() -> None:
    event = PreviousDictationCommandResolved(
        utterance_id="adjacency",
        program_id="program",
        verb="delete",
        target_source="record",
        stage="adjacency",
        reason_code="text_not_adjacent",
        reason_classification="pre_effect",
        resolved=False,
        diagnostic_expected_text="vanillite",
        diagnostic_before_edge="unknown",
        diagnostic_before_tail="",
    )
    outcome = _outcome(
        event.utterance_id,
        status="rejected",
        reason="text_not_adjacent",
        stage="commands",
    )

    explanation = _explanation_from_events(event, outcome)
    entry = next(
        entry for entry in explanation.entries
        if entry.code == "dictation.guard_refused"
    )
    fields = dict(entry.fields)
    flat = " ".join(explanation.render_concise().split())

    # An empty tail with an unknown edge proves the capture dropped the left
    # context; the text itself may still sit at the caret.
    assert fields["before_edge"] == "unknown"
    assert fields["before_tail"] == "''"
    assert "captured text before the caret ends with '', edge=unknown" in flat

    captured = replace(
        event,
        diagnostic_before_edge="contiguous",
        diagnostic_before_tail=" know bettervanillit",
    )
    captured_fields = dict(
        next(
            entry
            for entry in _explanation_from_events(captured, outcome).entries
            if entry.code == "dictation.guard_refused"
        ).fields
    )
    assert captured_fields["before_tail"] == "' know bettervanillit'"

    plain = replace(
        event,
        diagnostic_before_edge=None,
        diagnostic_before_tail=None,
    )
    plain_fields = dict(
        next(
            entry
            for entry in _explanation_from_events(plain, outcome).entries
            if entry.code == "dictation.guard_refused"
        ).fields
    )
    assert "before_edge" not in plain_fields
    assert "before_tail" not in plain_fields


def test_reason_projection_registry_is_complete_and_removed_code_stays_removed() -> None:
    expected = {
        "selection_state_unknown",
        "scope_unstable",
        "no_record",
        "scope_changed",
        "target_not_editable",
        "target_is_password",
        "verification_unavailable",
        "span_not_tappable",
        "text_not_adjacent",
        "selection_failed",
        "selection_mismatch",
        "no_correction_candidates",
        "chooser_unavailable",
        "correction_target_changed",
        "transform_no_op",
        "effect_failed",
        "state_publication_failed",
    }

    assert set(LAST_DICTATION_REASON_CLASSIFICATIONS) == expected
    assert "selection_not_collapsed" not in LAST_DICTATION_REASON_CLASSIFICATIONS


def test_all_three_dictation_targets_render_distinctly() -> None:
    selection = PreviousDictationCommandResolved(
        "selection",
        "program-selection",
        "cap",
        "selection",
        "publish",
        None,
        None,
        True,
    )
    record = replace(
        selection,
        utterance_id="record",
        program_id="program-record",
        target_source="record",
    )
    unresolved = PreviousDictationCommandResolved(
        "unresolved",
        "program-unresolved",
        "cap",
        "unresolved",
        "classify",
        "selection_state_unknown",
        "pre_effect",
        False,
    )

    selection_text = _explanation_from_events(selection).render_concise()
    record_text = _explanation_from_events(record).render_concise()
    unresolved_text = _explanation_from_events(unresolved).render_concise()

    assert "target: your selection" in selection_text
    assert "target: last dictation" in record_text
    assert "target: unknown - we could not tell which target to use" in (
        unresolved_text
    )
    assert "there is no retained last-dictation record" not in unresolved_text


@pytest.mark.parametrize(
    "disposition",
    (
        "created_from_dictation",
        "replaced_from_dictation",
        "replaced_from_record_transform",
        "created_from_selection_transform",
        "replaced_from_selection_transform",
        "cleared_after_delete",
        "cleared_post_effect_failure",
        "suppressed_password",
        "suppressed_privacy",
        "suppressed_empty_intrinsic",
    ),
)
def test_last_dictation_dispositions_remain_distinct(
    disposition: str,
) -> None:
    present = disposition in {
        "created_from_dictation",
        "replaced_from_dictation",
        "replaced_from_record_transform",
        "created_from_selection_transform",
        "replaced_from_selection_transform",
    }
    event = LastDictationRecorded(
        "record-disposition",
        "program",
        disposition,  # type: ignore[arg-type]
        present,
        "live",
        "visible secret" if present else None,
        "intrinsic secret" if present else None,
    )

    entry = project_runtime_event(event)[0]

    assert entry.code == f"dictation.record.{disposition}"
    assert entry.field("disposition") == disposition
    assert entry.field("target_source") in {
        "dictation",
        "record",
        "selection",
    }
    assert "record" in _explanation_from_events(event).render_concise()


@pytest.mark.parametrize("update", ("seeded", "extended", "cleared", "none"))
def test_continuity_projects_each_update_and_redacts_all_text_stages(
    update: str,
) -> None:
    raw = DictationContinuity(
        "continuity",
        "captured",
        update,  # type: ignore[arg-type]
        "captured_context",
        "chain" if update in {"seeded", "extended"} else None,
        "element",
        tail_before="tail secret",
        effective_left="left secret",
        rendered="rendered secret",
        tail_after="after secret",
    )
    redacted = replace(
        raw,
        tail_before="",
        effective_left="",
        rendered="",
        tail_after="",
        text_redacted=True,
    )

    entries = project_runtime_event(redacted)

    assert tuple(entry.code for entry in entries) == (
        f"dictation.continuity.{update}",
        "dictation.continuity_counters",
        "dictation.continuity_text",
    )
    assert all(
        entry.field("target_source") == "dictation_insertion"
        for entry in entries
    )
    detail = entries[-1]
    assert detail.field("tail_before") == "<redacted, length 11>"
    assert detail.field("effective_left") == "<redacted, length 11>"
    assert detail.field("rendered") == "<redacted, length 15>"
    assert detail.field("tail_after") == "<redacted, length 12>"
    assert "secret" not in json.dumps(dict(detail.fields))


def test_collector_finalizes_once_marks_late_entries_and_preserves_terminal() -> None:
    collector = ExplanationCollector(retention_count=3, entry_cap=32)
    collector.start()
    terminal = _outcome("late", status="success")
    assert collector.submit(_context("late"))
    assert collector.submit(terminal)
    assert collector.wait_for_finalized("late", timeout=1) is not None
    before = collector.get("late")
    assert before is not None
    assert collector.submit(
        QualityRecognitionSuppressed(
            "late",
            "quality-session",
            "provider",
            "model",
            "whole_utterance",
            "success",
            3.0,
            1.0,
            4.0,
            provider_text_trace=_trace(),
        )
    )
    assert collector.flush(timeout=1)

    after = collector.get("late")

    assert after is not None
    assert after.terminal_status == before.terminal_status == "success"
    assert after.terminal_snapshot_id == before.terminal_snapshot_id == "ctx"
    late_entries = tuple(entry for entry in after.entries if entry.late)
    assert tuple(entry.code for entry in late_entries) == (
        "recognition.quality_suppressed.q0",
        "recognition.quality_suppressed_trace.q0",
    )
    assert {entry.level for entry in late_entries} == {"diagnostic"}
    assert collector.submit(
        replace(
            terminal,
            status="error",
            primary_failure_reason="must_not_replace",
        )
    )
    assert collector.flush(timeout=1)
    duplicate = collector.get("late")
    assert duplicate is not None
    assert duplicate.terminal_status == "success"
    assert "duplicate_terminal_event" in duplicate.collection_gaps
    assert collector.shutdown(timeout=1)


def test_late_show_extension_projects_after_utterance_outcome() -> None:
    collector = ExplanationCollector(retention_count=3, entry_cap=32)
    collector.start()
    assert collector.submit(_outcome("late-show"))
    assert collector.wait_for_finalized("late-show", timeout=1) is not None
    extension = ShowTargetsChanged(
        transition_id="show:late",
        utterance_id="late-show",
        action="extended",
        target_epoch=7,
        target_count=9,
        foreground_window=None,
        omitted_occluded=2,
        truncated=False,
        capture_ms=35.0,
        reason="command",
        paint_ms=2.0,
        target_revision=2,
        capture_stage="final",
        ready_ms=37.0,
    )

    assert collector.submit(extension)
    assert collector.flush(timeout=1)
    explanation = collector.get("late-show")

    assert explanation is not None
    projected = tuple(
        entry
        for entry in explanation.entries
        if entry.code == "state.show_targets_changed"
    )
    assert len(projected) == 1
    assert projected[0].late
    assert projected[0].field("target_epoch") == "7"
    assert projected[0].field("target_revision") == "2"
    assert projected[0].field("capture_stage") == "final"
    assert collector.shutdown(timeout=1)


def test_collector_retention_entry_cap_eviction_and_explicit_gaps() -> None:
    collector = ExplanationCollector(retention_count=2, entry_cap=2)
    collector.start()
    assert collector.submit(
        UtteranceRecognized(
            "one",
            "I went Monday",
            1.0,
            text_trace=_trace(),
        )
    )
    assert collector.submit(_outcome("one"))
    assert collector.flush(timeout=1)
    first = collector.get("one")
    assert first is not None
    assert first.finalized
    assert first.truncated
    assert tuple(entry.code for entry in first.entries) == (
        "recognition.immediate.general",
        "outcome.utterance",
    )
    assert "entry_cap" in first.collection_gaps

    for utterance_id in ("two", "three"):
        assert collector.submit(_outcome(utterance_id))
        assert collector.flush(timeout=1)

    assert collector.get("one") is None
    assert tuple(item.utterance_id for item in collector.last(2)) == (
        "two",
        "three",
    )
    assert collector.submit(_context("one"))
    assert collector.flush(timeout=1)
    assert collector.get("one") is None
    assert collector.diagnostics().evicted_event_drops == 1
    assert collector.shutdown(timeout=1)


def test_collector_queue_overflow_drops_newest_without_blocking() -> None:
    entered = threading.Event()
    release = threading.Event()

    def stalled(event: RuntimeEvent) -> tuple[ExplanationEntry, ...]:
        entered.set()
        assert release.wait(timeout=2)
        return project_runtime_event(event)

    collector = ExplanationCollector(
        retention_count=2,
        entry_cap=32,
        pending_event_queue_bound=1,
        projector=stalled,
    )
    collector.start()
    assert collector.submit(_context("overflow"))
    assert entered.wait(timeout=1)
    assert collector.submit(_context("overflow"))
    started = time.perf_counter()
    assert not collector.submit(_outcome("overflow"))
    elapsed = time.perf_counter() - started

    assert elapsed < 0.05
    assert collector.diagnostics().queue_overflow_drops == 1
    release.set()
    assert collector.flush(timeout=1)
    record = collector.get("overflow")
    assert record is not None
    assert not record.finalized
    assert "queue_overflow" in record.collection_gaps
    assert "unfinalized" in record.render_concise()
    assert collector.shutdown(timeout=1)


def test_stalled_projection_does_not_delay_utterance_or_replace_existing_sink() -> None:
    entered = threading.Event()
    release = threading.Event()

    def stalled(event: RuntimeEvent) -> tuple[ExplanationEntry, ...]:
        entered.set()
        assert release.wait(timeout=2)
        return project_runtime_event(event)

    collector = ExplanationCollector(
        pending_event_queue_bound=64,
        projector=stalled,
    )
    collector.start()
    diagnostics: list[RuntimeEvent] = []
    backend = DryRunBackend()
    session = CommandSession(
        make_config(),
        (up_spec(),),
        backend,
        diagnostic_event_sink=diagnostics.append,
        explanation_collector=collector,
    )
    event = speech_end("slow-explanation")

    started = time.perf_counter()
    outcome = session.process_speech_end(
        event,
        completed_recognition_ticket(event.utterance_id, "up"),
    )
    elapsed = time.perf_counter() - started

    assert outcome.status == "success"
    assert elapsed < 0.25
    assert entered.wait(timeout=1)
    assert isinstance(diagnostics[-1], UtteranceOutcome)
    assert (
        len(
            [
                value
                for value in diagnostics
                if isinstance(value, UtteranceOutcome)
            ]
        )
        == 1
    )
    public_events = drain_events(session)
    assert isinstance(public_events[-1], UtteranceOutcome)
    assert backend.ops
    release.set()
    assert collector.flush(timeout=1)
    explanation = collector.get(event.utterance_id)
    assert explanation is not None
    assert explanation.finalized
    assert collector.shutdown(timeout=1)


def test_raising_projection_is_counted_and_cannot_change_execution() -> None:
    def raising(event: RuntimeEvent) -> tuple[ExplanationEntry, ...]:
        del event
        raise RuntimeError("injected projection failure")

    collector = ExplanationCollector(projector=raising)
    collector.start()
    backend = DryRunBackend()
    session = CommandSession(
        make_config(),
        (up_spec(),),
        backend,
        explanation_collector=collector,
    )
    event = speech_end("raising-explanation")

    outcome = session.process_speech_end(
        event,
        completed_recognition_ticket(event.utterance_id, "up"),
    )

    assert outcome.status == "success"
    assert backend.ops
    assert collector.flush(timeout=1)
    explanation = collector.get(event.utterance_id)
    assert explanation is not None
    assert explanation.finalized
    assert explanation.projection_errors == explanation.event_count
    assert "projection_error" in explanation.collection_gaps
    assert collector.diagnostics().projection_errors == (
        explanation.event_count
    )
    assert collector.shutdown(timeout=1)


def test_bounded_shutdown_reports_actual_undrained_event_as_a_gap() -> None:
    entered = threading.Event()
    release = threading.Event()

    def stalled(event: RuntimeEvent) -> tuple[ExplanationEntry, ...]:
        entered.set()
        assert release.wait(timeout=2)
        return project_runtime_event(event)

    collector = ExplanationCollector(projector=stalled)
    collector.start()
    assert collector.submit(_outcome("shutdown"))
    assert entered.wait(timeout=1)

    started = time.perf_counter()
    assert not collector.shutdown(timeout=0.01)
    elapsed = time.perf_counter() - started

    assert elapsed < 0.2
    assert collector.diagnostics().shutdown_undrained_events == 1
    release.set()
    assert _wait_until(
        lambda: (
            collector.get("shutdown") is not None
            and "shutdown_undrained"
            in collector.get("shutdown").collection_gaps  # type: ignore[union-attr]
        )
    )


def test_closed_command_and_mic_asleep_records_expose_missing_layers() -> None:
    closed = _explanation_from_events(
        CommandMatched("closed", "nav.up", MappingProxyType({}), ()),
        PlanExecuted("closed", "nav.up", "success", "key(up)", 0.1, 0.1),
        _outcome("closed"),
    )
    asleep = _explanation_from_events(
        CommandRejected("asleep", "up", "mic_asleep"),
        _outcome("asleep", status="mic_asleep", reason="mic_asleep"),
    )

    assert "formatting" in closed.gap_layers
    assert {"audio", "context", "recognition", "arbitration"} <= set(
        asleep.gap_layers
    )


def test_json_and_level_filters_use_only_the_same_privacy_safe_record() -> None:
    explanation = _explanation_from_events(
        UtteranceRecognized(
            "json",
            "",
            1.0,
            text_length=13,
            casing_repairs=2,
            text_trace=_trace().redacted_copy(),
        ),
        _outcome("json", text="", text_length=13),
    )

    payload = json.loads(
        explanation.to_json(
            layers=frozenset({"recognition"}),
            levels=frozenset({"detail"}),
            indent=None,
        )
    )

    assert payload["terminal"]["text"] is None
    assert payload["terminal"]["text_length"] == 13
    assert [entry["code"] for entry in payload["entries"]] == [
        "recognition.trace.general"
    ]
    fields = {
        value["name"]: value["value"]
        for value in payload["entries"][0]["fields"]
    }
    assert fields["raw"] == "<redacted, length 19>"
    assert fields["casing_edits"] == "2 token changes, values redacted"
    assert "i went monday" not in json.dumps(payload)


def test_detailed_recognition_golden_keeps_sources_stages_and_late_repairs_ordered() -> None:
    general = _trace()
    command_bias = RecognitionTextTrace(
        "i went monday",
        "i went monday",
        "I went Monday",
        general.casing_repairs,
    )
    quality = RecognitionTextTrace(
        "I went Monday",
        "I went Monday",
        "I went Monday",
    )
    repair = InterpretationRepair(
        "integer_homophone",
        "count",
        TokenSpan(0, 1),
        ("for",),
        ("four",),
    )
    explanation = _explanation_from_events(
        UtteranceRecognized(
            "golden",
            general.published_text,
            1.0,
            source="general",
            text_trace=general,
        ),
        UtteranceRecognized(
            "golden",
            command_bias.published_text,
            1.0,
            source="command_bias",
            text_trace=command_bias,
        ),
        RecognitionArbitrated(
            "golden",
            "selected",
            "general",
            "primary_selected",
            2,
            deduplicated=False,
            candidate_directive_repair_counts=(("general", 1),),
            candidate_directive_repairs=(("general", (repair,)),),
        ),
        _quality_event("golden", "whole_utterance", quality),
        _outcome("golden", text="I went Monday"),
    )

    detailed = explanation.render_detailed(
        layers=frozenset({"recognition", "arbitration"}),
        levels=frozenset({"detail"}),
    )

    assert detailed == (
        'utterance golden  "I went Monday"\n'
        "recognition  general\n"
        '  raw              "  i   went monday  "\n'
        '  canonical        "i went monday"\n'
        '  casing-published "I went Monday"\n'
        '  casing edits     token 0 "i" -> "I"; token 2 "monday" -> "Monday"\n'
        "recognition  command_bias\n"
        '  raw              "i went monday"\n'
        '  canonical        "i went monday"\n'
        '  casing-published "I went Monday"\n'
        '  casing edits     token 0 "i" -> "I"; token 2 "monday" -> "Monday"\n'
        "[007] arbitration/detail arbitration.candidate outcome=info\n"
        "  source=general\n"
        "  directive_repair_count=1\n"
        '  repairs=integer_homophone: "for" -> "four"\n'
        "quality  Q0\n"
        '  raw              "I went Monday"\n'
        '  canonical        "I went Monday"\n'
        '  casing-published "I went Monday"\n'
        "  casing edits     none\n"
        "gaps: none\n"
        "finalized: yes, status=success, stage=complete"
    )
    concise = explanation.render_concise()
    assert (
        'general recognition success; detected(raw)="  i   went monday  "; '
        'canonical="i went monday"; casing-published="I went Monday"; '
        'casing edits=token 0 "i" -> "I"; token 2 "monday" -> "Monday"'
        in concise
    )
    assert (
        'command bias recognition success; detected(raw)="i went monday"; '
        'canonical="i went monday"; casing-published="I went Monday"; '
        'casing edits=token 0 "i" -> "I"; token 2 "monday" -> "Monday"'
        in concise
    )
    assert (
        'general interpretation repairs (1)=integer_homophone: "for" -> "four"'
        in concise
    )
    assert (
        "Q0 status=success, use=fast_plain_payload, "
        "selected source=quality_provider; "
        'detected(raw)="I went Monday"; canonical="I went Monday"; '
        'casing-published="I went Monday"; casing edits=none'
        in concise
    )


def test_detailed_recognition_golden_redacts_values_but_keeps_structure() -> None:
    trace = _trace().redacted_copy()
    explanation = _explanation_from_events(
        UtteranceRecognized(
            "redacted",
            "",
            1.0,
            text_length=13,
            casing_repairs=2,
            text_trace=trace,
        ),
        _outcome("redacted", text="", text_length=13),
    )

    detailed = explanation.render_detailed(
        layers=frozenset({"recognition"}),
        levels=frozenset({"detail"}),
    )

    assert detailed == (
        "utterance redacted  <transcript redacted, length 13>\n"
        "recognition  general\n"
        "  raw              <redacted, length 19>\n"
        "  canonical        <redacted, length 13>\n"
        "  casing-published <redacted, length 13>\n"
        "  casing edits     2 token changes, values redacted\n"
        "gaps: none\n"
        "finalized: yes, status=success, stage=complete"
    )
    concise = explanation.render_concise()
    assert "detected(raw)=<redacted, length 19>" in concise
    assert "canonical=<redacted, length 13>" in concise
    assert "casing-published=<redacted, length 13>" in concise
    assert "casing edits=2 token changes, values redacted" in concise
    assert "i went monday" not in concise
    assert "I went Monday" not in concise


def test_context_password_value_is_displayed_but_never_changes_other_evidence() -> None:
    projected = tuple(
        project_runtime_event(replace(_context("password"), is_password=value))
        for value in (False, True, None)
    )
    context_entries = tuple(entries[0] for entries in projected)

    def without_password(
        entry: ExplanationEntry,
    ) -> tuple[tuple[str, str], ...]:
        return tuple(
            field for field in entry.fields if field[0] != "is_password"
        )

    assert (
        without_password(context_entries[0])
        == without_password(context_entries[1])
        == without_password(context_entries[2])
    )
    assert tuple(
        entry.field("is_password") for entry in context_entries
    ) == ("false", "true", "unknown")


def test_concise_context_includes_exact_captured_text_and_metadata() -> None:
    explanation = _explanation_from_events(
        EffectiveInsertionContextResolved(
            utterance_id="context-copy",
            program_id="program",
            final_target_evidence_id="target",
            source="execution_observation",
            left_text="▪ ",
            right_text="Grapple mechanics",
            left_edge="contiguous",
            right_edge="contiguous",
            left_object_barrier_applied=False,
            right_object_barrier_applied=False,
            replacing_selection=False,
            left_context_source="captured",
            right_context_source="captured",
            left_text_reaches_document_start=False,
            right_text_reaches_document_end=False,
            left_text_truncated=False,
            right_text_truncated=False,
            is_password=False,
            editable=True,
            target_reliability="reliable",
        ),
        _outcome("context-copy"),
    )

    concise = explanation.render_concise()

    assert 'left_text="▪ "' in concise
    assert 'right_text="Grapple mechanics"' in concise
    assert "left_edge=contiguous" in concise
    assert "left_context_source=captured" in concise
    assert "right_text_reaches_document_end=false" in concise


def test_concise_show_target_timings_render_from_projected_strings() -> None:
    event = ShowTargetsChanged(
        transition_id="show-timing-transition",
        utterance_id="show-timing",
        action="shown",
        target_epoch=1,
        target_count=3,
        foreground_window=None,
        omitted_occluded=2,
        truncated=False,
        capture_ms=4.0,
        reason="command",
        paint_ms=2.5,
        target_revision=1,
        capture_stage="foreground",
        ready_ms=6.5,
    )

    projected = project_runtime_event(event)
    concise = _explanation_from_events(
        event,
        _outcome("show-timing"),
    ).render_concise()
    flat = " ".join(concise.split())

    assert projected[0].field("capture_ms") == "4.000"
    assert projected[0].field("paint_ms") == "2.500"
    assert "capture=4.0 ms; paint=2.5 ms" in flat


def test_late_click_results_join_finalized_correction_owner() -> None:
    collector = ExplanationCollector(
        retention_count=10, entry_cap=64, pending_event_queue_bound=64,
    )
    collector.start()
    offered = CorrectionOffered(
        "offer", "opening", "selection", "Write", "Write", 1, 1,
        ("1",), (_correction_candidate(),), (), "available", "", "uia", (), 0, 1.0, 2.0, 3.0,
    )
    execution_id = "correction-click:run:offer"
    assert collector.submit(offered)
    assert collector.submit(_outcome("opening"))
    assert collector.flush(timeout=2)
    before = collector.get("opening")
    assert before is not None and before.finalized

    assert collector.submit(CorrectionResolved(
        "offer", "opening", "chosen", "click", execution_id=execution_id,
        chosen_indices=(0,), chosen_labels=("1",),
    ))
    assert collector.submit(PreviousDictationCommandResolved(
        execution_id, "correction-plan", "correction", "selection",
        "verified", None, None, True,
    ))
    assert collector.submit(PlanExecuted(
        execution_id, "text.correct_that", "success", "text(Right)", 0.1, 0.2,
    ))
    assert collector.flush(timeout=2)
    after = collector.get("opening")
    assert after is not None and after.revision > before.revision
    assert after.finalized
    assert collector.get(execution_id) is None
    assert "dictation.correction_resolved" in {entry.code for entry in after.entries}
    assert "effects.plan_executed" in {entry.code for entry in after.entries}
    assert collector.shutdown(timeout=2)


def _correction_candidate() -> CorrectionCandidate:
    return CorrectionCandidate(
        "homophone", (0, 5), "Write", "Right", "Right", (0, 5),
        "case_pattern", 0.5, None, "homophone:right",
    )


def _sample_events() -> tuple[
    tuple[RuntimeEvent, tuple[str, ...]],
    ...,
]:
    trace = _trace()
    repair = InterpretationRepair(
        "directive_homophone",
        None,
        TokenSpan(0, 1),
        ("know",),
        ("no",),
        "no_caps_next",
    )
    return (
        (ApplicationInteractionEvent("target_unavailable"), ()),
        (ApplicationSwitchResolved("utt", "fat g", "title_keywords", 0, "not_found", "app.exe", "Title", ""), ()),
        (
            _context("utt"),
            ("context.captured", "context.capture_timing"),
        ),
        (
            ContextStatusChanged(
                "utt",
                "endpoint",
                ContextStatus(
                    target="ok",
                    target_reason="reliable",
                    text="near_caret",
                    text_reason="surrounding_contiguous",
                    continuity="none",
                    continuity_reason="no_chain",
                    environment_generation=1,
                    is_password=None,
                    captured_left_context=True,
                ),
                snapshot_id="ctx",
            ),
            ("context.status",),
        ),
        (
            TextTargetResolutionObserved(
                "utt",
                replace(
                    capture_text_target_diagnostics(None, "target"),
                    command_id="edit.cursor_before_text",
                    detail_code="snapshot_unavailable",
                ),
            ),
            ("context.text_target_resolution",),
        ),
        (
            ExecutionObservationCaptured(
                "utt",
                "program",
                "ctx",
                "captured",
                ("selection.text",),
                frozenset(),
                0,
                required_fields=("selection.text",),
                obtained_fields=("selection.text",),
                hints=(
                    ContextHint(
                        id="gridcell_keyboard_editable",
                        severity="info",
                        rule_id="grid_cell_entry",
                        app_name="chrome",
                    ),
                    ContextHint(
                        id="gridcell_fresh_entry",
                        severity="info",
                        rule_id="grid_cell_entry",
                        app_name="chrome",
                    ),
                ),
            ),
            (
                "context.execution_observation",
                "context.execution_observation_hint",
                "context.execution_observation_hint",
            ),
        ),
        (
            EffectiveInsertionContextResolved(
                utterance_id="utt",
                program_id="program",
                final_target_evidence_id="target",
                source="execution_observation",
                left_text="left ",
                right_text="right",
                left_edge="contiguous",
                right_edge="document_edge",
                left_object_barrier_applied=False,
                right_object_barrier_applied=False,
                replacing_selection=False,
                left_context_source="captured",
                right_context_source="captured",
                left_text_reaches_document_start=False,
                right_text_reaches_document_end=True,
                left_text_truncated=True,
                right_text_truncated=False,
                is_password=None,
                editable=True,
                target_reliability="reliable",
            ),
            ("context.effective_insertion",),
        ),
        (
            UtteranceRecognized(
                "utt",
                trace.published_text,
                1.0,
                text_trace=trace,
                casing_repairs=2,
            ),
            (
                "recognition.immediate.general",
                "recognition.trace.general",
                "recognition.timing.general",
            ),
        ),
        (
            _quality_event("utt", "whole_utterance", trace),
            (
                "recognition.quality.q0",
                "recognition.quality_trace.q0",
                "recognition.timing.q0",
            ),
        ),
        (
            QualityCommandFallbackResolved(
                "utt", "command", "quality_command_selected", "cup",
                quality_text="up", quality_candidate_id="utt:quality:top", command_ids=("nav.up",),
            ),
            ("routing.quality_command_fallback",),
        ),
        (
            FormattingDisputeResolved(
                "utt", "quality", "quality_formatting_selected", "incompatible_actionable_programs",
                "no space camp hello", "no space cap [unk]", quality_text="no space cap hello",
                directive_ids=("no_space", "initial_cap_next"), payload_text="hello",
                payload_token_start=3, payload_token_end=4,
            ),
            ("arbitration.formatting_dispute",),
        ),
        (
            QualityRecognitionSuppressed(
                "utt",
                "quality-session",
                "provider",
                "model",
                "whole_utterance",
                "success",
                2.0,
                1.0,
                5.0,
                provider_text_trace=trace,
            ),
            (
                "recognition.quality_suppressed.q0",
                "recognition.quality_suppressed_trace.q0",
            ),
        ),
        (
            RecognitionArbitrated(
                "utt",
                "selected",
                "general",
                "primary_selected",
                1,
                candidate_directive_repair_counts=(("general", 1),),
                candidate_directive_repairs=(("general", (repair,)),),
            ),
            ("recognition.arbitrated", "arbitration.candidate"),
        ),
        (
            CommandMatched(
                "utt",
                "nav.up",
                MappingProxyType({}),
                (),
                source="general",
                repairs=(repair,),
            ),
            ("routing.command_matched",),
        ),
        (
            CommandProgramResolved(
                "utt",
                "candidate",
                "general",
                "selected",
                "closed_program_selected",
                program_id="program",
                program_form="closed_commands",
            ),
            ("routing.program_resolved",),
        ),
        (
            CommandProgramAdmission(
                "utt",
                "program",
                "admitted",
                "admitted",
                1,
                1,
            ),
            ("routing.program_admission",),
        ),
        (
            CommandProgramStepOutcome(
                "utt",
                "program",
                0,
                "nav.up",
                0,
                1,
                "low",
                "success",
            ),
            ("effects.program_step",),
        ),
        (
            CommandProgramOutcome(
                "utt",
                "program",
                "success",
                (),
                1,
                None,
                0,
                1,
                1,
                terminal_stage="complete",
            ),
            ("outcome.program",),
        ),
        (
            MixedTextConsumed(
                "utt",
                "program",
                "consumer",
                "success",
                (),
                True,
                "quality",
                False,
                True,
                True,
                terminal_stage="complete",
                execution_mode="live",
                text_effect_disposition="live_applied",
                text_delivery_status="complete",
                render_status="prepared",
                state_transaction_id="transaction",
                state_commit_disposition="committed",
                state_commit_role="mixed_success",
                resulting_state_epoch=1,
            ),
            (
                "formatting.mixed_text",
                "effects.mixed_text",
                "state.mixed_text",
                "outcome.mixed_text",
            ),
        ),
        (
            MixedTextQuarantineChanged(
                "utt",
                "affected",
                "transaction",
                "entered",
                "canonical_effect_mismatch",
            ),
            ("state.quarantine_changed",),
        ),
        (
            LastDictationRecorded(
                "utt",
                "program",
                "created_from_dictation",
                True,
                "live",
                "visible",
                "visible",
            ),
            ("dictation.record.created_from_dictation",),
        ),
        (
            LexiconChanged(
                generation="lexicon-generation:abc",
                reason="reloaded",
                data_dir="C:/lexicon",
                vocabulary_entries=2,
                replacement_entries=1,
                load_errors=(
                    LexiconLoadError(
                        "vocabulary",
                        "C:/lexicon/vocabulary.json",
                        "invalid",
                        "ValueError: duplicate JSON key",
                    ),
                ),
            ),
            ("formatting.lexicon_changed",),
        ),
        (
            LexiconProposalDiscarded(
                proposal_id="lexicon:utt:1",
                elapsed_ms=812.5,
            ),
            ("formatting.lexicon_proposal_discarded",),
        ),
        (
            DictationContinuity(
                "utt",
                "captured",
                "seeded",
                "captured_context",
                "chain",
                "element",
            ),
            (
                "dictation.continuity.seeded",
                "dictation.continuity_counters",
                "dictation.continuity_text",
            ),
        ),
        (
            PreviousDictationCommandResolved(
                "utt",
                "program",
                "cap",
                "selection",
                "publish",
                None,
                None,
                True,
            ),
            ("dictation.target", "dictation.command_resolved"),
        ),
        (
            CorrectionOffered(
                "offer", "utt", "record", "Write", "Write", 1, 1,
                ("1",), (_correction_candidate(),), (), "available", "", "uia", (), 0, 1.0, 2.0, 3.0,
            ),
            ("dictation.correction_offered", "dictation.correction_candidate"),
        ),
        (
            CorrectionResolved("offer", "utt", "cancelled", "voice"),
            ("dictation.correction_resolved",),
        ),
        (
            CorrectionLearningUpdated(
                "offer", "utt", "chosen", True, "updated",
                execution_id="utt-choice", chosen_indices=(0,),
                deltas=(
                    KeyDelta(
                        "lc_" + "0" * 64, "homophone", "write", "recognition",
                        "right", "selected", "created", 1, 1,
                    ),
                ),
            ),
            ("dictation.correction_learning", "dictation.correction_learning_key"),
        ),
        (
            LexiconPersistenceFailed(
                "corrections", "C:/lexicon/corrections.json", 3, "OSError: disk full",
            ),
            ("formatting.lexicon_persistence_failed",),
        ),
        (
            CorrectionNotice("utt", "shown", "No correction alternatives found", 1.5),
            ("dictation.correction_notice",),
        ),
        (
            CorrectionRecognitionResolved("utt", 1, "unknown", "[unk]", True, "unknown"),
            ("routing.correction_recognition",),
        ),
        (
            CorrectionPicksChanged("offer", "utt", "voice", "utt-pick", ("C", "F"), ("F",), 1),
            ("dictation.correction_picks",),
        ),
        (
            CommandRejected("utt", "unknown", "recognition_ambiguous"),
            ("routing.command_rejected",),
        ),
        (
            PlanExecuted(
                "utt",
                "nav.up",
                "success",
                "key(up)",
                0.1,
                0.2,
                platform_ops_total=1,
                platform_ops_executed=1,
            ),
            ("effects.plan_executed",),
        ),
        (
            MicStateChanged("awake", "asleep", "utt"),
            ("audio.mic_state_changed",),
        ),
        (
            ShowRecognitionResolved(
                "utt",
                "dismiss_unknown",
                "unknown_consumed",
                "show_transient",
                1,
                constrained_text="[unk]",
            ),
            ("routing.show_recognition",),
        ),
        (
            ShowTargetsChanged(
                "show-transition",
                "utt",
                "shown",
                1,
                3,
                None,
                2,
                False,
                4.0,
                "command",
                2.5,
                1,
                "foreground",
                6.5,
            ),
            ("state.show_targets_changed",),
        ),
        (
            ShowModeChanged(
                "show-transition",
                "utt",
                "off",
                "transient",
                "command",
                1,
            ),
            ("state.show_mode_changed",),
        ),
        (
            ShowTransitionRefused(
                "show-refusal",
                "utt",
                "sticky",
                "show_unavailable",
            ),
            ("state.show_transition_refused",),
        ),
        (
            GridEvent("mode", "grid_command", "sticky", 1, "utt"),
            ("grid.mode",),
        ),
        (
            UtteranceTimingLedger(
                "utt",
                "plain_dictation",
                transaction_start_ms=3.0,
                terminal_ms=40.0,
                unattributed_ms=5.0,
            ),
            ("timing.ledger",),
        ),
        (
            _outcome("utt"),
            ("outcome.utterance",),
        ),
    )


def _quality_event(
    utterance_id: str,
    purpose: str,
    trace: RecognitionTextTrace,
) -> QualityRecognitionResolved:
    return QualityRecognitionResolved(
        utterance_id=utterance_id,
        quality_session_id=f"quality-{purpose}",
        provider_id="provider",
        model_id="model",
        purpose=purpose,  # type: ignore[arg-type]
        status="success",
        use=(
            "fast_plain_payload"
            if purpose == "whole_utterance"
            else "timely_quality_payload"
        ),
        text=trace.published_text,
        canonical_start_sample=0,
        canonical_end_sample=100,
        started_monotonic=1.0,
        completed_monotonic=2.0,
        decode_duration_ms=1.0,
        generation=1,
        provider_text_trace=trace,
    )


def _trace() -> RecognitionTextTrace:
    return RecognitionTextTrace(
        "  i   went monday  ",
        "i went monday",
        "I went Monday",
        (
            RecognitionCasingRepair(0, "i", "I"),
            RecognitionCasingRepair(2, "monday", "Monday"),
        ),
    )


def _context(utterance_id: str) -> ContextCaptured:
    return ContextCaptured(
        utterance_id,
        "fresh",
        "ctx",
        frozenset(),
        frozenset(),
        1.0,
        0.0,
        1,
        0,
        ContextConsistency(),
    )


def _outcome(
    utterance_id: str,
    *,
    status: str = "success",
    reason: str | None = None,
    stage: str = "complete",
    text: str = "spoken text",
    text_length: int = 0,
) -> UtteranceOutcome:
    return UtteranceOutcome(
        utterance_id,
        text,
        status,  # type: ignore[arg-type]
        "ctx",
        total_ops=1,
        executed_ops=1 if status == "success" else 0,
        terminal_stage=stage,  # type: ignore[arg-type]
        primary_failure_reason=reason,
        state_transaction_id=f"transaction-{utterance_id}",
        state_commit_disposition="committed",
        state_commit_role="failure_bookkeeping",
        resulting_state_epoch=1,
        text_length=text_length,
    )


def _explanation_from_events(
    *events: RuntimeEvent,
) -> UtteranceExplanation:
    assert events
    entries: list[ExplanationEntry] = []
    terminal: UtteranceOutcome | None = None
    for event in events:
        entries.extend(
            project_runtime_event(
                event,
                sequence_start=len(entries),
                late=False,
            )
        )
        if isinstance(event, UtteranceOutcome):
            terminal = event
    present_layers = {entry.layer for entry in entries}
    all_layers = (
        "audio",
        "context",
        "recognition",
        "arbitration",
        "routing",
        "formatting",
        "dictation",
        "effects",
        "state",
        "outcome",
    )
    return UtteranceExplanation(
        utterance_id=events[0].utterance_id,
        entries=tuple(entries),
        terminal_status=None if terminal is None else terminal.status,
        terminal_stage=None if terminal is None else terminal.terminal_stage,
        primary_failure_reason=(
            None if terminal is None else terminal.primary_failure_reason
        ),
        secondary_failure_reason=(
            None if terminal is None else terminal.secondary_failure_reason
        ),
        gap_layers=tuple(
            layer for layer in all_layers if layer not in present_layers
        ),  # type: ignore[arg-type]
        truncated=False,
        projection_errors=0,
        terminal_text=None if terminal is None else terminal.text or None,
        terminal_text_length=(
            0 if terminal is None else terminal.text_length
        ),
        terminal_snapshot_id=(
            None if terminal is None else terminal.snapshot_id
        ),
        terminal_total_ops=0 if terminal is None else terminal.total_ops,
        event_count=len(events),
    )


def _wait_until(predicate: object, timeout: float = 1.0) -> bool:
    assert callable(predicate)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return bool(predicate())
