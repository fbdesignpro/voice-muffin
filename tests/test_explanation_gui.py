# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import replace
from typing import Literal, get_args, get_origin, get_type_hints

import pytest

import voice_muffin.runtime.explanation_gui as explanation_gui_module
from voice_muffin.commands.characters import CharacterSequenceFailureCode
from voice_muffin.commands.model import (
    PAYLOAD_BOUNDARY_STATUSES,
    CommandMatch,
    DeclaredPayload,
    ExecutionStatus,
    InterpretationRepair,
    ResolvedWindowTarget,
    TokenSpan,
)
from voice_muffin.commands.resolver import (
    PROGRAM_REFUSAL_REASONS,
    ReservedSpellDetailCode,
)
from voice_muffin.context.app_rules import (
    DOCS_A11Y_OK_HINT_ID,
    DOCS_A11Y_UNVERIFIED_EMPTY_HINT_ID,
    DOCS_DEGRADED_HINT_ID,
    DOCS_SCREEN_READER_OFF_HINT_ID,
    GRIDCELL_FRESH_ENTRY_HINT_ID,
    GRIDCELL_KEYBOARD_EDITABLE_HINT_ID,
)
from voice_muffin.context.model import ContextConsistency, ContextHint, WindowRef
from voice_muffin.devtools.run_commands import _format_event
from voice_muffin.gui.logs import build_gui_log_record, curate_log_card
from voice_muffin.platform.base import EffectEvidence
from voice_muffin.recognition.model import (
    ARBITRATION_STATUSES,
    COMMAND_SHAPES,
    RecognitionCasingRepair,
    RecognitionTextTrace,
)
from voice_muffin.runtime.context_status import ContextStatus
from voice_muffin.runtime.events import (
    CommandMatched,
    CommandProgramOutcome,
    CommandProgramResolved,
    CommandProgramStepOutcome,
    CommandProgramStepSelected,
    CommandRejected,
    ContextCaptured,
    ContextStatusChanged,
    DirectiveStateEvidence,
    DirectiveStateOriginEvidence,
    EffectiveInsertionContextResolved,
    ExecutionObservationCaptured,
    LastDictationDisposition,
    MixedTextConsumed,
    PlanExecuted,
    PlanOutcome,
    QualityRecognitionResolved,
    QualityRecognitionSuppressed,
    RecognitionArbitrated,
    RuntimeEvent,
    UtteranceOutcome,
    UtteranceRecognized,
)
from voice_muffin.runtime.explanation import (
    ExplanationCollector,
    ExplanationEntry,
    UtteranceExplanation,
    project_runtime_event,
)
from voice_muffin.runtime.explanation_gui import (
    GuiLine,
    build_gui_explanation,
    quote_gui_text,
    render_gui,
    render_gui_delta,
)
from voice_muffin.runtime.explanation_wording import (
    DICTATION_REASON_WORDING,
    EFFECT_EVIDENCE_WORDING,
    EXECUTION_STATUS_WORDING,
    HINT_WORDING,
    RECORD_WORDING,
    ROUTING_REASON_WORDING,
    SPELL_DETAIL_WORDING,
)
from voice_muffin.runtime.last_dictation import (
    LAST_DICTATION_REASON_CLASSIFICATIONS,
)
from voice_muffin.transcription.model import CapitalizationOutcome


@pytest.mark.parametrize(
    ("value", "expected"),
    (
        ("", '""'),
        ('say "hi" \\', '"say \\"hi\\" \\\\"'),
        ("one\r\ntwo", '"one[NEWLINE]two"'),
        ("one\rtwo", '"one[CR]two"'),
        ("one\ntwo", '"one[NEWLINE]two"'),
        ("one\ttwo", '"one[TAB]two"'),
        (" leading", '"[SPACE]leading"'),
        ("trailing ", '"trailing[SPACE]"'),
        ("two  spaces", '"two[SPACE x2]spaces"'),
        ("\x01\x85", '"[U+0001][U+0085]"'),
        ("\uFEFF", '"[U+FEFF]"'),
        ("[BARRIER]", '"[BARRIER]"'),
    ),
)
def test_quote_gui_text_makes_exact_text_visibly_unambiguous(
    value: str,
    expected: str,
) -> None:
    assert quote_gui_text(value) == expected


def test_typed_arbitration_and_payload_seams_remain_closed() -> None:
    arbitration_hints = get_type_hints(RecognitionArbitrated)
    context_hints = get_type_hints(EffectiveInsertionContextResolved)
    program_hints = get_type_hints(CommandProgramResolved)
    payload_hints = get_type_hints(DeclaredPayload)

    assert _literal_values(arbitration_hints["status"]) == set(
        ARBITRATION_STATUSES
    )
    assert _literal_values(arbitration_hints["selected_shape"]) == set(
        COMMAND_SHAPES
    )
    assert _literal_values(program_hints["payload_boundary_status"]) == set(
        PAYLOAD_BOUNDARY_STATUSES
    )
    assert _literal_values(payload_hints["boundary_status"]) == set(
        PAYLOAD_BOUNDARY_STATUSES
    )
    assert _literal_values(context_hints["source"]) == {
        "endpoint",
        "execution_observation",
    }
    assert _literal_values(context_hints["left_context_source"]) == {
        "captured",
        "dictation_continuity",
        "app_rule",
        "unavailable",
    }
    assert _literal_values(context_hints["target_reliability"]) == {
        "reliable",
        "known_password",
        "known_noneditable",
        "insufficient",
        "conflicting",
    }

    with pytest.raises(ValueError, match="arbitration status"):
        RecognitionArbitrated(
            "typed",
            "future_status",  # type: ignore[arg-type]
            None,
            "future",
            0,
        )
    with pytest.raises(ValueError, match="command shape"):
        RecognitionArbitrated(
            "typed",
            "selected",
            "general",
            "future",
            1,
            selected_shape="future_shape",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="payload boundary"):
        CommandProgramResolved(
            "typed",
            "candidate",
            "general",
            "selected",
            "selected",
            payload_boundary_status="future_boundary",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="context source"):
        _effective_context("typed", source="future_source")


@pytest.mark.parametrize("status", ARBITRATION_STATUSES)
@pytest.mark.parametrize("shape", (*COMMAND_SHAPES, None))
def test_every_typed_arbitration_value_survives_projection(
    status: str,
    shape: str | None,
) -> None:
    entry = project_runtime_event(
        RecognitionArbitrated(
            "typed",
            status,  # type: ignore[arg-type]
            "general" if shape is not None else None,
            "raw_reason",
            1 if shape is not None else 0,
            selected_shape=shape,  # type: ignore[arg-type]
            endpoint_to_selected_plan_ms=12.5,
        )
    )[0]

    assert entry.field("status") == status
    assert entry.field("selected_shape") == (
        "unavailable" if shape is None else shape
    )
    assert entry.field("endpoint_to_selected_plan_ms") == "12.500"


@pytest.mark.parametrize("status", (*PAYLOAD_BOUNDARY_STATUSES, None))
def test_every_payload_boundary_value_survives_projection(
    status: str | None,
) -> None:
    entry = project_runtime_event(
        CommandProgramResolved(
            "payload",
            "candidate",
            "general",
            "selected",
            "selected",
            program_id="program",
            payload_boundary_status=status,  # type: ignore[arg-type]
        )
    )[0]

    assert entry.field("payload_boundary_status") == (
        "unavailable" if status is None else status
    )


def test_projection_keeps_casing_context_and_all_requested_timings() -> None:
    trace = _trace()
    recognized = project_runtime_event(
        UtteranceRecognized(
            "projection",
            trace.published_text,
            1.0,
            text_trace=trace,
            casing_repairs=1,
        )
    )
    context = project_runtime_event(_effective_context("projection"))[0]
    plan = project_runtime_event(
        PlanExecuted(
            "projection",
            "nav.up",
            "success",
            "key(up)",
            2.5,
            3.5,
            endpoint_to_execution_ms=7.5,
        )
    )[0]
    program = project_runtime_event(
        CommandProgramOutcome(
            "projection",
            "program",
            "success",
            (),
            1,
            None,
            0,
            1,
            1,
            endpoint_to_terminal_ms=9.5,
        )
    )[0]

    assert recognized[0].field("casing_repairs") == "1"
    assert recognized[1].field("casing_repair_count") == "1"
    assert context.field("left_text") == "left "
    assert context.field("right_text") == ""
    assert context.field("left_text_truncated") == "false"
    assert context.field("right_text_reaches_document_end") == "true"
    assert plan.field("plan_ms") == "2.500"
    assert plan.field("execute_ms") == "3.500"
    assert plan.field("endpoint_to_execution_ms") == "7.500"
    assert program.field("endpoint_to_terminal_ms") == "9.500"


def test_typed_window_target_survives_projection_and_drives_the_headline() -> None:
    target = ResolvedWindowTarget(
        WindowRef("test", "notes"),
        'Notes "Today"',
        "notepad",
        100,
        ("notes", "today"),
        tie_break_class="active_window",
    )
    match = CommandMatch(
        "window.switch_to",
        {"target": target},
        2,
        0,
    )
    matched = CommandMatched(
        "window-target",
        "window.switch_to",
        {"target": target},
        (match,),
        source="general",
    )
    projected = project_runtime_event(matched)[0]

    assert projected.field("window_title") == 'Notes "Today"'
    assert projected.field("window_app_name") == "notepad"
    assert projected.field("window_tie_break_class") == "active_window"

    model = _explanation(
        RecognitionArbitrated(
            "window-target",
            "selected",
            "general",
            "window_selected",
            1,
            selected_shape="open_window",
        ),
        matched,
        _outcome("window-target"),
    ).to_gui()

    assert _line(model, "arbitration.headline").sentence == (
        'Exact command (window "Notes \\"Today\\"", active window)'
    )


def test_selected_homophone_text_survives_projection() -> None:
    repair = InterpretationRepair(
        "integer_homophone",
        "count",
        TokenSpan(1, 2),
        ("for",),
        ("four",),
    )
    model = _explanation(
        CommandMatched(
            "selected-text",
            "cursor.up",
            {},
            (),
            source="general",
            repairs=(repair,),
            diagnostic_repaired_text="up four",
        ),
        _outcome("selected-text"),
    ).to_gui()

    assert _value(model, "routing.command", "routing.selected_text") == (
        "up four"
    )


def test_delivery_line_shows_exact_rendered_text() -> None:
    model = _explanation(
        MixedTextConsumed(
            utterance_id="delivery-text",
            program_id="program",
            consumer_id="live_mixed_text",
            status="success",
            directive_ids=(),
            payload_present=True,
            payload_source="general_fallback",
            execution_observation_present=False,
            consumed=True,
            committed=True,
            text_delivery_status="complete",
            text_utf16_units_total=7,
            text_utf16_units_confirmed=7,
            diagnostic_rendered_text=" Hello ",
        ),
        _outcome("delivery-text"),
    ).to_gui()

    assert _line(model, "execution.text_delivery").sentence == (
        '"[SPACE]Hello[SPACE]" — complete; confirmed 7/7 UTF-16 units'
    )
    assert _value(
        model,
        "execution.text_delivery",
        "execution.delivery.text",
    ) == " Hello "


def test_full_gui_model_is_pure_structured_and_terminal_authoritative() -> None:
    trace = _trace()
    explanation = _explanation(
        UtteranceRecognized(
            "full",
            trace.published_text,
            1.0,
            source="general",
            configured_sources=("general", "command_bias"),
            enabled_sources=("general",),
            text_trace=trace,
            casing_repairs=1,
        ),
        _quality("full", purpose="whole_utterance", use="fast_plain_payload"),
        RecognitionArbitrated(
            "full",
            "selected",
            "general",
            "general_plain_payload_preferred",
            1,
            selected_shape="free_text",
            endpoint_to_selected_plan_ms=4.25,
        ),
        CommandProgramResolved(
            "full",
            "candidate",
            "general",
            "selected",
            "program_selected",
            program_id="program",
            program_form="plain_payload",
            payload_owner="plain",
            payload_boundary_status="whole_utterance",
        ),
        _effective_context("full", is_password=True),
        PlanExecuted(
            "full",
            "dictation.insert",
            "success",
            "text",
            1.25,
            2.5,
            platform_ops_total=1,
            platform_ops_executed=1,
            effect_evidence=EffectEvidence.INPUT_DELIVERED,
        ),
        _outcome("full", total_ops=1, executed_ops=1),
        revision=7,
    )

    first = build_gui_explanation(explanation)
    second = build_gui_explanation(explanation)

    assert first == second == explanation.to_gui()
    assert tuple(section.section_id for section in first.sections) == (
        "recognition",
        "arbitration",
        "context",
        "execution",
        "outcome",
    )
    assert first.revision == 7
    assert first.finalized
    assert first.terminal_tone == "success"
    assert _line(first, "recognition.general").sentence == (
        '"[SPACE x2]monday[SPACE x2]" '
        '(canonical: "monday") (cased: "Monday")'
    )
    assert _line(first, "recognition.command_bias").sentence == (
        "unavailable after an earlier deadline miss; commands remain "
        "enabled through the general recognizer"
    )
    assert _line(first, "recognition.command_bias").tone == "warning"
    q0_value = next(
        value
        for value in _line_prefix(first, "quality.q0.").values
        if value.key == "quality.q0.text"
    )
    assert _line_prefix(first, "quality.q0.").label == "High Accuracy"
    assert _line_prefix(first, "quality.q0.").sentence == (
        '"Monday" — Agreed with fast recognition and was used'
    )
    assert q0_value.compare_to == "recognition.general.published"
    assert _value(first, "arbitration.headline", "arbitration.selected_shape") == (
        "free_text"
    )
    assert not _has_line(first, "payload.boundary")
    assert _line(first, "context.left").sentence == (
        'Captured from app (source unknown): [DOC-START]"left[SPACE]"'
    )
    assert _line(first, "context.right").sentence == 'Captured from app (source unknown): ""[DOC-END]'
    assert "observe-only" in _line(first, "context.password").sentence
    assert _line(first, "outcome.terminal").tone == "success"
    assert _value(first, "execution.plan.0", "execution.ops_summary") == "text"

    rendered = render_gui(first)
    assert "✓ Fast-General" in rendered
    assert "evidence: #000 recognition.immediate.general" in rendered
    assert "values: recognition.general.raw=" in rendered
    assert "arbitration.selected_shape=free_text" in rendered


@pytest.mark.parametrize("routing_mode", ("show_transient", "show_sticky"))
def test_live_show_number_lane_replaces_unadmitted_command_lane_in_log_panel(
    routing_mode: str,
) -> None:
    configured = ("general", "command_bias", "show_number", "grid_label")
    admitted = ("general", "show_number")
    general_trace = RecognitionTextTrace("hello", "hello", "hello", ())
    show_trace = RecognitionTextTrace("five", "five", "five", ())
    model = _explanation(
        UtteranceRecognized(
            "show-lane",
            "hello",
            1.0,
            source="general",
            configured_sources=configured,
            enabled_sources=configured,
            admitted_sources=admitted,
            routing_mode=routing_mode,  # type: ignore[arg-type]
            text_trace=general_trace,
        ),
        UtteranceRecognized(
            "show-lane",
            "five",
            1.0,
            source="show_number",
            configured_sources=configured,
            enabled_sources=configured,
            admitted_sources=admitted,
            routing_mode=routing_mode,  # type: ignore[arg-type]
            text_trace=show_trace,
        ),
        _outcome("show-lane"),
    ).to_gui()

    assert _has_line(model, "recognition.general")
    assert _line(model, "recognition.show_number").sentence == '"five"'
    assert not _has_line(model, "recognition.command_bias")
    assert not _has_line(model, "recognition.grid_label")
    assert not model.integrity_messages


@pytest.mark.parametrize("source,routing_mode", [("show_number", "show_transient"), ("grid_label", "grid_transient")])
def test_constrained_only_overlay_does_not_report_unused_general_lane_missing(source, routing_mode) -> None:
    configured = ("general", "command_bias", "show_number", "grid_label")
    model = _explanation(
        UtteranceRecognized(
            "show-only",
            "three one six",
            1.0,
            source=source,
            configured_sources=configured,
            enabled_sources=configured,
            admitted_sources=(source,),
            routing_mode=routing_mode,
        ),
        _outcome("show-only"),
    ).to_gui()

    assert _has_line(model, f"recognition.{source}")
    assert not _has_line(model, "recognition.general")
    assert not _has_line(model, "recognition.command_bias")
    assert not any("terminal evidence" in message for message in model.integrity_messages)


def test_missing_admitted_show_lane_still_reports_integrity_failure() -> None:
    configured = ("general", "command_bias", "show_number")
    model = _explanation(
        UtteranceRecognized(
            "missing-show",
            "three one six",
            1.0,
            configured_sources=configured,
            enabled_sources=configured,
            admitted_sources=("general", "show_number"),
            routing_mode="show_sticky",
        ),
        _outcome("missing-show"),
    ).to_gui()

    assert "no terminal result" in _line(model, "recognition.show_number").sentence
    assert not _has_line(model, "recognition.command_bias")
    assert any("show_number" in message for message in model.integrity_messages)


def test_normal_route_hides_globally_configured_modal_lanes() -> None:
    model = _explanation(
        UtteranceRecognized(
            "normal-lanes",
            "hello",
            1.0,
            configured_sources=("general", "command_bias", "show_number", "grid_label"),
            enabled_sources=("general", "show_number", "grid_label"),
        ),
        _outcome("normal-lanes"),
    ).to_gui()

    assert not _has_line(model, "recognition.show_number")
    assert not _has_line(model, "recognition.grid_label")
    assert not any("terminal evidence" in message for message in model.integrity_messages)


def test_high_accuracy_line_explains_when_it_overrode_fast_recognition() -> None:
    fast_trace = RecognitionTextTrace(
        "munday",
        "munday",
        "Munday",
        (RecognitionCasingRepair(0, "munday", "Munday"),),
    )
    model = _explanation(
        UtteranceRecognized(
            "quality-override",
            fast_trace.published_text,
            1.0,
            source="general",
            text_trace=fast_trace,
            casing_repairs=1,
        ),
        _quality(
            "quality-override",
            purpose="whole_utterance",
            use="fast_plain_payload",
        ),
        _outcome("quality-override"),
    ).to_gui()

    assert _line_prefix(model, "quality.q0.").sentence == (
        '"Monday" — Overrode the fast recognition result "Munday"'
    )


@pytest.mark.parametrize(
    ("status", "expected"),
    (
        ("no_speech", "no speech was detected"),
        ("no_text", "speech produced no text"),
        ("overflow", "audio input overflowed"),
        ("deadline_exceeded", "recognition missed its deadline"),
        ("recognizer_error", "recognizer reported an error"),
        ("cancelled", "recognition was cancelled"),
        ("stopped", "recognition stopped"),
        ("source_overloaded", "recognition source was overloaded"),
    ),
)
def test_every_immediate_failure_gets_a_status_line(
    status: str,
    expected: str,
) -> None:
    model = _explanation(
        UtteranceRecognized(
            "recognition-failure",
            "",
            1.0,
            status=status,  # type: ignore[arg-type]
        ),
        _outcome("recognition-failure", status="unmatched"),
    ).to_gui()

    assert expected in _line(model, "recognition.general").sentence


def test_command_recognizer_failure_says_general_command_fallback_remains() -> None:
    model = _explanation(
        UtteranceRecognized(
            "command-recognition-failure",
            "undo",
            1.0,
            source="general",
            configured_sources=("general", "command_bias"),
            enabled_sources=("general",),
            admitted_sources=("general", "command_bias"),
            text_trace=RecognitionTextTrace("undo", "undo", "undo"),
        ),
        UtteranceRecognized(
            "command-recognition-failure",
            "",
            1.0,
            source="command_bias",
            status="deadline_exceeded",
            configured_sources=("general", "command_bias"),
            enabled_sources=("general",),
            admitted_sources=("general", "command_bias"),
        ),
        _outcome("command-recognition-failure"),
    ).to_gui()

    assert _line(model, "recognition.command_bias").sentence == (
        "recognition missed its deadline; commands remain enabled through "
        "the general recognizer"
    )


def test_enabled_but_missing_recognition_lane_is_integrity_failure() -> None:
    model = _explanation(
        UtteranceRecognized(
            "missing-lane",
            "hello",
            1.0,
            configured_sources=("general", "command_bias"),
            enabled_sources=("general", "command_bias"),
            text_trace=RecognitionTextTrace("hello", "hello", "hello"),
        ),
        _outcome("missing-lane"),
    ).to_gui()

    missing = _line(model, "recognition.command_bias")
    assert missing.tone == "error"
    assert "no terminal result" in missing.sentence
    assert any("command_bias" in message for message in model.integrity_messages)


def test_no_action_uses_exact_heard_text_but_reserves_nothing_for_empty_results() -> None:
    heard = _explanation(
        UtteranceRecognized(
            "no-action-heard",
            "mumble mumble",
            1.0,
            text_trace=RecognitionTextTrace(
                "mumble mumble",
                "mumble mumble",
                "mumble mumble",
            ),
        ),
        RecognitionArbitrated(
            "no-action-heard",
            "no_action",
            None,
            "no_executable_candidate",
            0,
        ),
        _outcome("no-action-heard", status="unmatched"),
    ).to_gui()
    empty = _explanation(
        UtteranceRecognized(
            "no-action-empty",
            "",
            1.0,
            status="no_speech",
        ),
        RecognitionArbitrated(
            "no-action-empty",
            "no_action",
            None,
            "no_executable_candidate",
            0,
        ),
        _outcome("no-action-empty", status="unmatched"),
    ).to_gui()

    assert _line(heard, "arbitration.headline").sentence == (
        'No action — heard: "mumble mumble"'
    )
    assert _line(empty, "arbitration.headline").sentence == "Nothing recognized"


@pytest.mark.parametrize(
    ("status", "reason", "expected"),
    (
        (
            "recognition_ambiguous",
            "incompatible_actionable_command_families",
            "No action: recognizers disagreed about the kind of command",
        ),
        (
            "recognition_context_stale",
            "command_bias_window_vocabulary_changed",
            "No action: the window list changed during the utterance",
        ),
        (
            "program_rejected",
            "program_identity_reused",
            "Command rejected: the same program identity was reused by multiple candidates",
        ),
    ),
)
def test_nonselected_arbitration_statuses_have_distinct_headlines(
    status: str,
    reason: str,
    expected: str,
) -> None:
    model = _explanation(
        RecognitionArbitrated(
            "arbitration-status",
            status,  # type: ignore[arg-type]
            None,
            reason,
            2,
        ),
        _outcome("arbitration-status", status="unmatched"),
    ).to_gui()

    assert _line(model, "arbitration.headline").sentence == expected


@pytest.mark.parametrize(
    ("source", "deduplicated", "expected"),
    (
        ("command_bias", False, "Exact command (command recognizer)"),
        ("general", False, "Exact command (general recognizer provided fallback)"),
        ("general", True, "Exact command (both recognizers agreed)"),
    ),
)
def test_selected_closed_command_headline_uses_typed_source_and_deduplication(
    source: str,
    deduplicated: bool,
    expected: str,
) -> None:
    model = _explanation(
        RecognitionArbitrated(
            "selected-source",
            "selected",
            source,  # type: ignore[arg-type]
            "selected",
            1,
            selected_shape="closed",
            deduplicated=deduplicated,
        ),
        _outcome("selected-source"),
    ).to_gui()

    assert _line(model, "arbitration.headline").sentence == expected


def test_command_with_text_headline_avoids_internal_open_tail_term() -> None:
    model = _explanation(
        RecognitionArbitrated(
            "command-with-text",
            "selected",
            "general",
            "general_plain_payload_preferred",
            1,
            selected_shape="free_text",
        ),
        CommandProgramResolved(
            "command-with-text",
            "candidate",
            "general",
            "selected",
            "program_selected",
            program_id="program",
            program_form="open_tail_command_payload",
            payload_owner="open_tail_command",
            payload_boundary_status="validated",
            step_count=1,
            steps=(
                CommandProgramStepSelected(
                    0,
                    "edit.select_text",
                    0,
                    2,
                    "low",
                    "plan",
                ),
            ),
        ),
        _outcome("command-with-text"),
    ).to_gui()

    assert _line(model, "arbitration.headline").sentence == (
        "Command with text: edit.select_text"
    )


@pytest.mark.parametrize(
    ("status", "use", "fallback", "tone", "role", "present"),
    (
        ("success", "fast_plain_payload", None, "success", "headline", True),
        (
            "deadline_exceeded",
            "general_fallback",
            "quality_deadline",
            "warning",
            "headline",
            True,
        ),
        (
            "provider_error",
            "general_fallback",
            "quality_error",
            "warning",
            "headline",
            True,
        ),
        (
            "overflow",
            "general_fallback",
            "quality_overflow",
            "warning",
            "headline",
            True,
        ),
        (
            "no_text",
            "general_fallback",
            "quality_no_text",
            "warning",
            "headline",
            True,
        ),
        ("success", "revision_eligible", None, "info", "detail", True),
        ("success", "discarded_q0", None, "muted", "detail", True),
        (
            "success",
            "discarded_because_payload",
            None,
            "muted",
            "detail",
            True,
        ),
        ("disabled", "discarded_q0", None, "muted", "detail", False),
        ("not_permitted", "discarded_q0", None, "muted", "detail", False),
        ("cancelled", "discarded_q0", "cancelled", "muted", "detail", True),
        ("stopped", "discarded_q0", None, "muted", "detail", True),
    ),
)
def test_q0_disposition_matrix(
    status: str,
    use: str,
    fallback: str | None,
    tone: str,
    role: str,
    present: bool,
) -> None:
    model = _explanation(
        _quality(
            "q0",
            purpose="whole_utterance",
            status=status,
            use=use,
            fallback=fallback,
        ),
        _outcome("q0"),
    ).to_gui()
    lines = _lines_with_prefix(model, "quality.q0.")

    assert bool(lines) is present
    if present:
        assert lines[0].tone == tone
        assert lines[0].role == role


@pytest.mark.parametrize(
    ("status", "use", "fallback", "expected", "tone"),
    (
        (
            "success",
            "timely_quality_payload",
            None,
            '"Monday" (high accuracy)',
            "success",
        ),
        (
            "deadline_exceeded",
            "general_fallback",
            "quality_deadline",
            '"general fallback" (fast recognition; high accuracy timed out)',
            "warning",
        ),
        (
            "provider_error",
            "quality_required_unavailable",
            "quality_error",
            "high-accuracy recognition was required",
            "warning",
        ),
    ),
)
def test_qpayload_disposition_matrix(
    status: str,
    use: str,
    fallback: str | None,
    expected: str,
    tone: str,
) -> None:
    model = _explanation(
        _quality(
            "qpayload",
            purpose="explicit_payload",
            status=status,
            use=use,
            fallback=fallback,
        ),
        CommandProgramResolved(
            "qpayload",
            "candidate",
            "general",
            "selected",
            "program_selected",
            program_id="program",
            program_form="open_tail_command_payload",
            payload_owner="open_tail_command",
            payload_boundary_status="validated",
        ),
        _outcome("qpayload"),
    ).to_gui()

    line = _line(model, "payload.selected")
    assert expected in line.sentence
    assert line.label == "Command Text"
    assert line.tone == tone
    assert _value(model, line.line_id, "payload.provider_id") == "provider"
    assert _value(model, line.line_id, "payload.model_id") == "model"


@pytest.mark.parametrize("use", ("timely_quality_payload", "quality_required_unavailable"))
def test_qpayload_only_uses_are_integrity_failures_in_q0(use: str) -> None:
    status = "success" if use == "timely_quality_payload" else "provider_error"
    model = _explanation(
        _quality(
            "wrong-quality-lane",
            purpose="whole_utterance",
            status=status,
            use=use,
            fallback=None if status == "success" else "quality_error",
        ),
        _outcome("wrong-quality-lane"),
    ).to_gui()

    assert any(
        "Unrecognized Q0 disposition" in message
        for message in model.integrity_messages
    )


@pytest.mark.parametrize(
    ("status", "expected_failure"),
    (
        (None, False),
        ("not_computed", False),
        ("whole_utterance", False),
        ("validated", False),
        ("timing_unavailable", True),
        ("invalid_boundary", True),
    ),
)
def test_payload_boundary_uses_a_positive_failure_allowlist(
    status: str | None,
    expected_failure: bool,
) -> None:
    model = _explanation(
        CommandProgramResolved(
            "boundary",
            "candidate",
            "general",
            "selected",
            "program_selected",
            program_id="program",
            program_form="open_tail_command_payload",
            payload_owner="open_tail_command",
            payload_boundary_status=status,  # type: ignore[arg-type]
        ),
        _outcome("boundary"),
    ).to_gui()

    assert _has_line(model, "payload.boundary") is expected_failure


def test_typed_rejection_value_is_quoted_without_parsing_the_utterance() -> None:
    model = _explanation(
        CommandRejected(
            "typed-rejection",
            "select missing text",
            "text_not_found",
            command_id="text.select",
            rejected_slot_name="target",
            rejected_slot_value='missing "text"',
        ),
        _outcome(
            "typed-rejection",
            status="rejected",
            reason="text_not_found",
        ),
    ).to_gui()
    line = _line(model, "routing.rejected")

    assert line.sentence == 'the requested text was not found: "missing \\"text\\""'
    assert _value(model, line.line_id, "rejection.command_id") == "text.select"
    assert _value(model, line.line_id, "rejection.slot_name") == "target"
    assert _value(model, line.line_id, "rejection.attempted_value") == (
        'missing "text"'
    )


def test_continuity_complete_miss_adds_actionable_context_note() -> None:
    details = (
        "evidence=definitive_miss decision=reject overlap_status=no_overlap; "
        "complete reliable left context excludes the requested phrase"
    )
    explanation = _explanation(
        CommandRejected(
            "complete-miss",
            "select missing text",
            "continuity_complete_miss",
            details=details,
            command_id="text.select",
            rejected_slot_name="target",
            rejected_slot_value="missing text",
        ),
        _outcome(
            "complete-miss",
            status="rejected",
            reason="continuity_complete_miss",
        ),
    )
    model = explanation.to_gui()

    rejected = _line(model, "routing.rejected")
    note = _line(model, "context.selection_note")
    assert rejected.sentence == (
        'the requested text was not found in complete reliable context: '
        '"missing text"'
    )
    assert _value(model, rejected.line_id, "rejection.details") == details
    assert note.sentence == (
        'Complete reliable context did not contain "missing text"; retained '
        "dictation was not used as a fallback"
    )
    assert _value(
        model,
        note.line_id,
        "context.selection.evidence",
    ) == "definitive_miss"
    assert _value(
        model,
        note.line_id,
        "context.selection.details",
    ) == details
    concise = explanation.render_concise()
    assert "details=evidence=definitive_miss" in concise
    assert "complete reliable left context excludes" in concise


def test_typed_malformed_spell_refusal_stays_specific_and_consistent() -> None:
    model = _explanation(
        _quality(
            "typed-spell-refusal",
            purpose="whole_utterance",
            status="cancelled",
            use="discarded_q0",
        ),
        RecognitionArbitrated(
            "typed-spell-refusal",
            "program_rejected",
            "command_bias",
            "spell_malformed",
            2,
        ),
        CommandProgramResolved(
            "typed-spell-refusal",
            "candidate",
            "command_bias",
            "rejected",
            "spell_malformed",
            reserved_refusal_command_id="text.spell",
            reserved_refusal_detail_code="dangling_modifier",
            reserved_refusal_token_count=1,
            reserved_refusal_item_count=1,
            reserved_refusal_output_count=0,
        ),
        CommandRejected(
            "typed-spell-refusal",
            "spell cap",
            "spell_malformed",
        ),
        _outcome(
            "typed-spell-refusal",
            status="rejected",
            reason="spell_malformed",
        ),
    ).to_gui()

    spell = _line(model, "routing.spell_refusal")
    assert spell.sentence == 'Spell — "cap" was not followed by a character'
    assert _value(model, spell.line_id, "routing.spell.detail_code") == (
        "dangling_modifier"
    )
    assert _value(model, spell.line_id, "routing.spell.token_count") == "1"
    assert [evidence.code for evidence in spell.evidence] == [
        "routing.program_resolved",
        "routing.command_rejected",
    ]
    assert not _has_line(model, "routing.rejected")
    assert not _lines_with_prefix(model, "quality.q0.")
    assert "no command matched" not in render_gui(model)
    assert _line(model, "outcome.terminal").sentence == (
        "rejected before any effect — the Spell command was malformed"
    )


def test_closed_command_suppresses_routine_discarded_q0() -> None:
    model = _explanation(
        _quality(
            "closed-q0",
            purpose="whole_utterance",
            status="cancelled",
            use="discarded_q0",
        ),
        RecognitionArbitrated(
            "closed-q0",
            "selected",
            "command_bias",
            "selected",
            1,
            selected_shape="closed",
        ),
        _outcome("closed-q0"),
    ).to_gui()

    assert not _lines_with_prefix(model, "quality.q0.")


def test_cancelled_q0_does_not_claim_provider_completion() -> None:
    model = _explanation(
        _quality(
            "cancelled-q0",
            purpose="whole_utterance",
            status="cancelled",
            use="discarded_q0",
        ),
        _outcome("cancelled-q0"),
    ).to_gui()

    line = _lines_with_prefix(model, "quality.q0.")[0]
    assert line.sentence == "recognition was cancelled"


def test_cancelled_q0_explains_open_tail_quality_restart() -> None:
    model = _explanation(
        _quality(
            "open-tail-q0",
            purpose="whole_utterance",
            status="cancelled",
            use="discarded_because_payload",
        ),
        CommandProgramResolved(
            "open-tail-q0",
            "candidate",
            "general",
            "selected",
            "program_selected",
            program_id="program",
            program_form="open_tail_command_payload",
            payload_owner="open_tail_command",
            payload_boundary_status="validated",
        ),
        _outcome("open-tail-q0"),
    ).to_gui()

    line = _lines_with_prefix(model, "quality.q0.")[0]
    assert line.label == "High Accuracy"
    assert line.sentence == "Focused on the words after the command"


@pytest.mark.parametrize(
    ("side", "changes", "expected"),
    (
        (
            "left",
            {"left_text_reaches_document_start": True},
            'Captured from app (source unknown): [DOC-START]"left[SPACE]"',
        ),
        (
            "left",
            {
                "left_text_reaches_document_start": False,
                "left_text_truncated": True,
            },
            'Captured from app (source unknown): […]"left[SPACE]"',
        ),
        (
            "left",
            {"left_object_barrier_applied": True},
            'Captured from app (source unknown): [BARRIER]"left[SPACE]"',
        ),
        (
            "left",
            {
                "left_edge": "gapped",
                "left_text_reaches_document_start": False,
            },
            'Captured from app (source unknown): "left[SPACE]"[GAP]',
        ),
        (
            "right",
            {"right_text_reaches_document_end": True},
            'Captured from app (source unknown): ""[DOC-END]',
        ),
        (
            "right",
            {
                "right_text": "head",
                "right_text_reaches_document_end": False,
                "right_text_truncated": True,
            },
            'Captured from app (source unknown): "head"[…]',
        ),
        (
            "right",
            {"right_text": "head", "right_object_barrier_applied": True},
            'Captured from app (source unknown): "head"[BARRIER]',
        ),
        (
            "right",
            {
                "right_text": "head",
                "right_edge": "gapped",
                "right_text_reaches_document_end": False,
            },
            'Captured from app (source unknown): [GAP]"head"',
        ),
        (
            "left",
            {
                "left_context_source": "unavailable",
                "left_text": "",
                "left_text_length": 0,
            },
            "No usable context",
        ),
        (
            "left",
            {
                "left_context_source": "dictation_continuity",
                "left_text_reaches_document_start": False,
            },
            'Inferred from last dictation "left[SPACE]"',
        ),
        (
            "left",
            {
                "left_context_source": "app_rule",
                "left_text_reaches_document_start": False,
            },
            'Application rule "left[SPACE]"',
        ),
        (
            "left",
            {
                "left_edge": "unknown",
                "left_text_reaches_document_start": False,
            },
            'Captured from app (source unknown): "left[SPACE]"',
        ),
        (
            "right",
            {
                "right_text": "head",
                "right_edge": "contiguous",
                "right_text_reaches_document_end": False,
            },
            'Captured from app (source unknown): "head"',
        ),
    ),
)
def test_context_marker_grammar(
    side: str,
    changes: dict[str, object],
    expected: str,
) -> None:
    event = replace(_effective_context("markers"), **changes)
    model = _explanation(event, _outcome("markers")).to_gui()

    assert _line(model, f"context.{side}").sentence == expected


def test_context_marker_precedence_prefers_barrier_over_document_edge_and_truncation() -> None:
    model = _explanation(
        replace(
            _effective_context("precedence"),
            left_object_barrier_applied=True,
            left_text_reaches_document_start=True,
            left_text_truncated=True,
        ),
        _outcome("precedence"),
    ).to_gui()

    assert _line(model, "context.left").sentence == (
        'Captured from app (source unknown): [BARRIER]"left[SPACE]"'
    )


@pytest.mark.parametrize("password", (True, False, None))
def test_password_classification_is_display_only(password: bool | None) -> None:
    explanation = _explanation(
        _effective_context("password", is_password=password),
        PlanExecuted(
            "password",
            "dictation.insert",
            "success",
            "text",
            1.0,
            1.0,
            platform_ops_total=1,
            platform_ops_executed=1,
        ),
        _outcome("password", total_ops=1, executed_ops=1),
    )
    model = explanation.to_gui()

    assert explanation.terminal_status == "success"
    assert _line(model, "execution.plan.0").sentence.startswith(
        "dictation.insert — completed"
    )
    assert _value(model, "context.password", "context.is_password") == (
        "unknown" if password is None else str(password).lower()
    )


def test_closed_command_can_show_password_observation_without_fake_context_sides() -> None:
    model = _explanation(
        _captured_context(
            "closed-password",
            is_password=True,
        ),
        PlanExecuted(
            "closed-password",
            "nav.up",
            "success",
            "key(up)",
            1.0,
            1.0,
        ),
        _outcome("closed-password"),
    ).to_gui()

    assert _has_line(model, "context.password")
    assert not _has_line(model, "context.left")
    assert not _has_line(model, "context.right")


@pytest.mark.parametrize(
    ("outcome", "wording"),
    (
        (
            CapitalizationOutcome(
                "sentence_initial", "changed", "document_start"
            ),
            "capitalized the first letter of the sentence",
        ),
        (
            CapitalizationOutcome(
                "sentence_initial",
                "changed",
                "spoken_terminal_punctuation",
            ),
            "capitalized the first letter after spoken punctuation",
        ),
        (
            CapitalizationOutcome(
                "sentence_initial",
                "changed",
                "spoken_terminal_punctuation",
                count=3,
            ),
            "capitalized 3 sentence starts after spoken punctuation",
        ),
        (
            CapitalizationOutcome(
                "sentence_initial", "already_satisfied", "document_start"
            ),
            (
                "no capitalization change—the sentence already began "
                "with a capital letter"
            ),
        ),
        (
            CapitalizationOutcome(
                "sentence_initial", "skipped", "no_cased_character"
            ),
            "no capitalization change—there was no letter to capitalize",
        ),
        (
            CapitalizationOutcome(
                "sentence_initial", "skipped", "continuation"
            ),
            "no automatic capitalization—this continues the current sentence",
        ),
        (
            CapitalizationOutcome(
                "sentence_initial", "skipped", "context_unavailable"
            ),
            (
                "no automatic capitalization—the sentence position could not "
                "be determined because adjacent context was unavailable"
            ),
        ),
        (
            CapitalizationOutcome(
                "sentence_initial", "skipped", "context_gapped"
            ),
            (
                "no automatic capitalization—the sentence position could not "
                "be determined because captured context did not reach the "
                "insertion point"
            ),
        ),
        (
            CapitalizationOutcome(
                "sentence_initial", "skipped", "guideline_disabled"
            ),
            "automatic sentence capitalization is disabled",
        ),
        (
            CapitalizationOutcome(
                "sentence_initial",
                "skipped",
                "spoken_terminal_punctuation_disabled",
            ),
            (
                "did not capitalize after spoken punctuation because that "
                "guideline is disabled"
            ),
        ),
        (
            CapitalizationOutcome(
                "persistent_upper", "changed", "directive"
            ),
            "converted dictated text to uppercase",
        ),
        (
            CapitalizationOutcome(
                "persistent_upper", "already_satisfied", "directive"
            ),
            "persistent uppercase was active; text was already uppercase",
        ),
        (
            CapitalizationOutcome(
                "persistent_upper", "skipped", "no_cased_character"
            ),
            "persistent uppercase was active, but there was no letter to change",
        ),
        (
            CapitalizationOutcome(
                "persistent_lower", "changed", "directive"
            ),
            "converted dictated text to lowercase",
        ),
        (
            CapitalizationOutcome(
                "persistent_lower", "already_satisfied", "directive"
            ),
            "persistent lowercase was active; text was already lowercase",
        ),
        (
            CapitalizationOutcome(
                "persistent_lower", "skipped", "no_cased_character"
            ),
            "persistent lowercase was active, but there was no letter to change",
        ),
        (
            CapitalizationOutcome(
                "persistent_initial", "changed", "directive"
            ),
            "capitalized the first letter of each dictated word",
        ),
        (
            CapitalizationOutcome(
                "persistent_initial", "already_satisfied", "directive"
            ),
            "initial-capitals mode was active; the words were already capitalized",
        ),
        (
            CapitalizationOutcome(
                "persistent_initial", "skipped", "no_cased_character"
            ),
            "initial-capitals mode was active, but there was no letter to change",
        ),
        (
            CapitalizationOutcome(
                "next_token_upper", "changed", "directive"
            ),
            "converted the next dictated word to uppercase",
        ),
        (
            CapitalizationOutcome(
                "next_token_upper", "already_satisfied", "directive"
            ),
            "the next dictated word was already uppercase",
        ),
        (
            CapitalizationOutcome(
                "next_token_upper", "skipped", "no_cased_character"
            ),
            "could not apply next-word uppercase—there was no word with letters",
        ),
        (
            CapitalizationOutcome(
                "next_token_lower", "changed", "directive"
            ),
            "converted the next dictated word to lowercase",
        ),
        (
            CapitalizationOutcome(
                "next_token_lower", "already_satisfied", "directive"
            ),
            "the next dictated word was already lowercase",
        ),
        (
            CapitalizationOutcome(
                "next_token_lower", "skipped", "no_cased_character"
            ),
            "could not apply next-word lowercase—there was no word with letters",
        ),
        (
            CapitalizationOutcome(
                "next_token_capitalized", "changed", "directive"
            ),
            "capitalized the next dictated word",
        ),
        (
            CapitalizationOutcome(
                "next_token_capitalized", "already_satisfied", "directive"
            ),
            "the next dictated word was already capitalized",
        ),
        (
            CapitalizationOutcome(
                "next_token_capitalized", "skipped", "no_cased_character"
            ),
            "could not capitalize the next word—there was no word with letters",
        ),
        (
            CapitalizationOutcome(
                "positional_initial_lower", "changed", "continuation"
            ),
            (
                "changed the first letter to lowercase because this continues "
                "the current sentence"
            ),
        ),
        (
            CapitalizationOutcome(
                "positional_initial_lower", "changed", "context_unavailable"
            ),
            (
                "changed the first letter to lowercase because adjacent context "
                "was unavailable"
            ),
        ),
        (
            CapitalizationOutcome(
                "positional_initial_lower", "changed", "context_gapped"
            ),
            (
                "changed the first letter to lowercase because captured context "
                "did not reach the insertion point"
            ),
        ),
        (
            CapitalizationOutcome(
                "positional_initial_lower", "changed", "guideline_disabled"
            ),
            (
                "changed the first letter to lowercase because automatic sentence "
                "capitalization is disabled"
            ),
        ),
        (
            CapitalizationOutcome(
                "sentence_initial", "skipped", "persistent_override"
            ),
            (
                "automatic sentence capitalization was superseded by the active "
                "capitalization mode"
            ),
        ),
        (
            CapitalizationOutcome(
                "sentence_initial", "skipped", "not_applicable"
            ),
            "kept the recognized capitalization unchanged",
        ),
    ),
)
def test_formatting_line_explains_typed_capitalization_outcomes(
    outcome: CapitalizationOutcome,
    wording: str,
) -> None:
    event = _mixed_text_event(capitalization_outcomes=(outcome,))
    explanation = _explanation(
        _effective_context("formatting"),
        event,
        _outcome("formatting"),
    )
    model = explanation.to_gui()
    line = _line(model, "execution.formatting")
    expected = f"Smart insertion: {wording}"

    assert line.sentence == expected
    assert line.evidence[0].code == "formatting.mixed_text"
    assert _value(
        model,
        line.line_id,
        "formatting.sentence_initial_caps",
    ) == str(event.guideline_sentence_initial_caps).lower()
    assert _value(
        model,
        line.line_id,
        "formatting.initial_caps_mode",
    ) == event.directive_state_effective.caps
    assert _value(
        model,
        line.line_id,
        "formatting.capitalization_0_operation",
    ) == outcome.operation
    assert _value(
        model,
        line.line_id,
        "formatting.capitalization_0_disposition",
    ) == outcome.disposition
    assert _value(
        model,
        line.line_id,
        "formatting.capitalization_0_reason",
    ) == outcome.reason
    assert _value(
        model,
        line.line_id,
        "formatting.capitalization_0_count",
    ) == str(outcome.count)
    assert _value(
        model,
        line.line_id,
        "formatting.capitalization_0_origin_id",
    ) == (outcome.origin_id or "none")
    rendered = render_gui(model)
    assert f"Formatting: {expected}" in rendered
    assert "formatting.initial_caps_mode=" in rendered
    assert "formatting.capitalization_0_operation=" in rendered
    copied = explanation.render_concise()
    assert f"capitalization_0_operation={outcome.operation}" in copied
    assert f"capitalization_0_disposition={outcome.disposition}" in copied
    assert f"capitalization_0_reason={outcome.reason}" in copied


def test_exact_policy_still_explains_automatic_capitalization_bypass() -> None:
    event = _mixed_text_event(
        insertion_policy="exact",
        policy_rule="code-editor-default",
        capitalization_outcomes=(
            CapitalizationOutcome(
                "sentence_initial", "skipped", "exact_policy"
            ),
        ),
    )
    model = _explanation(event, _outcome("formatting")).to_gui()

    assert _line(model, "execution.formatting").sentence == (
        "Exact insertion: automatic sentence capitalization was bypassed "
        "(rule code-editor-default)"
    )


def test_exact_policy_keeps_explicit_capitalization_result_visible() -> None:
    event = _mixed_text_event(
        insertion_policy="exact",
        policy_rule="code-editor-default",
        capitalization_outcomes=(
            CapitalizationOutcome(
                "next_token_upper", "changed", "directive"
            ),
            CapitalizationOutcome(
                "sentence_initial", "skipped", "exact_policy"
            ),
        ),
    )
    model = _explanation(event, _outcome("formatting")).to_gui()

    assert _line(model, "execution.formatting").sentence == (
        "Exact insertion: converted the next dictated word to uppercase and "
        "automatic sentence capitalization was bypassed "
        "(rule code-editor-default)"
    )


def test_formatting_line_combines_multiple_typed_capitalization_outcomes() -> None:
    event = _mixed_text_event(
        capitalization_outcomes=(
            CapitalizationOutcome(
                "sentence_initial", "changed", "document_start"
            ),
            CapitalizationOutcome(
                "next_token_upper", "changed", "directive"
            ),
        ),
    )
    model = _explanation(event, _outcome("formatting")).to_gui()

    assert _line(model, "execution.formatting").sentence == (
        "Smart insertion: converted the next dictated word to uppercase, "
        "overriding automatic sentence capitalization"
    )


def test_skipped_next_word_case_does_not_hide_sentence_capitalization() -> None:
    event = _mixed_text_event(
        capitalization_outcomes=(
            CapitalizationOutcome(
                "sentence_initial", "changed", "document_start"
            ),
            CapitalizationOutcome(
                "next_token_upper", "skipped", "no_cased_character"
            ),
        ),
    )
    model = _explanation(event, _outcome("formatting")).to_gui()

    assert _line(model, "execution.formatting").sentence == (
        "Smart insertion: capitalized the first letter of the sentence and "
        "could not apply next-word uppercase—there was no word with letters"
    )


def test_formatting_line_names_persistent_sentence_capitalization_override() -> None:
    event = _mixed_text_event(
        capitalization_outcomes=(
            CapitalizationOutcome(
                "persistent_lower", "changed", "directive"
            ),
            CapitalizationOutcome(
                "sentence_initial", "skipped", "persistent_override"
            ),
        ),
    )
    model = _explanation(event, _outcome("formatting")).to_gui()

    assert _line(model, "execution.formatting").sentence == (
        "Smart insertion: converted dictated text to lowercase, overriding "
        "automatic sentence capitalization"
    )


def test_persistent_override_attaches_to_the_changed_outcome_for_its_origin() -> None:
    event = _mixed_text_event(
        capitalization_outcomes=(
            CapitalizationOutcome(
                "persistent_lower",
                "already_satisfied",
                "directive",
                origin_id="no_caps_on",
            ),
            CapitalizationOutcome(
                "persistent_lower",
                "changed",
                "directive",
                origin_id="no_caps_on",
            ),
            CapitalizationOutcome(
                "sentence_initial",
                "skipped",
                "persistent_override",
                origin_id="no_caps_on",
            ),
        ),
    )
    model = _explanation(event, _outcome("formatting")).to_gui()

    assert _line(model, "execution.formatting").sentence == (
        "Smart insertion: converted dictated text to lowercase, overriding "
        "automatic sentence capitalization"
    )


@pytest.mark.parametrize(
    ("event_factory", "wording"),
    (
        (
            lambda: _mixed_text_event(
                transforms=("capitalize_initial:en-us-baseline",),
            ),
            "sentence-start capitalization rule ran",
        ),
        (
            lambda: _mixed_text_event(
                caps="lower",
                caps_origin="no_caps_on",
                transforms=("lower:no_caps_on",),
            ),
            "persistent lowercase was active",
        ),
    ),
)
def test_legacy_formatting_events_use_conservative_capitalization_wording(
    event_factory: Callable[[], MixedTextConsumed],
    wording: str,
) -> None:
    event = event_factory()
    model = _explanation(event, _outcome("formatting")).to_gui()

    assert _line(model, "execution.formatting").sentence == (
        f"Smart insertion: {wording}"
    )


@pytest.mark.parametrize(
    ("boundary_details", "expected"),
    (
        (
            (
                ("left", "insert", " ", "spacing.smart_word_boundary"),
                ("right", "no_change", "", "spacing.no_boundary_required"),
            ),
            'Smart insertion: added leading "[SPACE]"',
        ),
        (
            (
                ("left", "no_change", "", "spacing.no_boundary_required"),
                ("right", "insert", " ", "spacing.smart_word_boundary"),
            ),
            'Smart insertion: added trailing "[SPACE]"',
        ),
        (
            (
                ("left", "insert", " ", "spacing.smart_word_boundary"),
                ("right", "insert", "\t", "spacing.smart_word_boundary"),
            ),
            (
                'Smart insertion: added leading "[SPACE]" and added trailing '
                '"[TAB]"'
            ),
        ),
        (
            (
                (
                    "left",
                    "suppressed_by_no_space",
                    " ",
                    "spacing.smart_word_boundary",
                ),
                ("right", "no_change", "", "spacing.no_boundary_required"),
            ),
            'Smart insertion: suppressed leading "[SPACE]"',
        ),
    ),
)
def test_formatting_line_describes_user_visible_boundary_changes(
    boundary_details: tuple[tuple[str, str, str, str | None], ...],
    expected: str,
) -> None:
    event = _mixed_text_event(boundary_details=boundary_details)
    model = _explanation(event, _outcome("formatting")).to_gui()
    line = _line(model, "execution.formatting")

    assert line.sentence == expected
    assert _value(
        model,
        line.line_id,
        "formatting.boundary_left_status",
    ) == boundary_details[0][1]
    assert f"Formatting: {expected}" in render_gui(model)


def test_formatting_line_combines_spacing_and_positional_lowercase() -> None:
    event = _mixed_text_event(
        transforms=("lowercase_positional_initial:smart-insertion",),
        capitalization_outcomes=(
            CapitalizationOutcome(
                "positional_initial_lower", "changed", "continuation"
            ),
        ),
        boundary_details=(
            ("left", "insert", " ", "spacing.smart_word_boundary"),
            ("right", "no_change", "", "spacing.no_boundary_required"),
        ),
    )
    model = _explanation(event, _outcome("formatting")).to_gui()
    line = _line(model, "execution.formatting")
    expected = (
        'Smart insertion: added leading "[SPACE]" and '
        "changed the first letter to lowercase because this continues "
        "the current sentence"
    )

    assert line.sentence == expected
    assert f"Formatting: {expected}" in render_gui(model)


def test_missing_context_formatting_explains_case_standardization() -> None:
    context = replace(
        _effective_context("formatting"),
        left_text="",
        left_text_length=0,
        left_edge="unknown",
        right_edge="unknown",
        left_context_source="unavailable",
        right_context_source="unavailable",
        left_text_reaches_document_start=False,
        right_text_reaches_document_end=False,
        resolution_mode="exact",
        resolution_reason="selection_unavailable",
    )
    event = replace(
        _mixed_text_event(
            transforms=("lowercase_positional_initial:smart-insertion",),
            capitalization_outcomes=(
                CapitalizationOutcome(
                    "positional_initial_lower",
                    "changed",
                    "context_unavailable",
                ),
            ),
        ),
        payload_source="quality",
    )
    model = _explanation(context, event, _outcome("formatting")).to_gui()

    assert _line(model, "context.left").sentence == "No usable context"
    assert _line(model, "context.right").sentence == "No usable context"
    expected = (
        "Smart insertion: changed the first letter to lowercase because "
        "adjacent context was unavailable"
    )
    sentence = _line(model, "execution.formatting").sentence
    assert sentence == expected
    assert "Whisper" not in sentence and "Vosk" not in sentence
    assert f"Formatting: {expected}" in render_gui(model)
    assert "continue existing text" not in render_gui(model)
    assert _value(model, "execution.formatting", "formatting.transforms") == (
        "lowercase_positional_initial:smart-insertion"
    )


@pytest.mark.parametrize(
    ("event_factory", "capitalization"),
    (
        (
            lambda: _mixed_text_event(
                transforms=("capitalize_initial:en-us-baseline",),
                capitalization_outcomes=(
                    CapitalizationOutcome(
                        "sentence_initial", "changed", "document_start"
                    ),
                ),
            ),
            "capitalized the first letter of the sentence",
        ),
        (
            lambda: _mixed_text_event(
                caps="lower",
                caps_origin="no_caps_on",
                transforms=("lower:no_caps_on",),
                capitalization_outcomes=(
                    CapitalizationOutcome(
                        "persistent_lower", "changed", "directive"
                    ),
                ),
            ),
            "converted dictated text to lowercase",
        ),
        (
            lambda: _mixed_text_event(
                next_case="lower",
                next_case_origin="no_caps_next",
                transforms=(
                    "capitalize_initial:en-us-baseline",
                    "capitalize_token:no_caps_next",
                ),
                capitalization_outcomes=(
                    CapitalizationOutcome(
                        "next_token_lower", "changed", "directive"
                    ),
                ),
            ),
            "converted the next dictated word to lowercase",
        ),
        (
            lambda: _mixed_text_event(
                sentence_initial_caps=False,
                capitalization_outcomes=(
                    CapitalizationOutcome(
                        "sentence_initial", "skipped", "guideline_disabled"
                    ),
                ),
            ),
            "automatic sentence capitalization is disabled",
        ),
    ),
)
def test_protected_whitespace_does_not_hide_capitalization_evidence(
    event_factory: Callable[[], MixedTextConsumed],
    capitalization: str,
) -> None:
    event = replace(
        event_factory(),
        space_adjustment_plan_details=(
            ("left", "protected", "adjacent_whitespace_protected", 0, 0, None, None),
        ),
    )
    model = _explanation(event, _outcome("formatting")).to_gui()
    expected = (
        "Smart insertion: kept leading spacing (protected whitespace) "
        f"and {capitalization}"
    )

    assert _line(model, "execution.formatting").sentence == expected
    assert f"Formatting: {expected}" in render_gui(model)


@pytest.mark.parametrize(
    ("event_factory", "expected"),
    (
        (
            lambda: replace(
                _mixed_text_event(),
                space_adjustment="applied",
                space_adjustment_planned_left=1,
                space_adjustment_removed_left=1,
                space_adjustment_reason="guarded_range_replacement_complete",
                space_adjustment_strategy="keyboard",
            ),
            'Smart insertion: removed leading "[SPACE]"',
        ),
        (
            lambda: replace(
                _mixed_text_event(
                    boundary_details=(
                        ("left", "no_change", "", None),
                        (
                            "right",
                            "insert",
                            " ",
                            "spacing.smart_word_boundary",
                        ),
                    ),
                ),
                space_adjustment="applied",
                space_adjustment_planned_left=2,
                space_adjustment_removed_left=2,
                space_adjustment_reason="guarded_range_replacement_complete",
                space_adjustment_strategy="keyboard",
            ),
            (
                'Smart insertion: removed leading "[SPACE][SPACE]" and '
                'added trailing "[SPACE]"'
            ),
        ),
        (
            lambda: replace(
                _mixed_text_event(),
                space_adjustment="applied",
                space_adjustment_planned_right=1,
                space_adjustment_removed_right=1,
                space_adjustment_reason="guarded_range_replacement_complete",
                space_adjustment_strategy="keyboard",
            ),
            'Smart insertion: removed trailing "[SPACE]"',
        ),
        (
            lambda: replace(
                _mixed_text_event(),
                space_adjustment_plan_details=(
                    (
                        "left",
                        "protected",
                        "run_exceeds_limit",
                        3,
                        0,
                        None,
                        "spoken_punctuation:period:join_left",
                    ),
                ),
            ),
            "Smart insertion: kept leading spacing (protected run)",
        ),
        (
            lambda: replace(
                _mixed_text_event(),
                space_adjustment_plan_details=(
                    (
                        "left",
                        "protected",
                        "adjacent_whitespace_protected",
                        0,
                        0,
                        None,
                        None,
                    ),
                ),
            ),
            "Smart insertion: kept leading spacing (protected whitespace)",
        ),
        (
            lambda: replace(
                _mixed_text_event(),
                space_adjustment_plan_details=(
                    (
                        "left",
                        "protected",
                        "list_marker_spacing_protected",
                        1,
                        0,
                        None,
                        None,
                    ),
                ),
            ),
            "Smart insertion: kept leading spacing (list marker separator)",
        ),
        (
            lambda: replace(
                _mixed_text_event(),
                space_adjustment="fallback",
                space_adjustment_planned_left=1,
                space_adjustment_removed_left=0,
                space_adjustment_reason="space_adjustment_left_guard_changed",
                space_adjustment_strategy="add_only",
            ),
            (
                "Smart insertion: kept existing spacing "
                "(range adjustment unavailable)"
            ),
        ),
        (
            lambda: replace(
                _mixed_text_event(),
                space_adjustment="indeterminate",
                space_adjustment_planned_left=1,
                space_adjustment_removed_left=None,
                space_adjustment_removed_right=None,
                space_adjustment_reason="range_adjustment_postcheck_failed",
                space_adjustment_strategy="keyboard",
            ),
            (
                "Smart insertion: spacing adjustment outcome uncertain "
                "(range adjustment may have started)"
            ),
        ),
    ),
)
def test_formatting_line_reports_final_adjacent_space_outcome(
    event_factory: Callable[[], MixedTextConsumed],
    expected: str,
) -> None:
    event = event_factory()
    model = _explanation(event, _outcome("formatting")).to_gui()
    line = _line(model, "execution.formatting")

    assert line.sentence == expected
    assert f"Formatting: {expected}" in render_gui(model)


def test_formatting_line_projects_structured_space_counts_and_provenance() -> None:
    event = replace(
        _mixed_text_event(),
        space_adjustment="applied",
        space_adjustment_planned_left=2,
        space_adjustment_removed_left=2,
        space_adjustment_reason="guarded_range_replacement_complete",
        space_adjustment_strategy="keyboard",
        space_adjustment_plan_details=(
            (
                "left",
                "planned",
                "punctuation_join",
                2,
                2,
                0,
                "spoken_punctuation:period:join_left",
            ),
        ),
    )
    model = _explanation(event, _outcome("formatting")).to_gui()
    line_id = "execution.formatting"

    assert _value(model, line_id, "formatting.space_adjustment") == "applied"
    assert _value(
        model,
        line_id,
        "formatting.space_adjustment_removed_left",
    ) == "2"
    assert _value(
        model,
        line_id,
        "formatting.space_plan_left_provenance",
    ) == "spoken_punctuation:period:join_left"
    raw = _format_event(event)
    assert "space_adjustment=applied" in raw
    assert "space_planned_left=2" in raw
    assert "space_removed_left=2" in raw
    assert "space_reason=guarded_range_replacement_complete" in raw
    assert "space_strategy=keyboard" in raw
    assert "spoken_punctuation:period:join_left" in raw


def test_punctuation_line_follows_high_accuracy_with_exact_replacements() -> None:
    event = _mixed_text_event(
        transforms=(
            "spoken_punctuation:spoken_punctuation:comma",
            "spoken_punctuation:spoken_punctuation:new_line",
        ),
        punctuation_replacements=(
            ("spoken_punctuation:comma", "comma", ","),
            ("spoken_punctuation:new_line", "new line", "\n"),
        ),
    )
    model = _explanation(
        _quality(
            "formatting",
            purpose="whole_utterance",
            use="fast_plain_payload",
        ),
        event,
        _outcome("formatting"),
    ).to_gui()
    recognition = next(
        section for section in model.sections if section.section_id == "recognition"
    )
    line_ids = tuple(line.line_id for line in recognition.lines)
    punctuation = _line(model, "recognition.punctuation")

    assert line_ids.index("recognition.punctuation") > next(
        index
        for index, line_id in enumerate(line_ids)
        if line_id.startswith("quality.q0.")
    )
    assert punctuation.label == "Punctuation"
    assert punctuation.sentence == (
        'converted "comma" to "," and "new line" to "[NEWLINE]"'
    )
    assert _value(
        model,
        punctuation.line_id,
        "punctuation.1.rendered",
    ) == "\n"
    assert 'Punctuation: converted "comma" to ","' in render_gui(model)


def test_final_observation_hints_win_only_for_an_observation_target() -> None:
    endpoint_hint = ContextHint(
        DOCS_SCREEN_READER_OFF_HINT_ID,
        "warning",
        "docs",
        "chrome",
    )
    observation_hint = ContextHint(
        GRIDCELL_KEYBOARD_EDITABLE_HINT_ID,
        "info",
        "sheets",
        "chrome",
    )
    events: tuple[RuntimeEvent, ...] = (
        _captured_context("hint-source", hints=(endpoint_hint,)),
        ExecutionObservationCaptured(
            "hint-source",
            "program",
            "endpoint",
            "captured",
            (),
            frozenset(),
            0,
            hints=(observation_hint,),
        ),
    )

    final_model = _explanation(
        *events,
        _effective_context("hint-source", source="execution_observation"),
        _outcome("hint-source"),
    ).to_gui()
    endpoint_model = _explanation(
        *events,
        _effective_context("hint-source", source="endpoint"),
        _outcome("hint-source"),
    ).to_gui()

    assert _hint_ids(final_model) == {
        GRIDCELL_KEYBOARD_EDITABLE_HINT_ID
    }
    assert _hint_ids(endpoint_model) == {DOCS_SCREEN_READER_OFF_HINT_ID}


def test_every_shipped_docs_and_sheets_hint_has_distinct_wording() -> None:
    shipped = {
        DOCS_A11Y_OK_HINT_ID,
        DOCS_A11Y_UNVERIFIED_EMPTY_HINT_ID,
        DOCS_DEGRADED_HINT_ID,
        DOCS_SCREEN_READER_OFF_HINT_ID,
        GRIDCELL_FRESH_ENTRY_HINT_ID,
        GRIDCELL_KEYBOARD_EDITABLE_HINT_ID,
    }
    hints = tuple(
        ContextHint(
            hint_id,
            "warning" if "off" in hint_id else "info",
            "rule",
            "chrome",
        )
        for hint_id in sorted(shipped)
    )
    model = _explanation(
        _captured_context("hints", hints=hints),
        _outcome("hints"),
    ).to_gui()

    assert shipped == set(HINT_WORDING)
    assert _hint_ids(model) == shipped
    assert {
        line.sentence
        for line in _lines_with_prefix(model, "context.hint.")
    } == {HINT_WORDING[hint_id] for hint_id in shipped}


def test_multi_step_failure_is_a_numbered_checklist_with_unstarted_aggregation() -> None:
    first = CommandProgramStepOutcome(
        "steps",
        "program",
        0,
        "select.word",
        0,
        1,
        "low",
        "success",
        PlanOutcome(
            "first",
            "select.word",
            "success",
            1,
            1,
            effect_evidence=EffectEvidence.VERIFIED,
        ),
    )
    second = CommandProgramStepOutcome(
        "steps",
        "program",
        1,
        "format.bold",
        1,
        2,
        "low",
        "target_disappeared",
        PlanOutcome(
            "second",
            "format.bold",
            "target_disappeared",
            1,
            1,
            details="target_disappeared",
            effect_evidence=EffectEvidence.INPUT_DELIVERED,
        ),
        "target_disappeared",
    )
    third = CommandProgramStepOutcome(
        "steps",
        "program",
        2,
        "nav.right",
        2,
        3,
        "low",
        "not_started_after_failure",
        details="not started",
    )
    program = CommandProgramOutcome(
        "steps",
        "program",
        "partial_failure",
        (first, second, third),
        1,
        1,
        1,
        3,
        2,
        failure_reason="target_disappeared",
        endpoint_to_terminal_ms=15.0,
    )
    model = _explanation(
        first,
        second,
        third,
        program,
        _outcome(
            "steps",
            status="partial_failure",
            reason="target_disappeared",
            total_ops=3,
            executed_ops=2,
        ),
    ).to_gui()

    assert _line(model, "execution.step.0").label == "Step 1"
    assert "verified" in _line(model, "execution.step.0").sentence
    assert _line(model, "execution.step.1").label == "Step 2"
    assert "target window disappeared" in _line(
        model,
        "execution.step.1",
    ).sentence
    assert "input sent (unconfirmed)" in _line(
        model,
        "execution.step.1",
    ).sentence
    assert _line(model, "execution.unstarted_steps").sentence == (
        "1 later steps not run"
    )
    outcome = _line(model, "outcome.terminal")
    assert "partial failure — step 2" in outcome.sentence
    assert "may already have changed the target" in outcome.sentence
    assert model.terminal_tone == "warning"


@pytest.mark.parametrize("status", get_args(ExecutionStatus))
def test_every_execution_status_renders_registered_wording(status: str) -> None:
    model = _explanation(
        PlanExecuted(
            "execution-status",
            "command.example",
            status,  # type: ignore[arg-type]
            "operation",
            1.0,
            2.0,
            details=status,
            platform_ops_total=1,
            platform_ops_executed=1 if status == "success" else 0,
        ),
        _outcome("execution-status"),
    ).to_gui()

    assert EXECUTION_STATUS_WORDING[status] in _line(
        model,
        "execution.plan.0",
    ).sentence


@pytest.mark.parametrize("effect_evidence", tuple(EffectEvidence))
def test_every_effect_evidence_value_has_its_intended_execution_phrase(
    effect_evidence: EffectEvidence,
) -> None:
    model = _explanation(
        PlanExecuted(
            "effect-evidence",
            "command.example",
            "success",
            "operation",
            1.0,
            2.0,
            platform_ops_total=1,
            platform_ops_executed=1,
            effect_evidence=effect_evidence,
        ),
        _outcome("effect-evidence"),
    ).to_gui()
    sentence = _line(model, "execution.plan.0").sentence
    wording = EFFECT_EVIDENCE_WORDING[effect_evidence.value]

    if wording:
        assert wording in sentence
    else:
        assert "not applicable" not in sentence


def test_closed_reason_registries_are_exhaustive_and_keep_legacy_password_cases() -> None:
    spell_reasons = set(get_args(CharacterSequenceFailureCode)) | {
        "plan_unavailable"
    }
    assert spell_reasons == set(get_args(ReservedSpellDetailCode))
    assert spell_reasons == set(SPELL_DETAIL_WORDING)
    assert SPELL_DETAIL_WORDING["dangling_modifier"] == (
        'Spell — "cap" was not followed by a character'
    )
    assert PROGRAM_REFUSAL_REASONS <= set(ROUTING_REASON_WORDING)
    assert set(get_args(ExecutionStatus)) | {"not_started_after_failure"} == set(
        EXECUTION_STATUS_WORDING
    )
    assert set(get_args(LastDictationDisposition)) == set(RECORD_WORDING)
    assert set(LAST_DICTATION_REASON_CLASSIFICATIONS) == set(
        DICTATION_REASON_WORDING
    )
    assert "target_is_password" in DICTATION_REASON_WORDING
    assert "suppressed_password" in RECORD_WORDING
    assert set(EFFECT_EVIDENCE_WORDING) == {
        evidence.value for evidence in EffectEvidence
    }


def test_unknown_code_and_unknown_reason_remain_visible_with_integrity_evidence() -> None:
    base = _explanation(_outcome("unknown"))
    unknown = ExplanationEntry(
        sequence=1,
        layer="routing",
        level="decision",
        code="routing.future_decision",
        outcome="refused",
        reason="future_reason",
        fields=(("future_field", "future_value"),),
        group=None,
        source_event="SyntheticFutureEvent",
    )
    unknown_diagnostic = replace(
        unknown,
        sequence=2,
        level="diagnostic",
        code="recognition.quality.future_lane",
    )
    explanation = replace(
        base,
        entries=(*base.entries, unknown, unknown_diagnostic),
        revision=2,
    )
    model = explanation.to_gui()

    line = _line(model, "integrity.raw.1")
    assert "routing.future_decision" in line.sentence
    assert line.evidence[0].reason == "future_reason"
    assert _value(model, line.line_id, "raw.1.future_field") == "future_value"
    assert any("routing.future_decision" in item for item in model.integrity_messages)
    assert "routing.future_decision" in render_gui(model)
    assert "recognition.quality.future_lane" in _line(
        model,
        "integrity.raw.2",
    ).sentence


def test_missing_typed_formatter_field_degrades_to_raw_integrity_instead_of_crashing() -> None:
    model = _explanation(
        RecognitionArbitrated(
            "missing-shape",
            "selected",
            "general",
            "raw_selected_reason",
            1,
            selected_shape=None,
        ),
        _outcome("missing-shape"),
    ).to_gui()

    assert "raw_selected_reason" in _line(
        model,
        "arbitration.headline",
    ).sentence
    assert any("typed command shape" in item for item in model.integrity_messages)
    assert any(
        "typed command shape" in line.sentence
        for line in _lines_with_prefix(model, "integrity.")
    )


def test_raising_gui_builder_and_renderer_are_isolated_from_collector_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    collector = ExplanationCollector(retention_count=2)
    collector.start()
    assert collector.submit(
        PlanExecuted(
            "presentation-isolation",
            "command.example",
            "success",
            "operation",
            1.0,
            2.0,
            platform_ops_total=1,
            platform_ops_executed=1,
            effect_evidence=EffectEvidence.VERIFIED,
        )
    )
    assert collector.submit(
        _outcome(
            "presentation-isolation",
            total_ops=1,
            executed_ops=1,
        )
    )
    before = collector.wait_for_finalized("presentation-isolation", timeout=1)
    assert before is not None

    def fail(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise RuntimeError("synthetic presentation failure")

    with monkeypatch.context() as scoped:
        scoped.setattr(explanation_gui_module, "build_gui_explanation", fail)
        with pytest.raises(RuntimeError, match="synthetic presentation failure"):
            before.to_gui()
    with monkeypatch.context() as scoped:
        scoped.setattr(explanation_gui_module, "render_gui", fail)
        with pytest.raises(RuntimeError, match="synthetic presentation failure"):
            before.render_gui()

    assert collector.get("presentation-isolation") == before
    assert collector.submit(
        QualityRecognitionSuppressed(
            "presentation-isolation",
            "session",
            "provider",
            "model",
            "whole_utterance",
            "success",
            2.0,
            1.0,
            8.0,
        )
    )
    after = collector.wait_for_revision(
        "presentation-isolation",
        before.revision,
        timeout=1,
    )
    assert after is not None
    assert after.terminal_status == before.terminal_status == "success"
    assert after.terminal_total_ops == before.terminal_total_ops == 1
    assert after.terminal_snapshot_id == before.terminal_snapshot_id == "ctx"
    assert collector.shutdown(timeout=1)


def test_late_revision_wait_and_delta_preserve_terminal_authority_and_stable_ids() -> None:
    collector = ExplanationCollector(retention_count=2)
    collector.start()
    assert collector.submit(_outcome("late"))
    before = collector.wait_for_finalized("late", timeout=1)
    assert before is not None
    before_model = before.to_gui()
    waiter_started = threading.Event()
    waited: list[UtteranceExplanation | None] = []

    def wait() -> None:
        waiter_started.set()
        waited.append(
            collector.wait_for_revision(
                "late",
                before.revision,
                timeout=1,
            )
        )

    thread = threading.Thread(target=wait)
    thread.start()
    assert waiter_started.wait(timeout=1)
    assert collector.submit(
        QualityRecognitionSuppressed(
            "late",
            "session",
            "provider",
            "model",
            "whole_utterance",
            "success",
            2.0,
            1.0,
            8.0,
            provider_text_trace=_trace(),
        )
    )
    thread.join(timeout=1)

    assert not thread.is_alive()
    assert waited and waited[0] is not None
    after = waited[0]
    assert after is not None
    assert after.revision > before.revision
    assert after.diagnostic_only_revision
    assert after.terminal_status == before.terminal_status == "success"
    assert after.terminal_snapshot_id == before.terminal_snapshot_id == "ctx"
    after_model = after.to_gui()
    before_ids = {
        line.line_id for section in before_model.sections for line in section.lines
    }
    after_ids = {
        line.line_id for section in after_model.sections for line in section.lines
    }
    assert before_ids <= after_ids
    delta = render_gui_delta(before_model, after_model)
    assert "late: – High Accuracy" in delta
    assert "was not used" in delta
    assert "Outcome: success" not in delta
    assert collector.shutdown(timeout=1)


def test_revision_wait_terminates_for_timeout_eviction_and_drained_shutdown() -> None:
    collector = ExplanationCollector(retention_count=1)
    collector.start()
    assert collector.wait_for_revision("missing", 0, timeout=0) is None
    assert collector.submit(_outcome("old"))
    assert collector.wait_for_finalized("old", timeout=1) is not None
    assert collector.submit(_outcome("new"))
    assert collector.wait_for_finalized("new", timeout=1) is not None
    assert collector.wait_for_revision("old", 1, timeout=1) is None
    assert collector.shutdown(timeout=1)
    assert collector.wait_for_revision("never", 0, timeout=1) is None


def _context_status_event(
    utterance_id: str,
    source: Literal["endpoint", "execution_observation"],
    **status_changes: object,
) -> ContextStatusChanged:
    values: dict[str, object] = {
        "target": "ok",
        "target_reason": "reliable",
        "text": "document",
        "text_reason": "document_complete",
        "continuity": "none",
        "continuity_reason": "no_chain",
        "environment_generation": 3,
        "is_password": None,
        "captured_left_context": True,
        **status_changes,
    }
    return ContextStatusChanged(
        utterance_id,
        source,
        ContextStatus(**values),  # type: ignore[arg-type]
        snapshot_id="ctx",
        app_name="notepad",
        window_title="Untitled - Notepad",
        focus_role="document",
    )


def test_context_status_line_shows_latest_status_with_what_works_sentences() -> None:
    explanation = _explanation(
        _context_status_event("status", "endpoint"),
        _context_status_event(
            "status",
            "execution_observation",
            text="near_caret",
            text_reason="surrounding_contiguous",
        ),
        _outcome("status"),
    )
    model = explanation.to_gui()

    line = _line(model, "context.status")
    context = next(section for section in model.sections if section.section_id == "context")
    assert line in context.lines
    assert (line.label, line.tone) == ("Context status", "info")
    # A post-effect observation supersedes the endpoint classification.
    assert line.sentence == (
        "Insertion mode: Smart, left boundary from captured text; "
        "Selection: Near the caret"
    )
    # The axis codes stay available as display values for the detail view.
    assert _value(model, "context.status", "context.status.summary") == (
        "target=ok/reliable text=near_caret/surrounding_contiguous "
        "continuity=none/no_chain"
    )
    assert _value(model, "context.status", "context.status.source") == (
        "execution_observation"
    )
    assert _value(model, "context.status", "context.status.window_title") == (
        "Untitled - Notepad"
    )
    # Detail-level evidence leaves the concise Copy text unchanged.
    assert "context.status" not in explanation.render_concise()
    assert "context.status outcome=info" in explanation.render_detailed()


def test_context_status_card_line_uses_blue_context_accent_first() -> None:
    explanation = _explanation(
        _effective_context("status-card"),
        _context_status_event("status-card", "endpoint"),
        _outcome("status-card"),
    )
    card = curate_log_card(
        build_gui_log_record(explanation, session_generation=1, ordinal=1)
    )

    context = next(section for section in card.sections if section.section_id == "context")
    status_line = context.lines[0]
    accent = "Insertion mode: Smart, left boundary from captured text"
    assert status_line.line_id == "context.status"
    assert (status_line.accent_text, status_line.accent_tone) == (accent, "info")
    assert status_line.sentence == f"{accent}; Selection: Anywhere in the document"
    # The axis codes are detail values only, never part of the sentence.
    assert "target=" not in status_line.sentence


def _literal_values(annotation: object) -> set[str]:
    if get_origin(annotation) is Literal:
        return {value for value in get_args(annotation) if isinstance(value, str)}
    values: set[str] = set()
    for argument in get_args(annotation):
        values.update(_literal_values(argument))
    return values


def _trace() -> RecognitionTextTrace:
    return RecognitionTextTrace(
        "  monday  ",
        "monday",
        "Monday",
        (RecognitionCasingRepair(0, "monday", "Monday"),),
    )


def _quality(
    utterance_id: str,
    *,
    purpose: str,
    status: str = "success",
    use: str,
    fallback: str | None = None,
) -> QualityRecognitionResolved:
    text = "Monday" if status == "success" else "general fallback"
    return QualityRecognitionResolved(
        utterance_id=utterance_id,
        quality_session_id=f"session-{purpose}",
        provider_id="provider",
        model_id="model",
        purpose=purpose,  # type: ignore[arg-type]
        status=status,  # type: ignore[arg-type]
        use=use,  # type: ignore[arg-type]
        text=text,
        canonical_start_sample=0,
        canonical_end_sample=10,
        started_monotonic=1.0,
        completed_monotonic=2.0,
        decode_duration_ms=1.0,
        fallback_reason=fallback,  # type: ignore[arg-type]
        provider_text_trace=(
            _trace() if status == "success" and text == "Monday" else None
        ),
    )


def _captured_context(
    utterance_id: str,
    *,
    hints: tuple[ContextHint, ...] = (),
    is_password: bool | None = None,
) -> ContextCaptured:
    return ContextCaptured(
        utterance_id=utterance_id,
        source="fresh",
        snapshot_id="endpoint",
        requested_groups=frozenset(),
        obtained_groups=frozenset(),
        capture_duration_ms=1.0,
        barrier_wait_ms=0.0,
        environment_generation=1,
        voice_muffin_state_epoch=1,
        consistency=ContextConsistency(),
        hints=hints,
        is_password=is_password,
    )


def _effective_context(
    utterance_id: str,
    *,
    source: str = "endpoint",
    is_password: bool | None = None,
) -> EffectiveInsertionContextResolved:
    return EffectiveInsertionContextResolved(
        utterance_id=utterance_id,
        program_id="program",
        final_target_evidence_id="target",
        source=source,  # type: ignore[arg-type]
        left_text="left ",
        right_text="",
        left_edge="contiguous",
        right_edge="document_edge",
        left_object_barrier_applied=False,
        right_object_barrier_applied=False,
        replacing_selection=False,
        left_context_source="captured",
        right_context_source="captured",
        left_text_reaches_document_start=True,
        right_text_reaches_document_end=True,
        left_text_truncated=False,
        right_text_truncated=False,
        is_password=is_password,
        editable=True,
        target_reliability="reliable",
    )


def _mixed_text_event(
    *,
    insertion_policy: Literal["smart", "exact"] = "smart",
    policy_rule: str | None = None,
    caps: Literal["normal", "initial", "upper", "lower"] = "normal",
    caps_origin: str = (
        "voice_muffin.default.persistent_capitalization.normal"
    ),
    next_case: Literal["capitalized", "upper", "lower"] | None = None,
    next_case_origin: str | None = None,
    transforms: tuple[str, ...] = (),
    capitalization_outcomes: tuple[CapitalizationOutcome, ...] = (),
    sentence_initial_caps: bool = True,
    boundary_details: tuple[tuple[str, str, str, str | None], ...] = (),
    punctuation_replacements: tuple[tuple[str, str, str], ...] = (),
) -> MixedTextConsumed:
    origins = [
        DirectiveStateOriginEvidence(
            "persistent_capitalization",
            "built_in_default" if caps == "normal" else "applied_directive",
            caps_origin,
        )
    ]
    if next_case is not None:
        assert next_case_origin is not None
        origins.append(
            DirectiveStateOriginEvidence(
                "next_token_capitalization",
                "applied_directive",
                next_case_origin,
            )
        )
    return MixedTextConsumed(
        utterance_id="formatting",
        program_id="program",
        consumer_id="live_mixed_text",
        status="success",
        directive_ids=(),
        payload_present=True,
        payload_source="general_fallback",
        execution_observation_present=False,
        consumed=True,
        committed=True,
        directive_state_effective=DirectiveStateEvidence(
            schema_version=1,
            caps=caps,
            next_token_case=next_case,
            word_join="preserve",
            suppress_next_boundary=False,
            next_number_style=None,
            literal_next=False,
            active_origins=tuple(origins),
        ),
        insertion_policy=insertion_policy,
        insertion_policy_source=(
            "endpoint" if policy_rule is not None else "configured_default"
        ),
        insertion_policy_rule_id=policy_rule,
        guideline_applied_overlays=("en-us-baseline",),
        guideline_sentence_initial_caps=sentence_initial_caps,
        guideline_after_terminal_punctuation=True,
        render_status="prepared",
        text_transform_ids=transforms,
        capitalization_outcomes=capitalization_outcomes,
        boundary_decision_details=boundary_details,  # type: ignore[arg-type]
        punctuation_replacements=punctuation_replacements,
    )


def test_modifier_refusal_outcome_explains_the_stale_held_key() -> None:
    model = _explanation(
        _outcome(
            "held-modifier",
            status="rejected",
            reason="mixed_text_modifiers_not_neutral",
        ),
    ).to_gui()

    sentence = _line(model, "outcome.terminal").sentence
    assert sentence.startswith("rejected before any effect — ")
    assert "earlier voice command" in sentence
    assert "restarts the session automatically" in sentence


def _outcome(
    utterance_id: str,
    *,
    status: str = "success",
    reason: str | None = None,
    total_ops: int = 0,
    executed_ops: int = 0,
) -> UtteranceOutcome:
    return UtteranceOutcome(
        utterance_id=utterance_id,
        text="spoken text",
        status=status,  # type: ignore[arg-type]
        snapshot_id="ctx",
        total_ops=total_ops,
        executed_ops=executed_ops,
        terminal_stage="complete",
        primary_failure_reason=reason,
    )


def _explanation(
    *events: RuntimeEvent,
    revision: int | None = None,
) -> UtteranceExplanation:
    assert events
    entries: list[ExplanationEntry] = []
    terminal: UtteranceOutcome | None = None
    for event in events:
        entries.extend(
            project_runtime_event(
                event,
                sequence_start=len(entries),
            )
        )
        if isinstance(event, UtteranceOutcome):
            terminal = event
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
        gap_layers=(),
        truncated=False,
        projection_errors=0,
        terminal_text=None if terminal is None else terminal.text,
        terminal_snapshot_id=None if terminal is None else terminal.snapshot_id,
        terminal_total_ops=0 if terminal is None else terminal.total_ops,
        event_count=len(events),
        revision=len(events) if revision is None else revision,
    )


def _line(model: object, line_id: str) -> GuiLine:
    assert hasattr(model, "sections")
    return next(
        line
        for section in model.sections  # type: ignore[attr-defined]
        for line in section.lines
        if line.line_id == line_id
    )


def _line_prefix(model: object, prefix: str) -> GuiLine:
    return _lines_with_prefix(model, prefix)[0]


def _lines_with_prefix(model: object, prefix: str) -> tuple[GuiLine, ...]:
    assert hasattr(model, "sections")
    return tuple(
        line
        for section in model.sections  # type: ignore[attr-defined]
        for line in section.lines
        if line.line_id.startswith(prefix)
    )


def _has_line(model: object, line_id: str) -> bool:
    return any(
        line.line_id == line_id
        for section in model.sections  # type: ignore[attr-defined]
        for line in section.lines
    )


def _value(model: object, line_id: str, key: str) -> str:
    return next(value.text for value in _line(model, line_id).values if value.key == key)


def _hint_ids(model: object) -> set[str]:
    return {
        next(value.text for value in line.values if value.key == "context.hint.id")
        for line in _lines_with_prefix(model, "context.hint.")
    }


def test_a_warning_shows_its_applications_note_on_its_own_line() -> None:
    warning = ContextHint(
        DOCS_DEGRADED_HINT_ID, "warning", "docs", "chrome",
        application_id="google_docs", application_label="Google Docs",
        application_note="Turn on braille support.",
    )
    info = ContextHint(
        GRIDCELL_FRESH_ENTRY_HINT_ID, "info", "grid", "chrome",
        application_id="google_sheets", application_label="Google Sheets",
    )
    model = _explanation(
        _captured_context("noted", hints=(warning, info)),
        _outcome("noted"),
    ).to_gui()

    (note,) = _lines_with_prefix(model, "context.hint_note.")
    assert (note.label, note.sentence) == ("Note", "Turn on braille support.")
    assert [(value.key, value.text) for value in note.values] == [
        ("context.hint.application", "google_docs")
    ]
    # The note line is not a hint line: hint ids stay exactly the hints.
    assert _hint_ids(model) == {DOCS_DEGRADED_HINT_ID, GRIDCELL_FRESH_ENTRY_HINT_ID}
    sentences = {line.sentence for line in _lines_with_prefix(model, "context.hint.")}
    # A shared hint names its application; one already naming it is left alone.
    assert f"Google Sheets: {HINT_WORDING[GRIDCELL_FRESH_ENTRY_HINT_ID]}" in sentences
    assert HINT_WORDING[DOCS_DEGRADED_HINT_ID] in sentences


def test_exact_typing_from_an_application_names_the_application() -> None:
    event = replace(
        _mixed_text_event(
            insertion_policy="exact",
            capitalization_outcomes=(
                CapitalizationOutcome("sentence_initial", "skipped", "exact_policy"),
            ),
        ),
        insertion_policy_source="application",
        insertion_policy_application_id="visual_studio",
        insertion_policy_application_label="Visual Studio",
    )
    model = _explanation(event, _outcome("formatting")).to_gui()

    line = _line(model, "execution.formatting")
    assert line.sentence == (
        "Exact insertion: automatic sentence capitalization was bypassed "
        "(Visual Studio types exactly)"
    )
    assert _value(
        model, "execution.formatting", "formatting.insertion_policy_application_id"
    ) == "visual_studio"
