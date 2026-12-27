# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from voice_muffin.gui.logs import (
    GuiLogRecord,
    LogCopyController,
    build_gui_log_record,
    curate_log_card,
    logs_window_size,
)
from voice_muffin.gui.presenter import (
    ExplanationUpdatedMsg,
    Presenter,
    SessionStoppedMsg,
)
from voice_muffin.runtime.explanation import UtteranceExplanation
from voice_muffin.runtime.explanation_gui import (
    GuiDisplayValue,
    GuiEvidenceRef,
    GuiExplanation,
    GuiLine,
    GuiSection,
)


def test_presenter_navigation_is_independent_of_engine_state() -> None:
    presenter = Presenter()

    assert presenter.navigate_intent("debug")
    assert presenter.state.active_page == "debug"
    assert presenter.state.phase == "idle"
    assert presenter.navigate_intent("home")
    assert presenter.state.active_page == "home"


def test_presenter_bounds_cards_by_ordinal_not_message_arrival() -> None:
    presenter = Presenter()
    records = [_record(index) for index in range(1, 12)]

    for index in (2, 0, 10, 5, 3, 9, 1, 8, 4, 7, 6):
        presenter.apply(ExplanationUpdatedMsg(records[index]))

    assert [record.ordinal for record in presenter.state.log_records] == list(range(11, 1, -1))


def test_presenter_replaces_only_newer_revision_without_reordering() -> None:
    presenter = Presenter()
    first = _record(1)
    second = _record(2)
    presenter.apply(ExplanationUpdatedMsg(first))
    presenter.apply(ExplanationUpdatedMsg(second))

    newer = _record(1, revision=3, text="revised")
    presenter.apply(ExplanationUpdatedMsg(newer))
    presenter.apply(ExplanationUpdatedMsg(_record(1, revision=2, text="stale")))

    assert [record.ordinal for record in presenter.state.log_records] == [2, 1]
    assert presenter.state.log_records[1].revision == 3
    assert presenter.state.log_records[1].terminal_transcript == "revised"


def test_late_update_cannot_resurrect_evicted_card() -> None:
    presenter = Presenter()
    for ordinal in range(1, 12):
        presenter.apply(ExplanationUpdatedMsg(_record(ordinal)))

    presenter.apply(ExplanationUpdatedMsg(_record(1, revision=9, text="too late")))

    assert [record.ordinal for record in presenter.state.log_records] == list(range(11, 1, -1))


def test_stop_start_messages_do_not_clear_cross_session_history() -> None:
    presenter = Presenter()
    presenter.apply(ExplanationUpdatedMsg(_record(1, generation=1)))
    presenter.apply(SessionStoppedMsg("Session stopped."))
    presenter.apply(ExplanationUpdatedMsg(_record(2, generation=2)))

    assert [record.session_generation for record in presenter.state.log_records] == [2, 1]


def test_no_text_and_whitespace_are_not_admitted_but_unavailable_text_is() -> None:
    presenter = Presenter()
    presenter.apply(ExplanationUpdatedMsg(_record(1, text="", text_length=0)))
    presenter.apply(ExplanationUpdatedMsg(_record(2, text="   ", text_length=3)))
    presenter.apply(ExplanationUpdatedMsg(_record(3, text=None, text_length=8)))

    assert [record.ordinal for record in presenter.state.log_records] == [3]


def test_card_policy_hides_typed_no_speech_and_outcome_section() -> None:
    evidence = (GuiEvidenceRef(0, "recognition.immediate.general", None, None),)
    filtered = GuiLine(
        "recognition.general",
        "headline",
        "skipped",
        "muted",
        "General",
        "No speech was recognized.",
        (GuiDisplayValue("recognition.general.status", "no_speech"),),
        evidence,
    )
    visible = GuiLine(
        "recognition.command",
        "headline",
        "ok",
        "success",
        "Command",
        "Recognized as the command “wake up”.",
        (),
        evidence,
    )
    raw = GuiLine(
        "integrity.raw.1",
        "detail",
        "failed",
        "warning",
        "Raw evidence",
        "Machine-facing raw row.",
        (),
        evidence,
    )
    warning = GuiLine(
        "integrity.0",
        "detail",
        "failed",
        "warning",
        "Log",
        "Entry cap reached; some evidence was omitted.",
        (),
        (),
    )
    explanation = GuiExplanation(
        "utterance-1",
        1,
        True,
        "success",
        "success",
        False,
        ("Entry cap reached; some evidence was omitted.",),
        (
            GuiSection(
                "recognition",
                "Fast recognition and quality",
                "ok",
                "success",
                (filtered, visible),
            ),
            GuiSection(
                "outcome",
                "Authoritative outcome and explanation integrity",
                "failed",
                "warning",
                (raw, warning),
            ),
        ),
    )
    record = replace(_record(1), explanation=explanation)

    card = curate_log_card(record)

    assert [line.sentence for section in card.sections for line in section.lines] == [
        "Recognized as the command “wake up”.",
    ]
    assert [section.title for section in card.sections] == ["Fast recognizer"]


def test_card_exposes_compact_recognition_context_and_execution_flow() -> None:
    evidence = (GuiEvidenceRef(0, "recognition.trace.general", None, None),)
    command = GuiLine(
        "recognition.command_bias",
        "headline",
        "ok",
        "success",
        "Fast-Command",
        '"i am ready"',
        (
            GuiDisplayValue("recognition.command_bias.raw", "i am ready"),
            GuiDisplayValue("recognition.command_bias.canonical", "i am ready"),
            GuiDisplayValue("recognition.command_bias.published", "i am ready"),
            GuiDisplayValue(
                "recognition.command_bias.casing_repair_count",
                "0",
            ),
        ),
        evidence,
    )
    text = GuiLine(
        "recognition.general",
        "headline",
        "ok",
        "success",
        "Fast-General",
        '"i am ready" (cased: "I am ready")',
        (
            GuiDisplayValue("recognition.general.raw", "i am ready"),
            GuiDisplayValue("recognition.general.canonical", "i am ready"),
            GuiDisplayValue("recognition.general.published", "I am ready"),
            GuiDisplayValue("recognition.general.casing_repair_count", "1"),
        ),
        evidence,
    )
    verdict = GuiLine(
        "arbitration.headline",
        "headline",
        "ok",
        "success",
        "Decision",
        "Exact command (both recognizers agreed)",
        (),
        evidence,
    )
    arbitration_timing = GuiLine(
        "arbitration.timing",
        "detail",
        "info",
        "info",
        "Timing",
        "endpoint to selected plan: 78.000 ms",
        (GuiDisplayValue("timing.endpoint_to_selected_plan_ms", "78.000"),),
        evidence,
    )
    selected = GuiLine(
        "routing.command",
        "detail",
        "ok",
        "info",
        "Route",
        "selected command core.navigation.up",
        (
            GuiDisplayValue("routing.command_id", "core.navigation.up"),
            GuiDisplayValue(
                "routing.repairs",
                'integer_homophone: "for" -> "four"',
            ),
            GuiDisplayValue("routing.selected_text", "up four"),
        ),
        evidence,
    )
    before = GuiLine(
        "context.left",
        "headline",
        "ok",
        "success",
        "Context-Left",
        'Captured: "hello[SPACE]"',
        (GuiDisplayValue("context.left.source", "captured"),),
        evidence,
    )
    after = GuiLine(
        "context.right",
        "headline",
        "ok",
        "success",
        "Context-Right",
        'Captured: "world"',
        (GuiDisplayValue("context.right.source", "captured"),),
        evidence,
    )
    password = GuiLine(
        "context.password",
        "detail",
        "info",
        "info",
        "Target",
        "password classification=false (observe-only); editable=true",
        (),
        evidence,
    )
    special = GuiLine(
        "context.hint.docs.0",
        "detail",
        "info",
        "info",
        "Application",
        "Accessible Google Docs document text detected",
        (),
        evidence,
    )
    executed = GuiLine(
        "execution.plan.0",
        "headline",
        "ok",
        "success",
        "Executed",
        "core.navigation.up — completed; 1/1 platform effects",
        (
            GuiDisplayValue(
                "execution.endpoint_to_execution_ms",
                "55.6",
            ),
        ),
        evidence,
    )
    duplicate_step = GuiLine(
        "execution.step.0",
        "headline",
        "ok",
        "success",
        "Step 1",
        "core.navigation.up — completed; 1/1 platform effects",
        (),
        evidence,
    )
    execution_timing = GuiLine(
        "execution.plan_timing.0",
        "detail",
        "info",
        "info",
        "Timing",
        "plan 0.001 ms; execute 27.794 ms",
        (
            GuiDisplayValue("timing.plan_ms", "0.001"),
            GuiDisplayValue("timing.execute_ms", "27.794"),
        ),
        evidence,
    )
    delivery = GuiLine(
        "execution.text_delivery",
        "headline",
        "ok",
        "success",
        "Text delivery",
        '"I am ready" — complete; confirmed 10/10 UTF-16 units',
        (GuiDisplayValue("execution.delivery.text", "I am ready"),),
        evidence,
    )
    remembered = GuiLine(
        "dictation.record.10",
        "detail",
        "ok",
        "success",
        "Remembered",
        'Remembered for later "that" commands: "I am ready"',
        (),
        evidence,
    )
    terminal = GuiLine(
        "outcome.terminal",
        "headline",
        "ok",
        "success",
        "Outcome",
        "success (1/1 platform effects)",
        (),
        evidence,
    )
    explanation = GuiExplanation(
        "utterance-1",
        1,
        True,
        "success",
        "success",
        False,
        (),
        (
            GuiSection(
                "recognition",
                "Fast recognition and quality",
                "ok",
                "success",
                (text, command),
            ),
            GuiSection(
                "arbitration",
                "Arbitration and payload",
                "ok",
                "success",
                (verdict, arbitration_timing, selected),
            ),
            GuiSection(
                "context",
                "Effective context and application hints",
                "ok",
                "success",
                (before, after, password, special),
            ),
            GuiSection(
                "execution",
                "Execution and retained dictation state",
                "ok",
                "success",
                (
                    duplicate_step,
                    executed,
                    execution_timing,
                    delivery,
                    remembered,
                ),
            ),
            GuiSection(
                "outcome",
                "Authoritative outcome and explanation integrity",
                "ok",
                "success",
                (terminal,),
            ),
        ),
    )
    record = replace(_record(1, text="I am ready"), explanation=explanation)

    card = curate_log_card(record)

    assert [(section.section_id, section.title) for section in card.sections] == [
        ("recognition", "Fast recognizer"),
        ("context", "Context"),
        ("execution", "Execution"),
    ]
    assert [line.label for line in card.sections[0].lines] == [
        "As Command",
        "As Text",
        "Verdict",
        "Selected",
    ]
    assert card.sections[0].lines[0].sentence == '"i am ready"'
    assert card.sections[0].lines[0].emphasis_text == '"i am ready"'
    assert card.sections[0].lines[1].sentence == (
        '"i am ready" → [CASING] → "I am ready"'
    )
    assert card.sections[0].lines[1].emphasis_text == (
        '"i am ready" → [CASING] → "I am ready"'
    )
    assert card.sections[0].lines[2].emphasis_text == (
        "Exact command (both recognizers agreed)"
    )
    assert card.sections[0].lines[2].emphasis_style == "underline"
    assert card.sections[0].lines[1].emphasis_style == "bold"
    assert card.sections[0].lines[-1].sentence == (
        '"up four" → core.navigation.up — fixes: '
        'integer_homophone: "for" -> "four"'
    )
    assert [line.label for line in card.sections[1].lines] == [
        "Before",
        "After",
        "Special",
    ]
    assert [
        (line.accent_text, line.accent_tone)
        for line in card.sections[1].lines[:2]
    ] == [("Captured:", "info"), ("Captured:", "info")]
    assert [
        line.emphasis_text for line in card.sections[1].lines[:2]
    ] == ['"hello[SPACE]"', '"world"']
    assert [line.label for line in card.sections[2].lines] == [
        "Executed",
        "Delivery",
    ]
    assert card.sections[2].lines[-1].sentence == '"I am ready"'
    assert card.title == '"I am ready"'
    assert card.execution_start_latency_ms == 55.6
    assert card.sections[2].lines[-1].emphasis_text == '"I am ready"'
    assert all(
        "ms" not in line.sentence
        for section in card.sections
        for line in section.lines
    )


def test_card_clamps_captured_context_to_the_caret_adjacent_100_characters() -> None:
    evidence = (GuiEvidenceRef(0, "context.effective_insertion", None, None),)
    before_text = "a" * 150
    after_text = "b" * 150
    before = GuiLine(
        "context.left",
        "headline",
        "ok",
        "success",
        "Context-Left",
        f'Captured: "{before_text}"',
        (
            GuiDisplayValue("context.left.source", "captured"),
            GuiDisplayValue("context.left.text", before_text),
        ),
        evidence,
    )
    after = GuiLine(
        "context.right",
        "headline",
        "ok",
        "success",
        "Context-Right",
        f'Captured: "{after_text}"',
        (
            GuiDisplayValue("context.right.source", "captured"),
            GuiDisplayValue("context.right.text", after_text),
        ),
        evidence,
    )
    explanation = GuiExplanation(
        "utterance-1",
        1,
        True,
        "success",
        "success",
        False,
        (),
        (
            GuiSection(
                "context",
                "Effective context and application hints",
                "ok",
                "success",
                (before, after),
            ),
        ),
    )

    card = curate_log_card(replace(_record(1), explanation=explanation))

    assert [line.sentence for line in card.sections[0].lines] == [
        f'Captured: "…{"a" * 99}"',
        f'Captured: "{"b" * 99}…"',
    ]
    assert [line.emphasis_text for line in card.sections[0].lines] == [
        f'"…{"a" * 99}"',
        f'"{"b" * 99}…"',
    ]


def test_used_whole_utterance_high_accuracy_gets_green_hq_labeled_section() -> None:
    quality = GuiLine(
        "quality.q0.q0",
        "headline",
        "ok",
        "success",
        "High Accuracy",
        '"Monday" — Agreed with fast recognition and was used',
        (
            GuiDisplayValue("quality.q0.use", "fast_plain_payload"),
            GuiDisplayValue("quality.q0.text", "Monday", quoted=True),
        ),
        (),
    )
    verdict = GuiLine(
        "arbitration.headline",
        "headline",
        "ok",
        "success",
        "Decision",
        "Free text",
        (),
        (),
    )
    punctuation = GuiLine(
        "recognition.punctuation",
        "detail",
        "ok",
        "success",
        "Punctuation",
        'converted "comma" to ","',
        (),
        (),
    )
    explanation = GuiExplanation(
        "utterance-1",
        1,
        True,
        "success",
        "success",
        False,
        (),
        (
            GuiSection(
                "recognition",
                "Fast recognition and quality",
                "ok",
                "success",
                (quality, punctuation),
            ),
            GuiSection(
                "arbitration",
                "Arbitration and payload",
                "ok",
                "success",
                (verdict,),
            ),
        ),
    )
    record = replace(_record(1, text="Monday"), explanation=explanation)

    card = curate_log_card(record)

    assert [
        (section.section_id, section.title, section.tone)
        for section in card.sections
    ] == [
        ("recognition", "Fast recognizer", "success"),
        ("quality", "High accuracy", "success"),
    ]
    assert [line.line_id for line in card.sections[1].lines] == [
        "quality.q0.q0",
        "recognition.punctuation",
    ]
    result = card.sections[1].lines[0]
    assert result.label == "HQ"
    assert result.emphasis_text == '"Monday"'
    assert result.emphasis_style == "bold"
    assert card.sections[0].lines[0].emphasis_style == "underline"


def test_used_command_text_high_accuracy_replaces_restart_detail_section() -> None:
    restart = GuiLine(
        "quality.q0.q0",
        "detail",
        "skipped",
        "muted",
        "High Accuracy",
        "Focused on the words after the command",
        (GuiDisplayValue("quality.q0.use", "discarded_because_payload"),),
        (),
    )
    payload = GuiLine(
        "payload.selected",
        "headline",
        "ok",
        "success",
        "Command Text",
        '"hello" (high accuracy)',
        (
            GuiDisplayValue("payload.owner", "open_tail_command"),
            GuiDisplayValue("payload.use", "timely_quality_payload"),
            GuiDisplayValue("payload.text", "hello", quoted=True),
        ),
        (),
    )
    punctuation = GuiLine(
        "recognition.punctuation",
        "detail",
        "ok",
        "success",
        "Punctuation",
        'converted "comma" to ","',
        (),
        (),
    )
    explanation = GuiExplanation(
        "utterance-1",
        1,
        True,
        "success",
        "success",
        False,
        (),
        (
            GuiSection(
                "recognition",
                "Fast recognition and quality",
                "ok",
                "success",
                (restart, punctuation),
            ),
            GuiSection(
                "arbitration",
                "Arbitration and payload",
                "ok",
                "success",
                (payload,),
            ),
        ),
    )
    record = replace(_record(1, text="select hello"), explanation=explanation)

    card = curate_log_card(record)

    assert [(section.section_id, section.title) for section in card.sections] == [
        ("quality", "High accuracy")
    ]
    result = card.sections[0].lines[0]
    assert result.label == "HQ payload"
    assert result.sentence == '"hello"'
    assert result.emphasis_text == '"hello"'
    assert result.emphasis_style == "bold"
    assert [line.line_id for line in card.sections[0].lines] == [
        "payload.selected",
        "recognition.punctuation",
    ]
    assert all(
        line.line_id != restart.line_id
        for section in card.sections
        for line in section.lines
    )


def test_used_command_text_high_accuracy_precedes_later_command_rejection() -> None:
    verdict = GuiLine(
        "arbitration.headline",
        "headline",
        "ok",
        "success",
        "Decision",
        "Command with text: edit.cursor_after_text",
        (),
        (),
    )
    selected = GuiLine(
        "routing.command",
        "detail",
        "ok",
        "info",
        "Route",
        "selected command edit.cursor_after_text",
        (GuiDisplayValue("routing.command_id", "edit.cursor_after_text"),),
        (),
    )
    rejected = GuiLine(
        "routing.rejected",
        "headline",
        "failed",
        "warning",
        "Command rejected",
        'The requested text was not found: "are connected"',
        (),
        (),
    )
    payload = GuiLine(
        "payload.selected",
        "headline",
        "ok",
        "success",
        "Command Text",
        '"are connected" (high accuracy)',
        (
            GuiDisplayValue("payload.use", "timely_quality_payload"),
            GuiDisplayValue("payload.text", "are connected", quoted=True),
        ),
        (),
    )
    explanation = GuiExplanation(
        "utterance-1",
        1,
        True,
        "rejected",
        "warning",
        False,
        (),
        (
            GuiSection(
                "arbitration",
                "Arbitration and payload",
                "failed",
                "warning",
                (verdict, selected, rejected, payload),
            ),
        ),
    )
    record = replace(
        _record(1, text="cursor after connected"),
        explanation=explanation,
    )

    card = curate_log_card(record)

    assert [(section.section_id, section.title) for section in card.sections] == [
        ("recognition", "Fast recognizer"),
        ("quality", "High accuracy"),
    ]
    assert [line.line_id for line in card.sections[0].lines] == [
        "arbitration.headline",
        "routing.command",
    ]
    assert [line.line_id for line in card.sections[1].lines] == [
        "payload.selected",
        "routing.rejected",
    ]
    assert [line.label for line in card.sections[1].lines] == [
        "HQ",
        "Command rejected",
    ]


def test_card_compacts_successful_text_selection_and_keeps_source_evidence() -> None:
    verbose_sentence = (
        "edit.select_text — completed; 1/1 platform effects, verified; "
        "semantic_select_provider_acknowledged; operation=select_text_range; "
        "target_text='Hello'; target_range=[0,5)"
    )
    executed = GuiLine(
        "execution.plan.0",
        "headline",
        "ok",
        "success",
        "Executed",
        verbose_sentence,
        (
            GuiDisplayValue("execution.command_id", "edit.select_text"),
            GuiDisplayValue("execution.status", "success"),
            GuiDisplayValue("execution.effect_evidence", "verified"),
            GuiDisplayValue("execution.ops_summary", "select_text('Hello')"),
        ),
        (),
    )
    explanation = GuiExplanation(
        "utterance-1",
        1,
        True,
        "success",
        "success",
        False,
        (),
        (
            GuiSection(
                "execution",
                "Execution and retained dictation state",
                "ok",
                "success",
                (executed,),
            ),
        ),
    )
    record = replace(_record(1, text="select hello"), explanation=explanation)

    card = curate_log_card(record)

    assert card.sections[0].lines[0].sentence == 'Selected "Hello"'
    assert record.explanation.sections[0].lines[0].sentence == verbose_sentence


def test_card_calls_successful_mixed_text_execution_text_input() -> None:
    verbose_sentence = (
        "mixed_text — completed; 1/1 platform effects, input sent "
        "(unconfirmed); input_delivered"
    )
    executed = GuiLine(
        "execution.plan.0",
        "headline",
        "ok",
        "success",
        "Executed",
        verbose_sentence,
        (
            GuiDisplayValue("execution.command_id", "mixed_text"),
            GuiDisplayValue("execution.status", "success"),
            GuiDisplayValue("execution.effect_evidence", "input_delivered"),
            GuiDisplayValue("execution.ops_summary", "text(<redacted>)"),
        ),
        (),
    )
    explanation = GuiExplanation(
        "utterance-1",
        1,
        True,
        "success",
        "success",
        False,
        (),
        (
            GuiSection(
                "execution",
                "Execution and retained dictation state",
                "ok",
                "success",
                (executed,),
            ),
        ),
    )
    record = replace(_record(1, text="hello"), explanation=explanation)

    card = curate_log_card(record)

    assert card.sections[0].lines[0].sentence == "Text input sent"
    assert record.explanation.sections[0].lines[0].sentence == verbose_sentence


def test_card_title_uses_selected_command_when_no_text_is_delivered() -> None:
    route = GuiLine(
        "routing.command",
        "detail",
        "ok",
        "info",
        "Route",
        "selected command core.navigation.right",
        (GuiDisplayValue("routing.command_id", "core.navigation.right"),),
        (),
    )
    explanation = GuiExplanation(
        "utterance-1",
        1,
        True,
        "success",
        "success",
        False,
        (),
        (
            GuiSection(
                "arbitration",
                "Arbitration and payload",
                "ok",
                "success",
                (route,),
            ),
        ),
    )
    record = replace(_record(1, text="right"), explanation=explanation)

    assert curate_log_card(record).title == "core.navigation.right"


def test_card_title_lists_multiple_executed_program_commands() -> None:
    steps = tuple(
        GuiLine(
            f"execution.step.{index}",
            "headline",
            "ok",
            "success",
            f"Step {index + 1}",
            f"{command} — completed",
            (GuiDisplayValue("execution.command_id", command),),
            (),
        )
        for index, command in enumerate(
            ("core.navigation.left", "core.navigation.right")
        )
    )
    explanation = GuiExplanation(
        "utterance-1",
        1,
        True,
        "success",
        "success",
        False,
        (),
        (
            GuiSection(
                "execution",
                "Execution and retained dictation state",
                "ok",
                "success",
                steps,
            ),
        ),
    )
    record = replace(_record(1, text="left right"), explanation=explanation)

    assert curate_log_card(record).title == (
        "[Multiple commands] core.navigation.left, core.navigation.right"
    )


def test_logs_window_policy_expands_and_never_shrinks() -> None:
    assert logs_window_size(760, 640, 1920, 1080) == (1280, 800)
    assert logs_window_size(1400, 900, 1920, 1080) == (1400, 900)
    assert logs_window_size(760, 640, 900, 700) == (836, 640)


def test_copy_controller_selects_exact_latest_full_text_and_clears_feedback() -> None:
    clipboard = _Clipboard()
    scheduler = _Scheduler()
    feedback: list[tuple[tuple[int, str], str | None]] = []
    controller = LogCopyController(
        clipboard,
        scheduler,
        lambda key, text: feedback.append((key, text)),
    )
    record = _record(1, revision=4)

    assert controller.copy(record)
    assert clipboard.text == record.copy_text
    assert "Detailed evidence" in clipboard.text
    assert feedback[-1] == (record.stable_key, "Copied")
    scheduler.run_next()
    assert feedback[-1] == (record.stable_key, None)


def test_card_uses_text_delivery_delay_when_there_is_no_command_execution() -> None:
    record = _record(1, text="dictated text")
    delivery = GuiLine(
        "execution.text_delivery",
        "headline",
        "ok",
        "success",
        "Text delivery",
        '"dictated text" — complete; confirmed 13/13 UTF-16 units',
        (
            GuiDisplayValue("execution.delivery.text", "dictated text"),
            GuiDisplayValue("execution.endpoint_to_text_delivery_ms", "42.4"),
        ),
        (),
    )
    explanation = replace(
        record.explanation,
        sections=(
            GuiSection("execution", "Execution", "ok", "success", (delivery,)),
        ),
    )

    card = curate_log_card(replace(record, explanation=explanation))

    assert card.execution_start_latency_ms == 42.4


def test_copy_controller_reports_inline_failure() -> None:
    scheduler = _Scheduler()
    feedback: list[tuple[tuple[int, str], str | None]] = []
    controller = LogCopyController(
        _Clipboard(failure=RuntimeError("clipboard busy")),
        scheduler,
        lambda key, text: feedback.append((key, text)),
    )

    assert not controller.copy(_record(1))
    assert feedback[-1][1] == "Copy failed: clipboard busy"
    assert scheduler.callbacks == []


def _record(
    ordinal: int,
    *,
    generation: int = 1,
    revision: int = 1,
    text: str | None = None,
    text_length: int | None = None,
) -> GuiLogRecord:
    if text is None and text_length is None:
        text = f"recognition {ordinal}"
    effective_length = (
        len(text) if text_length is None and text is not None else text_length
    )
    assert effective_length is not None
    snapshot = UtteranceExplanation(
        utterance_id=f"utterance-{ordinal}",
        entries=(),
        terminal_status="success",
        terminal_stage=None,
        primary_failure_reason=None,
        secondary_failure_reason=None,
        gap_layers=(),
        truncated=False,
        projection_errors=0,
        terminal_text=text,
        terminal_text_length=effective_length,
        revision=revision,
    )
    return build_gui_log_record(
        snapshot,
        session_generation=generation,
        ordinal=ordinal,
    )


class _Clipboard:
    def __init__(self, *, failure: Exception | None = None) -> None:
        self.failure = failure
        self.text: str | None = None

    def copy_text(self, text: str) -> None:
        if self.failure is not None:
            raise self.failure
        self.text = text


class _Scheduler:
    def __init__(self) -> None:
        self.callbacks: list[Callable[[], None]] = []

    def call_later(self, delay_ms: int, callback: Callable[[], None]) -> object:
        assert delay_ms == 1_500
        self.callbacks.append(callback)
        return callback

    def cancel(self, handle: object) -> None:
        self.callbacks.remove(handle)  # type: ignore[arg-type]

    def run_next(self) -> None:
        self.callbacks.pop(0)()
