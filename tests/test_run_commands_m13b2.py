# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace

import pytest

from voice_muffin.commands.model import (
    CommandMatch,
    InterpretationRepair,
    TokenSpan,
)
from voice_muffin.context.model import (
    CaretDiagnostics,
    ContextConsistency,
    ContextHint,
)
from voice_muffin.core.config import load_config
from voice_muffin.devtools.run_commands import (
    _format_event,
)
from voice_muffin.platform.base import CaptureGroup
from voice_muffin.recognition.model import RecognitionOption
from voice_muffin.runtime.bootstrap import (
    _make_recognition_manager,
    _select_bias_vocabulary,
)
from voice_muffin.runtime.events import (
    CommandMatched,
    CommandProgramResolved,
    CommandProgramStepSelected,
    ContextCaptured,
    DirectiveProgramStepSelected,
    ExecutionObservationCaptured,
    QualityRecognitionResolved,
    QualityRecognitionSuppressed,
    RecognitionArbitrated,
    UtteranceRecognized,
)


def test_selected_repair_diagnostics_include_source_span_change_and_value() -> None:
    repair = InterpretationRepair(
        "integer_homophone",
        "n",
        TokenSpan(1, 2),
        ("to",),
        ("two",),
    )
    match = CommandMatch(
        "core.navigation.switch",
        {"n": 2},
        literal_tokens_matched=1,
        priority=0,
        repairs=(repair,),
    )

    exact = _format_event(
        CommandMatched(
            "utt",
            match.command_id,
            match.slot_values,
            (match,),
            source="general",
            repairs=match.repairs,
        )
    )
    program = _format_event(
        CommandProgramResolved(
            "utt",
            "utt:general",
            "general",
            "selected",
            "program_selected",
            steps=(
                CommandProgramStepSelected(
                    0,
                    match.command_id,
                    0,
                    2,
                    "low",
                    "utt:plan",
                    slot_values=match.slot_values,
                    repairs=match.repairs,
                ),
            ),
        )
    )

    for rendered in (exact, program):
        assert "source=general" in rendered
        assert "repair_count=1" in rendered
        assert "slot=n" in rendered
        assert "tokens=1:2" in rendered
        assert "repair=to->two" in rendered
        assert "value=2" in rendered


def test_canonical_selected_command_reports_zero_repairs() -> None:
    match = CommandMatch(
        "core.navigation.switch",
        {"n": 2},
        literal_tokens_matched=1,
        priority=0,
    )

    rendered = _format_event(
        CommandMatched(
            "utt",
            match.command_id,
            match.slot_values,
            (match,),
            source="command_bias",
        )
    )

    assert "source=command_bias" in rendered
    assert "repair_count=0" in rendered
    assert "repairs=[]" in rendered


def test_directive_repair_evidence_is_visible_on_arbitration_and_program_events() -> None:
    repair = InterpretationRepair(
        kind="directive_homophone",
        slot_name=None,
        token_span=TokenSpan(2, 3),
        observed_tokens=("know",),
        canonical_tokens=("no",),
        directive_id="caps_off",
    )
    arbitration = _format_event(
        RecognitionArbitrated(
            utterance_id="utt",
            status="selected",
            selected_source="command_bias",
            reason="equivalent_programs_deduplicated",
            candidate_count=2,
            deduplicated=True,
            candidate_directive_repair_counts=(
                ("general", 1),
                ("command_bias", 0),
            ),
            candidate_directive_repairs=(
                ("general", (repair,)),
                ("command_bias", ()),
            ),
        )
    )
    program = _format_event(
        CommandProgramResolved(
            utterance_id="utt",
            candidate_id="utt:general",
            source="general",
            status="selected",
            reason="program_selected",
            directives=(
                DirectiveProgramStepSelected(
                    step_index=1,
                    directive_id="caps_off",
                    token_start=2,
                    token_end=4,
                    axis="capitalization",
                    lifetime="persistent",
                    repairs=(repair,),
                ),
            ),
        )
    )

    assert "general:1[directive=caps_off" in arbitration
    assert "command_bias:0[]" in arbitration
    for rendered in (arbitration, program):
        assert "kind=directive_homophone" in rendered
        assert "tokens=2:3" in rendered
        assert "repair=know->no" in rendered


def test_no_cli_bias_flag_retains_default_dual_context_mode() -> None:
    assert (
        _select_bias_vocabulary(
            "command_plus_context",
            None,
            grammar=False,
            context_grammar=False,
        )
        == "command_plus_context"
    )


def test_recognized_output_omits_repeated_source_topology() -> None:
    rendered = _format_event(
        UtteranceRecognized(
            "utt-1",
            "space",
            1.0,
            source="general",
            configured_sources=("general", "command_bias"),
            enabled_sources=("general", "command_bias"),
            producer_delay_ms_max=12.5,
            pre_roll_frame_age_ms_max=401.0,
            capture_callback_gap_ms_max=21.0,
            capture_queue_delay_ms_max=3.0,
        )
    )

    assert "source=general" in rendered
    assert "sources=" not in rendered
    assert "enabled=" not in rendered
    assert "callback_gap_ms_max=21.0" in rendered
    assert "capture_queue_delay_ms_max=3.0" in rendered
    assert "live_frame_delay_ms_max=12.5" in rendered
    assert "pre_roll_frame_age_ms_max=401.0" in rendered
    assert "producer_delay_ms_max=" not in rendered


def test_recognized_output_uses_fixed_affinity_columns() -> None:
    rendered = _format_event(
        UtteranceRecognized(
            "utt-1",
            "space",
            1.0,
            source="command_bias",
            bias_vocabulary_mode="command_plus_context",
            bias_vocabulary_version=4,
            bias_provenance_counts=(("window", 7),),
            canonical_sample_count=16000,
            timed_word_count=1,
            timing_complete=True,
            first_timed_sample=120,
            last_timed_sample=800,
            speech_end_reason="end_silence",
        )
    )
    lines = rendered.splitlines()
    source_column = lines[0].index("source=")
    indent = " " * source_column

    assert "recognized  source=command_bias  status=success  text='space'" in lines[0]
    assert lines[1].startswith(f"{indent}RECOGNITION")
    assert lines[1].index("CAPTURE / QUEUES") == source_column + 79
    assert lines[1].index("BIAS VOCABULARY") == source_column + 176
    assert "bias_mode=command_plus_context" in rendered
    assert f"{indent}TIMING / RESULT  canonical_samples=16000" in rendered
    assert "endpoint_reason=end_silence" in rendered
    assert all(len(line) <= 300 for line in lines)


def test_recognized_output_displays_every_model_option_and_weight() -> None:
    rendered = _format_event(
        UtteranceRecognized(
            "utt-options",
            "hello world",
            1.0,
            model_options=(
                RecognitionOption("hello world", 42.75),
                RecognitionOption("yellow world", 38.5),
                RecognitionOption("hello word"),
            ),
        )
    )

    assert "MODEL OPTIONS    count=3" in rendered
    assert (
        "option[0] selected=true weight=42.75 text='hello world'"
        in rendered
    )
    assert (
        "option[1] selected=false weight=38.5 text='yellow world'"
        in rendered
    )
    assert "option[2] selected=false weight=- text='hello word'" in rendered


def test_context_output_splits_consistency_at_source_indentation() -> None:
    rendered = _format_event(
        ContextCaptured(
            utterance_id="utt_0001",
            source="fresh",
            snapshot_id="snapshot-1",
            requested_groups=frozenset({CaptureGroup.WINDOWS, CaptureGroup.FOCUS}),
            obtained_groups=frozenset({CaptureGroup.WINDOWS}),
            capture_duration_ms=14.2,
            barrier_wait_ms=3.1,
            environment_generation=7,
            voice_muffin_state_epoch=2,
            consistency=ContextConsistency(status="best_effort"),
            unavailable_fields=("focus",),
            approximate_fields=("focus.owner_window",),
        )
    )
    first, second, third = rendered.splitlines()

    assert "source=fresh" in first
    assert "consistency=" not in first
    assert second.index("consistency=best_effort") == first.index("source=fresh")
    assert "unavailable=('focus',)" in second
    assert "approximate=('focus.owner_window',)" in second
    assert "hints=-" in second
    # The always-on caret line renders defaults aligned to the source column.
    assert third.index("caret_source=") == first.index("source=fresh")
    assert "caret_source=none" in third
    assert "caret_active=-" in third
    assert "caret_contained=-" in third
    assert "caret_repair=unknown" in third
    assert "caret_retry=not_attempted" in third
    assert "caret_retry_yield_ms=0" in third


def test_context_output_renders_hint_ids() -> None:
    rendered = _format_event(
        ContextCaptured(
            utterance_id="utt_0002",
            source="fresh",
            snapshot_id="snapshot-2",
            requested_groups=frozenset({CaptureGroup.WINDOWS}),
            obtained_groups=frozenset({CaptureGroup.WINDOWS}),
            capture_duration_ms=1.0,
            barrier_wait_ms=0.0,
            environment_generation=0,
            voice_muffin_state_epoch=0,
            consistency=ContextConsistency(),
            unavailable_fields=("document", "surrounding_text"),
            hints=(
                ContextHint(
                    id="docs_braille_off_or_empty",
                    rule_id="google_docs_degraded_a11y",
                    app_name="chrome",
                ),
            ),
        )
    )

    assert "hints=docs_braille_off_or_empty" in rendered.splitlines()[1]


def test_execution_observation_output_renders_hint_ids() -> None:
    rendered = _format_event(
        ExecutionObservationCaptured(
            utterance_id="utt",
            program_id="program",
            parent_context_id="context",
            status="captured",
            requested_fields=("focus.is_editable",),
            requested_groups=frozenset({CaptureGroup.FOCUS}),
            observed_after_step_index=0,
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
        )
    )

    assert (
        "hints=gridcell_keyboard_editable,gridcell_fresh_entry"
        in rendered
    )


def test_context_output_renders_full_error_details_on_a_dedicated_line() -> None:
    detail = (
        "surrounding_text.document_range_failed: "
        "selection falls outside the focused document range"
    )
    rendered = _format_event(
        ContextCaptured(
            utterance_id="utt_0003",
            source="prefetch",
            snapshot_id="snapshot-3",
            requested_groups=frozenset(CaptureGroup),
            obtained_groups=frozenset(CaptureGroup),
            capture_duration_ms=31.0,
            barrier_wait_ms=0.0,
            environment_generation=1198,
            voice_muffin_state_epoch=354,
            consistency=ContextConsistency(),
            errors=("surrounding_text.document_range_failed",),
            error_details=(detail,),
        )
    )
    first, second, caret_line, fourth = rendered.splitlines()

    assert "errors=('surrounding_text.document_range_failed',)" in second
    assert "caret_source=" in caret_line
    assert fourth.index("error_details=") == first.index("source=")
    assert detail in fourth


def test_context_output_renders_caret_retry_values_with_skip_reason() -> None:
    rendered = _format_event(
        ContextCaptured(
            utterance_id="utt_0004",
            source="prefetch",
            snapshot_id="snapshot-4",
            requested_groups=frozenset(CaptureGroup),
            obtained_groups=frozenset(CaptureGroup),
            capture_duration_ms=10.0,
            barrier_wait_ms=0.0,
            environment_generation=5,
            voice_muffin_state_epoch=3,
            consistency=ContextConsistency(),
            caret=CaretDiagnostics(
                source="legacy_selection",
                contained=False,
                repair="boundary_text_mismatch",
                retry_disposition="still_mismatched",
                retry_yield_applied_ms=25,
            ),
        )
    )
    caret_line = rendered.splitlines()[2]

    assert "caret_source=legacy_selection" in caret_line
    assert "caret_contained=False" in caret_line
    assert "caret_repair=boundary_text_mismatch" in caret_line
    assert "caret_retry=still_mismatched" in caret_line
    assert "caret_retry_yield_ms=25" in caret_line

    skipped = _format_event(
        ContextCaptured(
            utterance_id="utt_0005",
            source="fresh",
            snapshot_id="snapshot-5",
            requested_groups=frozenset(CaptureGroup),
            obtained_groups=frozenset(CaptureGroup),
            capture_duration_ms=10.0,
            barrier_wait_ms=0.0,
            environment_generation=5,
            voice_muffin_state_epoch=3,
            consistency=ContextConsistency(),
            caret=CaretDiagnostics(
                source="legacy_selection",
                contained=False,
                repair="boundary_text_mismatch",
                retry_disposition="not_attempted",
                retry_skip_reason="deadline_insufficient",
            ),
        )
    )

    assert "caret_retry=not_attempted(deadline_insufficient)" in skipped


def test_quality_deadline_and_late_completion_render_truthful_timings() -> None:
    deadline = _format_event(
        QualityRecognitionResolved(
            utterance_id="utt-1",
            quality_session_id="utt-1:q1",
            provider_id="vosk",
            model_id="models/large",
            purpose="whole_utterance",
            status="deadline_exceeded",
            use="general_fallback",
            text="general fallback",
            canonical_start_sample=0,
            canonical_end_sample=16000,
            started_monotonic=1.0,
            completed_monotonic=2.0,
            decode_duration_ms=0.0,
            decode_duration_known=False,
            finalize_budget_ms=750.0,
            audio_duration_ms=1000.0,
        )
    )
    late = _format_event(
        QualityRecognitionSuppressed(
            utterance_id="utt-1",
            quality_session_id="utt-1:q1",
            provider_id="vosk",
            model_id="models/large",
            purpose="whole_utterance",
            status="success",
            completed_monotonic=2.4,
            decode_duration_ms=1184.2,
            deadline_lateness_ms=434.2,
        )
    )

    assert "decode_ms=unavailable" in deadline
    assert "rtf=unavailable" in deadline
    assert "deadline_wait_ms=750.0" in deadline
    assert "quality_late" in late
    assert "suppressed=true" in late
    assert "decode_ms=1184.2" in late
    assert "deadline_lateness_ms=434.2" in late
    assert "text=-" in late


@pytest.mark.parametrize(
    ("explicit", "grammar", "context_grammar", "expected"),
    [
        ("off", False, False, "off"),
        ("command", False, False, "command"),
        ("command-plus-context", False, False, "command_plus_context"),
        (None, True, False, "command"),
        (None, False, True, "command_plus_context"),
    ],
)
def test_new_and_deprecated_bias_flags_select_expected_topology(
    explicit: str | None,
    grammar: bool,
    context_grammar: bool,
    expected: str,
) -> None:
    assert (
        _select_bias_vocabulary(
            "command_plus_context",
            explicit,
            grammar=grammar,
            context_grammar=context_grammar,
        )
        == expected
    )


@pytest.mark.parametrize(
    ("explicit", "grammar", "context_grammar"),
    [
        ("command", True, False),
        ("off", False, True),
        (None, True, True),
    ],
)
def test_conflicting_old_and_new_bias_flags_fail_at_startup(
    explicit: str | None,
    grammar: bool,
    context_grammar: bool,
) -> None:
    with pytest.raises(ValueError, match="cannot be combined"):
        _select_bias_vocabulary(
            "command_plus_context",
            explicit,
            grammar=grammar,
            context_grammar=context_grammar,
        )


@pytest.mark.parametrize(
    ("mode", "sources"),
    [
        ("off", ("general", "show_number", "grid_label", "correction_number")),
        ("command", ("general", "command_bias", "show_number", "grid_label", "correction_number")),
        ("command_plus_context", ("general", "command_bias", "show_number", "grid_label", "correction_number")),
    ],
)
def test_production_composition_constructs_requested_sources(
    mode: str,
    sources: tuple[str, ...],
) -> None:
    loaded = load_config()
    config = replace(
        loaded,
        show=replace(loaded.show, enabled=True),
        grid=replace(loaded.grid, enabled=True),
        recognition=replace(
            loaded.recognition,
            bias_context_max_dynamic_words=257,
        ),
    )
    manager = _make_recognition_manager(
        config,
        object(),
        ("space", "[unk]"),
        mode,  # type: ignore[arg-type]
    )
    diagnostics = manager.diagnostics()

    assert diagnostics.configured_sources == sources
    assert diagnostics.enabled_sources == sources
    assert diagnostics.bias_vocabulary_mode == mode
    general = diagnostics.for_source("general")
    assert general is not None
    assert general.bias_vocabulary_mode is None
    if mode != "off":
        assert manager.bias_context_max_dynamic_words == 257
        bias = diagnostics.for_source("command_bias")
        assert bias is not None
        assert bias.bias_vocabulary_mode == mode
