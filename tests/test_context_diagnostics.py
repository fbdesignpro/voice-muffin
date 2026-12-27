# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

from dataclasses import replace

import pytest

from tests.test_explanation_gui import (
    _captured_context,
    _effective_context,
    _explanation,
    _has_line,
    _line,
    _outcome,
    _value,
)
from tests.test_insertion_policy import endpoint_final
from tests.test_transcription_guidelines import observed_final
from voice_muffin.context.execution_observation import ObservationFieldStatus
from voice_muffin.context.model import CaretDiagnostics, ContextQuality
from voice_muffin.core.config import SensitiveDebugPolicy
from voice_muffin.devtools.run_commands import _format_event
from voice_muffin.gui.logs import build_gui_log_record, curate_log_card
from voice_muffin.insertion.context_view import (
    EndpointFinalContext,
    InsertionCaptureDiagnostics,
    InsertionCaptureSource,
    build_final_context,
    derive_effective_insertion_context,
)
from voice_muffin.platform.base import CaptureGroup
from voice_muffin.runtime.context_diagnostics import capture_diagnostic_fields
from voice_muffin.runtime.events import DictationContinuity, EffectiveInsertionContextResolved
from voice_muffin.runtime.session import _privacy_safe_runtime_event


def _capture(
    source: InsertionCaptureSource = "fresh",
    *,
    content: ObservationFieldStatus = "available",
    left: ObservationFieldStatus = "available",
    right: ObservationFieldStatus = "available",
    quality: ContextQuality = ContextQuality(),
) -> InsertionCaptureDiagnostics:
    return InsertionCaptureDiagnostics(
        source=source,
        snapshot_id="endpoint",
        program_id="program",
        target_evidence_id="target",
        backend="windows",
        content_status=content,
        left_status=left,
        right_status=right,
        quality=quality,
    )


def _missing_context(capture: InsertionCaptureDiagnostics) -> EffectiveInsertionContextResolved:
    return replace(
        _effective_context(
            "diagnostics",
            source="execution_observation" if capture.source == "execution_observation" else "endpoint",
        ),
        capture_diagnostics=capture,
        left_text="",
        right_text="",
        left_text_length=0,
        right_text_length=0,
        left_edge="unknown",
        right_edge="unknown",
        left_context_source="unavailable",
        right_context_source="unavailable",
        left_text_reaches_document_start=False,
        right_text_reaches_document_end=False,
        resolution_mode="exact_seed",
        resolution_reason="no_chain",
    )


@pytest.mark.parametrize(
    ("source", "label"),
    [
        ("fresh", "fresh"),
        ("prefetch", "prefetched"),
        ("execution_observation", "after command"),
        ("degraded", "degraded capture"),
        ("unknown", "source unknown"),
    ],
)
def test_capture_source_reaches_panel_copy_and_verbose_log(
    source: InsertionCaptureSource,
    label: str,
) -> None:
    event = replace(
        _effective_context(
            "diagnostics",
            source="execution_observation" if source == "execution_observation" else "endpoint",
        ),
        capture_diagnostics=_capture(source),
    )
    explanation = _explanation(event, _outcome("diagnostics"))
    record = build_gui_log_record(explanation, session_generation=1, ordinal=1)
    card = curate_log_card(record)
    context = next(section for section in card.sections if section.section_id == "context")

    assert [(line.label, line.accent_text) for line in context.lines] == [
        ("Before", f"Captured from app ({label}):"),
        ("After", f"Captured from app ({label}):"),
    ]
    assert context.lines[0].emphasis_text == '[DOC-START]"left[SPACE]"'
    assert context.lines[1].emphasis_text == '""[DOC-END]'
    assert f"capture_source={source}" in record.concise_text
    assert f"capture_source={source}" in _format_event(event)
    assert "capture_snapshot_id=endpoint" in record.concise_text


@pytest.mark.parametrize(
    ("yield_ms", "annotation"),
    [
        (0, "recovered on immediate retry"),
        (25, "recovered on retry after 25 ms"),
    ],
)
def test_successful_caret_retry_is_visible_inside_captured_context_lines(
    yield_ms: int,
    annotation: str,
) -> None:
    quality = ContextQuality(caret=CaretDiagnostics(
        source="legacy_selection",
        contained=True,
        repair="none",
        retry_disposition="repaired",
        retry_yield_applied_ms=yield_ms,
    ))
    event = replace(
        _effective_context("retry-repaired"),
        capture_diagnostics=_capture("prefetch", quality=quality),
    )
    explanation = _explanation(event, _outcome("retry-repaired"))
    model = explanation.to_gui()
    card = curate_log_card(
        build_gui_log_record(explanation, session_generation=1, ordinal=1)
    )
    context = next(section for section in card.sections if section.section_id == "context")
    label = f"Captured from app (prefetched; {annotation}):"

    assert _line(model, "context.left").sentence == f'{label} [DOC-START]"left[SPACE]"'
    assert _line(model, "context.right").sentence == f'{label} ""[DOC-END]'
    assert [line.accent_text for line in context.lines] == [label, label]
    assert "capture_caret_retry=repaired" in explanation.render_concise()
    assert f"capture_caret_retry_yield_ms={yield_ms}" in explanation.render_concise()


@pytest.mark.parametrize(
    ("retry", "skip_reason", "yield_ms", "annotation"),
    [
        ("still_mismatched", "", 0, "immediate retry still mismatched"),
        ("still_mismatched", "", 25, "retry still mismatched after 25 ms"),
        ("not_attempted", "deadline_insufficient", 0, "retry skipped: insufficient time"),
        ("not_attempted", "reacquire_failed", 25, "retry failed to reacquire the control"),
        ("not_attempted", "identity_changed", 25, "focused control changed before retry"),
    ],
)
def test_failed_and_exceptional_caret_retry_states_are_visible_inside_context_lines(
    retry: str,
    skip_reason: str,
    yield_ms: int,
    annotation: str,
) -> None:
    errors = (
        ("caret_retry_still_mismatched: trigger=boundary_text_mismatch",)
        if retry == "still_mismatched"
        else ()
    )
    quality = ContextQuality(
        errors=errors,
        caret=CaretDiagnostics(
            source="legacy_selection",
            contained=False,
            repair="boundary_text_mismatch",
            retry_disposition=retry,  # type: ignore[arg-type]
            retry_skip_reason=skip_reason,  # type: ignore[arg-type]
            retry_yield_applied_ms=yield_ms,
        ),
    )
    event = _missing_context(_capture(
        "prefetch",
        left="unavailable",
        right="unavailable",
        quality=quality,
    ))
    explanation = _explanation(event, _outcome("retry-exception"))
    model = explanation.to_gui()
    expected = f"No usable context ({annotation})"

    assert _line(model, "context.left").sentence == expected
    assert _line(model, "context.right").sentence == expected
    assert f"capture_caret_retry={retry}" in explanation.render_concise()
    assert (
        f"capture_caret_retry_skip_reason={skip_reason or 'none'}"
        in explanation.render_concise()
    )
    assert f"capture_caret_retry_yield_ms={yield_ms}" in explanation.render_concise()
    if retry == "still_mismatched":
        assert _line(model, "context.note").sentence.startswith("No inferred dictation:")
        assert _line(model, "context.right_note").sentence == (
            "Right-side context is never inferred."
        )
        assert "after retrying" not in _line(model, "context.note").sentence


def test_capture_and_failure_notes_do_not_borrow_another_snapshot_or_program() -> None:
    event = _missing_context(_capture(
        "execution_observation",
        content="unavailable",
        left="unavailable",
        right="unavailable",
        quality=ContextQuality(errors=("text_capture_timed_out",)),
    ))
    event = replace(event, resolution_reason="external_keyboard_changed")
    unrelated_capture = replace(
        _captured_context("diagnostics"),
        snapshot_id="another-snapshot",
        source="prefetch",
        errors=("selection.text_pattern_unsupported",),
    )
    later_outcome = DictationContinuity(
        "diagnostics", "exact_seed", "cleared", "attempt_failed:delivery_failed", None, "none",
        program_id="another-program",
    )
    explanation = _explanation(event, unrelated_capture, later_outcome, _outcome("diagnostics"))
    model = explanation.to_gui()
    note = _line(model, "context.note")

    assert "Application UIA text capture timed out." in note.sentence
    assert "text_capture_timed_out" not in note.sentence
    assert "keyboard input occurred since the previous dictation" in note.sentence
    assert "delivery_failed" not in note.sentence
    assert "unsupported" not in note.sentence
    assert _value(model, "context.note", "context.capture_source") == "execution_observation"
    assert note.evidence[0].code == "context.effective_insertion"
    assert "external_keyboard_changed" in explanation.render_concise()


def test_legacy_context_does_not_assume_a_neighboring_capture_was_its_source() -> None:
    event = _effective_context("legacy")
    unrelated = replace(_captured_context("legacy"), source="prefetch", snapshot_id="different")
    model = _explanation(event, unrelated, _outcome("legacy")).to_gui()

    assert _line(model, "context.left").sentence.startswith("Captured from app (source unknown):")


@pytest.mark.parametrize("field", ["program_id", "target_evidence_id"])
def test_mismatched_diagnostics_are_rejected(field: str) -> None:
    with pytest.raises(ValueError, match="another context"):
        replace(
            _effective_context("diagnostics"),
            capture_diagnostics=replace(_capture(), **{field: "wrong"}),
        )


def test_independent_side_failures_keep_full_provider_evidence() -> None:
    before_error = "surrounding_text.before_failed: provider returned no cloned range"
    after_error = "surrounding_text.after_unsupported: provider has no range operation"
    event = _missing_context(_capture(
        left="unavailable",
        right="unavailable",
        quality=ContextQuality(errors=(
            before_error,
            after_error,
            "document.full_text_failed: unrelated document operation",
        )),
    ))
    explanation = _explanation(event, _outcome("diagnostics"))
    model = explanation.to_gui()
    before = _line(model, "context.note").sentence
    after = _line(model, "context.right_note").sentence

    assert "capture failed." in before
    assert "before_failed" not in before
    assert "after_unsupported" not in before
    assert "operation was unsupported." in after
    assert "after_unsupported" not in after
    assert "before_failed" not in after
    assert "Right-side context is never inferred." in after
    assert "document.full_text" not in before + after
    assert before_error in explanation.render_detailed()
    assert after_error in explanation.render_concise()
    assert before_error in _format_event(event)


@pytest.mark.parametrize(
    ("capture", "expected"),
    [
        (_capture(content="unavailable", quality=ContextQuality(errors=("capture_timeout",))),
         "text capture timed out"),
        (_capture(content="unavailable", quality=ContextQuality(errors=("selection.text_pattern_unsupported",))),
         "operation was unsupported"),
        (_capture(content="unavailable", quality=ContextQuality(permission_denied_fields=("selection.text_pattern",))),
         "denied permission"),
        (_capture(left="permission_denied"), "denied permission"),
        (_capture(left="approximate"), "evidence was approximate"),
        (_capture(content="not_requested"), "capture was not requested"),
        (_capture("disabled", content="unavailable"), "capture was disabled"),
        (_capture(content="unavailable", quality=ContextQuality(errors=("uia_preload_unavailable",))),
         "provider was unavailable"),
        (_capture(left="unavailable", quality=ContextQuality(errors=("caret_retry_still_mismatched",))),
         "could not verify the cursor position after retrying"),
        (_capture(content="unavailable", quality=ContextQuality(errors=("capture_changed_during_capture",))),
         "Application context changed during text capture"),
        (_capture(left="unavailable", quality=ContextQuality(errors=("surrounding_text.before_inconsistent",))),
         "Application returned conflicting text or cursor information"),
        (_capture(content="unavailable"), "provider did not report a specific cause"),
        (_capture(left="unavailable"), "not a usable caret-side boundary"),
    ],
)
def test_capture_failure_wording_uses_recorded_evidence(
    capture: InsertionCaptureDiagnostics,
    expected: str,
) -> None:
    event = _missing_context(capture)
    model = _explanation(event, _outcome("diagnostics")).to_gui()

    assert expected in _line(model, "context.note").sentence
    assert "(" not in _line(model, "context.note").sentence
    assert _line(model, "context.left").sentence == "No usable context"


def test_retry_and_previous_action_notes_are_plain_english_with_diagnostics_preserved() -> None:
    errors = (
        "surrounding_text.document_range_failed: provider returned a non-integer endpoint comparison",
        "surrounding_text.document_range_failed_after_retry: provider returned a non-integer endpoint comparison",
        "caret_retry_still_mismatched: trigger=endpoint_comparison_invalid retry_trigger=endpoint_comparison_invalid",
    )
    event = replace(
        _missing_context(_capture(
            left="unavailable",
            right="unavailable",
            quality=ContextQuality(
                errors=errors,
                caret=CaretDiagnostics(
                    source="legacy_selection",
                    contained=False,
                    repair="boundary_text_mismatch",
                    retry_disposition="still_mismatched",
                    retry_yield_applied_ms=25,
                ),
            ),
        )),
        continuity_unavailable_reason="preceding_voice_muffin_effect",
    )
    explanation = _explanation(event, _outcome("diagnostics"))
    model = explanation.to_gui()
    record = build_gui_log_record(explanation, session_generation=1, ordinal=1)
    card = curate_log_card(record)
    context = next(section for section in card.sections if section.section_id == "context")
    before = (
        "No inferred dictation: previous continuity was not retained: "
        "an earlier Voice Muffin action changed the target."
    )
    after = "Right-side context is never inferred."

    assert _line(model, "context.note").sentence == before
    assert _line(model, "context.right_note").sentence == after
    retry_label = "No usable context (retry still mismatched after 25 ms)"
    assert _line(model, "context.left").sentence == retry_label
    assert _line(model, "context.right").sentence == retry_label
    assert context.lines[0].accent_text == retry_label
    assert context.lines[2].accent_text == retry_label
    assert [(line.label, line.sentence) for line in context.lines if line.label.endswith("note")] == [
        ("Before note", before),
        ("After note", after),
    ]
    assert "(" not in before + after
    assert "_" not in before + after
    codes = ",".join(error.partition(":")[0] for error in errors)
    assert _value(model, "context.note", "context.left_capture_codes") == codes
    assert _value(model, "context.right_note", "context.right_capture_codes") == codes
    assert _value(model, "context.note", "context.resolution_reason") == "no_chain"
    for output in (record.concise_text, explanation.render_detailed(), _format_event(event)):
        assert all(error in output for error in errors)
        assert "capture_caret_retry=still_mismatched" in output
        assert "capture_caret_retry_yield_ms=25" in output
        assert "continuity_unavailable_reason=preceding_voice_muffin_effect" in output
        assert "resolution_reason=no_chain" in output
    assert before in record.concise_text
    assert after in record.concise_text


def test_document_timeout_does_not_explain_a_missing_adjacent_boundary() -> None:
    event = _missing_context(_capture(
        left="unavailable",
        quality=ContextQuality(errors=("uia_deadline_expired: document.full_text",)),
    ))
    model = _explanation(event, _outcome("diagnostics")).to_gui()
    note = _line(model, "context.note").sentence

    assert "provider did not report a specific cause" in note
    assert "timed out" not in note


def test_inference_and_deliberately_unused_right_capture_are_distinct() -> None:
    event = replace(
        _missing_context(_capture(left="unavailable")),
        left_context_source="dictation_continuity",
        left_edge="contiguous",
        left_text="retained text",
        resolution_mode="inferred_left",
        resolution_reason="chain_valid",
        continuity_chain_id="chain",
        continuity_source_utterance_id="previous-utterance",
    )
    explanation = _explanation(event, _outcome("diagnostics"))
    model = explanation.to_gui()

    assert _line(model, "context.left").sentence == 'Inferred from last dictation "retained text"'
    assert "No inferred" not in _line(model, "context.note").sentence
    assert "captured but deliberately excluded by the dictation fallback" in _line(model, "context.right_note").sentence
    assert "capture failed" not in _line(model, "context.right_note").sentence
    assert "continuity_source_utterance_id=previous-utterance" in explanation.render_concise()
    card = curate_log_card(build_gui_log_record(explanation, session_generation=1, ordinal=1))
    context = next(section for section in card.sections if section.section_id == "context")
    assert [line.label for line in context.lines] == ["Before", "Before note", "After", "After note"]
    assert context.lines[0].accent_text == "Inferred from last dictation"
    assert context.lines[2].accent_text == "No usable context"


def test_inferred_context_names_the_failed_application_retry_inline() -> None:
    errors = ("caret_retry_still_mismatched: trigger=boundary_text_mismatch",)
    event = replace(
        _missing_context(_capture(
            "prefetch",
            left="unavailable",
            right="unavailable",
            quality=ContextQuality(
                errors=errors,
                caret=CaretDiagnostics(
                    source="legacy_selection",
                    contained=False,
                    repair="boundary_text_mismatch",
                    retry_disposition="still_mismatched",
                    retry_yield_applied_ms=25,
                ),
            ),
        )),
        left_context_source="dictation_continuity",
        left_edge="contiguous",
        left_text="retained text",
        resolution_mode="inferred_left",
        resolution_reason="chain_valid",
        continuity_chain_id="chain",
        continuity_source_utterance_id="previous-utterance",
    )
    model = _explanation(event, _outcome("retry-inferred")).to_gui()

    assert _line(model, "context.left").sentence == (
        "Inferred from last dictation "
        '(app context retry still mismatched after 25 ms) "retained text"'
    )
    assert not _has_line(model, "context.note")
    assert _line(model, "context.right_note").sentence == (
        "Right-side context is never inferred."
    )


def test_valid_empty_capture_is_not_missing_and_has_no_failure_note() -> None:
    event = replace(
        _effective_context("empty"),
        left_text="",
        left_text_length=0,
        left_edge="document_edge",
        capture_diagnostics=_capture(),
    )
    model = _explanation(event, _outcome("empty")).to_gui()

    assert _line(model, "context.left").sentence == 'Captured from app (fresh): [DOC-START]""'
    assert _line(model, "context.right").sentence == 'Captured from app (fresh): ""[DOC-END]'
    assert not _has_line(model, "context.note")
    assert not _has_line(model, "context.right_note")


def test_new_capture_prefixes_keep_panel_bounds_and_exact_copied_text() -> None:
    event = replace(
        _effective_context("bounded"),
        capture_diagnostics=_capture("prefetch"),
        left_text="a" * 150,
        left_text_length=150,
        right_text="b" * 150,
        right_text_length=150,
        left_text_reaches_document_start=False,
        right_text_reaches_document_end=False,
    )
    explanation = _explanation(event, _outcome("bounded"))
    record = build_gui_log_record(explanation, session_generation=1, ordinal=1)
    card = curate_log_card(record)
    context = next(section for section in card.sections if section.section_id == "context")

    assert context.lines[0].emphasis_text == f'"…{"a" * 99}"'
    assert context.lines[1].emphasis_text == f'"{"b" * 99}…"'
    assert context.lines[0].accent_text == "Captured from app (prefetched):"
    assert "a" * 150 in record.concise_text
    assert "b" * 150 in record.concise_text


@pytest.mark.parametrize("password", [True, False, None])
def test_capture_details_obey_explicit_text_policy_not_password_classification(
    password: bool | None,
) -> None:
    snapshot = endpoint_final(app="notepad").endpoint_context
    assert snapshot.focus is not None
    snapshot = replace(snapshot, focus=replace(snapshot.focus, is_password=password))
    detail = "surrounding_text.before_failed: exact provider text with a 'quote' and\nnewline"
    event = replace(
        _missing_context(_capture(left="unavailable", quality=ContextQuality(errors=(detail,)))),
        is_password=password,
    )
    visible = _privacy_safe_runtime_event(
        event, policy=SensitiveDebugPolicy(allow_sensitive_transcript_text=True), snapshot=snapshot
    )
    hidden = _privacy_safe_runtime_event(event, policy=SensitiveDebugPolicy(), snapshot=snapshot)

    assert isinstance(visible, EffectiveInsertionContextResolved)
    assert visible.capture_diagnostics is not None
    assert visible.capture_diagnostics.quality.errors == (detail,)
    assert isinstance(hidden, EffectiveInsertionContextResolved)
    assert hidden.capture_diagnostics is not None
    assert hidden.capture_diagnostics.quality.errors == ("surrounding_text.before_failed",)
    assert hidden.resolution_reason == visible.resolution_reason == "no_chain"
    assert "exact provider text" in _explanation(visible, _outcome("diagnostics")).render_concise()
    assert "exact provider text" not in _explanation(hidden, _outcome("diagnostics")).render_concise()


@pytest.mark.parametrize(
    ("reason", "cause", "expected"),
    [
        ("no_chain", None, "no earlier dictation has established usable continuity"),
        ("no_chain", "preceding_voice_muffin_effect", "previous continuity was not retained"),
        ("preceding_voice_muffin_effect", None, "an earlier Voice Muffin action changed the target"),
        ("no_chain", "attempt_failed:text_delivery_failed", "the previous insertion failed"),
        ("external_keyboard_changed", None, "keyboard input occurred"),
        ("external_mouse_button_changed", None, "mouse-button input occurred"),
        ("external_foreground_changed", None, "foreground window changed"),
        ("focused_element_changed", None, "keyboard focus changed"),
        ("active_window_changed", None, "active window changed"),
        ("monitor_unavailable", None, "input-monitor data was unavailable"),
        ("monitor_terminated", None, "input monitor stopped"),
        ("monitor_counts_unavailable", None, "input-monitor counters were unavailable"),
        ("monitor_failed", None, "input monitor failed"),
        ("selection_unavailable", None, "selection state was unavailable"),
        ("selection_replacement", None, "current selection will be replaced"),
        ("fallback_disabled", None, "continuity fallback is disabled"),
        ("policy_exact", None, "disabled by policy"),
        ("lease_changed_before_state_prepare", "external_keyboard_changed", "keyboard input occurred"),
        ("lease_changed_after_state_prepare", "monitor_terminated", "input monitor stopped"),
    ],
)
def test_inference_resolution_and_original_clear_reason_are_visible(
    reason: str,
    cause: str | None,
    expected: str,
) -> None:
    event = replace(
        _missing_context(_capture(content="unavailable")),
        resolution_reason=reason,
        continuity_unavailable_reason=cause,
    )
    explanation = _explanation(event, _outcome("diagnostics"))
    note = _line(explanation.to_gui(), "context.note").sentence

    assert expected in note
    assert reason not in note
    assert cause is None or cause not in note
    assert "(" not in note
    assert f"resolution_reason={reason}" in _format_event(event)
    assert cause is None or f"continuity_unavailable_reason={cause}" in _format_event(event)
    assert expected in explanation.render_concise()


def test_application_rule_is_not_misreported_as_capture_failure() -> None:
    event = replace(
        _missing_context(replace(_capture(content="unavailable"), app_rule_applied=True)),
        left_context_source="dictation_continuity",
        left_edge="contiguous",
        left_text="previous cell",
        resolution_mode="inferred_left",
        resolution_reason="chain_valid",
    )
    model = _explanation(event, _outcome("diagnostics")).to_gui()

    assert _line(model, "context.note").sentence == "Application rule replaced provider context."


def test_provider_details_are_frozen_from_selected_execution_observation() -> None:
    final = observed_final()
    final = replace(
        final,
        endpoint_context=replace(final.endpoint_context, quality=ContextQuality(errors=("old_endpoint_error",))),
        observation=replace(
            final.observation,
            platform=replace(final.observation.platform, quality=ContextQuality(errors=("new_observation_error",))),
        ),
    )
    context = derive_effective_insertion_context(final)
    capture = context.capture_diagnostics

    assert capture is not None
    assert capture.source == "execution_observation"
    assert capture.snapshot_id == final.observation.parent_context_id
    assert capture.quality.errors == ("new_observation_error",)


def test_endpoint_provenance_and_unrequested_text_are_preserved_in_diagnostics() -> None:
    final = endpoint_final(app="notepad")
    final = replace(final, endpoint_capture=replace(final.endpoint_capture, source="prefetch"))
    context = derive_effective_insertion_context(final)

    assert context.capture_diagnostics is not None
    assert context.capture_diagnostics.source == "prefetch"
    fields = capture_diagnostic_fields(context.capture_diagnostics)
    assert fields["left_capture_status"] == fields["right_capture_status"] == "available"
    groups = final.endpoint_capture.requested_groups - {CaptureGroup.TEXT}
    no_text = build_final_context(
        final.identity,
        final.endpoint_context,
        replace(final.endpoint_capture, requested_groups=groups, obtained_groups=groups),
        had_preceding_effects=False,
    )
    assert isinstance(no_text, EndpointFinalContext)
    fields = capture_diagnostic_fields(derive_effective_insertion_context(no_text).capture_diagnostics)
    assert fields["left_capture_reason"] == fields["right_capture_reason"] == "not_requested"
