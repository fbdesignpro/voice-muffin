# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from dataclasses import replace

import pytest

from tests.test_explanation_m24 import _explanation_from_events
from tests.test_phonetic_selection import lookup, snapshot
from voice_muffin.commands.model import (
    ResolvedTextTarget,
    ResolvedWindowTarget,
    TextTargetSignature,
)
from voice_muffin.commands.text_target_diagnostics import capture_text_target_diagnostics
from voice_muffin.context.model import ContextSnapshot, FocusContext, WindowRef
from voice_muffin.core.config import DebugConfig, SensitiveDebugPolicy
from voice_muffin.gui.logs import build_gui_log_record
from voice_muffin.phonetics.matching import PhoneticCandidate, PhoneticEvidence
from voice_muffin.recognition.model import RecognitionTextTrace
from voice_muffin.runtime.events import (
    PlanExecuted,
    TextTargetResolutionObserved,
    UtteranceOutcome,
    UtteranceRecognized,
)
from voice_muffin.runtime.session import _privacy_safe_runtime_event, _privacy_safe_slot_value


@pytest.mark.parametrize("opt_out", [False, True])
def test_phonetic_evidence_survives_actual_copy_rendering(opt_out: bool) -> None:
    phones = ("ɹ", "aɪ", "t")
    evidence = replace(
        capture_text_target_diagnostics(None, "right"), search_status="matched",
        match_strategy="phonetic", phonetic=PhoneticEvidence(
            "matched", query_phones=phones, backend="fixture", error="",
            best_score=1.0, candidates_scored=2,
            shortlist=(PhoneticCandidate(0, 0, 5, "write", phones, 1.0),),
        ),
    )
    event = _privacy_safe_runtime_event(
        TextTargetResolutionObserved("copy", evidence),
        policy=SensitiveDebugPolicy(allow_sensitive_transcript_text=not opt_out), snapshot=None,
    )
    explanation = _explanation_from_events(event, UtteranceOutcome("copy", "", "success", None))
    record = build_gui_log_record(explanation, session_generation=1, ordinal=1)
    assert record.copy_text is not None and "Detailed evidence" in record.copy_text
    for text in (record.concise_text, record.copy_text):
        if opt_out:
            assert "phonetic_text=<omitted by configuration>" in text
            assert "phonetic_query_phones=<omitted by configuration>" in text
            assert "ɹ" not in text and "write" not in text
        else:
            assert 'phonetic_text="write"' in text
            assert 'phonetic_query_phones="ɹ|aɪ|t"' in text
            assert 'phonetic_error=""' in text
            assert "phonetic_shortlist=<unavailable>" not in text
            assert "phonetic_text=<unavailable>" not in text
            assert "before_text=<unavailable>" in text  # No capture was supplied in this fixture.


@pytest.mark.parametrize("password", [False, True, None])
@pytest.mark.parametrize("have_snapshot", [False, True])
def test_default_local_evidence_does_not_depend_on_focus_or_snapshot(password, have_snapshot) -> None:
    context = ContextSnapshot(focus=FocusContext(is_password=password)) if have_snapshot else None
    trace = RecognitionTextTrace("  right  ", "right", "right", ())
    event = UtteranceRecognized("copy", "right", 2.0, text_trace=trace,
                                detail="exact decoder evidence", model_options=(("beam", "4"),))
    visible = _privacy_safe_runtime_event(event, policy=DebugConfig().sensitive_policy, snapshot=context)
    assert visible.text == "right"
    assert visible.text_trace == trace
    assert visible.detail == event.detail
    assert visible.model_options == event.model_options
    explanation = _explanation_from_events(visible, UtteranceOutcome("copy", "Right", "success", None))
    copy = build_gui_log_record(explanation, session_generation=1, ordinal=1).copy_text
    assert copy is not None and "exact decoder evidence" in copy and "beam" in copy


def test_copy_keeps_backend_failure_details_and_diagnostic_timings() -> None:
    policy = DebugConfig().sensitive_policy
    recognized = _privacy_safe_runtime_event(UtteranceRecognized("copy", "right", 12.5),
                                              policy=policy, snapshot=None)
    executed = _privacy_safe_runtime_event(PlanExecuted(
        "copy", "edit.cursor_after_text", "precondition_failed", "move caret", 1.0, 3.0,
        details="expected='write' observed='changed' stage=signature",
    ), policy=policy, snapshot=None)
    explanation = _explanation_from_events(
        recognized, executed, UtteranceOutcome("copy", "right", "rejected", None),
    )
    record = build_gui_log_record(explanation, session_generation=1, ordinal=1)
    assert record.copy_text is not None
    assert "expected='write' observed='changed' stage=signature" in record.copy_text
    assert "decode_ms=12.5" in record.copy_text


@pytest.mark.parametrize("expose", [False, True])
def test_slot_evidence_preserves_actual_text_with_an_explicit_optout(expose: bool) -> None:
    policy = SensitiveDebugPolicy(allow_sensitive_transcript_text=expose)
    phrase = _privacy_safe_slot_value(("right", "now"), policy=policy, snapshot=None)
    target = ResolvedTextTarget(
        text="write", source="surrounding", start_offset=5, end_offset=10,
        context_before="left ", context_after=" next",
        occurrence_index=0, total_occurrences=1, focus_ref=None,
        signature=TextTargetSignature("left write next", "left write next", 5, 10),
    )
    rendered = _privacy_safe_slot_value(target, policy=policy, snapshot=None)
    window = _privacy_safe_slot_value(ResolvedWindowTarget(
        WindowRef("test", "editor"), "Project notes", "Notepad", 100, ("notes",),
    ), policy=policy, snapshot=None)
    if expose:
        assert phrase == ("right", "now")
        assert rendered["target_text"] == "write"
        assert rendered["signature_raw_text"] == "left write next"
        assert window["title"] == "Project notes"
    else:
        assert phrase[0] == "redacted_token_sequence"
        assert "target_text" not in rendered and "title" not in window


@pytest.mark.parametrize("opt_out", [False, True])
def test_copy_hides_low_similarity_rows_and_keeps_threshold_boundary(opt_out: bool) -> None:
    context = snapshot("other border their          ")
    target, evidence = lookup("there", context, words={
        "there": ("ð", "ɛɹ"), "their": ("ð", "ɛɹ"), "border": ("ð", "x"),
        "other": ("a", "b", "c", "d"),
    })
    assert target is not None and target.text == "their"
    candidates = evidence.phonetic.candidates
    assert evidence.phonetic.candidates_scored == len(candidates)
    assert [row.text for row in candidates] == ["other", "border", "their"]
    assert candidates[0].score == 0 and candidates[0].disposition == "below_threshold"
    assert candidates[1].score == .5 and candidates[1].disposition == "below_threshold"
    assert candidates[2].score == 1 and candidates[2].phone_edit_distance == 0
    assert candidates[2].caret_distance_chars == 10 and candidates[2].disposition == "selected"
    visible = _privacy_safe_runtime_event(
        TextTargetResolutionObserved("copy", evidence),
        policy=SensitiveDebugPolicy(allow_sensitive_transcript_text=not opt_out), snapshot=context,
    )
    explanation = _explanation_from_events(visible, UtteranceOutcome("copy", "", "success", None))
    record = build_gui_log_record(explanation, session_generation=1, ordinal=1)
    assert record.copy_text is not None
    for text in (record.concise_text, record.copy_text):
        assert "phonetic_shortlist=" not in text and "phonetic_candidates=" not in text
        if opt_out:
            assert "Phonetic comparison: <omitted by configuration>" in text
            assert "their" not in text and "other" not in text and "border" not in text
        else:
            assert "Phone edits" in text and "Caret gap (chars)" in text
            assert "Rows: candidate comparisons with similarity >= 0.5" in text
            assert not any('"other"' in line and " | " in line for line in text.splitlines())
            rejected = next(line for line in text.splitlines() if '"border"' in line and " | " in line)
            selected = next(line for line in text.splitlines() if '"their"' in line and "SELECTED" in line)
            assert "below minimum similarity" in rejected and "ð x" in rejected and "0.5" in rejected
            assert "ð ɛɹ" in selected and "10" in selected
            assert 'Final decision: matched: "their"' in text
