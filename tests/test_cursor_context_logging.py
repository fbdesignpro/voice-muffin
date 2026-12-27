# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from tests.test_explanation_m24 import _explanation_from_events
from tests.test_session_quality import (
    RestartQualityProvider,
    bias_cursor_ticket,
    prepare_restart_quality,
    timed_speech_end,
)
from tests.test_session_quality import config as session_config
from voice_muffin.commands import slots
from voice_muffin.commands.loader import load_command_packs
from voice_muffin.commands.model import ActionPlan, CommandMatch, CommandSpec, ResolvedTextTarget
from voice_muffin.commands.resolver import CommandResolver
from voice_muffin.commands.slots import SlotResolutionFailure, TextSlotResolver
from voice_muffin.commands.text_target_diagnostics import TextTargetDiagnostics
from voice_muffin.context.builder import CaptureOutcome
from voice_muffin.context.model import (
    CapabilityReport,
    ContextQuality,
    ContextSnapshot,
    DocumentContext,
    FocusContext,
    SelectionContext,
    SurroundingTextContext,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.core.config import SensitiveDebugPolicy
from voice_muffin.devtools.run_commands import _format_event
from voice_muffin.gui.logs import build_gui_log_record, curate_log_card
from voice_muffin.platform.base import ExecutionResult, PlatformContextSnapshot
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.recognition.model import completed_recognition_ticket
from voice_muffin.recognition.quality import QualityAdapterResult
from voice_muffin.runtime.events import (
    CommandMatched,
    CommandRejected,
    ContextCaptured,
    PlanExecuted,
    QualityRecognitionSuppressed,
    RuntimeEvent,
    TextTargetResolutionObserved,
    UtteranceOutcome,
)
from voice_muffin.runtime.explanation import UtteranceExplanation, project_runtime_event
from voice_muffin.runtime.explanation_gui import quote_gui_text
from voice_muffin.runtime.session import (
    CommandSession,
    _privacy_safe_runtime_event,
    _text_target_resolution_event,
)

ACTIVE = WindowRef("dryrun", "cursor-test-editor")
CAPABILITIES = CapabilityReport(
    can_list_windows=True,
    can_get_focused_element=True,
    can_get_selection_text=True,
    can_get_surrounding_text=True,
    can_get_full_document_text=True,
    can_move_caret_to_text=True,
)


def _snapshot(
    before: str | None = "left target right",
    *,
    after: str = "",
    selected: str = "",
    document: str | None = None,
    quality: ContextQuality = ContextQuality(),
) -> ContextSnapshot:
    return ContextSnapshot(
        snapshot_id="cursor-snapshot",
        windows=WindowCatalog(
            active_window=ACTIVE,
            windows=(WindowInfo(ACTIVE, title="Scratch", is_active=True),),
        ),
        focus=FocusContext(is_editable=True),
        selection=SelectionContext(text=selected, is_collapsed=not selected),
        surrounding_text=(
            None if before is None
            else SurroundingTextContext(before=before, selected=selected, after=after)
        ),
        document=(
            None if document is None
            else DocumentContext(full_text=document, full_text_available=True)
        ),
        capabilities=CAPABILITIES,
        quality=quality,
    )


def _spec(edge: str = "after") -> CommandSpec:
    return next(
        spec for spec in load_command_packs(Path("config/commands")).specs
        if spec.id == f"edit.cursor_{edge}_text"
    )


def _resolver(edge: str = "after") -> CommandResolver:
    return CommandResolver((_spec(edge),), capabilities=CAPABILITIES)


def _platform(snapshot: ContextSnapshot) -> PlatformContextSnapshot:
    return PlatformContextSnapshot(
        windows=snapshot.windows,
        focus=snapshot.focus,
        selection=snapshot.selection,
        surrounding_text=snapshot.surrounding_text,
        document=snapshot.document,
        capabilities=snapshot.capabilities,
        quality=snapshot.quality,
    )


def _observed(diagnostics: TextTargetDiagnostics) -> TextTargetResolutionObserved:
    return TextTargetResolutionObserved(
        "cursor-test", diagnostics, capture_source="fresh", capture_identity_status="matched"
    )


def _rejected_explanation(
    snapshot: ContextSnapshot | None,
    query: str = "missing",
) -> tuple[UtteranceExplanation, TextTargetDiagnostics]:
    resolution = _resolver().resolve(f"cursor after {query}", "cursor-test", snapshot)
    diagnostics = resolution.text_target_diagnostics
    assert diagnostics is not None and resolution.rejection_reason is not None
    return _explanation_from_events(
        _observed(diagnostics),
        CommandRejected(
            "cursor-test",
            f"cursor after {query}",
            resolution.rejection_reason,
            details=resolution.rejection_details,
            command_id=diagnostics.command_id,
            rejected_slot_name="phrase",
            rejected_slot_value=query,
        ),
        UtteranceOutcome(
            "cursor-test", f"cursor after {query}", "rejected", diagnostics.snapshot_id or "",
            primary_failure_reason=resolution.rejection_reason,
        ),
    ), diagnostics


@pytest.mark.parametrize(
    ("snapshot", "reason", "status", "scope", "detail"),
    (
        (None, "context_unavailable", "not_attempted", "none", "snapshot_unavailable"),
        (
            replace(_snapshot(), windows=WindowCatalog()),
            "context_unavailable", "not_attempted", "none", "active_window_unavailable",
        ),
        (_snapshot(None), "context_unavailable", "not_attempted", "none", "text_context_unavailable"),
        (
            _snapshot(None, document="target"),
            "context_unavailable", "not_attempted", "none", "anchor_unavailable",
        ),
        (_snapshot(""), "text_not_found", "not_found", "surrounding", "phrase_not_found"),
        (_snapshot("other"), "text_not_found", "not_found", "surrounding", "phrase_not_found"),
        (
            _snapshot("other", document="other complete document"),
            "text_not_found", "not_found", "document", "phrase_not_found",
        ),
    ),
)
def test_lookup_diagnostics_distinguish_unattempted_empty_and_missing(
    snapshot: ContextSnapshot | None, reason: str, status: str, scope: str, detail: str,
) -> None:
    result = _resolver().resolve("cursor after target", "cursor-test", snapshot)
    evidence = result.text_target_diagnostics
    assert result.rejection_reason == reason
    assert evidence is not None
    assert (evidence.search_status, evidence.search_scope, evidence.detail_code) == (
        status, scope, detail,
    )
    assert evidence.query == "target"
    assert evidence.command_id == "edit.cursor_after_text" and evidence.edge == "after"
    assert evidence.details == result.rejection_details
    if status == "not_attempted":
        assert evidence.segments == ()


def test_empty_normalized_query_is_not_a_completed_search() -> None:
    result, evidence = TextSlotResolver().resolve_with_diagnostics((" \t",), _snapshot())
    assert isinstance(result, SlotResolutionFailure) and result.reason == "text_not_found"
    assert evidence.normalized_query == ""
    assert evidence.search_status == "not_attempted"
    assert evidence.detail_code == "empty_normalized_phrase"


def test_native_lookup_records_source_and_normalization_without_searching_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    original = slots._exact_raw_occurrences

    def count(text: str, normalized: str) -> tuple[slots.NormalizedOccurrence, ...]:
        calls.append(text)
        return original(text, normalized)

    monkeypatch.setattr(slots, "_exact_raw_occurrences", count)
    snapshot = _snapshot("left Straße\t FOO right")
    target, evidence = TextSlotResolver().resolve_with_diagnostics(("STRASSE", "FOO"), snapshot)
    assert isinstance(target, ResolvedTextTarget)
    assert target.text == "Straße\t FOO"
    assert evidence.normalized_query == "strasse foo"
    assert evidence.before.text == "left Straße\t FOO right"
    assert evidence.target_start == target.start_offset
    assert evidence.target_end == target.end_offset
    assert evidence.before.usage == "searched"
    assert calls == ["left Straße\t FOO right"]


def test_document_localization_and_gap_fallback_are_evidence_only() -> None:
    snapshot = _snapshot("local target", document="other local target distant target")
    old = TextSlotResolver().resolve(("target",), snapshot)
    target, evidence = TextSlotResolver().resolve_with_diagnostics(("target",), snapshot)
    assert target == old
    assert evidence.search_scope == "document"
    assert evidence.before.usage == "anchor_only"
    assert evidence.document_text_length == len("other local target distant target")
    assert "distant target" not in repr(evidence)

    ambiguous = _snapshot("repeat", document="repeat target repeat")
    result, evidence = TextSlotResolver().resolve_with_diagnostics(("target",), ambiguous)
    assert isinstance(result, SlotResolutionFailure)
    assert evidence.search_scope == "surrounding" and evidence.search_status == "not_found"

    gapped = replace(
        _snapshot("left", after="right"),
        selection=SelectionContext(text=None, is_collapsed=None),
    )
    result, evidence = TextSlotResolver().resolve_with_diagnostics(("left", "right"), gapped)
    assert isinstance(result, SlotResolutionFailure)
    assert [segment.segment for segment in evidence.segments] == ["before", "after"]
    assert evidence.segments[0].gap_after and evidence.segments[1].gap_before
    assert evidence.before.usage == evidence.after.usage == "searched"


def test_retained_unavailable_and_conflicting_selected_text_are_not_hidden() -> None:
    snapshot = replace(
        _snapshot("retained but unavailable", selected="provider selection", after="target"),
        selection=SelectionContext(text="different selection", is_collapsed=False),
        quality=ContextQuality(unavailable_fields=("surrounding_text.before",)),
    )
    target, evidence = TextSlotResolver().resolve_with_diagnostics(("target",), snapshot)
    assert isinstance(target, ResolvedTextTarget)
    assert evidence.before.text == "retained but unavailable"
    assert evidence.before.status == "unavailable" and evidence.before.usage == "not_searched"
    assert evidence.selected.text == "provider selection"
    assert evidence.selection.text == "different selection"
    assert evidence.selected.usage == "not_searched"
    assert [segment.segment for segment in evidence.segments] == ["after"]


def test_capture_truncation_is_not_a_full_document_search_or_a_preview_limit() -> None:
    snapshot = _snapshot("captured suffix", document="target captured suffix")
    assert snapshot.document is not None and snapshot.surrounding_text is not None
    snapshot = replace(
        snapshot,
        document=replace(snapshot.document, full_text_truncated=True),
        surrounding_text=replace(snapshot.surrounding_text, before_truncated=True),
    )
    explanation, evidence = _rejected_explanation(snapshot, "target")
    assert evidence.search_status == "not_found" and evidence.search_scope == "surrounding"
    assert evidence.document_truncated and evidence.before.truncated
    assert "capture truncated" in explanation.render_gui()
    assert "searched surrounding context" in explanation.render_gui()


@pytest.mark.parametrize("legacy", (False, True))
@pytest.mark.parametrize("raises", (False, True))
def test_custom_resolver_contract_and_errors_are_preserved(legacy: bool, raises: bool) -> None:
    calls: list[tuple[str, ...]] = []

    class CustomResolver:
        def resolve(self, tokens: tuple[str, ...], snapshot: ContextSnapshot) -> SlotResolutionFailure:
            calls.append(tokens)
            if raises:
                raise RuntimeError("provider could not read exact target")
            return SlotResolutionFailure("text_not_found", "custom lookup found no target")

    def legacy_resolver(
        match: CommandMatch, command: CommandSpec, snapshot: ContextSnapshot | None,
    ) -> SlotResolutionFailure:
        assert snapshot is not None
        return CustomResolver().resolve(match.slot_values["phrase"], snapshot)

    resolver = CommandResolver(
        (_spec(),), capabilities=CAPABILITIES,
        context_slot_resolver=legacy_resolver if legacy else CustomResolver(),
    )
    result = resolver.resolve("cursor after target", "cursor-test", _snapshot())
    assert calls == [("target",)]
    assert result.text_target_diagnostics is not None
    evidence = result.text_target_diagnostics
    assert evidence.search_status == ("error" if raises else "unreported")
    assert evidence.search_scope == "unreported"
    assert evidence.detail_code == ("resolver_exception" if raises else "custom_resolver_unreported")
    assert evidence.details == result.rejection_details
    assert result.rejection_reason == ("context_unavailable" if raises else "text_not_found")


@pytest.mark.parametrize("legacy", (False, True))
def test_custom_resolver_success_keeps_its_target_without_inventing_search_evidence(
    legacy: bool,
) -> None:
    snapshot = _snapshot()
    target = TextSlotResolver().resolve(("target",), snapshot)
    assert isinstance(target, ResolvedTextTarget)
    calls: list[tuple[str, ...]] = []

    class CustomResolver:
        def resolve(self, tokens: tuple[str, ...], snapshot: ContextSnapshot) -> ResolvedTextTarget:
            calls.append(tokens)
            return target

    def legacy_resolver(
        match: CommandMatch, command: CommandSpec, snapshot: ContextSnapshot | None,
    ) -> CommandMatch:
        assert snapshot is not None
        resolved = CustomResolver().resolve(match.slot_values["phrase"], snapshot)
        return replace(match, slot_values={**match.slot_values, "phrase": resolved})

    result = CommandResolver(
        (_spec(),), capabilities=CAPABILITIES,
        context_slot_resolver=legacy_resolver if legacy else CustomResolver(),
    ).resolve("cursor after target", "cursor-test", snapshot)
    assert result.plan is not None and result.matches
    assert result.matches[0].slot_values["phrase"] is target
    assert calls == [("target",)]
    assert result.text_target_diagnostics is not None
    assert result.text_target_diagnostics.search_status == "unreported"
    assert result.text_target_diagnostics.search_scope == "unreported"
    assert result.text_target_diagnostics.before.text == "left target right"


@pytest.mark.parametrize("edge", ("before", "after"))
def test_insert_alias_and_custom_command_id_use_semantic_cursor_diagnostics(edge: str) -> None:
    spec = replace(_spec(edge), id=f"custom.cursor_{edge}")
    result = CommandResolver((spec,), capabilities=CAPABILITIES).resolve(
        f"insert {edge} target", "cursor-test", _snapshot()
    )
    assert result.plan is not None and result.text_target_diagnostics is not None
    assert result.text_target_diagnostics.command_id == spec.id
    assert result.text_target_diagnostics.edge == edge
    assert result.text_target_diagnostics.search_status == "matched"


def test_capability_rejection_does_not_call_the_resolver() -> None:
    class NeverCalled:
        def resolve(self, tokens: tuple[str, ...], snapshot: ContextSnapshot) -> SlotResolutionFailure:
            pytest.fail("a capability rejection must not run text lookup")

    result = CommandResolver((_spec(),), context_slot_resolver=NeverCalled()).resolve(
        "cursor after target", "cursor-test", _snapshot()
    )
    assert result.rejection_reason == "unsupported"
    assert result.text_target_diagnostics is not None
    assert result.text_target_diagnostics.detail_code == "capability_unavailable"
    assert result.text_target_diagnostics.search_status == "not_attempted"


@pytest.mark.parametrize("edge", ("before", "after"))
@pytest.mark.parametrize("query", ("target", "missing"))
def test_session_publishes_one_final_lookup_between_match_and_result(
    edge: str, query: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, ...]] = []
    native = TextSlotResolver.resolve_with_diagnostics

    def count(
        self: TextSlotResolver, tokens: tuple[str, ...], snapshot: ContextSnapshot,
    ) -> tuple[ResolvedTextTarget | SlotResolutionFailure, TextTargetDiagnostics]:
        calls.append(tokens)
        return native(self, tokens, snapshot)

    monkeypatch.setattr(TextSlotResolver, "resolve_with_diagnostics", count)
    snapshot = _snapshot()
    backend = DryRunBackend(platform_context=_platform(snapshot), current_foreground_stamp=ACTIVE)
    events: list[RuntimeEvent] = []
    session = CommandSession(session_config(), (_spec(edge),), backend, diagnostic_event_sink=events.append)
    speech = timed_speech_end("cursor-test")
    outcome = session.process_speech_end(
        speech, completed_recognition_ticket(speech.utterance_id, f"cursor {edge} {query}")
    )
    observed = [event for event in events if isinstance(event, TextTargetResolutionObserved)]
    assert len(observed) == 1
    lookup = observed[0]
    captured = next(event for event in events if isinstance(event, ContextCaptured))
    matched = next(event for event in events if isinstance(event, CommandMatched))
    terminal = next(event for event in events if isinstance(event, UtteranceOutcome))
    result = next(event for event in events if isinstance(event, PlanExecuted | CommandRejected))
    assert events.index(matched) < events.index(lookup) < events.index(result) < events.index(terminal)
    assert lookup.diagnostics.snapshot_id == captured.snapshot_id == outcome.snapshot_id
    assert lookup.capture_source == captured.source and lookup.capture_identity_status == "matched"
    assert lookup.diagnostics.query == query and lookup.diagnostics.before.text == "left target right"
    assert calls == [(query,)] and backend.capture_call_count == 1
    assert len(backend.plans) == (1 if query == "target" else 0)
    assert lookup.diagnostics.search_status == ("matched" if query == "target" else "not_found")


@pytest.mark.parametrize("raises", (False, True))
def test_execution_changes_or_errors_do_not_replace_lookup_context(raises: bool) -> None:
    class Backend(DryRunBackend):
        def execute(self, plan: ActionPlan, cancel: threading.Event | None = None) -> ExecutionResult:
            if raises:
                raise RuntimeError("injected execution failure")
            result = super().execute(plan, cancel)
            self.platform_context = _platform(_snapshot("later application text"))
            return result

    backend = Backend(platform_context=_platform(_snapshot()), current_foreground_stamp=ACTIVE)
    events: list[RuntimeEvent] = []
    session = CommandSession(session_config(), (_spec(),), backend, diagnostic_event_sink=events.append)
    speech = timed_speech_end("cursor-test")
    outcome = session.process_speech_end(
        speech, completed_recognition_ticket(speech.utterance_id, "cursor after target")
    )
    lookup = next(event for event in events if isinstance(event, TextTargetResolutionObserved))
    assert outcome.status == ("internal_error" if raises else "success")
    assert lookup.diagnostics.search_status == "matched"
    assert lookup.diagnostics.before.text == "left target right"
    assert backend.capture_call_count == 1


@pytest.mark.parametrize("document", (None, "target is in captured document"))
def test_session_retains_context_on_rejections_before_search(document: str | None) -> None:
    backend = DryRunBackend(
        platform_context=_platform(_snapshot(None, document=document)),
        current_foreground_stamp=ACTIVE,
    )
    events: list[RuntimeEvent] = []
    session = CommandSession(session_config(), (_spec(),), backend, diagnostic_event_sink=events.append)
    speech = timed_speech_end("cursor-test")
    outcome = session.process_speech_end(
        speech, completed_recognition_ticket(speech.utterance_id, "cursor after target")
    )
    lookup = next(event for event in events if isinstance(event, TextTargetResolutionObserved))
    assert outcome.status == "rejected" and outcome.primary_failure_reason == "context_unavailable"
    assert lookup.diagnostics.search_status == "not_attempted"
    assert lookup.diagnostics.detail_code == (
        "text_context_unavailable" if document is None else "anchor_unavailable"
    )
    assert lookup.diagnostics.before.text is None and lookup.diagnostics.before.status == "unavailable"
    assert backend.capture_call_count == 1 and backend.plans == []


def test_disabled_capture_is_explicit_and_does_not_trigger_a_diagnostic_capture() -> None:
    backend = DryRunBackend(platform_context=_platform(_snapshot()), current_foreground_stamp=ACTIVE)
    config = session_config()
    config = replace(config, context=replace(config.context, enabled=False))
    events: list[RuntimeEvent] = []
    session = CommandSession(config, (_spec(),), backend, diagnostic_event_sink=events.append)
    speech = timed_speech_end("cursor-test")
    outcome = session.process_speech_end(
        speech, completed_recognition_ticket(speech.utterance_id, "cursor after target")
    )
    observed = [event for event in events if isinstance(event, TextTargetResolutionObserved)]
    assert outcome.status == "rejected" and len(observed) == 1
    assert observed[0].capture_source == "disabled"
    assert observed[0].capture_identity_status == "matched"
    assert observed[0].diagnostics.search_status == "not_attempted"
    assert "Application context capture was disabled" in _explanation_from_events(*events).render_gui()
    assert backend.capture_call_count == 0 and backend.plans == []


@pytest.mark.parametrize("quality_text", ("player count", "unfindable phrase", None))
def test_final_quality_phrase_and_admission_failure_have_honest_lookup_evidence(
    quality_text: str | None,
) -> None:
    speech = timed_speech_end("cursor-test")
    provider = RestartQualityProvider((
        QualityAdapterResult("success", "wrong whole utterance"),
        QualityAdapterResult("no_text") if quality_text is None
        else QualityAdapterResult("success", quality_text),
    ))
    manager = prepare_restart_quality(speech, provider)
    backend = DryRunBackend(
        platform_context=_platform(_snapshot("alpha player count omega")),
        current_foreground_stamp=ACTIVE,
    )
    events: list[RuntimeEvent] = []
    session = CommandSession(
        session_config(), (_spec("before"),), backend,
        quality_manager=manager, diagnostic_event_sink=events.append,
    )
    try:
        outcome = session.process_speech_end(speech, bias_cursor_ticket(speech))
        lookups = [event for event in events if isinstance(event, TextTargetResolutionObserved)]
        assert len(lookups) == 1
        evidence = lookups[0].diagnostics
        assert evidence.query == quality_text
        assert evidence.before.text == "alpha player count omega"
        assert evidence.search_status == (
            "not_attempted" if quality_text is None
            else "matched" if quality_text == "player count" else "not_found"
        )
        if quality_text is None:
            assert evidence.detail_code == "quality_payload_required"
            assert evidence.segments == () and evidence.query_length == 0
        assert outcome.status == ("success" if quality_text == "player count" else "rejected")
        assert backend.capture_call_count == 1
        record = build_gui_log_record(
            _explanation_from_events(*events), session_generation=1, ordinal=1
        )
        card = curate_log_card(record)
        if quality_text is None:
            assert "query=<not supplied>" in record.concise_text
            assert 'query="unavailable"' not in record.concise_text
        if quality_text == "unfindable phrase":
            quality = next(section for section in card.sections if section.section_id == "quality")
            ids = [line.line_id for line in quality.lines]
            assert ids.index("payload.selected") < ids.index("routing.rejected")
            assert ids.index("routing.rejection_detail") == ids.index("routing.rejected") + 1
    finally:
        assert manager.stop(time.monotonic() + 1)


def test_capture_identity_mismatch_is_not_replaced_with_current_context() -> None:
    resolution = _resolver().resolve("cursor after target", "cursor-test", _snapshot())
    capture = CaptureOutcome(replace(_snapshot("wrong text"), snapshot_id="different"), "prefetch", 0)
    event = _text_target_resolution_event("cursor-test", resolution, capture, None, None)
    assert event is not None
    assert event.capture_source == "unknown" and event.capture_identity_status == "mismatch"
    assert event.diagnostics.before.text == "left target right"
    assert event.diagnostics.snapshot_id == "cursor-snapshot"


@pytest.mark.parametrize("password", (False, True, None))
def test_password_is_observation_only_and_explicit_text_opt_out_is_distinct(
    password: bool | None,
) -> None:
    snapshot = replace(_snapshot(), focus=FocusContext(is_editable=True, is_password=password))
    resolution = _resolver().resolve("cursor after target", "cursor-test", snapshot)
    assert resolution.plan is not None and resolution.text_target_diagnostics is not None
    event = _observed(resolution.text_target_diagnostics)
    shown = _privacy_safe_runtime_event(
        event, policy=SensitiveDebugPolicy(allow_sensitive_transcript_text=True), snapshot=snapshot
    )
    hidden = _privacy_safe_runtime_event(event, policy=SensitiveDebugPolicy(), snapshot=snapshot)
    assert isinstance(shown, TextTargetResolutionObserved)
    assert isinstance(hidden, TextTargetResolutionObserved)
    assert shown.diagnostics.before.text == "left target right"
    assert shown.diagnostics.is_password is password and shown.diagnostics.search_status == "matched"
    assert hidden.diagnostics.before.text is None
    assert hidden.diagnostics.before.status == "available"
    assert hidden.diagnostics.before.length == len("left target right")
    assert hidden.diagnostics.text_omitted
    assert hidden.diagnostics.is_password is password
    assert "left target right" not in _format_event(hidden)
    hidden_copy = _explanation_from_events(
        hidden, UtteranceOutcome("cursor-test", "cursor after target", "success", snapshot.snapshot_id)
    ).render_concise()
    assert "before_text=<omitted by configuration>" in hidden_copy
    assert "before_status=available" in hidden_copy


@pytest.mark.parametrize("text", (
    "", "none", "unavailable", "redacted_or_unavailable", "<redacted, length 7>",
))
def test_card_keeps_available_empty_and_sentinel_like_text(text: str) -> None:
    explanation, _ = _rejected_explanation(_snapshot(text), "not in this context")
    record = build_gui_log_record(explanation, session_generation=1, ordinal=1)
    card = curate_log_card(record)
    before = next(line for section in card.sections for line in section.lines
                  if line.line_id == "context.text_target.before")
    assert quote_gui_text(text) in before.sentence
    assert before.accent_text == "Captured from app (fresh):"
    assert f"before_text={json.dumps(text)}" in record.concise_text


def test_card_shows_unavailable_context_and_specific_cause_without_insertion_event() -> None:
    snapshot = _snapshot(None, quality=ContextQuality(
        unavailable_fields=("surrounding_text",), errors=("uia_timeout: read-before",),
    ))
    explanation, evidence = _rejected_explanation(snapshot)
    record = build_gui_log_record(explanation, session_generation=1, ordinal=1)
    card = curate_log_card(record)
    lines = {line.line_id: line for section in card.sections for line in section.lines}
    assert "uia_timeout: read-before" in record.concise_text
    assert "no usable text context" in lines["routing.rejection_detail"].sentence.lower()
    assert lines["context.text_target.before"].sentence.startswith("Unavailable")
    assert "Search not attempted" in lines["context.text_target.search"].sentence
    # The panel keeps a summarized code; Copy retains the exact provider detail.
    note = lines["context.text_target.note"].sentence
    assert "Capture diagnostics: uia_timeout" in note and "read-before" not in note
    assert "context.left" not in lines and "context.right" not in lines
    assert evidence.search_status == "not_attempted"
    assert all(not line_id.startswith("integrity.raw.") for line_id in lines)


def test_card_explains_context_proven_quality_leading_to_repair() -> None:
    resolution = _resolver().resolve("cursor after target", "cursor-test", _snapshot())
    evidence = resolution.text_target_diagnostics
    assert evidence is not None
    repaired = replace(
        evidence,
        detail_code="matched_after_quality_leading_to_repair",
        details=(
            "the exact high-accuracy target was absent; the otherwise identical "
            "fast target matched after removing one leading 'to'"
        ),
    )
    explanation = _explanation_from_events(
        _observed(repaired),
        UtteranceOutcome("cursor-test", "cursor after target", "success", "cursor-snapshot"),
    )

    lines = {
        line.line_id: line
        for section in explanation.to_gui().sections
        for line in section.lines
    }

    assert '"target" matched' in lines["context.text_target.search"].sentence
    assert "leading ‘to’ from high-accuracy recognition" in (
        lines["context.text_target.note"].sentence
    )


def test_card_clips_all_three_previews_but_copy_and_json_keep_exact_capture() -> None:
    before, selected, after = "before  " * 45, "selected " * 35, "after " * 55
    explanation, evidence = _rejected_explanation(_snapshot(before, selected=selected, after=after))
    record = build_gui_log_record(explanation, session_generation=1, ordinal=1)
    card = curate_log_card(record)
    lines = {line.line_id: line for section in card.sections for line in section.lines}
    assert quote_gui_text("…" + before[-99:]) in lines["context.text_target.before"].sentence
    assert quote_gui_text(selected[:99] + "…") in lines["context.text_target.selection"].sentence
    assert quote_gui_text(after[:99] + "…") in lines["context.text_target.after"].sentence
    for name, text in (("before", before), ("selected", selected), ("after", after)):
        assert f"{name}_text={json.dumps(text)}" in record.concise_text
        assert text in explanation.render_detailed()
        assert text in explanation.to_json()
    assert evidence.before.text == before and not evidence.before.truncated


def test_miss_wording_is_scope_limited_and_unavailable_literal_query_is_quoted() -> None:
    explanation, _ = _rejected_explanation(_snapshot("other text"), "unavailable")
    lines = {line.line_id: line for section in explanation.to_gui().sections for line in section.lines}
    assert lines["routing.rejected"].sentence.endswith(': "unavailable"')
    assert "searched surrounding context" in lines["routing.rejected"].sentence
    assert '"unavailable" was not found' in lines["context.text_target.search"].sentence
    assert "whole document" not in explanation.render_gui()


def test_raw_event_keeps_exact_text_and_the_distinct_failure_fields() -> None:
    explanation, evidence = _rejected_explanation(_snapshot('exact "text"\nnext\tline'))
    raw = _format_event(_observed(evidence))
    assert "text_target_resolution command_id=edit.cursor_after_text" in raw
    assert "search_status=not_found search_scope=surrounding detail_code=phrase_not_found" in raw
    assert "before_text=" + repr('exact "text"\nnext\tline') in raw
    assert 'exact \\"text\\"\\nnext\\tline' in explanation.render_concise()


def test_late_quality_evidence_cannot_replace_the_completed_lookup() -> None:
    explanation, _ = _rejected_explanation(_snapshot("original context"), "original query")
    late = QualityRecognitionSuppressed(
        "cursor-test", "quality-session", "provider", "model", "whole_utterance",
        "success", 2.0, 1.0, 5.0,
    )
    revised = replace(
        explanation,
        entries=explanation.entries + project_runtime_event(
            late, sequence_start=len(explanation.entries), late=True
        ),
        revision=explanation.revision + 1,
    )
    before = next(section for section in explanation.to_gui().sections if section.section_id == "context")
    after = next(section for section in revised.to_gui().sections if section.section_id == "context")
    assert before == after


def test_old_record_does_not_gain_invented_matching_context_or_reason_row() -> None:
    explanation = _explanation_from_events(
        CommandRejected("old", "cursor after target", "context_unavailable", details="old detail"),
        UtteranceOutcome("old", "cursor after target", "rejected", "old-snapshot"),
    )
    ids = {line.line_id for section in explanation.to_gui().sections for line in section.lines}
    assert not any(line_id.startswith("context.text_target.") for line_id in ids)
    assert "routing.rejection_detail" not in ids
