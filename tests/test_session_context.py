# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from tests.test_dictation_context import _run as _run_continuity
from tests.test_dictation_context import _session as _continuity_session
from tests.test_dictation_context import _sheets_session
from voice_muffin.commands.loader import load_pack_file
from voice_muffin.commands.model import (
    ActivateWindowStep,
    Chord,
    CommandMatch,
    CommandSpec,
    ContextCondition,
    KeyStep,
    OpActivateWindow,
    OpMouseWheel,
    ResolvedWindowTarget,
    SetMicStateStep,
    SlotSpec,
    TextStep,
)
from voice_muffin.commands.resolver import (
    REJECTION_DETAILS_MAX_CHARS,
    REJECTION_DETAILS_TRUNCATION_SUFFIX,
    SlotResolutionFailure,
)
from voice_muffin.context.app_rules import DOCS_DEGRADED_HINT_ID
from voice_muffin.context.capture_service import CaptureServiceState
from voice_muffin.context.generation import EnvironmentGenerationCounter
from voice_muffin.context.model import (
    CapabilityReport,
    CaretDiagnostics,
    ContextQuality,
    DocumentContext,
    SurroundingTextContext,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.context.state_store import StateSnapshot, StateStore
from voice_muffin.core.config import (
    AppConfig,
    AudioConfig,
    ContextConfig,
    ContextStatusConfig,
    DebugConfig,
    EndpointingConfig,
)
from voice_muffin.core.events import (
    AudioChunk,
    AudioFormat,
    HangoverStarted,
    SpeechEnd,
    SpeechFrame,
    SpeechStart,
)
from voice_muffin.devtools.run_commands import _format_event
from voice_muffin.platform.base import (
    BackendInfo,
    CaptureGroup,
    CaptureRequest,
    EffectEvidence,
    ExecutionResult,
    PlatformContextSnapshot,
)
from voice_muffin.platform.dryrun import DryRunBackend, FakeInvalidationSource
from voice_muffin.recognition.model import (
    AdapterFinalResult,
    RecognitionTicket,
    RecognizerProfile,
    completed_recognition_ticket,
)
from voice_muffin.runtime.events import (
    CommandMatched,
    CommandProgramOutcome,
    CommandRejected,
    ContextCaptured,
    ContextStatusChanged,
    ExecutionObservationCaptured,
    MicStateChanged,
    PlanExecuted,
    PlanOutcome,
    UtteranceOutcome,
    UtteranceRecognized,
    UtteranceTimingLedger,
)
from voice_muffin.runtime.session import (
    CommandSession,
    PendingUtteranceCounter,
    SessionAlreadyStarted,
    SessionStartCancelled,
    SessionState,
)


def test_transaction_emits_context_first_and_commits_one_complete_success() -> None:
    backend = DryRunBackend()
    session = make_session(backend=backend, texts=["up"], specs=(up_spec(),))

    outcome = session.process_speech_end(speech_end("utt-1"))

    events = drain_events(session)
    assert [type(event) for event in events] == [
        ContextCaptured,
        ContextStatusChanged,
        UtteranceRecognized,
        CommandMatched,
        PlanExecuted,
        UtteranceTimingLedger,
        UtteranceOutcome,
    ]
    captured = events[0]
    assert isinstance(captured, ContextCaptured)
    assert captured.source == "fresh"
    assert captured.voice_muffin_state_epoch == 0
    assert captured.environment_generation == 0
    assert captured.obtained_groups == captured.requested_groups

    state = session.state_store.snapshot()
    assert outcome.status == "success"
    assert state.voice_muffin_state_epoch == 1
    prior_utterance = state.voice_muffin.prior_utterance
    assert prior_utterance.utterance_id == outcome.utterance_id
    assert prior_utterance.status == outcome.status
    assert prior_utterance.text == ""
    assert prior_utterance.text_length == len(outcome.text)
    assert state.voice_muffin.prior_command.command_id == "nav.up"
    assert state.voice_muffin.prior_command.status == "success"
    assert state.voice_muffin.recent_actions == (
        PlanOutcome("utt-1:nav.up", "nav.up", "success", 3, 3, "success"),
    )
    assert session.coordinator.diagnostics().last_transaction is not None
    assert session.coordinator.diagnostics().last_transaction.utterance_id == "utt-1"
    assert outcome.snapshot_id == captured.snapshot_id
    assert backend.plans[0].preconditions.expected_active_window is not None
    assert len(backend.window_comparisons) == 1


@pytest.mark.parametrize("direction", ["up", "down"])
def test_wheel_session_attaches_window_guard_and_preserves_count_in_diagnostics(
    direction: Any,
) -> None:
    loaded = load_pack_file("config/commands/core.navigation.yaml")
    assert not loaded.has_errors, loaded.diagnostics
    spec = next(spec for spec in loaded.specs if spec.id == f"core.navigation.wheel_{direction}")
    notches = spec.slots["n"].default
    backend = DryRunBackend()
    session = make_session(backend=backend, texts=[f"wheel {direction}"], specs=(spec,))

    outcome = session.process_speech_end(speech_end("wheel-utterance"))
    events = drain_events(session)

    assert outcome.status == "success"
    assert backend.ops == [OpMouseWheel(direction, notches)]
    assert backend.plans[0].preconditions.expected_active_window == (
        backend.platform_context.windows.active_window
    )
    assert len(backend.window_comparisons) == 1
    matched = next(event for event in events if isinstance(event, CommandMatched))
    executed = next(event for event in events if isinstance(event, PlanExecuted))
    assert events.index(matched) < events.index(executed)
    assert matched.slot_values == {"n": notches}
    assert executed.ops_summary == f"mouse_wheel(direction={direction}, notches={notches})"
    assert (executed.platform_ops_executed, executed.platform_ops_total) == (1, 1)
    assert f"command={spec.id}" in _format_event(matched)
    assert f"slots={{'n': {notches}}}" in _format_event(matched)
    assert f"ops={executed.ops_summary} effects=1/1 evidence=not_applicable" in (
        _format_event(executed)
    )


@pytest.mark.parametrize("direction", ["up", "down"])
def test_scroll_session_targets_the_execution_time_foreground_without_a_capture_guard(
    direction: Any,
) -> None:
    loaded = load_pack_file("config/commands/core.navigation.yaml")
    assert not loaded.has_errors, loaded.diagnostics
    spec = next(spec for spec in loaded.specs if spec.id == f"core.navigation.scroll_{direction}")
    notches = spec.slots["n"].default
    backend = DryRunBackend()
    session = make_session(backend=backend, texts=[f"scroll {direction}"], specs=(spec,))

    outcome = session.process_speech_end(speech_end("scroll-utterance"))
    events = drain_events(session)

    assert outcome.status == "success"
    assert backend.ops == [OpMouseWheel(direction, notches, "active_window_center")]
    assert backend.plans[0].preconditions.expected_active_window is None
    assert backend.window_comparisons == []
    executed = next(event for event in events if isinstance(event, PlanExecuted))
    assert executed.ops_summary == (
        f"mouse_wheel(direction={direction}, notches={notches}, "
        "pointer_target=active_window_center)"
    )
    assert (executed.platform_ops_executed, executed.platform_ops_total) == (1, 1)


def test_docs_degraded_capture_hint_reaches_context_event() -> None:
    docs_ref = WindowRef("dryrun", "docs-window")
    info = WindowInfo(
        ref=docs_ref,
        title="Notes - Google Docs - Google Chrome",
        app_name="chrome",
        is_active=True,
        is_visible=True,
        z_order=0,
    )
    docs_context = replace(
        DryRunBackend().platform_context,
        windows=WindowCatalog(active_window=docs_ref, windows=(info,)),
        document=DocumentContext(
            full_text="Document content\n￼\n￼\nBanner hidden \n￼",
            full_text_available=True,
        ),
        surrounding_text=SurroundingTextContext(before="Banner hidden "),
    )
    backend = DryRunBackend(
        platform_context=docs_context,
        current_foreground_stamp=docs_ref,
    )
    session = make_session(backend=backend, texts=["up"], specs=(up_spec(),))

    session.process_speech_end(speech_end("docs-utt"))

    events = drain_events(session)
    captured = events[0]
    assert isinstance(captured, ContextCaptured)
    assert [hint.id for hint in captured.hints] == [DOCS_DEGRADED_HINT_ID]
    assert "document" in captured.unavailable_fields
    assert "surrounding_text" in captured.unavailable_fields


@pytest.mark.parametrize("selected", [False, True])
def test_no_plan_matrix_rows_commit_without_appending_plan_history(selected: bool) -> None:
    if selected:
        spec = replace(up_spec(), active=False, inactive_reason="not available")
        text = "up"
    else:
        spec = up_spec()
        text = "nothing"
    session = make_session(backend=DryRunBackend(), texts=[text], specs=(spec,))

    outcome = session.process_speech_end(speech_end("no-plan"))

    state = session.state_store.snapshot()
    assert state.voice_muffin_state_epoch == 1
    if selected:
        assert state.voice_muffin.recent_actions == ()
        assert outcome.status == "rejected"
        assert state.voice_muffin.prior_command.command_id == "nav.up"
        assert state.voice_muffin.prior_command.status == "not available"
    else:
        assert outcome.status == "unsupported"
        history = state.voice_muffin.recent_actions
        assert len(history) == 1
        assert isinstance(history[0], CommandProgramOutcome)
        assert history[0].failure_reason == "mixed_text_consumer_unavailable"
        assert state.voice_muffin.prior_command == history[0]


def test_context_disabled_still_freezes_context_and_preserves_unconditioned_execution() -> None:
    backend = ExecuteOnlyBackend()
    context = replace(ContextConfig(), enabled=False)
    session = make_session(
        backend=backend,
        texts=["up"],
        specs=(up_spec(),),
        context=context,
    )

    outcome = session.process_speech_end(speech_end("disabled"))

    events = drain_events(session)
    captured = events[0]
    assert isinstance(captured, ContextCaptured)
    assert captured.source == "disabled"
    assert captured.errors == ("context_disabled",)
    assert outcome.status == "success"
    assert backend.plans and backend.plans[0].preconditions.expected_active_window is None
    assert session.state_store.snapshot().voice_muffin_state_epoch == 1


def test_context_error_details_are_diagnostic_only() -> None:
    detail = (
        "surrounding_text.document_range_failed: "
        "selection falls outside the focused document range"
    )
    base = DryRunBackend()
    backend = DryRunBackend(
        platform_context=replace(
            base.platform_context,
            quality=ContextQuality(errors=(detail,)),
        )
    )
    diagnostic_events: list[Any] = []
    session = make_session(
        backend=backend,
        texts=["up"],
        specs=(up_spec(),),
        diagnostic_event_sink=diagnostic_events.append,
    )

    session.process_speech_end(speech_end("context-error-details"))

    public = next(
        event
        for event in drain_events(session)
        if isinstance(event, ContextCaptured)
    )
    diagnostic = next(
        event
        for event in diagnostic_events
        if isinstance(event, ContextCaptured)
    )
    assert public.errors == ("surrounding_text.document_range_failed",)
    assert public.error_details == ()
    assert diagnostic.errors == public.errors
    assert diagnostic.error_details == (detail,)


def test_context_event_carries_caret_diagnostics_on_both_sinks() -> None:
    caret = CaretDiagnostics(
        source="legacy_selection",
        contained=False,
        repair="boundary_text_mismatch",
        retry_disposition="still_mismatched",
        retry_yield_applied_ms=10,
    )
    base = DryRunBackend()
    backend = DryRunBackend(
        platform_context=replace(
            base.platform_context,
            quality=ContextQuality(caret=caret),
        )
    )
    diagnostic_events: list[Any] = []
    session = make_session(
        backend=backend,
        texts=["up"],
        specs=(up_spec(),),
        diagnostic_event_sink=diagnostic_events.append,
    )

    session.process_speech_end(speech_end("caret-diagnostics"))

    public = next(
        event
        for event in drain_events(session)
        if isinstance(event, ContextCaptured)
    )
    diagnostic = next(
        event
        for event in diagnostic_events
        if isinstance(event, ContextCaptured)
    )
    # Typed caret evidence is categorical only; it survives the public
    # error_details strip untouched.
    assert public.caret == caret
    assert diagnostic.caret == caret


def test_session_resolves_conditions_against_the_transaction_snapshot() -> None:
    conditioned = CommandSpec(
        id="app.dryrun",
        spoken_patterns=("contextual",),
        slots={},
        steps=(TextStep("matched"),),
        conditions=(ContextCondition("app", "DRYRUN"),),
    )
    backend = DryRunBackend()
    session = make_session(backend=backend, texts=["contextual"], specs=(conditioned,))

    outcome = session.process_speech_end(speech_end("condition-match"))

    events = drain_events(session)
    assert outcome.status == "success"
    assert [type(event) for event in events] == [
        ContextCaptured,
        ContextStatusChanged,
        UtteranceRecognized,
        CommandMatched,
        PlanExecuted,
        UtteranceTimingLedger,
        UtteranceOutcome,
    ]
    assert events[3].command_id == "app.dryrun"
    assert backend.ops


def test_session_emits_condition_rejection_with_filtered_command_ids() -> None:
    conditioned = CommandSpec(
        id="app.notepad_save",
        spoken_patterns=("save it",),
        slots={},
        steps=(TextStep("save"),),
        conditions=(ContextCondition("app", "notepad"),),
    )
    session = make_session(
        backend=DryRunBackend(),
        texts=["save it"],
        specs=(conditioned,),
    )

    outcome = session.process_speech_end(speech_end("condition-reject"))

    events = drain_events(session)
    assert outcome.status == "rejected"
    assert [type(event) for event in events] == [
        ContextCaptured,
        ContextStatusChanged,
        UtteranceRecognized,
        CommandRejected,
        UtteranceTimingLedger,
        UtteranceOutcome,
    ]
    rejected = events[3]
    assert isinstance(rejected, CommandRejected)
    assert rejected.utterance_id == "condition-reject"
    assert rejected.text == "save it"
    assert rejected.text_length == len("save it")
    assert rejected.reason == "conditions_not_met"
    assert rejected.filtered_command_ids == ("app.notepad_save",)
    assert session.state_store.snapshot().voice_muffin.prior_command is None


def test_capture_failure_degrades_but_does_not_block_unconditioned_command() -> None:
    backend = CaptureFailingBackend()
    session = make_session(backend=backend, texts=["up"], specs=(up_spec(),))

    outcome = session.process_speech_end(speech_end("degraded"))

    captured = drain_events(session)[0]
    assert isinstance(captured, ContextCaptured)
    assert captured.source == "degraded"
    assert outcome.status == "success"
    assert backend.ops
    assert backend.plans[0].preconditions.expected_active_window is None
    assert backend.window_comparisons == []


def test_unreliable_active_window_omits_best_effort_precondition() -> None:
    base = DryRunBackend()
    platform = replace(base.platform_context, windows=WindowCatalog())
    backend = DryRunBackend(
        platform_context=platform,
        current_foreground_stamp=WindowRef("dryrun", "different"),
    )
    session = make_session(backend=backend, texts=["up"], specs=(up_spec(),))

    outcome = session.process_speech_end(speech_end("missing-window"))

    assert outcome.status == "success"
    assert backend.plans[0].preconditions.expected_active_window is None
    assert backend.window_comparisons == []


def test_command_opt_out_omits_precondition_even_with_reliable_window() -> None:
    backend = DryRunBackend(
        current_foreground_stamp=WindowRef("dryrun", "different")
    )
    spec = replace(up_spec(), window_precondition=False)
    session = make_session(backend=backend, texts=["up"], specs=(spec,))

    outcome = session.process_speech_end(speech_end("opt-out"))

    assert outcome.status == "success"
    assert backend.plans[0].preconditions.expected_active_window is None
    assert backend.window_comparisons == []


def test_desugared_variant_opt_out_suppresses_window_precondition(tmp_path: Path) -> None:
    pack = tmp_path / "variants.yaml"
    pack.write_text(
        """
schema_version: 1
category:
  id: test_1
  label: Test 1
commands:
  global.variant:
    spoken: ["global variant"]
    window_precondition: false
    variants:
      - when: { app: dryrun }
        do: [{ text: matched }]
      - do: [{ text: fallback }]
""",
        encoding="utf-8",
    )
    loaded = load_pack_file(pack)
    assert not loaded.has_errors
    backend = DryRunBackend(current_foreground_stamp=WindowRef("dryrun", "different"))
    session = make_session(
        backend=backend,
        texts=["global variant"],
        specs=loaded.specs,
    )

    outcome = session.process_speech_end(speech_end("variant-opt-out"))

    assert outcome.status == "success"
    assert backend.plans[0].preconditions.expected_active_window is None
    assert backend.window_comparisons == []


def test_preflight_mismatch_sends_zero_input_and_blocks_mixed_internal_change() -> None:
    backend = DryRunBackend(
        current_foreground_stamp=WindowRef("dryrun", "different")
    )
    mixed = CommandSpec(
        id="mixed.sleep",
        spoken_patterns=("type and sleep",),
        slots={},
        steps=(TextStep("hello"), SetMicStateStep("asleep")),
        auto_release=False,
    )
    session = make_session(backend=backend, texts=["type and sleep"], specs=(mixed,))

    outcome = session.process_speech_end(speech_end("mixed"))

    state = session.state_store.snapshot()
    assert outcome.status == "precondition_failed"
    assert backend.ops == []
    assert len(backend.window_comparisons) == 1
    assert state.voice_muffin.mic_state == "awake"
    assert state.voice_muffin.recent_actions == (
        PlanOutcome(
            "mixed:mixed.sleep",
            "mixed.sleep",
            "precondition_failed",
            1,
            0,
            "precondition_failed",
        ),
    )
    assert not any(isinstance(event, MicStateChanged) for event in drain_events(session))


def test_matching_mixed_plan_runs_platform_first_then_commits_internal_state() -> None:
    backend = DryRunBackend()
    mixed = CommandSpec(
        id="mixed.sleep",
        spoken_patterns=("type and sleep",),
        slots={},
        steps=(TextStep("hello"), SetMicStateStep("asleep")),
        auto_release=False,
    )
    session = make_session(backend=backend, texts=["type and sleep"], specs=(mixed,))

    outcome = session.process_speech_end(speech_end("mixed-success"))

    assert outcome.status == "success"
    assert session.mic_state == "asleep"
    assert len(backend.ops) == 1
    events = drain_events(session)
    assert any(
        event == MicStateChanged("awake", "asleep", "mixed-success") for event in events
    )


def test_internal_only_success_never_calls_backend_and_updates_store_atomically() -> None:
    backend = DryRunBackend()
    session = make_session(backend=backend, texts=["go to sleep"], specs=(sleep_spec(),))

    outcome = session.process_speech_end(speech_end("sleep"))

    state = session.state_store.snapshot()
    assert outcome.status == "success"
    assert backend.plans == []
    assert state.voice_muffin.mic_state == "asleep"
    history = state.voice_muffin.recent_actions
    assert history == (
        PlanOutcome("sleep:meta.sleep", "meta.sleep", "success", 0, 0, "success"),
    )


def test_partial_platform_error_is_historicized_and_does_not_apply_internal_state() -> None:
    backend = PartialFailureBackend()
    mixed = CommandSpec(
        id="mixed.partial",
        spoken_patterns=("partial",),
        slots={},
        steps=(TextStep("one"), TextStep("two"), SetMicStateStep("asleep")),
        auto_release=False,
    )
    session = make_session(backend=backend, texts=["partial"], specs=(mixed,))

    outcome = session.process_speech_end(speech_end("partial"))

    state = session.state_store.snapshot()
    assert outcome.status == "error"
    assert state.voice_muffin.mic_state == "awake"
    history = state.voice_muffin.recent_actions
    assert history == (
        PlanOutcome("partial:mixed.partial", "mixed.partial", "error", 2, 1, "error"),
    )


def test_changed_generation_rejects_semantic_plan_before_backend_execution() -> None:
    generation = EnvironmentGenerationCounter()

    def resolve_target(
        match: CommandMatch,
        command: CommandSpec,
        snapshot: Any,
    ) -> CommandMatch:
        del command, snapshot
        generation.increment("semantic_test")
        return replace(match, slot_values={"target": semantic_window_target()})

    backend = DryRunBackend()
    session = make_session(
        backend=backend,
        texts=["switch to code"],
        specs=(activation_spec(),),
        generation=generation,
        context_slot_resolver=resolve_target,
    )

    outcome = session.process_speech_end(speech_end("generation-changed"))

    assert outcome.status == "precondition_failed"
    assert outcome.details == "environment_generation_changed"
    assert backend.plans == []
    assert session.state_store.snapshot().voice_muffin.recent_actions == (
        PlanOutcome(
            "generation-changed:window.switch",
            "window.switch",
            "precondition_failed",
            1,
            0,
            "precondition_failed",
        ),
    )


def test_session_resolves_and_executes_window_target_without_injected_slot_seam() -> None:
    backend = DryRunBackend()
    session = make_session(
        backend=backend,
        texts=["switch to dryrun"],
        specs=(activation_spec(),),
    )

    outcome = session.process_speech_end(speech_end("window-default-resolver"))

    assert outcome.status == "success"
    assert len(backend.plans) == 1
    op = backend.plans[0].ops[0]
    assert isinstance(op, OpActivateWindow)
    assert op.target.ref == WindowRef("dryrun", "active-window")
    assert op.target.score == 3
    assert op.target.spoken_tokens == ("dryrun",)


def test_session_semantic_gate_uses_the_once_sampled_backend_info() -> None:
    backend = MutableInfoBackend(
        BackendInfo(capabilities=CapabilityReport(can_activate_window=False))
    )

    def resolve_target(
        match: CommandMatch,
        command: CommandSpec,
        snapshot: Any,
    ) -> CommandMatch:
        del command, snapshot
        return replace(match, slot_values={"target": semantic_window_target()})

    session = make_session(
        backend=backend,
        texts=["switch to code"],
        specs=(activation_spec(),),
        context_slot_resolver=resolve_target,
    )
    backend.backend_info = BackendInfo(
        capabilities=CapabilityReport(can_activate_window=True)
    )

    outcome = session.process_speech_end(speech_end("static-capability"))

    assert outcome.status == "rejected"
    assert outcome.details == "missing capability: can_activate_window"
    assert backend.info_calls == 1
    assert backend.plans == []


@pytest.mark.parametrize("status", ["permission_denied", "target_disappeared"])
def test_new_execution_statuses_propagate_through_events_and_history(
    status: Any,
) -> None:
    target = semantic_window_target()

    def resolve_target(
        match: CommandMatch,
        command: CommandSpec,
        snapshot: Any,
    ) -> CommandMatch:
        del command, snapshot
        return replace(match, slot_values={"target": target})

    backend = DryRunBackend()
    backend.set_semantic_outcome(target.ref, status, f"{status} detail")
    session = make_session(
        backend=backend,
        texts=["switch to code"],
        specs=(activation_spec(),),
        context_slot_resolver=resolve_target,
    )

    outcome = session.process_speech_end(speech_end(f"status-{status}"))

    executed = next(
        event for event in drain_events(session) if isinstance(event, PlanExecuted)
    )
    history = session.state_store.snapshot().voice_muffin.recent_actions
    assert outcome.status == status
    assert executed.status == status
    assert history[0].status == status
    assert history[0].platform_ops_executed == 0


def test_semantic_conservative_effect_count_propagates_without_detail_parsing() -> None:
    target = semantic_window_target()

    def resolve_target(
        match: CommandMatch,
        command: CommandSpec,
        snapshot: Any,
    ) -> CommandMatch:
        del command, snapshot
        return replace(match, slot_values={"target": target})

    backend = DryRunBackend()
    backend.set_semantic_outcome(
        target.ref,
        "error",
        "semantic_effect_boundary_unknown",
        executed_ops=1,
        effect_evidence=EffectEvidence.INDETERMINATE,
    )
    session = make_session(
        backend=backend,
        texts=["switch to code"],
        specs=(activation_spec(),),
        context_slot_resolver=resolve_target,
    )

    outcome = session.process_speech_end(speech_end("semantic-count"))

    history = session.state_store.snapshot().voice_muffin.recent_actions
    assert outcome.status == "error"
    assert outcome.total_ops == 1
    assert outcome.executed_ops == 1
    assert outcome.effect_evidence is EffectEvidence.INDETERMINATE
    assert history[0].platform_ops_total == 1
    assert history[0].platform_ops_executed == 1
    assert history[0].effect_evidence is EffectEvidence.INDETERMINATE
    assert history[0].details == "error"


def test_execution_counts_are_never_inferred_from_misleading_details() -> None:
    target = semantic_window_target()

    def resolve_target(
        match: CommandMatch,
        command: CommandSpec,
        snapshot: Any,
    ) -> CommandMatch:
        del command, snapshot
        return replace(match, slot_values={"target": target})

    backend = DryRunBackend()
    backend.set_semantic_outcome(
        target.ref,
        "error",
        "interrupted after 1 of 1 ops",
        executed_ops=0,
        effect_evidence=EffectEvidence.NOT_APPLICABLE,
    )
    session = make_session(
        backend=backend,
        texts=["switch to code"],
        specs=(activation_spec(),),
        context_slot_resolver=resolve_target,
    )

    outcome = session.process_speech_end(speech_end("typed-count-only"))

    executed = next(
        event for event in drain_events(session) if isinstance(event, PlanExecuted)
    )
    state = session.state_store.snapshot().voice_muffin
    assert outcome.executed_ops == 0
    assert state.prior_command.executed_ops == 0
    assert executed.platform_ops_executed == 0
    assert state.recent_actions[0].platform_ops_executed == 0


def test_semantic_plus_internal_plan_rejects_before_split_or_state_change() -> None:
    def resolve_target(
        match: CommandMatch,
        command: CommandSpec,
        snapshot: Any,
    ) -> CommandMatch:
        del command, snapshot
        return replace(match, slot_values={"target": semantic_window_target()})

    mixed = replace(
        activation_spec(),
        id="window.switch_and_sleep",
        steps=(ActivateWindowStep("target"), SetMicStateStep("asleep")),
    )
    backend = DryRunBackend()
    session = make_session(
        backend=backend,
        texts=["switch to code"],
        specs=(mixed,),
        context_slot_resolver=resolve_target,
    )

    outcome = session.process_speech_end(speech_end("mixed-semantic"))

    assert outcome.status == "internal_error"
    assert outcome.details == "invalid_semantic_plan"
    assert backend.plans == []
    assert session.mic_state == "awake"
    assert not any(isinstance(event, MicStateChanged) for event in drain_events(session))


def test_bounded_slot_rejection_details_survive_commit_and_event_unchanged() -> None:
    raw_details = "é" * (REJECTION_DETAILS_MAX_CHARS + 1)

    def reject_target(
        match: CommandMatch,
        command: CommandSpec,
        snapshot: Any,
    ) -> SlotResolutionFailure:
        del match, command, snapshot
        return SlotResolutionFailure("context_unavailable", raw_details)

    session = make_session(
        backend=DryRunBackend(),
        texts=["switch to code"],
        specs=(activation_spec(),),
        context_slot_resolver=reject_target,
    )

    outcome = session.process_speech_end(speech_end("bounded-rejection"))

    state = session.state_store.snapshot().voice_muffin
    rejected = next(
        event for event in drain_events(session) if isinstance(event, CommandRejected)
    )
    assert outcome.status == "rejected"
    assert len(outcome.details) == REJECTION_DETAILS_MAX_CHARS
    assert outcome.details.endswith(REJECTION_DETAILS_TRUNCATION_SUFFIX)
    assert state.prior_command.details == "context_unavailable"
    assert rejected.details == outcome.details
    assert state.recent_actions == ()


def test_unexpected_execution_exception_becomes_internal_error_before_one_commit() -> None:
    backend = RaisingExecutionBackend()
    session = make_session(backend=backend, texts=["up"], specs=(up_spec(),))

    outcome = session.process_speech_end(speech_end("boom"))

    state = session.state_store.snapshot()
    assert outcome.status == "internal_error"
    assert state.voice_muffin_state_epoch == 1
    assert state.voice_muffin.prior_command.status == "internal_error"
    assert state.voice_muffin.recent_actions[0].status == "internal_error"
    assert session.coordinator.diagnostics().last_transaction is not None


def test_unexpected_recognition_exception_still_commits_structured_internal_error() -> None:
    session = CommandSession(
        make_config(),
        (up_spec(),),
        DryRunBackend(),
        recognizer_factory([]),
    )

    event = speech_end("recognizer-boom")
    ticket = recognition_ticket(event.utterance_id)
    ticket.fail("recognizer_error", detail="decode failed")
    outcome = session.process_speech_end(event, ticket)

    state = session.state_store.snapshot()
    assert outcome.status == "rejected"
    assert state.voice_muffin_state_epoch == 1
    assert state.voice_muffin.prior_command is None
    assert state.voice_muffin.recent_actions == ()
    assert [type(event) for event in drain_events(session)] == [
        ContextCaptured,
        ContextStatusChanged,
        UtteranceRecognized,
        CommandRejected,
        UtteranceTimingLedger,
        UtteranceOutcome,
    ]


def test_commit_failure_before_swap_preserves_old_state_but_still_bumps_generation() -> None:
    store = FailingBeforeSwapStore()
    session = make_session(
        backend=DryRunBackend(),
        texts=["up"],
        specs=(up_spec(),),
        state_store=store,
    )

    with pytest.raises(RuntimeError, match="rejected before swap"):
        session.process_speech_end(speech_end("before-swap"))

    assert store.snapshot() == StateSnapshot()
    assert session.last_state_commit_receipt is not None
    assert (
        session.last_state_commit_receipt.disposition
        == "rejected_before_swap"
    )
    assert session.coordinator.diagnostics().last_transaction is not None
    assert session.coordinator.diagnostics().last_transaction.utterance_id == "before-swap"


def test_failure_after_root_swap_cannot_undo_committed_outcome() -> None:
    store = FailingAfterSwapStore()
    session = make_session(
        backend=DryRunBackend(),
        texts=["up"],
        specs=(up_spec(),),
        state_store=store,
    )

    outcome = session.process_speech_end(speech_end("after-swap"))

    assert outcome.status == "success"
    assert session.last_state_commit_receipt is not None
    assert (
        session.last_state_commit_receipt.disposition
        == "committed_with_diagnostic_error"
    )
    state = store.snapshot()
    assert state.voice_muffin_state_epoch == 1
    assert state.voice_muffin.prior_utterance.utterance_id == "after-swap"


def test_terminal_event_failure_after_swap_leaves_success_committed() -> None:
    # ContextCaptured, ContextStatusChanged, and UtteranceRecognized precede the
    # state swap; the next publication fails after the committed swap.
    events = FailAfterPutsQueue(3)
    backend = DryRunBackend()
    session = CommandSession(
        make_config(),
        (up_spec(),),
        backend,
        recognizer_factory(["up"]),
        event_queue=events,
    )

    with pytest.raises(InjectedFailure):
        event = speech_end("event-failure")
        session.process_speech_end(
            event,
            completed_recognition_ticket(event.utterance_id, "up"),
        )

    state = session.state_store.snapshot()
    assert state.voice_muffin_state_epoch == 1
    assert state.voice_muffin.prior_utterance.status == "success"
    assert backend.ops


def test_queue_overflow_releases_dropped_lease_atomically_and_stop_drains_last() -> None:
    session = make_session(
        backend=DryRunBackend(),
        texts=["up"],
        specs=(up_spec(),),
        handoff_max_events=1,
    )

    first = speech_end("first")
    assert session._enqueue_speech_end(first, recognition_ticket(first.utterance_id))
    assert session.pending_utterance_count == 1
    second = speech_end("second")
    assert session._enqueue_speech_end(second, recognition_ticket(second.utterance_id))
    assert session.pending_utterance_count == 1
    assert session.dropped_speech_events == 1
    queued_audio = session.canonical_audio_diagnostics()
    assert queued_audio.retained_utterance_count == 1
    assert queued_audio.released_utterance_count == 1
    assert queued_audio.release_reasons == (("handoff_superseded", 1),)

    session.stop()

    assert session.pending_utterance_count == 0
    stopped_audio = session.canonical_audio_diagnostics()
    assert stopped_audio.retained_utterance_count == 0
    assert stopped_audio.active_lease_count == 0
    assert stopped_audio.released_utterance_count == 2
    assert stopped_audio.release_reasons == (
        ("handoff_superseded", 1),
        ("session_stopped", 1),
    )
    after_stop = speech_end("after-stop")
    assert not session._enqueue_speech_end(
        after_stop,
        recognition_ticket(after_stop.utterance_id),
    )
    assert session.pending_utterance_count == 0


def test_pending_lease_release_and_revocation_are_idempotent() -> None:
    counter = PendingUtteranceCounter()
    first = counter.acquire("run")
    second = counter.acquire("run")
    assert first is not None and second is not None
    assert counter.count == 2

    assert first.release()
    assert not first.release()
    assert counter.revoke_owned("run") == 1
    assert not second.release()
    assert counter.count == 0
    counter.close_admission()
    assert counter.acquire("run") is None


def test_started_session_shares_invalidation_source_and_emits_diagnostics() -> None:
    backend = DryRunBackend()
    session = make_session(
        backend=backend,
        texts=["up"],
        specs=(up_spec(),),
        audio_source=SequenceSource([]),
    )

    session.start()
    try:
        assert session.prefetcher.enabled
        assert session.prefetcher.groups == frozenset(CaptureGroup)
        backend.invalidation_source.increment("keyboard")

        session.process_speech_end(speech_end("hook-diagnostics"))

        captured = next(
            event
            for event in drain_events(session)
            if isinstance(event, ContextCaptured)
        )
        assert captured.invalidation_status == "ready"
        assert captured.invalidation_running
        assert dict(captured.invalidation_counts)["keyboard"] == 1
        assert captured.requested_groups == frozenset(CaptureGroup)
    finally:
        session.stop()


def test_dictation_fallback_starts_hooks_without_speculative_capture() -> None:
    backend = DryRunBackend()
    session = make_session(
        backend=backend,
        texts=["up"],
        specs=(up_spec(),),
        context=ContextConfig(speculative=False),
        audio_source=SequenceSource([]),
    )

    session.start()
    try:
        assert not session.prefetcher.enabled
        session.process_speech_end(speech_end("fallback-hooks"))
        captured = next(
            event
            for event in drain_events(session)
            if isinstance(event, ContextCaptured)
        )
        assert captured.invalidation_status == "ready"
        assert captured.invalidation_running
    finally:
        session.stop()


def test_enqueue_exception_rolls_back_new_lease() -> None:
    session = make_session(backend=DryRunBackend(), texts=["up"], specs=(up_spec(),))
    handoff = session._handoff
    session._handoff = ExplodingHandoff()

    with pytest.raises(InjectedFailure):
        rejected = speech_end("rejected")
        session._enqueue_speech_end(
            rejected,
            recognition_ticket(rejected.utterance_id),
        )

    assert session.pending_utterance_count == 0
    diagnostics = session.canonical_audio_diagnostics()
    assert diagnostics.retained_utterance_count == 0
    assert diagnostics.released_utterance_count == 1
    assert diagnostics.release_reasons == (("handoff_error", 1),)
    session._handoff = handoff
    session.stop()


@pytest.mark.concurrency
def test_pending_utterance_suppresses_hangover_without_delayed_prefetch() -> None:
    backend = BlockingExecutionBackend()
    source = GatedHangoverSource()
    session = make_session(
        backend=backend,
        texts=["up"],
        specs=(up_spec(),),
        audio_source=source,
    )
    session.start()
    try:
        assert source.first_hangover_handled.wait(timeout=1)
        assert backend.execute_started.wait(timeout=1)
        assert session.pending_utterance_count == 1
        assert [request.reason for request in backend.capture_requests] == ["barrier"]

        backend.execute_release.set()
        assert session.pending_counter.wait_for_count(0, timeout=1)
        # Finishing during that same hangover must not trigger delayed work.
        assert [request.reason for request in backend.capture_requests] == ["barrier"]

        source.allow_later_hangover.set()
        assert source.later_hangover_handled.wait(timeout=1)
        pending = session.prefetcher.pending
        assert pending is not None and pending.wait_worker_exited(timeout=1)
        assert [request.reason for request in backend.capture_requests] == [
            "barrier",
            "speculative",
        ]
    finally:
        backend.execute_release.set()
        source.allow_later_hangover.set()
        session.stop()


@pytest.mark.concurrency
def test_stop_revokes_executing_lease_and_late_finally_cannot_underflow() -> None:
    backend = IgnoringCancelBackend()
    source = SequenceSource([lazy_speech_end("late")])
    session = make_session(
        backend=backend,
        texts=["up"],
        specs=(up_spec(),),
        audio_source=source,
        stop_timeout_seconds=0.05,
    )
    session.start()
    assert backend.execute_started.wait(timeout=1)
    assert session.pending_utterance_count == 1

    result = session.stop()

    assert result.timed_out
    assert session.lifecycle_state is SessionState.STOPPED
    assert session.pending_utterance_count == 0
    backend.execute_release.set()
    session.join(timeout=1)
    assert session.pending_utterance_count == 0
    assert session.worker_errors == ()


@pytest.mark.concurrency
def test_stop_closes_capture_before_stopping_invalidation_and_wakes_waiter() -> None:
    invalidation = ObservingInvalidationSource()
    backend = BlockingCaptureBackend(invalidation)
    source = SequenceSource([lazy_speech_end("blocked-capture")])
    session = make_session(
        backend=backend,
        texts=["up"],
        specs=(up_spec(),),
        audio_source=source,
        stop_timeout_seconds=0.5,
    )
    invalidation.session = session
    session.start()
    assert backend.capture_started.wait(timeout=1)

    result = session.stop()

    assert not result.timed_out
    assert invalidation.capture_state_at_stop is CaptureServiceState.CLOSED
    assert not invalidation.prefetch_enabled_at_stop
    assert session.pending_utterance_count == 0
    backend.capture_release.set()


def test_session_is_one_shot_and_repeated_stop_returns_shared_result() -> None:
    source = SequenceSource([])
    session = make_session(
        backend=DryRunBackend(),
        texts=[],
        specs=(up_spec(),),
        audio_source=source,
    )

    session.start()
    session.join(timeout=1)
    assert session.lifecycle_state is SessionState.RUNNING
    with pytest.raises(SessionAlreadyStarted):
        session.start()

    first = session.stop()
    second = session.stop()
    assert first is second
    assert source.stop_count == 1
    with pytest.raises(SessionAlreadyStarted):
        session.start()

    never_started = make_session(backend=DryRunBackend(), texts=[], specs=(up_spec(),))
    never_started.stop()
    with pytest.raises(SessionAlreadyStarted):
        never_started.start()


def test_startup_failure_is_stored_and_session_cannot_restart() -> None:
    failure = InjectedFailure("model failed")
    session = CommandSession(
        make_config(),
        (up_spec(),),
        DryRunBackend(),
        lambda config, sample_rate: (_ for _ in ()).throw(failure),
        audio_source=SequenceSource([]),
    )

    with pytest.raises(InjectedFailure) as first:
        session.start()
    assert first.value is failure
    assert session.lifecycle_state is SessionState.STOPPED

    with pytest.raises(InjectedFailure) as second:
        session.start()
    assert second.value is failure
    assert session.stop() is session.stop()


@pytest.mark.concurrency
def test_stop_racing_blocked_start_cancels_once_and_late_return_cannot_resurrect() -> None:
    entered = threading.Event()
    release = threading.Event()
    errors: list[BaseException] = []

    def factory(config: AppConfig, sample_rate: int) -> FakeRecognizer:
        del config, sample_rate
        entered.set()
        assert release.wait(timeout=2)
        return FakeRecognizer([])

    session = CommandSession(
        make_config(),
        (up_spec(),),
        DryRunBackend(),
        factory,
        audio_source=SequenceSource([]),
        stop_timeout_seconds=0.05,
    )

    def start() -> None:
        try:
            session.start()
        except BaseException as exc:
            errors.append(exc)

    starter = threading.Thread(target=start)
    starter.start()
    assert entered.wait(timeout=1)

    result = session.stop()
    assert result.timed_out
    assert session.lifecycle_state is SessionState.STOPPED
    release.set()
    starter.join(timeout=1)

    assert not starter.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], SessionStartCancelled)
    assert session.lifecycle_state is SessionState.STOPPED


@pytest.mark.concurrency
def test_concurrent_start_callers_create_one_resource_set() -> None:
    entered = threading.Event()
    release = threading.Event()
    factory_calls = 0
    results: list[str] = []
    lock = threading.Lock()

    def factory(config: AppConfig, sample_rate: int) -> FakeRecognizer:
        nonlocal factory_calls
        del config, sample_rate
        with lock:
            factory_calls += 1
        entered.set()
        assert release.wait(timeout=2)
        return FakeRecognizer([])

    source = SequenceSource([])
    session = CommandSession(
        make_config(),
        (up_spec(),),
        DryRunBackend(),
        factory,
        audio_source=source,
    )

    def start() -> None:
        try:
            session.start()
            results.append("started")
        except SessionAlreadyStarted:
            results.append("already_started")

    first = threading.Thread(target=start)
    second = threading.Thread(target=start)
    first.start()
    assert entered.wait(timeout=1)
    second.start()
    release.set()
    first.join(timeout=1)
    second.join(timeout=1)

    assert sorted(results) == ["already_started", "started"]
    assert factory_calls == 1
    assert source.started
    session.stop()
    assert source.stop_count == 1


@pytest.mark.concurrency
def test_concurrent_stop_callers_share_one_deadline_and_result() -> None:
    backend = IgnoringCancelBackend()
    session = make_session(
        backend=backend,
        texts=["up"],
        specs=(up_spec(),),
        audio_source=SequenceSource([lazy_speech_end("concurrent-stop")]),
        stop_timeout_seconds=0.1,
    )
    session.start()
    assert backend.execute_started.wait(timeout=1)

    barrier = threading.Barrier(3)
    results: list[Any] = []

    def stop() -> None:
        barrier.wait()
        results.append(session.stop())

    first = threading.Thread(target=stop)
    second = threading.Thread(target=stop)
    first.start()
    second.start()
    barrier.wait()
    first.join(timeout=1)
    second.join(timeout=1)

    assert len(results) == 2
    assert results[0] is results[1]
    assert results[0].deadline_monotonic == results[1].deadline_monotonic
    assert session.pending_utterance_count == 0
    backend.execute_release.set()
    session.join(timeout=1)


@pytest.mark.concurrency
def test_context_capture_and_command_work_for_two_utterances_never_overlap() -> None:
    backend = SerialBlockingBackend()
    session = make_session(
        backend=backend,
        texts=["up", "up"],
        specs=(up_spec(),),
        audio_source=SequenceSource([lazy_speech_end("one"), lazy_speech_end("two")]),
    )
    session.start()
    try:
        assert backend.first_execute_started.wait(timeout=1)
        assert session.pending_utterance_count == 2
        assert len(backend.capture_requests) == 1

        backend.release_first_execute.set()
        assert backend.wait_for_execute_count(2)
        assert len(backend.capture_requests) == 2
    finally:
        backend.release_first_execute.set()
        session.stop()


def test_endpoint_capture_publishes_one_context_status_after_its_context_event() -> None:
    backend = DryRunBackend()
    session = make_session(backend=backend, texts=["up"], specs=(up_spec(),))

    session.process_speech_end(speech_end("status-utt"))

    events = drain_events(session)
    captured, status_event = events[0], events[1]
    assert isinstance(captured, ContextCaptured)
    assert isinstance(status_event, ContextStatusChanged)
    assert [event for event in events if isinstance(event, ContextStatusChanged)] == [
        status_event
    ]
    assert (status_event.utterance_id, status_event.source, status_event.snapshot_id) == (
        "status-utt",
        "endpoint",
        captured.snapshot_id,
    )
    assert status_event.environment_generation == captured.environment_generation
    assert status_event.capture_groups_obtained == captured.obtained_groups
    assert (status_event.app_name, status_event.window_title, status_event.focus_role) == (
        "dryrun",
        "Dry Run Window",
        "edit",
    )
    status = status_event.status
    assert (status.target, status.target_reason) == ("ok", "reliable")
    assert (status.continuity, status.continuity_reason) == ("none", "no_chain")
    assert session.last_context_status == status
    # Without a retained chain the status makes no extra foreground comparison.
    assert len(backend.window_comparisons) == 1


def test_disabled_context_status_publishes_nothing() -> None:
    session = TicketedCommandSession(
        replace(make_config(), context_status=ContextStatusConfig(enabled=False)),
        (up_spec(),),
        DryRunBackend(),
        recognizer_factory(["up"]),
        direct_texts=["up"],
    )

    session.process_speech_end(speech_end("disabled-status"))

    assert not any(
        isinstance(event, ContextStatusChanged) for event in drain_events(session)
    )
    assert session.last_context_status is None


def test_execution_observation_publishes_its_own_context_status() -> None:
    session, _, _ = _sheets_session()

    _, events = _run_continuity(session, "observed", "up two no space hello")

    observation = next(
        event for event in events if isinstance(event, ExecutionObservationCaptured)
    )
    observed_status = events[events.index(observation) + 1]
    assert isinstance(observed_status, ContextStatusChanged)
    assert (observed_status.source, observed_status.utterance_id) == (
        "execution_observation",
        "observed",
    )
    assert observed_status.environment_generation == observation.environment_generation
    assert observed_status.hints == observation.hints
    # App-rule targets replace provider text, so no captured left boundary exists.
    assert observed_status.status.captured_left_context is False


def test_continuity_status_follows_seed_extend_and_keyboard_invalidation() -> None:
    session, _, source = _continuity_session()

    _, first = _run_continuity(session, "first", "hello")
    _, second = _run_continuity(session, "second", "world")
    source.increment("keyboard")
    _, third = _run_continuity(session, "third", "again")

    def statuses(events: list[Any], kind: str) -> list[ContextStatusChanged]:
        return [
            event
            for event in events
            if isinstance(event, ContextStatusChanged) and event.source == kind
        ]

    def axis(event: ContextStatusChanged) -> tuple[str, str]:
        return event.status.continuity, event.status.continuity_reason

    assert [axis(event) for event in statuses(first, "endpoint")] == [("none", "no_chain")]
    assert [axis(event) for event in statuses(second, "endpoint")] == [("live", "chain_valid")]
    # The key press changes the counters, not the chain, so no notice fires between
    # utterances; the next endpoint status reports the invalidation instead.
    assert [axis(event) for event in statuses(third, "endpoint")] == [
        ("none", "external_keyboard_changed")
    ]
    for events in (first, second, third):
        notices = statuses(events, "continuity")
        assert [axis(event) for event in notices] == [("live", "chain_valid")]
        assert notices[0].utterance_id == ""
        assert events.index(notices[0]) == len(events) - 1
    # Session-scoped notices never create an explanation bucket.
    assert session.explanation_collector.diagnostics().empty_utterance_id_drops == 0


class TicketedCommandSession(CommandSession):
    """Direct tests supply completed streaming tickets without invoking adapters."""

    def __init__(self, *args: Any, direct_texts: list[str], **kwargs: Any) -> None:
        self._direct_texts = direct_texts
        super().__init__(*args, **kwargs)

    def process_speech_end(
        self,
        event: SpeechEnd,
        ticket: RecognitionTicket | None = None,
    ) -> Any:
        selected = ticket
        if selected is None:
            selected = completed_recognition_ticket(
                event.utterance_id,
                self._direct_texts.pop(0),
            )
        return super().process_speech_end(event, selected)


def make_session(
    *,
    backend: Any,
    texts: list[str],
    specs: tuple[CommandSpec, ...],
    context: ContextConfig | None = None,
    audio_source: Any | None = None,
    state_store: StateStore | None = None,
    **kwargs: Any,
) -> CommandSession:
    return TicketedCommandSession(
        make_config(context),
        specs,
        backend,
        recognizer_factory(list(texts)),
        direct_texts=list(texts),
        audio_source=audio_source,
        state_store=state_store,
        **kwargs,
    )


def make_config(context: ContextConfig | None = None) -> AppConfig:
    return AppConfig(
        audio=AudioConfig(),
        endpointing=EndpointingConfig(),
        debug=DebugConfig(),
        context=context or ContextConfig(),
    )


def up_spec() -> CommandSpec:
    return CommandSpec(
        id="nav.up",
        spoken_patterns=("up",),
        slots={},
        steps=(KeyStep(Chord(key="up")),),
    )


def sleep_spec() -> CommandSpec:
    return CommandSpec(
        id="meta.sleep",
        spoken_patterns=("go to sleep",),
        slots={},
        steps=(SetMicStateStep("asleep"),),
    )


def activation_spec() -> CommandSpec:
    return CommandSpec(
        id="window.switch",
        spoken_patterns=("switch to <target>",),
        slots={"target": SlotSpec("target", "open_window")},
        steps=(ActivateWindowStep("target"),),
        auto_release=False,
        window_precondition=False,
    )


def semantic_window_target() -> ResolvedWindowTarget:
    return ResolvedWindowTarget(
        WindowRef("dryrun", "active-window"),
        "Dry Run Window",
        "dryrun",
        100,
        ("code",),
    )


def speech_end(utterance_id: str) -> SpeechEnd:
    now = time.monotonic()
    return SpeechEnd(
        utterance_id=utterance_id,
        started_at_monotonic=now,
        ended_at_monotonic=now + 0.1,
        pcm=b"\0" * 320,
        format=AudioFormat(16000, 1, 2),
        reason="end_silence",
    )


def lazy_speech_end(utterance_id: str) -> Callable[[], SpeechEnd]:
    """Defer timestamping to iteration time so session startup does not
    consume the recognition finalize deadline budget."""
    return lambda: speech_end(utterance_id)


def recognition_ticket(utterance_id: str) -> RecognitionTicket:
    return RecognitionTicket(utterance_id, (RecognizerProfile(),))


def endpoint_events(
    event: SpeechEnd,
    sequence: int,
) -> tuple[SpeechStart, SpeechFrame, SpeechEnd]:
    return (
        SpeechStart(event.utterance_id, event.started_at_monotonic, 0),
        SpeechFrame(
            event.utterance_id,
            AudioChunk(
                event.pcm,
                event.format,
                event.started_at_monotonic,
                sequence,
            ),
            True,
        ),
        event,
    )


def hangover(utterance_id: str) -> HangoverStarted:
    return HangoverStarted(utterance_id, 0.05)


def recognizer_factory(texts: list[str]) -> Any:
    recognizer = FakeRecognizer(texts)
    return lambda config, sample_rate: recognizer


def drain_events(session: CommandSession) -> list[Any]:
    values: list[Any] = []
    while True:
        try:
            values.append(session.events.get_nowait())
        except queue.Empty:
            return values


class FakeRecognizer:
    def __init__(self, texts: list[str]) -> None:
        self.texts = texts

    def start_utterance(self, profile: RecognizerProfile) -> None:
        del profile

    def accept_audio(self, pcm: bytes) -> None:
        del pcm

    def finish_utterance(self) -> AdapterFinalResult:
        return AdapterFinalResult("success", text=self.texts.pop(0))

    def abort_utterance(self) -> None:
        pass

    def close(self) -> None:
        pass


class SequenceSource:
    # Entries may be zero-arg factories so SpeechEnd timestamps are stamped at
    # iteration time (after session startup). Eagerly built events anchor the
    # recognition finalize deadline to test-setup time, which flakes as
    # deadline_exceeded when a stressed CI runner stalls during startup.
    def __init__(
        self,
        events: list[HangoverStarted | SpeechEnd | Callable[[], SpeechEnd]],
    ) -> None:
        self.events = events
        self.started = False
        self.stop_count = 0

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stop_count += 1

    def __iter__(
        self,
    ) -> Iterator[SpeechStart | SpeechFrame | HangoverStarted | SpeechEnd]:
        for sequence, entry in enumerate(self.events):
            event = entry() if callable(entry) else entry
            if isinstance(event, SpeechEnd):
                yield from endpoint_events(event, sequence)
            else:
                yield event


class ExecuteOnlyBackend:
    def __init__(self) -> None:
        self.plans: list[Any] = []

    def execute(self, plan: Any, cancel: threading.Event | None = None) -> ExecutionResult:
        del cancel
        self.plans.append(plan)
        return ExecutionResult(
            "success",
            "executed",
            executed_ops=len(plan.ops),
            total_ops=len(plan.ops),
        )


class CaptureFailingBackend(DryRunBackend):
    def capture_context(self, request: CaptureRequest) -> PlatformContextSnapshot:
        self.capture_requests.append(request)
        raise InjectedFailure("capture failed")


class MutableInfoBackend(DryRunBackend):
    def __init__(self, backend_info: BackendInfo) -> None:
        super().__init__()
        self.backend_info = backend_info
        self.info_calls = 0

    def info(self) -> BackendInfo:
        self.info_calls += 1
        return self.backend_info


class PartialFailureBackend(DryRunBackend):
    def execute(self, plan: Any, cancel: threading.Event | None = None) -> ExecutionResult:
        del cancel
        self.plans.append(plan)
        return ExecutionResult("error", "partial", executed_ops=1, total_ops=len(plan.ops))


class RaisingExecutionBackend(DryRunBackend):
    def execute(self, plan: Any, cancel: threading.Event | None = None) -> ExecutionResult:
        del plan, cancel
        raise InjectedFailure("execution failed")


class BlockingExecutionBackend(DryRunBackend):
    def __init__(self) -> None:
        super().__init__()
        self.execute_started = threading.Event()
        self.execute_release = threading.Event()

    def execute(self, plan: Any, cancel: threading.Event | None = None) -> ExecutionResult:
        self.execute_started.set()
        assert self.execute_release.wait(timeout=2)
        return super().execute(plan, cancel)


class IgnoringCancelBackend(BlockingExecutionBackend):
    def execute(self, plan: Any, cancel: threading.Event | None = None) -> ExecutionResult:
        del cancel
        self.execute_started.set()
        assert self.execute_release.wait(timeout=2)
        return ExecutionResult(
            "success",
            "late success",
            executed_ops=len(plan.ops),
            total_ops=len(plan.ops),
        )


class SerialBlockingBackend(DryRunBackend):
    def __init__(self) -> None:
        super().__init__()
        self.first_execute_started = threading.Event()
        self.release_first_execute = threading.Event()
        self._execute_condition = threading.Condition()
        self._execute_count = 0

    def execute(self, plan: Any, cancel: threading.Event | None = None) -> ExecutionResult:
        with self._execute_condition:
            self._execute_count += 1
            count = self._execute_count
            self._execute_condition.notify_all()
        if count == 1:
            self.first_execute_started.set()
            assert self.release_first_execute.wait(timeout=2)
        return super().execute(plan, cancel)

    def wait_for_execute_count(self, expected: int) -> bool:
        with self._execute_condition:
            return self._execute_condition.wait_for(
                lambda: self._execute_count >= expected,
                timeout=1,
            )


class GatedHangoverSource(SequenceSource):
    def __init__(self) -> None:
        super().__init__([])
        self.first_hangover_handled = threading.Event()
        self.allow_later_hangover = threading.Event()
        self.later_hangover_handled = threading.Event()

    def __iter__(
        self,
    ) -> Iterator[SpeechStart | SpeechFrame | HangoverStarted | SpeechEnd]:
        yield from endpoint_events(speech_end("first"), 0)
        yield hangover("second")
        self.first_hangover_handled.set()
        assert self.allow_later_hangover.wait(timeout=2)
        yield hangover("third")
        self.later_hangover_handled.set()


class ObservingInvalidationSource(FakeInvalidationSource):
    def __init__(self) -> None:
        super().__init__()
        self.session: CommandSession | None = None
        self.capture_state_at_stop: CaptureServiceState | None = None
        self.prefetch_enabled_at_stop: bool | None = None

    def stop(self, deadline_monotonic: float | None = None) -> None:
        assert self.session is not None
        self.capture_state_at_stop = self.session.capture_service.state
        self.prefetch_enabled_at_stop = self.session.prefetcher.enabled
        super().stop(deadline_monotonic)


class BlockingCaptureBackend(DryRunBackend):
    def __init__(self, source: ObservingInvalidationSource) -> None:
        super().__init__(invalidation_source=source)
        self.capture_started = threading.Event()
        self.capture_release = threading.Event()

    def capture_context(self, request: CaptureRequest) -> PlatformContextSnapshot:
        self.capture_started.set()
        assert self.capture_release.wait(timeout=2)
        return super().capture_context(request)


class FailingBeforeSwapStore(StateStore):
    def _build_root(self, previous: StateSnapshot, voice_muffin: Any) -> StateSnapshot:
        del previous, voice_muffin
        raise InjectedFailure("before swap")


class FailingAfterSwapStore(StateStore):
    def _after_root_swap(self, successor: StateSnapshot) -> None:
        del successor
        raise InjectedFailure("after swap")


class FailAfterPutsQueue(queue.Queue[Any]):
    def __init__(self, successful_puts: int) -> None:
        super().__init__()
        self.successful_puts = successful_puts
        self.put_count = 0

    def put(
        self,
        item: Any,
        block: bool = True,
        timeout: float | None = None,
    ) -> None:
        if self.put_count >= self.successful_puts:
            raise InjectedFailure("event publication failed")
        self.put_count += 1
        super().put(item, block=block, timeout=timeout)


class ExplodingHandoff:
    def put_nowait(self, item: Any) -> None:
        del item
        raise InjectedFailure("enqueue failed")


class InjectedFailure(RuntimeError):
    pass

# --- M123 sampler wiring --------------------------------------------------


def _sampling_config(**changes: object) -> AppConfig:
    values: dict[str, object] = {
        "sampling": True,
        # The thread must not tick on its own; tests drive tick() by hand.
        "poll_interval_ms": 60_000,
        "settle_ms": 10,
        "heartbeat_s": 1_000,
        **changes,
    }
    return replace(
        make_config(),
        context_status=ContextStatusConfig(**values),  # type: ignore[arg-type]
    )


class GatedSpeechSource:
    """Yields SpeechStart, pauses until released, then completes the utterance."""

    def __init__(self, event: SpeechEnd) -> None:
        self._event = event
        self.after_start = threading.Event()
        self.release = threading.Event()
        self.exhausted = threading.Event()

    def start(self) -> None:
        pass

    def stop(self) -> None:
        self.release.set()

    def __iter__(self) -> Iterator[SpeechStart | SpeechFrame | SpeechEnd]:
        start, frame, end = endpoint_events(self._event, 0)
        yield start
        # Resumed only after the producer finished handling SpeechStart.
        self.after_start.set()
        assert self.release.wait(timeout=5)
        yield frame
        yield end
        self.exhausted.set()


class StatusBlockingBackend(DryRunBackend):
    """Blocks only status captures so a sample can be in flight at a barrier."""

    def __init__(self) -> None:
        super().__init__()
        self.status_started = threading.Event()
        self.status_release = threading.Event()

    def capture_context(self, request: CaptureRequest) -> PlatformContextSnapshot:
        if request.reason == "status":
            self.status_started.set()
            assert self.status_release.wait(timeout=5)
        return super().capture_context(request)


def test_speech_start_pauses_the_sampler_and_the_handoff_resumes_it() -> None:
    backend = DryRunBackend()
    source = GatedSpeechSource(speech_end("paused-utt"))
    session = TicketedCommandSession(
        _sampling_config(),
        (up_spec(),),
        backend,
        recognizer_factory(["up"]),
        direct_texts=[],
        audio_source=source,
    )

    session.start()
    try:
        sampler = session.context_status_sampler
        assert sampler is not None
        assert sampler.running
        assert source.after_start.wait(timeout=5)
        assert sampler.diagnostics().paused == ("speech",)
        assert not sampler.tick(time.monotonic() + 100)
        assert not any(
            isinstance(event, ContextStatusChanged) and event.source == "status_sample"
            for event in drain_events(session)
        )

        source.release.set()
        assert source.exhausted.wait(timeout=5)
        assert session.pending_counter.wait_for_count(0, timeout=5)
        events = drain_events(session)
        captured = next(event for event in events if isinstance(event, ContextCaptured))
        assert captured.source == "fresh"
        assert sampler.diagnostics().paused == ()

        # "up" pressed a key (a non-text effect), so the session asked for one
        # refresh: a settle window after the hold clears, a sample is published.
        assert sampler.diagnostics().scheduled
        now = time.monotonic() + 100
        sampler.tick(now)
        assert sampler.tick(now + 1)
        sample = next(
            event
            for event in drain_events(session)
            if isinstance(event, ContextStatusChanged) and event.source == "status_sample"
        )
        assert sample.utterance_id == ""
        assert sample.sampler is not None and sample.sampler.trigger == "settle"
        assert session.last_context_status == sample.status
        assert [request.reason for request in backend.capture_requests].count("status") == 1
    finally:
        session.stop()
    assert sampler is not None and not sampler.running


def test_status_sample_in_flight_at_the_barrier_leaves_the_endpoint_source_fresh() -> None:
    backend = StatusBlockingBackend()
    session = TicketedCommandSession(
        _sampling_config(),
        (up_spec(),),
        backend,
        recognizer_factory(["up"]),
        direct_texts=["up"],
        audio_source=SequenceSource([]),
    )

    session.start()
    try:
        sampler = session.context_status_sampler
        assert sampler is not None
        ticker = threading.Thread(target=sampler.tick, args=(time.monotonic() + 100,))
        ticker.start()
        assert backend.status_started.wait(timeout=5)
        assert session.capture_service.live_status_count == 1

        session.process_speech_end(speech_end("barrier-with-sample"))

        events = drain_events(session)
        captured = next(event for event in events if isinstance(event, ContextCaptured))
        assert captured.source == "fresh"
        assert captured.obtained_groups == frozenset(CaptureGroup)
        assert not any(
            isinstance(event, ContextStatusChanged) and event.source == "status_sample"
            for event in events
        )
        backend.status_release.set()
        ticker.join(timeout=5)
        assert not ticker.is_alive()
    finally:
        backend.status_release.set()
        session.stop()


def test_sampling_without_an_invalidation_source_records_a_startup_diagnostic() -> None:
    class HooklessBackend(DryRunBackend):
        def start_invalidation_source(self) -> FakeInvalidationSource | None:
            return None

    session = TicketedCommandSession(
        replace(_sampling_config(), context=ContextConfig(speculative=False)),
        (up_spec(),),
        HooklessBackend(),
        recognizer_factory(["up"]),
        direct_texts=["up"],
        audio_source=SequenceSource([]),
    )

    session.start()
    try:
        assert session.context_status_sampler is None
        assert (
            "context status sampling unavailable: no invalidation source"
            in session.startup_diagnostics
        )
    finally:
        session.stop()


class WindowSwitchingBackend(DryRunBackend):
    """Every executed plan moves the foreground, like a switch/tab/swap command."""

    def __init__(self) -> None:
        super().__init__()
        self.switched_to = WindowRef("dryrun", "other-window")

    def execute(self, plan: Any, cancel: Any = None) -> Any:
        self.current_foreground_stamp = self.switched_to
        return super().execute(plan, cancel)


def test_window_change_after_a_command_publishes_a_not_sampled_status() -> None:
    backend = WindowSwitchingBackend()
    session = make_session(backend=backend, texts=["up", "up"], specs=(up_spec(),))

    session.process_speech_end(speech_end("switch"))

    events = drain_events(session)
    endpoint = next(
        event
        for event in events
        if isinstance(event, ContextStatusChanged) and event.source == "endpoint"
    )
    assert endpoint.active_window == backend.platform_context.windows.active_window
    pending = events[-1]
    assert isinstance(pending, ContextStatusChanged)
    assert (pending.source, pending.utterance_id) == ("foreground_change", "")
    assert pending.active_window == backend.switched_to
    assert (pending.status.target_reason, pending.status.text_reason) == (
        "not_sampled_yet",
        "not_sampled_yet",
    )
    assert session.last_context_status == pending.status
    # Session-scoped: no explanation bucket, and the verbose line stays one line.
    assert session.explanation_collector.diagnostics().empty_utterance_id_drops == 0
    assert "\n" not in _format_event(pending)

    # The foreground did not move again: the next utterance's endpoint status
    # replaces the TBD status and no further notice follows it.
    backend.switched_to = backend.current_foreground_stamp
    session.process_speech_end(speech_end("stay"))
    later = [event for event in drain_events(session) if isinstance(event, ContextStatusChanged)]
    assert [event.source for event in later] == ["endpoint", "foreground_change"]


def test_utterance_without_effects_requests_no_refresh_sample() -> None:
    session = TicketedCommandSession(
        _sampling_config(),
        (up_spec(),),
        DryRunBackend(),
        recognizer_factory(["nothing matches this"]),
        direct_texts=["nothing matches this"],
        audio_source=SequenceSource([]),
    )

    session.start()
    try:
        sampler = session.context_status_sampler
        assert sampler is not None
        sampler.tick(time.monotonic() + 100)  # initial heartbeat sample
        session.process_speech_end(speech_end("no-effects"))
        assert session.pending_counter.wait_for_count(0, timeout=5)

        assert not sampler.diagnostics().scheduled
        now = time.monotonic() + 200
        sampler.tick(now)
        assert not sampler.tick(now + 1)
        assert sum(
            1
            for event in drain_events(session)
            if isinstance(event, ContextStatusChanged) and event.source == "status_sample"
        ) == 1
    finally:
        session.stop()


def test_sampling_off_creates_no_sampler_and_the_default_creates_one() -> None:
    off = TicketedCommandSession(
        replace(make_config(), context_status=ContextStatusConfig(sampling=False)),
        (up_spec(),),
        DryRunBackend(),
        recognizer_factory(["up"]),
        direct_texts=["up"],
        audio_source=SequenceSource([]),
    )
    default = make_session(
        backend=DryRunBackend(),
        texts=["up"],
        specs=(up_spec(),),
        audio_source=SequenceSource([]),
    )

    off.start()
    try:
        assert off.context_status_sampler is None
    finally:
        off.stop()
    default.start()
    try:
        sampler = default.context_status_sampler
        assert sampler is not None and sampler.running
    finally:
        default.stop()
    assert sampler is not None and not sampler.running
