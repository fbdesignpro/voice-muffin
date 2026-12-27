# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import hashlib
import queue
from dataclasses import replace
from typing import Literal, TypeVar

import pytest

from tests.test_command_session_m14f import (
    command_specs as m14f_command_specs,
)
from tests.test_command_session_m14f import config as m14f_config
from tests.test_command_session_m14f import process as process_m14f
from tests.test_execution_observation_m17 import rich_backend
from tests.test_mixed_programs import (
    config,
    navigation_specs,
    speech_end,
)
from tests.test_mixed_programs import process as process_program
from voice_muffin.commands.model import ActionPlan, OpText
from voice_muffin.context.directive_state import DirectiveState
from voice_muffin.context.state_store import (
    PreparedStateCommit,
    StateCommitReceipt,
    StateStore,
)
from voice_muffin.core.config import AppConfig
from voice_muffin.platform.base import EffectEvidence, ExecutionResult
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.recognition.model import completed_recognition_ticket
from voice_muffin.recognition.quality import QualityAdapterResult
from voice_muffin.runtime.events import (
    CommandProgramAdmission,
    CommandProgramOutcome,
    LastDictationRecorded,
    MixedTextConsumed,
    MixedTextQuarantineChanged,
    PlanExecuted,
    RuntimeEvent,
)
from voice_muffin.runtime.guarded_text import (
    TextDeliveryResult,
    delivery_from_execution_result,
    utf16_units,
)
from voice_muffin.runtime.live_mixed_text import LiveMixedTextConsumer
from voice_muffin.runtime.mixed_text import (
    MixedTextHandoff,
    MixedTextPreparationFailure,
    PreparedMixedTextApplication,
    RecordingMixedTextConsumer,
)
from voice_muffin.runtime.session import CommandSession

_EventT = TypeVar("_EventT")


class DeterministicLiveBackend(DryRunBackend):
    def __init__(
        self,
        *,
        delivery: Literal[
            "complete",
            "partial",
            "indeterminate",
        ] = "complete",
    ) -> None:
        template = rich_backend()
        capabilities = replace(
            template.platform_context.capabilities,
            can_insert_text=True,
            can_replace_text_range=True,
        )
        super().__init__(
            platform_context=replace(
                template.platform_context,
                capabilities=capabilities,
            ),
            current_foreground_stamp=template.current_foreground_stamp,
        )
        self._backend_info = replace(
            self._backend_info,
            effect_mode="live",
            capabilities=capabilities,
        )
        self.delivery = delivery
        self.text_calls = 0

    def execute_text(
        self,
        plan: ActionPlan,
        *,
        cancel,  # type: ignore[no-untyped-def]
        deadline_monotonic: float,
        chunk_utf16_units: int,
    ) -> TextDeliveryResult:
        del deadline_monotonic, chunk_utf16_units
        self.text_calls += 1
        assert len(plan.ops) == 1 and isinstance(plan.ops[0], OpText)
        if self.delivery == "complete":
            simulated = super().execute(plan, cancel=cancel)
            result = replace(
                simulated,
                details="deterministic live text delivered",
                effect_evidence=EffectEvidence.INPUT_DELIVERED,
            )
            return delivery_from_execution_result(
                "live",
                plan.ops[0].text,
                result,
                submission_batches=1,
            )

        self.plans.append(plan)
        self.ops.append(plan.ops[0])
        total = utf16_units(plan.ops[0].text)
        if self.delivery == "indeterminate":
            result = ExecutionResult(
                "error",
                "injected indeterminate text delivery",
                executed_ops=1,
                total_ops=1,
                effect_evidence=EffectEvidence.INDETERMINATE,
            )
            return TextDeliveryResult(
                execution_mode="live",
                status="indeterminate",
                termination="internal_error",
                utf16_units_total=total,
                utf16_units_confirmed=0,
                submission_batches=1,
                platform_result=result,
                canonical_complete_effect=None,
                diagnostic_effect_evidence=EffectEvidence.INDETERMINATE,
            )
        result = ExecutionResult(
            "error",
            "injected partial text delivery",
            executed_ops=1,
            total_ops=1,
            effect_evidence=EffectEvidence.INPUT_DELIVERED,
        )
        return TextDeliveryResult(
            execution_mode="live",
            status="partial",
            termination="short_submission",
            utf16_units_total=total,
            utf16_units_confirmed=1,
            submission_batches=1,
            platform_result=result,
            canonical_complete_effect=None,
            diagnostic_effect_evidence=EffectEvidence.INPUT_DELIVERED,
        )


class PostEffectConflictStore(StateStore):
    def __init__(self) -> None:
        super().__init__()
        self.reject_next_prepared_commit = True

    def commit_prepared(
        self,
        prepared: PreparedStateCommit,
    ) -> StateCommitReceipt:
        if not self.reject_next_prepared_commit:
            return super().commit_prepared(prepared)
        self.reject_next_prepared_commit = False
        self.discard_prepared(prepared)
        return StateCommitReceipt(
            prepared.transaction.state_transaction_id,
            "rejected_before_swap",
            previous_epoch=prepared.previous_epoch,
            resulting_epoch=None,
            diagnostic_code="root_changed_after_preparation",
        )


class CommitThenRaiseStore(StateStore):
    def commit_prepared(
        self,
        prepared: PreparedStateCommit,
    ) -> StateCommitReceipt:
        receipt = super().commit_prepared(prepared)
        raise RuntimeError(
            f"injected return-path interruption:{receipt.disposition}"
        )


class RaiseBeforeCommitStore(StateStore):
    def commit_prepared(
        self,
        prepared: PreparedStateCommit,
    ) -> StateCommitReceipt:
        del prepared
        raise RuntimeError("injected unresolved commit return")


def test_live_plain_payload_commits_one_guarded_text_op_and_one_root() -> None:
    outcome, events, session, backend = _process("hello world")

    terminal = _one(events, CommandProgramOutcome)
    consumed = _one(events, MixedTextConsumed)
    plan = _one(events, PlanExecuted)
    assert outcome.status == "success"
    assert backend.text_calls == 1
    assert len(backend.plans) == 1
    assert backend.plans[0].ops == (OpText("hello world"),)
    assert (
        backend.plans[0].preconditions.expected_active_window
        == backend.platform_context.windows.active_window
    )
    assert terminal.platform_effects_executed == 1
    assert terminal.platform_effects_total == 1
    assert terminal.execution_mode == "live"
    assert terminal.text_effect_disposition == "live_applied"
    assert terminal.text_delivery_status == "complete"
    assert terminal.canonical_text_effect is not None
    assert terminal.effect_evidence is EffectEvidence.INPUT_DELIVERED
    assert plan.ops_summary == "text(<redacted>)"
    assert plan.platform_ops_executed == 1
    assert consumed.consumed and consumed.committed
    assert consumed.insertion_policy_resolution_id is not None
    assert consumed.guideline_resolution_id is not None
    assert consumed.text_plan_part_roles
    assert set(consumed.text_plan_part_roles) <= {
        "content",
        "punctuation",
        "number",
        "literal",
        "boundary_control",
    }
    assert consumed.text_plan_part_count >= len(
        consumed.text_plan_part_roles
    )
    assert consumed.text_output_length == len("hello world")
    assert consumed.state_commit_disposition == "committed"
    assert consumed.resulting_state_epoch == 1
    snapshot = session.state_store.snapshot()
    assert snapshot.voice_muffin_state_epoch == 1
    assert snapshot.voice_muffin.directive_state == DirectiveState()


def test_live_delivery_diagnostics_include_exact_rendered_text() -> None:
    outcome, events, _, _ = _process("hello world", diagnostic=True)

    assert outcome.status == "success"
    assert _one(events, MixedTextConsumed).diagnostic_rendered_text == "hello world"


def test_nested_square_bullet_inserts_once_without_selecting_its_separator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = DeterministicLiveBackend()
    platform = backend.platform_context
    assert platform.selection is not None
    assert platform.surrounding_text is not None
    before = "Topics\n• This week:\n◦ Voice chat\n■ "
    after = "\n◦ Disconnection tests\n"
    backend.platform_context = replace(
        platform,
        selection=replace(
            platform.selection,
            text="",
            text_hash=hashlib.sha256(b"").hexdigest(),
            is_collapsed=True,
            text_truncated=False,
        ),
        surrounding_text=replace(
            platform.surrounding_text,
            before=before,
            selected="",
            after=after,
            before_edge="contiguous",
            after_edge="contiguous",
        ),
    )

    def reject_range_adjustment(*args: object, **kwargs: object) -> None:
        # Google Docs' captured bullet separator need not be keyboard-selectable.
        raise AssertionError("list insertion must not widen the selection")

    monkeypatch.setattr(
        backend, "execute_text_range_replacement", reject_range_adjustment,
    )

    outcome, events, _, _ = _process(
        "option colon", backend=backend, diagnostic=True,
    )

    assert outcome.status == "success"
    assert backend.text_calls == 1
    assert backend.plans[0].ops == (OpText("Option:"),)
    consumed = _one(events, MixedTextConsumed)
    assert consumed.text_delivery_status == "complete"
    assert consumed.text_utf16_units_confirmed == 7
    assert consumed.space_adjustment == "not_requested"
    assert consumed.space_adjustment_planned_left == 0
    assert consumed.space_adjustment_plan_details[0] == (
        "left", "protected", "list_marker_spacing_protected", 1, 0, None, None,
    )
    # This backend records normal delivery without changing the captured snapshot.
    assert backend.platform_context.surrounding_text is not None
    assert backend.platform_context.surrounding_text.before == before
    assert backend.platform_context.surrounding_text.after == after
    assert _one(events, LastDictationRecorded).diagnostic_visible_text == "Option:"


def test_adjacent_space_removal_reaches_events_without_expanding_dictation() -> None:
    backend = DeterministicLiveBackend()
    platform = backend.platform_context
    assert platform.selection is not None
    assert platform.surrounding_text is not None
    backend.platform_context = replace(
        platform,
        selection=replace(
            platform.selection,
            text="",
            text_hash=hashlib.sha256(b"").hexdigest(),
            is_collapsed=True,
            text_truncated=False,
        ),
        surrounding_text=replace(
            platform.surrounding_text,
            before="alpha  ",
            selected="",
            after="beta",
            before_edge="contiguous",
            after_edge="contiguous",
        ),
    )

    outcome, events, _, _ = _process(
        "period",
        backend=backend,
        diagnostic=True,
    )

    assert outcome.status == "success"
    consumed = _one(events, MixedTextConsumed)
    assert consumed.space_adjustment == "applied"
    assert consumed.space_adjustment_planned_left == 2
    assert consumed.space_adjustment_removed_left == 2
    assert consumed.space_adjustment_reason == "simulated_range_replacement"
    assert consumed.space_adjustment_strategy == "simulated"
    assert consumed.space_adjustment_plan_details[0] == (
        "left",
        "planned",
        "punctuation_join",
        2,
        2,
        0,
        "spoken_punctuation:period:join_left",
    )
    assert backend.platform_context.surrounding_text is not None
    assert backend.platform_context.surrounding_text.before == "alpha. "
    recorded = _one(events, LastDictationRecorded)
    assert recorded.diagnostic_visible_text == ". "
    assert recorded.diagnostic_intrinsic_text == "."


def test_indeterminate_range_does_not_commit_directives_or_last_dictation() -> None:
    backend = DeterministicLiveBackend(delivery="indeterminate")
    platform = backend.platform_context
    assert platform.selection is not None
    assert platform.surrounding_text is not None
    backend.platform_context = replace(
        platform,
        selection=replace(
            platform.selection,
            text="",
            text_hash=hashlib.sha256(b"").hexdigest(),
            is_collapsed=True,
            text_truncated=False,
        ),
        surrounding_text=replace(
            platform.surrounding_text,
            before="alpha  ",
            selected="",
            after="beta",
            before_edge="contiguous",
            after_edge="contiguous",
        ),
    )

    outcome, events, session, _ = _process(
        "all caps on period",
        backend=backend,
        diagnostic=True,
    )

    consumed = _one(events, MixedTextConsumed)
    assert outcome.status == "partial_failure"
    assert consumed.space_adjustment == "indeterminate"
    assert consumed.space_adjustment_removed_left is None
    assert not consumed.committed
    assert session.state_store.snapshot().voice_muffin.directive_state == DirectiveState()
    assert session.state_store.snapshot().voice_muffin.last_dictation is None
    assert not any(isinstance(event, LastDictationRecorded) for event in events)
    assert backend.platform_context.surrounding_text.before == "alpha  "


def test_live_directive_only_commits_state_without_a_platform_text_call() -> None:
    outcome, events, session, backend = _process("all caps on")

    terminal = _one(events, CommandProgramOutcome)
    consumed = _one(events, MixedTextConsumed)
    assert outcome.status == "success"
    assert backend.text_calls == 0
    assert backend.plans == []
    assert backend.ops == []
    assert terminal.platform_effects_total == 0
    assert terminal.platform_effects_executed == 0
    assert terminal.execution_mode == "live"
    assert terminal.text_effect_disposition == "not_requested"
    assert consumed.consumed and consumed.committed
    assert consumed.state_commit_disposition == "committed"
    snapshot = session.state_store.snapshot()
    assert snapshot.voice_muffin_state_epoch == 1
    assert snapshot.voice_muffin.directive_state.caps == "upper"


def test_directive_only_stop_after_preparation_discards_state_successor() -> None:
    app_config = config()
    backend = DeterministicLiveBackend()
    consumer = LiveMixedTextConsumer(app_config, backend.info())
    session: CommandSession
    original_prepare = consumer.prepare_application

    def prepare_and_stop(
        handoff: MixedTextHandoff,
    ) -> PreparedMixedTextApplication | MixedTextPreparationFailure:
        prepared = original_prepare(handoff)
        session._stop_requested.set()
        return prepared

    consumer.prepare_application = prepare_and_stop  # type: ignore[method-assign]
    session = CommandSession(
        app_config,
        navigation_specs(),
        backend,
        mixed_text_consumer=consumer,
    )

    outcome, events = _run(session, "cancel-state", "all caps on")

    consumed = _one(events, MixedTextConsumed)
    assert outcome.status == "cancelled"
    assert consumed.status == "cancelled"
    assert consumed.failure_code == "cancelled_before_state_commit"
    assert not consumed.consumed
    assert not consumed.committed
    assert backend.text_calls == 0
    assert (
        session.state_store.snapshot().voice_muffin.directive_state
        == DirectiveState()
    )


def test_command_then_observation_then_text_has_exact_combined_counts() -> None:
    outcome, events, _, backend = _process("up two no space hello")

    terminal = _one(events, CommandProgramOutcome)
    consumed = _one(events, MixedTextConsumed)
    assert outcome.status == "success"
    assert terminal.completed_steps == 1
    assert terminal.observation_status == "captured"
    assert terminal.platform_effects_total == 4
    assert terminal.platform_effects_executed == 4
    assert len(backend.plans) == 2
    assert backend.plans[0].plan_id == "utt:up"
    assert isinstance(backend.plans[1].ops[0], OpText)
    assert isinstance(backend.ops[-1], OpText)
    assert backend.text_calls == 1
    assert consumed.execution_observation_present
    assert consumed.consumed and consumed.committed


def test_partial_text_is_counted_once_but_discards_directive_successor() -> None:
    backend = DeterministicLiveBackend(delivery="partial")
    outcome, events, session, _ = _process(
        "all caps on hello",
        backend=backend,
    )

    terminal = _one(events, CommandProgramOutcome)
    consumed = _one(events, MixedTextConsumed)
    assert outcome.status == "partial_failure"
    assert backend.text_calls == 1
    assert terminal.status == "partial_failure"
    assert terminal.terminal_stage == "text_effect"
    assert terminal.platform_effects_total == 1
    assert terminal.platform_effects_executed == 1
    assert terminal.text_effect_disposition == "partially_applied"
    assert terminal.text_delivery_status == "partial"
    assert terminal.text_utf16_units_confirmed == 1
    assert terminal.canonical_text_effect is None
    assert not consumed.consumed
    assert not consumed.committed
    assert consumed.state_commit_disposition == "committed"
    assert consumed.resulting_state_epoch == 1
    snapshot = session.state_store.snapshot()
    assert snapshot.voice_muffin_state_epoch == 1
    assert snapshot.voice_muffin.directive_state == DirectiveState()


# Observe-only: a password-classified target no longer refuses text delivery
# (see AGENTS.md core design decision).
def test_password_target_still_delivers_text() -> None:
    backend = DeterministicLiveBackend()
    assert backend.platform_context.focus is not None
    backend.platform_context = replace(
        backend.platform_context,
        focus=replace(
            backend.platform_context.focus,
            is_password=True,
        ),
    )

    outcome, events, _, _ = _process("private words", backend=backend)

    terminal = _one(events, CommandProgramOutcome)
    consumed = _one(events, MixedTextConsumed)
    assert outcome.status == "success"
    assert backend.text_calls == 1
    assert backend.plans[0].ops == (OpText("private words"),)
    assert terminal.failure_reason is None
    assert terminal.platform_effects_executed == 1
    assert terminal.text_delivery_status == "complete"
    assert consumed.failure_code is None
    assert consumed.consumed and consumed.committed


def test_live_utf16_bound_refuses_before_backend_or_state_preparation() -> None:
    app_config = config()
    app_config = replace(
        app_config,
        actions=replace(
            app_config.actions,
            max_live_text_utf16_units=2,
            text_cancel_chunk_utf16_units=1,
        ),
    )

    outcome, events, session, backend = _process(
        "abc",
        app_config=app_config,
    )

    consumed = _one(events, MixedTextConsumed)
    assert outcome.status == "rejected"
    assert consumed.failure_code == "text_delivery_bound_exceeded"
    assert not consumed.committed
    assert consumed.proposal_id is None
    assert consumed.state_commit_disposition == "committed"
    assert consumed.resulting_state_epoch == 1
    assert backend.text_calls == 0
    assert backend.plans == []
    assert (
        session.state_store.snapshot().voice_muffin.directive_state
        == DirectiveState()
    )


def test_missing_static_modifier_capability_rejects_before_commands() -> None:
    backend = DeterministicLiveBackend()
    backend._backend_info = replace(
        backend._backend_info,
        can_report_held_modifiers=False,
    )

    outcome, events, _, _ = _process(
        "up two no space hello",
        backend=backend,
    )

    admission = _one(events, CommandProgramAdmission)
    terminal = _one(events, CommandProgramOutcome)
    assert outcome.status == "unsupported"
    assert admission.status == "rejected"
    assert admission.reason == "modifier_state_capability_unavailable"
    assert terminal.completed_steps == 0
    assert backend.plans == []
    assert backend.ops == []
    assert backend.text_calls == 0


def test_m14f_persistent_subset_commits_without_hiding_payload_failure() -> None:
    app_config = m14f_config()
    backend = DeterministicLiveBackend()
    consumer = LiveMixedTextConsumer(app_config, backend.info())

    outcome, events, _, _ = process_m14f(
        bias_text="up all caps on no space [unk]",
        payload_result=QualityAdapterResult("no_text"),
        consumer=consumer,  # type: ignore[arg-type]
        specs=m14f_command_specs("up"),
        app_config=app_config,
        backend=backend,
    )

    terminal = _one(events, CommandProgramOutcome)
    consumed = _one(events, MixedTextConsumed)
    assert outcome.status == "partial_failure"
    assert terminal.failure_reason == "quality_payload_required"
    assert (
        outcome.terminal_stage
        == terminal.terminal_stage
        == consumed.terminal_stage
        == "payload"
    )
    assert consumed.primary_failure_reason == "quality_payload_required"
    assert (
        outcome.state_commit_role
        == terminal.state_commit_role
        == consumed.state_commit_role
        == "mixed_success"
    )
    assert consumed.handoff_kind == "persistent_after_payload_failure"
    assert consumed.consumed and consumed.committed
    assert consumed.state_commit_disposition == "committed"
    assert consumed.directive_state_effective is not None
    assert consumed.directive_state_effective.caps == "upper"
    assert backend.text_calls == 0
    assert not any(isinstance(op, OpText) for op in backend.ops)


def test_simulated_mixed_text_records_plan_and_never_claims_live_commit() -> None:
    backend = _simulated_backend()

    outcome, events, session, selected = _process(
        "all caps on hello",
        backend=backend,
    )

    terminal = _one(events, CommandProgramOutcome)
    consumed = _one(events, MixedTextConsumed)
    assert outcome.status == "success"
    assert selected.ops == [OpText("HELLO")]
    assert terminal.execution_mode == "simulated"
    assert terminal.text_effect_disposition == "simulated"
    assert terminal.text_delivery_status == "complete"
    assert terminal.effect_evidence is EffectEvidence.NOT_APPLICABLE
    assert consumed.consumed and not consumed.committed
    assert session.state_store.snapshot().voice_muffin.directive_state.caps == (
        "upper"
    )


def test_recording_mode_prepares_proposal_without_text_or_live_commit() -> None:
    app_config = config()
    backend = rich_backend()
    consumer = RecordingMixedTextConsumer(
        insertion_policy=app_config.insertion_policy,
        transcription_guidelines=app_config.transcription_guidelines,
        configuration_generation=app_config.configuration_generation,
    )

    outcome, events = process_program(
        "all caps on hello",
        backend,
        consumer=consumer,
        app_config=app_config,
    )

    terminal = _one(events, CommandProgramOutcome)
    consumed = _one(events, MixedTextConsumed)
    assert outcome.status == "success"
    assert backend.ops == []
    assert terminal.execution_mode == "recording"
    assert terminal.text_effect_disposition == "recorded_no_effect"
    assert terminal.platform_effects_total == 0
    assert consumed.consumed and not consumed.committed
    assert consumed.state_commit_disposition == "committed"
    assert (
        outcome.state_commit_role
        == terminal.state_commit_role
        == consumed.state_commit_role
        == "isolated_simulation"
    )


def test_post_effect_state_conflict_quarantines_later_mixed_text() -> None:
    app_config = config()
    backend = DeterministicLiveBackend()
    store = PostEffectConflictStore()
    consumer = LiveMixedTextConsumer(app_config, backend.info())
    session = CommandSession(
        app_config,
        navigation_specs(),
        backend,
        mixed_text_consumer=consumer,
        state_store=store,
    )

    first_outcome, first_events = _run(
        session,
        "first",
        "all caps on hello",
    )
    first_terminal = _one(first_events, CommandProgramOutcome)
    first_consumed = _one(first_events, MixedTextConsumed)
    quarantine_entered = _one(
        first_events,
        MixedTextQuarantineChanged,
    )
    assert first_outcome.status == "partial_failure"
    assert first_terminal.platform_effects_executed == 1
    assert first_consumed.state_commit_disposition == "rejected_before_swap"
    assert not first_consumed.committed
    assert session.mixed_text_quarantine is not None
    assert (
        session.mixed_text_quarantine.reason
        == "post_effect_prepared_root_conflict"
    )
    assert quarantine_entered.action == "entered"
    assert (
        quarantine_entered.reason
        == "post_effect_prepared_root_conflict"
    )

    second_outcome, second_events = _run(
        session,
        "second",
        "later words",
    )
    second_admission = _one(second_events, CommandProgramAdmission)
    blocked = _one(second_events, MixedTextQuarantineChanged)
    assert second_outcome.status == "precondition_failed"
    assert second_admission.reason == "mixed_text_quarantined"
    assert blocked.action == "blocked"
    assert blocked.utterance_id == "second"
    assert blocked.affected_utterance_id == "first"
    assert backend.text_calls == 1

    cleared = session.reset_mixed_text_quarantine()
    assert cleared is not None
    assert session.mixed_text_quarantine is None
    reset = session.events.get_nowait()
    assert isinstance(reset, MixedTextQuarantineChanged)
    assert reset.action == "explicit_reset_exit"


def test_interrupted_commit_return_resolves_a_recorded_swapped_receipt() -> None:
    app_config = config()
    backend = DeterministicLiveBackend()
    store = CommitThenRaiseStore()
    session = CommandSession(
        app_config,
        navigation_specs(),
        backend,
        mixed_text_consumer=LiveMixedTextConsumer(
            app_config,
            backend.info(),
        ),
        state_store=store,
    )

    outcome, events = _run(session, "resolved", "all caps on hello")

    consumed = _one(events, MixedTextConsumed)
    assert outcome.status == "success"
    assert consumed.consumed and consumed.committed
    assert consumed.state_commit_disposition == "committed"
    assert session.mixed_text_quarantine is None
    assert store.snapshot().voice_muffin.directive_state.caps == "upper"


def test_unresolved_commit_return_quarantines_without_state_retry() -> None:
    app_config = config()
    backend = DeterministicLiveBackend()
    store = RaiseBeforeCommitStore()
    session = CommandSession(
        app_config,
        navigation_specs(),
        backend,
        mixed_text_consumer=LiveMixedTextConsumer(
            app_config,
            backend.info(),
        ),
        state_store=store,
    )

    outcome, events = _run(session, "unresolved", "all caps on hello")

    consumed = _one(events, MixedTextConsumed)
    assert outcome.status == "partial_failure"
    assert consumed.failure_code == "commit_receipt_unresolved"
    assert consumed.state_commit_disposition is None
    assert not consumed.committed
    assert session.last_state_commit_receipt is None
    assert session.mixed_text_quarantine is not None
    assert session.mixed_text_quarantine.reason == "commit_receipt_unresolved"
    assert store.snapshot().voice_muffin_state_epoch == 0
    unresolved = session.reset_mixed_text_quarantine()
    assert unresolved is session.mixed_text_quarantine
    quarantine_events = [
        event
        for event in _drain_events(session)
        if isinstance(event, MixedTextQuarantineChanged)
    ]
    assert [event.action for event in quarantine_events] == [
        "explicit_reset_refused"
    ]


def _process(
    text: str,
    *,
    backend: DryRunBackend | None = None,
    app_config: AppConfig | None = None,
    diagnostic: bool = False,
) -> tuple[
    object,
    list[RuntimeEvent],
    CommandSession,
    DryRunBackend,
]:
    selected_backend = backend or DeterministicLiveBackend()
    selected_config = app_config or config()
    store = StateStore()
    consumer = LiveMixedTextConsumer(
        selected_config,
        selected_backend.info(),
    )
    diagnostic_events: list[RuntimeEvent] = []
    session = CommandSession(
        selected_config,
        navigation_specs(),
        selected_backend,
        mixed_text_consumer=consumer,
        state_store=store,
        diagnostic_event_sink=(
            diagnostic_events.append if diagnostic else None
        ),
    )
    outcome, events = _run(session, "utt", text)
    return (
        outcome,
        list(diagnostic_events) if diagnostic else events,
        session,
        selected_backend,
    )


def _run(
    session: CommandSession,
    utterance_id: str,
    text: str,
    *,
    diagnostic: bool = False,
) -> tuple[object, list[RuntimeEvent]]:
    diagnostic_events: list[RuntimeEvent] = []
    prior_sink = session._diagnostic_event_sink
    if diagnostic:
        def collect(event: RuntimeEvent) -> None:
            diagnostic_events.append(event)
            if prior_sink is not None:
                prior_sink(event)

        session._diagnostic_event_sink = collect
    event = replace(speech_end(), utterance_id=utterance_id)
    try:
        outcome = session.process_speech_end(
            event,
            completed_recognition_ticket(utterance_id, text),
        )
    finally:
        if diagnostic:
            session._diagnostic_event_sink = prior_sink
    events: list[RuntimeEvent] = []
    while True:
        try:
            events.append(session.events.get_nowait())
        except queue.Empty:
            return outcome, diagnostic_events if diagnostic else events


def _simulated_backend() -> DryRunBackend:
    backend = rich_backend()
    capabilities = replace(
        backend.platform_context.capabilities,
        can_insert_text=True,
    )
    backend.platform_context = replace(
        backend.platform_context,
        capabilities=capabilities,
    )
    backend._backend_info = replace(
        backend._backend_info,
        capabilities=capabilities,
    )
    return backend


def _drain_events(session: CommandSession) -> list[RuntimeEvent]:
    events: list[RuntimeEvent] = []
    while True:
        try:
            events.append(session.events.get_nowait())
        except queue.Empty:
            return events


def _one(events: list[RuntimeEvent], event_type: type[_EventT]) -> _EventT:
    values = [event for event in events if isinstance(event, event_type)]
    assert len(values) == 1
    return values[0]
