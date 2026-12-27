# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue
from collections.abc import Callable
from dataclasses import replace
from typing import TypeVar

from tests.test_command_session_m19 import (
    DeterministicLiveBackend,
    PostEffectConflictStore,
)
from tests.test_mixed_programs import config, speech_end
from voice_muffin.commands.model import (
    ActionPlan,
    Chord,
    CommandSpec,
    OpKeyTap,
    OpText,
    SelectLastDictationStep,
)
from voice_muffin.context.model import (
    SelectionContext,
    SurroundingTextContext,
)
from voice_muffin.context.state_store import StateStore
from voice_muffin.core.config import AppConfig
from voice_muffin.platform.base import ExecutionResult
from voice_muffin.recognition.model import completed_recognition_ticket
from voice_muffin.runtime.events import (
    LastDictationRecorded,
    PreviousDictationCommandResolved,
    RuntimeEvent,
    UtteranceOutcome,
)
from voice_muffin.runtime.live_mixed_text import LiveMixedTextConsumer
from voice_muffin.runtime.mixed_text import (
    MixedTextHandoff,
    MixedTextPreparationFailure,
    PreparedMixedTextApplication,
)
from voice_muffin.runtime.session import CommandSession
from voice_muffin.transcription.model import TextInsertionProposal

_EventT = TypeVar("_EventT")


class SelectingLiveBackend(DeterministicLiveBackend):
    def __init__(self) -> None:
        super().__init__()
        self.selection_readback: str | None = None
        self.restore_count = 0

    def execute(
        self,
        plan: ActionPlan,
        cancel=None,  # type: ignore[no-untyped-def]
    ) -> ExecutionResult:
        result = super().execute(plan, cancel=cancel)
        if result.status != "success" or len(plan.ops) != 1:
            return result
        operation = plan.ops[0]
        if not isinstance(operation, OpKeyTap):
            return result
        if (
            operation.chord.key == "left"
            and operation.chord.mods == frozenset({"shift"})
        ):
            text = self.selection_readback
            self.platform_context = replace(
                self.platform_context,
                selection=SelectionContext(
                    text=text,
                    is_collapsed=False,
                ),
                surrounding_text=SurroundingTextContext(
                    selected=text or "",
                    before_edge="contiguous",
                    after_edge="contiguous",
                ),
            )
        elif operation.chord == Chord(key="right"):
            self.restore_count += 1
            self.platform_context = replace(
                self.platform_context,
                selection=SelectionContext(is_collapsed=True),
            )
        return result


class DelayedReadbackBackend(SelectingLiveBackend):
    def __init__(self, readbacks: list[str | None]) -> None:
        super().__init__()
        self._readbacks = readbacks
        self.readback_capture_count = 0

    def capture_context(self, request):  # type: ignore[no-untyped-def]
        if request.reason == "execution_observation" and self._readbacks:
            text = self._readbacks.pop(0)
            self.readback_capture_count += 1
            self.platform_context = replace(
                self.platform_context,
                selection=SelectionContext(
                    text=text,
                    is_collapsed=False,
                ),
            )
        return super().capture_context(request)


def test_committed_dictation_publishes_matching_record_and_summary() -> None:
    backend = SelectingLiveBackend()
    diagnostic_events: list[RuntimeEvent] = []
    session = _session(
        backend,
        diagnostic_event_sink=diagnostic_events.append,
    )

    outcome, events = _run(session, "dictation", "hello")

    record = session.last_dictation
    recorded = _one(events, LastDictationRecorded)
    diagnostic_recorded = _one(
        diagnostic_events,
        LastDictationRecorded,
    )
    assert outcome.status == "success"
    assert record is not None
    assert record.visible_text == "hello"
    assert record.intrinsic_text == "hello"
    assert record.execution_mode == "live"
    assert record.source_utterance_id == "dictation"
    assert recorded.disposition == "created_from_dictation"
    assert recorded.record_present_after
    assert not hasattr(recorded, "text")
    assert recorded.diagnostic_visible_text == "hello"
    assert recorded.diagnostic_intrinsic_text == "hello"
    assert diagnostic_recorded.diagnostic_visible_text == "hello"
    assert diagnostic_recorded.diagnostic_intrinsic_text == "hello"
    snapshot = session.state_store.snapshot()
    assert snapshot.voice_muffin_state_epoch == 1
    assert snapshot.voice_muffin.last_dictation == record.summary()


def test_new_committed_dictation_replaces_the_single_record() -> None:
    backend = SelectingLiveBackend()
    session = _session(backend)
    _run(session, "first", "hello")
    first = session.last_dictation

    _, events = _run(session, "second", "world")

    second = session.last_dictation
    recorded = _one(events, LastDictationRecorded)
    assert first is not None and second is not None
    assert second.source_utterance_id == "second"
    assert second is not first
    assert recorded.disposition == "replaced_from_dictation"
    assert (
        session.state_store.snapshot().voice_muffin.last_dictation
        == second.summary()
    )


def test_select_that_uses_record_branch_and_does_not_publish_state() -> None:
    backend = SelectingLiveBackend()
    session = _session(backend)
    _run(session, "dictation", "hello")
    record = session.last_dictation
    assert record is not None
    before_epoch = session.state_store.snapshot().voice_muffin_state_epoch
    before_ops = len(backend.ops)
    _place_caret_after_record(backend, record.visible_text)
    backend.selection_readback = record.visible_text

    outcome, events = _run(session, "select", "select that")

    resolved = _one(events, PreviousDictationCommandResolved)
    assert outcome.status == "success"
    assert resolved.resolved
    assert resolved.target_source == "record"
    assert resolved.stage == "verified"
    assert resolved.reason_code is None
    assert session.last_dictation is record
    assert (
        session.state_store.snapshot().voice_muffin_state_epoch
        == before_epoch
    )
    selection_ops = backend.ops[before_ops:]
    assert selection_ops == [
        OpKeyTap(
            Chord(key="left", mods=frozenset({"shift"})),
            repeat=record.visible_utf16_units,
        )
    ]
    assert not any(isinstance(operation, OpText) for operation in selection_ops)


def test_select_that_rechecks_a_transient_post_selection_mismatch() -> None:
    backend = DelayedReadbackBackend(["o", "llo", "hello"])
    diagnostic_events: list[RuntimeEvent] = []
    session = _session(
        backend,
        diagnostic_event_sink=diagnostic_events.append,
    )
    _run(session, "dictation", "hello")
    record = session.last_dictation
    assert record is not None
    _place_caret_after_record(backend, record.visible_text)
    backend.selection_readback = record.visible_text
    before_ops = len(backend.ops)

    outcome, events = _run(session, "select", "select that")

    resolved = _one(events, PreviousDictationCommandResolved)
    diagnostic_resolved = _one(
        diagnostic_events,
        PreviousDictationCommandResolved,
    )
    assert outcome.status == "success"
    assert resolved.resolved
    assert resolved.target_source == "record"
    assert backend.readback_capture_count == 3
    assert backend.restore_count == 0
    assert resolved.diagnostic_expected_text == "hello"
    assert resolved.diagnostic_readback_texts == ("o", "llo", "hello")
    assert diagnostic_resolved.diagnostic_expected_text == "hello"
    assert diagnostic_resolved.diagnostic_readback_texts == (
        "o",
        "llo",
        "hello",
    )
    assert backend.ops[before_ops:] == [
        OpKeyTap(
            Chord(key="left", mods=frozenset({"shift"})),
            repeat=record.visible_utf16_units,
        )
    ]


def test_select_that_is_closed_when_no_record_exists() -> None:
    backend = SelectingLiveBackend()
    session = _session(backend)

    outcome, events = _run(session, "select", "select that")

    resolved = _one(events, PreviousDictationCommandResolved)
    assert outcome.status == "precondition_failed"
    assert not resolved.resolved
    assert resolved.reason_code == "no_record"
    assert resolved.target_source == "record"
    assert resolved.reason_classification == "pre_effect"
    assert backend.text_calls == 0
    assert backend.ops == []
    assert session.state_store.snapshot().voice_muffin_state_epoch == 0


def test_select_that_uses_standing_selection_without_record_or_keys() -> None:
    backend = SelectingLiveBackend()
    selected = "first line\nsecond \U0001f600"
    backend.platform_context = replace(
        backend.platform_context,
        focus=replace(
            backend.platform_context.focus,
            is_editable=False,
        ),
        selection=SelectionContext(
            text=selected,
            is_collapsed=False,
        ),
    )
    session = _session(backend)

    outcome, events = _run(session, "select", "select that")

    resolved = _one(events, PreviousDictationCommandResolved)
    assert outcome.status == "success"
    assert resolved.resolved
    assert resolved.target_source == "selection"
    assert backend.ops == []
    assert session.last_dictation is None
    assert session.state_store.snapshot().voice_muffin_state_epoch == 0


def test_selection_branch_refusal_leaves_user_selection_untouched() -> None:
    backend = SelectingLiveBackend()
    selected = SelectionContext(
        text="leave this selected",
        is_collapsed=False,
    )
    backend.platform_context = replace(
        backend.platform_context,
        selection=selected,
        capabilities=replace(
            backend.platform_context.capabilities,
            can_get_selection_text=False,
        ),
    )
    session = _session(backend)

    outcome, events = _run(session, "select", "select that")

    resolved = _one(events, PreviousDictationCommandResolved)
    assert outcome.status == "precondition_failed"
    assert resolved.reason_code == "verification_unavailable"
    assert resolved.target_source == "selection"
    assert backend.platform_context.selection is selected
    assert backend.ops == []
    assert session.state_store.snapshot().voice_muffin_state_epoch == 0


def test_unknown_selection_state_sends_no_keys_and_reports_unresolved() -> None:
    backend = SelectingLiveBackend()
    backend.platform_context = replace(
        backend.platform_context,
        selection=SelectionContext(is_collapsed=None),
    )
    session = _session(backend)

    outcome, events = _run(session, "select", "select that")

    resolved = _one(events, PreviousDictationCommandResolved)
    assert outcome.status == "precondition_failed"
    assert resolved.reason_code == "selection_state_unknown"
    assert resolved.target_source == "unresolved"
    assert backend.ops == []
    assert session.state_store.snapshot().voice_muffin_state_epoch == 0


def test_post_selection_mismatch_restores_caret_and_preserves_record() -> None:
    backend = SelectingLiveBackend()
    session = _session(backend)
    _run(session, "dictation", "hello")
    record = session.last_dictation
    assert record is not None
    _place_caret_after_record(backend, record.visible_text)
    backend.selection_readback = record.visible_text.upper()
    before_epoch = session.state_store.snapshot().voice_muffin_state_epoch
    before_ops = len(backend.ops)

    outcome, events = _run(session, "select", "select that")

    resolved = _one(events, PreviousDictationCommandResolved)
    assert outcome.status == "precondition_failed"
    assert resolved.reason_code == "selection_mismatch"
    assert resolved.target_source == "record"
    assert resolved.reason_classification == "pre_effect"
    assert backend.restore_count == 1
    assert backend.platform_context.selection is not None
    assert backend.platform_context.selection.is_collapsed is True
    assert session.last_dictation is record
    assert (
        session.state_store.snapshot().voice_muffin_state_epoch
        == before_epoch
    )
    assert [operation.chord.key for operation in backend.ops[before_ops:]] == [
        "left",
        "right",
    ]
    assert not any(
        isinstance(operation, OpText)
        for operation in backend.ops[before_ops:]
    )


def test_rejected_success_root_creates_no_record_and_that_reports_no_record() -> None:
    backend = SelectingLiveBackend()
    store = PostEffectConflictStore()
    session = _session(backend, state_store=store)

    first, _ = _run(session, "dictation", "hello")
    second, events = _run(session, "select", "select that")

    assert first.status == "partial_failure"
    assert session.last_dictation is None
    assert second.status == "precondition_failed"
    assert _one(
        events,
        PreviousDictationCommandResolved,
    ).reason_code == "no_record"


def test_privacy_denial_inserts_normally_but_suppresses_record() -> None:
    app_config = config()
    app_config = replace(
        app_config,
        debug=replace(
            app_config.debug,
            allow_sensitive_transcript_text=False,
        ),
    )
    backend = SelectingLiveBackend()
    session = _session(backend, app_config=app_config)

    outcome, events = _run(session, "private", "hello")

    recorded = _one(events, LastDictationRecorded)
    assert outcome.status == "success"
    assert backend.text_calls == 1
    assert session.last_dictation is None
    assert recorded.disposition == "suppressed_privacy"
    assert not recorded.record_present_after
    assert (
        session.state_store.snapshot().voice_muffin.last_dictation is None
    )


def test_empty_intrinsic_span_inserts_normally_but_suppresses_record() -> None:
    app_config = config()
    backend = SelectingLiveBackend()
    consumer = LiveMixedTextConsumer(app_config, backend.info())
    original_prepare = consumer.prepare_application

    def prepare_boundary_only(
        handoff: MixedTextHandoff,
    ) -> PreparedMixedTextApplication | MixedTextPreparationFailure:
        prepared = original_prepare(handoff)
        if isinstance(prepared, MixedTextPreparationFailure):
            return prepared
        proposal = prepared.proposal
        request = prepared.guarded_text_request
        assert isinstance(proposal, TextInsertionProposal)
        assert request is not None
        boundary_only = replace(
            proposal,
            rendered_text=" ",
            intrinsic_span=(1, 1),
            output_length=1,
        )
        return replace(
            prepared,
            proposal=boundary_only,
            guarded_text_request=replace(request, text=" "),
            # The retained render basis describes the real proposal, not
            # this fabricated one, so it cannot travel with it.
            render_basis=None,
        )

    consumer.prepare_application = prepare_boundary_only  # type: ignore[method-assign]
    session = _session(
        backend,
        app_config=app_config,
        consumer=consumer,
    )

    outcome, events = _run(session, "boundary", "hello")

    recorded = _one(events, LastDictationRecorded)
    assert outcome.status == "success"
    assert backend.ops == [OpText(" ")]
    assert session.last_dictation is None
    assert recorded.disposition == "suppressed_empty_intrinsic"
    assert (
        session.state_store.snapshot().voice_muffin.last_dictation is None
    )


# Observe-only: a password target keeps its last-dictation record; the
# "known_password" reliability literal stays constructible
# (see AGENTS.md core design decision).
def test_password_record_preparation_is_not_suppressed() -> None:
    app_config = config()
    backend = SelectingLiveBackend()
    consumer = LiveMixedTextConsumer(app_config, backend.info())
    captured: list[PreparedMixedTextApplication] = []
    original_prepare = consumer.prepare_application

    def capture_prepared(
        handoff: MixedTextHandoff,
    ) -> PreparedMixedTextApplication | MixedTextPreparationFailure:
        prepared = original_prepare(handoff)
        if isinstance(prepared, PreparedMixedTextApplication):
            captured.append(prepared)
        return prepared

    consumer.prepare_application = capture_prepared  # type: ignore[method-assign]
    session = _session(
        backend,
        app_config=app_config,
        consumer=consumer,
    )
    _run(session, "dictation", "hello")
    application = captured[0]
    request = application.guarded_text_request
    insertion_context = application.insertion_context
    assert request is not None
    assert insertion_context is not None
    password_target = replace(
        request.final_target,
        password=True,
        reliability="known_password",
    )
    password_application = replace(
        application,
        guarded_text_request=replace(
            request,
            final_target=password_target,
        ),
        insertion_context=replace(
            insertion_context,
            final_target=password_target,
        ),
    )

    update = session._prepare_last_dictation_update(
        password_application
    )

    assert update is not None
    assert update.record is not None
    assert update.record.visible_text == "hello"
    assert update.suppression is None


def test_backend_poison_clears_private_record_and_next_publication_summary() -> None:
    backend = SelectingLiveBackend()
    session = _session(backend)
    _run(session, "dictation", "hello")
    assert session.last_dictation is not None
    assert (
        session.state_store.snapshot().voice_muffin.last_dictation is not None
    )
    backend._effect_authority.publish_poison(
        "test_poison",
        "test",
    )

    _run(session, "directive", "caps on")

    assert session.last_dictation is None
    assert (
        session.state_store.snapshot().voice_muffin.last_dictation is None
    )


def _session(
    backend: DeterministicLiveBackend,
    *,
    app_config: AppConfig | None = None,
    state_store: StateStore | None = None,
    consumer: LiveMixedTextConsumer | None = None,
    diagnostic_event_sink: Callable[[RuntimeEvent], None] | None = None,
) -> CommandSession:
    selected_config = app_config or config()
    return CommandSession(
        selected_config,
        (_select_that_spec(),),
        backend,
        mixed_text_consumer=(
            consumer
            or LiveMixedTextConsumer(selected_config, backend.info())
        ),
        state_store=state_store or StateStore(),
        diagnostic_event_sink=diagnostic_event_sink,
    )


def _select_that_spec() -> CommandSpec:
    return CommandSpec(
        id="text.select_that",
        spoken_patterns=("select that",),
        slots={},
        steps=(SelectLastDictationStep(),),
        auto_release=False,
        window_precondition=True,
    )


def _place_caret_after_record(
    backend: SelectingLiveBackend,
    visible_text: str,
) -> None:
    backend.platform_context = replace(
        backend.platform_context,
        selection=SelectionContext(is_collapsed=True),
        surrounding_text=SurroundingTextContext(
            before=visible_text,
            before_edge="contiguous",
            after_edge="document_edge",
        ),
    )


def _run(
    session: CommandSession,
    utterance_id: str,
    text: str,
) -> tuple[UtteranceOutcome, list[RuntimeEvent]]:
    event = replace(speech_end(), utterance_id=utterance_id)
    outcome = session.process_speech_end(
        event,
        completed_recognition_ticket(utterance_id, text),
    )
    events: list[RuntimeEvent] = []
    while True:
        try:
            events.append(session.events.get_nowait())
        except queue.Empty:
            return outcome, events


def _one(
    events: list[RuntimeEvent],
    event_type: type[_EventT],
) -> _EventT:
    values = [event for event in events if isinstance(event, event_type)]
    assert len(values) == 1
    return values[0]
