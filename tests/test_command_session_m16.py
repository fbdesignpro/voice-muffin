# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue
import time
from typing import Any, TypeVar

from voice_muffin.context.directive_state import (
    AppliedDirectiveStateOrigin,
    DirectiveState,
)
from voice_muffin.context.state_store import StateCommitReceipt, StateStore
from voice_muffin.core.config import (
    AppConfig,
    AudioConfig,
    DebugConfig,
    EndpointingConfig,
)
from voice_muffin.core.events import AudioFormat, SpeechEnd
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.recognition.model import completed_recognition_ticket
from voice_muffin.runtime.events import (
    CommandProgramResolved,
    MixedTextConsumed,
    RuntimeEvent,
)
from voice_muffin.runtime.mixed_text import RecordingMixedTextConsumer
from voice_muffin.runtime.session import CommandSession

_EventT = TypeVar("_EventT")


class RecordingDirectiveUpdateStore(StateStore):
    def __init__(self) -> None:
        super().__init__()
        self.directive_updates: list[object | None] = []

    def commit_utterance_result(self, **kwargs: Any) -> StateCommitReceipt:
        self.directive_updates.append(kwargs.get("directive_state_update"))
        return super().commit_utterance_result(**kwargs)


def test_plain_payload_proposes_unchanged_state_but_never_live_commits_it() -> None:
    outcome, events, session, consumer, config, store = _process(
        "ordinary payload words"
    )

    assert outcome.status == "success"
    handoff = consumer.handoffs[0]
    proposal = handoff.directive_transition
    assert proposal is not None
    assert proposal.identity is handoff.identity
    assert proposal.form == "plain_payload"
    assert proposal.applied == ()
    assert proposal.before == DirectiveState()
    assert proposal.effective_for_text == proposal.before
    assert proposal.state_only_successor is None
    assert proposal.catalog_identity == config.directive_catalog.identity
    assert proposal.configuration_generation == config.configuration_generation

    consumed = _one(events, MixedTextConsumed)
    assert consumed.transition_proposed
    assert consumed.transition_id == proposal.transition_id
    assert consumed.changed_directive_axes == ()
    assert consumed.pending_one_shot_slots == ()
    assert consumed.catalog_schema_version == 1
    assert consumed.catalog_locale == "en-US"
    assert consumed.configuration_generation == config.configuration_generation
    assert consumed.directive_state_before is not None
    assert consumed.directive_state_effective == consumed.directive_state_before
    assert consumed.directive_state_before.schema_version == 1
    assert consumed.directive_state_before.caps == "normal"
    assert consumed.directive_state_before.active_origins[0].kind == (
        "built_in_default"
    )
    assert consumed.consumed and not consumed.committed

    snapshot = session.state_store.snapshot()
    assert snapshot.voice_muffin_state_epoch == 1
    assert snapshot.voice_muffin.directive_state == DirectiveState()
    assert store.directive_updates == [None]
    receipt = session.last_state_commit_receipt
    assert receipt is not None and receipt.committed
    assert (receipt.previous_epoch, receipt.resulting_epoch) == (0, 1)


def test_directive_only_proposes_state_successor_without_runtime_commit() -> None:
    outcome, events, session, consumer, _, store = _process(
        "all caps on no space"
    )

    assert outcome.status == "success"
    handoff = consumer.handoffs[0]
    proposal = handoff.directive_transition
    assert proposal is not None
    assert proposal.form == "directive_only"
    assert proposal.applied_directive_ids == ("all_caps_on", "no_space")
    assert proposal.effective_for_text.caps == "upper"
    assert proposal.effective_for_text.suppress_next_boundary
    assert proposal.state_only_successor == proposal.effective_for_text
    assert proposal.pending_one_shot_slots == frozenset(
        {"next_boundary_spacing"}
    )
    assert all(
        isinstance(origin, AppliedDirectiveStateOrigin)
        for origin in proposal.effective_for_text.provenance
    )

    consumed = _one(events, MixedTextConsumed)
    assert consumed.transition_id == proposal.transition_id
    assert consumed.changed_directive_axes == ("capitalization", "spacing")
    assert consumed.pending_one_shot_slots == ("next_boundary_spacing",)
    assert consumed.directive_state_before is not None
    assert consumed.directive_state_before.caps == "normal"
    assert consumed.directive_state_effective is not None
    assert consumed.directive_state_effective.caps == "upper"
    assert consumed.directive_state_effective.suppress_next_boundary
    assert tuple(
        origin.origin_id
        for origin in consumed.directive_state_effective.active_origins
    ) == ("all_caps_on", "no_space")
    assert consumed.consumed and not consumed.committed
    assert session.state_store.snapshot().voice_muffin.directive_state == DirectiveState()
    assert store.directive_updates == [None]


def test_directive_payload_has_no_state_only_escape_or_runtime_commit() -> None:
    outcome, events, session, consumer, _, store = _process(
        "all caps on no space payload words"
    )

    assert outcome.status == "success"
    handoff = consumer.handoffs[0]
    assert handoff.payload is not None
    assert handoff.payload.text == "payload words"
    proposal = handoff.directive_transition
    assert proposal is not None
    assert proposal.form == "directive_payload"
    assert proposal.applied_directive_ids == ("all_caps_on", "no_space")
    assert proposal.effective_for_text.caps == "upper"
    assert proposal.effective_for_text.suppress_next_boundary
    assert proposal.state_only_successor is None
    assert _one(events, MixedTextConsumed).committed is False
    assert session.state_store.snapshot().voice_muffin.directive_state == DirectiveState()
    assert store.directive_updates == [None]


def test_repaired_directive_retains_auditable_evidence_through_handoff_and_event() -> None:
    outcome, events, _, consumer, _, _ = _process(
        "all caps on know caps off"
    )

    assert outcome.status == "success"
    handoff = consumer.handoffs[0]
    assert tuple(step.directive_id for step in handoff.directives) == (
        "all_caps_on",
        "caps_off",
    )
    handoff_repair = handoff.directives[1].repairs[0]
    assert handoff_repair.kind == "directive_homophone"
    assert handoff_repair.observed_tokens == ("know",)
    assert handoff_repair.canonical_tokens == ("no",)

    selected = _one(events, CommandProgramResolved)
    event_repair = selected.directives[1].repairs[0]
    assert event_repair == handoff_repair


def _process(
    text: str,
) -> tuple[
    object,
    list[RuntimeEvent],
    CommandSession,
    RecordingMixedTextConsumer,
    AppConfig,
    RecordingDirectiveUpdateStore,
]:
    config = AppConfig(
        audio=AudioConfig(),
        endpointing=EndpointingConfig(),
        debug=DebugConfig(),
    )
    consumer = RecordingMixedTextConsumer()
    store = RecordingDirectiveUpdateStore()
    diagnostic_events: list[RuntimeEvent] = []
    session = CommandSession(
        config,
        (),
        DryRunBackend(),
        mixed_text_consumer=consumer,
        state_store=store,
        diagnostic_event_sink=diagnostic_events.append,
    )
    event = _speech_end()
    outcome = session.process_speech_end(
        event,
        completed_recognition_ticket(event.utterance_id, text),
    )
    while True:
        try:
            session.events.get_nowait()
        except queue.Empty:
            return (
                outcome,
                diagnostic_events,
                session,
                consumer,
                config,
                store,
            )


def _one(events: list[RuntimeEvent], event_type: type[_EventT]) -> _EventT:
    selected = [event for event in events if isinstance(event, event_type)]
    assert len(selected) == 1
    return selected[0]


def _speech_end() -> SpeechEnd:
    now = time.monotonic()
    return SpeechEnd(
        "m16",
        now,
        now + 0.1,
        b"\0" * 320,
        AudioFormat(16000, 1, 2),
        "end_silence",
    )
