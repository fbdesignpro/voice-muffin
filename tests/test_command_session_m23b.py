# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue
from collections.abc import Callable
from dataclasses import replace
from typing import TypeVar

import pytest

from tests.test_command_session_m19 import (
    DeterministicLiveBackend,
    PostEffectConflictStore,
)
from tests.test_command_session_m23a import (
    SelectingLiveBackend,
    _place_caret_after_record,
)
from tests.test_mixed_programs import config, speech_end
from voice_muffin.commands.model import (
    CommandSpec,
    DeleteLastDictationStep,
    LastDictationTransform,
    SelectLastDictationStep,
    TransformLastDictationStep,
)
from voice_muffin.context.model import (
    SelectionContext,
    SurroundingTextContext,
)
from voice_muffin.context.state_store import StateStore
from voice_muffin.platform.base import EffectEvidence, ExecutionResult
from voice_muffin.recognition.model import completed_recognition_ticket
from voice_muffin.runtime.events import (
    LastDictationRecorded,
    PreviousDictationCommandResolved,
    RuntimeEvent,
    UtteranceOutcome,
)
from voice_muffin.runtime.live_mixed_text import LiveMixedTextConsumer
from voice_muffin.runtime.session import CommandSession

_EventT = TypeVar("_EventT")


class ObservingMutationBackend(SelectingLiveBackend):
    def __init__(self) -> None:
        super().__init__()
        self.capture_count_at_mutation: int | None = None
        self.rewrite_replacements: Callable[[str], str] | None = None

    def replace_selection_text(self, text: str) -> ExecutionResult:
        self.capture_count_at_mutation = self.capture_call_count
        result = super().replace_selection_text(text)
        rewrite = self.rewrite_replacements
        if result.status == "success" and rewrite is not None:
            surrounding = self.platform_context.surrounding_text
            assert surrounding is not None
            rewritten = rewrite(text)
            self.platform_context = replace(
                self.platform_context,
                surrounding_text=replace(
                    surrounding,
                    before=(
                        f"{surrounding.before[:-len(text)]}{rewritten}"
                    ),
                ),
            )
        return result

    def delete_selection(self) -> ExecutionResult:
        self.capture_count_at_mutation = self.capture_call_count
        return super().delete_selection()


class LandingDeleteFailureBackend(DeterministicLiveBackend):
    def delete_selection(self) -> ExecutionResult:
        result = super().delete_selection()
        if result.status != "success":
            self._apply_selection_mutation(None)
        return result


def test_record_branch_transform_updates_record_from_sent_text_without_readback() -> None:
    backend = ObservingMutationBackend()
    session = _session(backend)
    _run(session, "dictation", "nasa report")
    original = session.last_dictation
    assert original is not None
    _prepare_record_branch(backend, original.visible_text)

    outcome, events = _run(session, "cap", "cap that")

    record = session.last_dictation
    resolved = _one(events, PreviousDictationCommandResolved)
    recorded = _one(events, LastDictationRecorded)
    assert outcome.status == "success"
    assert backend.selection_mutations == [
        ("replace", original.visible_text.replace("nasa report", "Nasa Report"))
    ]
    assert backend.capture_count_at_mutation is not None
    assert backend.capture_call_count == backend.capture_count_at_mutation
    assert record is not None
    assert record.visible_text == backend.selection_mutations[-1][1]
    assert record.intrinsic_text == "Nasa Report"
    assert record.source_utterance_id == "cap"
    assert record.source_program_id == "cap:text.cap_that"
    assert resolved.verb == "cap"
    assert resolved.target_source == "record"
    assert resolved.stage == "publish"
    assert resolved.resolved
    assert recorded.disposition == "replaced_from_record_transform"
    assert (
        session.state_store.snapshot().voice_muffin.last_dictation
        == record.summary()
    )


def test_quote_then_cap_keeps_quotes_outside_the_chained_intrinsic_span() -> None:
    backend = SelectingLiveBackend()
    session = _session(backend)
    _run(session, "dictation", "alpha")

    _run_record_command(session, backend, "quote", "quote that")
    quoted = session.last_dictation
    assert quoted is not None
    assert quoted.visible_text == '"alpha"'
    assert quoted.intrinsic_text == "alpha"

    _run_record_command(session, backend, "cap", "cap that")

    record = session.last_dictation
    assert record is not None
    assert record.visible_text == '"Alpha"'
    assert record.intrinsic_text == "Alpha"


def test_quote_twice_is_success_shaped_no_op_and_restores_record_caret() -> None:
    backend = SelectingLiveBackend()
    session = _session(backend)
    _run(session, "dictation", "alpha")
    _run_record_command(session, backend, "quote", "quote that")
    record = session.last_dictation
    assert record is not None
    mutations_before = tuple(backend.selection_mutations)
    restores_before = backend.restore_count

    outcome, events = _run_record_command(
        session,
        backend,
        "quote-again",
        "quote that",
    )

    resolved = _one(events, PreviousDictationCommandResolved)
    assert outcome.status == "success"
    assert resolved.stage == "transform"
    assert resolved.reason_code == "transform_no_op"
    assert resolved.reason_classification == "pre_effect"
    assert not resolved.resolved
    assert session.last_dictation is record
    assert tuple(backend.selection_mutations) == mutations_before
    assert backend.restore_count == restores_before + 1


def test_upper_then_lower_composes_to_lowercase_not_the_original() -> None:
    backend = SelectingLiveBackend()
    session = _session(backend)
    _run(session, "dictation", "MiXeD")

    _run_record_command(session, backend, "upper", "upper that")
    _run_record_command(session, backend, "lower", "lower that")

    record = session.last_dictation
    assert record is not None
    assert record.intrinsic_text == "mixed"
    assert record.intrinsic_text != "MiXeD"


def test_cap_quote_delete_chain_rechecks_each_rewritten_record() -> None:
    backend = SelectingLiveBackend()
    session = _session(backend)
    _run(session, "dictation", "alpha")

    _run_record_command(session, backend, "cap", "cap that")
    _run_record_command(session, backend, "quote", "quote that")
    outcome, events = _run_record_command(
        session,
        backend,
        "delete",
        "delete that",
    )

    recorded = _one(events, LastDictationRecorded)
    assert outcome.status == "success"
    assert backend.selection_mutations == [
        ("replace", "Alpha"),
        ("replace", '"Alpha"'),
        ("delete", None),
    ]
    assert recorded.disposition == "cleared_after_delete"
    assert session.last_dictation is None


def test_selection_branch_multiline_transform_creates_record() -> None:
    backend = SelectingLiveBackend()
    session = _session(backend)
    _select_by_hand(backend, "first line\nsecond line")

    outcome, events = _run(session, "upper", "upper that")

    record = session.last_dictation
    recorded = _one(events, LastDictationRecorded)
    assert outcome.status == "success"
    assert backend.selection_mutations[-1] == (
        "replace",
        "FIRST LINE\nSECOND LINE",
    )
    assert record is not None
    assert record.visible_text == "FIRST LINE\nSECOND LINE"
    assert record.intrinsic_text == "FIRST LINE\nSECOND LINE"
    assert recorded.disposition == "created_from_selection_transform"


def test_selection_branch_transform_creates_record_and_chains() -> None:
    backend = SelectingLiveBackend()
    session = _session(backend)
    _select_by_hand(backend, "alpha")

    outcome, events = _run(session, "cap", "cap that")

    record = session.last_dictation
    recorded = _one(events, LastDictationRecorded)
    assert outcome.status == "success"
    assert record is not None
    assert record.visible_text == "Alpha"
    assert recorded.disposition == "created_from_selection_transform"

    _run_record_command(session, backend, "quote", "quote that")
    chained = session.last_dictation
    assert chained is not None
    assert chained.visible_text == '"Alpha"'


def test_selection_branch_transform_replaces_an_older_record() -> None:
    backend = SelectingLiveBackend()
    session = _session(backend)
    _run(session, "dictation", "stale record")
    _select_by_hand(backend, "alpha")

    outcome, events = _run(session, "cap", "cap that")

    record = session.last_dictation
    recorded = _one(events, LastDictationRecorded)
    assert outcome.status == "success"
    assert record is not None
    assert record.visible_text == "Alpha"
    assert recorded.disposition == "replaced_from_selection_transform"


def test_select_that_then_cap_reuses_the_standing_selection() -> None:
    backend = SelectingLiveBackend()
    session = _session(backend)
    _run(session, "dictation", "alpha")
    record = session.last_dictation
    assert record is not None
    _prepare_record_branch(backend, record.visible_text)

    _, select_events = _run(session, "select", "select that")
    ops_after_select = len(backend.ops)
    outcome, cap_events = _run(session, "cap", "cap that")

    assert _one(
        select_events,
        PreviousDictationCommandResolved,
    ).target_source == "record"
    cap_resolved = _one(
        cap_events,
        PreviousDictationCommandResolved,
    )
    assert outcome.status == "success"
    assert cap_resolved.target_source == "selection"
    assert len(backend.ops) == ops_after_select
    assert backend.selection_mutations[-1] == ("replace", "Alpha")


def test_selection_branch_delete_clears_record() -> None:
    backend = SelectingLiveBackend()
    session = _session(backend)
    _run(session, "dictation", "stale record")
    _select_by_hand(backend, "text from disk")

    outcome, events = _run(session, "delete", "delete that")

    resolved = _one(events, PreviousDictationCommandResolved)
    recorded = _one(events, LastDictationRecorded)
    assert outcome.status == "success"
    assert backend.selection_mutations[-1] == ("delete", None)
    assert resolved.target_source == "selection"
    assert session.last_dictation is None
    assert recorded.disposition == "cleared_after_delete"
    assert not recorded.record_present_after
    assert (
        session.state_store.snapshot().voice_muffin.last_dictation is None
    )


def test_delete_that_without_a_record_is_closed_and_sends_no_effect() -> None:
    backend = SelectingLiveBackend()
    session = _session(backend)
    backend.platform_context = replace(
        backend.platform_context,
        selection=SelectionContext(is_collapsed=True),
    )

    outcome, events = _run(session, "delete", "delete that")

    resolved = _one(events, PreviousDictationCommandResolved)
    assert outcome.status == "precondition_failed"
    assert resolved.reason_code == "no_record"
    assert resolved.reason_classification == "pre_effect"
    assert backend.selection_mutations == []
    assert not any(
        getattr(operation, "text", None) == "delete that"
        for operation in backend.ops
    )


def test_unreadable_user_selection_refuses_before_mutation() -> None:
    backend = SelectingLiveBackend()
    session = _session(backend)
    _select_by_hand(backend, "unreadable")
    backend.platform_context = replace(
        backend.platform_context,
        capabilities=replace(
            backend.platform_context.capabilities,
            can_get_selection_text=False,
        ),
    )

    outcome, events = _run(session, "cap", "cap that")

    resolved = _one(events, PreviousDictationCommandResolved)
    assert outcome.status == "precondition_failed"
    assert resolved.target_source == "selection"
    assert resolved.reason_code == "verification_unavailable"
    assert backend.selection_mutations == []


@pytest.mark.parametrize("source", ["record", "selection"])
def test_transform_no_op_is_pre_effect_in_both_branches(
    source: str,
) -> None:
    backend = SelectingLiveBackend()
    session = _session(backend)
    if source == "record":
        _run(session, "dictation", "NASA")
        record = session.last_dictation
        assert record is not None
        _prepare_record_branch(backend, record.visible_text)
    else:
        _select_by_hand(backend, "NASA")
    record_before = session.last_dictation

    outcome, events = _run(session, "cap", "cap that")

    resolved = _one(events, PreviousDictationCommandResolved)
    assert outcome.status == "success"
    assert resolved.target_source == source
    assert resolved.stage == "transform"
    assert resolved.reason_code == "transform_no_op"
    assert resolved.reason_classification == "pre_effect"
    assert backend.selection_mutations == []
    assert session.last_dictation is record_before


def test_empty_identifier_output_never_becomes_a_replacement() -> None:
    backend = SelectingLiveBackend()
    session = _session(backend)
    _select_by_hand(backend, "!!!")

    outcome, events = _run(session, "snake", "snake that")

    resolved = _one(events, PreviousDictationCommandResolved)
    assert outcome.status == "success"
    assert resolved.reason_code == "transform_no_op"
    assert backend.selection_mutations == []
    assert session.last_dictation is None


@pytest.mark.parametrize("source", ["record", "selection"])
def test_effect_failure_clears_record_and_restores_only_record_branch(
    source: str,
) -> None:
    backend = SelectingLiveBackend()
    session = _session(backend)
    if source == "record":
        _run(session, "dictation", "alpha")
        record = session.last_dictation
        assert record is not None
        _prepare_record_branch(backend, record.visible_text)
    else:
        _run(session, "dictation", "stale record")
        assert session.last_dictation is not None
        _select_by_hand(backend, "alpha")
    backend.selection_mutation_results.append(
        ExecutionResult(
            "error",
            "injected effect failure",
            executed_ops=1,
            total_ops=1,
            effect_evidence=EffectEvidence.INDETERMINATE,
        )
    )
    restores_before = backend.restore_count
    ops_before = len(backend.ops)

    outcome, events = _run(session, "cap", "cap that")

    resolved = _one(events, PreviousDictationCommandResolved)
    recorded = _one(events, LastDictationRecorded)
    assert outcome.status == "error"
    assert resolved.target_source == source
    assert resolved.stage == "effect"
    assert resolved.reason_code == "effect_failed"
    assert resolved.reason_classification == "post_effect"
    assert recorded.disposition == "cleared_post_effect_failure"
    assert session.last_dictation is None
    assert backend.selection_mutations == [("replace", "Alpha")]
    assert backend.restore_count == restores_before + int(source == "record")
    if source == "selection":
        assert len(backend.ops) == ops_before


@pytest.mark.parametrize("source", ["record", "selection"])
def test_state_publication_failure_after_effect_clears_private_record(
    source: str,
) -> None:
    backend = SelectingLiveBackend()
    store = PostEffectConflictStore()
    store.reject_next_prepared_commit = False
    session = _session(backend, state_store=store)
    _run(session, "dictation", "stale record" if source == "selection" else "alpha")
    assert session.last_dictation is not None
    if source == "record":
        record = session.last_dictation
        assert record is not None
        _prepare_record_branch(backend, record.visible_text)
    else:
        _select_by_hand(backend, "alpha")
    store.reject_next_prepared_commit = True

    outcome, events = _run(session, "cap", "cap that")

    resolved = _one(events, PreviousDictationCommandResolved)
    recorded = _one(events, LastDictationRecorded)
    assert outcome.status == "error"
    assert resolved.target_source == source
    assert resolved.stage == "publish"
    assert resolved.reason_code == "state_publication_failed"
    assert resolved.reason_classification == "post_effect"
    assert recorded.disposition == "cleared_post_effect_failure"
    assert backend.selection_mutations == [("replace", "Alpha")]
    assert session.last_dictation is None


def test_deferred_verification_uses_sent_record_then_refuses_rewritten_text() -> None:
    backend = ObservingMutationBackend()
    backend.rewrite_replacements = str.upper
    session = _session(backend)
    _select_by_hand(backend, "mixed")

    outcome, _ = _run(session, "cap", "cap that")

    record = session.last_dictation
    assert outcome.status == "success"
    assert record is not None
    assert record.visible_text == "Mixed"
    assert backend.platform_context.surrounding_text is not None
    assert backend.platform_context.surrounding_text.before.endswith("MIXED")

    follow_up, events = _run(session, "quote", "quote that")

    resolved = _one(events, PreviousDictationCommandResolved)
    assert follow_up.status == "precondition_failed"
    assert resolved.stage == "adjacency"
    assert resolved.reason_code == "text_not_adjacent"
    # The refusal carries the exact captured tail so the log shows the
    # rewritten text that defeated the adjacency check.
    assert resolved.diagnostic_before_edge == "contiguous"
    assert resolved.diagnostic_before_tail is not None
    assert resolved.diagnostic_before_tail.endswith("MIXED")
    assert len(resolved.diagnostic_before_tail) <= 16
    assert backend.selection_mutations == [("replace", "Mixed")]


def test_delete_has_no_post_effect_document_readback() -> None:
    backend = ObservingMutationBackend()
    session = _session(backend)
    _select_by_hand(backend, "remove me")

    outcome, _ = _run(session, "delete", "delete that")

    assert outcome.status == "success"
    assert backend.capture_count_at_mutation is not None
    assert backend.capture_call_count == backend.capture_count_at_mutation


def test_delete_effect_failure_retry_refuses_no_record() -> None:
    backend = LandingDeleteFailureBackend()
    session = _session(backend)
    _run(session, "first", "same text")
    _run(session, "dictation", "same text")
    record = session.last_dictation
    assert record is not None
    _prepare_record_branch(backend, record.visible_text)
    surrounding = backend.platform_context.surrounding_text
    assert surrounding is not None
    backend.platform_context = replace(
        backend.platform_context,
        surrounding_text=replace(
            surrounding,
            before=f"{record.visible_text}{record.visible_text}",
        ),
    )
    backend.selection_mutation_results.append(
        ExecutionResult(
            "error",
            "effect landed but completion failed",
            executed_ops=1,
            total_ops=1,
            effect_evidence=EffectEvidence.INDETERMINATE,
        )
    )

    first, first_events = _run(session, "delete", "delete that")
    second, second_events = _run(session, "retry", "delete that")

    assert first.status == "error"
    assert _one(
        first_events,
        PreviousDictationCommandResolved,
    ).reason_code == "effect_failed"
    assert second.status == "precondition_failed"
    assert _one(
        second_events,
        PreviousDictationCommandResolved,
    ).reason_code == "no_record"
    assert backend.selection_mutations == [("delete", None)]
    assert backend.platform_context.surrounding_text is not None
    assert (
        backend.platform_context.surrounding_text.before
        == record.visible_text
    )


def _session(
    backend: SelectingLiveBackend,
    *,
    state_store: StateStore | None = None,
) -> CommandSession:
    app_config = config()
    return CommandSession(
        app_config,
        _last_dictation_specs(),
        backend,
        mixed_text_consumer=LiveMixedTextConsumer(
            app_config,
            backend.info(),
        ),
        state_store=state_store or StateStore(),
    )


def _last_dictation_specs() -> tuple[CommandSpec, ...]:
    transforms: tuple[LastDictationTransform, ...] = (
        "cap",
        "upper",
        "lower",
        "quote",
        "snake",
        "kebab",
        "camel",
        "pascal",
        "title",
    )
    return (
        CommandSpec(
            id="text.select_that",
            spoken_patterns=("select that",),
            slots={},
            steps=(SelectLastDictationStep(),),
            auto_release=False,
            window_precondition=True,
        ),
        *(
            CommandSpec(
                id=f"text.{transform}_that",
                spoken_patterns=(f"{transform} that",),
                slots={},
                steps=(TransformLastDictationStep(transform),),
                auto_release=False,
                window_precondition=True,
            )
            for transform in transforms
        ),
        CommandSpec(
            id="text.delete_that",
            spoken_patterns=("delete that",),
            slots={},
            steps=(DeleteLastDictationStep(),),
            risk="medium",
            auto_release=False,
            window_precondition=True,
        ),
    )


def _prepare_record_branch(
    backend: SelectingLiveBackend,
    visible_text: str,
) -> None:
    _place_caret_after_record(backend, visible_text)
    backend.selection_readback = visible_text


def _run_record_command(
    session: CommandSession,
    backend: SelectingLiveBackend,
    utterance_id: str,
    text: str,
) -> tuple[UtteranceOutcome, list[RuntimeEvent]]:
    record = session.last_dictation
    assert record is not None
    _prepare_record_branch(backend, record.visible_text)
    return _run(session, utterance_id, text)


def _select_by_hand(
    backend: SelectingLiveBackend,
    text: str,
) -> None:
    backend.platform_context = replace(
        backend.platform_context,
        selection=SelectionContext(
            text=text,
            is_collapsed=False,
        ),
        surrounding_text=SurroundingTextContext(
            before="prefix ",
            selected=text,
            after=" suffix",
            before_edge="contiguous",
            after_edge="contiguous",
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
