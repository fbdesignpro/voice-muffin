# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
from dataclasses import FrozenInstanceError
from types import MethodType
from typing import Any

import pytest

from voice_muffin.context.model import LastDictationSummary, VoiceMuffinContext
from voice_muffin.context.state_store import (
    LastDictationSummaryUpdate,
    StateCommitReceipt,
    StateSnapshot,
    StateStore,
    UtteranceStateTransaction,
)


def test_last_dictation_summary_publish_preserve_and_clear_are_explicit() -> None:
    store = StateStore()
    summary = LastDictationSummary(
        present=True,
        intrinsic_length=5,
        visible_length=6,
        execution_mode="live",
        source_utterance_id="dictation",
    )

    published = store.commit_utterance_result(
        transaction=_transaction("publish-summary"),
        prior_utterance="dictation",
        prior_command=None,
        last_dictation_update=LastDictationSummaryUpdate(summary),
    )
    preserved = store.commit_utterance_result(
        transaction=_transaction("preserve-summary"),
        prior_utterance="unrelated",
        prior_command=None,
    )
    assert published.committed and preserved.committed
    assert store.snapshot().voice_muffin.last_dictation is summary

    cleared = store.commit_utterance_result(
        transaction=_transaction("clear-summary"),
        prior_utterance="clear",
        prior_command=None,
        last_dictation_update=LastDictationSummaryUpdate(None),
    )

    assert cleared.committed
    assert store.snapshot().voice_muffin.last_dictation is None


def test_commit_updates_one_complete_bounded_successor() -> None:
    store = StateStore(recent_actions_history=2)

    first = store.commit_utterance_result(
        transaction=_transaction("utterance-1"),
        prior_utterance="utterance-1",
        prior_command="command-1",
        plan_outcome="success-1",
        mic_state="asleep",
    )
    first_snapshot = store.snapshot()
    second = store.commit_utterance_result(
        transaction=_transaction("utterance-2"),
        prior_utterance="utterance-2",
        prior_command="command-2",
        plan_outcome="failure-2",
    )
    second_snapshot = store.snapshot()
    third = store.commit_utterance_result(
        transaction=_transaction("utterance-3"),
        prior_utterance="utterance-3",
        prior_command=None,
        plan_outcome=None,
        mic_state="awake",
    )
    third_snapshot = store.snapshot()

    assert first.disposition == "committed"
    assert second.disposition == "committed"
    assert third.disposition == "committed"
    assert first_snapshot.voice_muffin_state_epoch == first.resulting_epoch == 1
    assert second_snapshot.voice_muffin_state_epoch == second.resulting_epoch == 2
    assert third_snapshot.voice_muffin_state_epoch == third.resulting_epoch == 3
    assert third_snapshot.voice_muffin == VoiceMuffinContext(
        mic_state="awake",
        prior_utterance="utterance-3",
        prior_command=None,
        recent_actions=("success-1", "failure-2"),
    )


def test_snapshot_and_recent_history_are_immutable() -> None:
    store = StateStore()
    receipt = store.commit_utterance_result(
        transaction=_transaction("utterance"),
        prior_utterance="utterance",
        prior_command="command",
        plan_outcome="success",
    )
    snapshot = store.snapshot()

    assert receipt.committed
    with pytest.raises(FrozenInstanceError):
        snapshot.voice_muffin_state_epoch = 10
    with pytest.raises(FrozenInstanceError):
        snapshot.voice_muffin.recent_actions = ()
    with pytest.raises(AttributeError):
        snapshot.voice_muffin.recent_actions.append("mutated")  # type: ignore[attr-defined]

    assert store.snapshot() == snapshot


@pytest.mark.parametrize(
    "method_name",
    [
        "_build_recent_actions",
        "_build_voice_muffin",
        "_build_root",
        "_validate_root",
    ],
)
def test_failure_during_successor_construction_returns_rejection_and_preserves_root(
    method_name: str,
) -> None:
    store = StateStore()
    old_root = store.snapshot()
    entered = threading.Event()
    release = threading.Event()
    reader_finished = threading.Event()
    receipts: list[StateCommitReceipt] = []

    original = getattr(store, method_name)

    def fail(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        entered.set()
        release.wait(timeout=2)
        raise InjectedFailure(method_name)

    setattr(
        store,
        method_name,
        MethodType(fail, store) if method_name != "_validate_root" else fail,
    )

    def commit() -> None:
        receipts.append(
            store.commit_utterance_result(
                transaction=_transaction(f"failure-{method_name}"),
                prior_utterance="new utterance",
                prior_command="new command",
                plan_outcome="new outcome",
                mic_state="asleep",
            )
        )

    observed: list[StateSnapshot] = []

    def read() -> None:
        observed.append(store.snapshot())
        reader_finished.set()

    writer = threading.Thread(target=commit)
    writer.start()
    assert entered.wait(timeout=1)
    reader = threading.Thread(target=read)
    reader.start()
    assert not reader_finished.wait(timeout=0.05)

    release.set()
    writer.join(timeout=1)
    reader.join(timeout=1)
    setattr(store, method_name, original)

    assert len(receipts) == 1
    assert receipts[0].disposition == "rejected_before_swap"
    assert (
        receipts[0].diagnostic_code
        == "successor_build_or_validation_failed"
    )
    assert observed == [old_root]
    assert store.snapshot() is old_root


def test_failure_after_root_swap_is_a_committed_diagnostic_receipt() -> None:
    store = StateStore()

    def fail_after_swap(self: StateStore, successor: StateSnapshot) -> None:
        del self, successor
        raise InjectedFailure("after root swap")

    store._after_root_swap = MethodType(  # type: ignore[method-assign]
        fail_after_swap,
        store,
    )

    receipt = store.commit_utterance_result(
        transaction=_transaction("after-swap"),
        prior_utterance="new utterance",
        prior_command="new command",
        plan_outcome="success",
        mic_state="asleep",
    )

    assert receipt.disposition == "committed_with_diagnostic_error"
    assert receipt.diagnostic_code == "post_swap_diagnostic_failed"
    assert store.receipt_for("state:after-swap") == receipt
    committed = store.snapshot()
    assert committed.voice_muffin_state_epoch == 1
    assert committed.voice_muffin.prior_utterance == "new utterance"
    assert committed.voice_muffin.prior_command == "new command"
    assert committed.voice_muffin.recent_actions == ("success",)
    assert committed.voice_muffin.mic_state == "asleep"


def test_concurrent_reader_never_observes_half_committed_result() -> None:
    store = StateStore()
    stop = threading.Event()
    failures: list[StateSnapshot] = []

    def read_repeatedly() -> None:
        while not stop.is_set():
            snapshot = store.snapshot()
            epoch = snapshot.voice_muffin_state_epoch
            state = snapshot.voice_muffin
            if epoch == 0:
                valid = state == VoiceMuffinContext()
            else:
                valid = (
                    state.prior_utterance == f"utterance-{epoch}"
                    and state.prior_command == f"command-{epoch}"
                    and state.recent_actions[-1] == f"outcome-{epoch}"
                    and state.mic_state == ("asleep" if epoch % 2 else "awake")
                )
            if not valid:
                failures.append(snapshot)
                return

    reader = threading.Thread(target=read_repeatedly)
    reader.start()
    try:
        for epoch in range(1, 101):
            receipt = store.commit_utterance_result(
                transaction=_transaction(f"utterance-{epoch}"),
                prior_utterance=f"utterance-{epoch}",
                prior_command=f"command-{epoch}",
                plan_outcome=f"outcome-{epoch}",
                mic_state="asleep" if epoch % 2 else "awake",
            )
            assert receipt.committed
    finally:
        stop.set()
        reader.join(timeout=1)

    assert failures == []


def test_invalid_initial_state_and_history_bound_are_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        StateStore(recent_actions_history=-1)
    with pytest.raises(ValueError, match="history bound"):
        StateStore(
            recent_actions_history=1,
            initial_state=StateSnapshot(
                voice_muffin=VoiceMuffinContext(recent_actions=("one", "two"))
            ),
        )


def _transaction(utterance_id: str) -> UtteranceStateTransaction:
    return UtteranceStateTransaction(
        state_transaction_id=f"state:{utterance_id}",
        utterance_id=utterance_id,
        program_identity=None,
        configuration_generation=None,
    )


class InjectedFailure(RuntimeError):
    pass
