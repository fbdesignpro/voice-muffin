# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
from dataclasses import replace

import pytest

from voice_muffin.commands.model import ProgramExecutionIdentity, TokenSpan
from voice_muffin.context.directive_state import DirectiveState
from voice_muffin.context.model import VoiceMuffinContext
from voice_muffin.context.state_store import (
    DirectiveStateUpdate,
    PreparedStateCommit,
    StateCommitReceipt,
    StatePrepareRejected,
    StateSnapshot,
    StateStore,
    UtteranceStateTransaction,
)
from voice_muffin.directives.catalog import load_default_directive_catalog
from voice_muffin.directives.interpreter import (
    DirectiveStateInterpreter,
    DirectiveTransitionProposal,
)
from voice_muffin.directives.model import DirectiveStep


def test_valid_directive_update_commits_with_history_in_one_root_and_epoch() -> None:
    store = StateStore()
    proposal = _state_only_proposal()
    transaction, update = _transaction_and_update(proposal, "valid")

    prepared = store.prepare_utterance_result(
        transaction=transaction,
        prior_utterance="utterance",
        prior_command="command",
        plan_outcome="history",
        mic_state="asleep",
        directive_state_update=update,
    )

    assert isinstance(prepared, PreparedStateCommit)
    assert store.snapshot() == StateSnapshot()
    receipt = store.commit_prepared(prepared)
    snapshot = store.snapshot()
    assert receipt.disposition == "committed"
    assert receipt.previous_epoch == 0
    assert receipt.resulting_epoch == 1
    assert snapshot.voice_muffin_state_epoch == 1
    assert snapshot.voice_muffin.directive_state == proposal.state_only_successor
    assert snapshot.voice_muffin.prior_utterance == "utterance"
    assert snapshot.voice_muffin.prior_command == "command"
    assert snapshot.voice_muffin.recent_actions == ("history",)
    assert snapshot.voice_muffin.mic_state == "asleep"
    assert store.receipt_for(transaction.state_transaction_id) == receipt


def test_no_update_preserves_directive_state_while_committing_terminal_history() -> None:
    initial = _state_only_proposal().state_only_successor
    assert initial is not None
    store = StateStore(
        initial_state=StateSnapshot(
            voice_muffin=VoiceMuffinContext(directive_state=initial)
        )
    )
    transaction = UtteranceStateTransaction(
        "state:no-update",
        "no-update",
        None,
        None,
    )

    receipt = store.commit_utterance_result(
        transaction=transaction,
        prior_utterance="next",
        prior_command=None,
    )

    assert receipt.committed
    assert store.snapshot().voice_muffin.directive_state == initial
    assert store.snapshot().voice_muffin.prior_utterance == "next"


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ("epoch", "state_epoch_mismatch"),
        ("transition", "transition_id_mismatch"),
        ("configuration", "configuration_generation_mismatch"),
        ("identity", "program_identity_mismatch"),
        ("fingerprint", "before_state_fingerprint_mismatch"),
    ],
)
def test_stale_or_mismatched_update_is_rejected_without_partial_state(
    change: str,
    code: str,
) -> None:
    store = StateStore()
    proposal = _state_only_proposal()
    transaction, update = _transaction_and_update(proposal, change)
    if change == "epoch":
        update = replace(update, expected_state_epoch=1)
    elif change == "transition":
        transaction = replace(transaction, transition_id="different-transition")
    elif change == "configuration":
        transaction = replace(
            transaction,
            configuration_generation="config:different",
        )
    elif change == "identity":
        equal_but_distinct = replace(proposal.identity)
        transaction = replace(transaction, program_identity=equal_but_distinct)
    elif change == "fingerprint":
        object.__setattr__(update, "before_state_fingerprint", "0" * 64)

    old_root = store.snapshot()
    receipt = store.commit_utterance_result(
        transaction=transaction,
        prior_utterance="should-not-land",
        prior_command="should-not-land",
        directive_state_update=update,
    )

    assert receipt.disposition == "rejected_before_swap"
    assert receipt.diagnostic_code == code
    assert receipt.resulting_epoch is None
    assert store.snapshot() is old_root


def test_before_state_mismatch_rejects_without_rebase() -> None:
    proposal = _state_only_proposal()
    changed = proposal.state_only_successor
    assert changed is not None
    store = StateStore(
        initial_state=StateSnapshot(
            voice_muffin=VoiceMuffinContext(directive_state=changed)
        )
    )
    transaction, update = _transaction_and_update(proposal, "before")

    receipt = store.commit_utterance_result(
        transaction=transaction,
        prior_utterance="not-landed",
        prior_command=None,
        directive_state_update=update,
    )

    assert receipt.disposition == "rejected_before_swap"
    assert receipt.diagnostic_code == "directive_before_state_mismatch"
    assert store.snapshot().voice_muffin.directive_state == changed


def test_discard_and_outstanding_prepare_are_exact_and_nonpublishing() -> None:
    store = StateStore()
    proposal = _state_only_proposal()
    transaction, update = _transaction_and_update(proposal, "prepared")
    prepared = store.prepare_utterance_result(
        transaction=transaction,
        prior_utterance="prepared",
        prior_command=None,
        directive_state_update=update,
    )
    assert isinstance(prepared, PreparedStateCommit)

    competing = store.prepare_utterance_result(
        transaction=UtteranceStateTransaction(
            "state:competing",
            "competing",
            None,
            None,
        ),
        prior_utterance="competing",
        prior_command=None,
    )
    assert isinstance(competing, StatePrepareRejected)
    assert competing.receipt.diagnostic_code == "prepared_transaction_outstanding"
    with pytest.raises(TypeError):
        store.commit_prepared(competing)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        store.discard_prepared(competing)  # type: ignore[arg-type]

    store.discard_prepared(prepared)
    assert store.snapshot() == StateSnapshot()
    with pytest.raises(ValueError, match="stale"):
        store.commit_prepared(prepared)


def test_root_change_after_preparation_rejects_without_publishing_successor() -> None:
    store = StateStore()
    proposal = _state_only_proposal()
    transaction, update = _transaction_and_update(proposal, "root-race")
    prepared = store.prepare_utterance_result(
        transaction=transaction,
        prior_utterance="prepared",
        prior_command=None,
        directive_state_update=update,
    )
    assert isinstance(prepared, PreparedStateCommit)
    intervening = StateSnapshot(voice_muffin_state_epoch=9)
    store._root = intervening  # type: ignore[attr-defined]

    receipt = store.commit_prepared(prepared)

    assert receipt.disposition == "rejected_before_swap"
    assert receipt.diagnostic_code == "root_changed_after_preparation"
    assert store.snapshot() is intervening


def test_concurrent_updates_cannot_both_commit_against_one_epoch() -> None:
    store = StateStore()
    proposal = _state_only_proposal()
    barrier = threading.Barrier(2)
    receipts: list[object] = []

    def commit(name: str) -> None:
        transaction, update = _transaction_and_update(proposal, name)
        barrier.wait(timeout=2)
        receipts.append(
            store.commit_utterance_result(
                transaction=transaction,
                prior_utterance=name,
                prior_command=None,
                directive_state_update=update,
            )
        )

    threads = [
        threading.Thread(target=commit, args=("first",)),
        threading.Thread(target=commit, args=("second",)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=2)

    assert len(receipts) == 2
    dispositions = [value.disposition for value in receipts]  # type: ignore[attr-defined]
    assert dispositions.count("committed") == 1
    assert dispositions.count("rejected_before_swap") == 1
    assert store.snapshot().voice_muffin_state_epoch == 1


def test_root_swap_and_receipt_publication_leave_no_retry_gap() -> None:
    store = DelayedDiagnosticStore()
    proposal = _state_only_proposal()
    transaction, update = _transaction_and_update(proposal, "receipt-gap")
    first_receipts: list[StateCommitReceipt] = []
    retry_receipts: list[StateCommitReceipt] = []
    retry_started = threading.Event()
    retry_finished = threading.Event()

    def commit() -> None:
        first_receipts.append(
            store.commit_utterance_result(
                transaction=transaction,
                prior_utterance="first",
                prior_command=None,
                directive_state_update=update,
            )
        )

    def retry() -> None:
        retry_started.set()
        retry_receipts.append(
            store.commit_utterance_result(
                transaction=transaction,
                prior_utterance="retry",
                prior_command=None,
                directive_state_update=update,
            )
        )
        retry_finished.set()

    first = threading.Thread(target=commit)
    first.start()
    assert store.diagnostic_started.wait(timeout=1)
    second = threading.Thread(target=retry)
    second.start()
    assert retry_started.wait(timeout=1)
    assert not retry_finished.wait(timeout=0.05)

    store.diagnostic_release.set()
    first.join(timeout=1)
    second.join(timeout=1)

    assert len(first_receipts) == 1
    assert len(retry_receipts) == 1
    assert first_receipts[0].disposition == "committed"
    assert retry_receipts[0].disposition == "rejected_before_swap"
    assert retry_receipts[0].diagnostic_code == "transaction_already_finalized"
    assert store.snapshot().voice_muffin_state_epoch == 1
    assert store.receipt_for(transaction.state_transaction_id) == first_receipts[0]


class DelayedDiagnosticStore(StateStore):
    def __init__(self) -> None:
        super().__init__()
        self.diagnostic_started = threading.Event()
        self.diagnostic_release = threading.Event()

    def _after_root_swap(self, successor: StateSnapshot) -> None:
        del successor
        self.diagnostic_started.set()
        assert self.diagnostic_release.wait(timeout=2)


def _transaction_and_update(
    proposal: DirectiveTransitionProposal,
    name: str,
) -> tuple[UtteranceStateTransaction, DirectiveStateUpdate]:
    state_transaction_id = f"state:{name}"
    transaction = UtteranceStateTransaction(
        state_transaction_id=state_transaction_id,
        utterance_id=proposal.identity.utterance_id,
        program_identity=proposal.identity,
        configuration_generation=proposal.configuration_generation,
        transition_id=proposal.transition_id,
    )
    return transaction, DirectiveStateUpdate.from_state_only_proposal(
        proposal,
        state_transaction_id=state_transaction_id,
        expected_state_epoch=0,
    )


def _state_only_proposal() -> DirectiveTransitionProposal:
    identity = ProgramExecutionIdentity(
        utterance_id="utt",
        program_id="program",
        candidate_id="candidate",
        program_source="general",
        endpoint_context_id="context",
        endpoint_generation=0,
    )
    steps = (
        DirectiveStep(
            0,
            TokenSpan(0, 2),
            "all_caps_on",
            "capitalization",
            "persistent",
        ),
        DirectiveStep(
            1,
            TokenSpan(2, 4),
            "no_space",
            "spacing",
            "one_shot",
        ),
    )
    return DirectiveStateInterpreter(load_default_directive_catalog()).prepare(
        before=DirectiveState(),
        directives=steps,
        form="directive_only",
        has_payload=False,
        identity=identity,
        configuration_generation="config:test",
    )
