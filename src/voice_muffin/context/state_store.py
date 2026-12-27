# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal, TypeAlias

from voice_muffin.commands.model import ProgramExecutionIdentity
from voice_muffin.context.directive_state import (
    DirectiveState,
    DirectiveStateSlot,
    directive_state_fingerprint,
    migrate_legacy_directive_state,
    validate_directive_state,
)
from voice_muffin.context.model import (
    GridMode,
    LastDictationSummary,
    MicState,
    ShowMode,
    VoiceMuffinContext,
)

if TYPE_CHECKING:
    from voice_muffin.directives.interpreter import DirectiveTransitionProposal
    from voice_muffin.transcription.model import TextInsertionProposal


StateCommitDisposition: TypeAlias = Literal[
    "rejected_before_swap",
    "committed",
    "committed_with_diagnostic_error",
]
StateCommitReceiptRole: TypeAlias = Literal[
    "mixed_success",
    "failure_bookkeeping",
    "isolated_simulation",
]
_ONE_SHOT_SLOTS = frozenset(
    {
        "next_token_capitalization",
        "next_boundary_spacing",
        "next_number",
        "next_literal",
    }
)
_RECEIPT_HISTORY_LIMIT = 64


@dataclass(frozen=True)
class LastDictationSummaryUpdate:
    """Explicitly publish or clear the text-free last-dictation projection."""

    summary: LastDictationSummary | None

    def __post_init__(self) -> None:
        if self.summary is not None and not isinstance(
            self.summary,
            LastDictationSummary,
        ):
            raise TypeError(
                "last-dictation summary update must carry a summary or None"
            )


@dataclass(frozen=True)
class StateSnapshot:
    """One immutable root containing all Voice Muffin-owned context state."""

    voice_muffin_state_epoch: int = 0
    voice_muffin: VoiceMuffinContext = field(default_factory=VoiceMuffinContext)


@dataclass(frozen=True)
class DirectiveStateUpdate:
    """One proposal-bound directive successor admitted to the root transaction."""

    state_transaction_id: str
    transition_id: str
    expected_state_epoch: int
    before: DirectiveState
    after: DirectiveState
    identity: ProgramExecutionIdentity
    configuration_generation: str
    applied_directive_ids: tuple[str, ...]
    one_shot_slots_consumed: frozenset[DirectiveStateSlot] = frozenset()
    before_state_fingerprint: str = ""
    after_state_fingerprint: str = ""

    def __post_init__(self) -> None:
        for name in (
            "state_transaction_id",
            "transition_id",
            "configuration_generation",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"directive state update {name} must not be empty")
            object.__setattr__(self, name, value.strip())
        if (
            not isinstance(self.expected_state_epoch, int)
            or isinstance(self.expected_state_epoch, bool)
            or self.expected_state_epoch < 0
        ):
            raise ValueError(
                "directive state update expected epoch must be non-negative"
            )
        validate_directive_state(self.before)
        validate_directive_state(self.after)
        if not isinstance(self.identity, ProgramExecutionIdentity):
            raise TypeError(
                "directive state update identity must be a ProgramExecutionIdentity"
            )
        if not isinstance(self.applied_directive_ids, tuple) or not all(
            isinstance(value, str) and bool(value)
            for value in self.applied_directive_ids
        ):
            raise TypeError(
                "directive state update applied ids must be an immutable string tuple"
            )
        if not isinstance(self.one_shot_slots_consumed, frozenset):
            raise TypeError(
                "directive state update consumed slots must be a frozenset"
            )
        if not self.one_shot_slots_consumed.issubset(_ONE_SHOT_SLOTS):
            raise ValueError(
                "directive state update consumed an unsupported or persistent slot"
            )
        expected_before = directive_state_fingerprint(self.before)
        expected_after = directive_state_fingerprint(self.after)
        if not self.before_state_fingerprint:
            object.__setattr__(
                self,
                "before_state_fingerprint",
                expected_before,
            )
        elif self.before_state_fingerprint != expected_before:
            raise ValueError("directive state update before fingerprint differs")
        if not self.after_state_fingerprint:
            object.__setattr__(
                self,
                "after_state_fingerprint",
                expected_after,
            )
        elif self.after_state_fingerprint != expected_after:
            raise ValueError("directive state update after fingerprint differs")

    @classmethod
    def from_state_only_proposal(
        cls,
        proposal: DirectiveTransitionProposal,
        *,
        state_transaction_id: str,
        expected_state_epoch: int,
    ) -> DirectiveStateUpdate:
        from voice_muffin.directives.interpreter import (
            DirectiveTransitionProposal,
        )

        if not isinstance(proposal, DirectiveTransitionProposal):
            raise TypeError("directive update proposal is invalid")
        successor = proposal.state_only_successor
        if successor is None:
            raise ValueError(
                "a payload-bearing proposal cannot create a state-only update"
            )
        return cls(
            state_transaction_id=state_transaction_id,
            transition_id=proposal.transition_id,
            expected_state_epoch=expected_state_epoch,
            before=proposal.before,
            after=successor,
            identity=proposal.identity,
            configuration_generation=proposal.configuration_generation,
            applied_directive_ids=proposal.applied_directive_ids,
            before_state_fingerprint=proposal.before_state_fingerprint,
            after_state_fingerprint=directive_state_fingerprint(successor),
        )

    @classmethod
    def from_text_proposal(
        cls,
        proposal: TextInsertionProposal,
        transition: DirectiveTransitionProposal,
        *,
        state_transaction_id: str,
        expected_state_epoch: int,
    ) -> DirectiveStateUpdate:
        from voice_muffin.directives.interpreter import (
            DirectiveTransitionProposal,
        )
        from voice_muffin.transcription.model import TextInsertionProposal

        if not isinstance(proposal, TextInsertionProposal):
            raise TypeError("text directive update proposal is invalid")
        if not isinstance(transition, DirectiveTransitionProposal):
            raise TypeError("text directive transition is invalid")
        if proposal.identity is not transition.identity:
            raise ValueError("text proposal and transition identities differ")
        if (
            proposal.directive_transition_id != transition.transition_id
            or proposal.directive_state_fingerprint
            != transition.timeline_state_fingerprint
            or proposal.configuration_generation
            != transition.configuration_generation
        ):
            raise ValueError("text proposal and transition bases differ")
        return cls(
            state_transaction_id=state_transaction_id,
            transition_id=transition.transition_id,
            expected_state_epoch=expected_state_epoch,
            before=transition.before,
            after=proposal.successor_state_after_success,
            identity=transition.identity,
            configuration_generation=transition.configuration_generation,
            applied_directive_ids=transition.applied_directive_ids,
            one_shot_slots_consumed=(
                proposal.one_shot_slots_to_consume_on_success
            ),
            before_state_fingerprint=transition.before_state_fingerprint,
            after_state_fingerprint=directive_state_fingerprint(
                proposal.successor_state_after_success
            ),
        )


@dataclass(frozen=True)
class UtteranceStateTransaction:
    state_transaction_id: str
    utterance_id: str
    program_identity: ProgramExecutionIdentity | None
    configuration_generation: str | None
    transition_id: str | None = None
    receipt_role: StateCommitReceiptRole = "failure_bookkeeping"

    def __post_init__(self) -> None:
        for name in ("state_transaction_id", "utterance_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"state transaction {name} must not be empty")
            object.__setattr__(self, name, value.strip())
        if self.receipt_role not in {
            "mixed_success",
            "failure_bookkeeping",
            "isolated_simulation",
        }:
            raise ValueError(
                f"unsupported state receipt role: {self.receipt_role!r}"
            )
        identity = self.program_identity
        if identity is None:
            if self.configuration_generation is not None:
                raise ValueError(
                    "a no-program state transaction has no configuration generation"
                )
            if self.transition_id is not None:
                raise ValueError(
                    "a no-program state transaction has no directive transition"
                )
            return
        if not isinstance(identity, ProgramExecutionIdentity):
            raise TypeError(
                "state transaction identity must be a ProgramExecutionIdentity"
            )
        if identity.utterance_id != self.utterance_id:
            raise ValueError(
                "state transaction utterance differs from its program identity"
            )
        if (
            not isinstance(self.configuration_generation, str)
            or not self.configuration_generation.strip()
        ):
            raise ValueError(
                "a selected-program transaction requires a configuration generation"
            )
        object.__setattr__(
            self,
            "configuration_generation",
            self.configuration_generation.strip(),
        )
        if self.transition_id is not None:
            if not isinstance(self.transition_id, str) or not self.transition_id.strip():
                raise ValueError("state transaction transition_id must not be empty")
            object.__setattr__(self, "transition_id", self.transition_id.strip())


@dataclass(frozen=True)
class StateCommitReceipt:
    state_transaction_id: str
    disposition: StateCommitDisposition
    previous_epoch: int
    resulting_epoch: int | None
    diagnostic_code: str | None = None
    role: StateCommitReceiptRole = "failure_bookkeeping"

    def __post_init__(self) -> None:
        if not isinstance(self.state_transaction_id, str) or not (
            self.state_transaction_id
        ):
            raise ValueError("state commit receipt transaction id must not be empty")
        if self.disposition not in {
            "rejected_before_swap",
            "committed",
            "committed_with_diagnostic_error",
        }:
            raise ValueError(
                f"unsupported state commit disposition: {self.disposition!r}"
            )
        if self.role not in {
            "mixed_success",
            "failure_bookkeeping",
            "isolated_simulation",
        }:
            raise ValueError(f"unsupported state commit receipt role: {self.role!r}")
        if (
            not isinstance(self.previous_epoch, int)
            or isinstance(self.previous_epoch, bool)
            or self.previous_epoch < 0
        ):
            raise ValueError("state commit receipt previous epoch is invalid")
        if self.disposition == "rejected_before_swap":
            if self.resulting_epoch is not None:
                raise ValueError("a rejected state commit has no resulting epoch")
            if not self.diagnostic_code:
                raise ValueError("a rejected state commit requires a diagnostic code")
        else:
            if self.resulting_epoch != self.previous_epoch + 1:
                raise ValueError(
                    "a committed state receipt must advance the epoch exactly once"
                )
            if (
                self.disposition == "committed_with_diagnostic_error"
                and not self.diagnostic_code
            ):
                raise ValueError(
                    "a diagnostic-error state receipt requires a diagnostic code"
                )

    @property
    def committed(self) -> bool:
        return self.disposition in {
            "committed",
            "committed_with_diagnostic_error",
        }


@dataclass(frozen=True)
class PreparedStateCommit:
    transaction: UtteranceStateTransaction
    previous_epoch: int
    resulting_epoch: int


@dataclass(frozen=True)
class StatePrepareRejected:
    transaction: UtteranceStateTransaction
    receipt: StateCommitReceipt

    def __post_init__(self) -> None:
        if self.receipt.disposition != "rejected_before_swap":
            raise ValueError("StatePrepareRejected requires a pre-swap receipt")
        if (
            self.receipt.state_transaction_id
            != self.transaction.state_transaction_id
        ):
            raise ValueError("state rejection receipt belongs to another transaction")


StatePrepareResult: TypeAlias = PreparedStateCommit | StatePrepareRejected


@dataclass(frozen=True)
class _PendingPreparedState:
    prepared: PreparedStateCommit
    previous_root: StateSnapshot
    successor: StateSnapshot


class StateStore:
    """Prepare and atomically swap one complete Voice Muffin state root."""

    def __init__(
        self,
        recent_actions_history: int = 10,
        initial_state: StateSnapshot | None = None,
    ) -> None:
        if recent_actions_history < 0:
            raise ValueError("recent_actions_history must be non-negative")

        root = _migrate_legacy_root(initial_state or StateSnapshot())
        self._validate_root(
            root,
            previous=None,
            history_limit=recent_actions_history,
        )
        self._recent_actions_history = recent_actions_history
        self._root = root
        self._lock = threading.Lock()
        self._prepared: _PendingPreparedState | None = None
        self._receipts: OrderedDict[str, StateCommitReceipt] = OrderedDict()

    def snapshot(self) -> StateSnapshot:
        """Return the current frozen root from one lock-protected read."""

        with self._lock:
            return self._root

    def prepare_utterance_result(
        self,
        *,
        transaction: UtteranceStateTransaction,
        prior_utterance: object,
        prior_command: object | None,
        plan_outcome: object | None = None,
        mic_state: MicState | None = None,
        show_mode: ShowMode | None = None,
        grid_mode: GridMode | None = None,
        directive_state_update: DirectiveStateUpdate | None = None,
        last_dictation_update: LastDictationSummaryUpdate | None = None,
    ) -> StatePrepareResult:
        """Build and validate a complete successor without publishing it."""

        if not isinstance(transaction, UtteranceStateTransaction):
            raise TypeError("transaction must be an UtteranceStateTransaction")
        if directive_state_update is not None and not isinstance(
            directive_state_update,
            DirectiveStateUpdate,
        ):
            raise TypeError(
                "directive_state_update must be a DirectiveStateUpdate or None"
            )
        if last_dictation_update is not None and not isinstance(
            last_dictation_update,
            LastDictationSummaryUpdate,
        ):
            raise TypeError(
                "last_dictation_update must be a LastDictationSummaryUpdate or None"
            )

        with self._lock:
            previous = self._root
            if transaction.state_transaction_id in self._receipts:
                return self._rejected_locked(
                    transaction,
                    previous.voice_muffin_state_epoch,
                    "transaction_already_finalized",
                    retain=False,
                )
            if self._prepared is not None:
                return self._rejected_locked(
                    transaction,
                    previous.voice_muffin_state_epoch,
                    "prepared_transaction_outstanding",
                )
            conflict = self._directive_update_conflict(
                transaction,
                directive_state_update,
                previous,
            )
            if conflict is not None:
                return self._rejected_locked(
                    transaction,
                    previous.voice_muffin_state_epoch,
                    conflict,
                )

            try:
                recent_actions = self._build_recent_actions(
                    previous.voice_muffin.recent_actions,
                    plan_outcome,
                )
                voice_muffin = self._build_voice_muffin(
                    previous.voice_muffin,
                    prior_utterance=prior_utterance,
                    prior_command=prior_command,
                    recent_actions=recent_actions,
                    mic_state=mic_state,
                    show_mode=show_mode,
                    grid_mode=grid_mode,
                    directive_state_update=directive_state_update,
                    last_dictation_update=last_dictation_update,
                )
                successor = self._build_root(previous, voice_muffin)
                self._validate_root(
                    successor,
                    previous=previous,
                    history_limit=self._recent_actions_history,
                )
            except Exception:
                return self._rejected_locked(
                    transaction,
                    previous.voice_muffin_state_epoch,
                    "successor_build_or_validation_failed",
                )

            prepared = PreparedStateCommit(
                transaction=transaction,
                previous_epoch=previous.voice_muffin_state_epoch,
                resulting_epoch=successor.voice_muffin_state_epoch,
            )
            self._prepared = _PendingPreparedState(
                prepared=prepared,
                previous_root=previous,
                successor=successor,
            )
            return prepared

    def commit_prepared(
        self,
        prepared: PreparedStateCommit,
    ) -> StateCommitReceipt:
        """Publish exactly one previously validated successor root."""

        if not isinstance(prepared, PreparedStateCommit):
            raise TypeError("commit_prepared requires a PreparedStateCommit")
        with self._lock:
            pending = self._prepared
            if pending is None or pending.prepared is not prepared:
                raise ValueError(
                    "prepared state commit is stale or belongs to another store"
                )
            if self._root is not pending.previous_root:
                self._prepared = None
                return self._rejected_locked(
                    prepared.transaction,
                    self._root.voice_muffin_state_epoch,
                    "root_changed_after_preparation",
                ).receipt
            self._root = pending.successor
            self._prepared = None
            disposition: StateCommitDisposition = "committed"
            diagnostic_code = None
            try:
                self._after_root_swap(pending.successor)
            except Exception:
                disposition = "committed_with_diagnostic_error"
                diagnostic_code = "post_swap_diagnostic_failed"
            receipt = StateCommitReceipt(
                state_transaction_id=prepared.transaction.state_transaction_id,
                disposition=disposition,
                previous_epoch=prepared.previous_epoch,
                resulting_epoch=prepared.resulting_epoch,
                diagnostic_code=diagnostic_code,
                role=prepared.transaction.receipt_role,
            )
            self._record_receipt_locked(receipt)
            return receipt

    def discard_prepared(self, prepared: PreparedStateCommit) -> None:
        """Release an exact prepared successor without publishing it."""

        if not isinstance(prepared, PreparedStateCommit):
            raise TypeError("discard_prepared requires a PreparedStateCommit")
        with self._lock:
            pending = self._prepared
            if pending is None or pending.prepared is not prepared:
                raise ValueError(
                    "prepared state commit is stale or belongs to another store"
                )
            self._prepared = None

    def commit_utterance_result(
        self,
        *,
        transaction: UtteranceStateTransaction,
        prior_utterance: object,
        prior_command: object | None,
        plan_outcome: object | None = None,
        mic_state: MicState | None = None,
        show_mode: ShowMode | None = None,
        grid_mode: GridMode | None = None,
        directive_state_update: DirectiveStateUpdate | None = None,
        last_dictation_update: LastDictationSummaryUpdate | None = None,
    ) -> StateCommitReceipt:
        """Prepare and immediately commit for a caller with no external effect."""

        prepared = self.prepare_utterance_result(
            transaction=transaction,
            prior_utterance=prior_utterance,
            prior_command=prior_command,
            plan_outcome=plan_outcome,
            mic_state=mic_state,
            show_mode=show_mode,
            grid_mode=grid_mode,
            directive_state_update=directive_state_update,
            last_dictation_update=last_dictation_update,
        )
        if isinstance(prepared, StatePrepareRejected):
            return prepared.receipt
        return self.commit_prepared(prepared)

    def receipt_for(self, state_transaction_id: str) -> StateCommitReceipt | None:
        if not isinstance(state_transaction_id, str) or not state_transaction_id:
            raise ValueError("receipt lookup transaction id must not be empty")
        with self._lock:
            return self._receipts.get(state_transaction_id)

    def _directive_update_conflict(
        self,
        transaction: UtteranceStateTransaction,
        update: DirectiveStateUpdate | None,
        previous: StateSnapshot,
    ) -> str | None:
        if update is None:
            return None
        identity = transaction.program_identity
        if identity is None:
            return "directive_update_without_program"
        if update.state_transaction_id != transaction.state_transaction_id:
            return "state_transaction_id_mismatch"
        if transaction.transition_id is None:
            return "directive_update_without_transition"
        if update.transition_id != transaction.transition_id:
            return "transition_id_mismatch"
        if update.identity is not identity:
            return "program_identity_mismatch"
        if update.configuration_generation != transaction.configuration_generation:
            return "configuration_generation_mismatch"
        if (
            update.expected_state_epoch
            != previous.voice_muffin_state_epoch
        ):
            return "state_epoch_mismatch"
        if update.before != previous.voice_muffin.directive_state:
            return "directive_before_state_mismatch"
        try:
            before_fingerprint = directive_state_fingerprint(update.before)
            after_fingerprint = directive_state_fingerprint(update.after)
        except (TypeError, ValueError):
            return "invalid_directive_state"
        if update.before_state_fingerprint != before_fingerprint:
            return "before_state_fingerprint_mismatch"
        if update.after_state_fingerprint != after_fingerprint:
            return "after_state_fingerprint_mismatch"
        return None

    def _rejected_locked(
        self,
        transaction: UtteranceStateTransaction,
        observed_epoch: int,
        diagnostic_code: str,
        *,
        retain: bool = True,
    ) -> StatePrepareRejected:
        receipt = StateCommitReceipt(
            state_transaction_id=transaction.state_transaction_id,
            disposition="rejected_before_swap",
            previous_epoch=observed_epoch,
            resulting_epoch=None,
            diagnostic_code=diagnostic_code,
            role=transaction.receipt_role,
        )
        if retain:
            self._record_receipt_locked(receipt)
        return StatePrepareRejected(transaction, receipt)

    def _record_receipt_locked(self, receipt: StateCommitReceipt) -> None:
        self._receipts[receipt.state_transaction_id] = receipt
        self._receipts.move_to_end(receipt.state_transaction_id)
        while len(self._receipts) > _RECEIPT_HISTORY_LIMIT:
            self._receipts.popitem(last=False)

    def _build_recent_actions(
        self,
        current: tuple[object, ...],
        plan_outcome: object | None,
    ) -> tuple[object, ...]:
        if plan_outcome is None or self._recent_actions_history == 0:
            return current if plan_outcome is None else ()
        return (*current, plan_outcome)[-self._recent_actions_history :]

    def _build_voice_muffin(
        self,
        current: VoiceMuffinContext,
        *,
        prior_utterance: object,
        prior_command: object | None,
        recent_actions: tuple[object, ...],
        mic_state: MicState | None,
        show_mode: ShowMode | None,
        grid_mode: GridMode | None,
        directive_state_update: DirectiveStateUpdate | None,
        last_dictation_update: LastDictationSummaryUpdate | None,
    ) -> VoiceMuffinContext:
        return replace(
            current,
            prior_utterance=prior_utterance,
            prior_command=prior_command,
            recent_actions=recent_actions,
            mic_state=current.mic_state if mic_state is None else mic_state,
            show_mode=current.show_mode if show_mode is None else show_mode,
            grid_mode=current.grid_mode if grid_mode is None else grid_mode,
            directive_state=(
                current.directive_state
                if directive_state_update is None
                else directive_state_update.after
            ),
            last_dictation=(
                current.last_dictation
                if last_dictation_update is None
                else last_dictation_update.summary
            ),
        )

    def _build_root(
        self,
        previous: StateSnapshot,
        voice_muffin: VoiceMuffinContext,
    ) -> StateSnapshot:
        return StateSnapshot(
            voice_muffin_state_epoch=previous.voice_muffin_state_epoch + 1,
            voice_muffin=voice_muffin,
        )

    def _after_root_swap(self, successor: StateSnapshot) -> None:
        """Post-commit diagnostic seam; failure cannot roll back ``successor``."""

        del successor

    @staticmethod
    def _validate_root(
        root: StateSnapshot,
        *,
        previous: StateSnapshot | None,
        history_limit: int,
    ) -> None:
        if not isinstance(root, StateSnapshot):
            raise TypeError("state root must be a StateSnapshot")
        if root.voice_muffin_state_epoch < 0:
            raise ValueError("voice_muffin_state_epoch must be non-negative")
        if previous is not None and (
            root.voice_muffin_state_epoch
            != previous.voice_muffin_state_epoch + 1
        ):
            raise ValueError(
                "a committed utterance must advance the state epoch exactly once"
            )
        if root.voice_muffin.mic_state not in {"awake", "asleep"}:
            raise ValueError(
                f"unsupported mic state: {root.voice_muffin.mic_state!r}"
            )
        if root.voice_muffin.show_mode not in {"off", "transient", "sticky"}:
            raise ValueError(
                f"unsupported Show mode: {root.voice_muffin.show_mode!r}"
            )
        if root.voice_muffin.recognition_strategy != "mixed":
            raise ValueError("recognition strategy must remain mixed")
        if root.voice_muffin.grid_mode not in {"off", "transient", "sticky"}:
            raise ValueError("unsupported Grid mode")
        if root.voice_muffin.grid_mode != "off" and root.voice_muffin.show_mode != "off":
            raise ValueError("Show and Grid modes are mutually exclusive")
        if not isinstance(root.voice_muffin.recent_actions, tuple):
            raise TypeError("recent_actions must be an immutable tuple")
        if len(root.voice_muffin.recent_actions) > history_limit:
            raise ValueError("recent_actions exceeds the configured history bound")
        validate_directive_state(root.voice_muffin.directive_state)


def _migrate_legacy_root(root: StateSnapshot) -> StateSnapshot:
    if not isinstance(root, StateSnapshot):
        raise TypeError("initial state must be a StateSnapshot")
    legacy_value = getattr(root.voice_muffin, "directive_state", None)
    migrated = migrate_legacy_directive_state(legacy_value)
    if legacy_value is migrated:
        return root
    return replace(
        root,
        voice_muffin=replace(
            root.voice_muffin,
            directive_state=migrated,
        ),
    )


__all__ = [
    "DirectiveStateUpdate",
    "LastDictationSummaryUpdate",
    "PreparedStateCommit",
    "StateCommitDisposition",
    "StateCommitReceipt",
    "StateCommitReceiptRole",
    "StatePrepareRejected",
    "StatePrepareResult",
    "StateSnapshot",
    "StateStore",
    "UtteranceStateTransaction",
]
