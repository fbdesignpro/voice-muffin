# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from voice_muffin.context.generation import EnvironmentGenerationCounter

_TRANSACTION_GENERATION_SOURCE = "utterance_transaction"


@dataclass(frozen=True)
class TransactionDiagnostics:
    """Identity and timing recorded for one utterance transaction."""

    utterance_id: str
    started_monotonic: float
    ended_monotonic: float | None = None

    @property
    def is_active(self) -> bool:
        return self.ended_monotonic is None

    @property
    def duration_ms(self) -> float | None:
        if self.ended_monotonic is None:
            return None
        return (self.ended_monotonic - self.started_monotonic) * 1000


@dataclass(frozen=True)
class CoordinatorDiagnostics:
    """One internally consistent view of coordinator activity."""

    active_transaction: TransactionDiagnostics | None = None
    last_transaction: TransactionDiagnostics | None = None

    @property
    def is_active(self) -> bool:
        return self.active_transaction is not None


class InteractionCoordinator:
    """Serialize complete utterance transactions and invalidate captures on exit."""

    def __init__(
        self,
        generation: EnvironmentGenerationCounter,
        *,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._generation = generation
        self._monotonic = monotonic
        self._transaction_lock = threading.Lock()
        self._diagnostics = CoordinatorDiagnostics()

    @contextmanager
    def resolve_utterance(self, utterance_id: str) -> Iterator[None]:
        """Own the exclusive transaction for ``utterance_id`` until context exit."""

        self._transaction_lock.acquire()
        try:
            started = self._monotonic()
        except BaseException:
            self._transaction_lock.release()
            raise

        active = TransactionDiagnostics(
            utterance_id=utterance_id,
            started_monotonic=started,
        )
        self._diagnostics = CoordinatorDiagnostics(
            active_transaction=active,
            last_transaction=self._diagnostics.last_transaction,
        )

        try:
            yield
        finally:
            ended = started
            try:
                ended = self._monotonic()
            finally:
                try:
                    self._generation.increment(_TRANSACTION_GENERATION_SOURCE)
                finally:
                    completed = TransactionDiagnostics(
                        utterance_id=utterance_id,
                        started_monotonic=started,
                        ended_monotonic=ended,
                    )
                    self._diagnostics = CoordinatorDiagnostics(
                        active_transaction=None,
                        last_transaction=completed,
                    )
                    self._transaction_lock.release()

    def diagnostics(self) -> CoordinatorDiagnostics:
        """Return the latest immutable diagnostic snapshot without waiting on a transaction."""

        return self._diagnostics
