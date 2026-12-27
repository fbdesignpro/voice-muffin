# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol, TypeAlias

from voice_muffin.platform.base import (
    EffectEvidence,
    ExecutionResult,
    SemanticDisposition,
    SemanticEffectBoundary,
)
from voice_muffin.platform.effects import PoisonCause

MonotonicClock: TypeAlias = Callable[[], float]
EffectBoundaryMarker: TypeAlias = Callable[[], None]
SemanticWork: TypeAlias = Callable[
    [float, threading.Event, EffectBoundaryMarker],
    ExecutionResult,
]
WaitForPublication: TypeAlias = Callable[[threading.Event, float], bool]

_WAIT_SLICE_SECONDS = 0.05
_DETAIL_MAX_CHARS = 512


class WorkerThread(Protocol):
    def start(self) -> None: ...


WorkerThreadFactory: TypeAlias = Callable[[Callable[[], None]], WorkerThread]


@dataclass(frozen=True)
class SemanticRunOutcome:
    result: ExecutionResult
    poison_cause: PoisonCause | None = None
    poison_details: str = ""


@dataclass(frozen=True)
class _TerminalPublication:
    result: ExecutionResult
    completed_at: float


class _InvocationState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.published = threading.Event()
        self.terminal: _TerminalPublication | None = None
        self.effect_boundary = False
        self.abandoned = False


class SemanticOpRunner:
    """Own one disposable effect-capable worker and its terminal publication."""

    def __init__(
        self,
        *,
        monotonic: MonotonicClock = time.monotonic,
        thread_factory: WorkerThreadFactory | None = None,
        wait_for_publication: WaitForPublication | None = None,
        wait_slice_seconds: float = _WAIT_SLICE_SECONDS,
    ) -> None:
        if wait_slice_seconds <= 0 or wait_slice_seconds > _WAIT_SLICE_SECONDS:
            raise ValueError("semantic wait slices must be in (0, 0.05] seconds")
        self._monotonic = monotonic
        self._thread_factory = thread_factory or _daemon_thread
        self._wait_for_publication = wait_for_publication or _wait_on_event
        self._wait_slice_seconds = wait_slice_seconds
        self._lifecycle_lock = threading.Lock()
        self._active: _InvocationState | None = None
        self._ignored_late_publications = 0

    @property
    def ignored_late_publications(self) -> int:
        with self._lifecycle_lock:
            return self._ignored_late_publications

    def run(
        self,
        work: SemanticWork,
        *,
        timeout_ms: int,
        cancel: threading.Event | None = None,
    ) -> SemanticRunOutcome:
        if timeout_ms <= 0:
            raise ValueError("semantic timeout must be positive")
        if cancel is not None and cancel.is_set():
            return SemanticRunOutcome(_interrupted_zero("before worker construction"))

        deadline = self._monotonic() + timeout_ms / 1000.0
        state = _InvocationState()
        with self._lifecycle_lock:
            if self._active is not None:
                return SemanticRunOutcome(
                    ExecutionResult(
                        "internal_error",
                        "backend_effect_boundary_breach",
                        executed_ops=0,
                        total_ops=1,
                    ),
                    poison_cause="backend_effect_boundary_breach",
                    poison_details="a second semantic worker was admitted",
                )
            self._active = state

        worker_cancel = cancel or threading.Event()

        def worker_main() -> None:
            def mark_effect_boundary() -> None:
                with state.lock:
                    state.effect_boundary = True

            try:
                result = work(deadline, worker_cancel, mark_effect_boundary)
                result = _normalize_result(result)
            except BaseException as error:
                with state.lock:
                    crossed_boundary = state.effect_boundary
                category = type(error).__name__
                _clear_exception_references(error)
                if crossed_boundary:
                    result = ExecutionResult(
                        "error",
                        _bounded_detail(
                            f"semantic_select_indeterminate:unhandled_{category}"
                        ),
                        executed_ops=1,
                        total_ops=1,
                        effect_evidence=EffectEvidence.INDETERMINATE,
                        semantic_disposition=SemanticDisposition.EFFECT_INVOKED,
                        semantic_effect_boundary=SemanticEffectBoundary.INVOKED,
                    )
                else:
                    result = ExecutionResult(
                        "error",
                        _bounded_detail(f"semantic_worker_failed:{category}"),
                        executed_ops=0,
                        total_ops=1,
                    )

            publication = _TerminalPublication(result, self._monotonic())
            with state.lock:
                if state.abandoned:
                    with self._lifecycle_lock:
                        self._ignored_late_publications += 1
                        if self._active is state:
                            self._active = None
                    return
                state.terminal = publication
                with self._lifecycle_lock:
                    if self._active is state:
                        self._active = None
                state.published.set()

        try:
            worker = self._thread_factory(worker_main)
            worker.start()
        except BaseException as error:
            category = type(error).__name__
            _clear_exception_references(error)
            with self._lifecycle_lock:
                if self._active is state:
                    self._active = None
            return SemanticRunOutcome(
                ExecutionResult(
                    "error",
                    _bounded_detail(f"semantic_worker_start_failed:{category}"),
                    executed_ops=0,
                    total_ops=1,
                    semantic_disposition=SemanticDisposition.PROVIDER_UNAVAILABLE,
                    semantic_effect_boundary=SemanticEffectBoundary.PROVEN_PRE_EFFECT,
                )
            )

        while True:
            observed_at = self._monotonic()
            cancellation_observed = cancel is not None and cancel.is_set()
            with state.lock:
                terminal = state.terminal

                if cancellation_observed:
                    if terminal is not None:
                        if terminal.completed_at <= observed_at:
                            return SemanticRunOutcome(terminal.result)
                        return SemanticRunOutcome(
                            _interrupted_with_terminal(terminal.result)
                        )
                    state.abandoned = True
                    return self._abandoned(
                        state,
                        status="interrupted",
                        details="semantic_effect_boundary_unknown",
                    )

                if terminal is not None:
                    if terminal.completed_at <= deadline:
                        return SemanticRunOutcome(terminal.result)
                    return SemanticRunOutcome(_deadline_with_terminal(terminal.result))

                if observed_at >= deadline:
                    state.abandoned = True
                    return self._abandoned(
                        state,
                        status="error",
                        details=(
                            "semantic_deadline_exceeded:"
                            "semantic_effect_boundary_unknown"
                        ),
                    )

            remaining = max(0.0, deadline - observed_at)
            wait_seconds = min(self._wait_slice_seconds, remaining)
            if wait_seconds <= 0:
                continue
            self._wait_for_publication(state.published, wait_seconds)

    def _abandoned(
        self,
        state: _InvocationState,
        *,
        status: Literal["interrupted", "error"],
        details: str,
    ) -> SemanticRunOutcome:
        # The caller publishes this poison before releasing effect authority.
        result_status: Literal["interrupted", "error"] = (
            "interrupted" if status == "interrupted" else "error"
        )
        return SemanticRunOutcome(
            ExecutionResult(
                result_status,
                _bounded_detail(details),
                executed_ops=1,
                total_ops=1,
                effect_evidence=EffectEvidence.INDETERMINATE,
                semantic_disposition=SemanticDisposition.EFFECT_INVOKED,
                semantic_effect_boundary=SemanticEffectBoundary.UNKNOWN,
            ),
            poison_cause="semantic_worker_abandoned",
            poison_details="semantic_effect_boundary_unknown",
        )


def _normalize_result(result: ExecutionResult) -> ExecutionResult:
    if result.total_ops == 1:
        return result
    return ExecutionResult(
        result.status,
        _bounded_detail(result.details),
        executed_ops=result.executed_ops,
        total_ops=1,
        effect_evidence=result.effect_evidence,
        semantic_disposition=result.semantic_disposition,
        semantic_effect_boundary=result.semantic_effect_boundary,
    )


def _interrupted_zero(stage: str) -> ExecutionResult:
    return ExecutionResult(
        "interrupted",
        _bounded_detail(f"interrupted {stage}"),
        executed_ops=0,
        total_ops=1,
        semantic_disposition=SemanticDisposition.CANCELLED_OR_DEADLINE,
        semantic_effect_boundary=SemanticEffectBoundary.PROVEN_PRE_EFFECT,
    )


def _interrupted_with_terminal(terminal: ExecutionResult) -> ExecutionResult:
    return ExecutionResult(
        "interrupted",
        _bounded_detail(
            "interrupted_after_terminal:"
            f"{terminal.status}:{terminal.details or '-'}"
        ),
        executed_ops=terminal.executed_ops,
        total_ops=1,
        effect_evidence=terminal.effect_evidence,
        semantic_disposition=SemanticDisposition.CANCELLED_OR_DEADLINE,
        semantic_effect_boundary=terminal.semantic_effect_boundary,
    )


def _deadline_with_terminal(terminal: ExecutionResult) -> ExecutionResult:
    return ExecutionResult(
        "error",
        _bounded_detail(
            "semantic_deadline_exceeded_after_terminal:"
            f"{terminal.status}:{terminal.details or '-'}"
        ),
        executed_ops=terminal.executed_ops,
        total_ops=1,
        effect_evidence=terminal.effect_evidence,
        semantic_disposition=SemanticDisposition.CANCELLED_OR_DEADLINE,
        semantic_effect_boundary=terminal.semantic_effect_boundary,
    )


def _daemon_thread(target: Callable[[], None]) -> threading.Thread:
    return threading.Thread(
        target=target,
        name="voice-muffin-semantic-uia",
        daemon=True,
    )


def _wait_on_event(event: threading.Event, timeout: float) -> bool:
    return event.wait(timeout)


def _bounded_detail(value: str) -> str:
    return " ".join(value.split())[:_DETAIL_MAX_CHARS]


def _clear_exception_references(error: BaseException) -> None:
    error.__traceback__ = None
    error.__context__ = None
    error.__cause__ = None


__all__ = [
    "EffectBoundaryMarker",
    "SemanticOpRunner",
    "SemanticRunOutcome",
    "SemanticWork",
]
