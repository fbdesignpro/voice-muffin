# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TypeAlias

from voice_muffin.commands.model import (
    ExecutionStatus,
    WindowStateAction,
)
from voice_muffin.context.model import WindowRef
from voice_muffin.platform.base import WindowRefComparison
from voice_muffin.platform.effects import PoisonCause
from voice_muffin.platform.windows.activation import (
    ACTIVATION_CONFIRM_POLL_SECONDS,
    ActivationApi,
)
from voice_muffin.platform.windows.window_catalog import (
    make_window_ref,
    parse_window_ref,
)

SW_MAXIMIZE = 3
SW_MINIMIZE = 6
SW_RESTORE = 9
WINDOW_STATE_CONFIRM_POLL_SECONDS = ACTIVATION_CONFIRM_POLL_SECONDS

CompareWindowRefs: TypeAlias = Callable[[WindowRef, WindowRef], WindowRefComparison]
WindowStateWait: TypeAlias = Callable[[threading.Event | None, float], bool]

_SHOW_COMMANDS: dict[WindowStateAction, int] = {
    "maximize": SW_MAXIMIZE,
    "minimize": SW_MINIMIZE,
    "restore": SW_RESTORE,
}


@dataclass(frozen=True)
class WindowStateOutcome:
    status: ExecutionStatus
    details: str
    effect_started: bool = False
    effect_confirmed: bool = False
    poison_cause: PoisonCause | None = None


@dataclass(frozen=True)
class _ObservedState:
    iconic: bool
    zoomed: bool


@dataclass
class _Attempt:
    started_monotonic: float
    requested_state: WindowStateAction
    target_hwnd: int = 0
    effect_started: bool = False
    request_result: str = "not_needed"
    request_error: bool = False
    requested_state_observed: bool = False
    initial_state: _ObservedState | None = None
    last_state: _ObservedState | None = None
    confirmation_started_monotonic: float | None = None
    confirmation_polls: int = 0
    target_strengths: list[str] = field(default_factory=list)
    foreground_strengths: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class WindowStateController:
    """Apply and confirm one state change to the captured foreground HWND."""

    def __init__(
        self,
        api: ActivationApi,
        compare_window_refs: CompareWindowRefs,
        *,
        monotonic: Callable[[], float] = time.monotonic,
        wait: WindowStateWait | None = None,
    ) -> None:
        self._api = api
        self._compare_window_refs = compare_window_refs
        self._monotonic = monotonic
        self._wait = wait or _cancellation_aware_wait

    def set_state(
        self,
        expected: WindowRef,
        state: WindowStateAction,
        *,
        timeout_ms: int,
        cancel: threading.Event | None = None,
    ) -> WindowStateOutcome:
        started = self._monotonic()
        attempt = _Attempt(started_monotonic=started, requested_state=state)
        deadline = started + (timeout_ms / 1000)
        try:
            return self._set_state(expected, state, deadline, cancel, attempt)
        except Exception as error:
            attempt.errors.append(
                _exception_details("unexpected window-state failure", error)
            )
            poison_cause: PoisonCause | None = None
            if attempt.effect_started:
                poison_cause = "backend_effect_boundary_breach"
            return self._finish(
                "error",
                "unexpected_window_state_failure",
                attempt,
                poison_cause=poison_cause,
            )

    def _set_state(
        self,
        expected: WindowRef,
        state: WindowStateAction,
        deadline: float,
        cancel: threading.Event | None,
        attempt: _Attempt,
    ) -> WindowStateOutcome:
        checkpoint = self._checkpoint(deadline, cancel, attempt, "target_validation")
        if checkpoint is not None:
            return checkpoint

        command = _SHOW_COMMANDS.get(state)
        if command is None:
            attempt.errors.append(f"unsupported requested state: {state!r}")
            return self._finish("internal_error", "invalid_requested_state", attempt)

        parsed = parse_window_ref(expected)
        if parsed is None:
            attempt.errors.append("target reference is not a valid Windows window reference")
            return self._finish("target_disappeared", "invalid_target_ref", attempt)
        target_hwnd, _, _ = parsed
        attempt.target_hwnd = target_hwnd

        error = self._revalidate_target(expected, target_hwnd, attempt)
        if error is not None:
            attempt.errors.append(error)
            return self._finish("target_disappeared", "target_validation_failed", attempt)

        foreground_error = self._foreground_precondition_error(expected, attempt)
        if foreground_error is not None:
            attempt.errors.append(foreground_error)
            return self._finish(
                "precondition_failed",
                "active_window_precondition_failed",
                attempt,
            )

        observed, error, target_missing = self._read_state(target_hwnd)
        if observed is None:
            assert error is not None
            attempt.errors.append(error)
            status: ExecutionStatus = "target_disappeared" if target_missing else "error"
            return self._finish(status, "target_state_unavailable", attempt)
        attempt.initial_state = observed
        attempt.last_state = observed
        if _matches_requested_state(state, observed):
            attempt.requested_state_observed = True
            return self._finish("success", "already_in_requested_state", attempt)

        checkpoint = self._checkpoint(deadline, cancel, attempt, "pre_request_revalidation")
        if checkpoint is not None:
            return checkpoint
        error = self._revalidate_target(expected, target_hwnd, attempt)
        if error is not None:
            attempt.errors.append(error)
            return self._finish("target_disappeared", "target_changed_before_request", attempt)
        foreground_error = self._foreground_precondition_error(expected, attempt)
        if foreground_error is not None:
            attempt.errors.append(foreground_error)
            return self._finish(
                "precondition_failed",
                "active_window_changed_before_request",
                attempt,
            )

        attempt.effect_started = True
        try:
            previous_visible = self._api.show_window_async(target_hwnd, command)
        except Exception as request_error:
            attempt.request_result = "error"
            attempt.request_error = True
            attempt.errors.append(_exception_details("ShowWindowAsync", request_error))
        else:
            # ShowWindowAsync reports prior visibility, not whether the request was accepted.
            attempt.request_result = (
                "previously_visible" if previous_visible else "previously_hidden"
            )

        attempt.confirmation_started_monotonic = self._monotonic()
        while True:
            if cancel is not None and cancel.is_set():
                return self._finish(
                    "interrupted",
                    "cancelled_during_confirmation",
                    attempt,
                )
            now = self._monotonic()
            if now >= deadline:
                return self._finish(
                    "error" if attempt.request_error else "permission_denied",
                    "state_not_confirmed_before_deadline",
                    attempt,
                )

            attempt.confirmation_polls += 1
            error = self._revalidate_target(expected, target_hwnd, attempt)
            if error is not None:
                attempt.errors.append(error)
                return self._finish(
                    "target_disappeared",
                    "target_changed_during_confirmation",
                    attempt,
                )

            observed, error, target_missing = self._read_state(target_hwnd)
            if observed is None:
                assert error is not None
                attempt.errors.append(error)
                status = "target_disappeared" if target_missing else "error"
                return self._finish(status, "state_query_failed_during_confirmation", attempt)
            attempt.last_state = observed
            if _matches_requested_state(state, observed):
                attempt.requested_state_observed = True
                return self._finish("success", "requested_state_confirmed", attempt)

            remaining = deadline - self._monotonic()
            if remaining <= 0:
                continue
            wait_seconds = min(WINDOW_STATE_CONFIRM_POLL_SECONDS, remaining)
            try:
                cancelled = self._wait(cancel, wait_seconds)
            except Exception as wait_error:
                attempt.errors.append(
                    _exception_details("window-state confirmation wait", wait_error)
                )
                return self._finish("error", "confirmation_wait_failed", attempt)
            if cancelled:
                return self._finish(
                    "interrupted",
                    "cancelled_during_confirmation_wait",
                    attempt,
                )

    def _revalidate_target(
        self,
        expected: WindowRef,
        target_hwnd: int,
        attempt: _Attempt,
    ) -> str | None:
        current, error = self._read_window_ref(target_hwnd, "target")
        if current is None:
            return error
        comparison = self._compare_window_refs(expected, current)
        attempt.target_strengths.append(comparison.strength)
        if not comparison.matches:
            return f"target identity mismatch: {comparison.details}"
        return None

    def _foreground_precondition_error(
        self,
        expected: WindowRef,
        attempt: _Attempt,
    ) -> str | None:
        try:
            foreground_hwnd = self._api.foreground_window()
        except Exception as foreground_exception:
            return _exception_details("GetForegroundWindow", foreground_exception)
        if foreground_hwnd <= 0:
            return "active window is unavailable"
        current, error = self._read_window_ref(foreground_hwnd, "active window")
        if current is None:
            return error
        comparison = self._compare_window_refs(expected, current)
        attempt.foreground_strengths.append(comparison.strength)
        if not comparison.matches:
            return f"active window mismatch: {comparison.details}"
        return None

    def _read_window_ref(
        self,
        hwnd: int,
        label: str,
    ) -> tuple[WindowRef | None, str | None]:
        try:
            if hwnd <= 0 or not self._api.is_window(hwnd):
                return None, f"{label} HWND is no longer valid"
            pid = self._api.window_process_id(hwnd)
            if pid <= 0:
                return None, f"{label} process id is unavailable"
            create_time = self._api.process_create_time(pid)
        except Exception as error:
            return None, _exception_details(f"{label} identity query", error)
        return make_window_ref(hwnd, pid, create_time), None

    def _read_state(
        self,
        hwnd: int,
    ) -> tuple[_ObservedState | None, str | None, bool]:
        try:
            if not self._api.is_window(hwnd):
                return None, "target HWND is no longer valid", True
            iconic = self._api.is_iconic(hwnd)
            zoomed = self._api.is_zoomed(hwnd)
        except Exception as error:
            return None, _exception_details("window state query", error), False
        return _ObservedState(iconic=iconic, zoomed=zoomed), None, False

    def _checkpoint(
        self,
        deadline: float,
        cancel: threading.Event | None,
        attempt: _Attempt,
        stage: str,
    ) -> WindowStateOutcome | None:
        if cancel is not None and cancel.is_set():
            return self._finish("interrupted", f"cancelled_before_{stage}", attempt)
        if self._monotonic() >= deadline:
            return self._finish(
                "permission_denied",
                f"window_state_deadline_before_{stage}",
                attempt,
            )
        return None

    def _finish(
        self,
        status: ExecutionStatus,
        reason: str,
        attempt: _Attempt,
        *,
        poison_cause: PoisonCause | None = None,
    ) -> WindowStateOutcome:
        now = self._monotonic()
        confirmation_latency = 0.0
        if attempt.confirmation_started_monotonic is not None:
            confirmation_latency = max(
                0.0,
                (now - attempt.confirmation_started_monotonic) * 1000,
            )
        possible_late_change = (
            status != "success"
            and attempt.effect_started
            and not attempt.requested_state_observed
        )
        details = [
            f"window_state_result={reason}",
            f"requested_state={attempt.requested_state}",
            f"target_hwnd={attempt.target_hwnd or 'unknown'}",
            f"effect_boundary_crossed={_bool_text(attempt.effect_started)}",
            f"request_result={attempt.request_result}",
            f"confirmation_polls={attempt.confirmation_polls}",
            f"confirmation_latency_ms={confirmation_latency:.3f}",
            f"total_latency_ms={max(0.0, (now - attempt.started_monotonic) * 1000):.3f}",
            f"initial_state={_format_state(attempt.initial_state)}",
            f"last_state={_format_state(attempt.last_state)}",
            f"target_comparison_strengths={_strengths(attempt.target_strengths)}",
            f"foreground_comparison_strengths={_strengths(attempt.foreground_strengths)}",
            f"possible_late_change={_bool_text(possible_late_change)}",
            f"poison_state={poison_cause or 'none'}",
        ]
        if attempt.errors:
            details.append(f"errors={' | '.join(dict.fromkeys(attempt.errors))}")
        if possible_late_change:
            details.append(
                "residual=the posted window-state request may still be applied "
                "after this result"
            )
        return WindowStateOutcome(
            status=status,
            details="; ".join(details),
            effect_started=attempt.effect_started,
            effect_confirmed=(
                attempt.effect_started and attempt.requested_state_observed
            ),
            poison_cause=poison_cause,
        )


def _matches_requested_state(
    requested: WindowStateAction,
    observed: _ObservedState,
) -> bool:
    if requested == "maximize":
        return observed.zoomed and not observed.iconic
    if requested == "minimize":
        return observed.iconic
    return not observed.iconic and not observed.zoomed


def _cancellation_aware_wait(
    cancel: threading.Event | None,
    seconds: float,
) -> bool:
    if seconds <= 0:
        return cancel is not None and cancel.is_set()
    if cancel is not None:
        return cancel.wait(seconds)
    time.sleep(seconds)
    return False


def _format_state(state: _ObservedState | None) -> str:
    if state is None:
        return "unavailable"
    return f"iconic:{_bool_text(state.iconic)},zoomed:{_bool_text(state.zoomed)}"


def _strengths(values: list[str]) -> str:
    return ",".join(values) or "none"


def _bool_text(value: bool) -> str:
    return str(value).lower()


def _exception_details(operation: str, error: BaseException) -> str:
    details = " ".join(str(error).split())[:240]
    return f"{operation}: {type(error).__name__}: {details}"


__all__ = [
    "SW_MAXIMIZE",
    "SW_MINIMIZE",
    "SW_RESTORE",
    "WINDOW_STATE_CONFIRM_POLL_SECONDS",
    "WindowStateController",
    "WindowStateOutcome",
    "WindowStateWait",
]
