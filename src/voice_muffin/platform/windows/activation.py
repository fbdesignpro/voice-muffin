# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import ctypes
import threading
import time
from collections.abc import Callable
from ctypes import wintypes
from dataclasses import dataclass, field
from typing import Protocol, TypeAlias

from voice_muffin.commands.model import ExecutionStatus, ResolvedWindowTarget
from voice_muffin.context.model import WindowRef
from voice_muffin.platform.base import UnsupportedOperationError, WindowRefComparison
from voice_muffin.platform.effects import PoisonCause
from voice_muffin.platform.windows.keyboard import (
    INPUT_CLEANUP_RECOVERY_GUIDANCE,
    SendInputError,
    format_send_input_error,
)
from voice_muffin.platform.windows.window_catalog import make_window_ref, parse_window_ref

GA_ROOTOWNER = 3
SW_RESTORE = 9
ACTIVATION_CONFIRM_POLL_SECONDS = 0.02

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

CompareWindowRefs: TypeAlias = Callable[[WindowRef, WindowRef], WindowRefComparison]
ActivationWait: TypeAlias = Callable[[threading.Event | None, float], bool]
AltTap: TypeAlias = Callable[[], None]


class ActivationApi(Protocol):
    """Nonblocking Win32 calls needed for one activation attempt."""

    def is_window(self, hwnd: int) -> bool: ...

    def window_process_id(self, hwnd: int) -> int: ...

    def process_create_time(self, pid: int) -> int: ...

    def root_owner(self, hwnd: int) -> int: ...

    def is_iconic(self, hwnd: int) -> bool: ...

    def is_zoomed(self, hwnd: int) -> bool: ...

    def show_window_async(self, hwnd: int, command: int) -> bool: ...

    def set_foreground_window(self, hwnd: int) -> bool: ...

    def foreground_window(self) -> int: ...


@dataclass(frozen=True)
class ActivationOutcome:
    status: ExecutionStatus
    details: str
    effect_started: bool = False
    poison_cause: PoisonCause | None = None


@dataclass(frozen=True)
class _ValidatedTarget:
    hwnd: int
    root_ref: WindowRef


@dataclass
class _Attempt:
    started_monotonic: float
    target_hwnd: int = 0
    effect_started: bool = False
    restore_requested: bool = False
    restore_call: str = "not_needed"
    restoration_observed: bool = False
    foreground_results: list[str] = field(default_factory=list)
    fallback_used: bool = False
    fallback_input: str = "not_used"
    confirmation_started_monotonic: float | None = None
    confirmation_polls: int = 0
    target_strengths: list[str] = field(default_factory=list)
    root_strengths: list[str] = field(default_factory=list)
    foreground_root_strengths: list[str] = field(default_factory=list)
    foreground_hwnd: int = 0
    foreground_hwnd_matches_target: bool = False
    owned_window_observed: bool = False
    errors: list[str] = field(default_factory=list)


class WindowActivator:
    def __init__(
        self,
        api: ActivationApi,
        compare_window_refs: CompareWindowRefs,
        tap_alt: AltTap,
        *,
        monotonic: Callable[[], float] = time.monotonic,
        wait: ActivationWait | None = None,
    ) -> None:
        self._api = api
        self._compare_window_refs = compare_window_refs
        self._tap_alt = tap_alt
        self._monotonic = monotonic
        self._wait = wait or _cancellation_aware_wait

    def activate(
        self,
        target: ResolvedWindowTarget,
        *,
        timeout_ms: int,
        cancel: threading.Event | None = None,
    ) -> ActivationOutcome:
        started = self._monotonic()
        attempt = _Attempt(started_monotonic=started)
        deadline = started + (timeout_ms / 1000)
        try:
            return self._activate(target, deadline, cancel, attempt)
        except Exception as error:
            attempt.errors.append(_exception_details("unexpected activation failure", error))
            poison_cause: PoisonCause | None = None
            if attempt.effect_started:
                poison_cause = "backend_effect_boundary_breach"
            return self._finish(
                "error",
                "unexpected_activation_failure",
                attempt,
                poison_cause=poison_cause,
            )

    def _activate(
        self,
        target: ResolvedWindowTarget,
        deadline: float,
        cancel: threading.Event | None,
        attempt: _Attempt,
    ) -> ActivationOutcome:
        checkpoint = self._checkpoint(deadline, cancel, attempt, "target_validation")
        if checkpoint is not None:
            return checkpoint

        parsed = parse_window_ref(target.ref)
        if parsed is None:
            attempt.errors.append("target reference is not a valid Windows window reference")
            return self._finish("target_disappeared", "invalid_target_ref", attempt)
        target_hwnd, _, _ = parsed
        attempt.target_hwnd = target_hwnd

        validated, error = self._validate_initial_target(target.ref, target_hwnd, attempt)
        if validated is None:
            assert error is not None
            attempt.errors.append(error)
            return self._finish("target_disappeared", "target_validation_failed", attempt)

        checkpoint = self._checkpoint(deadline, cancel, attempt, "minimized_query")
        if checkpoint is not None:
            return checkpoint
        minimized, error = self._read_iconic(target_hwnd)
        if minimized is None:
            assert error is not None
            attempt.errors.append(error)
            return self._finish("target_disappeared", "target_state_unavailable", attempt)

        if minimized:
            checkpoint = self._checkpoint(deadline, cancel, attempt, "restore_request")
            if checkpoint is not None:
                return checkpoint
            attempt.restore_requested = True
            attempt.effect_started = True
            try:
                previous_visible = self._api.show_window_async(target_hwnd, SW_RESTORE)
            except Exception as restore_error:
                attempt.restore_call = "error"
                attempt.errors.append(_exception_details("ShowWindowAsync", restore_error))
            else:
                # ShowWindowAsync reports prior visibility, not whether the request was accepted.
                attempt.restore_call = (
                    "previously_visible" if previous_visible else "previously_hidden"
                )

        checkpoint = self._checkpoint(
            deadline,
            cancel,
            attempt,
            "pre_foreground_revalidation",
        )
        if checkpoint is not None:
            return checkpoint
        error = self._revalidate_target(target.ref, validated, attempt)
        if error is not None:
            attempt.errors.append(error)
            return self._finish(
                "target_disappeared",
                "target_changed_before_foreground_attempt",
                attempt,
            )

        checkpoint = self._checkpoint(deadline, cancel, attempt, "foreground_attempt")
        if checkpoint is not None:
            return checkpoint
        attempt.effect_started = True
        accepted = self._set_foreground(target_hwnd, attempt)

        if not accepted:
            checkpoint = self._checkpoint(deadline, cancel, attempt, "alt_fallback")
            if checkpoint is not None:
                return checkpoint
            attempt.fallback_used = True
            try:
                self._tap_alt()
            except SendInputError as input_error:
                attempt.fallback_input = (
                    f"input_sequence=alt; {format_send_input_error(input_error)}"
                )
                if not input_error.cleanup_confirmed:
                    attempt.errors.append("ALT fallback cleanup could not be confirmed")
                    return self._finish(
                        "error",
                        "fallback_input_cleanup_uncertain",
                        attempt,
                        poison_cause="input_cleanup_uncertain",
                    )
            except UnsupportedOperationError as input_error:
                attempt.fallback_input = "unavailable"
                attempt.errors.append(_exception_details("ALT fallback", input_error))
                return self._finish(
                    "permission_denied",
                    "alt_fallback_unavailable",
                    attempt,
                )
            except Exception as input_error:
                attempt.fallback_input = "indeterminate"
                attempt.errors.append(_exception_details("ALT fallback", input_error))
                return self._finish(
                    "error",
                    "fallback_input_state_indeterminate",
                    attempt,
                    poison_cause="input_cleanup_uncertain",
                )
            else:
                attempt.fallback_input = (
                    "input_sequence=alt; requested_records=2; inserted_records=2; "
                    "cleanup_required=false; cleanup_attempted=false; "
                    "cleanup_confirmed=true"
                )

            checkpoint = self._checkpoint(
                deadline,
                cancel,
                attempt,
                "foreground_retry",
            )
            if checkpoint is not None:
                return checkpoint
            self._set_foreground(target_hwnd, attempt)

        attempt.confirmation_started_monotonic = self._monotonic()
        while True:
            checkpoint = self._checkpoint(
                deadline,
                cancel,
                attempt,
                "confirmation_poll",
            )
            if checkpoint is not None:
                return checkpoint

            attempt.confirmation_polls += 1
            error = self._revalidate_target(target.ref, validated, attempt)
            if error is not None:
                attempt.errors.append(error)
                return self._finish(
                    "target_disappeared",
                    "target_changed_during_confirmation",
                    attempt,
                )

            foreground_matches = self._foreground_root_matches(validated.root_ref, attempt)
            restored = True
            if attempt.restore_requested:
                iconic, error = self._read_iconic(target_hwnd)
                if iconic is None:
                    assert error is not None
                    attempt.errors.append(error)
                    return self._finish(
                        "target_disappeared",
                        "target_state_changed_during_confirmation",
                        attempt,
                    )
                restored = not iconic
                attempt.restoration_observed = attempt.restoration_observed or restored

            observed_monotonic = self._monotonic()
            if foreground_matches and restored and observed_monotonic <= deadline:
                reason = (
                    "foreground_root_and_restore_confirmed"
                    if attempt.restore_requested
                    else "foreground_root_confirmed"
                )
                return self._finish("success", reason, attempt)

            remaining = deadline - observed_monotonic
            if remaining <= 0:
                return self._finish(
                    "permission_denied",
                    "activation_not_confirmed_before_deadline",
                    attempt,
                )
            wait_seconds = min(ACTIVATION_CONFIRM_POLL_SECONDS, remaining)
            try:
                cancelled = self._wait(cancel, wait_seconds)
            except Exception as wait_error:
                attempt.errors.append(_exception_details("activation wait", wait_error))
                return self._finish("error", "activation_wait_failed", attempt)
            if cancelled:
                return self._finish(
                    "interrupted",
                    "cancelled_during_confirmation_wait",
                    attempt,
                )

    def _validate_initial_target(
        self,
        expected: WindowRef,
        target_hwnd: int,
        attempt: _Attempt,
    ) -> tuple[_ValidatedTarget | None, str | None]:
        current, error = self._read_window_ref(target_hwnd, "target")
        if current is None:
            return None, error
        comparison = self._compare_window_refs(expected, current)
        attempt.target_strengths.append(comparison.strength)
        if not comparison.matches:
            return None, f"target identity mismatch: {comparison.details}"

        try:
            root_hwnd = self._api.root_owner(target_hwnd)
        except Exception as root_error:
            return None, _exception_details("GetAncestor(GA_ROOTOWNER)", root_error)
        if root_hwnd <= 0:
            return None, "target root owner is unavailable"
        root_ref, error = self._read_window_ref(root_hwnd, "target root")
        if root_ref is None:
            return None, error
        root_comparison = self._compare_window_refs(root_ref, root_ref)
        attempt.root_strengths.append(root_comparison.strength)
        if not root_comparison.matches:
            return None, f"target root identity is unreliable: {root_comparison.details}"
        return _ValidatedTarget(target_hwnd, root_ref), None

    def _revalidate_target(
        self,
        expected: WindowRef,
        validated: _ValidatedTarget,
        attempt: _Attempt,
    ) -> str | None:
        current, error = self._read_window_ref(validated.hwnd, "target")
        if current is None:
            return error
        comparison = self._compare_window_refs(expected, current)
        attempt.target_strengths.append(comparison.strength)
        if not comparison.matches:
            return f"target identity mismatch: {comparison.details}"

        try:
            root_hwnd = self._api.root_owner(validated.hwnd)
        except Exception as root_error:
            return _exception_details("GetAncestor(GA_ROOTOWNER)", root_error)
        if root_hwnd <= 0:
            return "target root owner is unavailable"
        root_ref, error = self._read_window_ref(root_hwnd, "target root")
        if root_ref is None:
            return error
        comparison = self._compare_window_refs(validated.root_ref, root_ref)
        attempt.root_strengths.append(comparison.strength)
        if not comparison.matches:
            return f"target root identity mismatch: {comparison.details}"
        return None

    def _foreground_root_matches(
        self,
        expected_root: WindowRef,
        attempt: _Attempt,
    ) -> bool:
        try:
            foreground_hwnd = self._api.foreground_window()
        except Exception as foreground_error:
            attempt.errors.append(_exception_details("GetForegroundWindow", foreground_error))
            return False
        attempt.foreground_hwnd = foreground_hwnd
        if foreground_hwnd <= 0:
            return False

        try:
            foreground_root_hwnd = self._api.root_owner(foreground_hwnd)
        except Exception as root_error:
            attempt.errors.append(
                _exception_details("foreground GetAncestor(GA_ROOTOWNER)", root_error)
            )
            return False
        if foreground_root_hwnd <= 0:
            return False

        foreground_root_ref, error = self._read_window_ref(
            foreground_root_hwnd,
            "foreground root",
        )
        if foreground_root_ref is None:
            if error is not None:
                attempt.errors.append(error)
            return False
        comparison = self._compare_window_refs(expected_root, foreground_root_ref)
        attempt.foreground_root_strengths.append(comparison.strength)
        if not comparison.matches:
            return False
        attempt.foreground_hwnd_matches_target = (
            foreground_hwnd == attempt.target_hwnd
        )
        attempt.owned_window_observed = not attempt.foreground_hwnd_matches_target
        return True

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

    def _read_iconic(self, hwnd: int) -> tuple[bool | None, str | None]:
        try:
            if not self._api.is_window(hwnd):
                return None, "target HWND is no longer valid"
            return self._api.is_iconic(hwnd), None
        except Exception as error:
            return None, _exception_details("IsIconic", error)

    def _set_foreground(self, hwnd: int, attempt: _Attempt) -> bool:
        try:
            accepted = self._api.set_foreground_window(hwnd)
        except Exception as error:
            attempt.foreground_results.append("error")
            attempt.errors.append(_exception_details("SetForegroundWindow", error))
            return False
        attempt.foreground_results.append("accepted" if accepted else "refused")
        return accepted

    def _checkpoint(
        self,
        deadline: float,
        cancel: threading.Event | None,
        attempt: _Attempt,
        stage: str,
    ) -> ActivationOutcome | None:
        if cancel is not None and cancel.is_set():
            return self._finish("interrupted", f"cancelled_before_{stage}", attempt)
        if self._monotonic() >= deadline:
            return self._finish(
                "permission_denied",
                f"activation_deadline_before_{stage}",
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
    ) -> ActivationOutcome:
        now = self._monotonic()
        confirmation_latency = 0.0
        if attempt.confirmation_started_monotonic is not None:
            confirmation_latency = max(
                0.0,
                (now - attempt.confirmation_started_monotonic) * 1000,
            )
        total_latency = max(0.0, (now - attempt.started_monotonic) * 1000)
        possible_late_restore = (
            status != "success"
            and attempt.restore_requested
            and attempt.restore_call in {
                "previously_visible",
                "previously_hidden",
                "error",
            }
            and not attempt.restoration_observed
        )
        details = [
            f"activation_result={reason}",
            f"target_hwnd={attempt.target_hwnd or 'unknown'}",
            f"effect_boundary_crossed={_bool_text(attempt.effect_started)}",
            f"restore_requested={_bool_text(attempt.restore_requested)}",
            f"restore_call={attempt.restore_call}",
            f"foreground_attempts={len(attempt.foreground_results)}",
            (
                "foreground_results="
                + (",".join(attempt.foreground_results) or "none")
            ),
            f"fallback_used={_bool_text(attempt.fallback_used)}",
            f"fallback_input={attempt.fallback_input}",
            f"confirmation_polls={attempt.confirmation_polls}",
            f"confirmation_latency_ms={confirmation_latency:.3f}",
            f"total_latency_ms={total_latency:.3f}",
            f"target_comparison_strengths={_strengths(attempt.target_strengths)}",
            f"root_comparison_strengths={_strengths(attempt.root_strengths)}",
            (
                "foreground_root_comparison_strengths="
                f"{_strengths(attempt.foreground_root_strengths)}"
            ),
            f"foreground_hwnd={attempt.foreground_hwnd or 'unavailable'}",
            "confirmation_scope=root_owner",
            (
                "foreground_hwnd_matches_target="
                f"{_bool_text(attempt.foreground_hwnd_matches_target)}"
            ),
            f"owned_window_observed={_bool_text(attempt.owned_window_observed)}",
            f"possible_late_restore={_bool_text(possible_late_restore)}",
            f"poison_state={poison_cause or 'none'}",
        ]
        if attempt.errors:
            details.append(f"errors={' | '.join(dict.fromkeys(attempt.errors))}")
        if possible_late_restore:
            details.append(
                "residual=the posted restore request may still be applied by the "
                "target thread after this result"
            )
        if status == "success":
            details.append(
                "residual=root-owner confirmation does not prove the final "
                "focused child, modal dialog, or owned-window HWND"
            )
        if poison_cause == "input_cleanup_uncertain":
            details.append(f"recovery={INPUT_CLEANUP_RECOVERY_GUIDANCE}")
        return ActivationOutcome(
            status=status,
            details="; ".join(details),
            effect_started=attempt.effect_started,
            poison_cause=poison_cause,
        )


class CtypesActivationApi:
    """ctypes implementation limited to the nonblocking M13 Win32 surface."""

    def __init__(self) -> None:
        win_dll = getattr(ctypes, "WinDLL", None)
        if win_dll is None:
            raise OSError("ctypes.WinDLL is unavailable on this platform")
        self._user32 = win_dll("user32", use_last_error=True)
        self._kernel32 = win_dll("kernel32", use_last_error=True)
        self._configure_functions()

    def _configure_functions(self) -> None:
        self._user32.IsWindow.argtypes = (wintypes.HWND,)
        self._user32.IsWindow.restype = wintypes.BOOL
        self._user32.GetWindowThreadProcessId.argtypes = (
            wintypes.HWND,
            ctypes.POINTER(wintypes.DWORD),
        )
        self._user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        self._user32.GetAncestor.argtypes = (wintypes.HWND, wintypes.UINT)
        self._user32.GetAncestor.restype = wintypes.HWND
        self._user32.IsIconic.argtypes = (wintypes.HWND,)
        self._user32.IsIconic.restype = wintypes.BOOL
        self._user32.IsZoomed.argtypes = (wintypes.HWND,)
        self._user32.IsZoomed.restype = wintypes.BOOL
        self._user32.ShowWindowAsync.argtypes = (wintypes.HWND, ctypes.c_int)
        self._user32.ShowWindowAsync.restype = wintypes.BOOL
        self._user32.SetForegroundWindow.argtypes = (wintypes.HWND,)
        self._user32.SetForegroundWindow.restype = wintypes.BOOL
        self._user32.GetForegroundWindow.argtypes = ()
        self._user32.GetForegroundWindow.restype = wintypes.HWND

        self._kernel32.OpenProcess.argtypes = (
            wintypes.DWORD,
            wintypes.BOOL,
            wintypes.DWORD,
        )
        self._kernel32.OpenProcess.restype = wintypes.HANDLE
        self._kernel32.GetProcessTimes.argtypes = (
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
        )
        self._kernel32.GetProcessTimes.restype = wintypes.BOOL
        self._kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        self._kernel32.CloseHandle.restype = wintypes.BOOL

    def is_window(self, hwnd: int) -> bool:
        return bool(self._user32.IsWindow(hwnd))

    def window_process_id(self, hwnd: int) -> int:
        pid = wintypes.DWORD()
        self._user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return int(pid.value)

    def process_create_time(self, pid: int) -> int:
        if pid <= 0:
            return 0
        handle = _handle_value(
            self._kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        )
        if not handle:
            return 0
        try:
            creation = wintypes.FILETIME()
            exit_time = wintypes.FILETIME()
            kernel = wintypes.FILETIME()
            user = wintypes.FILETIME()
            if not self._kernel32.GetProcessTimes(
                handle,
                ctypes.byref(creation),
                ctypes.byref(exit_time),
                ctypes.byref(kernel),
                ctypes.byref(user),
            ):
                return 0
            return (int(creation.dwHighDateTime) << 32) | int(creation.dwLowDateTime)
        finally:
            self._kernel32.CloseHandle(handle)

    def root_owner(self, hwnd: int) -> int:
        return _handle_value(self._user32.GetAncestor(hwnd, GA_ROOTOWNER))

    def is_iconic(self, hwnd: int) -> bool:
        return bool(self._user32.IsIconic(hwnd))

    def is_zoomed(self, hwnd: int) -> bool:
        return bool(self._user32.IsZoomed(hwnd))

    def show_window_async(self, hwnd: int, command: int) -> bool:
        return bool(self._user32.ShowWindowAsync(hwnd, command))

    def set_foreground_window(self, hwnd: int) -> bool:
        return bool(self._user32.SetForegroundWindow(hwnd))

    def foreground_window(self) -> int:
        return _handle_value(self._user32.GetForegroundWindow())


class UnavailableActivationApi:
    def __init__(self, diagnostic: str) -> None:
        self._diagnostic = diagnostic

    def is_window(self, hwnd: int) -> bool:
        del hwnd
        return False

    def window_process_id(self, hwnd: int) -> int:
        del hwnd
        return 0

    def process_create_time(self, pid: int) -> int:
        del pid
        return 0

    def root_owner(self, hwnd: int) -> int:
        del hwnd
        return 0

    def is_iconic(self, hwnd: int) -> bool:
        del hwnd
        return False

    def is_zoomed(self, hwnd: int) -> bool:
        del hwnd
        return False

    def show_window_async(self, hwnd: int, command: int) -> bool:
        del hwnd, command
        raise OSError(self._diagnostic)

    def set_foreground_window(self, hwnd: int) -> bool:
        del hwnd
        raise OSError(self._diagnostic)

    def foreground_window(self) -> int:
        return 0


def create_activation_api() -> ActivationApi:
    try:
        return CtypesActivationApi()
    except Exception as error:
        return UnavailableActivationApi(_exception_details("Win32 activation initialization", error))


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


def _handle_value(value: object) -> int:
    if value is None:
        return 0
    if isinstance(value, int):
        return value
    raw_value = getattr(value, "value", 0)
    return int(raw_value or 0)


def _strengths(values: list[str]) -> str:
    return ",".join(values) or "none"


def _bool_text(value: bool) -> str:
    return str(value).lower()


def _exception_details(operation: str, error: BaseException) -> str:
    details = " ".join(str(error).split())[:240]
    return f"{operation}: {type(error).__name__}: {details}"


__all__ = [
    "ACTIVATION_CONFIRM_POLL_SECONDS",
    "GA_ROOTOWNER",
    "SW_RESTORE",
    "ActivationApi",
    "ActivationOutcome",
    "ActivationWait",
    "CtypesActivationApi",
    "WindowActivator",
    "create_activation_api",
]
