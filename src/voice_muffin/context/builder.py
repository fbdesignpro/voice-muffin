# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import Literal, TypeAlias
from uuid import uuid4

from voice_muffin.context.app_rules import (
    AppRuleSource,
    adjudicate_snapshot,
)
from voice_muffin.context.capture_service import (
    CaptureService,
    MonotonicClock,
    PendingCapture,
    PendingCaptureOutcome,
)
from voice_muffin.context.generation import EnvironmentGenerationCounter
from voice_muffin.context.model import (
    ContextCaptureReceipt,
    ContextConsistency,
    ContextQuality,
    ContextSnapshot,
    WindowCatalog,
)
from voice_muffin.context.prefetch import ContextPrefetcher
from voice_muffin.context.state_store import StateSnapshot, StateStore
from voice_muffin.platform.base import (
    CaptureGroup,
    CaptureRequest,
    PlatformContextSnapshot,
)

CaptureSource: TypeAlias = Literal["prefetch", "fresh", "degraded", "disabled"]
SnapshotIdFactory: TypeAlias = Callable[[], str]


@dataclass(frozen=True)
class CaptureOutcome:
    snapshot: ContextSnapshot
    source: CaptureSource
    wait_ms: float
    requested_groups: frozenset[CaptureGroup] = frozenset()
    obtained_groups: frozenset[CaptureGroup] = frozenset()
    foreground_consistent: bool = False

    @property
    def receipt(self) -> ContextCaptureReceipt:
        """Project the reviewed bounded receipt without recapturing context."""

        snapshot = self.snapshot
        return ContextCaptureReceipt(
            snapshot_id=snapshot.snapshot_id,
            environment_generation=snapshot.environment_generation,
            requested_groups=self.requested_groups,
            obtained_groups=self.obtained_groups,
            foreground_consistent=self.foreground_consistent,
            active_window=snapshot.windows.active_window,
            source=self.source,
        )

    @property
    def has_reliable_active_window(self) -> bool:
        return (
            CaptureGroup.WINDOWS in self.requested_groups
            and CaptureGroup.WINDOWS in self.obtained_groups
            and self.foreground_consistent
            and self.snapshot.windows.active_window is not None
            and self.snapshot.windows.active_info() is not None
        )


@dataclass(frozen=True)
class _FreshCapture:
    result: PlatformContextSnapshot
    completed_monotonic: float
    environment_generation: int
    consistency: ContextConsistency
    source: CaptureSource


class ContextBuilder:
    """Build one frozen context snapshot at an utterance transaction barrier."""

    def __init__(
        self,
        capture_service: CaptureService,
        generation: EnvironmentGenerationCounter,
        state_store: StateStore,
        groups: Iterable[CaptureGroup],
        *,
        prefetcher: ContextPrefetcher | None = None,
        enabled: bool = True,
        capture_timeout_ms: int = 400,
        monotonic: MonotonicClock = time.monotonic,
        snapshot_id_factory: SnapshotIdFactory | None = None,
        app_rules: AppRuleSource,
    ) -> None:
        if capture_timeout_ms <= 0:
            raise ValueError("capture_timeout_ms must be positive")

        self._capture_service = capture_service
        self._generation = generation
        self._state_store = state_store
        self._groups = frozenset(groups)
        self._prefetcher = prefetcher
        self._enabled = enabled
        self._capture_timeout_ms = capture_timeout_ms
        self._monotonic = monotonic
        self._snapshot_id_factory = snapshot_id_factory or _new_snapshot_id
        # Read at each capture, so an edited application applies to the next one.
        self._app_rules = app_rules

    @property
    def groups(self) -> frozenset[CaptureGroup]:
        return self._groups

    def capture_for_utterance(self, utterance_id: str) -> CaptureOutcome:
        started = self._monotonic()

        if not self._enabled:
            platform = _empty_platform_result(
                self._groups,
                errors=("context_disabled",),
            )
            validated_generation = self._generation.generation()
            captured_at = self._monotonic()
            consistency = ContextConsistency(
                status="partially_consistent",
                details=("context_disabled",),
            )
            source: CaptureSource = "disabled"
        else:
            candidate = None
            if self._prefetcher is not None:
                candidate = self._prefetcher.take_for_barrier(
                    started,
                    required_groups=self._groups,
                )

            if candidate is not None and candidate.platform_result is not None:
                platform = candidate.platform_result
                validated_generation = candidate.gen_end
                captured_at = candidate.completed_monotonic
                consistency = ContextConsistency()
                source = "prefetch"
            else:
                fresh = self._capture_fresh()
                platform = fresh.result
                validated_generation = fresh.environment_generation
                captured_at = fresh.completed_monotonic
                consistency = fresh.consistency
                source = fresh.source

        platform = adjudicate_snapshot(platform, self._app_rules())
        platform_finished = self._monotonic()
        state = self._state_store.snapshot()
        snapshot = self._merge_snapshot(
            utterance_id=utterance_id,
            captured_at=captured_at,
            environment_generation=validated_generation,
            platform=platform,
            state=state,
            consistency=consistency,
        )
        return CaptureOutcome(
            snapshot=snapshot,
            source=source,
            wait_ms=max(0.0, (platform_finished - started) * 1000),
            requested_groups=self._groups,
            obtained_groups=platform.obtained_groups,
            foreground_consistent=platform.foreground_consistent,
        )

    def _capture_fresh(self) -> _FreshCapture:
        deadline = self._monotonic() + self._capture_timeout_ms / 1000
        retained: PendingCaptureOutcome | None = None
        diagnostics: list[str] = []

        first, first_pending = self._run_attempt(attempt=1, deadline=deadline)
        self._record_attempt_diagnostic(first, first_pending, diagnostics)
        if first is not None and first.platform_result is not None:
            retained = first

        if first is not None and _is_torn(first) and self._monotonic() < deadline:
            second, second_pending = self._run_attempt(attempt=2, deadline=deadline)
            self._record_attempt_diagnostic(second, second_pending, diagnostics)
            if second is not None and second.has_platform_data:
                retained = second

        if retained is None:
            errors = tuple(_unique(diagnostics or ["capture_timeout"]))
            empty_result = _empty_platform_result(self._groups, errors=errors)
            return _FreshCapture(
                result=empty_result,
                completed_monotonic=self._monotonic(),
                environment_generation=self._generation.generation(),
                consistency=ContextConsistency(
                    status="partially_consistent",
                    details=errors,
                ),
                source="degraded",
            )

        result = retained.platform_result
        assert result is not None
        validation_generation = retained.gen_end
        torn = _is_torn(retained)
        if torn:
            result, consistency = _sanitize_torn_result(retained, diagnostics)
            source: CaptureSource = "degraded"
        else:
            result = _append_quality_errors(result, diagnostics)
            if CaptureGroup.WINDOWS not in result.obtained_groups:
                consistency = ContextConsistency(
                    status="partially_consistent",
                    details=("windows_not_obtained",),
                )
                source = "degraded"
            else:
                consistency = ContextConsistency()
                source = "fresh"

        return _FreshCapture(
            result=result,
            completed_monotonic=retained.completed_monotonic,
            environment_generation=validation_generation,
            consistency=consistency,
            source=source,
        )

    def _run_attempt(
        self,
        *,
        attempt: int,
        deadline: float,
    ) -> tuple[PendingCaptureOutcome | None, PendingCapture]:
        request = CaptureRequest(
            reason="barrier",
            deadline_monotonic=deadline,
            groups=self._groups,
            attempt=attempt,
        )
        pending = self._capture_service.begin(request)
        return pending.wait_until(deadline), pending

    def _record_attempt_diagnostic(
        self,
        outcome: PendingCaptureOutcome | None,
        pending: PendingCapture,
        diagnostics: list[str],
    ) -> None:
        if outcome is not None:
            if outcome.error_code is not None:
                diagnostics.append(_format_error(outcome.error_code, outcome.error_details))
            return

        failure_code = pending.failure_code
        if failure_code is not None:
            diagnostics.append(
                _format_error(
                    failure_code,
                    self._capture_service.failure_details_for(pending),
                )
            )

    def _merge_snapshot(
        self,
        *,
        utterance_id: str,
        captured_at: float,
        environment_generation: int,
        platform: PlatformContextSnapshot,
        state: StateSnapshot,
        consistency: ContextConsistency,
    ) -> ContextSnapshot:
        return ContextSnapshot(
            snapshot_id=self._snapshot_id_factory(),
            utterance_id=utterance_id,
            captured_at=captured_at,
            capture_duration_ms=platform.capture_duration_ms,
            voice_muffin_state_epoch=state.voice_muffin_state_epoch,
            environment_generation=environment_generation,
            platform=platform.platform,
            windows=platform.windows,
            focus=platform.focus,
            selection=platform.selection,
            document=platform.document,
            surrounding_text=platform.surrounding_text,
            syntax=platform.syntax,
            voice_muffin=state.voice_muffin,
            capabilities=platform.capabilities,
            quality=platform.quality,
            consistency=consistency,
        )


def _new_snapshot_id() -> str:
    return uuid4().hex


def _is_torn(outcome: PendingCaptureOutcome) -> bool:
    result = outcome.platform_result
    if result is None or CaptureGroup.WINDOWS not in result.obtained_groups:
        return False
    return outcome.gen_start != outcome.gen_end or not result.foreground_consistent


def _sanitize_torn_result(
    outcome: PendingCaptureOutcome,
    diagnostics: Iterable[str],
) -> tuple[PlatformContextSnapshot, ContextConsistency]:
    result = outcome.platform_result
    assert result is not None

    details: list[str] = []
    if outcome.gen_start != outcome.gen_end:
        details.append("environment_generation_changed")
    if CaptureGroup.WINDOWS in result.obtained_groups and not result.foreground_consistent:
        details.append("foreground_changed_during_capture")

    unavailable = _unique(
        (
            *result.quality.unavailable_fields,
            "windows.active_window",
            "focus",
            "selection",
            "document",
            "surrounding_text",
            "syntax",
        )
    )
    errors = _unique(
        (
            *result.quality.errors,
            *diagnostics,
            "capture_changed_during_capture",
        )
    )
    quality = replace(
        result.quality,
        unavailable_fields=tuple(unavailable),
        errors=tuple(errors),
    )
    sanitized = replace(
        result,
        windows=WindowCatalog(
            active_window=None,
            windows=result.windows.windows,
            previous_active_windows=result.windows.previous_active_windows,
        ),
        focus=None,
        selection=None,
        document=None,
        surrounding_text=None,
        syntax=None,
        quality=quality,
        foreground_consistent=False,
    )
    return sanitized, ContextConsistency(
        status="changed_during_capture",
        details=tuple(details),
    )


def _empty_platform_result(
    groups: Iterable[CaptureGroup],
    *,
    errors: tuple[str, ...],
) -> PlatformContextSnapshot:
    unavailable = tuple(sorted(group.value for group in groups))
    return PlatformContextSnapshot(
        quality=ContextQuality(
            unavailable_fields=unavailable,
            errors=errors,
        )
    )


def _append_quality_errors(
    result: PlatformContextSnapshot,
    diagnostics: Iterable[str],
) -> PlatformContextSnapshot:
    errors = tuple(_unique((*result.quality.errors, *diagnostics)))
    if errors == result.quality.errors:
        return result
    return replace(result, quality=replace(result.quality, errors=errors))


def _format_error(code: str, details: str) -> str:
    return f"{code}: {details}" if details else code


def _unique(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(values))


__all__ = ["CaptureOutcome", "CaptureSource", "ContextBuilder"]
