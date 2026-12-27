# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
from dataclasses import replace

from voice_muffin.commands.model import ActionPlan, ActionPreconditions, Chord, OpKeyTap
from voice_muffin.context.model import ContextQuality, WindowRef
from voice_muffin.core.config import ContextConfig
from voice_muffin.platform.base import CaptureGroup, CaptureRequest
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.platform.windows.executor import WindowsBackend
from voice_muffin.platform.windows.hooks import HookStartResult


def _plan(expected_window: WindowRef | None = None) -> ActionPlan:
    return ActionPlan(
        plan_id="utt-1:test",
        ops=(OpKeyTap(Chord("a")),),
        source_utterance_id="utt-1",
        risk="low",
        preconditions=ActionPreconditions(expected_active_window=expected_window),
    )


def test_capture_request_preserves_absolute_deadline_groups_and_attempt() -> None:
    groups = frozenset({CaptureGroup.WINDOWS, CaptureGroup.FOCUS})
    request = CaptureRequest(
        reason="barrier",
        deadline_monotonic=1234.5,
        groups=groups,
        attempt=2,
    )

    assert request.deadline_monotonic == 1234.5
    assert request.groups is groups
    assert request.attempt == 2


def test_dryrun_default_capture_has_a_reliable_synthetic_window() -> None:
    backend = DryRunBackend()
    request = CaptureRequest(
        reason="diagnostic",
        deadline_monotonic=10.0,
        groups=frozenset({CaptureGroup.WINDOWS}),
    )

    result = backend.capture_context(request)

    assert backend.capture_call_count == 1
    assert backend.capture_requests == [request]
    assert backend.requested_groups == [request.groups]
    assert result.obtained_groups == request.groups
    assert result.foreground_consistent
    assert result.windows.active_info() is not None
    assert backend.read_foreground_stamp() == result.windows.active_window


def test_dryrun_transient_failure_does_not_mutate_supported_profile() -> None:
    backend = DryRunBackend()
    supported = backend.supported_capture_groups()
    backend.platform_context = replace(
        backend.platform_context,
        obtained_groups=frozenset(),
        quality=ContextQuality(errors=("transient failure",)),
    )

    result = backend.capture_context(
        CaptureRequest("barrier", 10.0, groups=supported),
    )

    assert result.obtained_groups == frozenset()
    assert backend.supported_capture_groups() is supported
    assert backend.supported_capture_groups() == frozenset(CaptureGroup)


def test_dryrun_uses_canonical_exact_comparison() -> None:
    backend = DryRunBackend()
    expected = WindowRef("dryrun", "one")

    match = backend.compare_window_refs(expected, expected)
    mismatch = backend.compare_window_refs(expected, WindowRef("dryrun", "two"))

    assert match.matches and match.strength == "full"
    assert match.compared_components == ("backend", "opaque_id")
    assert not mismatch.matches and mismatch.strength == "none"


def test_dryrun_preflight_mismatch_sends_zero_platform_ops() -> None:
    current = WindowRef("dryrun", "current")
    expected = WindowRef("dryrun", "expected")
    backend = DryRunBackend(current_foreground_stamp=current)

    result = backend.execute(_plan(expected), cancel=threading.Event())

    assert result.status == "precondition_failed"
    assert backend.ops == []
    assert backend.window_comparisons == [(expected, current)]


def test_action_plan_preconditions_default_empty() -> None:
    assert _plan().preconditions == ActionPreconditions()


def test_windows_context_contract_advertises_its_frozen_available_profile() -> None:
    backend = WindowsBackend(
        context_config=ContextConfig(),
        hook_source_factory=lambda marker: HookStartResult(None, "test_unavailable"),
    )
    request = CaptureRequest(
        "barrier",
        float("inf"),
        groups=frozenset({CaptureGroup.WINDOWS}),
    )

    result = backend.capture_context(request)

    supported = backend.supported_capture_groups()
    assert CaptureGroup.WINDOWS in supported
    assert (CaptureGroup.FOCUS in supported) is result.capabilities.can_get_focused_element
    assert backend.info().can_validate_active_window
    assert backend.info().supports_invalidation_hooks
    assert result.platform.backend == "windows"
    assert result.capabilities.can_list_windows
    assert result.obtained_groups <= frozenset({CaptureGroup.WINDOWS})
    assert backend.start_invalidation_source() is None
    assert backend.invalidation_diagnostics().status == "test_unavailable"
