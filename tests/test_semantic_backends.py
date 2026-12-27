# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

import threading

from voice_muffin.commands.model import (
    ActionPlan,
    ActionPreconditions,
    Chord,
    OpActivateWindow,
    OpKeyTap,
    OpSelectText,
    ResolvedTextTarget,
    ResolvedWindowTarget,
)
from voice_muffin.context.model import ElementRef, WindowRef
from voice_muffin.core.config import ActionsConfig, ContextConfig
from voice_muffin.platform.base import EffectEvidence, ExecutionResult, WindowRefComparison
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.platform.windows.executor import WindowsBackend
from voice_muffin.platform.windows.keyboard import KeyboardController
from voice_muffin.platform.windows.semantic_runner import (
    EffectBoundaryMarker,
    SemanticOpRunner,
)
from voice_muffin.platform.windows.semantic_text import SemanticSelectionRequest
from voice_muffin.platform.windows.uia import UnavailableUiaCapture

WINDOW_REF = WindowRef("test", "window")


def test_dryrun_advertises_records_and_can_force_semantic_outcomes() -> None:
    backend = DryRunBackend()
    target = _window_target()
    plan = _plan((OpActivateWindow(target),))

    success = backend.execute(plan)
    backend.set_semantic_outcome(
        target.ref,
        "target_disappeared",
        "window closed",
    )
    disappeared = backend.execute(plan)

    assert backend.info().capabilities.can_activate_window
    assert backend.info().capabilities.can_select_text_range
    assert success.status == "success"
    assert success.executed_ops == success.total_ops == 1
    assert backend.ops == [plan.ops[0], plan.ops[0]]
    assert disappeared.status == "target_disappeared"
    assert disappeared.executed_ops == 0
    assert disappeared.total_ops == 1


def test_each_backend_rejects_directly_constructed_mixed_semantic_plan() -> None:
    plan = _plan((OpActivateWindow(_window_target()), OpKeyTap(Chord("a"))))
    dryrun = DryRunBackend()
    windows = WindowsBackend(
        context_config=ContextConfig(),
        uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
    )

    dryrun_result = dryrun.execute(plan)
    windows_result = windows.execute(plan)

    assert dryrun_result.status == "internal_error"
    assert dryrun_result.details == "invalid_semantic_plan"
    assert dryrun_result.executed_ops == 0
    assert dryrun.ops == []
    assert windows_result.status == "internal_error"
    assert windows_result.details == "invalid_semantic_plan"
    assert windows_result.executed_ops == 0


def test_each_backend_rejects_missing_or_forbidden_semantic_preconditions() -> None:
    invalid_plans = (
        _plan((OpSelectText(_text_target()),)),
        _plan(
            (OpActivateWindow(_window_target()),),
            ActionPreconditions(expected_active_window=WINDOW_REF),
        ),
    )

    for plan in invalid_plans:
        dryrun = DryRunBackend()
        windows = WindowsBackend(
            context_config=ContextConfig(),
            uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
        )

        for result in (dryrun.execute(plan), windows.execute(plan)):
            assert result.status == "internal_error"
            assert result.details == "invalid_semantic_plan"
            assert result.executed_ops == 0


def test_windows_selection_capability_is_frozen_by_controlled_preload() -> None:
    available = _AvailabilityOnlyUia(True)
    backend = WindowsBackend(
        context_config=ContextConfig(),
        uia_factory=lambda config, monotonic: available,
        semantic_client=_UnsupportedSemanticClient(),
    )
    frozen = backend.info()
    available.available = False

    degraded = WindowsBackend(
        keyboard=_available_keyboard(),
        context_config=ContextConfig(),
        uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
    )
    direct_only = WindowsBackend(
        keyboard=_available_keyboard(),
        context_config=ContextConfig(),
        actions_config=ActionsConfig(semantic_text_strategy="uia_only"),
        uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
    )

    assert frozen is backend.info()
    assert frozen.capabilities.can_select_text_range
    assert degraded.info().capabilities.can_select_text_range
    assert not direct_only.info().capabilities.can_select_text_range


def test_windows_caret_capability_composes_direct_and_keyboard_strategies() -> None:
    direct = WindowsBackend(
        keyboard=_available_keyboard(),
        context_config=ContextConfig(),
        actions_config=ActionsConfig(semantic_text_strategy="uia_only"),
        uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
        semantic_client=_UnsupportedSemanticClient(),
    )
    keyboard = WindowsBackend(
        keyboard=_available_keyboard(),
        context_config=ContextConfig(),
        actions_config=ActionsConfig(semantic_text_strategy="keyboard_only"),
        uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
    )
    unavailable = WindowsBackend(
        keyboard=_available_keyboard(),
        context_config=ContextConfig(),
        actions_config=ActionsConfig(semantic_text_strategy="uia_only"),
        uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
    )

    assert direct.info().capabilities.can_move_caret_to_text
    assert keyboard.info().capabilities.can_move_caret_to_text
    assert not unavailable.info().capabilities.can_move_caret_to_text


def test_static_selection_capability_can_reach_current_control_unsupported() -> None:
    backend = _PreflightWindowsBackend(
        context_config=ContextConfig(),
        uia_factory=lambda config, monotonic: _AvailabilityOnlyUia(True),
        semantic_client=_UnsupportedSemanticClient(),
    )
    plan = _plan(
        (OpSelectText(_text_target()),),
        ActionPreconditions(expected_active_window=WINDOW_REF),
    )

    result = backend.execute(plan)

    assert backend.info().capabilities.can_select_text_range
    assert result.status == "unsupported"
    assert result.executed_ops == 0
    assert result.total_ops == 1


def test_outer_window_preflight_creates_no_semantic_worker_when_unavailable() -> None:
    client = _ResultSemanticClient(
        ExecutionResult("unsupported", "unused", total_ops=1)
    )
    backend = _PreflightWindowsBackend(
        context_config=ContextConfig(),
        uia_factory=lambda config, monotonic: _AvailabilityOnlyUia(True),
        semantic_client=client,
    )
    backend.foreground = None
    plan = _plan(
        (OpSelectText(_text_target()),),
        ActionPreconditions(expected_active_window=WINDOW_REF),
    )

    result = backend.execute(plan)

    assert result.status == "precondition_failed"
    assert result.executed_ops == 0
    assert client.calls == 0


def test_dryrun_and_windows_fake_share_outer_preflight_results() -> None:
    plan = _plan(
        (OpSelectText(_text_target()),),
        ActionPreconditions(expected_active_window=WINDOW_REF),
    )

    for current in (None, WindowRef("test", "other")):
        dryrun = DryRunBackend(current_foreground_stamp=current)
        windows = _PreflightWindowsBackend(
            context_config=ContextConfig(),
            uia_factory=lambda config, monotonic: _AvailabilityOnlyUia(True),
            semantic_client=_UnsupportedSemanticClient(),
        )
        windows.foreground = current

        dryrun_result = dryrun.execute(plan)
        windows_result = windows.execute(plan)

        assert dryrun_result == windows_result


def test_safely_terminal_post_select_error_does_not_poison_later_selection() -> None:
    client = _ResultSemanticClient(
        ExecutionResult(
            "error",
            "semantic_select_indeterminate",
            executed_ops=1,
            total_ops=1,
            effect_evidence=EffectEvidence.INDETERMINATE,
        ),
        ExecutionResult(
            "unsupported",
            "text_selection_unsupported",
            executed_ops=0,
            total_ops=1,
        ),
    )
    backend = _PreflightWindowsBackend(
        context_config=ContextConfig(),
        uia_factory=lambda config, monotonic: _AvailabilityOnlyUia(True),
        semantic_client=client,
    )
    plan = _plan(
        (OpSelectText(_text_target()),),
        ActionPreconditions(expected_active_window=WINDOW_REF),
    )

    first = backend.execute(plan)
    second = backend.execute(plan)

    assert first.status == "error"
    assert first.executed_ops == 1
    assert first.effect_evidence is EffectEvidence.INDETERMINATE
    assert second.status == "unsupported"
    assert second.executed_ops == 0
    assert client.calls == 2
    assert backend.poison_record is None


def test_effect_capable_abandonment_poisons_later_platform_execution() -> None:
    cancel = threading.Event()
    client = _BlockingSemanticClient()

    def observe_cancellation(event: threading.Event, timeout: float) -> bool:
        del event, timeout
        assert client.entered.wait(timeout=1)
        cancel.set()
        return False

    runner = SemanticOpRunner(wait_for_publication=observe_cancellation)
    backend = _PreflightWindowsBackend(
        context_config=ContextConfig(),
        uia_factory=lambda config, monotonic: _AvailabilityOnlyUia(True),
        semantic_client=client,
        semantic_runner=runner,
    )
    plan = _plan(
        (OpSelectText(_text_target()),),
        ActionPreconditions(expected_active_window=WINDOW_REF),
    )

    abandoned = backend.execute(plan, cancel=cancel)
    blocked = backend.execute(plan)

    assert abandoned.status == "interrupted"
    assert abandoned.details.startswith("semantic_effect_boundary_unknown")
    assert abandoned.executed_ops == 1
    assert abandoned.effect_evidence is EffectEvidence.INDETERMINATE
    assert backend.poison_record is not None
    assert backend.poison_record.cause == "semantic_worker_abandoned"
    assert blocked.status == "error"
    assert blocked.details == "platform_execution_poisoned:semantic_worker_abandoned"
    assert blocked.executed_ops == 0
    assert client.calls == 1
    client.release.set()
    assert client.finished.wait(timeout=1)


class _AvailabilityOnlyUia:
    def __init__(self, available: bool) -> None:
        self.available = available


def _available_keyboard() -> KeyboardController:
    def insert_all(count: int, records: object, size: int) -> int:
        del records, size
        return count

    return KeyboardController(send_input=insert_all)


class _UnsupportedSemanticClient:
    def select(
        self,
        request: SemanticSelectionRequest,
        deadline_monotonic: float,
        cancel: threading.Event,
        mark_effect_boundary: EffectBoundaryMarker,
    ) -> ExecutionResult:
        del request, deadline_monotonic, cancel, mark_effect_boundary
        return ExecutionResult(
            "unsupported",
            "text_selection_unsupported",
            executed_ops=0,
            total_ops=1,
        )

    def move_caret(
        self,
        request: object,
        deadline_monotonic: float,
        cancel: threading.Event,
        mark_effect_boundary: EffectBoundaryMarker,
    ) -> ExecutionResult:
        del request, deadline_monotonic, cancel, mark_effect_boundary
        return ExecutionResult(
            "unsupported",
            "text_selection_unsupported",
            executed_ops=0,
            total_ops=1,
        )


class _ResultSemanticClient:
    def __init__(self, *results: ExecutionResult) -> None:
        self.results = list(results)
        self.calls = 0

    def select(
        self,
        request: SemanticSelectionRequest,
        deadline_monotonic: float,
        cancel: threading.Event,
        mark_effect_boundary: EffectBoundaryMarker,
    ) -> ExecutionResult:
        del request, deadline_monotonic, cancel, mark_effect_boundary
        result = self.results[self.calls]
        self.calls += 1
        return result


class _BlockingSemanticClient:
    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.finished = threading.Event()
        self.calls = 0

    def select(
        self,
        request: SemanticSelectionRequest,
        deadline_monotonic: float,
        cancel: threading.Event,
        mark_effect_boundary: EffectBoundaryMarker,
    ) -> ExecutionResult:
        del request, deadline_monotonic, cancel, mark_effect_boundary
        self.calls += 1
        self.entered.set()
        assert self.release.wait(timeout=1)
        self.finished.set()
        return ExecutionResult(
            "success",
            "late",
            executed_ops=1,
            total_ops=1,
            effect_evidence=EffectEvidence.PROVIDER_ACKNOWLEDGED,
        )


class _PreflightWindowsBackend(WindowsBackend):
    foreground: WindowRef | None = WINDOW_REF

    def read_foreground_stamp(self) -> WindowRef | None:
        return self.foreground

    def compare_window_refs(
        self,
        expected: WindowRef,
        current: WindowRef,
    ) -> WindowRefComparison:
        matches = expected == current
        return WindowRefComparison(
            matches=matches,
            strength="full" if matches else "none",
            compared_components=("backend", "opaque_id"),
            details="exact dry-run reference comparison",
        )


def _window_target() -> ResolvedWindowTarget:
    return ResolvedWindowTarget(
        WINDOW_REF,
        "Voice Muffin",
        "Code",
        10,
        ("code",),
    )


def _text_target() -> ResolvedTextTarget:
    return ResolvedTextTarget(
        "player count",
        "document",
        0,
        12,
        "",
        "",
        0,
        1,
        ElementRef("test", "editor"),
    )


def _plan(
    ops: tuple[OpActivateWindow | OpKeyTap | OpSelectText, ...],
    preconditions: ActionPreconditions = ActionPreconditions(),
) -> ActionPlan:
    return ActionPlan(
        plan_id="semantic",
        ops=ops,
        source_utterance_id="utt",
        risk="low",
        preconditions=preconditions,
    )
