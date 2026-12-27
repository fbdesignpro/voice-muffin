# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest

from voice_muffin.commands.model import (
    ActionPlan,
    ActionPreconditions,
    DictationContinuityLease,
    OpMoveCaretToText,
    OpSelectText,
    OpText,
    ResolvedTextTarget,
)
from voice_muffin.commands.slots import SlotResolutionFailure, TextSlotResolver
from voice_muffin.context.model import (
    ContextQuality,
    ContextSnapshot,
    DocumentContext,
    ElementRef,
    FocusContext,
    SelectionContext,
    SurroundingTextContext,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.core.config import ActionsConfig, ContextConfig
from voice_muffin.platform.base import (
    EffectEvidence,
    ExecutionResult,
    PlatformContextSnapshot,
    SemanticDisposition,
    SemanticEffectBoundary,
    WindowRefComparison,
)
from voice_muffin.platform.windows.executor import WindowsBackend
from voice_muffin.platform.windows.hooks import HookStartResult
from voice_muffin.platform.windows.keyboard import (
    INPUT_KEYBOARD,
    KEYEVENTF_KEYUP,
    VK_SHIFT,
    KeyboardController,
)
from voice_muffin.platform.windows.semantic_runner import EffectBoundaryMarker
from voice_muffin.platform.windows.semantic_text import (
    SemanticCaretRequest,
    SemanticSelectionRequest,
)
from voice_muffin.platform.windows.uia import UnavailableUiaCapture
from voice_muffin.transcription.model import (
    BoundarySpaceAdjustment,
    BoundarySpaceSideAdjustment,
)

WINDOW = WindowRef("test", "window")
OTHER_WINDOW = WindowRef("test", "other")
FOCUS = ElementRef("test", "editor")
TEXT = "alpha target omega"


class _Backend(WindowsBackend):
    foreground: WindowRef | None = WINDOW

    def read_foreground_stamp(self) -> WindowRef | None:
        return self.foreground

    def compare_window_refs(
        self,
        expected: WindowRef,
        current: WindowRef,
    ) -> WindowRefComparison:
        return _compare(expected, current)


class _Reader:
    def __init__(
        self,
        *snapshots: PlatformContextSnapshot,
        on_call: Callable[[int], None] | None = None,
    ) -> None:
        self.snapshots = list(snapshots)
        self.calls = 0
        self.on_call = on_call

    def __call__(self, deadline: float) -> PlatformContextSnapshot:
        del deadline
        self.calls += 1
        if self.on_call is not None:
            self.on_call(self.calls)
        if not self.snapshots:
            raise AssertionError("unexpected semantic read-only capture")
        return self.snapshots.pop(0)


class _CounterSource:
    def __init__(self) -> None:
        self.values = {
            "foreground": 0,
            "keyboard": 0,
            "mouse_button": 0,
            "mouse_wheel": 0,
        }
        self.running = True

    def counts(self) -> dict[str, int]:
        return dict(self.values)

    def is_running(self) -> bool:
        return self.running

    def increment(self, name: str) -> None:
        self.values[name] += 1

    def stop(self, deadline_monotonic: float | None = None) -> None:
        del deadline_monotonic
        self.running = False


class _DirectClient:
    def __init__(self, result: ExecutionResult) -> None:
        self.result = result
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
        return self.result

    def move_caret(
        self,
        request: SemanticCaretRequest,
        deadline_monotonic: float,
        cancel: threading.Event,
        mark_effect_boundary: EffectBoundaryMarker,
    ) -> ExecutionResult:
        del request, deadline_monotonic, cancel, mark_effect_boundary
        self.calls += 1
        return self.result


class _ScriptedInput:
    def __init__(
        self,
        mode: str = "full",
        *,
        cleanup_success: bool = True,
        inserted_prefix: int | None = None,
        inserted_prefix_batch: int = 1,
        cancel_on_first_call: threading.Event | None = None,
    ) -> None:
        self.mode = mode
        self.cleanup_success = cleanup_success
        self.inserted_prefix = inserted_prefix
        self.inserted_prefix_batch = inserted_prefix_batch
        self.cancel_on_first_call = cancel_on_first_call
        self.batches: list[tuple[tuple[int, int, int], ...]] = []

    def __call__(self, count: int, values: Any, size: int) -> int:
        del size
        batch: list[tuple[int, int, int]] = []
        for index in range(count):
            record = values[index]
            assert record.type == INPUT_KEYBOARD
            batch.append(
                (
                    int(record.union.ki.wVk),
                    int(record.union.ki.dwFlags),
                    int(record.union.ki.dwExtraInfo),
                )
            )
        self.batches.append(tuple(batch))
        if len(self.batches) == 1 and self.cancel_on_first_call is not None:
            self.cancel_on_first_call.set()
        if (
            self.inserted_prefix is not None
            and len(self.batches) == self.inserted_prefix_batch
        ):
            return min(self.inserted_prefix, count)
        if self.mode == "full":
            return count
        if self.mode == "zero":
            return 0
        if self.mode == "caret_partial":
            return 1 if len(self.batches) == 1 else int(self.cleanup_success)
        if len(self.batches) == 1:
            shift_down = next(
                index
                for index, (vk, flags, _marker) in enumerate(batch)
                if vk == VK_SHIFT and not flags & KEYEVENTF_KEYUP
            )
            return shift_down + 1
        return count if self.cleanup_success else 0


def test_guarded_adjacent_range_replacement_verifies_then_types_once() -> None:
    reader = _Reader(
        _platform(selection=(6, 12)),
        _platform(selection=(5, 12)),
    )
    script = _ScriptedInput()
    backend = _backend("keyboard_only", reader, script)

    result = backend.execute_text_range_replacement(
        _text_plan(","),
        _space_adjustment("target"),
        FOCUS,
        cancel=None,
        deadline_monotonic=time.monotonic() + 1.0,
        chunk_utf16_units=64,
    )

    assert result.status == "complete"
    assert result.space_adjustment.status == "applied"
    assert result.space_adjustment.removed_left == 1
    assert result.space_adjustment.strategy == "keyboard"
    assert reader.calls == 2
    assert len(script.batches) == 2
    assert backend.info().capabilities.can_replace_text_range is True


def test_guarded_adjacent_range_drift_falls_back_before_widening() -> None:
    reader = _Reader(_platform(caret=0))
    script = _ScriptedInput()
    backend = _backend("keyboard_only", reader, script)

    result = backend.execute_text_range_replacement(
        _text_plan(","),
        _space_adjustment("target"),
        FOCUS,
        cancel=None,
        deadline_monotonic=time.monotonic() + 1.0,
        chunk_utf16_units=64,
    )

    assert result.status == "complete"
    assert result.space_adjustment.status == "fallback"
    assert result.space_adjustment.removed_left == 0
    assert result.space_adjustment.reason == "space_adjustment_selection_shape_changed"
    assert reader.calls == 1
    assert len(script.batches) == 1


def test_guarded_adjacent_range_partial_widening_is_not_retried() -> None:
    reader = _Reader(_platform(selection=(6, 12)))
    script = _ScriptedInput(inserted_prefix=1)
    backend = _backend("keyboard_only", reader, script)

    result = backend.execute_text_range_replacement(
        _text_plan(","),
        _space_adjustment("target"),
        FOCUS,
        cancel=None,
        deadline_monotonic=time.monotonic() + 1.0,
        chunk_utf16_units=64,
    )

    assert result.status == "indeterminate"
    assert result.space_adjustment.status == "indeterminate"
    assert result.space_adjustment.removed_left is None
    assert reader.calls == 1
    # The second batch is key cleanup, never an add-only text retry.
    assert len(script.batches) == 2


def test_guarded_adjacent_range_cancellation_after_widening_is_indeterminate() -> None:
    cancel = threading.Event()
    reader = _Reader(_platform(selection=(6, 12)))
    script = _ScriptedInput(cancel_on_first_call=cancel)
    backend = _backend("keyboard_only", reader, script)

    result = backend.execute_text_range_replacement(
        _text_plan(","),
        _space_adjustment("target"),
        FOCUS,
        cancel=cancel,
        deadline_monotonic=time.monotonic() + 1.0,
        chunk_utf16_units=64,
    )

    assert cancel.is_set()
    assert result.status == "indeterminate"
    assert result.space_adjustment.status == "indeterminate"
    assert "postcheck_cancelled" in result.space_adjustment.reason
    assert reader.calls == 1
    assert len(script.batches) == 1


def test_guarded_adjacent_range_expired_deadline_sends_no_input() -> None:
    reader = _Reader(_platform(selection=(6, 12)))
    script = _ScriptedInput()
    backend = _backend("keyboard_only", reader, script)

    result = backend.execute_text_range_replacement(
        _text_plan(","),
        _space_adjustment("target"),
        FOCUS,
        cancel=None,
        deadline_monotonic=time.monotonic() - 1.0,
        chunk_utf16_units=64,
    )

    assert result.status == "timeout"
    assert result.space_adjustment.status == "fallback"
    assert reader.calls == 0
    assert script.batches == []


def test_guarded_adjacent_range_partial_text_input_is_not_retried() -> None:
    reader = _Reader(
        _platform(selection=(6, 12)),
        _platform(selection=(5, 12)),
    )
    script = _ScriptedInput(inserted_prefix=2, inserted_prefix_batch=2)
    backend = _backend("keyboard_only", reader, script)

    result = backend.execute_text_range_replacement(
        _text_plan("ab"),
        _space_adjustment("target"),
        FOCUS,
        cancel=None,
        deadline_monotonic=time.monotonic() + 1.0,
        chunk_utf16_units=64,
    )

    assert result.status == "indeterminate"
    assert result.utf16_units_confirmed == 1
    assert result.space_adjustment.status == "indeterminate"
    assert result.space_adjustment.reason == "range_adjustment_text_delivery_partial"
    assert reader.calls == 2
    assert len(script.batches) == 2


def test_keyboard_only_skips_direct_and_verifies_one_marked_batch() -> None:
    direct = _DirectClient(_eligible_direct_result())
    reader = _Reader(_platform(caret=0), _platform(selection=(6, 12)))
    script = _ScriptedInput()
    backend = _backend(
        "keyboard_only",
        reader,
        script,
        semantic_client=direct,
        observation_wait=_unexpected_observation_wait,
    )

    result = backend.execute(_plan(_endpoint_target()))

    assert result.status == "success"
    assert result.executed_ops == result.total_ops == 1
    assert result.effect_evidence is EffectEvidence.VERIFIED
    assert direct.calls == 0
    assert reader.calls == 2
    assert len(script.batches) == 1
    assert all(record[2] == backend.input_marker for record in script.batches[0])
    assert "chosen_strategy=keyboard" in result.details
    assert "movement_basis=estimated" in result.details
    for field in (
        "operation=select_text_range",
        "target_source=document:document",
        "target_text='target'",
        "target_range=[6,12)",
        "occurrence=",
        "anchor_collapsed=true",
        "anchor_edge=collapsed",
        "anchor_direction=forward",
        "anchor_distance=6",
        "context_before_chars=",
        "context_after_chars=",
        "context_before_truncated=",
        "context_after_truncated=",
        "gap_before=false",
        "gap_after=false",
        "configured_strategy=keyboard_only",
        "target_basis=",
        "movement_taps=",
        "movement_cap=512",
        "requested_records=",
        "inserted_records=",
        "cleanup_required=false",
        "cleanup_attempted=false",
        "cleanup_confirmed=true",
        "effect_evidence=verified",
    ):
        assert field in result.details


@pytest.mark.parametrize("change_stage", ["preparation", "final_focus"])
def test_continuity_counter_change_before_emission_sends_zero_input(
    change_stage: str,
) -> None:
    source = _CounterSource()

    def change_on_first_call(call: int) -> None:
        if call == 1:
            source.increment("keyboard")

    reader = _Reader(
        _platform(caret=len(TEXT)),
        on_call=(change_on_first_call if change_stage == "preparation" else None),
    )
    focus_reader = _Reader(
        _platform(caret=len(TEXT)),
        on_call=(change_on_first_call if change_stage == "final_focus" else None),
    )
    script = _ScriptedInput()
    backend = _backend(
        "keyboard_only",
        reader,
        script,
        focus_reader=focus_reader,
        hook_source=source,
    )

    result = backend.execute(_plan(_continuity_endpoint_target()))

    assert result.status == "precondition_failed"
    assert result.executed_ops == 0
    assert "continuity_keyboard_counter_changed" in result.details
    assert "continuity_lease_failure_stage=backend" in result.details
    assert "input_emission_attempted=false" in result.details
    assert script.batches == []


def test_unchanged_continuity_counters_emit_exactly_one_keyboard_batch() -> None:
    source = _CounterSource()

    def change_ignored_wheel(call: int) -> None:
        if call == 1:
            source.increment("mouse_wheel")

    reader = _Reader(
        _platform(caret=len(TEXT)),
        _platform(selection=(6, 12)),
        on_call=change_ignored_wheel,
    )
    script = _ScriptedInput()
    backend = _backend(
        "keyboard_only",
        reader,
        script,
        hook_source=source,
    )

    result = backend.execute(_plan(_continuity_endpoint_target()))

    assert result.status == "success"
    assert result.executed_ops == 1
    assert len(script.batches) == 1
    assert "input_emission_attempted=true" in result.details


@pytest.mark.parametrize(
    ("edge", "boundary"),
    [("before", 6), ("after", 12)],
)
def test_keyboard_caret_edges_use_one_plain_arrow_batch_and_verify(
    edge: str,
    boundary: int,
) -> None:
    direct = _DirectClient(_eligible_direct_result())
    reader = _Reader(_platform(caret=0), _platform(caret=boundary))
    script = _ScriptedInput()
    backend = _backend(
        "keyboard_only",
        reader,
        script,
        semantic_client=direct,
        observation_wait=_unexpected_observation_wait,
    )

    result = backend.execute(_caret_plan(_endpoint_target(), edge))

    assert result.status == "success"
    assert result.executed_ops == result.total_ops == 1
    assert result.effect_evidence is EffectEvidence.VERIFIED
    assert direct.calls == 0
    assert len(script.batches) == 1
    assert all(vk != VK_SHIFT for vk, _flags, _marker in script.batches[0])
    assert "operation=move_caret_to_text" in result.details
    assert f"requested_edge={edge}" in result.details
    assert "chosen_strategy=keyboard" in result.details
    assert "target_source=document:document" in result.details
    assert "anchor_collapsed=true" in result.details
    assert "context_before_chars=" in result.details
    assert "context_after_chars=" in result.details
    assert "context_before_truncated=" in result.details
    assert "context_after_truncated=" in result.details
    assert "gap_before=false" in result.details
    assert "gap_after=false" in result.details


def test_direct_caret_is_prepared_observed_and_never_sends_keyboard_input() -> None:
    direct = _DirectClient(
        ExecutionResult(
            "success",
            "semantic_caret_provider_acknowledged",
            executed_ops=1,
            total_ops=1,
            effect_evidence=EffectEvidence.PROVIDER_ACKNOWLEDGED,
            semantic_disposition=SemanticDisposition.SELECTED,
            semantic_effect_boundary=SemanticEffectBoundary.INVOKED,
        )
    )
    reader = _Reader(_platform(caret=0), _platform(caret=6))
    script = _ScriptedInput()
    backend = _backend("best_available", reader, script, semantic_client=direct)

    result = backend.execute(_caret_plan(_endpoint_target(), "before"))

    assert result.status == "success"
    assert result.effect_evidence is EffectEvidence.VERIFIED
    assert direct.calls == 1
    assert reader.calls == 2
    assert script.batches == []
    assert "chosen_strategy=uia" in result.details


def test_best_available_caret_falls_back_only_from_typed_pre_effect_limit() -> None:
    direct = _DirectClient(_eligible_direct_result())
    reader = _Reader(
        _platform(caret=0),
        _platform(caret=0),
        _platform(caret=6),
    )
    script = _ScriptedInput()
    backend = _backend("best_available", reader, script, semantic_client=direct)

    result = backend.execute(_caret_plan(_endpoint_target(), "before"))

    assert result.status == "success"
    assert result.effect_evidence is EffectEvidence.VERIFIED
    assert direct.calls == 1
    assert len(script.batches) == 1
    assert "direct_disposition=text_selection_unsupported" in result.details


def test_invoked_direct_caret_never_falls_back_to_keyboard() -> None:
    direct = _DirectClient(
        ExecutionResult(
            "error",
            "semantic_select_indeterminate",
            executed_ops=1,
            total_ops=1,
            effect_evidence=EffectEvidence.INDETERMINATE,
            semantic_disposition=SemanticDisposition.EFFECT_INVOKED,
            semantic_effect_boundary=SemanticEffectBoundary.INVOKED,
        )
    )
    reader = _Reader(_platform(caret=0))
    script = _ScriptedInput()
    backend = _backend("best_available", reader, script, semantic_client=direct)

    result = backend.execute(_caret_plan(_endpoint_target(), "before"))

    assert result.status == "error"
    assert result.executed_ops == 1
    assert result.effect_evidence is EffectEvidence.INDETERMINATE
    assert direct.calls == 1
    assert reader.calls == 1
    assert script.batches == []


@pytest.mark.parametrize("strategy", ["uia_only", "keyboard_only"])
def test_fresh_exact_caret_boundary_is_verified_zero_of_one_noop(
    strategy: str,
) -> None:
    direct = _DirectClient(_eligible_direct_result())
    reader = _Reader(_platform(caret=6))
    script = _ScriptedInput()
    backend = _backend(strategy, reader, script, semantic_client=direct)

    result = backend.execute(_caret_plan(_endpoint_target(), "before"))

    assert result.status == "success"
    assert result.executed_ops == 0
    assert result.total_ops == 1
    assert result.effect_evidence is EffectEvidence.VERIFIED
    assert "semantic_caret_already_satisfied" in result.details
    assert direct.calls == 0
    assert script.batches == []


def test_endpoint_only_caret_boundary_cannot_claim_a_verified_noop() -> None:
    resolved = TextSlotResolver().resolve(("target",), _context(caret=6))
    assert not isinstance(resolved, SlotResolutionFailure)
    reader = _Reader()
    script = _ScriptedInput()
    backend = _backend("keyboard_only", reader, script)

    result = backend.execute(_caret_plan(resolved, "before"))

    assert result.status == "precondition_failed"
    assert result.executed_ops == 0
    assert result.effect_evidence is EffectEvidence.NOT_APPLICABLE
    assert "keyboard_caret_noop_unverified" in result.details
    assert script.batches == []


def test_keyboard_caret_unobserved_delivery_and_persistent_wrong_boundary() -> None:
    unobserved_reader = _Reader(
        _platform(caret=0),
        _platform(caret=0, include_selection=False),
    )
    unobserved_script = _ScriptedInput()
    unobserved_backend = _backend(
        "keyboard_only",
        unobserved_reader,
        unobserved_script,
    )

    delivered = unobserved_backend.execute(
        _caret_plan(_endpoint_target(), "before")
    )

    assert delivered.status == "success"
    assert delivered.effect_evidence is EffectEvidence.INPUT_DELIVERED

    wrong_reader = _Reader(
        _platform(caret=0),
        _platform(caret=5),
        _platform(caret=5),
    )
    wrong_script = _ScriptedInput()
    wrong_backend = _backend("keyboard_only", wrong_reader, wrong_script)

    wrong = wrong_backend.execute(_caret_plan(_endpoint_target(), "before"))

    assert wrong.status == "error"
    assert wrong.executed_ops == 1
    assert wrong.effect_evidence is EffectEvidence.INDETERMINATE
    assert "semantic_postcheck_mismatch" in wrong.details
    assert len(wrong_script.batches) == 1


def test_keyboard_caret_cap_and_every_partial_record_prefix_are_truthful() -> None:
    capped_reader = _Reader(_platform(caret=0))
    capped_script = _ScriptedInput()
    capped = _backend("keyboard_only", capped_reader, capped_script, max_steps=5)

    out_of_range = capped.execute(_caret_plan(_endpoint_target(), "before"))

    assert out_of_range.status == "unsupported"
    assert out_of_range.executed_ops == 0
    assert "keyboard_target_out_of_range" in out_of_range.details
    assert capped_script.batches == []

    probe_reader = _Reader(_platform(caret=0), _platform(caret=6))
    probe_script = _ScriptedInput()
    probe = _backend("keyboard_only", probe_reader, probe_script)
    assert probe.execute(_caret_plan(_endpoint_target(), "before")).status == "success"
    requested = len(probe_script.batches[0])

    for inserted in range(requested):
        reader = _Reader(_platform(caret=0))
        script = _ScriptedInput(inserted_prefix=inserted)
        backend = _backend("keyboard_only", reader, script)

        result = backend.execute(_caret_plan(_endpoint_target(), "before"))

        assert result.status == "error"
        assert result.executed_ops == int(inserted > 0)
        assert result.effect_evidence is (
            EffectEvidence.INDETERMINATE
            if inserted
            else EffectEvidence.NOT_APPLICABLE
        )
        assert f"requested_records={requested}" in result.details
        assert f"inserted_records={inserted}" in result.details
        assert backend.poison_record is None
        cleanup_required = "cleanup_required=true" in result.details
        assert len(script.batches) == (2 if cleanup_required else 1)


def test_keyboard_caret_unneutralized_arrow_prefix_poisons_backend() -> None:
    reader = _Reader(_platform(caret=0))
    script = _ScriptedInput("caret_partial", cleanup_success=False)
    backend = _backend("keyboard_only", reader, script)

    result = backend.execute(_caret_plan(_endpoint_target(), "before"))

    assert result.status == "error"
    assert result.executed_ops == 1
    assert result.effect_evidence is EffectEvidence.INDETERMINATE
    assert "keyboard_caret_indeterminate" in result.details
    assert "cleanup_confirmed=false" in result.details
    assert backend.poison_record is not None
    assert backend.poison_record.cause == "input_cleanup_uncertain"
    assert len(script.batches) == 2

    blocked = backend.execute(_caret_plan(_endpoint_target(), "after"))

    assert blocked.status == "error"
    assert blocked.details == "platform_execution_poisoned:input_cleanup_uncertain"
    assert blocked.executed_ops == 0
    assert len(script.batches) == 2


def test_best_available_falls_back_only_from_typed_pre_effect_limitation() -> None:
    direct = _DirectClient(_eligible_direct_result())
    reader = _Reader(_platform(caret=0), _platform(selection=(6, 12)))
    script = _ScriptedInput()
    backend = _backend("best_available", reader, script, semantic_client=direct)

    result = backend.execute(_plan(_endpoint_target()))

    assert result.status == "success"
    assert direct.calls == 1
    assert len(script.batches) == 1
    assert "direct_disposition=text_selection_unsupported" in result.details


def test_keyboard_endpoint_recipe_survives_true_read_only_unavailability() -> None:
    reader = _Reader()
    script = _ScriptedInput()
    backend = _backend("keyboard_only", reader, script)

    result = backend.execute(_plan(_endpoint_target()))

    assert result.status == "success"
    assert result.executed_ops == 1
    assert result.effect_evidence is EffectEvidence.INPUT_DELIVERED
    assert "target_basis=endpoint" in result.details
    assert reader.calls == 2
    assert len(script.batches) == 1


def test_best_available_direct_success_is_observed_without_keyboard_input() -> None:
    direct = _DirectClient(
        ExecutionResult(
            "success",
            "semantic_select_provider_acknowledged",
            executed_ops=1,
            total_ops=1,
            effect_evidence=EffectEvidence.PROVIDER_ACKNOWLEDGED,
            semantic_disposition=SemanticDisposition.SELECTED,
            semantic_effect_boundary=SemanticEffectBoundary.INVOKED,
        )
    )
    reader = _Reader(_platform(selection=(6, 12)))
    script = _ScriptedInput()
    backend = _backend("best_available", reader, script, semantic_client=direct)

    result = backend.execute(_plan(_endpoint_target()))

    assert result.status == "success"
    assert result.effect_evidence is EffectEvidence.VERIFIED
    assert direct.calls == 1
    assert reader.calls == 1
    assert script.batches == []


def test_uia_only_never_prepares_keyboard_and_invoked_direct_never_falls_back() -> None:
    reader = _Reader()
    eligible = _DirectClient(_eligible_direct_result())
    script = _ScriptedInput()
    direct_only = _backend("uia_only", reader, script, semantic_client=eligible)

    unsupported = direct_only.execute(_plan(_endpoint_target()))

    assert unsupported.status == "unsupported"
    assert eligible.calls == 1
    assert reader.calls == 0
    assert script.batches == []

    invoked = _DirectClient(
        ExecutionResult(
            "error",
            "semantic_select_indeterminate",
            executed_ops=1,
            total_ops=1,
            effect_evidence=EffectEvidence.INDETERMINATE,
            semantic_disposition=SemanticDisposition.EFFECT_INVOKED,
            semantic_effect_boundary=SemanticEffectBoundary.INVOKED,
        )
    )
    best_reader = _Reader()
    best_script = _ScriptedInput()
    best = _backend(
        "best_available",
        best_reader,
        best_script,
        semantic_client=invoked,
    )

    uncertain = best.execute(_plan(_endpoint_target()))

    assert uncertain.executed_ops == 1
    assert uncertain.effect_evidence is EffectEvidence.INDETERMINATE
    assert best_reader.calls == 0
    assert best_script.batches == []


def test_out_of_range_and_final_window_drift_send_zero_input() -> None:
    cap_reader = _Reader(_platform(caret=0))
    cap_script = _ScriptedInput()
    capped = _backend(
        "keyboard_only",
        cap_reader,
        cap_script,
        max_steps=1,
    )

    out_of_range = capped.execute(_plan(_endpoint_target()))

    assert out_of_range.status == "unsupported"
    assert out_of_range.executed_ops == 0
    assert "keyboard_target_out_of_range" in out_of_range.details
    assert "movement_taps=" in out_of_range.details
    assert "requested_records=0" in out_of_range.details
    assert "inserted_records=0" in out_of_range.details
    assert cap_script.batches == []

    drift_reader = _Reader(_platform(caret=0))
    drift_script = _ScriptedInput()
    drifted = _backend("keyboard_only", drift_reader, drift_script)
    drifted._semantic_foreground_reader = lambda: OTHER_WINDOW

    drift = drifted.execute(_plan(_endpoint_target()))

    assert drift.status == "precondition_failed"
    assert drift.executed_ops == 0
    assert drift_script.batches == []


@pytest.mark.parametrize(
    ("drift", "detail"),
    [
        ("owner", "final_focus_owner_mismatch"),
        ("ref", "final_focus_ref_mismatch"),
    ],
)
def test_final_focus_owner_and_ref_drift_send_zero_input(
    drift: str,
    detail: str,
) -> None:
    if drift == "owner":
        focus_snapshot = replace(
            _platform(caret=0),
            windows=WindowCatalog(
                active_window=OTHER_WINDOW,
                windows=(WindowInfo(OTHER_WINDOW, is_active=True),),
            ),
        )
    else:
        focus_snapshot = replace(
            _platform(caret=0),
            focus=FocusContext(
                element_ref=ElementRef("test", "other-editor"),
                is_password=False,
            ),
        )
    reader = _Reader(_platform(caret=0))
    focus_reader = _Reader(focus_snapshot)
    script = _ScriptedInput()
    backend = _backend(
        "keyboard_only",
        reader,
        script,
        focus_reader=focus_reader,
    )

    result = backend.execute(_plan(_endpoint_target()))

    assert result.status == "precondition_failed"
    assert result.executed_ops == 0
    assert detail in result.details
    assert focus_reader.calls == 1
    assert script.batches == []


def test_cancellation_published_by_final_focus_read_sends_zero_input() -> None:
    cancel = threading.Event()
    reader = _Reader(_platform(caret=0))
    script = _ScriptedInput()
    backend = _backend("keyboard_only", reader, script)

    def cancel_after_focus(deadline: float) -> PlatformContextSnapshot:
        del deadline
        cancel.set()
        return _platform(caret=0)

    backend._semantic_focus_reader = cancel_after_focus

    result = backend.execute(_plan(_endpoint_target()), cancel)

    assert result.status == "interrupted"
    assert result.executed_ops == 0
    assert script.batches == []


def test_fresh_anchor_contradiction_and_permission_denial_send_zero_input() -> None:
    mismatch_reader = _Reader(_platform(caret=len(TEXT)))
    mismatch_script = _ScriptedInput()
    mismatch_backend = _backend("keyboard_only", mismatch_reader, mismatch_script)

    mismatch = mismatch_backend.execute(_plan(_endpoint_target()))

    assert mismatch.status == "precondition_failed"
    assert mismatch.executed_ops == 0
    assert mismatch_script.batches == []

    # Observe-only: an indeterminate password classification no longer
    # refuses keyboard input (see AGENTS.md core design decision).
    password_snapshot = _platform(caret=0)
    password_snapshot = replace(
        password_snapshot,
        focus=FocusContext(element_ref=FOCUS, is_password=None),
    )
    password_reader = _Reader(password_snapshot)
    password_script = _ScriptedInput()
    password_backend = _backend("keyboard_only", password_reader, password_script)

    allowed = password_backend.execute(_plan(_endpoint_target()))

    assert allowed.status != "permission_denied"
    assert password_script.batches != []

    # Provider-reported permission denial evidence still refuses.
    denied_snapshot = replace(
        _platform(caret=0),
        quality=ContextQuality(permission_denied_fields=("selection.text",)),
    )
    denied_reader = _Reader(denied_snapshot)
    denied_script = _ScriptedInput()
    denied_backend = _backend("keyboard_only", denied_reader, denied_script)

    denied = denied_backend.execute(_plan(_endpoint_target()))

    assert denied.status == "permission_denied"
    assert denied.executed_ops == 0
    assert denied_script.batches == []

    missing_focus_reader = _Reader(replace(_platform(caret=0), focus=None))
    missing_focus_script = _ScriptedInput()
    missing_focus_backend = _backend(
        "keyboard_only",
        missing_focus_reader,
        missing_focus_script,
    )

    missing_focus = missing_focus_backend.execute(_plan(_endpoint_target()))

    assert missing_focus.status == "permission_denied"
    assert missing_focus.executed_ops == 0
    assert missing_focus_script.batches == []


def test_full_delivery_without_observation_is_input_delivered() -> None:
    reader = _Reader(_platform(caret=0), _platform(caret=0, include_selection=False))
    script = _ScriptedInput()
    backend = _backend("keyboard_only", reader, script)

    result = backend.execute(_plan(_endpoint_target()))

    assert result.status == "success"
    assert result.effect_evidence is EffectEvidence.INPUT_DELIVERED
    assert result.executed_ops == 1


def test_transient_postread_mismatch_verifies_on_one_bounded_recheck() -> None:
    waits: list[float] = []
    reader = _Reader(
        _platform(caret=0),
        _platform(selection=(0, 5)),
        _platform(selection=(6, 12)),
    )
    script = _ScriptedInput()
    backend = _backend(
        "keyboard_only",
        reader,
        script,
        observation_wait=lambda cancel, seconds: waits.append(seconds) or False,
    )

    result = backend.execute(_plan(_endpoint_target()))

    assert result.status == "success"
    assert result.executed_ops == 1
    assert result.effect_evidence is EffectEvidence.VERIFIED
    assert "observation=verified_after_recheck" in result.details
    assert "observation_attempts=2" in result.details
    assert "observation_recheck_ms=40" in result.details
    assert waits == [pytest.approx(0.04)]
    assert reader.calls == 3
    assert len(script.batches) == 1


def test_persistent_selection_mismatch_is_input_delivered_without_retry() -> None:
    waits: list[float] = []
    reader = _Reader(
        _platform(caret=0),
        _platform(selection=(0, 5)),
        _platform(selection=(0, 5)),
    )
    script = _ScriptedInput()
    backend = _backend(
        "keyboard_only",
        reader,
        script,
        observation_wait=lambda cancel, seconds: waits.append(seconds) or False,
    )

    result = backend.execute(_plan(_endpoint_target()))

    assert result.status == "success"
    assert result.executed_ops == 1
    assert result.effect_evidence is EffectEvidence.INPUT_DELIVERED
    assert "observation=observation_inconclusive" in result.details
    assert "observation_attempts=2" in result.details
    assert "observation_recheck_ms=40" in result.details
    assert waits == [pytest.approx(0.04)]
    assert reader.calls == 3
    assert len(script.batches) == 1


def test_postread_environment_mismatch_remains_indeterminate_without_recheck() -> None:
    observed_elsewhere = replace(
        _platform(selection=(6, 12)),
        windows=WindowCatalog(
            active_window=OTHER_WINDOW,
            windows=(WindowInfo(OTHER_WINDOW, is_active=True),),
        ),
    )
    reader = _Reader(_platform(caret=0), observed_elsewhere)
    script = _ScriptedInput()
    backend = _backend(
        "keyboard_only",
        reader,
        script,
        observation_wait=_unexpected_observation_wait,
    )

    result = backend.execute(_plan(_endpoint_target()))

    assert result.status == "error"
    assert result.executed_ops == 1
    assert result.effect_evidence is EffectEvidence.INDETERMINATE
    assert "observation=observation_environment_mismatch" in result.details
    assert "observation_attempts=1" in result.details
    assert len(script.batches) == 1


def test_cancellation_during_observation_recheck_preserves_input_delivery() -> None:
    cancel = threading.Event()
    reader = _Reader(_platform(caret=0), _platform(selection=(0, 5)))
    script = _ScriptedInput()

    def cancel_wait(token: threading.Event | None, seconds: float) -> bool:
        del seconds
        assert token is cancel
        cancel.set()
        return True

    backend = _backend(
        "keyboard_only",
        reader,
        script,
        observation_wait=cancel_wait,
    )

    result = backend.execute(_plan(_endpoint_target()), cancel)

    assert result.status == "success"
    assert result.executed_ops == 1
    assert result.effect_evidence is EffectEvidence.INPUT_DELIVERED
    assert "observation_second=cancelled" in result.details
    assert "observation_attempts=1" in result.details
    assert len(script.batches) == 1


def test_fresh_exact_existing_selection_is_verified_zero_of_one_noop() -> None:
    reader = _Reader(_platform(selection=(6, 12)))
    script = _ScriptedInput()
    backend = _backend("keyboard_only", reader, script)

    result = backend.execute(_plan(_endpoint_target()))

    assert result.status == "success"
    assert result.executed_ops == 0
    assert result.total_ops == 1
    assert result.effect_evidence is EffectEvidence.VERIFIED
    assert "semantic_selection_already_satisfied" in result.details
    assert script.batches == []


@pytest.mark.parametrize(
    ("mode", "cleanup_success", "executed", "poisoned"),
    [
        ("zero", True, 0, False),
        ("partial", True, 1, False),
        ("partial", False, 1, True),
    ],
)
def test_every_input_prefix_has_exact_count_and_cleanup_poison(
    mode: str,
    cleanup_success: bool,
    executed: int,
    poisoned: bool,
) -> None:
    reader = _Reader(_platform(caret=0))
    script = _ScriptedInput(mode, cleanup_success=cleanup_success)
    backend = _backend("keyboard_only", reader, script)

    result = backend.execute(_plan(_endpoint_target()))

    assert result.status == "error"
    assert result.executed_ops == executed
    assert result.effect_evidence is (
        EffectEvidence.INDETERMINATE
        if executed
        else EffectEvidence.NOT_APPLICABLE
    )
    assert (backend.poison_record is not None) is poisoned
    if mode == "partial":
        assert "shift_cleanup_required=true" in result.details
        assert len(script.batches) == 2
    else:
        assert len(script.batches) == 1


def test_every_incomplete_input_prefix_reports_exact_records_and_neutrality() -> None:
    probe_reader = _Reader(_platform(caret=0), _platform(selection=(6, 12)))
    probe_script = _ScriptedInput()
    probe = _backend("keyboard_only", probe_reader, probe_script)

    complete = probe.execute(_plan(_endpoint_target()))

    assert complete.status == "success"
    requested = len(probe_script.batches[0])
    assert requested > 0

    for inserted in range(requested):
        reader = _Reader(_platform(caret=0))
        script = _ScriptedInput(inserted_prefix=inserted)
        backend = _backend("keyboard_only", reader, script)

        result = backend.execute(_plan(_endpoint_target()))

        assert result.status == "error"
        assert result.executed_ops == int(inserted > 0)
        assert result.effect_evidence is (
            EffectEvidence.INDETERMINATE
            if inserted
            else EffectEvidence.NOT_APPLICABLE
        )
        assert f"requested_records={requested}" in result.details
        assert f"inserted_records={inserted}" in result.details
        assert backend.poison_record is None
        cleanup_required = "cleanup_required=true" in result.details
        assert len(script.batches) == (2 if cleanup_required else 1)


def test_cancellation_during_partial_dispatch_cannot_skip_shift_cleanup() -> None:
    cancel = threading.Event()
    reader = _Reader(_platform(caret=0))
    script = _ScriptedInput("partial", cancel_on_first_call=cancel)
    backend = _backend("keyboard_only", reader, script)

    result = backend.execute(_plan(_endpoint_target()), cancel)

    assert cancel.is_set()
    assert result.status == "error"
    assert result.executed_ops == 1
    assert result.effect_evidence is EffectEvidence.INDETERMINATE
    assert "cleanup_attempted=true" in result.details
    assert "cleanup_confirmed=true" in result.details
    assert len(script.batches) == 2
    assert backend.poison_record is None


def _backend(
    strategy: str,
    reader: _Reader,
    script: _ScriptedInput,
    *,
    semantic_client: _DirectClient | None = None,
    focus_reader: _Reader | None = None,
    observation_wait: Callable[[threading.Event | None, float], bool] | None = None,
    max_steps: int = 512,
    hook_source: _CounterSource | None = None,
) -> _Backend:
    keyboard = KeyboardController(
        marker=1,
        send_input=script,
        get_last_error=lambda: 5,
    )
    backend = _Backend(
        keyboard=keyboard,
        context_config=ContextConfig(),
        actions_config=ActionsConfig(
            semantic_text_strategy=strategy,  # type: ignore[arg-type]
            semantic_keyboard_max_steps=max_steps,
        ),
        uia_factory=lambda config, monotonic: UnavailableUiaCapture("test"),
        semantic_client=semantic_client,
        semantic_context_reader=reader,
        semantic_focus_reader=(
            focus_reader if focus_reader is not None else lambda deadline: _platform(caret=0)
        ),
        semantic_foreground_reader=lambda: WINDOW,
        semantic_window_comparator=_compare,
        semantic_observation_wait=(
            observation_wait
            if observation_wait is not None
            else lambda cancel, seconds: False
        ),
        hook_source_factory=(
            None
            if hook_source is None
            else lambda marker: HookStartResult(  # type: ignore[arg-type]
                hook_source,
                f"test:{marker}",
            )
        ),
    )
    if hook_source is not None:
        assert backend.start_invalidation_source() is hook_source
    return backend


def _eligible_direct_result() -> ExecutionResult:
    return ExecutionResult(
        "unsupported",
        "text_selection_unsupported",
        executed_ops=0,
        total_ops=1,
        semantic_disposition=SemanticDisposition.TEXT_SELECTION_UNSUPPORTED,
        semantic_effect_boundary=SemanticEffectBoundary.PROVEN_PRE_EFFECT,
    )


def _unexpected_observation_wait(
    cancel: threading.Event | None,
    seconds: float,
) -> bool:
    del cancel, seconds
    raise AssertionError("observation recheck was not expected")


def _endpoint_target() -> ResolvedTextTarget:
    context = _context(caret=0)
    resolved = TextSlotResolver().resolve(("target",), context)
    assert not isinstance(resolved, SlotResolutionFailure)
    return resolved


def _continuity_endpoint_target() -> ResolvedTextTarget:
    resolved = TextSlotResolver().resolve(("target",), _context(caret=len(TEXT)))
    assert not isinstance(resolved, SlotResolutionFailure)
    assert resolved.signature is not None
    lease = DictationContinuityLease(
        chain_id="dictation-context:test",
        source_utterance_id="dictated",
        retained_tail=TEXT,
        expected_foreground_count=0,
        expected_keyboard_count=0,
        expected_mouse_button_count=0,
    )
    return replace(
        resolved,
        source="dictation_continuity",
        signature=replace(
            resolved.signature,
            left_complete=False,
            right_complete=False,
        ),
        evidence="context_unavailable",
        overlap_status="no_overlap",
        continuity_lease=lease,
    )


def _context(
    *,
    caret: int | None = None,
    selection: tuple[int, int] | None = None,
) -> ContextSnapshot:
    if selection is None:
        assert caret is not None
        start = end = caret
    else:
        start, end = selection
    selected = TEXT[start:end]
    return ContextSnapshot(
        snapshot_id="semantic-test",
        windows=WindowCatalog(
            active_window=WINDOW,
            windows=(WindowInfo(WINDOW, is_active=True),),
        ),
        focus=FocusContext(element_ref=FOCUS, is_password=False),
        selection=SelectionContext(
            text=selected,
            is_collapsed=start == end,
        ),
        document=DocumentContext(
            full_text=TEXT,
            full_text_available=True,
            full_text_truncated=False,
        ),
        surrounding_text=SurroundingTextContext(
            before=TEXT[:start],
            selected=selected,
            after=TEXT[end:],
            before_edge=("document_edge" if start == 0 else "contiguous"),
            after_edge=("document_edge" if end == len(TEXT) else "contiguous"),
        ),
    )


def _platform(
    *,
    caret: int | None = None,
    selection: tuple[int, int] | None = None,
    include_selection: bool = True,
) -> PlatformContextSnapshot:
    context = _context(caret=caret, selection=selection)
    return PlatformContextSnapshot(
        windows=context.windows,
        focus=context.focus,
        selection=context.selection if include_selection else None,
        document=context.document,
        surrounding_text=context.surrounding_text,
        foreground_consistent=True,
    )


def _plan(target: ResolvedTextTarget) -> ActionPlan:
    return ActionPlan(
        plan_id="semantic-keyboard",
        ops=(OpSelectText(target),),
        source_utterance_id="utt",
        risk="low",
        preconditions=ActionPreconditions(expected_active_window=WINDOW),
    )


def _text_plan(text: str) -> ActionPlan:
    return ActionPlan(
        plan_id="adjacent-space-replacement",
        ops=(OpText(text),),
        source_utterance_id="utt",
        risk="low",
        preconditions=ActionPreconditions(expected_active_window=WINDOW),
    )


def _space_adjustment(selected: str) -> BoundarySpaceAdjustment:
    return BoundarySpaceAdjustment(
        left=BoundarySpaceSideAdjustment(
            "left",
            status="planned",
            reason="punctuation_join",
            adjacent_space_count=1,
            required_space_count=0,
            remove_count=1,
            guard="a ",
            provenance="spoken_punctuation:comma:join_left",
        ),
        replacing_selection=True,
        selection_text=selected,
        selection_text_hash=hashlib.sha256(selected.encode()).hexdigest(),
    )


def _caret_plan(target: ResolvedTextTarget, edge: str) -> ActionPlan:
    return ActionPlan(
        plan_id="semantic-keyboard-caret",
        ops=(OpMoveCaretToText(target, edge),),  # type: ignore[arg-type]
        source_utterance_id="utt",
        risk="low",
        preconditions=ActionPreconditions(expected_active_window=WINDOW),
    )


def _compare(expected: WindowRef, current: WindowRef) -> WindowRefComparison:
    matches = expected == current
    return WindowRefComparison(
        matches,
        "full" if matches else "none",
        compared_components=("backend", "opaque_id"),
    )
