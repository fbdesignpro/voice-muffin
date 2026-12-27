# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from concurrent.futures import CancelledError
from dataclasses import dataclass, replace

import pytest

from voice_muffin.commands.model import OpMouseClickAt, OpMouseMoveAt
from voice_muffin.context.model import ElementRef, Rect, WindowRef
from voice_muffin.core.config import ShowConfig
from voice_muffin.core.show_numbers import show_target_numbers
from voice_muffin.platform.base import ExecutionResult
from voice_muffin.platform.show_hints import ShowHintAck, ShowHintDiagnostics
from voice_muffin.platform.show_targets import (
    ExcludedWindow,
    PhysicalPoint,
    ShowTarget,
    ShowTargetCapture,
    ShowTargetValidation,
)
from voice_muffin.recognition.overlay_actions import DEFAULT_POINTER_ACTION, PointerAction
from voice_muffin.recognition.show_numbers import ShowUtteranceResolution
from voice_muffin.runtime.show_controller import (
    ShowController,
    ShowTransitionRequest,
)


def test_activation_acknowledges_snapshot_before_publishing_active_admission() -> None:
    enumerator = _Enumerator((_capture(1),))
    renderer = _Renderer()
    controller = ShowController(ShowConfig(), enumerator, renderer)

    result = controller.request_transition(_request("one", "off", "transient"))

    assert result.disposition == "changed"
    assert (result.mode, result.mode_epoch, result.target_epoch) == (
        "transient",
        1,
        1,
    )
    assert result.routing_generation == 1
    assert [(event.action, event.target_epoch) for event in result.target_events] == [
        ("shown", 1)
    ]
    assert (result.target_events[0].capture_ms, result.target_events[0].paint_ms) == (
        4.5,
        3.25,
    )
    assert renderer.calls[:2] == ["start", "show:1"]
    assert enumerator.exclusions == [(917,)]
    admission = controller.current_admission()
    assert (
        admission.mode,
        admission.lifecycle,
        admission.mode_epoch,
        admission.target_epoch,
        admission.target_count,
    ) == ("transient", "active", 1, 1, 1)


def test_show_on_promotes_transient_without_reacquiring_or_repainting_targets() -> None:
    enumerator = _Enumerator((_capture(1), _capture(2)))
    renderer = _Renderer()
    controller = ShowController(ShowConfig(), enumerator, renderer)
    activated = controller.request_transition(_request("one-shot", "off", "transient"))
    before = controller.current_admission()

    promoted = controller.request_transition(
        _request("promote", "transient", "sticky")
    )
    after = controller.current_admission()

    assert (promoted.disposition, promoted.mode, promoted.reason) == (
        "changed",
        "sticky",
        "command",
    )
    assert (promoted.mode_epoch, promoted.target_epoch, promoted.target_revision) == (
        2,
        activated.target_epoch,
        activated.target_revision,
    )
    assert promoted.routing_generation == activated.routing_generation + 1
    assert promoted.target_events == ()
    assert (after.mode, after.lifecycle, after.routing_mode) == (
        "sticky",
        "active",
        "show_sticky",
    )
    assert (after.target_epoch, after.target_revision, after.target_count) == (
        before.target_epoch,
        before.target_revision,
        before.target_count,
    )
    assert len(enumerator.exclusions) == 1
    assert renderer.calls == ["start", "show:1"]


def test_sticky_refresh_replaces_target_epoch_without_changing_route_generation() -> None:
    enumerator = _Enumerator((_capture(1), _capture(2)))
    renderer = _Renderer()
    controller = ShowController(ShowConfig(), enumerator, renderer)
    first = controller.request_transition(_request("first", "off", "sticky"))
    first_route = first.routing_generation

    refreshed = controller.request_transition(
        _request("refresh", "sticky", "sticky")
    )

    assert refreshed.disposition == "changed"
    assert (refreshed.mode, refreshed.mode_epoch, refreshed.target_epoch) == (
        "sticky",
        2,
        2,
    )
    assert refreshed.routing_generation == first_route
    assert [event.action for event in refreshed.target_events] == [
        "hidden",
        "refreshed",
    ]
    assert {event.transition_id for event in refreshed.target_events} == {"refresh"}
    assert renderer.calls == ["start", "show:1", "hide", "show:2"]


def test_bare_show_from_sticky_hides_snapshot_and_switches_off() -> None:
    renderer = _Renderer()
    controller = ShowController(
        ShowConfig(),
        _Enumerator((_capture(1),)),
        renderer,
    )
    controller.request_transition(_request("first", "off", "sticky"))

    switched = controller.request_transition(
        _request("switch", "sticky", "transient")
    )

    assert (switched.disposition, switched.mode, switched.reason) == (
        "changed",
        "off",
        "command",
    )
    assert [(event.action, event.target_epoch) for event in switched.target_events] == [
        ("hidden", 1)
    ]
    assert switched.target_epoch is None
    assert switched.mode_epoch == 2
    assert switched.routing_generation == 2
    assert controller.current_admission().routing_mode == "normal"
    assert renderer.calls[-1] == "hide"


def test_empty_capture_compensates_to_off_and_restores_normal_route() -> None:
    controller = ShowController(
        ShowConfig(),
        _Enumerator((_capture(0),)),
        _Renderer(),
    )

    result = controller.request_transition(_request("empty", "off", "sticky"))

    assert (result.disposition, result.refusal_reason) == ("refused", "no_targets")
    admission = controller.current_admission()
    assert (admission.mode, admission.lifecycle, admission.routing_mode) == (
        "off",
        "off",
        "normal",
    )
    assert admission.target_epoch is None


def test_capture_exception_compensates_to_off_and_restores_normal_route() -> None:
    controller = ShowController(
        ShowConfig(),
        _FailingEnumerator(),
        _Renderer(),
    )

    result = controller.request_transition(_request("capture-failed", "off", "sticky"))

    assert (result.disposition, result.refusal_reason) == (
        "refused",
        "capture_failed",
    )
    admission = controller.current_admission()
    assert (admission.mode, admission.lifecycle, admission.routing_mode) == (
        "off",
        "off",
        "normal",
    )


def test_activation_renderer_rejection_never_publishes_active_state() -> None:
    renderer = _Renderer(fail_epoch=1)
    controller = ShowController(
        ShowConfig(),
        _Enumerator((_capture(1),)),
        renderer,
    )

    result = controller.request_transition(_request("paint-failed", "off", "transient"))

    assert (result.disposition, result.refusal_reason) == (
        "refused",
        "renderer_failed",
    )
    admission = controller.current_admission()
    assert (admission.mode, admission.lifecycle, admission.target_epoch) == (
        "off",
        "off",
        None,
    )
    assert renderer.calls == ["start", "show:1", "hide"]


def test_number_resolution_is_bound_to_exact_speech_start_snapshot() -> None:
    enumerator = _Enumerator((_capture(1), _capture(1)))
    controller = ShowController(ShowConfig(), enumerator, _Renderer())
    controller.request_transition(_request("first", "off", "sticky"))
    admitted = controller.current_admission()
    number = ShowUtteranceResolution(
        "number",
        "show_sticky",
        admitted.routing_generation,
        1,
        "one",
        False,
        "complete_integer",
    )

    available = controller.resolve_recognition(admitted, number)
    controller.request_transition(_request("refresh", "sticky", "sticky"))
    stale = controller.resolve_recognition(admitted, number)

    assert (available.disposition, available.reason, available.number) == (
        "number",
        "complete_integer",
        1,
    )
    assert (stale.disposition, stale.reason) == (
        "show_not_ready",
        "show_snapshot_changed",
    )


def test_refresh_failure_exits_sticky_and_reports_refresh_failed() -> None:
    renderer = _Renderer(fail_epoch=2)
    controller = ShowController(
        ShowConfig(),
        _Enumerator((_capture(1), _capture(1))),
        renderer,
    )
    controller.request_transition(_request("first", "off", "sticky"))

    failed = controller.request_transition(_request("refresh", "sticky", "sticky"))

    assert (failed.disposition, failed.mode, failed.reason) == (
        "changed",
        "off",
        "refresh_failed",
    )
    assert controller.current_admission().routing_mode == "normal"
    assert controller.snapshot is None


def test_refresh_hide_exception_is_compensated_and_exits_show() -> None:
    renderer = _Renderer(raise_hide_once=True)
    controller = ShowController(
        ShowConfig(),
        _Enumerator((_capture(1),)),
        renderer,
    )
    controller.request_transition(_request("first", "off", "sticky"))

    failed = controller.request_transition(_request("refresh", "sticky", "sticky"))

    assert (failed.disposition, failed.mode, failed.reason) == (
        "changed",
        "off",
        "refresh_failed",
    )
    assert [(event.action, event.reason) for event in failed.target_events] == [
        ("hidden", "refresh_failed")
    ]
    assert controller.current_admission().routing_mode == "normal"
    assert renderer.calls[-2:] == ["hide", "hide"]


def test_state_commit_rejection_reuses_the_unpublished_mode_epoch() -> None:
    controller = ShowController(
        ShowConfig(),
        _Enumerator((_capture(1), _capture(1))),
        _Renderer(),
    )
    first = controller.request_transition(_request("first", "off", "sticky"))

    controller.state_commit_failed()
    retried = controller.request_transition(_request("retry", "off", "sticky"))

    assert first.mode_epoch == retried.mode_epoch == 1
    assert (first.target_epoch, retried.target_epoch) == (1, 2)
    assert controller.current_admission().lifecycle == "active"


def test_transient_click_plan_uses_snapshot_point_then_hides_and_exits() -> None:
    enumerator = _Enumerator((_capture(1),), validation="element_mismatch")
    renderer = _Renderer()
    controller = ShowController(ShowConfig(), enumerator, renderer)
    controller.request_transition(_request("activate", "off", "transient"))
    admission = controller.current_admission()

    prepared = controller.prepare_click(admission, 1, utterance_id="number-one")
    assert prepared.preflight.status == "valid"
    assert prepared.plan is not None
    assert (prepared.plan.ops[0].x, prepared.plan.ops[0].y) == (50, 35)  # type: ignore[attr-defined]
    assert enumerator.validation_calls == 0

    completed = controller.complete_click(
        prepared,
        ExecutionResult("success", executed_ops=1, total_ops=1),
        transition_id="click-one",
    )

    assert (completed.disposition, completed.mode, completed.reason) == (
        "changed",
        "off",
        "click",
    )
    assert [(event.action, event.transition_id) for event in completed.target_events] == [
        ("hidden", "click-one")
    ]
    assert controller.current_admission().mode == "off"
    assert renderer.calls[-1] == "hide"


def test_sticky_click_hides_waits_and_replaces_only_the_target_epoch() -> None:
    settle_observations: list[tuple[float, int | None, str]] = []
    enumerator = _Enumerator((_capture(1), _capture(2)))
    renderer = _Renderer()

    def settle(cancel: threading.Event, timeout: float) -> bool:
        settle_observations.append((timeout, renderer.rendered_epoch, renderer.calls[-1]))
        return cancel.is_set()

    controller = ShowController(
        ShowConfig(sticky_refresh_delay_ms=25),
        enumerator,
        renderer,
        settle_wait=settle,
    )
    activated = controller.request_transition(_request("activate", "off", "sticky"))
    admission = controller.current_admission()
    prepared = controller.prepare_click(admission, 1, utterance_id="number-one")

    completed = controller.complete_click(
        prepared,
        ExecutionResult("success", executed_ops=1, total_ops=1),
        transition_id="click-refresh",
    )

    assert completed.disposition == "silent"
    assert [
        (event.action, event.reason, event.target_epoch)
        for event in completed.target_events
    ] == [
        ("hidden", "click", 1),
        ("refreshed", "click", 2),
    ]
    current = controller.current_admission()
    assert (current.mode_epoch, current.target_epoch, current.routing_generation) == (
        activated.mode_epoch,
        2,
        activated.routing_generation,
    )
    assert current.lifecycle == "active"
    assert enumerator._index == 2
    assert settle_observations == [(0.025, None, "hide")]
    assert renderer.calls == ["start", "show:1", "hide", "show:2"]


def test_external_target_mismatch_does_not_block_captured_click() -> None:
    enumerator = _Enumerator(
        (_capture(1), _capture(1)),
        validation="owner_mismatch",
    )
    controller = ShowController(
        ShowConfig(),
        enumerator,
        _Renderer(),
        validator=enumerator,
    )
    controller.request_transition(_request("activate", "off", "sticky"))

    prepared = controller.prepare_click(
        controller.current_admission(),
        1,
        utterance_id="direct-click",
    )
    assert prepared.preflight.status == "valid"
    assert prepared.plan is not None
    assert enumerator.validation_calls == 0

    completed = controller.complete_click(
        prepared,
        ExecutionResult("success", executed_ops=1, total_ops=1),
        transition_id="direct-click",
    )
    assert completed.disposition == "silent"
    assert [event.action for event in completed.target_events] == [
        "hidden",
        "refreshed",
    ]
    assert enumerator._index == 2
    assert controller.current_admission().target_epoch == 2


def test_transient_input_count_change_does_not_delay_or_refuse_click() -> None:
    source = _InputSource({"keyboard": 3})
    enumerator = _Enumerator((_capture(1),))
    controller = ShowController(
        ShowConfig(),
        enumerator,
        _Renderer(),
        input_source=source,
    )
    controller.request_transition(_request("activate", "off", "transient"))
    source.values["keyboard"] = 4

    prepared = controller.prepare_click(
        controller.current_admission(),
        1,
        utterance_id="invalidated",
    )
    assert prepared.preflight.status == "valid"
    assert prepared.plan is not None
    assert enumerator.validation_calls == 0
    completed = controller.complete_click(
        prepared,
        ExecutionResult("success", executed_ops=1, total_ops=1),
        transition_id="invalidated-refresh",
    )
    assert [event.action for event in completed.target_events] == ["hidden"]
    assert controller.current_admission().mode == "off"


def test_sticky_input_count_drift_keeps_mapping_without_revalidation() -> None:
    source = _InputSource({"keyboard": 3})
    enumerator = _Enumerator((_capture(1), _capture(1)))
    controller = ShowController(
        ShowConfig(),
        enumerator,
        _Renderer(),
        input_source=source,
    )
    controller.request_transition(_request("activate", "off", "sticky"))
    source.values["keyboard"] = 4

    prepared = controller.prepare_click(
        controller.current_admission(),
        1,
        utterance_id="sticky-drift",
    )

    assert prepared.preflight.status == "valid"
    assert prepared.plan is not None
    assert enumerator.validation_calls == 0
    completed = controller.complete_click(
        prepared,
        ExecutionResult("success", executed_ops=1, total_ops=1),
        transition_id="sticky-drift",
    )
    assert [event.action for event in completed.target_events] == [
        "hidden",
        "refreshed",
    ]
    assert enumerator._index == 2
    assert controller.current_admission().target_epoch == 2


def test_epoch_mismatch_and_hidden_renderer_both_fail_before_plan_creation() -> None:
    enumerator = _Enumerator((_capture(1), _capture(1)))
    renderer = _Renderer()
    controller = ShowController(ShowConfig(), enumerator, renderer)
    controller.request_transition(_request("activate", "off", "sticky"))
    admission = controller.current_admission()
    assert admission.target_epoch is not None

    stale = controller.prepare_click(
        replace(admission, target_epoch=admission.target_epoch + 1),
        1,
        utterance_id="stale-epoch",
    )
    assert (stale.preflight.status, stale.plan) == ("stale_snapshot", None)
    controller.complete_click(stale, None, transition_id="stale-epoch")

    renderer.rendered_epoch = None
    hidden = controller.prepare_click(admission, 1, utterance_id="hidden-epoch")
    assert (hidden.preflight.status, hidden.plan) == ("hidden_snapshot", None)
    completed = controller.complete_click(hidden, None, transition_id="hidden-epoch")
    assert completed.target_events == ()
    assert enumerator._index == 1


def test_number_admitted_during_sticky_click_refresh_has_zero_effects() -> None:
    entered = threading.Event()
    release = threading.Event()
    delays: list[float] = []

    def blocking_settle(cancel: threading.Event, timeout: float) -> bool:
        delays.append(timeout)
        entered.set()
        assert release.wait(1)
        return cancel.is_set()

    enumerator = _Enumerator((_capture(1), _capture(1)))
    controller = ShowController(
        ShowConfig(sticky_refresh_delay_ms=500),
        enumerator,
        _Renderer(),
        settle_wait=blocking_settle,
    )
    controller.request_transition(_request("activate", "off", "sticky"))
    admission = controller.current_admission()
    prepared = controller.prepare_click(admission, 1, utterance_id="cancel-click")
    completions = []
    worker = threading.Thread(
        target=lambda: completions.append(
            controller.complete_click(
                prepared,
                ExecutionResult("success", executed_ops=1, total_ops=1),
                transition_id="cancel-click",
            )
        )
    )
    worker.start()
    assert entered.wait(1)

    current = controller.current_admission()
    resolved = controller.resolve_recognition(
        current,
        ShowUtteranceResolution(
            "number",
            "show_sticky",
            current.routing_generation,
            1,
            "one",
            False,
            "complete_integer",
        ),
    )

    assert (current.lifecycle, current.target_epoch) == ("refreshing", None)
    assert (resolved.disposition, resolved.number, resolved.reason) == (
        "show_not_ready",
        None,
        "show_refresh_in_progress",
    )
    assert enumerator._index == 1

    release.set()
    worker.join(2)
    assert not worker.is_alive()
    assert delays == [0.5]
    assert len(completions) == 1
    assert [event.action for event in completions[0].target_events] == [
        "hidden",
        "refreshed",
    ]
    assert controller.current_admission().target_epoch == 2


def test_environment_refresh_ignores_ordinary_speech_but_reacts_to_focus_drift() -> None:
    source = _InputSource({"keyboard": 3})
    enumerator = _Enumerator(
        (
            _capture(1, window_id="101:20:30"),
            _capture(1, window_id="202:40:60"),
        )
    )
    controller = ShowController(
        ShowConfig(sticky_refresh_delay_ms=10),
        enumerator,
        _Renderer(),
        input_source=source,
        settle_wait=lambda cancel, timeout: cancel.is_set(),
    )
    activated = controller.request_transition(_request("activate", "off", "sticky"))
    request = ShowTransitionRequest(
        "environment",
        "ordinary-speech",
        "sticky",
        "sticky",
        cause="focus_change",
    )

    unchanged = controller.refresh_for_environment_change(
        request,
        foreground_window=WindowRef("windows", "101:20:30"),
        environment_generation=8,
    )
    assert unchanged.target_events == ()
    assert enumerator._index == 1

    refreshed = controller.refresh_for_environment_change(
        request,
        foreground_window=WindowRef("windows", "202:40:60"),
        environment_generation=8,
    )
    assert [event.action for event in refreshed.target_events] == [
        "hidden",
        "refreshed",
    ]
    assert {event.reason for event in refreshed.target_events} == {"focus_change"}
    admission = controller.current_admission()
    assert admission.mode_epoch == activated.mode_epoch
    assert admission.target_epoch == 2


@pytest.mark.parametrize(
    "foreground_count,final_count",
    ((2, 4), (10, 12), (90, 92), (171, 173)),
)
def test_progressive_activation_extends_one_epoch_without_renumbering_prefix(
    foreground_count: int,
    final_count: int,
) -> None:
    foreground, final = _progressive_captures(foreground_count, final_count)
    operation = _ProgressiveOperation(foreground, final)
    replacement = _ProgressiveOperation(final, final, final_ready=True)
    renderer = _Renderer()
    controller = ShowController(
        ShowConfig(),
        _ProgressiveEnumerator(operation, replacement),
        renderer,
    )
    notifications: list[str] = []
    controller.bind_continuation_notifier(notifications.append)

    activated = controller.request_transition(_request("progressive", "off", "sticky"))
    admitted = controller.current_admission()

    assert activated.disposition == "changed"
    assert activated.target_revision == 1
    assert activated.target_events[0].capture_stage == "foreground"
    assert (admitted.target_count, admitted.target_revision) == (foreground_count, 1)
    assert renderer.addresses == [(1, 1)]

    operation.finish()
    assert notifications == [controller.diagnostics().continuation_id]
    extended = controller.complete_capture_extension(notifications[0])

    assert [(event.action, event.target_revision) for event in extended.target_events] == [
        ("extended", 2)
    ]
    assert extended.target_events[0].transition_id == "progressive"
    assert renderer.addresses == [(1, 1), (1, 2)]
    snapshot = controller.snapshot
    assert snapshot is not None
    assert snapshot.targets[:foreground_count] == foreground.targets
    assert (snapshot.epoch, snapshot.revision, snapshot.capture_stage) == (
        1,
        2,
        "final",
    )

    last_foreground_number = foreground.targets[-1].number
    resolution = ShowUtteranceResolution(
        "number",
        "show_sticky",
        admitted.routing_generation,
        last_foreground_number,
        str(last_foreground_number),
        False,
        "complete_integer",
    )
    assert controller.resolve_recognition(admitted, resolution).disposition == "number"
    for number in (10, final.targets[foreground_count].number):
        unmapped = controller.prepare_click(admitted, number, utterance_id="unmapped")
        assert unmapped.preflight.status == "number_unmapped"
        assert unmapped.plan is None
        controller.complete_click(unmapped, None, transition_id="unmapped")

    prepared = controller.prepare_click(
        admitted, last_foreground_number, utterance_id="old-revision"
    )
    assert prepared.preflight.status == "valid"
    assert prepared.preflight.target_revision == 1
    assert prepared.preflight.target == foreground.targets[-1]
    controller.complete_click(
        prepared,
        ExecutionResult("success", executed_ops=1, total_ops=1),
        transition_id="old-revision",
    )
    assert controller.current_admission().target_epoch == 2


def test_show_on_promotion_preserves_a_pending_target_extension() -> None:
    foreground, final = _progressive_captures(2, 4)
    operation = _ProgressiveOperation(foreground, final)
    enumerator = _ProgressiveEnumerator(operation)
    renderer = _Renderer()
    controller = ShowController(ShowConfig(), enumerator, renderer)
    notifications: list[str] = []
    controller.bind_continuation_notifier(notifications.append)
    activated = controller.request_transition(
        _request("progressive-one-shot", "off", "transient")
    )
    continuation_id = controller.diagnostics().continuation_id
    assert continuation_id is not None

    promoted = controller.request_transition(
        _request("progressive-promote", "transient", "sticky")
    )

    assert promoted.target_epoch == activated.target_epoch
    assert promoted.target_revision == activated.target_revision == 1
    assert promoted.target_events == ()
    assert enumerator._begin_count == 1
    assert not operation.cancelled
    assert controller.diagnostics().continuation_id == continuation_id
    assert renderer.addresses == [(1, 1)]

    operation.finish()
    assert notifications == [continuation_id]
    extended = controller.complete_capture_extension(continuation_id)

    assert [(event.action, event.target_revision) for event in extended.target_events] == [
        ("extended", 2)
    ]
    admission = controller.current_admission()
    assert (admission.mode, admission.target_epoch, admission.target_revision) == (
        "sticky",
        activated.target_epoch,
        2,
    )
    assert renderer.addresses == [(1, 1), (1, 2)]


def test_click_cancels_pending_extension_and_late_token_is_silent() -> None:
    foreground, final = _progressive_captures(1, 2)
    operation = _ProgressiveOperation(foreground, final)
    replacement = _ProgressiveOperation(final, final, final_ready=True)
    controller = ShowController(
        ShowConfig(),
        _ProgressiveEnumerator(operation, replacement),
        _Renderer(),
    )
    controller.request_transition(_request("cancel-late", "off", "sticky"))
    continuation_id = controller.diagnostics().continuation_id
    assert continuation_id is not None

    prepared = controller.prepare_click(
        controller.current_admission(),
        1,
        utterance_id="cancel-number",
    )
    assert operation.cancelled
    controller.complete_click(
        prepared,
        ExecutionResult("success", executed_ops=1, total_ops=1),
        transition_id="cancel-number",
    )

    assert controller.complete_capture_extension(continuation_id).target_events == ()
    assert controller.snapshot is not None
    assert (controller.snapshot.epoch, controller.snapshot.revision) == (2, 1)


def test_extension_prefix_and_renderer_failures_retain_foreground_snapshot() -> None:
    foreground, final = _progressive_captures(1, 2)
    mismatched = replace(
        final,
        targets=(replace(final.targets[0], rect=Rect(99, 99, 10, 10)), final.targets[1]),
    )
    operation = _ProgressiveOperation(foreground, mismatched)
    controller = ShowController(
        ShowConfig(),
        _ProgressiveEnumerator(operation),
        _Renderer(),
    )
    controller.request_transition(_request("prefix", "off", "sticky"))
    continuation_id = controller.diagnostics().continuation_id
    assert continuation_id is not None
    operation.finish()

    failed = controller.complete_capture_extension(continuation_id)

    assert failed.target_events[0].action == "extension_failed"
    assert failed.target_events[0].detail == "show_extension_target_prefix_mismatch"
    assert controller.snapshot is not None
    assert (controller.snapshot.revision, len(controller.snapshot.targets)) == (1, 1)

    foreground, final = _progressive_captures(1, 2)
    operation = _ProgressiveOperation(foreground, final)
    renderer = _Renderer(fail_address=(1, 2))
    controller = ShowController(
        ShowConfig(),
        _ProgressiveEnumerator(operation),
        renderer,
    )
    controller.request_transition(_request("paint", "off", "sticky"))
    continuation_id = controller.diagnostics().continuation_id
    assert continuation_id is not None
    operation.finish()

    failed = controller.complete_capture_extension(continuation_id)

    assert failed.target_events[0].action == "extension_failed"
    assert failed.target_events[0].target_revision == 1
    assert controller.snapshot is not None
    assert controller.snapshot.revision == 1


def test_final_already_ready_and_no_additional_targets_each_paint_once() -> None:
    foreground, final = _progressive_captures(1, 2)
    ready_operation = _ProgressiveOperation(foreground, final, final_ready=True)
    ready_renderer = _Renderer()
    ready_controller = ShowController(
        ShowConfig(),
        _ProgressiveEnumerator(ready_operation),
        ready_renderer,
    )

    ready_controller.request_transition(_request("ready", "off", "sticky"))

    assert ready_renderer.addresses == [(1, 1)]
    assert ready_controller.snapshot is not None
    assert (ready_controller.snapshot.capture_stage, len(ready_controller.snapshot.targets)) == (
        "final",
        2,
    )
    assert ready_controller.diagnostics().continuation_id is None

    foreground, _final = _progressive_captures(1, 1)
    no_additional = _ProgressiveOperation(foreground, replace(foreground, capture_stage="final"))
    no_additional_renderer = _Renderer()
    no_additional_controller = ShowController(
        ShowConfig(),
        _ProgressiveEnumerator(no_additional),
        no_additional_renderer,
    )
    no_additional_controller.request_transition(
        _request("no-additional", "off", "sticky")
    )
    continuation_id = no_additional_controller.diagnostics().continuation_id
    assert continuation_id is not None
    no_additional.finish()

    completed = no_additional_controller.complete_capture_extension(continuation_id)

    assert completed.target_events == ()
    assert no_additional_renderer.addresses == [(1, 1)]


def test_progressive_capture_failure_retains_revision_one_with_evidence() -> None:
    foreground, final = _progressive_captures(1, 2)
    operation = _ProgressiveOperation(
        foreground,
        final,
        final_error=RuntimeError("injected final failure"),
    )
    controller = ShowController(
        ShowConfig(),
        _ProgressiveEnumerator(operation),
        _Renderer(),
    )
    controller.request_transition(_request("capture-failure", "off", "sticky"))
    continuation_id = controller.diagnostics().continuation_id
    assert continuation_id is not None
    operation.finish()

    failed = controller.complete_capture_extension(continuation_id)

    event = failed.target_events[0]
    assert (event.action, event.target_revision, event.target_count) == (
        "extension_failed",
        1,
        1,
    )
    assert "show_extension_capture" in event.detail
    assert "injected final failure" in event.detail
    assert controller.snapshot is not None
    assert controller.snapshot.revision == 1


def test_foreground_cap_exhaustion_and_empty_foreground_skip_staging_work() -> None:
    foreground, final = _progressive_captures(1, 2)
    capped_operation = _ProgressiveOperation(foreground, final)
    capped_renderer = _Renderer()
    capped = ShowController(
        ShowConfig(max_targets=1),
        _ProgressiveEnumerator(capped_operation),
        capped_renderer,
    )

    capped.request_transition(_request("capped", "off", "sticky"))

    assert capped_operation.cancelled
    assert capped.diagnostics().continuation_id is None
    assert capped_renderer.addresses == [(1, 1)]

    empty_foreground = replace(_capture(0), capture_stage="foreground")
    _unused, background_final = _progressive_captures(0, 1)
    final_operation = _ProgressiveOperation(
        empty_foreground,
        background_final,
        final_ready=True,
    )
    final_renderer = _Renderer()
    fallback = ShowController(
        ShowConfig(),
        _ProgressiveEnumerator(final_operation),
        final_renderer,
    )

    fallback.request_transition(_request("empty-foreground", "off", "sticky"))

    assert fallback.snapshot is not None
    assert fallback.snapshot.capture_stage == "final"
    assert final_renderer.addresses == [(1, 1)]


class _ProgressiveOperation:
    def __init__(
        self,
        foreground: ShowTargetCapture,
        final: ShowTargetCapture,
        *,
        final_ready: bool = False,
        final_error: Exception | None = None,
    ) -> None:
        self.started_at_monotonic = 10.0
        self.deadline_monotonic = 20.0
        self.foreground = foreground
        self.final = final
        self.final_error = final_error
        self.cancelled = False
        self._done = final_ready
        self._ready = threading.Event()
        if final_ready:
            self._ready.set()
        self._callbacks: list[Callable[[], None]] = []

    @property
    def final_done(self) -> bool:
        return self._done

    def wait_foreground(self) -> ShowTargetCapture | None:
        return self.foreground

    def final_result(self) -> ShowTargetCapture:
        self._ready.wait(1.0)
        if self.cancelled:
            raise CancelledError()
        if not self._done:
            raise TimeoutError("test progressive capture did not finish")
        if self.final_error is not None:
            raise self.final_error
        return self.final

    def add_done_callback(self, callback: Callable[[], None]) -> None:
        if self._done and not self.cancelled:
            callback()
        else:
            self._callbacks.append(callback)

    def cancel(self) -> None:
        self.cancelled = True
        self._ready.set()
        self._callbacks.clear()

    def finish(self) -> None:
        if self.cancelled:
            return
        self._done = True
        self._ready.set()
        callbacks = tuple(self._callbacks)
        self._callbacks.clear()
        for callback in callbacks:
            callback()


@dataclass
class _ProgressiveEnumerator:
    operation: _ProgressiveOperation
    replacement: _ProgressiveOperation | None = None

    def __post_init__(self) -> None:
        self.available = True
        self._begin_count = 0

    def begin_enumeration(
        self,
        max_targets: int,
        deadline_monotonic: float,
        excluded_windows: Sequence[ExcludedWindow] = (),
    ) -> _ProgressiveOperation:
        del max_targets, deadline_monotonic, excluded_windows
        selected = (
            self.replacement
            if self._begin_count and self.replacement is not None
            else self.operation
        )
        self._begin_count += 1
        return selected

    def enumerate(
        self,
        max_targets: int,
        deadline_monotonic: float,
        excluded_windows: Sequence[ExcludedWindow] = (),
    ) -> ShowTargetCapture:
        del max_targets, deadline_monotonic, excluded_windows
        return self.operation.final_result()

    def validate(
        self,
        target: ShowTarget,
        excluded_windows: Sequence[ExcludedWindow] = (),
    ) -> ShowTargetValidation:
        del target, excluded_windows
        return "valid"


def _progressive_captures(
    foreground_count: int,
    final_count: int,
) -> tuple[ShowTargetCapture, ShowTargetCapture]:
    # Foreground membership follows capture order, independently of sparse labels.
    foreground = replace(_capture(foreground_count), capture_stage="foreground")
    final_targets = tuple(
        target
        if index < foreground_count
        else replace(target, window_rank=1)
        for index, target in enumerate(_capture(final_count).targets)
    )
    final = replace(
        _capture(final_count),
        targets=final_targets,
        capture_stage="final",
    )
    assert final.targets[:foreground_count] == foreground.targets
    return foreground, final


def _request(
    transition_id: str,
    current: str,
    requested: str,
) -> ShowTransitionRequest:
    return ShowTransitionRequest(
        transition_id,
        f"utterance:{transition_id}",
        current,  # type: ignore[arg-type]
        requested,  # type: ignore[arg-type]
    )


def _capture(count: int, *, window_id: str = "101:20:30") -> ShowTargetCapture:
    targets = tuple(
        _target(number, window_id=window_id) for number in show_target_numbers(count)
    )
    return ShowTargetCapture(
        targets=targets,
        foreground_window=WindowRef("windows", window_id),
        considered_window_count=1,
        captured_window_count=1,
        candidates_seen=count,
        omitted_occluded=2,
        capture_ms=4.5,
        captured_at_monotonic=10.0,
        environment_generation=7,
        input_observation_status="ready",
        input_counts=(("keyboard", 3),),
    )


def _target(number: int, *, window_id: str = "101:20:30") -> ShowTarget:
    return ShowTarget(
        number=number,
        window_ref=WindowRef("windows", window_id),
        element_ref=ElementRef("windows", f"element:{number}"),
        control_type_id=50000,
        control_type_name="button",
        rect=Rect(10, 20, 80, 30),
        visible_rect=Rect(10, 20, 80, 30),
        click_point=PhysicalPoint(50, 35),
        window_rank=0,
        uia_preorder_index=number,
    )


@dataclass
class _Enumerator:
    captures: tuple[ShowTargetCapture, ...]
    validation: ShowTargetValidation = "valid"

    def __post_init__(self) -> None:
        self.available = True
        self.exclusions: list[tuple[int | WindowRef, ...]] = []
        self.validation_calls = 0
        self._index = 0

    def enumerate(
        self,
        max_targets: int,
        deadline_monotonic: float,
        excluded_windows: Sequence[int | WindowRef] = (),
    ) -> ShowTargetCapture:
        del max_targets, deadline_monotonic
        self.exclusions.append(tuple(excluded_windows))
        selected = self.captures[self._index]
        self._index += 1
        return selected

    def validate(
        self,
        target: ShowTarget,
        excluded_windows: Sequence[ExcludedWindow] = (),
    ) -> ShowTargetValidation:
        del target, excluded_windows
        self.validation_calls += 1
        return self.validation


class _FailingEnumerator:
    available = True

    def enumerate(
        self,
        max_targets: int,
        deadline_monotonic: float,
        excluded_windows: Sequence[int | WindowRef] = (),
    ) -> ShowTargetCapture:
        del max_targets, deadline_monotonic, excluded_windows
        raise RuntimeError("injected capture failure")


class _Renderer:
    def __init__(
        self,
        *,
        fail_epoch: int | None = None,
        fail_address: tuple[int, int] | None = None,
        raise_hide_once: bool = False,
    ) -> None:
        self.fail_epoch = fail_epoch
        self.fail_address = fail_address
        self.raise_hide_once = raise_hide_once
        self.running = False
        self.rendered_epoch: int | None = None
        self.rendered_revision: int | None = None
        self.calls: list[str] = []
        self.addresses: list[tuple[int, int]] = []

    def start(self) -> ShowHintDiagnostics:
        self.calls.append("start")
        self.running = True
        return self.diagnostics()

    def show(self, snapshot: object) -> ShowHintAck:
        epoch = snapshot.epoch  # type: ignore[attr-defined]
        revision = snapshot.revision  # type: ignore[attr-defined]
        self.calls.append(f"show:{epoch}")
        self.addresses.append((epoch, revision))
        if epoch == self.fail_epoch or (epoch, revision) == self.fail_address:
            return ShowHintAck(
                "show",
                "failed",
                epoch=epoch,
                revision=revision,
                rendered_epoch=self.rendered_epoch,
                rendered_revision=self.rendered_revision,
                window_handle=917,
                completed_at_monotonic=11.0,
                detail="injected paint failure",
            )
        self.rendered_epoch = epoch
        self.rendered_revision = revision
        return ShowHintAck(
            "show",
            "shown",
            epoch=epoch,
            revision=revision,
            rendered_epoch=epoch,
            rendered_revision=revision,
            window_handle=917,
            completed_at_monotonic=11.0,
            paint_ms=3.25,
        )

    def hide(self) -> ShowHintAck:
        self.calls.append("hide")
        if self.raise_hide_once:
            self.raise_hide_once = False
            raise RuntimeError("injected hide failure")
        self.rendered_epoch = None
        self.rendered_revision = None
        return ShowHintAck(
            "hide",
            "hidden",
            window_handle=917,
            completed_at_monotonic=12.0,
        )

    def diagnostics(self) -> ShowHintDiagnostics:
        return ShowHintDiagnostics(
            True,
            running=self.running,
            visible=self.rendered_epoch is not None,
            window_handle=917,
            rendered_epoch=self.rendered_epoch,
            rendered_revision=self.rendered_revision,
            paint_ms=3.25,
        )

    def stop(self, deadline_monotonic: float) -> bool:
        del deadline_monotonic
        self.calls.append("stop")
        self.running = False
        return True


class _InputSource:
    def __init__(self, values: dict[str, int]) -> None:
        self.values = values
        self.running = True

    def generation(self) -> int:
        return sum(self.values.values())

    def counts(self) -> dict[str, int]:
        return dict(self.values)

    def is_running(self) -> bool:
        return self.running


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        (PointerAction(), ("left", 1, ())),
        (PointerAction(click_count=2), ("left", 2, ())),
        (PointerAction(button="right"), ("right", 1, ())),
        (PointerAction(button="middle"), ("middle", 1, ())),
        (PointerAction(button="right", click_count=2, modifiers=("ctrl", "shift")),
         ("right", 2, ("ctrl", "shift"))),
    ],
)
def test_a_spoken_pointer_verb_selects_the_button_at_the_displayed_point(
    action: PointerAction, expected: tuple[str, int, tuple[str, ...]],
) -> None:
    controller = ShowController(ShowConfig(), _Enumerator((_capture(1),)), _Renderer())
    controller.request_transition(_request("activate", "off", "sticky"))

    prepared = controller.prepare_click(
        controller.current_admission(), 1, utterance_id="verb", action=action,
    )

    assert prepared.action == action
    assert prepared.plan is not None
    op = prepared.plan.ops[0]
    assert isinstance(op, OpMouseClickAt)
    assert (op.x, op.y) == (50, 35)
    assert (op.button, op.click_count, op.modifiers) == expected


def test_a_spoken_move_positions_the_pointer_without_clicking() -> None:
    controller = ShowController(ShowConfig(), _Enumerator((_capture(1),)), _Renderer())
    controller.request_transition(_request("activate", "off", "sticky"))

    prepared = controller.prepare_click(
        controller.current_admission(), 1,
        utterance_id="verb", action=PointerAction(kind="move"),
    )

    assert prepared.plan is not None
    assert prepared.plan.ops == (OpMouseMoveAt(50, 35),)


def test_an_omitted_pointer_verb_still_means_a_plain_left_click() -> None:
    controller = ShowController(ShowConfig(), _Enumerator((_capture(1),)), _Renderer())
    controller.request_transition(_request("activate", "off", "sticky"))

    prepared = controller.prepare_click(controller.current_admission(), 1, utterance_id="bare")

    assert prepared.action == DEFAULT_POINTER_ACTION
    assert prepared.plan is not None
    assert prepared.plan.ops == (OpMouseClickAt(50, 35),)


def test_a_non_pointer_action_argument_is_refused() -> None:
    controller = ShowController(ShowConfig(), _Enumerator((_capture(1),)), _Renderer())
    controller.request_transition(_request("activate", "off", "sticky"))
    admission = controller.current_admission()

    with pytest.raises(TypeError):
        controller.prepare_click(admission, 1, utterance_id="bad", action="right")  # type: ignore[arg-type]
    # The refused attempt must not strand the controller's pending-click authority.
    assert controller.prepare_click(admission, 1, utterance_id="ok").preflight.status == "valid"
