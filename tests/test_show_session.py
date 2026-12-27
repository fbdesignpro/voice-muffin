# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue
import time
from dataclasses import replace

import pytest

from tests.test_explanation_m24 import _explanation_from_events
from tests.test_session import drain_events, make_config, speech_end
from tests.test_show_controller import (
    _capture,
    _Enumerator,
    _progressive_captures,
    _ProgressiveEnumerator,
    _ProgressiveOperation,
    _Renderer,
)
from tests.test_show_m106 import _IdleRecognizer, _IdleSource
from voice_muffin.commands.loader import load_pack_file
from voice_muffin.commands.model import OpMouseClick, OpMouseClickAt, OpMouseMoveAt
from voice_muffin.devtools.run_commands import _format_event
from voice_muffin.gui.logs import build_gui_log_record, curate_log_card
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.platform.show_targets import PhysicalPoint
from voice_muffin.recognition.model import (
    RecognitionCandidate,
    RecognitionTicket,
    RecognizerProfile,
    StreamingRecognitionOutcome,
    completed_recognition_ticket,
    failed_recognition_outcome,
    successful_recognition_outcome,
)
from voice_muffin.recognition.streaming import StreamingRecognitionManager
from voice_muffin.runtime.events import (
    CommandMatched,
    PlanExecuted,
    RuntimeEvent,
    ShowModeChanged,
    ShowRecognitionResolved,
    ShowTargetsChanged,
    UtteranceRecognized,
)
from voice_muffin.runtime.session import CommandSession
from voice_muffin.runtime.show_controller import ShowController


def test_voice_activation_publishes_target_and_mode_as_one_transaction() -> None:
    controller = ShowController(
        make_config().show,
        _Enumerator((_capture(2),)),
        _Renderer(),
    )
    specs = load_pack_file("config/commands/core.grid_show.yaml").specs
    session = CommandSession(
        make_config(),
        specs,
        DryRunBackend(),
        show_controller=controller,
    )
    event = speech_end("activate-sticky")

    outcome = session.process_speech_end(
        event,
        completed_recognition_ticket(event.utterance_id, "show on"),
    )

    events = drain_events(session)
    targets = _one(events, ShowTargetsChanged)
    mode = _one(events, ShowModeChanged)
    assert outcome.status == "success"
    assert events.index(targets) < events.index(mode)
    assert targets.transition_id == mode.transition_id
    assert targets.utterance_id == mode.utterance_id == event.utterance_id
    assert (targets.action, targets.target_count, targets.target_epoch) == (
        "shown",
        2,
        1,
    )
    assert (targets.target_revision, targets.capture_stage) == (1, "final")
    assert targets.ready_ms >= 0
    rendered_targets = _format_event(targets)
    assert "capture_ms=4.5 paint_ms=3.2" in rendered_targets
    assert "target_revision=1 capture_stage=final" in rendered_targets
    assert "ready_ms=" in rendered_targets
    assert (mode.mode, mode.mode_epoch, mode.target_epoch) == ("sticky", 1, 1)
    assert mode.target_revision == 1
    assert session.show_mode == "sticky"
    assert session.recognition_routing_mode == "show_sticky"


@pytest.mark.parametrize(
    "target_count,number,spoken",
    (
        (2, 1, "one"),
        (10, 11, "eleven"),
        (91, 111, "one hundred eleven"),
        (172, 211, "two hundred eleven"),
        (258, 316, "three one six"),
        (999, 1329, "one thousand three hundred twenty nine"),
        (999, 1329, "one three two nine"),
    ),
)
def test_session_refreshes_sticky_targets_after_each_successful_number(
    target_count: int,
    number: int,
    spoken: str,
) -> None:
    capture = _capture(target_count)
    capture = replace(
        capture,
        targets=tuple(
            replace(target, click_point=PhysicalPoint(60, 40))
            if target.number == number
            else target
            for target in capture.targets
        ),
    )
    enumerator = _Enumerator(
        (capture, capture, capture),
        validation="element_mismatch",
    )
    controller = ShowController(
        make_config().show,
        enumerator,
        _Renderer(),
        settle_wait=lambda cancel, timeout: cancel.is_set(),
    )
    specs = load_pack_file("config/commands/core.grid_show.yaml").specs
    session = CommandSession(
        make_config(),
        specs,
        DryRunBackend(),
        show_controller=controller,
    )
    activation = speech_end("activate-number")
    session.process_speech_end(
        activation,
        completed_recognition_ticket(activation.utterance_id, "show on"),
    )
    drain_events(session)
    admission = controller.current_admission()
    assert admission.target_count == target_count
    number_event = speech_end("number-one")

    outcome = session.process_speech_end(
        number_event,
        _modal_ticket(
            number_event.utterance_id,
            routing_generation=admission.routing_generation,
            general_text=None,
            constrained_text=spoken,
        ),
        show_admission=admission,
    )

    events = drain_events(session)
    resolved = _one(events, ShowRecognitionResolved)
    executed = _one(events, PlanExecuted)
    assert outcome.status == "success"
    assert (resolved.disposition, resolved.reason, resolved.number) == (
        "number_executed",
        "show_click_success",
        number,
    )
    assert (resolved.click_status, resolved.click_x, resolved.click_y) == (
        "success",
        60,
        40,
    )
    assert (resolved.mode_epoch, resolved.target_epoch) == (1, 1)
    assert resolved.target_revision == 1
    rendered = _format_event(resolved)
    assert "disposition=number_executed" in rendered
    assert "preflight=valid click_status=success click_x=60 click_y=40" in rendered
    assert executed.platform_ops_executed == executed.platform_ops_total == 1
    assert isinstance(session.backend.ops[-1], OpMouseClickAt)
    refreshes = [event for event in events if isinstance(event, ShowTargetsChanged)]
    assert [
        (event.action, event.reason, event.target_epoch) for event in refreshes
    ] == [
        ("hidden", "click", 1),
        ("refreshed", "click", 2),
    ]
    assert not any(isinstance(event, ShowModeChanged) for event in events)
    assert enumerator._index == 2
    refreshed_admission = controller.current_admission()
    assert refreshed_admission.target_epoch == 2
    assert refreshed_admission.mode_epoch == admission.mode_epoch
    assert refreshed_admission.routing_generation == admission.routing_generation
    assert session.show_mode == "sticky"

    second_admission = refreshed_admission
    second_event = speech_end("number-two")
    second_outcome = session.process_speech_end(
        second_event,
        _modal_ticket(
            second_event.utterance_id,
            routing_generation=second_admission.routing_generation,
            general_text=None,
            constrained_text="two",
        ),
        show_admission=second_admission,
    )
    second_events = drain_events(session)
    second_resolved = _one(second_events, ShowRecognitionResolved)
    assert second_outcome.status == "success"
    assert (second_resolved.disposition, second_resolved.number) == (
        "number_executed",
        2,
    )
    assert [
        (event.action, event.reason, event.target_epoch)
        for event in second_events
        if isinstance(event, ShowTargetsChanged)
    ] == [
        ("hidden", "click", 2),
        ("refreshed", "click", 3),
    ]
    assert not any(isinstance(event, ShowModeChanged) for event in second_events)
    assert enumerator._index == 3
    assert controller.current_admission().target_epoch == 3
    assert len(session.backend.plans) == 2
    assert enumerator.validation_calls == 0


@pytest.mark.parametrize("activation", ("show", "show on"))
@pytest.mark.parametrize(
    "target_count,constrained,number,result_text",
    (
        (2, "to", 2, "Valid cell"),
        (2, "too", 2, "Valid cell"),
        (258, "on twenty six", 126, "Valid cell"),
        (1, "to", 2, "Error: No such cell"),
        (3, "to", 2, "Valid cell"),
        (258, "tree won six", 316, "Valid cell"),
        (258, "three one six", 316, "Valid cell"),
        (257, "three one six", 316, "Error: No such cell"),
        (258, "three zero six", 306, "Error: No such cell"),
    ),
)
def test_show_log_records_captured_text_digits_and_actual_cell_result(
    activation: str,
    target_count: int,
    constrained: str,
    number: int,
    result_text: str,
) -> None:
    config = make_config()
    capture = _capture(target_count)
    controller = ShowController(
        config.show,
        _Enumerator((capture, capture)),
        _Renderer(),
        settle_wait=lambda cancel, timeout: cancel.is_set(),
    )
    session = CommandSession(
        config,
        load_pack_file("config/commands/core.grid_show.yaml").specs,
        DryRunBackend(),
        show_controller=controller,
        public_event_policy=config.debug.sensitive_policy,
    )
    try:
        activation_event = speech_end("show-log-activation")
        session.process_speech_end(
            activation_event,
            completed_recognition_ticket(activation_event.utterance_id, activation),
        )
        drain_events(session)
        admission = controller.current_admission()
        event = speech_end("show-log-number")
        session.process_speech_end(
            event,
            _modal_ticket(
                event.utterance_id,
                routing_generation=admission.routing_generation,
                routing_mode=admission.routing_mode,
                general_text=None,
                constrained_text=constrained,
            ),
            show_admission=admission,
        )
        events = drain_events(session)
        card = curate_log_card(build_gui_log_record(
            _explanation_from_events(*events), session_generation=1, ordinal=1,
        ))
        line = next(
            line for section in card.sections for line in section.lines
            if line.line_id == "recognition.show_number"
        )

        assert line.label == "Fast-Show Number"
        assert line.sentence == f'"{constrained}" → {number} → {result_text}'
        assert not any(
            line.line_id == "recognition.general"
            for section in card.sections
            for line in section.lines
        )
        resolved = _one(events, ShowRecognitionResolved)
        assert resolved.number == number
        assert resolved.constrained_text == constrained
        if result_text == "Valid cell":
            assert line.success_text == result_text
            assert line.error_text is None
            assert resolved.click_status == "success"
            assert len(session.backend.ops) == 1
        else:
            assert line.tone == "error"
            assert line.error_text == result_text
            assert line.success_text is None
            assert session.backend.ops == []
    finally:
        controller.stop(time.monotonic() + 2)


@pytest.mark.parametrize(
    ("activation_text", "expected_mode", "source_names"),
    (
        ("show", "transient", ("show_number",)),
        ("show on", "sticky", ("show_number",)),
    ),
)
@pytest.mark.parametrize("empty_status", ("no_speech", "no_text"))
def test_empty_show_utterance_leaves_the_overlay_armed(
    activation_text: str,
    expected_mode: str,
    source_names: tuple[str, ...],
    empty_status: str,
) -> None:
    config = make_config()
    controller = ShowController(
        config.show,
        _Enumerator((_capture(258),)),
        _Renderer(),
    )
    backend = DryRunBackend()
    session = CommandSession(
        config,
        load_pack_file("config/commands/core.grid_show.yaml").specs,
        backend,
        show_controller=controller,
        public_event_policy=config.debug.sensitive_policy,
    )
    try:
        activation = speech_end("empty-show-activation")
        session.process_speech_end(
            activation,
            completed_recognition_ticket(activation.utterance_id, activation_text),
        )
        drain_events(session)
        admission = controller.current_admission()
        event = speech_end("empty-show-number")
        profiles = tuple(RecognizerProfile(source=source) for source in source_names)
        empty = failed_recognition_outcome(
            event.utterance_id,
            profiles,
            empty_status,
        )
        ticket = RecognitionTicket(
            event.utterance_id,
            profiles,
            routing_mode=admission.routing_mode,
            routing_generation=admission.routing_generation,
        )
        ticket.complete(StreamingRecognitionOutcome(
            event.utterance_id, empty.sources, (),
        ))
        outcome = session.process_speech_end(
            event,
            ticket,
            show_admission=admission,
        )
        events = drain_events(session)

        assert outcome.status == "rejected"
        assert outcome.details == empty_status
        assert [
            (value.source, value.status)
            for value in events
            if isinstance(value, UtteranceRecognized)
        ] == [(source, empty_status) for source in source_names]
        assert not any(
            isinstance(value, ShowRecognitionResolved | ShowTargetsChanged | ShowModeChanged)
            for value in events
        )
        assert session.show_mode == expected_mode
        assert controller.current_admission() == admission
        assert backend.ops == []
    finally:
        controller.stop(time.monotonic() + 2)


def test_sticky_unknown_is_consumed_without_fallback_or_recapture() -> None:
    enumerator = _Enumerator((_capture(1), _capture(1)))
    controller = ShowController(
        make_config().show,
        enumerator,
        _Renderer(),
    )
    specs = load_pack_file("config/commands/core.grid_show.yaml").specs
    session = CommandSession(
        make_config(),
        specs,
        DryRunBackend(),
        show_controller=controller,
    )
    activation = speech_end("activate-fallthrough")
    session.process_speech_end(
        activation,
        completed_recognition_ticket(activation.utterance_id, "show on"),
    )
    drain_events(session)
    admission = controller.current_admission()
    ordinary = speech_end("ordinary-restricted-unknown")

    outcome = session.process_speech_end(
        ordinary,
        _modal_ticket(
            ordinary.utterance_id,
            routing_generation=admission.routing_generation,
            general_text="ordinary dictation",
            constrained_text="[unk]",
        ),
        show_admission=admission,
    )

    events = drain_events(session)
    resolved = _one(events, ShowRecognitionResolved)
    assert (outcome.status, outcome.text, outcome.details) == (
        "success",
        "[unk]",
        "unknown_consumed",
    )
    assert (resolved.disposition, resolved.general_veto) == (
        "dismiss_unknown",
        False,
    )
    assert not any(isinstance(event, CommandMatched | PlanExecuted) for event in events)
    assert not any(isinstance(event, ShowTargetsChanged) for event in events)
    assert enumerator._index == 1
    assert controller.current_admission().target_epoch == admission.target_epoch
    assert session.show_mode == "sticky"


def test_transient_number_clicks_once_then_hides_and_publishes_off() -> None:
    renderer = _Renderer()
    enumerator = _Enumerator((_capture(1),), validation="element_mismatch")
    controller = ShowController(
        make_config().show,
        enumerator,
        renderer,
    )
    specs = load_pack_file("config/commands/core.grid_show.yaml").specs
    backend = DryRunBackend()
    session = CommandSession(
        make_config(),
        specs,
        backend,
        show_controller=controller,
    )
    activation = speech_end("activate-transient")
    session.process_speech_end(
        activation,
        completed_recognition_ticket(activation.utterance_id, "show"),
    )
    drain_events(session)
    admission = controller.current_admission()
    number_event = speech_end("transient-one")

    outcome = session.process_speech_end(
        number_event,
        _modal_ticket(
            number_event.utterance_id,
            routing_generation=admission.routing_generation,
            routing_mode="show_transient",
            general_text=None,
            constrained_text="one",
        ),
        show_admission=admission,
    )

    events = drain_events(session)
    resolved = _one(events, ShowRecognitionResolved)
    hidden = _one(events, ShowTargetsChanged)
    mode = _one(events, ShowModeChanged)
    assert outcome.status == "success"
    assert outcome.text == "one"
    assert [event.source for event in events if isinstance(event, UtteranceRecognized)] == ["show_number"]
    assert (resolved.disposition, resolved.click_status) == (
        "number_executed",
        "success",
    )
    assert events.index(_one(events, PlanExecuted)) < events.index(hidden)
    assert (hidden.action, hidden.reason) == ("hidden", "click")
    assert (mode.mode, mode.reason) == ("off", "click")
    assert hidden.transition_id == mode.transition_id
    assert len(backend.plans) == 1
    assert enumerator.validation_calls == 0
    assert session.show_mode == "off"


def test_sticky_number_clicks_without_element_revalidation() -> None:
    enumerator = _Enumerator(
        (_capture(1), _capture(1)),
        validation="element_mismatch",
    )
    controller = ShowController(
        make_config().show,
        enumerator,
        _Renderer(),
    )
    backend = DryRunBackend()
    specs = load_pack_file("config/commands/core.grid_show.yaml").specs
    session = CommandSession(
        make_config(),
        specs,
        backend,
        show_controller=controller,
    )
    activation = speech_end("activate-direct")
    session.process_speech_end(
        activation,
        completed_recognition_ticket(activation.utterance_id, "show on"),
    )
    drain_events(session)
    admission = controller.current_admission()
    number_event = speech_end("direct-one")

    outcome = session.process_speech_end(
        number_event,
        _modal_ticket(
            number_event.utterance_id,
            routing_generation=admission.routing_generation,
            general_text="one",
            constrained_text="one",
        ),
        show_admission=admission,
    )

    events = drain_events(session)
    resolved = _one(events, ShowRecognitionResolved)
    assert outcome.status == "success"
    assert (resolved.disposition, resolved.preflight_status) == (
        "number_executed",
        "valid",
    )
    assert resolved.click_status == "success"
    assert len(backend.plans) == 1
    assert isinstance(_one(events, PlanExecuted), PlanExecuted)
    target_events = [event for event in events if isinstance(event, ShowTargetsChanged)]
    assert [
        (event.action, event.reason, event.target_epoch) for event in target_events
    ] == [
        ("hidden", "click", 1),
        ("refreshed", "click", 2),
    ]
    assert enumerator._index == 2
    assert enumerator.validation_calls == 0
    assert controller.current_admission().target_epoch == 2
    assert not any(isinstance(event, ShowModeChanged) for event in events)
    assert session.show_mode == "sticky"


def test_sticky_click_refresh_failure_exits_without_restoring_stale_badges() -> None:
    enumerator = _Enumerator((_capture(1), _capture(0)))
    controller = ShowController(
        make_config().show,
        enumerator,
        _Renderer(),
        settle_wait=lambda cancel, timeout: cancel.is_set(),
    )
    specs = load_pack_file("config/commands/core.grid_show.yaml").specs
    session = CommandSession(
        make_config(),
        specs,
        DryRunBackend(),
        show_controller=controller,
    )
    activation = speech_end("activate-failing-refresh")
    session.process_speech_end(
        activation,
        completed_recognition_ticket(activation.utterance_id, "show on"),
    )
    drain_events(session)
    admission = controller.current_admission()
    number_event = speech_end("click-before-failure")

    outcome = session.process_speech_end(
        number_event,
        _modal_ticket(
            number_event.utterance_id,
            routing_generation=admission.routing_generation,
            general_text="one",
            constrained_text="one",
        ),
        show_admission=admission,
    )

    events = drain_events(session)
    resolved = _one(events, ShowRecognitionResolved)
    hidden = _one(events, ShowTargetsChanged)
    changed = _one(events, ShowModeChanged)
    assert outcome.status == "success"
    assert resolved.click_status == "success"
    assert (hidden.action, hidden.reason, hidden.target_epoch) == (
        "hidden",
        "click",
        admission.target_epoch,
    )
    assert (changed.mode, changed.reason) == ("off", "refresh_failed")
    assert enumerator._index == 2
    assert controller.snapshot is None
    assert controller.current_admission().routing_mode == "normal"
    assert session.show_mode == "off"


def test_worker_serialized_stop_hides_active_hints_before_renderer_teardown() -> None:
    source = _IdleSource()
    manager = StreamingRecognitionManager(
        _IdleRecognizer(),
        RecognizerProfile(source="general"),
    )
    renderer = _Renderer()
    controller = ShowController(
        make_config().show,
        _Enumerator((_capture(1),)),
        renderer,
    )
    session = CommandSession(
        make_config(),
        (),
        DryRunBackend(),
        audio_source=source,
        recognition_manager=manager,
        show_controller=controller,
    )
    session.start()
    transition_id = session.request_show_transition("sticky", reason="command")
    assert transition_id is not None
    before_stop = _collect_until_mode(session, "sticky")

    session.stop()

    events = [*before_stop, *drain_events(session)]
    hidden = next(
        event
        for event in events
        if isinstance(event, ShowTargetsChanged)
        and event.action == "hidden"
        and event.reason == "session_stop"
    )
    stopped = next(
        event
        for event in events
        if isinstance(event, ShowModeChanged)
        and event.mode == "off"
        and event.reason == "session_stop"
    )
    assert hidden.utterance_id is stopped.utterance_id is None
    assert hidden.transition_id == stopped.transition_id
    assert session.show_mode == "off"
    assert renderer.calls[-2:] == ["hide", "stop"]
    assert session.explanation_collector.diagnostics().projection_errors == 0


def test_worker_publishes_progressive_extension_after_foreground_activation() -> None:
    foreground, final = _progressive_captures(1, 3)
    operation = _ProgressiveOperation(foreground, final)
    renderer = _Renderer()
    controller = ShowController(
        make_config().show,
        _ProgressiveEnumerator(operation),
        renderer,
    )
    source = _IdleSource()
    manager = StreamingRecognitionManager(
        _IdleRecognizer(),
        RecognizerProfile(source="general"),
    )
    session = CommandSession(
        make_config(),
        (),
        DryRunBackend(),
        audio_source=source,
        recognition_manager=manager,
        show_controller=controller,
    )
    session.start()
    try:
        transition_id = session.request_show_transition("sticky", reason="command")
        assert transition_id is not None
        activation_events = _collect_until_mode(session, "sticky")
        shown = next(
            event
            for event in activation_events
            if isinstance(event, ShowTargetsChanged) and event.action == "shown"
        )
        admission = controller.current_admission()
        assert (admission.target_count, admission.target_revision) == (1, 1)
        assert (shown.capture_stage, shown.target_revision) == ("foreground", 1)

        operation.finish()
        extension_events = _collect_until_show_action(session, "extended")
        extended = next(
            event
            for event in extension_events
            if isinstance(event, ShowTargetsChanged) and event.action == "extended"
        )

        assert extended.transition_id == shown.transition_id == transition_id
        assert extended.utterance_id is shown.utterance_id is None
        assert (extended.target_epoch, extended.target_revision) == (
            shown.target_epoch,
            2,
        )
        assert extended.target_count == 3
        assert renderer.addresses == [(1, 1), (1, 2)]
        rendered = _format_event(extended)
        assert "action=extended" in rendered
        assert "target_revision=2 capture_stage=final" in rendered
        assert "ready_ms=" in rendered
    finally:
        session.stop()


def _modal_ticket(
    utterance_id: str,
    *,
    routing_generation: int,
    routing_mode: str = "show_sticky",
    general_text: str | None,
    constrained_text: str,
    transient_general_safety_veto: bool = False,
) -> RecognitionTicket:
    profiles = (
        *((RecognizerProfile(source="general"),) if general_text is not None else ()),
        RecognizerProfile(source="show_number"),
    )
    ticket = RecognitionTicket(
        utterance_id,
        profiles,
        routing_mode=routing_mode,  # type: ignore[arg-type]
        routing_generation=routing_generation,
        transient_general_safety_veto=transient_general_safety_veto,
    )
    candidates: list[RecognitionCandidate] = []
    sources = []
    for profile, text in zip(
        profiles,
        ((general_text, constrained_text) if general_text is not None else (constrained_text,)),
        strict=True,
    ):
        outcome = successful_recognition_outcome(utterance_id, profile, text)
        sources.extend(outcome.sources)
        candidates.extend(outcome.candidates)
    ticket.complete(
        StreamingRecognitionOutcome(
            utterance_id,
            tuple(sources),
            tuple(candidates),
        )
    )
    return ticket


def _collect_until_mode(
    session: CommandSession,
    mode: str,
    *,
    timeout: float = 2.0,
) -> list[RuntimeEvent]:
    events: list[RuntimeEvent] = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            event = session.events.get(timeout=0.05)
        except queue.Empty:
            continue
        events.append(event)
        if isinstance(event, ShowModeChanged) and event.mode == mode:
            return events
    raise AssertionError(f"timed out waiting for Show mode {mode}")


def _collect_until_show_action(
    session: CommandSession,
    action: str,
    *,
    timeout: float = 2.0,
) -> list[RuntimeEvent]:
    events: list[RuntimeEvent] = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            event = session.events.get(timeout=0.05)
        except queue.Empty:
            continue
        events.append(event)
        if isinstance(event, ShowTargetsChanged) and event.action == action:
            return events
    raise AssertionError(f"timed out waiting for Show target action {action}")


def _one(events: list[RuntimeEvent], event_type: type[object]) -> object:
    selected = [event for event in events if isinstance(event, event_type)]
    assert len(selected) == 1
    return selected[0]


@pytest.mark.parametrize(
    ("phrase", "expected_op", "expected_action", "expected_modifiers"),
    [
        ("one", OpMouseClickAt(50, 35), "left:1", ()),
        ("left click one", OpMouseClickAt(50, 35), "left:1", ()),
        ("double one", OpMouseClickAt(50, 35, "left", 2), "left:2", ()),
        ("double click one", OpMouseClickAt(50, 35, "left", 2), "left:2", ()),
        ("right one", OpMouseClickAt(50, 35, "right"), "right:1", ()),
        ("right click one", OpMouseClickAt(50, 35, "right"), "right:1", ()),
        ("write one", OpMouseClickAt(50, 35, "right"), "right:1", ()),
        ("middle click one", OpMouseClickAt(50, 35, "middle"), "middle:1", ()),
        ("move one", OpMouseMoveAt(50, 35), "move", ()),
        (
            "control click one",
            OpMouseClickAt(50, 35, "left", 1, ("ctrl",)),
            "left:1",
            ("ctrl",),
        ),
    ],
)
def test_a_spoken_pointer_verb_reaches_the_backend_and_the_show_log(
    phrase: str,
    expected_op: object,
    expected_action: str,
    expected_modifiers: tuple[str, ...],
) -> None:
    controller = ShowController(
        make_config().show,
        _Enumerator((_capture(1),), validation="element_mismatch"),
        _Renderer(),
    )
    backend = DryRunBackend()
    session = CommandSession(
        make_config(),
        load_pack_file("config/commands/core.grid_show.yaml").specs,
        backend,
        show_controller=controller,
    )
    activation = speech_end("activate-transient")
    session.process_speech_end(
        activation,
        completed_recognition_ticket(activation.utterance_id, "show"),
    )
    drain_events(session)
    admission = controller.current_admission()
    number_event = speech_end("verb-one")

    outcome = session.process_speech_end(
        number_event,
        _modal_ticket(
            number_event.utterance_id,
            routing_generation=admission.routing_generation,
            routing_mode="show_transient",
            general_text=None,
            constrained_text=phrase,
        ),
        show_admission=admission,
    )

    events = drain_events(session)
    resolved = _one(events, ShowRecognitionResolved)
    assert outcome.status == "success"
    assert (resolved.disposition, resolved.click_status) == ("number_executed", "success")
    assert (resolved.number, resolved.action, resolved.modifiers) == (
        1, expected_action, expected_modifiers,
    )
    assert len(backend.plans) == 1
    assert backend.plans[0].ops == (expected_op,)
    line = _format_event(resolved)
    assert f"action={expected_action}" in line
    assert f"modifiers={','.join(expected_modifiers) or '-'}" in line


@pytest.mark.parametrize(
    "activation,routing_mode,expected_mode",
    (
        ("show", "show_transient", "off"),
        ("show on", "show_sticky", "sticky"),
    ),
)
def test_standalone_show_click_uses_current_pointer_and_target_click_lifetime(
    activation: str,
    routing_mode: str,
    expected_mode: str,
) -> None:
    controller = ShowController(
        make_config().show,
        _Enumerator((_capture(1), _capture(1))),
        _Renderer(),
    )
    backend = DryRunBackend()
    session = CommandSession(
        make_config(),
        load_pack_file("config/commands/core.grid_show.yaml").specs,
        backend,
        show_controller=controller,
    )
    activation_event = speech_end("activate-current-pointer")
    session.process_speech_end(
        activation_event,
        completed_recognition_ticket(activation_event.utterance_id, activation),
    )
    drain_events(session)
    admission = controller.current_admission()
    click_event = speech_end("show-current-pointer")

    outcome = session.process_speech_end(
        click_event,
        _modal_ticket(
            click_event.utterance_id,
            routing_generation=admission.routing_generation,
            routing_mode=routing_mode,
            general_text=None,
            constrained_text="right click",
        ),
        show_admission=admission,
    )

    events = drain_events(session)
    resolved = _one(events, ShowRecognitionResolved)
    assert outcome.status == "success"
    assert backend.ops == [OpMouseClick("right")]
    assert (
        resolved.disposition,
        resolved.number,
        resolved.action,
        resolved.click_status,
        resolved.click_x,
        resolved.click_y,
    ) == ("pointer_executed", None, "right:1", "success", None, None)
    assert session.show_mode == expected_mode
    target_events = [event for event in events if isinstance(event, ShowTargetsChanged)]
    if expected_mode == "sticky":
        assert [(event.action, event.reason) for event in target_events] == [
            ("hidden", "click"),
            ("refreshed", "click"),
        ]
    else:
        assert [(event.action, event.reason) for event in target_events] == [
            ("hidden", "click"),
        ]
