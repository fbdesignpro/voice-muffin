# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M131 offer binding and modal authorization behavior."""

from __future__ import annotations

import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.test_command_session_m23a import SelectingLiveBackend, _place_caret_after_record
from tests.test_command_session_m23b import _run
from tests.test_mixed_programs import config
from tests.test_phase5_integration import _select_by_hand
from tests.test_show_controller import _Enumerator, _Renderer
from voice_muffin.commands.loader import load_command_packs
from voice_muffin.commands.model import ActionPlan
from voice_muffin.commands.plan_validation import INVALID_SEMANTIC_PLAN, validate_action_plan
from voice_muffin.context.generation import (
    EnvironmentGenerationCounter,
    NativePointerEvent,
    NativePointerSnapshot,
)
from voice_muffin.context.model import Rect, WindowRef
from voice_muffin.context.state_store import StateStore
from voice_muffin.core.events import SpeechStart
from voice_muffin.lexicon.correction_candidates import CorrectionCandidate, CorrectionCandidates
from voice_muffin.lexicon.scoring import LexiconScoringContext
from voice_muffin.lexicon.store import LexiconStore
from voice_muffin.platform.caret_geometry import (
    CaretAnchor,
    CaretAnchorDiagnostics,
    CaretAnchorObservation,
)
from voice_muffin.platform.correction_chooser import (
    CorrectionChooserAck,
    CorrectionChooserChoice,
    CorrectionChooserDiagnostics,
    CorrectionChooserInputObservation,
)
from voice_muffin.recognition.correction_numbers import (
    build_correction_number_grammar,
    resolve_correction_number,
)
from voice_muffin.runtime.correction_controller import (
    CorrectionController,
    CorrectionOffer,
    CorrectionOfferTarget,
    bind_correction_choices,
)
from voice_muffin.runtime.dictation_context import DictationContextChain, DictationInputCounts
from voice_muffin.runtime.events import (
    CorrectionOffered,
    CorrectionResolved,
    PreviousDictationCommandResolved,
)
from voice_muffin.runtime.last_dictation import VerifiedTarget
from voice_muffin.runtime.live_mixed_text import LiveMixedTextConsumer
from voice_muffin.runtime.session import CommandSession
from voice_muffin.runtime.show_controller import ShowController


def _offer(tmp_path, *, visible: str = "Write") -> CorrectionOffer:
    candidate = _offer_candidate()
    target = CorrectionOfferTarget(
        "run:1", "run", 1, 1, "opening", "text.correct_that",
        "selection", WindowRef("test", "window"), None, visible, 0, len(visible),
        None, LexiconStore(data_dir=tmp_path).snapshot(), "config",
        LexiconScoringContext(), None, (), 1, 0, 0,
    )
    return CorrectionOffer(
        target, CorrectionCandidates((candidate,), (), "ok", 0),
        ("1",), 1.0, 812, Rect(100, 100, 200, 100),
    )


def test_binding_requires_frozen_text_span_and_candidate(tmp_path) -> None:
    offer = _offer(tmp_path)
    verified = VerifiedTarget("selection", "Write", 0, 5)
    bound, mismatch = bind_correction_choices(verified, offer.target, offer.result.candidates[:1])
    assert mismatch is None
    assert bound is not None and bound.text == "Right"

    changed, mismatch = bind_correction_choices(
        VerifiedTarget("selection", "write", 0, 5),
        offer.target, offer.result.candidates[:1],
    )
    assert changed is None and mismatch == "visible_text"
    changed, mismatch = bind_correction_choices(
        verified, offer.target,
        (replace(offer.result.candidates[0], expected_visible="Other"),),
    )
    assert changed is None and mismatch == "candidate_text"


def test_controller_one_shot_and_stale_click(tmp_path) -> None:
    offer = _offer(tmp_path)
    controller = CorrectionController("run")
    controller.begin(offer.target)
    controller.presenting()
    controller.shown(offer, 11.0)
    click = CorrectionChooserChoice(1, 0, "1", 812, (120, 120), 123)
    assert controller.consume_click(replace(click, epoch=2)) is None
    choice = controller.consume_click(click)
    assert choice is not None and choice.candidates[0].resulting_text == "Right"
    assert controller.consume_click(click) is None
    assert controller.retire() is offer
    assert controller.active_offer() is None
    assert controller.admission() is None


def test_modal_number_requires_complete_current_phrase() -> None:
    args = {"labels": ("1", "2", "11"), "microphone_controls": frozenset({"microphone off"})}
    assert resolve_correction_number("choose eleven", **args).choice_index == 2
    assert resolve_correction_number("cancel", **args).disposition == "cancel"
    # The global "escape" command must also dismiss, not fall through as unknown.
    assert resolve_correction_number("escape", **args).disposition == "cancel"
    assert resolve_correction_number("escape one", **args).disposition != "cancel"
    assert {"cancel", "escape"} <= set(build_correction_number_grammar((), maximum=3))
    assert resolve_correction_number("microphone off", **args).disposition == "mic_control"
    for text in ("double click one", "choose one now", "[unk] one", "zero"):
        assert resolve_correction_number(text, **args).disposition != "choice"
    assert resolve_correction_number("one", contains_unknown=True, **args).disposition == "unknown"
    assert resolve_correction_number("one", route_current=False, **args).disposition == "stale"


def test_correction_event_constructors_reject_unbound_choices() -> None:
    with pytest.raises(ValueError, match="label"):
        CorrectionOffered(
            "offer", "owner", "selection", "Write", "Write", 1, 1,
            (), (_offer_candidate(),), (), "ok", "", "uia", (), 0, 0.0, 0.0, 0.0,
        )
    with pytest.raises(ValueError, match="bound execution"):
        CorrectionResolved("offer", "owner", "chosen", "click")
    with pytest.raises(ValueError, match="dismissed"):
        CorrectionResolved("offer", "owner", "cancelled", execution_id="fake")


def test_only_internal_correction_plan_can_carry_replacement() -> None:
    plan = ActionPlan("plan", (), "utterance", "medium", last_dictation_verb="correction")
    assert validate_action_plan(plan) == INVALID_SEMANTIC_PLAN
    assert validate_action_plan(replace(plan, correction_replacement="right")) is None
    assert validate_action_plan(replace(
        plan, last_dictation_verb="correct", correction_replacement="right",
    )) == INVALID_SEMANTIC_PLAN


def _offer_candidate() -> CorrectionCandidate:
    return CorrectionCandidate(
        "homophone", (0, 5), "Write", "Right", "Right", (0, 5),
        "case_pattern", 0.5, None, "homophone:right",
    )


class _PointerSource:
    def __init__(self) -> None:
        self.events: list[NativePointerEvent] = []
        self.mouse_buttons = 0
        self.wheels = 0
        self.keyboard = 0

    def generation(self) -> int:
        return 0

    def counts(self) -> dict[str, int]:
        return {"foreground": 0, "keyboard": self.keyboard,
                "mouse_button": self.mouse_buttons, "mouse_wheel": self.wheels}

    def is_running(self) -> bool:
        return True

    def pointer_snapshot(self) -> NativePointerSnapshot:
        return NativePointerSnapshot(1, len(self.events), 0, self.counts(), tuple(self.events))

    def emit(self, kind: int, timestamp: int, x: int = 120, y: int = 120) -> None:
        self.events.append(NativePointerEvent(len(self.events) + 1, kind, 1, timestamp, x, y))
        if kind == 1:
            self.mouse_buttons += 1
        if kind == 3:
            self.wheels += 1


class _Anchor:
    def __init__(self, window) -> None:
        self.window = window

    def diagnostics(self) -> CaretAnchorDiagnostics:
        return CaretAnchorDiagnostics(True)

    def observe(self, _window) -> CaretAnchorObservation:
        return CaretAnchorObservation(
            "available", CaretAnchor(Rect(100, 100, 1, 15), "gui_thread"),
            self.window, None, (), time.monotonic(), 1.0,
        )

    def stop(self, _deadline: float) -> bool:
        return True


class _Chooser:
    def __init__(self) -> None:
        self.snapshot = None
        self.hidden = 0
        self.notices: list[tuple[CaretAnchor, str, float]] = []
        self.choices: list[CorrectionChooserChoice] = []
        self.observations: list[CorrectionChooserInputObservation] = []
        self.updates: list[tuple[int, ...]] = []
        self.update_status = "shown"

    def diagnostics(self) -> CorrectionChooserDiagnostics:
        return CorrectionChooserDiagnostics(
            True, running=True, visible=self.snapshot is not None,
            window_handle=812, current_epoch=None if self.snapshot is None else self.snapshot.epoch,
        )

    def show(self, snapshot) -> CorrectionChooserAck:
        self.snapshot = snapshot
        return CorrectionChooserAck(
            "show", "shown", requested_epoch=snapshot.epoch,
            rendered_epoch=snapshot.epoch, window_handle=812,
            completed_at_monotonic=time.monotonic(), elapsed_ms=1.0,
            popup_rect=Rect(80, 80, 400, 200),
        )

    def hide(self) -> CorrectionChooserAck:
        self.hidden += 1
        return CorrectionChooserAck("hide", "hidden")

    def update(self, picks) -> CorrectionChooserAck:
        # The column view's in-place pick redraw (M132D).
        self.updates.append(picks.picks)
        current = self.snapshot is not None and picks.epoch == self.snapshot.epoch
        return CorrectionChooserAck(
            "update", self.update_status if current else "stale",
            requested_epoch=picks.epoch, window_handle=812,
        )

    def show_notice(self, anchor, text, duration_s) -> CorrectionChooserAck:
        self.notices.append((anchor, text, duration_s))
        return CorrectionChooserAck(
            "notice", "shown", window_handle=812,
            popup_rect=Rect(100, 121, 260, 27), placement="below",
        )

    def drain_choices(self) -> tuple[CorrectionChooserChoice, ...]:
        values = tuple(self.choices)
        self.choices.clear()
        return values

    def drain_input_observations(self) -> tuple[CorrectionChooserInputObservation, ...]:
        values = tuple(self.observations)
        self.observations.clear()
        return values

    def stop(self, _deadline: float) -> bool:
        return True


def _live_selection_session(
    tmp_path, *, selected: str | None = "write", show_controller=None,
    app_config=None,
):
    backend = SelectingLiveBackend()
    if selected is not None:
        _select_by_hand(backend, selected)
    app_config = config() if app_config is None else app_config
    loaded = load_command_packs("config/commands")
    assert not loaded.has_errors
    generation = EnvironmentGenerationCounter()
    pointer = _PointerSource()
    generation.attach(pointer)
    chooser = _Chooser()
    session = CommandSession(
        app_config, loaded.specs, backend,
        mixed_text_consumer=LiveMixedTextConsumer(app_config, backend.info()),
        state_store=StateStore(), generation=generation,
        lexicon_store=LexiconStore(data_dir=tmp_path),
        caret_anchor_provider=_Anchor(backend.platform_context.windows.active_window),
        correction_chooser_renderer=chooser,
        **({} if show_controller is None else {"show_controller": show_controller}),
    )

    return session, backend, chooser, pointer


class _RoutingSpy:
    """Record the route stamped at SpeechStart without running recognition."""

    def __init__(self) -> None:
        self.routes: list[tuple[str, int]] = []

    def begin_utterance(self, event, *, routing_mode, routing_generation):
        self.routes.append((routing_mode, routing_generation))
        return SimpleNamespace(regular_fallback_allowed=False)


def test_live_show_controller_cannot_hide_open_offer_from_speech_start(tmp_path) -> None:
    # Live sessions own routing through ShowController; missing this dictated "three".
    show = ShowController(config().show, _Enumerator(()), _Renderer())
    session, _backend, _chooser, _pointer = _live_selection_session(
        tmp_path, show_controller=show,
    )
    outcome, _events = _run(session, "opening", "correct that")
    assert outcome.status == "success"
    offer = session._correction_controller.active_offer()
    assert offer is not None
    spy = _RoutingSpy()
    session._recognition_manager = spy
    session._audio_source = iter((SpeechStart("choice", time.monotonic(), 0),))

    session._run_producer()

    assert not session._worker_errors
    assert spy.routes == [("correct_transient", offer.target.routing_generation)]


def test_selection_offer_then_verified_choice_uses_normal_mutation_path(tmp_path) -> None:
    session, backend, chooser, _pointer = _live_selection_session(tmp_path)
    outcome, events = _run(session, "opening", "correct that")
    assert outcome.status == "success", (
        outcome.details, session._worker_errors,
        [(type(event).__name__, getattr(event, "reason_code", None),
          getattr(event, "details", None)) for event in events],
    )
    assert len([event for event in events if isinstance(event, CorrectionOffered)]) == 1
    assert backend.selection_mutations == []
    offer = session._correction_controller.active_offer()
    assert offer is not None and chooser.snapshot is not None
    index = next(i for i, candidate in enumerate(offer.result.candidates)
                 if candidate.resulting_text == "right")
    choice = session._correction_controller.consume(
        index, origin="voice", generation=offer.target.routing_generation,
        choice_utterance_id="choice",
    )
    assert choice is not None
    execution = session._execute_correction_choice(
        choice, execution_id="choice", recognized_text="choose one",
    )
    assert execution.result.status == "success"
    assert backend.selection_mutations[-1] == ("replace", "right")
    resolved = [event for event in session.events.queue if isinstance(event, CorrectionResolved)]
    assert len(resolved) == 1 and resolved[0].resolution == "chosen"
    assert any(isinstance(event, PreviousDictationCommandResolved)
               and event.resolved for event in execution.events)


def test_correlated_click_executes_once_with_synthetic_identity(tmp_path) -> None:
    session, backend, chooser, pointer = _live_selection_session(tmp_path)
    outcome, _events = _run(session, "opening", "correct that")
    assert outcome.status == "success"
    offer = session._correction_controller.active_offer()
    assert offer is not None
    prior_utterance = session._state_store.snapshot().voice_muffin.prior_utterance
    prior_command = session._state_store.snapshot().voice_muffin.prior_command
    index = next(i for i, candidate in enumerate(offer.result.candidates)
                 if candidate.resulting_text == "right")
    label = offer.labels[index]
    epoch = offer.target.renderer_epoch

    pointer.emit(1, 100)
    chooser.observations.append(CorrectionChooserInputObservation(
        "down", epoch, 812, (120, 120), 100,
    ))
    session._poll_correction()
    assert backend.selection_mutations == []
    assert session._correction_controller.active_offer() is offer

    pointer.emit(2, 200)
    chooser.observations.append(CorrectionChooserInputObservation(
        "accepted_up", epoch, 812, (120, 120), 200,
    ))
    chooser.choices.append(CorrectionChooserChoice(epoch, index, label, 812, (120, 120), 200))
    session._poll_correction()
    assert backend.selection_mutations == [("replace", "right")]
    after = session._state_store.snapshot().voice_muffin
    assert after.prior_utterance is prior_utterance
    assert after.prior_command is prior_command
    emitted = tuple(session.events.queue)
    resolution = [event for event in emitted if isinstance(event, CorrectionResolved)]
    assert len(resolution) == 1 and resolution[0].resolution == "chosen"
    assert resolution[0].input == "click"
    assert resolution[0].choice_utterance_id is None
    assert resolution[0].execution_id is not None
    assert resolution[0].execution_id.startswith("correction-click:")
    assert any(isinstance(event, PreviousDictationCommandResolved)
               and event.utterance_id == resolution[0].execution_id
               and event.resolved for event in emitted)
    session._poll_correction()
    assert backend.selection_mutations == [("replace", "right")]


def test_click_waits_for_renderer_ack_after_native_counts_arrive(tmp_path) -> None:
    session, backend, chooser, pointer = _live_selection_session(tmp_path)
    outcome, _events = _run(session, "opening", "correct that")
    assert outcome.status == "success"
    offer = session._correction_controller.active_offer()
    assert offer is not None
    index = next(i for i, candidate in enumerate(offer.result.candidates)
                 if candidate.resulting_text == "right")
    epoch = offer.target.renderer_epoch
    pointer.emit(1, 300)
    pointer.emit(2, 301)
    session._poll_correction()
    assert session._correction_controller.active_offer() is offer
    assert backend.selection_mutations == []
    chooser.observations.extend((
        CorrectionChooserInputObservation("down", epoch, 812, (120, 120), 300),
        CorrectionChooserInputObservation("accepted_up", epoch, 812, (120, 120), 301),
    ))
    chooser.choices.append(CorrectionChooserChoice(
        epoch, index, offer.labels[index], 812, (120, 120), 301,
    ))
    session._poll_correction()
    assert backend.selection_mutations == [("replace", "right")]


def test_click_choice_ends_dictation_continuity_like_a_voice_choice(tmp_path) -> None:
    # A voice choice ends continuity in its utterance commit. A click has no
    # commit, so it must end continuity itself or the chain keeps pre-edit text.
    session, backend, chooser, pointer = _live_selection_session(tmp_path)
    outcome, _events = _run(session, "opening", "correct that")
    assert outcome.status == "success"
    offer = session._correction_controller.active_offer()
    assert offer is not None
    session._dictation_context_chain = DictationContextChain.seed(
        rendered_text="I write", window_ref=offer.target.window_ref, element_ref=None,
        input_counts=DictationInputCounts(0, 0, 0), source_utterance_id="dictation",
    )
    index = next(i for i, candidate in enumerate(offer.result.candidates)
                 if candidate.resulting_text == "right")
    epoch = offer.target.renderer_epoch
    pointer.emit(1, 500)
    pointer.emit(2, 501)
    chooser.observations.extend((
        CorrectionChooserInputObservation("down", epoch, 812, (120, 120), 500),
        CorrectionChooserInputObservation("accepted_up", epoch, 812, (120, 120), 501),
    ))
    chooser.choices.append(CorrectionChooserChoice(
        epoch, index, offer.labels[index], 812, (120, 120), 501,
    ))
    session._poll_correction()

    assert backend.selection_mutations == [("replace", "right")]
    assert session._dictation_context_chain is None
    assert session._dictation_context_unavailable_reason == "preceding_voice_muffin_effect"


def test_renderer_ack_can_precede_global_pointer_snapshot(tmp_path) -> None:
    session, backend, chooser, pointer = _live_selection_session(tmp_path)
    outcome, _events = _run(session, "opening", "correct that")
    assert outcome.status == "success"
    offer = session._correction_controller.active_offer()
    assert offer is not None
    index = next(i for i, candidate in enumerate(offer.result.candidates)
                 if candidate.resulting_text == "right")
    epoch = offer.target.renderer_epoch
    chooser.observations.extend((
        CorrectionChooserInputObservation("down", epoch, 812, (120, 120), 400),
        CorrectionChooserInputObservation("accepted_up", epoch, 812, (120, 120), 401),
    ))
    chooser.choices.append(CorrectionChooserChoice(
        epoch, index, offer.labels[index], 812, (120, 120), 401,
    ))
    session._poll_correction()
    assert session._correction_controller.active_offer() is offer
    pointer.emit(1, 400)
    pointer.emit(2, 401)
    session._poll_correction()
    assert backend.selection_mutations == [("replace", "right")]


def test_external_keyboard_change_invalidates_without_edit(tmp_path) -> None:
    session, backend, _chooser, pointer = _live_selection_session(tmp_path)
    outcome, _events = _run(session, "opening", "correct that")
    assert outcome.status == "success"
    pointer.keyboard += 1
    session._poll_correction()
    assert session._correction_controller.active_offer() is None
    assert backend.selection_mutations == []
    resolutions = [event for event in session.events.queue
                   if isinstance(event, CorrectionResolved)]
    assert len(resolutions) == 1
    assert resolutions[0].resolution == "invalidated"
    assert resolutions[0].reason == "keyboard_changed"


def test_record_offer_acquires_and_replaces_exact_record(tmp_path) -> None:
    session, backend, _chooser, _pointer = _live_selection_session(tmp_path, selected=None)
    dictated, _events = _run(session, "dictation", "write")
    assert dictated.status == "success"
    record = session.last_dictation
    assert record is not None
    _place_caret_after_record(backend, record.visible_text)
    backend.selection_readback = record.visible_text

    opened, offered_events = _run(session, "opening", "correct that")
    assert opened.status == "success"
    offered = next(event for event in offered_events if isinstance(event, CorrectionOffered))
    assert offered.target_source == "record"
    assert backend.selection_mutations == []
    offer = session._correction_controller.active_offer()
    assert offer is not None
    index = next(i for i, candidate in enumerate(offer.result.candidates)
                 if candidate.resulting_text == "right")
    choice = session._correction_controller.consume(
        index, origin="voice", generation=offer.target.routing_generation,
        choice_utterance_id="choice",
    )
    assert choice is not None
    execution = session._execute_correction_choice(
        choice, execution_id="choice", recognized_text="choose one",
    )
    assert execution.result.status == "success"
    assert backend.selection_mutations[-1] == ("replace", "right")
    assert session.last_dictation is not None
    assert session.last_dictation.visible_text.endswith("right")


def test_silent_selection_rewrite_during_preparation_refuses_offer(tmp_path) -> None:
    session, backend, chooser, _pointer = _live_selection_session(tmp_path)
    capture = session._context_builder.capture_for_utterance

    def rewrite_before_presentation(utterance_id: str):
        if utterance_id.endswith(":correction-presentation"):
            _select_by_hand(backend, "other")
        return capture(utterance_id)

    session._context_builder.capture_for_utterance = rewrite_before_presentation
    outcome, events = _run(session, "opening", "correct that")
    assert outcome.status == "precondition_failed"
    assert outcome.details == "correction_target_changed"
    assert chooser.snapshot is None
    assert backend.selection_mutations == []
    assert not any(isinstance(event, CorrectionOffered) for event in events)
