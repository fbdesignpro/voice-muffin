# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M132D step 6: column-view clicks through the session's press queue (V40 clicks, V44)."""

from __future__ import annotations

from pathlib import Path

from tests.test_correction_learning_m132 import _drain, _learning
from tests.test_correction_session_m132d import _label, _one, _open, _say, _spoken
from voice_muffin.platform.correction_chooser import (
    CHOOSER_DOUBLE_CLICK_MS,
    CorrectionChooserChoice,
    CorrectionChooserInputObservation,
)
from voice_muffin.runtime.events import (
    CorrectionPicksChanged,
    CorrectionRecognitionResolved,
    CorrectionResolved,
)


def _press(session: object, pointer: object, chooser: object, down: int, up: int, x: int,
           *, accepted: bool = True) -> None:
    """Native down and up, with the renderer's matching observations (no choice yet)."""
    epoch = session._correction_controller.active_offer().target.renderer_epoch  # type: ignore[attr-defined]
    pointer.emit(1, down, x, 120)  # type: ignore[attr-defined]
    pointer.emit(2, up, x, 120)  # type: ignore[attr-defined]
    chooser.observations.extend((  # type: ignore[attr-defined]
        CorrectionChooserInputObservation("down", epoch, 812, (x, 120), down),
        CorrectionChooserInputObservation(
            "accepted_up" if accepted else "ignored_up", epoch, 812, (x, 120), up,
        ),
    ))


def _click(session: object, pointer: object, chooser: object, label: str | None, down: int, up: int,
           x: int) -> None:
    """A click on an alternative, or on Done when `label` is None."""
    offer = session._correction_controller.active_offer()  # type: ignore[attr-defined]
    _press(session, pointer, chooser, down, up, x)
    if label is None:
        choice = CorrectionChooserChoice(offer.target.renderer_epoch, 0, "", 812, (x, 120), up, target="done")
    else:
        choice = CorrectionChooserChoice(
            offer.target.renderer_epoch, offer.labels.index(label), label, 812, (x, 120), up,
        )
    chooser.choices.append(choice)  # type: ignore[attr-defined]


def test_a_click_picks_its_alternative_and_keeps_the_chooser_open(tmp_path: Path) -> None:
    session, backend, chooser, pointer, offer, _opened = _open(tmp_path)
    right = _label(offer, "right")
    timeout = session.config.lexicon.chooser.timeout_s
    initial_deadline = session._correction_controller.deadline()
    assert initial_deadline is not None
    # Advance within the current offer instead of assuming a particular host uptime.
    now = initial_deadline - timeout / 2
    session._monotonic = lambda: now
    _click(session, pointer, chooser, right, 100, 150, 120)
    session._poll_correction()
    picked = _one(_drain(session), CorrectionPicksChanged)
    assert (picked.input, picked.choice_utterance_id, picked.labels, picked.picks) == (  # type: ignore[attr-defined]
        "click", None, (right,), (right,),
    )
    assert chooser.updates == [(offer.labels.index(right),)]
    assert session._correction_controller.active_offer() is offer
    assert session._correction_controller.deadline() == now + timeout
    assert backend.selection_mutations == []


def test_clicks_queued_before_one_poll_take_effect_in_order(tmp_path: Path) -> None:
    session, _backend, chooser, pointer, offer, _opened = _open(tmp_path)
    right, principal = _label(offer, "right"), _label(offer, "principal")
    # Two labels, then Done, all before the worker polls once (C124).
    _click(session, pointer, chooser, right, 100, 150, 120)
    _click(session, pointer, chooser, principal, 200, 250, 140)
    _click(session, pointer, chooser, None, 300, 350, 160)
    session._poll_correction()
    events = _drain(session)
    index = {label: i for i, label in enumerate(offer.labels)}
    assert chooser.updates == [(index[right],), (index[right], index[principal])]
    assert [event.picks for event in events if isinstance(event, CorrectionPicksChanged)] == [  # type: ignore[attr-defined]
        (right,), (right, principal),
    ]
    resolved = _one(events, CorrectionResolved)
    assert (resolved.resolution, resolved.input, resolved.chosen_labels) == (  # type: ignore[attr-defined]
        "chosen", "click", (right, principal),
    )
    assert resolved.execution_id == f"correction-click:{session._run_id}:{offer.target.offer_id}"  # type: ignore[attr-defined]
    assert session.last_dictation.visible_text == "right to the principal"
    (learned,) = _learning(events)
    assert learned.mutation_success


def test_a_double_click_on_one_alternative_picks_it_once(tmp_path: Path) -> None:
    session, _backend, chooser, pointer, offer, _opened = _open(tmp_path)
    right = _label(offer, "right")
    _click(session, pointer, chooser, right, 100, 150, 120)
    _click(session, pointer, chooser, right, 200, 150 + CHOOSER_DOUBLE_CLICK_MS, 120)
    session._poll_correction()
    events = _drain(session)
    assert [event.picks for event in events if isinstance(event, CorrectionPicksChanged)] == [(right,)]  # type: ignore[attr-defined]
    assert session._correction_double_clicks_dropped == 1
    assert session._correction_controller.active_offer() is offer
    # A later click on it is a new click: it clears the pick.
    _click(session, pointer, chooser, right, 1000, 1050, 120)
    session._poll_correction()
    assert _one(_drain(session), CorrectionPicksChanged).picks == ()  # type: ignore[attr-defined]


def test_a_click_on_the_text_or_dragged_off_changes_nothing(tmp_path: Path) -> None:
    session, backend, chooser, pointer, offer, _opened = _open(tmp_path)
    deadline = session._correction_controller.deadline()
    _press(session, pointer, chooser, 100, 150, 120, accepted=False)
    session._poll_correction()
    assert _drain(session) == []
    assert session._correction_controller.active_offer() is offer
    assert session._correction_controller.deadline() == deadline
    assert chooser.updates == [] and backend.selection_mutations == []
    # The queue moved on: a later click on an alternative still picks it.
    right = _label(offer, "right")
    _click(session, pointer, chooser, right, 200, 250, 130)
    session._poll_correction()
    assert _one(_drain(session), CorrectionPicksChanged).picks == (right,)  # type: ignore[attr-defined]


def test_done_with_no_pick_by_click_closes_as_cancel(tmp_path: Path) -> None:
    session, backend, chooser, pointer, _offer, _opened = _open(tmp_path)
    _click(session, pointer, chooser, None, 100, 150, 120)
    session._poll_correction()
    resolved = _one(_drain(session), CorrectionResolved)
    assert (resolved.resolution, resolved.reason, resolved.input) == (  # type: ignore[attr-defined]
        "cancelled", "done_without_pick", "click",
    )
    assert backend.selection_mutations == []


def test_a_voice_utterance_while_a_click_awaits_correlation_is_stale(tmp_path: Path) -> None:
    session, _backend, _chooser, pointer, offer, _opened = _open(tmp_path)
    pointer.emit(1, 100, 120, 120)
    session._poll_correction()  # the press waits for its release
    _outcome, events = _say(session, offer, _spoken(_label(offer, "right")))
    assert _one(events, CorrectionRecognitionResolved).disposition == "stale"  # type: ignore[attr-defined]
    assert session._correction_controller.picks() == ()


def test_the_numbered_list_still_closes_on_a_second_press(tmp_path: Path) -> None:
    session, _backend, _chooser, pointer, _offer, _opened = _open(tmp_path, column_view=False)
    pointer.emit(1, 100, 120, 120)
    pointer.emit(1, 200, 130, 120)
    session._poll_correction()
    resolved = _one(_drain(session), CorrectionResolved)
    assert (resolved.resolution, resolved.reason) == ("invalidated", "unrelated_mouse_button")  # type: ignore[attr-defined]
