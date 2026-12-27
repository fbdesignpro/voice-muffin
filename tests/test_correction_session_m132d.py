# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M132D step 5: the column view's voice session, the spliced edit, learning and events (V40-V42, V44)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from tests.test_command_session_m23a import _place_caret_after_record
from tests.test_command_session_m23b import _run
from tests.test_correction_candidates_m129 import choices
from tests.test_correction_learning_m132 import _drain, _learning, _position
from tests.test_correction_m131 import _live_selection_session, _offer
from tests.test_lexicon_matcher_m127 import lexicon_config
from tests.test_mixed_programs import config
from tests.test_session import speech_end
from voice_muffin.devtools.run_commands import _format_event
from voice_muffin.lexicon.learning import (
    LearningIdentity,
    OfferRow,
    ResolvedOffer,
    correction_key,
    reduce_offer,
)
from voice_muffin.lexicon.scoring import ContextBuckets
from voice_muffin.platform.base import EffectEvidence, ExecutionResult
from voice_muffin.recognition.model import RecognizerProfile, completed_recognition_ticket
from voice_muffin.runtime.correction_controller import bind_correction_choices
from voice_muffin.runtime.events import (
    CorrectionOffered,
    CorrectionPicksChanged,
    CorrectionRecognitionResolved,
    CorrectionResolved,
    PlanExecuted,
    PreviousDictationCommandResolved,
    RuntimeEvent,
    UtteranceOutcome,
)
from voice_muffin.runtime.explanation import project_runtime_event
from voice_muffin.runtime.last_dictation import VerifiedTarget
from voice_muffin.transcription.homophones import HomophoneCatalog

TEXT = "write to the principle"
DIGITS = {"1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "7": "seven", "9": "nine"}


def _config(**changes: object):  # type: ignore[no-untyped-def]
    # Every catalog pair is listed, so the columns are the same on any count list.
    base = config()
    settings = {"column_view": True, "min_catalog_score": 0.0, **changes}
    return replace(base, lexicon=replace(base.lexicon, chooser=replace(
        base.lexicon.chooser, **settings,  # type: ignore[arg-type]
    )))


def _open(tmp_path: Path, **changes: object):  # type: ignore[no-untyped-def]
    """Dictate TEXT and open the column view on the record, with its retained evidence."""
    session, backend, chooser, pointer = _live_selection_session(
        tmp_path, selected=None, app_config=_config(**changes),
    )
    dictated, _events = _run(session, "dictation", TEXT)
    assert dictated.status == "success"
    record = session.last_dictation
    assert record is not None
    _place_caret_after_record(backend, record.visible_text)
    backend.selection_readback = record.visible_text
    opened, events = _run(session, "opening", "correct that")
    assert opened.status == "success"
    offer = session._correction_controller.active_offer()
    assert offer is not None
    assert offer.result.view == ("column" if changes.get("column_view", True) else "flat")
    return session, backend, chooser, pointer, offer, events


def _label(offer: object, applied: str) -> str:
    result = offer.result  # type: ignore[attr-defined]
    index = next(i for i, row in enumerate(result.candidates) if row.applied_text == applied)
    return offer.labels[index]  # type: ignore[attr-defined, no-any-return]


def _spoken(*labels: str) -> str:
    return " ".join(DIGITS.get(label, label.lower()) for label in labels)


def _say(session: object, offer: object, words: str, utterance_id: str = "say",
         ) -> tuple[UtteranceOutcome, list[RuntimeEvent]]:
    ticket = completed_recognition_ticket(
        utterance_id, words, profile=RecognizerProfile(source="correction_number"),
        routing_mode="correct_transient",
        routing_generation=offer.target.routing_generation,  # type: ignore[attr-defined]
    )
    outcome = session.process_speech_end(  # type: ignore[attr-defined]
        speech_end(utterance_id), ticket,
    )
    return outcome, _drain(session)


def _one(events: list[RuntimeEvent], kind: type) -> object:
    values = [event for event in events if isinstance(event, kind)]
    assert len(values) == 1, values
    return values[0]


# ---------------------------------------------------------------------------
# Voice (V40)
# ---------------------------------------------------------------------------


def test_picks_across_utterances_then_done_make_one_spliced_edit(tmp_path: Path) -> None:
    session, backend, chooser, _pointer, offer, opened = _open(tmp_path)
    offered = _one(opened, CorrectionOffered)
    assert offered.view == "column"  # type: ignore[attr-defined]
    assert [column.text for column in offered.columns] == ["write", "to", "principle"]  # type: ignore[attr-defined]
    right, too, principal = _label(offer, "right"), _label(offer, "too"), _label(offer, "principal")

    outcome, events = _say(session, offer, _spoken(right), "first")
    # Picks alone edit nothing and open no transaction (C135).
    assert (outcome.status, outcome.details, outcome.total_ops) == ("success", "correction_picks", 0)
    recognized = _one(events, CorrectionRecognitionResolved)
    assert (recognized.disposition, recognized.reason) == ("picks", "")  # type: ignore[attr-defined]
    picked = _one(events, CorrectionPicksChanged)
    assert (picked.input, picked.labels, picked.picks) == ("voice", (right,), (right,))  # type: ignore[attr-defined]
    assert backend.selection_mutations == []
    assert session._correction_controller.active_offer() is offer
    assert len(chooser.updates) == 1

    outcome, events = _say(session, offer, f"{_spoken(too, principal)} done", "second")
    assert outcome.status == "success" and outcome.details != "correction_picks"
    assert session.last_dictation is not None
    assert session.last_dictation.visible_text == "right too the principal"
    assert len(chooser.updates) == 1  # no redraw before "done": the popup hides (C140)
    picked = _one(events, CorrectionPicksChanged)
    assert (picked.labels, picked.picks) == ((too, principal), (right, too, principal))  # type: ignore[attr-defined]
    resolved = _one(events, CorrectionResolved)
    assert resolved.resolution == "chosen"  # type: ignore[attr-defined]
    assert resolved.chosen_labels == (right, too, principal)  # type: ignore[attr-defined]
    assert list(resolved.chosen_indices) == sorted(resolved.chosen_indices)  # type: ignore[attr-defined]
    assert (_position(events, CorrectionRecognitionResolved) < _position(events, CorrectionPicksChanged)
            < _position(events, CorrectionResolved) < _position(events, PreviousDictationCommandResolved)
            < _position(events, PlanExecuted))
    (learned,) = _learning(events)
    assert (learned.mutation_success, learned.chosen_indices) == (True, resolved.chosen_indices)  # type: ignore[attr-defined]
    roles = {delta.replacement: delta.role for delta in learned.deltas}
    assert roles["right"] == roles["too"] == roles["principal"] == "selected"
    assert roles["rite"] == roles["two"] == "rejected"
    # The edit consumes the retained evidence (C117).
    assert session.last_dictation_lexicon is None


def test_labels_and_done_in_one_utterance_apply_without_a_redraw(tmp_path: Path) -> None:
    session, _backend, chooser, _pointer, offer, _opened = _open(tmp_path)
    right, principal = _label(offer, "right"), _label(offer, "principal")
    outcome, events = _say(session, offer, f"pick {_spoken(right, principal)} done")
    assert outcome.status == "success"
    assert session.last_dictation.visible_text == "right to the principal"
    assert chooser.updates == []
    assert _one(events, CorrectionPicksChanged).picks == (right, principal)  # type: ignore[attr-defined]


def test_another_label_replaces_its_column_and_a_repeated_one_clears(tmp_path: Path) -> None:
    session, _backend, chooser, _pointer, offer, _opened = _open(tmp_path)
    right, rite = _label(offer, "right"), _label(offer, "rite")
    for number, word in enumerate((right, rite, rite)):
        _say(session, offer, _spoken(word), f"say-{number}")
    index = {label: i for i, label in enumerate(offer.labels)}
    assert chooser.updates == [(index[right],), (index[rite],), ()]
    assert session._correction_controller.picks() == ()


def test_done_without_a_pick_closes_as_cancel_and_keeps_the_evidence(tmp_path: Path) -> None:
    session, backend, _chooser, _pointer, offer, _opened = _open(tmp_path)
    evidence = session.last_dictation_lexicon
    right = _label(offer, "right")
    _say(session, offer, _spoken(right))
    # "C" then "C done": the repeat clears the pick, so "done" finds none (C99, C100 as written).
    outcome, events = _say(session, offer, f"{_spoken(right)} done", "again")
    assert (outcome.status, outcome.details) == ("success", "correction_done_without_pick")
    resolved = _one(events, CorrectionResolved)
    assert (resolved.resolution, resolved.reason) == ("cancelled", "done_without_pick")  # type: ignore[attr-defined]
    assert backend.selection_mutations == []
    (learned,) = _learning(events)
    assert not learned.mutation_success and learned.chosen_indices == ()
    # Closing without an edit leaves the record's evidence: the same rows reopen (S15).
    assert session.last_dictation_lexicon is evidence
    _place_caret_after_record(backend, session.last_dictation.visible_text)
    reopened, _events = _run(session, "reopen", "correct that")
    assert reopened.status == "success"
    again = session._correction_controller.active_offer()
    assert again is not None and again.labels == offer.labels
    assert [row.applied_text for row in again.result.candidates] == [
        row.applied_text for row in offer.result.candidates
    ]
    outcome, events = _say(session, again, "done", "empty")
    assert _one(events, CorrectionResolved).reason == "done_without_pick"  # type: ignore[attr-defined]


def test_refused_utterances_change_nothing(tmp_path: Path) -> None:
    session, backend, chooser, _pointer, offer, _opened = _open(tmp_path)
    right = _label(offer, "right")
    _say(session, offer, _spoken(right))
    picks = session._correction_controller.picks()
    deadline = session._correction_controller.deadline()
    unassigned = next(label for label in "CFHJKLTUXY" if label not in offer.labels)
    for number, (words, disposition, reason) in enumerate((
        (f"{_spoken(right)} dog", "unknown", "unknown_word"),
        (f"{_spoken(right)} [unk] done", "unknown", "unknown_word"),
        (_spoken(unassigned), "unavailable", "unassigned_label"),
        (f"{_spoken(right)} done {_spoken(right)}", "unknown", "words_after_done"),
    )):
        outcome, events = _say(session, offer, words, f"refused-{number}")
        recognized = _one(events, CorrectionRecognitionResolved)
        assert (recognized.disposition, recognized.reason) == (disposition, reason), words  # type: ignore[attr-defined]
        assert outcome.status == "unmatched"
        assert session._correction_controller.picks() == picks
        assert session._correction_controller.deadline() == deadline
    assert len(chooser.updates) == 1 and backend.selection_mutations == []


def test_each_accepted_utterance_restarts_the_timeout_and_expiry_discards_picks(tmp_path: Path) -> None:
    session, backend, _chooser, _pointer, offer, _opened = _open(tmp_path)
    timeout = session.config.lexicon.chooser.timeout_s
    initial_deadline = session._correction_controller.deadline()
    assert initial_deadline is not None
    # Stay within the open offer's clock domain regardless of host uptime.
    clock = [initial_deadline - timeout / 2]
    session._monotonic = lambda: clock[0]
    _say(session, offer, _spoken(_label(offer, "right")))
    assert session._correction_controller.deadline() == clock[0] + timeout
    clock[0] = initial_deadline
    _say(session, offer, _spoken(_label(offer, "too")), "second")
    assert session._correction_controller.deadline() == clock[0] + timeout
    clock[0] += timeout
    session._poll_correction()
    resolved = _one(_drain(session), CorrectionResolved)
    assert (resolved.resolution, resolved.reason) == ("timed_out", "chooser_timeout")  # type: ignore[attr-defined]
    assert session._correction_controller.picks() == () and backend.selection_mutations == []


def test_native_input_and_a_microphone_control_close_the_session(tmp_path: Path) -> None:
    session, _backend, _chooser, pointer, offer, _opened = _open(tmp_path / "keys")
    _say(session, offer, _spoken(_label(offer, "right")))
    pointer.keyboard += 1
    session._poll_correction()
    resolved = _one(_drain(session), CorrectionResolved)
    assert (resolved.resolution, resolved.reason) == ("invalidated", "keyboard_changed")  # type: ignore[attr-defined]

    session, _backend, _chooser, _pointer, offer, _opened = _open(tmp_path / "mic")
    _outcome, events = _say(session, offer, "microphone off")
    resolved = _one(events, CorrectionResolved)
    assert (resolved.resolution, resolved.reason) == ("cancelled", "microphone_control")  # type: ignore[attr-defined]


def test_a_late_utterance_after_cancel_is_stale(tmp_path: Path) -> None:
    session, _backend, _chooser, _pointer, offer, _opened = _open(tmp_path)
    _outcome, events = _say(session, offer, "cancel")
    resolved = _one(events, CorrectionResolved)
    assert (resolved.resolution, resolved.reason) == ("cancelled", "voice_cancel")  # type: ignore[attr-defined]
    _outcome, events = _say(session, offer, "c", "late")
    assert _one(events, CorrectionRecognitionResolved).disposition == "stale"  # type: ignore[attr-defined]


def test_stop_between_the_flag_and_teardown_teaches_nothing(tmp_path: Path) -> None:
    session, _backend, _chooser, _pointer, offer, _opened = _open(tmp_path)
    store = session.lexicon_store
    known = LearningIdentity("write", (), "", "homophone", "right", "right", (0, 5), ContextBuckets(), 0)
    store.apply_correction(ResolvedOffer(
        "earlier", "u", (OfferRow("homophone", (0, 5), (known,)),),
        "chosen", chosen_indices=(0,), mutation_success=True,
    ))
    before = store.correction(known.key)
    _say(session, offer, _spoken(_label(offer, "right")))
    # The worker polls after `stop()` set the flag and before the teardown (C127).
    session._stop_requested.set()
    session._poll_correction()
    events = _drain(session)
    resolved = _one(events, CorrectionResolved)
    assert (resolved.resolution, resolved.reason) == ("invalidated", "session_stopped")  # type: ignore[attr-defined]
    assert _learning(events) == []
    assert store.correction(known.key) == before
    assert session._correction_learning_pending is None


def test_a_failed_redraw_ends_the_session(tmp_path: Path) -> None:
    session, backend, chooser, _pointer, offer, _opened = _open(tmp_path)
    chooser.update_status = "timeout"
    outcome, events = _say(session, offer, _spoken(_label(offer, "right")))
    assert (outcome.status, outcome.details) == ("unmatched", "correction_renderer_update_failed")
    resolved = _one(events, CorrectionResolved)
    assert (resolved.resolution, resolved.reason) == ("invalidated", "renderer_update_failed")  # type: ignore[attr-defined]
    assert backend.selection_mutations == []


# ---------------------------------------------------------------------------
# Applying picks (V41) and what the events claim (V44)
# ---------------------------------------------------------------------------


def test_a_changed_target_refuses_before_typing(tmp_path: Path) -> None:
    session, backend, _chooser, _pointer, offer, _opened = _open(tmp_path)
    _say(session, offer, _spoken(_label(offer, "right")))
    backend.selection_readback = "something else"
    _outcome, events = _say(session, offer, "done", "done")
    assert backend.selection_mutations == []
    resolved = [event for event in events if isinstance(event, CorrectionResolved)]
    assert [(event.resolution, event.reason) for event in resolved] == [("refused", "correction_target_changed")]
    (learned,) = _learning(events)
    assert not learned.mutation_success


def test_failures_after_binding_name_the_picks_while_the_outcome_carries_the_failure(tmp_path: Path) -> None:
    session, backend, _chooser, _pointer, offer, _opened = _open(tmp_path / "effect")
    right, principal = _label(offer, "right"), _label(offer, "principal")
    backend.replace_selection_text = lambda _text: ExecutionResult(
        "error", "boom", executed_ops=1, total_ops=1, effect_evidence=EffectEvidence.INDETERMINATE,
    )
    _outcome, events = _say(session, offer, f"{_spoken(right, principal)} done")
    resolved = _one(events, CorrectionResolved)
    assert (resolved.resolution, resolved.chosen_labels) == ("chosen", (right, principal))  # type: ignore[attr-defined]
    (learned,) = _learning(events)
    assert (learned.mutation_success, learned.reason) == (False, "effect_failed")

    session, backend, _chooser, _pointer, offer, _opened = _open(tmp_path / "publication")
    session._commit_prepared_with_receipt_resolution = lambda _prepared: None
    _outcome, events = _say(session, offer, f"{_spoken(right, principal)} done")
    assert _one(events, CorrectionResolved).chosen_labels == (right, principal)  # type: ignore[attr-defined]
    (learned,) = _learning(events)
    assert (learned.mutation_success, learned.reason) == (False, "state_publication_failed")


def test_the_binder_splices_disjoint_rows_and_refuses_overlaps(tmp_path: Path) -> None:
    catalog = HomophoneCatalog((("right", "write"), ("to", "too", "two"), ("principal", "principle")))
    base = lexicon_config()
    result = choices(TEXT, homophones=catalog, config=replace(base, chooser=replace(base.chooser, column_view=True)))
    by_text = {row.applied_text: row for row in result.candidates}
    offer = _offer(tmp_path, visible=TEXT)
    verified = VerifiedTarget("selection", TEXT, 0, len(TEXT))
    bound, mismatch = bind_correction_choices(
        verified, offer.target, (by_text["right"], by_text["too"], by_text["principal"]),
    )
    assert mismatch is None and bound is not None
    # The spliced text is exactly what the columns showed, a length change included.
    assert bound.text == "right too the principal"
    assert (bound.intrinsic_start, bound.intrinsic_end) == (0, len("right too the principal"))
    _bound, mismatch = bind_correction_choices(verified, offer.target, (by_text["right"], by_text["right"]))
    assert mismatch == "candidate_overlap"
    _bound, mismatch = bind_correction_choices(verified, offer.target, (by_text["too"], by_text["right"]))
    assert mismatch == "candidate_overlap"


def test_the_explanation_and_terminal_lines_show_columns_and_picks(tmp_path: Path) -> None:
    session, _backend, _chooser, _pointer, offer, opened = _open(tmp_path)
    offered = _one(opened, CorrectionOffered)
    entries = project_runtime_event(offered)  # type: ignore[arg-type]
    columns = [dict(entry.fields) for entry in entries if entry.code == "dictation.correction_column"]
    assert [value["text"] for value in columns] == ["write", "to", "principle"]
    assert columns[0]["labels"] == ",".join(offer.labels[i] for i in offer.result.columns[0].rows)
    assert all("column" in dict(entry.fields) for entry in entries if entry.code == "dictation.correction_candidate")
    line = _format_event(offered)  # type: ignore[arg-type]
    assert " view=column [column=0 span=(0, 5) text='write' labels=" in line
    right = _label(offer, "right")
    _outcome, events = _say(session, offer, _spoken(right))
    picked = _one(events, CorrectionPicksChanged)
    (entry,) = project_runtime_event(picked)  # type: ignore[arg-type]
    assert (entry.code, dict(entry.fields)["picks"]) == ("dictation.correction_picks", right)
    assert f"correction_picks offer={offer.target.offer_id} input=voice" in _format_event(picked)  # type: ignore[arg-type]
    assert f"labels={right} picks={right}" in _format_event(picked)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Learning with several rows (V42)
# ---------------------------------------------------------------------------


def _identity(heard: str, replacement: str, span: tuple[int, int]) -> LearningIdentity:
    return LearningIdentity(heard, (), "", "homophone", replacement, replacement, span, ContextBuckets(), 0)


def test_several_applied_rows_select_and_reject_only_what_overlaps_them() -> None:
    thereto = LearningIdentity("their too", (), "", "vocabulary", "v_thereto", "thereto", (0, 9), ContextBuckets(), 0)
    rows = (
        OfferRow("vocabulary", (0, 9), (thereto,)),  # a merged column: "their too"
        OfferRow("homophone", (0, 5), (_identity("their", "there", (0, 5)),)),
        OfferRow("homophone", (6, 9), (_identity("too", "to", (6, 9)),)),
        OfferRow("homophone", (10, 14), (_identity("meat", "meet", (10, 14)),)),
        OfferRow("homophone", (10, 14), (_identity("meat", "mete", (10, 14)),)),
    )
    offer = ResolvedOffer("o", "u", rows, "chosen", chosen_indices=(1, 3), mutation_success=True)
    roles = {update.identity.replacement: update.role for update in reduce_offer(offer)}
    # Picking "their -> there" rejects the phrase over it, but "too" never lost (C118).
    assert roles == {"there": "selected", "meet": "selected", "thereto": "rejected",
                     "to": "exposed", "mete": "rejected"}
    dismissed = ResolvedOffer("o", "u", rows, "cancelled")
    assert {update.role for update in reduce_offer(dismissed)} == {"dismissed"}
    assert correction_key("homophone", "their", "there") in {update.key for update in reduce_offer(offer)}


def test_an_undo_pick_reverts_and_an_unchosen_undo_row_is_exposure() -> None:
    undo = OfferRow("undo", (0, 10), (LearningIdentity(
        "cooper netties", (), "", "vocabulary", "v_kube", "Kubernetes", (0, 10), ContextBuckets(), 0,
    ),))
    other = OfferRow("homophone", (11, 13), (_identity("to", "too", (11, 13)),))
    picked = ResolvedOffer("o", "u", (undo, other), "chosen", chosen_indices=(0, 1), mutation_success=True)
    assert {update.identity.replacement: update.role for update in reduce_offer(picked)} == {
        "Kubernetes": "reverted", "too": "selected",
    }
    unpicked = ResolvedOffer("o", "u", (undo, other), "chosen", chosen_indices=(1,), mutation_success=True)
    assert {update.identity.replacement: update.role for update in reduce_offer(unpicked)} == {
        "Kubernetes": "exposed", "too": "selected",
    }
