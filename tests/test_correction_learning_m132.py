# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""M132 runtime: one learning update per resolved offer, in execution order."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from tests.test_command_session_m23b import _run
from tests.test_correction_m131 import _live_selection_session
from tests.test_lexicon_consumers_m128 import harness
from tests.test_lexicon_rendering_m128 import kubernetes
from tests.test_mixed_programs import config
from tests.test_session import speech_end
from voice_muffin.core.events import SpeechEnd
from voice_muffin.lexicon.learning import (
    LearningIdentity,
    OfferRow,
    ResolvedOffer,
    correction_key,
)
from voice_muffin.lexicon.model import VocabularyEntry
from voice_muffin.lexicon.scoring import ContextBuckets
from voice_muffin.platform.base import EffectEvidence, ExecutionResult
from voice_muffin.platform.correction_chooser import (
    CorrectionChooserChoice,
    CorrectionChooserInputObservation,
)
from voice_muffin.recognition.model import RecognizerProfile, completed_recognition_ticket
from voice_muffin.runtime.events import (
    CorrectionLearningUpdated,
    CorrectionOffered,
    CorrectionResolved,
    PlanExecuted,
    PreviousDictationCommandResolved,
    RuntimeEvent,
)

RIGHT = correction_key("homophone", "write", "right")
RITE = correction_key("homophone", "write", "rite")


def _drain(session: object) -> list[RuntimeEvent]:
    events: list[RuntimeEvent] = []
    queue = session.events  # type: ignore[attr-defined]
    while not queue.empty():
        events.append(queue.get_nowait())
    return events


def _open(tmp_path: Path) -> tuple[object, object, object, object, object]:
    # These tests are about learning roles, so every catalog pair is listed:
    # a catalog bar above zero drops the rare "rite" this offer must reject.
    base = config()
    listed = replace(base, lexicon=replace(
        base.lexicon, chooser=replace(base.lexicon.chooser, min_catalog_score=0.0),
    ))
    session, backend, chooser, pointer = _live_selection_session(tmp_path, app_config=listed)
    outcome, events = _run(session, "opening", "correct that")
    assert outcome.status == "success"
    assert any(isinstance(event, CorrectionOffered) for event in events)
    offer = session._correction_controller.active_offer()
    assert offer is not None
    return session, backend, chooser, pointer, offer


def _index(offer: object, text: str) -> int:
    return next(
        index for index, candidate in enumerate(offer.result.candidates)  # type: ignore[attr-defined]
        if candidate.resulting_text == text
    )


def _voice(session: object, offer: object, label_text: str) -> list[RuntimeEvent]:
    """A spoken choice through the modal route and the outer commit."""

    label = offer.labels[_index(offer, "right")]  # type: ignore[attr-defined]
    del label_text
    words = {"1": "one", "2": "two", "3": "three", "4": "four"}
    ticket = completed_recognition_ticket(
        "choice", words[label],
        profile=RecognizerProfile(source="correction_number"),
        routing_mode="correct_transient",
        routing_generation=offer.target.routing_generation,  # type: ignore[attr-defined]
    )
    session.process_speech_end(_speech_end("choice"), ticket)  # type: ignore[attr-defined]
    return _drain(session)


def _speech_end(utterance_id: str) -> SpeechEnd:
    return speech_end(utterance_id)


def _learning(events: list[RuntimeEvent]) -> list[CorrectionLearningUpdated]:
    return [event for event in events if isinstance(event, CorrectionLearningUpdated)]


def _position(events: list[RuntimeEvent], kind: type) -> int:
    return next(index for index, event in enumerate(events) if isinstance(event, kind))


def test_a_voice_choice_learns_once_after_executed(tmp_path: Path) -> None:
    session, backend, _chooser, _pointer, offer = _open(tmp_path)
    events = _voice(session, offer, "right")
    assert backend.selection_mutations[-1] == ("replace", "right")  # type: ignore[attr-defined]
    (learned,) = _learning(events)
    # The outer commit flushes the voice terminal events; learning is last.
    assert _position(events, CorrectionResolved) < _position(events, PreviousDictationCommandResolved)
    assert _position(events, PlanExecuted) < _position(events, CorrectionLearningUpdated)
    assert (learned.mutation_success, learned.learning, learned.resolution) == (True, "updated", "chosen")
    assert learned.execution_id == "choice"
    assert learned.context_provenance == "correction_capture:captured"
    deltas = {delta.key: delta for delta in learned.deltas}
    assert (deltas[RIGHT].selected, deltas[RIGHT].outcome, deltas[RIGHT].heard_source) == (1, "created", "observed")
    assert deltas[RITE].rejected == 1
    store = session.lexicon_store  # type: ignore[attr-defined]
    chosen = store.correction(RIGHT)
    assert chosen.counts.selected == 1 and chosen.last_selected is not None
    # Context comes from the opening capture around the selection.
    assert set(chosen.near) | set(chosen.sentence) >= {"prefix", "suffix"}
    assert store.correction(RITE).last_selected is None


def test_a_click_learns_once_after_executed(tmp_path: Path) -> None:
    session, backend, chooser, pointer, offer = _open(tmp_path)
    _drain(session)
    index = _index(offer, "right")
    epoch = offer.target.renderer_epoch  # type: ignore[attr-defined]
    pointer.emit(1, 100)  # type: ignore[attr-defined]
    pointer.emit(2, 200)  # type: ignore[attr-defined]
    chooser.observations.extend((  # type: ignore[attr-defined]
        CorrectionChooserInputObservation("down", epoch, 812, (120, 120), 100),
        CorrectionChooserInputObservation("accepted_up", epoch, 812, (120, 120), 200),
    ))
    chooser.choices.append(CorrectionChooserChoice(  # type: ignore[attr-defined]
        epoch, index, offer.labels[index], 812, (120, 120), 200,  # type: ignore[attr-defined]
    ))
    session._poll_correction()  # type: ignore[attr-defined]
    session._poll_correction()  # type: ignore[attr-defined]
    events = _drain(session)
    assert backend.selection_mutations == [("replace", "right")]  # type: ignore[attr-defined]
    (learned,) = _learning(events)
    assert _position(events, PlanExecuted) < _position(events, CorrectionLearningUpdated)
    assert learned.execution_id is not None and learned.execution_id.startswith("correction-click:")
    assert learned.owner_utterance_id == "opening" and learned.mutation_success


def test_cancel_dismisses_existing_keys_and_creates_nothing(tmp_path: Path) -> None:
    session, _backend, _chooser, _pointer, offer = _open(tmp_path)
    store = session.lexicon_store  # type: ignore[attr-defined]
    ticket = completed_recognition_ticket(
        "cancel", "cancel", profile=RecognizerProfile(source="correction_number"),
        routing_mode="correct_transient",
        routing_generation=offer.target.routing_generation,  # type: ignore[attr-defined]
    )
    session.process_speech_end(_speech_end("cancel"), ticket)  # type: ignore[attr-defined]
    events = _drain(session)
    resolved = next(event for event in events if isinstance(event, CorrectionResolved))
    (learned,) = _learning(events)
    assert resolved.resolution == "cancelled"
    assert events.index(resolved) < events.index(learned)
    assert not learned.mutation_success
    assert {delta.outcome for delta in learned.deltas} == {"not_stored"}
    assert store.corrections() == ()


def test_a_failed_effect_never_teaches(tmp_path: Path) -> None:
    session, backend, _chooser, _pointer, offer = _open(tmp_path)
    backend.replace_selection_text = lambda _text: ExecutionResult(  # type: ignore[attr-defined]
        "error", "boom", executed_ops=1, total_ops=1,
        effect_evidence=EffectEvidence.INDETERMINATE,
    )
    events = _voice(session, offer, "right")
    (learned,) = _learning(events)
    assert (learned.mutation_success, learned.reason) == (False, "effect_failed")
    assert session.lexicon_store.corrections() == ()  # type: ignore[attr-defined]


def test_a_post_effect_publication_failure_never_teaches(tmp_path: Path) -> None:
    session, backend, _chooser, _pointer, offer = _open(tmp_path)
    session._commit_prepared_with_receipt_resolution = lambda _prepared: None  # type: ignore[attr-defined]
    events = _voice(session, offer, "right")
    assert backend.selection_mutations[-1] == ("replace", "right")  # type: ignore[attr-defined]
    (learned,) = _learning(events)
    assert not learned.mutation_success
    assert learned.reason == "state_publication_failed"
    assert session.lexicon_store.corrections() == ()  # type: ignore[attr-defined]


def test_target_drift_refuses_and_finalizes_exactly_once(tmp_path: Path) -> None:
    from tests.test_phase5_integration import _select_by_hand

    session, backend, _chooser, _pointer, offer = _open(tmp_path)
    _select_by_hand(backend, "wrote")  # type: ignore[arg-type]
    events = _voice(session, offer, "right")
    resolutions = [event for event in events if isinstance(event, CorrectionResolved)]
    assert [event.resolution for event in resolutions] == ["refused"]
    (learned,) = _learning(events)
    assert events.index(resolutions[0]) < events.index(learned)
    assert not learned.mutation_success
    assert session.lexicon_store.corrections() == ()  # type: ignore[attr-defined]


def test_an_execution_exception_finalizes_as_a_dismissal(tmp_path: Path) -> None:
    session, _backend, _chooser, _pointer, offer = _open(tmp_path)
    _drain(session)
    choice = session._correction_controller.consume(  # type: ignore[attr-defined]
        _index(offer, "right"), origin="voice",
        generation=offer.target.routing_generation,  # type: ignore[attr-defined]
        choice_utterance_id="choice",
    )

    def explode(_utterance_id: str) -> object:
        raise RuntimeError("capture failed")

    session._context_builder.capture_for_utterance = explode  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError):
        session._execute_correction_choice(choice, execution_id="choice", recognized_text="one")  # type: ignore[attr-defined]
    (learned,) = _learning(_drain(session))
    assert (learned.reason, learned.mutation_success) == ("execution_error", False)


def test_stop_with_an_open_offer_discards_its_learning(tmp_path: Path) -> None:
    session, _backend, _chooser, _pointer, _offer = _open(tmp_path)
    _drain(session)
    session.stop()  # type: ignore[attr-defined]
    assert session._correction_learning_pending is None  # type: ignore[attr-defined]
    assert _learning(_drain(session)) == []


def test_learning_and_refreshes_keep_an_open_offer_while_edits_invalidate(tmp_path: Path) -> None:
    session, _backend, _chooser, _pointer, offer = _open(tmp_path)
    store = session.lexicon_store  # type: ignore[attr-defined]
    # An unrelated learning update publishes a new snapshot, not a new revision.
    other =LearningIdentity("to", (), "", "homophone", "two", "two", (0, 2), ContextBuckets(), 0)
    store.apply_correction(ResolvedOffer(
        "elsewhere", "u", (OfferRow("homophone", (0, 2), (other,)),),
        "chosen", chosen_indices=(0,), mutation_success=True,
    ))
    store.merge_learned_phones({other.key: (("t", "u"), "fake:1")})
    session._poll_correction()  # type: ignore[attr-defined]
    assert session._correction_controller.active_offer() is offer  # type: ignore[attr-defined]
    _drain(session)
    # A user edit followed by a refresh still invalidates: the revision moved.
    store.save_vocabulary_entry(VocabularyEntry(id="v_kube", written="Kubernetes"))
    store.merge_learned_phones({other.key: (("t", "U"), "fake:2")})
    session._poll_correction()  # type: ignore[attr-defined]
    assert session._correction_controller.active_offer() is None  # type: ignore[attr-defined]
    events = _drain(session)
    resolved = [event for event in events if isinstance(event, CorrectionResolved)]
    assert [(event.resolution, event.reason) for event in resolved] == [("invalidated", "target_changed")]
    assert len(_learning(events)) == 1


def test_committed_learned_routes_count_usage_without_publishing(tmp_path: Path) -> None:
    run = harness(tmp_path, vocabulary=(kubernetes(),))
    store = run.store
    heard = LearningIdentity(
        "cube and eighties", (), "", "vocabulary", "v_kubernetes", "Kubernetes",
        (0, 17), ContextBuckets(), 0,
    )
    for offer_id in ("first", "second"):
        # Two selections: a linked learned route may apply automatically.
        store.apply_correction(ResolvedOffer(
            offer_id, "u", (OfferRow("vocabulary", (0, 17), (heard,)),),
            "chosen", chosen_indices=(0,), mutation_success=True,
        ))
    assert run.worker.wait_idle(5.0)
    generation = store.snapshot().generation
    run.dictate("dictation", "deploy to cube and eighties")
    assert run.inserted[-1] == "deploy to Kubernetes"
    entry = store.correction(heard.key)
    assert entry.counts.auto_applied == 1
    # Usage is not approval and not a matching change.
    assert entry.counts.selected == 2
    assert store.snapshot().generation == generation


def test_load_findings_are_reported_once_when_a_session_attaches(tmp_path: Path) -> None:
    from tests.test_command_session_m23a import SelectingLiveBackend
    from tests.test_mixed_programs import config
    from voice_muffin.commands.loader import load_command_packs
    from voice_muffin.context.state_store import StateStore
    from voice_muffin.lexicon.store import LexiconStore
    from voice_muffin.runtime.events import LexiconChanged
    from voice_muffin.runtime.live_mixed_text import LiveMixedTextConsumer
    from voice_muffin.runtime.session import CommandSession

    (tmp_path / "corrections.json").write_text("{broken", encoding="utf-8")
    backend = SelectingLiveBackend()
    app_config = config()
    session = CommandSession(
        app_config, load_command_packs("config/commands").specs, backend,
        mixed_text_consumer=LiveMixedTextConsumer(app_config, backend.info()),
        state_store=StateStore(), lexicon_store=LexiconStore(data_dir=tmp_path),
    )
    (changed,) = [event for event in _drain(session) if isinstance(event, LexiconChanged)]
    assert (changed.reason, changed.corrections_status) == ("loaded", "invalid")
    assert [(error.store, error.failure) for error in changed.load_errors] == [("corrections", "invalid")]


def _principal(run: object, rounds: int = 5) -> str:
    """A learned homophone that applies only with "school" in the sentence."""

    identity = LearningIdentity(
        "principle", (), "", "homophone", "principal", "principal", (0, 9),
        ContextBuckets(sentence=("school",)), 0,
    )
    for index in range(rounds):
        run.store.apply_correction(ResolvedOffer(  # type: ignore[attr-defined]
            f"p{index}", "u", (OfferRow("homophone", (0, 9), (identity,)),),
            "chosen", chosen_indices=(0,), mutation_success=True,
        ))
    assert run.worker.wait_idle(5.0)  # type: ignore[attr-defined]
    return identity.key


def test_continuity_only_eligibility_counts_usage_only_when_it_is_inserted(tmp_path: Path) -> None:
    from tests.test_dictation_context import LeaseChangingStore

    kept = harness(tmp_path / "kept", continuity=True)
    key = _principal(kept)
    kept.dictate("first", "the school")
    kept.dictate("second", "principle is strict")
    assert kept.inserted[-1] == " principal is strict"
    assert kept.store.correction(key).counts.auto_applied == 1

    expired = harness(tmp_path / "expired", continuity=True)
    key = _principal(expired)
    expired.dictate("first", "the school")
    state = expired.session.state_store
    assert isinstance(state, LeaseChangingStore)
    state.change_after_next_prepare = True
    expired.dictate("second", "principle is strict")
    # The lease expired before execution: the fallback variant was inserted,
    # so the continuity-justified replacement was never used.
    assert expired.inserted[-1].strip() == "principle is strict"
    assert expired.store.correction(key).counts.auto_applied == 0
    evidence = expired.session.last_dictation_lexicon
    assert evidence is not None and evidence.scoring_context.source == "none"


def test_a_discarded_or_failed_dictation_counts_no_usage(tmp_path: Path) -> None:
    run = harness(tmp_path, vocabulary=(kubernetes(),))
    heard = LearningIdentity(
        "cube and eighties", (), "", "vocabulary", "v_kubernetes", "Kubernetes",
        (0, 17), ContextBuckets(), 0,
    )
    for offer_id in ("first", "second"):
        run.store.apply_correction(ResolvedOffer(
            offer_id, "u", (OfferRow("vocabulary", (0, 17), (heard,)),),
            "chosen", chosen_indices=(0,), mutation_success=True,
        ))
    assert run.worker.wait_idle(5.0)
    run.session._commit_prepared_with_receipt_resolution = lambda _prepared: None  # type: ignore[method-assign]
    run.dictate("dictation", "deploy to cube and eighties")
    assert run.store.correction(heard.key).counts.auto_applied == 0
