# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import time
from pathlib import Path
from typing import cast

import pytest

from tests.test_recognition_multisource import (
    FakeAdapter,
    profile,
    require_outcome,
    speech_frame,
    speech_start,
)
from tests.test_recognition_multisource import (
    speech_end as recognition_speech_end,
)
from tests.test_session import drain_events, make_config, speech_end
from voice_muffin.commands.loader import load_pack_file
from voice_muffin.commands.numbers import render_int_tokens
from voice_muffin.context.model import ShowMode, VoiceMuffinContext
from voice_muffin.context.state_store import StateSnapshot, StateStore
from voice_muffin.core.config import SHOW_MAX_TARGETS_LIMIT, load_config
from voice_muffin.core.show_numbers import show_target_numbers
from voice_muffin.devtools.run_commands import _format_event
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.recognition.model import (
    AdapterFinalResult,
    RecognitionCandidate,
    RecognitionRoutingMode,
    RecognitionTicket,
    RecognizerProfile,
    StreamingRecognitionOutcome,
    successful_recognition_outcome,
)
from voice_muffin.recognition.overlay_actions import (
    DEFAULT_POINTER_ACTION,
    OVERLAY_ACTION_VOCABULARY,
    PointerAction,
)
from voice_muffin.recognition.show_numbers import (
    SHIPPED_TRANSIENT_SHOW_TOPOLOGY,
    ShowUtteranceResolution,
    build_show_number_grammar,
    complete_integer_readings,
    resolve_complete_spoken_integer,
    resolve_show_utterance,
    show_number_grammar_digest,
)
from voice_muffin.recognition.streaming import (
    ModeAwareStreamingRecognitionManager,
    StreamingRecognitionManager,
)
from voice_muffin.recognition.vosk import VoskStreamingAdapter
from voice_muffin.runtime.events import (
    CommandMatched,
    PlanExecuted,
    RuntimeEvent,
    ShowModeChanged,
    ShowRecognitionResolved,
)
from voice_muffin.runtime.explanation import project_runtime_event
from voice_muffin.runtime.session import CommandSession
from voice_muffin.runtime.show_controller import (
    ShowTransitionRequest,
    ShowTransitionResult,
    resolve_show_transition,
)

SHOW_PACK = Path("config/commands/core.grid_show.yaml")


def test_static_show_grammar_has_one_target_independent_identity() -> None:
    config = load_config()
    maximum = show_target_numbers(SHOW_MAX_TARGETS_LIMIT)[-1]
    grammar = build_show_number_grammar(
        config.number_catalog,
        maximum=maximum,
    )

    for _target_count in range(1, SHOW_MAX_TARGETS_LIMIT + 1):
        assert build_show_number_grammar(
            config.number_catalog,
            maximum=maximum,
        ) == grammar
    assert {"show", "off", "[unk]"} <= set(grammar)
    assert {"hundred", "thousand", "eighty", "ninety"} <= set(grammar)
    assert {"zero", "oh"}.isdisjoint(grammar)
    assert "on" not in grammar
    assert len(show_number_grammar_digest(grammar)) == 64


def test_show_grammar_and_shared_parser_cover_every_assigned_label() -> None:
    config = load_config()
    numbers = show_target_numbers(SHOW_MAX_TARGETS_LIMIT)
    grammar = set(
        build_show_number_grammar(
            config.number_catalog,
            maximum=numbers[-1],
        )
    )
    unit_words = {value: word for word, value in config.number_catalog.units}

    assert len(numbers) == SHOW_MAX_TARGETS_LIMIT
    assert numbers[-1] == 1329
    for number in numbers:
        standard_tokens = render_int_tokens(
            number,
            catalog=config.number_catalog,
        )
        assert set(standard_tokens) <= grammar
        assert resolve_complete_spoken_integer(
            standard_tokens,
            allow_homophones=False,
            catalog=config.number_catalog,
        ) == number

        digit_tokens = tuple(unit_words[int(digit)] for digit in str(number))
        assert set(digit_tokens) <= grammar
        assert resolve_complete_spoken_integer(
            digit_tokens,
            allow_homophones=False,
            catalog=config.number_catalog,
        ) == number

        hundreds, remainder = divmod(number, 100)
        if not 1 <= hundreds <= 9:
            continue
        compact_tokens = (
            unit_words[hundreds],
            *render_int_tokens(
                remainder,
                catalog=config.number_catalog,
            ),
        )
        assert set(compact_tokens) <= grammar
        assert resolve_complete_spoken_integer(
            compact_tokens,
            allow_homophones=False,
            catalog=config.number_catalog,
        ) == number


@pytest.mark.parametrize(
    "spoken,allow_homophones,expected",
    (
        ("twenty one", False, 21),
        ("three one six", False, 316),
        ("3 1 6", False, 316),
        ("THREE 1 SIX", False, 316),
        ("one three two nine", False, 1329),
        ("tree won six", False, None),
        ("tree won six", True, 316),
        ("three zero six", False, 306),
        ("three one six please", False, None),
        ("three one six please", True, None),
        ("three sixteen six", True, None),
        ("one point six", True, None),
        ("one " * 10, True, None),
        ("won", False, None),
        ("won", True, 1),
        ("three o one", False, None),
        ("three o one", True, 301),
        ("THREE O ONE", True, 301),
        ("three o", True, None),
        ("three o ten", True, None),
        ("three o one please", True, None),
        ("one potato", True, None),
        ("twenty one please", True, None),
        ("[unk]", True, None),
        ("zero", True, 0),
        ("minus one", True, -1),
    ),
)
def test_complete_integer_parser_never_accepts_a_numeric_prefix(
    spoken: str,
    allow_homophones: bool,
    expected: int | None,
) -> None:
    assert resolve_complete_spoken_integer(
        spoken,
        allow_homophones=allow_homophones,
    ) == expected
    assert all(
        reading.tokens_consumed == len(spoken.split())
        for reading in complete_integer_readings(
            spoken,
            allow_homophones=allow_homophones,
        )
    )


@pytest.mark.parametrize(
    ("constrained", "general", "expected"),
    (
        ("one eighty one", "one hundred eighty one", 181),
        ("two hundred eleven", "two eleven", 211),
        ("three eleven", "three hundred eleven", 311),
        ("two seventy five", "two hundred seventy five", 275),
        ("four ninety nine", "four hundred ninety nine", 499),
        ("five hundred eleven", "five eleven", 511),
    ),
)
def test_show_resolves_standard_and_compact_assigned_labels(
    constrained: str,
    general: str,
    expected: int,
) -> None:
    resolution = resolve_show_utterance(
        routing_mode="show_sticky",
        routing_generation=4,
        constrained_text=constrained,
        general_text=general,
        target_count=500,
    )

    assert (resolution.disposition, resolution.number) == ("number", expected)
    assert not resolution.general_veto


@pytest.mark.parametrize("routing_mode", ("show_transient", "show_sticky"))
@pytest.mark.parametrize(
    "constrained,general",
    (
        ("three one six", "three one six"),
        ("three one six", "316"),
        ("three hundred sixteen", "three one six"),
        ("3 1 6", "three sixteen"),
        ("three one six", "tree won six"),
    ),
)
def test_show_resolves_digit_sequences_in_both_recognition_lanes(
    routing_mode: RecognitionRoutingMode,
    constrained: str,
    general: str,
) -> None:
    resolution = resolve_show_utterance(
        routing_mode=routing_mode,
        routing_generation=4,
        constrained_text=constrained,
        general_text=general,
        target_count=258,
        transient_general_safety_veto=routing_mode == "show_transient",
    )

    assert (resolution.disposition, resolution.number) == ("number", 316)
    assert not resolution.general_veto


@pytest.mark.parametrize("routing_mode", ("show_transient", "show_sticky"))
@pytest.mark.parametrize(
    "constrained,number",
    (
        ("won", 1),
        ("on twenty six", 126),
        ("to", 2),
        ("too", 2),
        ("tree", 3),
        ("for", 4),
        ("fore", 4),
        ("ate", 8),
        ("twenty to", 22),
        ("to hundred and twenty fore", 224),
        ("tree won six", 316),
    ),
)
def test_show_repairs_constrained_number_homophones(
    routing_mode: RecognitionRoutingMode,
    constrained: str,
    number: int,
) -> None:
    resolution = resolve_show_utterance(
        routing_mode=routing_mode,
        routing_generation=4,
        constrained_text=constrained,
        general_text=str(number) if routing_mode == "show_sticky" else None,
        target_count=999,
    )

    assert (resolution.disposition, resolution.number) == ("number", number)
    assert resolution.constrained_text == constrained
    assert not resolution.general_veto


@pytest.mark.parametrize(
    "constrained", ("to please", "for example", "to [unk]", "one point to", "go too sleep", "show to"),
)
def test_show_homophones_do_not_accept_partial_numbers_or_repair_controls(constrained: str) -> None:
    resolution = resolve_show_utterance(
        routing_mode="show_transient",
        routing_generation=4,
        constrained_text=constrained,
        general_text="two",
        target_count=999,
    )

    assert (resolution.disposition, resolution.number) == ("dismiss_unknown", None)
    assert resolution.constrained_text == constrained


@pytest.mark.parametrize("routing_mode", ("show_transient", "show_sticky"))
@pytest.mark.parametrize(
    "phrase,action",
    (
        ("click", PointerAction()),
        ("left click", PointerAction()),
        ("double click", PointerAction(click_count=2)),
        ("right click", PointerAction(button="right")),
        ("write click", PointerAction(button="right")),
        ("middle click", PointerAction(button="middle")),
    ),
)
def test_show_accepts_explicit_standalone_clicks(
    routing_mode: RecognitionRoutingMode,
    phrase: str,
    action: PointerAction,
) -> None:
    resolution = resolve_show_utterance(
        routing_mode=routing_mode,
        routing_generation=4,
        constrained_text=phrase,
        target_count=1,
    )

    assert (resolution.disposition, resolution.number, resolution.action) == (
        "pointer", None, action,
    )


@pytest.mark.parametrize("phrase", ("right", "double", "move", "control click"))
def test_show_does_not_treat_incomplete_pointer_forms_as_standalone_clicks(phrase: str) -> None:
    resolution = resolve_show_utterance(
        routing_mode="show_sticky",
        routing_generation=4,
        constrained_text=phrase,
        target_count=1,
    )

    assert resolution.disposition == "dismiss_unknown"


def test_show_rejects_compact_number_above_last_assigned_label() -> None:
    resolution = resolve_show_utterance(
        routing_mode="show_sticky",
        routing_generation=4,
        constrained_text="six sixteen",
        general_text="six hundred sixteen",
        target_count=500,
    )

    assert (resolution.disposition, resolution.number) == (
        "number_out_of_range",
        616,
    )


@pytest.mark.parametrize(
    ("constrained", "general", "expected"),
    (
        ("one eighty one", "one hundred eighty one", 181),
        ("three eleven", "three hundred eleven", 311),
    ),
)
def test_transient_show_accepts_matching_compact_and_standard_readings(
    constrained: str,
    general: str,
    expected: int,
) -> None:
    resolution = resolve_show_utterance(
        routing_mode="show_transient",
        routing_generation=4,
        constrained_text=constrained,
        general_text=general,
        target_count=500,
        transient_general_safety_veto=True,
    )

    assert (resolution.disposition, resolution.number) == ("number", expected)
    assert not resolution.general_veto


@pytest.mark.parametrize("routing_mode", ("show_transient", "show_sticky"))
@pytest.mark.parametrize("target_count", (None, 999))
@pytest.mark.parametrize(
    "spoken,number",
    (
        ("ten", 10),
        ("twenty", 20),
        ("one hundred", 100),
        ("two oh four", 204),
        ("to o fore", 204),
        ("two hundred four", 204),
        ("two hundred ten", 210),
    ),
)
def test_show_rejects_labels_containing_zero(
    routing_mode: RecognitionRoutingMode,
    target_count: int | None,
    spoken: str,
    number: int,
) -> None:
    resolution = resolve_show_utterance(
        routing_mode=routing_mode,
        routing_generation=4,
        constrained_text=spoken,
        general_text=spoken,
        target_count=target_count,
    )

    assert (resolution.disposition, resolution.number, resolution.reason) == (
        "number_out_of_range",
        number,
        "number_out_of_range",
    )
    assert not resolution.general_veto


@pytest.mark.parametrize(
    "target_count,spoken,expected",
    (
        (0, "one", "number_out_of_range"),
        (1, "to", "number_out_of_range"),
        (2, "to", "number"),
        (9, "eleven", "number_out_of_range"),
        (10, "eleven", "number"),
        (90, "one hundred eleven", "number_out_of_range"),
        (91, "one hundred eleven", "number"),
        (999, "one thousand three hundred twenty nine", "number"),
        (999, "one thousand three hundred thirty one", "number_out_of_range"),
    ),
)
def test_show_resolution_bounds_use_assigned_labels(
    target_count: int,
    spoken: str,
    expected: str,
) -> None:
    resolution = resolve_show_utterance(
        routing_mode="show_transient",
        routing_generation=4,
        constrained_text=spoken,
        target_count=target_count,
    )

    assert resolution.disposition == expected


@pytest.mark.parametrize(
    "kwargs,disposition,number,reason,general_veto",
    (
        (
            {"constrained_text": "five", "general_text": "five"},
            "number",
            5,
            "complete_integer",
            False,
        ),
        (
            {"constrained_text": "five", "general_text": None},
            "number",
            5,
            "complete_integer",
            False,
        ),
        (
            {"constrained_text": "one", "general_text": "one potato"},
            "number",
            1,
            "complete_integer",
            False,
        ),
        (
            {"constrained_text": "two", "general_text": "three"},
            "number",
            2,
            "complete_integer",
            False,
        ),
        (
            {"constrained_text": "to", "general_text": "three"},
            "number",
            2,
            "complete_integer",
            False,
        ),
        (
            {"constrained_text": "for", "general_text": "for example"},
            "number",
            4,
            "complete_integer",
            False,
        ),
        (
            {"constrained_text": "[unk]", "general_text": "ordinary dictation"},
            "dismiss_unknown",
            None,
            "unknown_consumed",
            False,
        ),
        (
            {"constrained_text": "show off", "general_text": "show off"},
            "turn_off",
            None,
            "show_off",
            False,
        ),
    ),
)
def test_sticky_resolution_treats_restricted_result_as_authoritative(
    kwargs: dict[str, str | None],
    disposition: str,
    number: int | None,
    reason: str,
    general_veto: bool,
) -> None:
    resolution = resolve_show_utterance(
        routing_mode="show_sticky",
        routing_generation=4,
        target_count=10,
        off_phrases=frozenset({"show off"}),
        **kwargs,
    )

    assert resolution.disposition == disposition
    assert resolution.number == number
    assert resolution.reason == reason
    assert resolution.general_veto is general_veto


def test_transient_veto_requires_matching_complete_general_evidence() -> None:
    accepted = resolve_show_utterance(
        routing_mode="show_transient",
        routing_generation=2,
        constrained_text="twenty one",
        general_text="twenty one",
        target_count=30,
        transient_general_safety_veto=True,
    )
    extra_speech = resolve_show_utterance(
        routing_mode="show_transient",
        routing_generation=2,
        constrained_text="one",
        general_text="one potato",
        target_count=30,
        transient_general_safety_veto=True,
    )
    unavailable = resolve_show_utterance(
        routing_mode="show_transient",
        routing_generation=2,
        constrained_text="one",
        general_text=None,
        target_count=30,
        transient_general_safety_veto=True,
    )

    assert (accepted.disposition, accepted.number) == ("number", 21)
    assert (extra_speech.disposition, extra_speech.reason) == (
        "dismiss_unknown",
        "general_non_numeric",
    )
    assert extra_speech.general_veto
    assert (unavailable.disposition, unavailable.reason) == (
        "dismiss_unknown",
        "general_unavailable",
    )
    assert unavailable.general_veto


def test_out_of_range_and_stale_numbers_remain_modal() -> None:
    out_of_range = resolve_show_utterance(
        routing_mode="show_sticky",
        routing_generation=7,
        constrained_text="twenty three",
        general_text="twenty three",
        target_count=20,
    )
    stale = resolve_show_utterance(
        routing_mode="show_sticky",
        routing_generation=7,
        constrained_text="one",
        general_text="one",
        current_routing_mode="normal",
        current_routing_generation=8,
    )

    assert (out_of_range.disposition, out_of_range.number) == (
        "number_out_of_range",
        23,
    )
    assert (stale.disposition, stale.reason) == ("stale_mode", "routing_changed")


@pytest.mark.parametrize(
    "routing_mode,safety_veto,expected_sources",
    (
        ("normal", False, ("general", "command_bias")),
        ("show_transient", False, ("show_number",)),
        ("show_transient", True, ("show_number",)),
        ("show_sticky", False, ("show_number",)),
    ),
)
def test_mode_aware_manager_admits_only_the_selected_route(
    routing_mode: RecognitionRoutingMode,
    safety_veto: bool,
    expected_sources: tuple[str, ...],
) -> None:
    adapters = {
        "general": FakeAdapter(AdapterFinalResult("success", text="five")),
        "command_bias": FakeAdapter(AdapterFinalResult("success", text="five")),
        "show_number": FakeAdapter(AdapterFinalResult("success", text="five")),
    }
    manager = _manager(adapters, safety_veto=safety_veto)
    manager.start()
    try:
        utterance_id = f"route:{routing_mode}:{safety_veto}"
        ticket = manager.begin_utterance(
            speech_start(utterance_id),
            routing_mode=routing_mode,
            routing_generation=9,
        )
        pcm = b"\0\0" * 8
        admission = manager.admit_frame(speech_frame(utterance_id, pcm, 1))
        manager.finalize_utterance(recognition_speech_end(utterance_id, pcm))
        outcome = cast(StreamingRecognitionOutcome, require_outcome(ticket))

        assert tuple(source for source, _ in admission.results) == expected_sources
        assert tuple(source.source for source in outcome.sources) == expected_sources
        assert tuple(profile.source for profile in ticket.source_profiles) == expected_sources
        assert ticket.routing_mode == routing_mode
        assert ticket.routing_generation == 9
        assert ticket.regular_fallback_allowed is (
            routing_mode not in {"show_transient", "show_sticky"}
        )
        assert not ticket.transient_general_safety_veto
        for source, adapter in adapters.items():
            assert bool(adapter.accepted) is (source in expected_sources)
    finally:
        assert manager.stop(time.monotonic() + 1)


def test_normal_bias_off_still_configures_show_without_a_three_lane_utterance() -> None:
    general_adapter = FakeAdapter(AdapterFinalResult("success", text="dictation"))
    show_adapter = FakeAdapter(AdapterFinalResult("success", text="one"))
    general = StreamingRecognitionManager(general_adapter, profile("general"))
    show = StreamingRecognitionManager(show_adapter, profile("show_number"))
    manager = ModeAwareStreamingRecognitionManager(
        (general, show),
        bias_vocabulary_mode="off",
    )
    manager.start()
    try:
        assert manager.configured_sources == ("general", "show_number")
        ticket = manager.begin_utterance(
            speech_start("bias-off"),
            routing_mode="normal",
            routing_generation=0,
        )
        pcm = b"\0\0" * 8
        manager.accept_frame(speech_frame("bias-off", pcm, 1))
        manager.finalize_utterance(recognition_speech_end("bias-off", pcm))
        outcome = cast(StreamingRecognitionOutcome, require_outcome(ticket))
        assert tuple(source.source for source in outcome.sources) == ("general",)
        assert general_adapter.accepted and not show_adapter.accepted
    finally:
        assert manager.stop(time.monotonic() + 1)


def test_vosk_fixed_grammar_accepts_show_number_but_not_general() -> None:
    calls: list[tuple[object, ...]] = []

    class _Recognizer:
        def SetWords(self, enabled: bool) -> None:
            del enabled

        def SetPartialWords(self, enabled: bool) -> None:
            del enabled

        def SetMaxAlternatives(self, maximum: int) -> None:
            del maximum

        def Reset(self) -> None:
            return

    def constructor(*args: object) -> _Recognizer:
        calls.append(args)
        return _Recognizer()

    adapter = VoskStreamingAdapter(
        object(),
        16000,
        grammar=("one", "[unk]"),
        recognizer_constructor=constructor,
    )
    with pytest.raises(ValueError, match="show_number"):
        adapter.start_utterance(RecognizerProfile(source="general"))
    adapter.start_utterance(RecognizerProfile(source="show_number"))
    adapter.abort_utterance()
    assert len(calls) == 1 and len(calls[0]) == 3


def test_session_consumes_a_sticky_number_before_arbitration_or_execution() -> None:
    session, backend = _show_session("sticky", specs=())
    event = speech_end("sticky-number")

    outcome = session.process_speech_end(
        event,
        _modal_ticket(
            event.utterance_id,
            "show_sticky",
            general_text="five",
            constrained_text="five",
        ),
    )

    events = drain_events(session)
    resolved = _one(events, ShowRecognitionResolved)
    assert outcome.status == "success"
    assert (resolved.disposition, resolved.number) == ("number_refused", 5)
    assert not any(isinstance(value, CommandMatched | PlanExecuted) for value in events)
    assert backend.ops == [] and backend.plans == []


@pytest.mark.parametrize("general_text", ("copy", "scroll down", "ordinary dictation"))
def test_sticky_unknown_is_consumed_without_general_fallback(
    general_text: str,
) -> None:
    specs = (
        *load_pack_file(SHOW_PACK).specs,
        *load_pack_file("config/commands/core.editing.yaml").specs,
    )
    session, backend = _show_session("sticky", specs=specs)
    event = speech_end("sticky-unknown")

    outcome = session.process_speech_end(
        event,
        _modal_ticket(
            event.utterance_id,
            "show_sticky",
            general_text=general_text,
            constrained_text="[unk]",
        ),
    )

    resolved = _one(drain_events(session), ShowRecognitionResolved)
    assert outcome.text == "[unk]"
    assert outcome.status == "success"
    assert (resolved.disposition, resolved.reason, resolved.general_veto) == (
        "dismiss_unknown",
        "unknown_consumed",
        False,
    )
    assert backend.ops == [] and backend.plans == []


@pytest.mark.parametrize(
    "constrained_text,expected_mode",
    (("show on", "sticky"), ("show", "off")),
)
def test_sticky_reentry_controls_execute_from_the_restricted_lane(
    constrained_text: str,
    expected_mode: ShowMode,
) -> None:
    specs = load_pack_file(SHOW_PACK).specs
    session, _backend = _show_session("sticky", specs=specs)
    event = speech_end(f"sticky-reentry:{constrained_text}")

    outcome = session.process_speech_end(
        event,
        _modal_ticket(
            event.utterance_id,
            "show_sticky",
            general_text=None,
            constrained_text=constrained_text,
        ),
    )

    events = drain_events(session)
    changed = _one(events, ShowModeChanged)
    assert outcome.status == "success"
    assert changed.mode == expected_mode
    assert not any(isinstance(value, ShowRecognitionResolved) for value in events)
    assert any(isinstance(value, CommandMatched) for value in events)


@pytest.mark.parametrize("constrained_text", ("show [unk]", "[unk]"))
def test_transient_unknowns_are_swallowed_and_exit_without_command_matching(
    constrained_text: str,
) -> None:
    specs = load_pack_file(SHOW_PACK).specs
    session, backend = _show_session("transient", specs=specs)
    event = speech_end(f"transient-unknown:{constrained_text}")

    outcome = session.process_speech_end(
        event,
        _modal_ticket(
            event.utterance_id,
            "show_transient",
            general_text=None,
            constrained_text=constrained_text,
        ),
    )

    events = drain_events(session)
    resolved = _one(events, ShowRecognitionResolved)
    changed = _one(events, ShowModeChanged)
    assert outcome.status == "success"
    assert (resolved.disposition, resolved.reason) == (
        "dismiss_unknown",
        "unknown_consumed",
    )
    assert (changed.mode, changed.reason) == ("off", "transient_unknown")
    assert not any(isinstance(value, CommandMatched | PlanExecuted) for value in events)
    assert backend.ops == [] and backend.plans == []


def test_show_resolution_event_formats_and_projects_exact_evidence() -> None:
    event = ShowRecognitionResolved(
        "show-event",
        "fall_through",
        "general_non_numeric",
        "show_sticky",
        12,
        number=1,
        constrained_text="one",
        general_veto=True,
    )

    rendered = _format_event(event)
    projected = project_runtime_event(event)[0]
    assert "show-recognition-resolved" in rendered
    assert "constrained_text='one'" in rendered
    assert "general_veto=true" in rendered
    assert projected.code == "routing.show_recognition"
    assert projected.field("routing_generation") == "12"
    assert projected.field("constrained_text") == "one"


def test_shipped_transient_topology_is_constrained_only() -> None:
    assert SHIPPED_TRANSIENT_SHOW_TOPOLOGY == "constrained_only"


@pytest.mark.parametrize("general", [None, "", "three one seven", "ordinary dictation", "show off"])
def test_one_shot_show_does_not_require_general_approval(general: str | None) -> None:
    resolution = resolve_show_utterance(
        routing_mode="show_transient", routing_generation=4,
        constrained_text="three one six", general_text=general, target_count=258,
    )
    assert (resolution.disposition, resolution.number) == ("number", 316)
    assert not resolution.general_veto


def _manager(
    adapters: dict[str, FakeAdapter],
    *,
    safety_veto: bool,
) -> ModeAwareStreamingRecognitionManager:
    general = StreamingRecognitionManager(adapters["general"], profile("general"))
    bias = StreamingRecognitionManager(
        adapters["command_bias"],
        profile("command_bias"),
        bias_vocabulary_mode="command",
        fixed_bias_words=("five", "[unk]"),
        overflow_status="source_overloaded",
    )
    show = StreamingRecognitionManager(
        adapters["show_number"],
        profile("show_number"),
        overflow_status="source_overloaded",
    )
    return ModeAwareStreamingRecognitionManager(
        (general, bias, show),
        bias_vocabulary_mode="command",
        transient_general_safety_veto=safety_veto,
    )


def _modal_ticket(
    utterance_id: str,
    routing_mode: RecognitionRoutingMode,
    *,
    general_text: str | None,
    constrained_text: str,
) -> RecognitionTicket:
    profiles = (
        *((RecognizerProfile(source="general"),) if general_text is not None else ()),
        RecognizerProfile(source="show_number"),
    )
    ticket = RecognitionTicket(
        utterance_id,
        profiles,
        routing_mode=routing_mode,
        routing_generation=0,
        transient_general_safety_veto=False,
    )
    source_outcomes = []
    candidates: list[RecognitionCandidate] = []
    for profile_value, text in (
        *((((profiles[0], general_text),)) if general_text is not None else ()),
        ((profiles[-1], constrained_text)),
    ):
        assert text is not None
        outcome = successful_recognition_outcome(
            utterance_id,
            profile_value,
            text,
        )
        source_outcomes.extend(outcome.sources)
        candidates.extend(outcome.candidates)
    ticket.complete(
        StreamingRecognitionOutcome(
            utterance_id,
            tuple(source_outcomes),
            tuple(candidates),
        )
    )
    return ticket


def _show_session(
    mode: ShowMode,
    *,
    specs: tuple[object, ...],
) -> tuple[CommandSession, DryRunBackend]:
    backend = DryRunBackend()
    state = StateStore(
        initial_state=StateSnapshot(
            voice_muffin=VoiceMuffinContext(show_mode=mode),
        )
    )
    session = CommandSession(
        make_config(),
        cast(tuple, specs),
        backend,
        state_store=state,
        show_controller=_AcceptingShowController(),
    )
    return session, backend


class _AcceptingShowController:
    def request_transition(
        self,
        request: ShowTransitionRequest,
    ) -> ShowTransitionResult:
        decision = resolve_show_transition(
            request.current_mode,
            request.requested,
            lifecycle=request.lifecycle,
            cause=request.cause,
        )
        if decision.action == "refuse":
            assert decision.refusal_reason is not None
            return ShowTransitionResult.refused(decision.refusal_reason)
        if decision.action == "continue_cleanup":
            return ShowTransitionResult.silent()
        assert decision.mode is not None and decision.reason is not None
        return ShowTransitionResult.changed(decision.mode, decision.reason)


def _one(events: list[RuntimeEvent], event_type: type[object]) -> object:
    selected = [event for event in events if isinstance(event, event_type)]
    assert len(selected) == 1
    return selected[0]


def _show_resolution(
    text: str,
    *,
    routing_mode: str = "show_sticky",
    general_text: str | None = None,
    veto: bool = False,
) -> ShowUtteranceResolution:
    return resolve_show_utterance(
        routing_mode=routing_mode,
        routing_generation=0,
        constrained_text=text,
        general_text=general_text,
        target_count=SHOW_MAX_TARGETS_LIMIT,
        transient_general_safety_veto=veto,
        catalog=load_config().number_catalog,
    )


@pytest.mark.parametrize(
    ("phrase", "kind", "button", "count", "modifiers"),
    [
        ("three", "click", "left", 1, ()),
        ("click three", "click", "left", 1, ()),
        ("left three", "click", "left", 1, ()),
        ("left click three", "click", "left", 1, ()),
        ("double three", "click", "left", 2, ()),
        ("double click three", "click", "left", 2, ()),
        ("right three", "click", "right", 1, ()),
        ("right click three", "click", "right", 1, ()),
        ("write three", "click", "right", 1, ()),
        ("write click three", "click", "right", 1, ()),
        ("middle three", "click", "middle", 1, ()),
        ("middle click three", "click", "middle", 1, ()),
        ("move three", "move", "left", 1, ()),
        ("control click three", "click", "left", 1, ("ctrl",)),
        ("shift alt double click three", "click", "left", 2, ("alt", "shift")),
    ],
)
def test_show_accepts_a_spoken_pointer_verb_before_the_number(
    phrase, kind, button, count, modifiers,
) -> None:
    resolution = _show_resolution(phrase)
    assert resolution.disposition == "number"
    assert resolution.number == 3
    assert resolution.action == PointerAction(kind, button, count, modifiers)


@pytest.mark.parametrize("verb", ["double", "left", "right", "write", "middle"])
def test_show_never_penalizes_a_redundant_click(verb) -> None:
    assert _show_resolution(f"{verb} click three").action == _show_resolution(f"{verb} three").action


def test_show_pointer_verbs_apply_to_multi_word_numbers() -> None:
    resolution = _show_resolution("right click one hundred fifty one")
    assert (resolution.disposition, resolution.number) == ("number", 151)
    assert resolution.action == PointerAction(button="right")


def test_a_bare_number_still_means_a_plain_left_click() -> None:
    assert _show_resolution("three").action == DEFAULT_POINTER_ACTION


@pytest.mark.parametrize(
    ("phrase", "reason"),
    [
        ("control three", "modifier_requires_click"),
        ("control control click three", "repeated_modifier"),
        ("double", "unknown_consumed"),
    ],
)
def test_show_dismisses_a_malformed_or_unaddressed_pointer_phrase(phrase, reason) -> None:
    resolution = _show_resolution(phrase)
    assert resolution.disposition == "dismiss_unknown"
    assert resolution.reason == reason
    assert resolution.number is None


def test_show_grammar_carries_the_shared_pointer_vocabulary() -> None:
    grammar = set(
        build_show_number_grammar(
            load_config().number_catalog,
            maximum=show_target_numbers(SHOW_MAX_TARGETS_LIMIT)[-1],
        )
    )
    assert OVERLAY_ACTION_VOCABULARY <= grammar


def test_the_general_veto_must_agree_on_the_pointer_effect() -> None:
    agreed = _show_resolution(
        "right click three",
        routing_mode="show_transient",
        general_text="right click three",
        veto=True,
    )
    assert agreed.disposition == "number"
    assert agreed.action == PointerAction(button="right")

    # The veto guards the effect, not only the target it lands on.
    disagreed = _show_resolution(
        "right click three",
        routing_mode="show_transient",
        general_text="double click three",
        veto=True,
    )
    assert disagreed.disposition == "dismiss_unknown"
    assert disagreed.reason == "general_action_mismatch"
    assert disagreed.number == 3
    assert disagreed.action == PointerAction(button="right")


def test_the_general_veto_still_rejects_a_different_number() -> None:
    resolution = _show_resolution(
        "right click three",
        routing_mode="show_transient",
        general_text="right click four",
        veto=True,
    )
    assert resolution.disposition == "dismiss_unknown"
    assert resolution.reason == "general_number_mismatch"
