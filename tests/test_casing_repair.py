# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import time
from typing import Any

import pytest

from tests.m18_helpers import render_case
from voice_muffin.audio.spans import CanonicalUtteranceAudio, SampleSpan
from voice_muffin.commands.model import (
    Chord,
    CommandSpec,
    KeyStep,
    SlotSpec,
)
from voice_muffin.commands.resolver import CommandResolver
from voice_muffin.context.model import ContextSnapshot
from voice_muffin.core.config import CasingRepairConfig
from voice_muffin.core.events import (
    AudioChunk,
    AudioFormat,
    SpeechEnd,
    SpeechFrame,
    SpeechStart,
)
from voice_muffin.recognition.casing import (
    CasingLexicon,
    CasingRepair,
    build_casing_repair,
    casing_lexicon_from_data,
    emits_caseless_text,
    load_default_casing_lexicon,
)
from voice_muffin.recognition.model import (
    AdapterFinalResult,
    AdapterTiming,
    CandidateTiming,
    RecognitionCandidate,
    RecognitionOption,
    RecognitionTicket,
    RecognizerProfile,
    RecognizerSourceCapabilities,
    TimedWord,
)
from voice_muffin.recognition.payload import resolve_payload_boundary
from voice_muffin.recognition.streaming import StreamingRecognitionManager
from voice_muffin.transcription.model import TextInsertionProposal

FORMAT = AudioFormat(16000, 1, 2)
PROFILE = RecognizerProfile()


def lexicon(**entries: str) -> CasingLexicon:
    return casing_lexicon_from_data(
        {
            "schema_version": 1,
            "locale": "en-US",
            "entries": dict(entries) or {"i": "I"},
        }
    )


def repair(**entries: str) -> CasingRepair:
    return CasingRepair(lexicon(**entries))


# --- lexicon loading and validation ------------------------------------------


def test_shipped_baseline_recases_the_pronoun_but_not_ambiguous_month_names() -> None:
    shipped = load_default_casing_lexicon()

    assert shipped.schema_version == 1
    assert shipped.locale == "en-US"
    assert shipped.display_form("i") == "I"
    assert shipped.display_form("i'm") == "I'm"
    assert shipped.display_form("monday") == "Monday"
    assert shipped.display_form("december") == "December"
    for homograph in ("may", "march", "august"):
        assert shipped.display_form(homograph) is None


def test_shipped_baseline_entries_can_only_change_case() -> None:
    shipped = load_default_casing_lexicon()

    for key, value in shipped.entries.items():
        assert value.casefold() == key
        assert len(value) == len(key)


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (
            {"schema_version": 2, "locale": "en-US", "entries": {}},
            "schema_version must be 1",
        ),
        (
            {"schema_version": 1, "locale": "en-US", "entries": {"two words": "Two Words"}},
            "one whitespace-free token",
        ),
        (
            {"schema_version": 1, "locale": "en-US", "entries": {"mc": "Mc Donald"}},
            "one whitespace-free token",
        ),
        (
            {"schema_version": 1, "locale": "en-US", "entries": {"I": "I"}},
            "must equal its own casefold",
        ),
        (
            {"schema_version": 1, "locale": "en-US", "entries": {"cat": "Dog"}},
            "may only change case",
        ),
        (
            {"schema_version": 1, "locale": "en-US", "entries": {"fi": "ﬁ"}},
            "preserve character count",
        ),
        (
            {"schema_version": 1, "locale": "en-US", "entries": {"[unk]": "[unk]"}},
            "unknown-word token must never be recased",
        ),
        (
            {"schema_version": 1, "entries": {}},
            "missing casing-lexicon key",
        ),
        (
            {"schema_version": 1, "locale": "en-US", "entries": {}, "extra": 1},
            "unknown casing-lexicon key",
        ),
    ],
)
def test_malformed_lexicons_fail_closed(raw: dict[str, Any], message: str) -> None:
    with pytest.raises((ValueError, TypeError), match=message):
        casing_lexicon_from_data(raw)


def test_empty_entries_are_valid_and_repair_nothing() -> None:
    empty = casing_lexicon_from_data(
        {"schema_version": 1, "locale": "en-US", "entries": {}}
    )

    assert CasingRepair(empty).repair_text("i went home") == ("i went home", 0)


def test_the_unknown_token_is_never_recased() -> None:
    assert lexicon(i="I").display_form("[unk]") is None
    assert repair(i="I").repair_text("hello [unk] i") == ("hello [unk] I", 1)


# --- pure repair ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected", "count"),
    [
        ("i went to mcdonald's on monday", "I went to McDonald's on Monday", 3),
        ("i'm here", "I'm here", 1),
        ("may i go", "may I go", 1),
        ("nothing to repair", "nothing to repair", 0),
        ("I already cased", "I already cased", 0),
    ],
)
def test_repair_restores_intrinsic_casing(text: str, expected: str, count: int) -> None:
    repaired, changed = repair(
        i="I",
        **{"i'm": "I'm", "mcdonald's": "McDonald's"},
        monday="Monday",
    ).repair_text(text)

    assert repaired == expected
    assert changed == count


def test_repair_is_idempotent() -> None:
    engine = repair(i="I")
    once, _ = engine.repair_text("i think")

    assert engine.repair_text(once) == ("I think", 0)


def test_repair_preserves_token_count_and_alternatives() -> None:
    result = repair(i="I", monday="Monday").repair(
        "i left on monday",
        alternatives=("i left on sunday", "i left"),
    )

    assert result.text == "I left on Monday"
    assert result.repaired_tokens == 2
    assert result.alternatives == ("I left on sunday", "I left")
    assert len(result.text.split(" ")) == 4


def test_repair_rewrites_display_text_but_keeps_normalized_tokens_and_spans() -> None:
    timing = AdapterTiming(
        sample_rate=16000,
        words=(
            TimedWord("i", "i", SampleSpan(0, 100), 0.9),
            TimedWord("left", "left", SampleSpan(120, 220)),
        ),
        complete=True,
    )

    repaired = repair(i="I").repair_timing(timing, "I left")

    assert isinstance(repaired, AdapterTiming)
    assert tuple(word.text for word in repaired.words) == ("I", "left")
    assert tuple(word.normalized_token for word in repaired.words) == ("i", "left")
    assert tuple(word.span for word in repaired.words) == (
        SampleSpan(0, 100),
        SampleSpan(120, 220),
    )
    assert repaired.words[0].confidence == 0.9


def test_misaligned_or_unavailable_timing_passes_through_untouched() -> None:
    engine = repair(i="I")
    unavailable = AdapterTiming(
        sample_rate=16000,
        words=(),
        complete=False,
        unavailable_reason="missing_word_results",
    )
    mismatched = AdapterTiming(
        sample_rate=16000,
        words=(TimedWord("other", "other", SampleSpan(0, 100)),),
        complete=True,
    )

    assert engine.repair_timing(unavailable, "I left") is unavailable
    assert engine.repair_timing(mismatched, "I left") is mismatched
    assert engine.repair_timing(None, "I left") is None


def test_repair_rejects_non_canonical_text() -> None:
    with pytest.raises(ValueError, match="canonical recognition text"):
        repair(i="I").repair_text("  i  went ")


# --- capability gating ---------------------------------------------------------


def test_only_a_positive_declaration_opts_out_of_repair() -> None:
    caseless = RecognizerSourceCapabilities(True, True, True, True, emits_cased_text=False)
    cased = RecognizerSourceCapabilities(True, True, True, True, emits_cased_text=True)

    assert emits_caseless_text(caseless)
    assert not emits_caseless_text(cased)
    assert emits_caseless_text(None)


def test_build_casing_repair_honours_the_enabled_flag() -> None:
    assert build_casing_repair(lexicon(i="I"), enabled=False) is None
    assert build_casing_repair(None, enabled=True) is None
    assert isinstance(build_casing_repair(lexicon(i="I"), enabled=True), CasingRepair)


def test_disabled_config_builds_no_repair() -> None:
    config = CasingRepairConfig(enabled=False)

    assert build_casing_repair(lexicon(i="I"), enabled=config.enabled) is None


# --- immediate lane integration ------------------------------------------------


def test_published_candidate_carries_repaired_text_alternatives_and_timing() -> None:
    timing = AdapterTiming(
        sample_rate=16000,
        words=(
            TimedWord("i", "i", SampleSpan(0, 100)),
            TimedWord("won", "won", SampleSpan(120, 220)),
        ),
        complete=True,
    )
    adapter = CaselessAdapter(
        AdapterFinalResult(
            "success",
            text="i won",
            alternatives=("i one",),
            timing=timing,
            model_options=(
                RecognitionOption("i won", 12.5),
                RecognitionOption("i one", 10.25),
            ),
        )
    )
    manager = make_manager(adapter, casing_repair=repair(i="I"))

    outcome = require_outcome(stream_utterance(manager, "utt", (b"\0\0" * 500,)))

    candidate = outcome.candidates[0]
    assert candidate.text == "I won"
    assert candidate.tokens == ("I", "won")
    assert candidate.alternatives == ("I one",)
    assert candidate.model_options == (
        RecognitionOption("I won", 12.5),
        RecognitionOption("I one", 10.25),
    )
    assert candidate.timing is not None
    assert candidate.timing.complete
    assert tuple(word.text for word in candidate.timing.words) == ("I", "won")
    assert tuple(word.normalized_token for word in candidate.timing.words) == ("i", "won")
    assert outcome.sources[0].casing_repairs == 1


def test_a_cased_adapter_is_never_recased() -> None:
    adapter = CasedAdapter(AdapterFinalResult("success", text="i.e. a stylized name"))
    manager = make_manager(adapter, casing_repair=repair(i="I"))

    outcome = require_outcome(stream_utterance(manager, "utt", (b"\0\0" * 500,)))

    assert outcome.candidates[0].text == "i.e. a stylized name"
    assert outcome.sources[0].casing_repairs == 0


def test_no_configured_repair_leaves_text_untouched() -> None:
    adapter = CaselessAdapter(AdapterFinalResult("success", text="i won"))
    manager = make_manager(adapter)

    outcome = require_outcome(stream_utterance(manager, "utt", (b"\0\0" * 500,)))

    assert outcome.candidates[0].text == "i won"
    assert outcome.sources[0].casing_repairs == 0


def test_repair_never_breaks_timing_alignment() -> None:
    timing = AdapterTiming(
        sample_rate=16000,
        words=(TimedWord("i", "i", SampleSpan(0, 100)),),
        complete=True,
    )
    adapter = CaselessAdapter(
        AdapterFinalResult("success", text="i", timing=timing)
    )
    manager = make_manager(adapter, casing_repair=repair(i="I"))

    outcome = require_outcome(stream_utterance(manager, "utt", (b"\0\0" * 500,)))

    candidate = outcome.candidates[0]
    assert candidate.timing is not None
    assert candidate.timing.complete
    assert candidate.timing.unavailable_reason is None


# --- downstream consumers ------------------------------------------------------


def test_commands_still_resolve_from_repaired_candidate_text() -> None:
    spec = CommandSpec(
        id="press_space",
        spoken_patterns=("i press space",),
        slots={},
        steps=(KeyStep(Chord("space")),),
    )
    candidate = RecognitionCandidate(
        source="general",
        text="I press space",
        tokens=("I", "press", "space"),
        candidate_id="utt:general",
        utterance_id="utt",
    )

    resolution = CommandResolver((spec,)).resolve(
        candidate.text,
        "utt",
        ContextSnapshot(snapshot_id="ctx", utterance_id="utt"),
    )

    assert resolution.command is not None
    assert resolution.command.id == "press_space"


def test_explicit_payload_boundary_survives_repaired_timing() -> None:
    spec = CommandSpec(
        id="dictate",
        spoken_patterns=("type <dictation>",),
        slots={"dictation": SlotSpec("dictation", "dictation")},
        steps=(KeyStep(Chord("space")),),
    )
    words = (
        TimedWord("type", "type", SampleSpan(0, 100)),
        TimedWord("I", "i", SampleSpan(1000, 1200)),
        TimedWord("won", "won", SampleSpan(1300, 1500)),
    )
    candidate = RecognitionCandidate(
        source="general",
        text="type I won",
        tokens=("type", "I", "won"),
        candidate_id="utt:general",
        utterance_id="utt",
        timing=CandidateTiming("utt", "general", 1000, words, True),
    )
    resolution = CommandResolver((spec,)).resolve_program(
        candidate,
        "utt",
        ContextSnapshot(snapshot_id="ctx", utterance_id="utt"),
    )
    assert resolution.program is not None
    audio = CanonicalUtteranceAudio("utt", AudioFormat(1000, 1, 2), b"\0\0" * 2000, 2000)

    result = resolve_payload_boundary(resolution.program, audio, lead_in_ms=80)

    assert result.valid
    assert result.payload_start_sample == 1000


# --- renderer interplay --------------------------------------------------------


@pytest.mark.parametrize(
    ("payload", "directive_ids", "expected"),
    [
        ("I won", (), "I won"),
        # caps_off restores normal casing rather than forcing
        # lowercase, so a repaired pronoun survives it.
        ("I won", ("caps_off",), "I won"),
        ("I won", ("all_caps_on",), "I WON"),
        ("we won", (), "We won"),
    ],
)
def test_renderer_directives_still_win_over_repaired_text(
    payload: str,
    directive_ids: tuple[str, ...],
    expected: str,
) -> None:
    case = render_case(payload, directive_ids=directive_ids)

    assert isinstance(case.result, TextInsertionProposal)
    assert case.result.rendered_text == expected


def test_sentence_capitalization_is_idempotent_over_repaired_text() -> None:
    document_edge = render_case("I think so")
    mid_sentence = render_case(
        "I think so",
        left_text="he said",
        left_edge="contiguous",
    )

    assert isinstance(document_edge.result, TextInsertionProposal)
    assert isinstance(mid_sentence.result, TextInsertionProposal)
    assert document_edge.result.rendered_text == "I think so"
    assert mid_sentence.result.rendered_text == " I think so"


# --- helpers -------------------------------------------------------------------


class CaselessAdapter:
    capabilities = RecognizerSourceCapabilities(
        True,
        True,
        True,
        True,
        emits_cased_text=False,
    )

    def __init__(self, result: AdapterFinalResult) -> None:
        self.result = result

    def start_utterance(self, profile: RecognizerProfile) -> None:
        del profile

    def accept_audio(self, pcm: bytes) -> None:
        del pcm

    def finish_utterance(self) -> AdapterFinalResult:
        return self.result

    def abort_utterance(self) -> None:
        return None

    def close(self) -> None:
        return None


class CasedAdapter(CaselessAdapter):
    capabilities = RecognizerSourceCapabilities(
        True,
        True,
        True,
        True,
        emits_cased_text=True,
    )


def make_manager(adapter: Any, **kwargs: Any) -> StreamingRecognitionManager:
    manager = StreamingRecognitionManager(adapter, PROFILE, **kwargs)
    manager.start()
    return manager


def stream_utterance(
    manager: StreamingRecognitionManager,
    utterance_id: str,
    chunks: tuple[bytes, ...],
) -> RecognitionTicket:
    ticket = manager.begin_utterance(
        SpeechStart(utterance_id, time.monotonic(), 0)
    )
    for sequence, pcm in enumerate(chunks):
        manager.accept_frame(
            SpeechFrame(
                utterance_id,
                AudioChunk(pcm, FORMAT, time.monotonic(), sequence),
                True,
            )
        )
    now = time.monotonic()
    manager.finalize_utterance(
        SpeechEnd(
            utterance_id,
            now - 0.1,
            now,
            b"".join(chunks),
            FORMAT,
            "end_silence",
        )
    )
    return ticket


def require_outcome(ticket: RecognitionTicket) -> Any:
    outcome = ticket.wait(timeout=2)
    assert outcome is not None
    return outcome
