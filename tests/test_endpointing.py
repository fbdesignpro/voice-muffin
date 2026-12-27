# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

import pytest

from voice_muffin.audio.endpointing import EndpointDetector
from voice_muffin.core.events import (
    AudioChunk,
    AudioFormat,
    HangoverStarted,
    SpeechEnd,
    SpeechFrame,
    SpeechStart,
)


class FakeVad:
    def __init__(self, decisions: list[bool]) -> None:
        self.decisions = decisions
        self.index = 0

    def is_speech(self, pcm: bytes, sample_rate: int) -> bool:
        value = self.decisions[self.index]
        self.index += 1
        return value


def make_chunk(sequence: int, audio_format: AudioFormat | None = None) -> AudioChunk:
    chunk_format = audio_format or AudioFormat(sample_rate=16000, channels=1, sample_width_bytes=2)
    return AudioChunk(
        pcm=b"\x00\x00" * 320,
        format=chunk_format,
        timestamp_monotonic=(sequence - 1) * 0.02,
        sequence=sequence,
    )


def collect_events(detector: EndpointDetector, frame_count: int) -> list[object]:
    events: list[object] = []
    for sequence in range(1, frame_count + 1):
        events.extend(detector.accept(make_chunk(sequence)))
    final_event = detector.finish()
    if final_event is not None:
        events.append(final_event)
    return events


def test_silence_only_emits_no_utterance() -> None:
    detector = EndpointDetector(vad=FakeVad([False] * 10))

    events = collect_events(detector, 10)

    assert events == []


def test_speech_shorter_than_minimum_is_ignored() -> None:
    detector = EndpointDetector(
        frame_ms=20,
        min_speech_ms=60,
        pre_roll_ms=40,
        vad=FakeVad([True, True, False, False]),
    )

    events = collect_events(detector, 4)

    assert events == []


def test_enough_speech_and_silence_emits_one_speech_end() -> None:
    detector = EndpointDetector(
        frame_ms=20,
        min_speech_ms=40,
        end_silence_ms=40,
        pre_roll_ms=40,
        vad=FakeVad([False, True, True, True, False, False]),
    )

    events = collect_events(detector, 6)

    starts = [event for event in events if isinstance(event, SpeechStart)]
    ends = [event for event in events if isinstance(event, SpeechEnd)]
    assert len(starts) == 1
    assert len(ends) == 1
    assert ends[0].reason == "end_silence"
    assert ends[0].utterance_id == "utt_0001"
    frames = [event for event in events if isinstance(event, SpeechFrame)]
    assert [frame.is_pre_roll for frame in frames] == [True, True, False, False, False]


def test_utterance_over_max_duration_force_closes() -> None:
    detector = EndpointDetector(
        frame_ms=20,
        min_speech_ms=20,
        end_silence_ms=1000,
        max_utterance_ms=80,
        pre_roll_ms=20,
        vad=FakeVad([True, True, True, True]),
    )

    events = collect_events(detector, 4)

    ends = [event for event in events if isinstance(event, SpeechEnd)]
    assert len(ends) == 1
    assert ends[0].reason == "max_utterance"


def test_speech_end_pcm_includes_pre_roll() -> None:
    detector = EndpointDetector(
        frame_ms=20,
        min_speech_ms=40,
        end_silence_ms=40,
        pre_roll_ms=60,
        vad=FakeVad([False, True, True, False, False]),
    )

    events = collect_events(detector, 5)

    end = next(event for event in events if isinstance(event, SpeechEnd))
    frames = [event for event in events if isinstance(event, SpeechFrame)]
    assert len(end.pcm) == 5 * 640
    assert end.pcm == b"".join(frame.chunk.pcm for frame in frames)


def test_endpointing_rejects_format_changes_on_the_canonical_timeline() -> None:
    detector = EndpointDetector(vad=FakeVad([True, True]))
    changed = AudioFormat(16000, 1, 2, sample_format="different_pcm")

    detector.accept(make_chunk(1))
    with pytest.raises(ValueError, match="frozen audio format"):
        detector.accept(make_chunk(2, changed))


def test_each_new_trailing_silence_run_emits_hangover_started() -> None:
    detector = EndpointDetector(
        frame_ms=20,
        min_speech_ms=20,
        end_silence_ms=1000,
        pre_roll_ms=20,
        vad=FakeVad([True, False, False, True, False]),
    )

    events = collect_events(detector, 5)
    hangovers = [event for event in events if isinstance(event, HangoverStarted)]

    assert hangovers == [
        HangoverStarted("utt_0001", 0.02),
        HangoverStarted("utt_0001", 0.08),
    ]
