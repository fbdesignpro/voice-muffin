# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import time
from pathlib import Path

from voice_muffin.core.config import load_config
from voice_muffin.core.events import SpeechEnd, SpeechFrame, SpeechStart
from voice_muffin.devtools.replay_session import LedgerPrinter, PacedWavSource
from voice_muffin.runtime.events import UtteranceOutcome, UtteranceTimingLedger

_FIXTURE = Path("tests/fixtures/audio/voice-muffin.wav")


def test_paced_source_endpoints_speech_with_live_monotonic_stamps() -> None:
    source = PacedWavSource(_FIXTURE, load_config(), speed=50.0)

    started = time.monotonic()
    source.start()
    events = list(source)
    finished = time.monotonic()

    kinds = [type(event) for event in events]
    assert kinds[0] is SpeechStart
    assert SpeechFrame in kinds
    end = events[-1]
    assert isinstance(end, SpeechEnd)
    # Appended silence ends the phrase the way live capture would.
    assert end.reason == "end_silence"
    # Stamps are the replay's own clock readings, not offsets into the file,
    # so ledger waypoints measured against them keep their meaning.
    assert started <= end.ended_at_monotonic <= finished


def test_stopped_source_releases_no_further_audio() -> None:
    source = PacedWavSource(_FIXTURE, load_config(), speed=0.1)
    source.start()
    source.stop()

    started = time.monotonic()
    assert list(source) == []
    assert time.monotonic() - started < 1.0


def test_printer_places_each_ledger_under_its_outcome() -> None:
    lines: list[str] = []
    printer = LedgerPrinter(fields=True, write=lines.append)

    printer.handle(
        UtteranceTimingLedger(
            "utt_0001",
            "plain_dictation",
            transaction_start_ms=2.0,
            execution_start_ms=40.0,
            terminal_ms=45.0,
            unattributed_ms=3.0,
        )
    )
    assert lines == []
    printer.handle(UtteranceOutcome("utt_0001", "hello", "success", "snapshot"))

    assert lines[0] == "utt_0001 success 'hello'"
    assert lines[1].startswith("  endpoint→text ")
    assert lines[2].startswith("  utt_0001 timing_ledger route=plain_dictation ")
    assert len(lines) == 3
