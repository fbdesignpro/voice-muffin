# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Replay a recorded stream through the real session and print timing ledgers.

The WAV is fed at its recorded pace through the production endpoint detector,
the configured recognition and quality managers, and a dry-run backend, so the
ledger measures the same pipeline as live use without the microphone, the GUI,
or the Windows backend. It never sends input to any application.
"""

from __future__ import annotations

import queue
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import typer

from voice_muffin.audio.endpointing import EndpointDetector
from voice_muffin.audio.replay import validate_replay_format
from voice_muffin.audio.wav_io import read_wav, split_pcm_frames
from voice_muffin.core.config import DEFAULT_CONFIG_PATH, AppConfig
from voice_muffin.core.events import AudioChunk
from voice_muffin.devtools.run_commands import _format_event
from voice_muffin.runtime.bootstrap import (
    BootstrapError,
    EnvironmentOptions,
    SessionOptions,
    build_session,
    close_runtime_environment,
    load_runtime_environment,
)
from voice_muffin.runtime.events import (
    RuntimeEvent,
    UtteranceOutcome,
    UtteranceTimingLedger,
)
from voice_muffin.runtime.explanation import project_runtime_event
from voice_muffin.runtime.session import ProducerEvent
from voice_muffin.runtime.timing_ledger import ledger_summary


class PacedWavSource:
    """A startable speech-event source that releases a WAV at capture pace.

    Each block is stamped with the monotonic clock when it is released, as the
    live capture service does, so endpoint-relative waypoints keep their
    meaning. Trailing silence lets the last utterance end on silence rather
    than on the end of the file.
    """

    def __init__(
        self,
        path: Path,
        config: AppConfig,
        *,
        speed: float = 1.0,
        tail_silence_ms: int = 1000,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if speed <= 0:
            raise ValueError("replay speed must be positive")
        pcm, audio_format = read_wav(path)
        validate_replay_format(audio_format)
        audio = config.audio
        endpointing = config.endpointing
        self._format = audio_format
        self._block_s = audio.block_ms / 1000.0
        self._speed = speed
        self._monotonic = monotonic
        silence = b"\0" * audio_format.bytes_for_ms(tail_silence_ms)
        self._frames = split_pcm_frames(pcm + silence, audio_format, audio.block_ms)
        self._detector = EndpointDetector(
            sample_rate=audio_format.sample_rate,
            channels=audio_format.channels,
            sample_width_bytes=audio_format.sample_width_bytes,
            sample_format=audio.sample_format,
            frame_ms=audio.block_ms,
            vad_aggressiveness=endpointing.vad_aggressiveness,
            pre_roll_ms=endpointing.pre_roll_ms,
            min_speech_ms=endpointing.min_speech_ms,
            end_silence_ms=endpointing.end_silence_ms,
            max_utterance_ms=endpointing.max_utterance_ms,
        )
        self._stopped = threading.Event()

    def start(self) -> None:
        self._stopped.clear()

    def stop(self) -> None:
        self._stopped.set()

    def __iter__(self) -> Iterator[ProducerEvent]:
        started = self._monotonic()
        for sequence, frame in enumerate(self._frames, start=1):
            # A block is available only once it has been fully "captured".
            due = started + sequence * self._block_s / self._speed
            delay = due - self._monotonic()
            if delay > 0 and self._stopped.wait(delay):
                break
            if self._stopped.is_set():
                break
            yield from self._detector.accept(
                AudioChunk(frame, self._format, self._monotonic(), sequence)
            )
        final = self._detector.finish()
        if final is not None:
            yield final


def main(
    stream_wav: Path = typer.Argument(
        ..., exists=True, file_okay=True, dir_okay=False,
        help="16 kHz mono 16-bit PCM recording of several utterances.",
    ),
    config_path: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", help="TOML config path."),
    speed: float = typer.Option(
        1.0, "--speed", min=0.1, help="Replay pace; 1.0 is the recorded pace.",
    ),
    tail_silence_ms: int = typer.Option(
        1000, "--tail-silence-ms", min=0, help="Silence appended after the recording.",
    ),
    fields: bool = typer.Option(
        False, "--fields", help="Also print every ledger field on one line.",
    ),
) -> None:
    # Summaries use non-ASCII separators; legacy code pages cannot encode them.
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8")
    try:
        environment = load_runtime_environment(EnvironmentOptions(config_path=config_path))
    except BootstrapError as exc:
        raise exc.underlying_exception from None
    events: queue.Queue[RuntimeEvent] = queue.Queue()
    try:
        source = PacedWavSource(
            stream_wav,
            environment.config,
            speed=speed,
            tail_silence_ms=tail_silence_ms,
        )
        try:
            bundle = build_session(
                environment,
                # Dry run: the backend records operations and never sends input.
                SessionOptions(live=False, audio_source=source, diagnostic_event_sink=events.put),
            )
        except BootstrapError as exc:
            raise exc.underlying_exception from None
        session = bundle.session
        print(
            f"Replaying {stream_wav} at {speed:g}x; "
            f"quality={bundle.quality_manager.diagnostics().provider_id or 'unavailable'}",
            flush=True,
        )
        printer = LedgerPrinter(fields=fields)
        try:
            session.start()
            joined = threading.Event()

            def join() -> None:
                # The worker drains every enqueued utterance after the source ends.
                session.join()
                joined.set()

            threading.Thread(target=join, name="replay-join", daemon=True).start()
            while not joined.is_set():
                try:
                    printer.handle(events.get(timeout=0.1))
                except queue.Empty:
                    continue
        finally:
            session.stop()
        while not events.empty():
            printer.handle(events.get_nowait())
    finally:
        close_runtime_environment(environment)


class LedgerPrinter:
    """Print each utterance's outcome followed by its timing ledger."""

    def __init__(
        self,
        *,
        fields: bool = False,
        write: Callable[[str], None] | None = None,
    ) -> None:
        self._fields = fields
        self._write = write or _print_flushed
        # The ledger precedes its outcome in the event stream.
        self._pending: dict[str, UtteranceTimingLedger] = {}

    def handle(self, event: RuntimeEvent) -> None:
        if isinstance(event, UtteranceTimingLedger):
            self._pending[event.utterance_id] = event
            return
        if not isinstance(event, UtteranceOutcome):
            return
        self._write(f"{event.utterance_id} {event.status} {event.text!r}")
        ledger = self._pending.pop(event.utterance_id, None)
        if ledger is None:
            return
        (entry,) = project_runtime_event(ledger)
        self._write(f"  {ledger_summary(dict(entry.fields))}")
        if self._fields:
            self._write(f"  {_format_event(ledger)}")


def _print_flushed(text: str) -> None:
    print(text, flush=True)


if __name__ == "__main__":
    typer.run(main)
