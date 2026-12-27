# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
from typing import cast

import pytest

from voice_muffin.audio.capture import AudioCaptureService
from voice_muffin.core.config import AppConfig, AudioConfig, DebugConfig, EndpointingConfig
from voice_muffin.core.events import AudioChunk
from voice_muffin.runtime.session import _AudioEndpointSource


class _WaitingCapture:
    """A timed read released by stop, just as with an empty PortAudio queue."""

    def __init__(self) -> None:
        self.active = False
        self.read_entered = threading.Event()
        self.read_released = threading.Event()

    def start(self) -> None:
        self.active = True

    def stop(self) -> None:
        self.active = False
        self.read_released.set()

    def read_chunk(self, timeout: float) -> AudioChunk | None:
        self.read_entered.set()
        assert self.read_released.wait(2)
        return None


@pytest.mark.concurrency
def test_audio_source_does_not_report_intentional_stop_as_unplug() -> None:
    source = _AudioEndpointSource(AppConfig(audio=AudioConfig(), endpointing=EndpointingConfig(), debug=DebugConfig()))
    capture = _WaitingCapture()
    source.capture = cast(AudioCaptureService, capture)
    source.start()
    errors: list[BaseException] = []

    def consume() -> None:
        try:
            list(source)
        except BaseException as exc:  # noqa: BLE001 -- report on the test thread.
            errors.append(exc)

    reader = threading.Thread(target=consume)
    reader.start()
    try:
        assert capture.read_entered.wait(2)
        source.stop()
    finally:
        capture.read_released.set()
        reader.join(timeout=2)
    assert not reader.is_alive()
    assert not errors


def test_audio_source_still_reports_unexpected_capture_loss() -> None:
    source = _AudioEndpointSource(AppConfig(audio=AudioConfig(), endpointing=EndpointingConfig(), debug=DebugConfig()))
    capture = _WaitingCapture()
    source.capture = cast(AudioCaptureService, capture)
    source.start()
    capture.active = False
    capture.read_released.set()
    try:
        with pytest.raises(RuntimeError, match="Selected microphone capture stopped or was unplugged"):
            next(iter(source))
    finally:
        source.stop()
