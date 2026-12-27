# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import subprocess
import sys

import pytest

from voice_muffin.audio import capture as capture_module
from voice_muffin.audio.capture import AudioCaptureService


class FakeClock:
    def __init__(self, value: float = 100.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


def test_session_import_does_not_require_sounddevice() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "sys.modules['sounddevice'] = None; "
                "import voice_muffin.runtime.session"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_capture_start_reports_missing_portaudio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def import_without_portaudio(name: str, package: str | None = None) -> object:
        assert name == "sounddevice"
        assert package is None
        raise OSError("PortAudio library not found")

    monkeypatch.setattr(capture_module.importlib, "import_module", import_without_portaudio)
    capture = AudioCaptureService()

    with pytest.raises(RuntimeError, match="libportaudio2") as error:
        capture.start()

    assert isinstance(error.value.__cause__, OSError)
    assert capture.stream is None


def test_capture_reports_callback_gap_and_queue_residence_separately() -> None:
    clock = FakeClock()
    capture = AudioCaptureService(monotonic=clock)

    capture._callback(b"first", 320, object(), object())
    clock.advance(0.021)
    capture._callback(b"second", 320, object(), object())
    clock.advance(0.006)

    assert capture.read_chunk(timeout=0) is not None
    assert capture.read_chunk(timeout=0) is not None
    assert capture.callback_gap_ms_max == pytest.approx(21.0)
    assert capture.queue_delay_ms_max == pytest.approx(27.0)
