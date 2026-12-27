# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import importlib
import queue
import time
from collections.abc import Callable
from types import TracebackType
from typing import Any, Protocol, Self, cast

from voice_muffin.audio.devices import CaptureSelection
from voice_muffin.core.events import AudioChunk, AudioFormat


class _InputStream(Protocol):
    @property
    def active(self) -> bool: ...

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def close(self) -> None: ...


class _RawInputStreamFactory(Protocol):
    def __call__(
        self,
        *,
        samplerate: int,
        channels: int,
        dtype: str,
        blocksize: int,
        callback: Callable[[bytes, int, object, object], None],
        **kwargs: Any,
    ) -> _InputStream: ...


class _SoundDeviceModule(Protocol):
    RawInputStream: _RawInputStreamFactory
    def WasapiSettings(self, *, exclusive: bool, auto_convert: bool) -> object: ...


class AudioCaptureService:
    def __init__(
        self,
        sample_rate: int = 16000,
        block_ms: int = 20,
        channels: int = 1,
        queue_max_chunks: int = 500,
        monotonic: Callable[[], float] = time.monotonic,
        selection: CaptureSelection | None = None,
    ) -> None:
        self.format = AudioFormat(
            sample_rate=sample_rate,
            channels=channels,
            sample_width_bytes=2,
            sample_format="pcm_s16le",
        )
        self.block_ms = block_ms
        self.blocksize = int(sample_rate * block_ms / 1000)
        self.expected_chunk_bytes = self.format.bytes_for_ms(block_ms)
        self._monotonic = monotonic
        self.queue: queue.Queue[AudioChunk] = queue.Queue(maxsize=queue_max_chunks)
        self.sequence = 0
        self.dropped_chunks = 0
        self.callback_gap_ms_max = 0.0
        self.queue_delay_ms_max = 0.0
        self._last_callback_monotonic: float | None = None
        self.stream: _InputStream | None = None
        self.selection = selection
        self.meter_enabled = False
        self.latest_meter_frame: tuple[float, bytes] | None = None

    def _callback(self, indata: bytes, frames: int, time_info: object, status: object) -> None:
        del time_info
        callback_monotonic = self._monotonic()
        if self._last_callback_monotonic is not None:
            self.callback_gap_ms_max = max(
                self.callback_gap_ms_max,
                max(
                    0.0,
                    (callback_monotonic - self._last_callback_monotonic) * 1000.0,
                ),
            )
        self._last_callback_monotonic = callback_monotonic
        self.sequence += 1
        chunk = AudioChunk(
            pcm=bytes(indata),
            format=self.format,
            timestamp_monotonic=callback_monotonic,
            sequence=self.sequence,
            status=str(status) if status else None,
            metadata={"frames": frames},
        )
        if self.meter_enabled:
            # One immutable reference is bounded and never consumes the audio queue.
            self.latest_meter_frame = (callback_monotonic, chunk.pcm)

        try:
            self.queue.put_nowait(chunk)
        except queue.Full:
            self.dropped_chunks += 1
            try:
                self.queue.get_nowait()
            except queue.Empty:
                pass
            self.queue.put_nowait(chunk)

    def start(self) -> None:
        if self.stream is not None:
            return

        self._last_callback_monotonic = None
        sd = _load_sounddevice()
        options: dict[str, object] = {}
        if self.selection is not None:
            options["device"] = self.selection.portaudio_index
            options["extra_settings"] = sd.WasapiSettings(
                exclusive=False, auto_convert=self.selection.wasapi_auto_convert,
            )
        self.stream = sd.RawInputStream(
            samplerate=self.format.sample_rate,
            channels=self.format.channels,
            dtype="int16",
            blocksize=self.blocksize,
            callback=self._callback,
            **options,
        )
        try:
            self.stream.start()
        except BaseException:
            self.stream.close()
            self.stream = None
            raise

    def stop(self) -> None:
        if self.stream is not None:
            try:
                self.stream.stop()
            finally:
                self.stream.close()
                self.stream = None
        self.meter_enabled = False
        self.latest_meter_frame = None

    def set_meter_enabled(self, enabled: bool) -> None:
        self.meter_enabled = enabled
        if not enabled:
            self.latest_meter_frame = None

    @property
    def active(self) -> bool:
        return self.stream is not None and self.stream.active

    def read_chunk(self, timeout: float = 0.1) -> AudioChunk | None:
        try:
            chunk = self.queue.get(timeout=timeout)
        except queue.Empty:
            return None
        self.queue_delay_ms_max = max(
            self.queue_delay_ms_max,
            max(0.0, (self._monotonic() - chunk.timestamp_monotonic) * 1000.0),
        )
        return chunk

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.stop()


def _load_sounddevice() -> _SoundDeviceModule:
    try:
        module = importlib.import_module("sounddevice")
    except ImportError as exc:
        raise RuntimeError(
            "Microphone capture requires the sounddevice Python package. "
            "Install the Voice Muffin dependencies and try again."
        ) from exc
    except OSError as exc:
        raise RuntimeError(
            "Microphone capture requires PortAudio, but the native library could not be "
            "loaded. On Ubuntu or Debian, install it with "
            "`sudo apt-get install libportaudio2`; on other platforms, install PortAudio "
            "with the system package manager."
        ) from exc
    return cast(_SoundDeviceModule, module)
