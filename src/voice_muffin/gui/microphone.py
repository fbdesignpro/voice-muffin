# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""One OS/COM owner for device requests, volume watching, and PCM metering."""

from __future__ import annotations

import logging
import math
import queue
import struct
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, TypeVar

from voice_muffin.audio.capture import AudioCaptureService
from voice_muffin.audio.devices import (
    CaptureSelection,
    InputDevice,
    InputDevicePlatform,
    InputDeviceUnavailable,
    VolumeSnapshot,
    create_input_device_platform,
)

_LOG = logging.getLogger(__name__)
VOLUME_INTERVAL = 2.0
METER_INTERVAL = 0.1
SLIDER_DELAY = 0.075
_T = TypeVar("_T")


def pcm_peak(pcm: bytes) -> float:
    """Normalize signed little-endian PCM, including the asymmetric negative peak."""
    if not pcm:
        return 0.0
    return min(1.0, max(abs(value[0]) for value in struct.iter_unpack("<h", pcm)) / 32768)


@dataclass(frozen=True)
class MicrophoneView:
    revision: int = 0
    generation: int = 0
    supported: bool = False
    detail: str = "Discovering Windows input devices…"
    devices: tuple[InputDevice, ...] = ()
    selected_id: str | None = None
    targets: tuple[tuple[str, float], ...] = ()
    actual: VolumeSnapshot | None = None
    error: str | None = None
    unavailable: bool = False
    peak: float = 0.0
    adjustment: str = ""
    capture_failure: str | None = None
    notice: str = ""

    @property
    def desired(self) -> float | None:
        return dict(self.targets).get(self.selected_id or "")


@dataclass(frozen=True)
class InputRefresh:
    selected_id: str | None
    # Set only when a missing saved endpoint was re-found by its unique name.
    note: str | None = None


def same_name_device(devices: tuple[InputDevice, ...], name: str | None) -> InputDevice | None:
    """Return the only device with exactly ``name``; duplicates are ambiguous."""
    matches = [device for device in devices if name and device.name == name]
    return matches[0] if len(matches) == 1 else None


class MicrophoneWorker:
    def __init__(
        self,
        selected_id: str | None,
        targets: Mapping[str, float],
        *,
        selected_name: str | None = None,
        watch: bool = False,
        meter: bool = False,
        platform_factory: Callable[[], InputDevicePlatform] = create_input_device_platform,
        monotonic: Callable[[], float] = time.monotonic,
        diagnostic_sink: Callable[[str], object] | None = None,
    ) -> None:
        self._factory = platform_factory
        self._clock = monotonic
        self._diagnostic_sink = diagnostic_sink
        self._diagnostic_error: str | None = None
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._jobs: queue.Queue[Callable[[], None]] = queue.Queue()
        self._view = MicrophoneView(selected_id=selected_id, targets=tuple(targets.items()))
        # Names seen for each endpoint, seeded with the saved pair so a missing
        # endpoint keeps its name for later re-finding and persistence.
        self._names: dict[str, str] = (
            {selected_id: selected_name} if selected_id and selected_name else {}
        )
        self._watch = watch
        self._meter = meter
        self._visible = False
        self._capture: AudioCaptureService | None = None
        self._closing = False
        self._pending_write: tuple[int, float, float] | None = None
        self._attainable: tuple[str, float, float] | None = None
        self._next_volume = 0.0
        self._next_meter = 0.0
        self._last_evidence: tuple[object, ...] | None = None
        self._platform: InputDevicePlatform | None = None
        self._platform_error: str | None = None
        self._thread = threading.Thread(target=self._run, name="voice-muffin-input", daemon=True)
        self._thread.start()

    @property
    def view(self) -> MicrophoneView:
        with self._lock:
            return self._view

    def _update(self, **changes: Any) -> None:
        with self._lock:
            self._view = replace(self._view, revision=self._view.revision + 1, **changes)

    def _submit(self, action: Callable[[], _T]) -> _T:
        """Synchronous only for lifecycle workers; Tk uses nonblocking setters."""
        future: Future[_T] = Future()

        def run() -> None:
            try:
                future.set_result(action())
            except BaseException as exc:  # noqa: BLE001 -- deliver the owner-thread failure.
                future.set_exception(exc)

        with self._lock:
            if self._closing:
                raise RuntimeError("Microphone worker is closing")
            self._jobs.put(run)
            self._wake.set()
        return future.result()

    def _adapter(self) -> InputDevicePlatform:
        if self._platform is None:
            raise RuntimeError(self._platform_error or "Input devices are unavailable")
        return self._platform

    def device_name(self, endpoint_id: str | None) -> str | None:
        """Last friendly name seen for an endpoint, including a missing saved one."""
        with self._lock:
            return self._names.get(endpoint_id or "")

    def refresh(self, *, refresh_inventory: bool = True) -> InputRefresh:
        """Resolve first use to the default; re-find a missing saved ID only by unique name."""
        def action() -> InputRefresh:
            adapter = self._adapter()
            devices = adapter.enumerate(refresh=refresh_inventory)
            selected = self.view.selected_id
            adopted: InputDevice | None = None
            if selected is None:
                selected = next((device.endpoint_id for device in devices if device.is_default), None)
            elif all(device.endpoint_id != selected for device in devices):
                # Windows updates, driver reinstalls, and USB port changes can give
                # the same microphone a new endpoint ID. Only an unambiguous exact
                # name on a newly appeared endpoint may replace the saved ID (a twin
                # already listed beside it is a different device); never the default.
                adopted = same_name_device(devices, self.device_name(selected))
                with self._lock:
                    if adopted is not None and adopted.endpoint_id in self._names:
                        adopted = None
            with self._lock:
                self._names.update((device.endpoint_id, device.name) for device in devices)
            self._update(supported=adapter.supported, detail=adapter.detail, devices=devices)
            if adopted is None or selected is None:
                self._select(selected)
                return InputRefresh(selected)
            previous, selected = selected, adopted.endpoint_id
            with self._lock:
                targets = dict(self._view.targets)
                if previous in targets:
                    # Same microphone: keep its desired volume unless the new ID has one.
                    targets.setdefault(selected, targets[previous])
                    self._update(targets=tuple(targets.items()))
            self._diagnostic(f"input_device_adopted previous={previous!r} selected={selected!r} "
                             f"name={adopted.name!r} reason=saved_id_missing_unique_name")
            self._select(selected, notice=f"Saved device ID was missing; switched to the only "
                                          f"device named {adopted.name}.")
            return InputRefresh(selected, f"Saved input device {previous} is missing; using "
                                          f"{selected} ({adopted.name}), the only device with "
                                          f"the same name.")

        return self._submit(action)

    def resolve(self, endpoint_id: str | None) -> CaptureSelection | None:
        def action() -> CaptureSelection | None:
            adapter = self._adapter()
            if not adapter.supported:
                return None
            if endpoint_id is None:
                raise InputDeviceUnavailable("No Windows default input device is available")
            return adapter.resolve_capture(endpoint_id)

        return self._submit(action)

    def select(self, endpoint_id: str | None) -> None:
        self._submit(lambda: self._select(endpoint_id))

    def _select(self, endpoint_id: str | None, *, notice: str = "") -> None:
        with self._lock:
            changed = endpoint_id != self._view.selected_id
            pending = self._pending_write
            self._pending_write = None
            self._attainable = None
            self._update(selected_id=endpoint_id, generation=self._view.generation + 1,
                         actual=None, error=None, unavailable=False, peak=0.0,
                         adjustment="" if changed else self._view.adjustment,
                         notice=notice if changed else self._view.notice)
            if changed:
                self._last_evidence = None
            self._next_volume = 0.0
            if not changed and pending is not None:
                # Refreshing the same endpoint must not discard a final slider edit.
                self._pending_write = (self._view.generation, pending[1], pending[2])
        if endpoint_id is not None:
            self._sample(self.view.generation, write=None, enforce=False)

    def edit_volume(self, level: float, *, final: bool = False) -> None:
        if not math.isfinite(level) or not 0 <= level <= 1:
            raise ValueError("Desired volume must be between 0 and 1")
        with self._lock:
            view = self._view
            if self._closing or view.selected_id is None:
                return
            targets = dict(view.targets)
            targets[view.selected_id] = level
            self._update(targets=tuple(targets.items()))
            self._attainable = None
            pending = self._pending_write
            # Throttle continuous drags; restarting a debounce would delay every
            # write until the mouse stopped moving. Release always bypasses delay.
            deadline = (pending[2] if pending is not None and pending[0] == view.generation
                        else self._clock() + SLIDER_DELAY)
            self._pending_write = (view.generation, level, self._clock() if final else deadline)
        self._wake.set()

    def configure(self, *, visible: bool, watch: bool, meter: bool) -> None:
        with self._lock:
            if watch and not self._watch:
                self._next_volume = 0.0
            if visible and not self._visible:
                self._next_volume = 0.0
            self._visible, self._watch, self._meter = visible, watch, meter
            self._configure_meter()
        self._wake.set()

    def attach_capture(self, capture: AudioCaptureService | None) -> None:
        with self._lock:
            if self._capture is not None:
                self._capture.set_meter_enabled(False)
            self._capture = capture
            # A result begun under a previous capture must not overwrite this session.
            self._update(generation=self._view.generation + 1, peak=0.0, capture_failure=None)
            if self._pending_write is not None:
                _generation, level, deadline = self._pending_write
                self._pending_write = (self._view.generation, level, deadline)
            self._next_volume = 0.0
            self._configure_meter()
        self._wake.set()

    def _configure_meter(self) -> None:
        if self._capture is not None:
            self._capture.set_meter_enabled(self._meter and self._visible)
        if (not self._meter or not self._visible or self._capture is None) and self._view.peak:
            self._update(peak=0.0)

    def close(self) -> bool:
        with self._lock:
            self._closing = True
            if self._capture is not None:
                self._capture.set_meter_enabled(False)
        self._wake.set()
        self._thread.join(timeout=3)
        return not self._thread.is_alive()

    def _sample(self, generation: int, *, write: float | None, enforce: bool) -> None:
        """Read Windows, optionally correct drift, then publish only current evidence."""
        with self._lock:
            view = self._view
            if generation != view.generation or self._closing or view.selected_id is None:
                return
            endpoint_id, target = view.selected_id, view.desired
        actual: VolumeSnapshot | None = None
        error: str | None = None
        unavailable = False
        corrected = False
        adjustment = view.adjustment
        before: float | None = None
        line: str | None = None
        try:
            adapter = self._adapter()
            actual = adapter.read_volume(endpoint_id)
            if target is None:
                target = actual.level
            attainable = self._attainable
            goal = (attainable[2] if attainable is not None
                    and attainable[:2] == (endpoint_id, target) else target)
            with self._lock:
                capture = self._capture
                watching = self._watch and capture is not None
            watching = watching and capture is not None and capture.active
            with self._lock:
                current = (generation == self._view.generation and not self._closing
                           and self._view.desired in (None, target))
                watching = watching and self._watch and capture is self._capture
            if current and (write is not None or (enforce and watching
                                                 and abs(actual.level - goal) > 0.0001)):
                requested = target if write is None else write
                before = actual.level
                actual = adapter.write_volume(endpoint_id, requested)
                self._attainable = (endpoint_id, requested, actual.level)
                corrected = True
                if write is None:
                    # Show automatic corrections in the computer's local wall-clock time.
                    stamp = datetime.now().astimezone().strftime("%I:%M%p").lstrip("0")
                    adjustment = f"Adjusted from {before:.0%} at {stamp}"
        except Exception as exc:  # noqa: BLE001 -- OS failure stays in the input card.
            error = f"{type(exc).__name__}: {exc}"
            unavailable = isinstance(exc, InputDeviceUnavailable)
        with self._lock:
            if generation != self._view.generation or self._closing:
                return
            targets = dict(self._view.targets)
            if target is not None and endpoint_id not in targets:
                targets[endpoint_id] = target
            self._update(actual=actual, error=error, unavailable=unavailable,
                         targets=tuple(targets.items()), adjustment=adjustment)
            evidence = (endpoint_id, self._view.desired, actual, error)
            if evidence != self._last_evidence or corrected:
                self._last_evidence = evidence
                line = (f"input_volume device={endpoint_id!r} generation={generation} "
                        f"requested={self._view.desired} "
                        f"observed={None if actual is None else actual.level} "
                        f"previous={before} muted={None if actual is None else actual.muted} "
                        f"corrected={corrected} error={error!r}")
        # Disk diagnostics must not hold the lock used by Tk's nonblocking setters.
        if line is not None:
            self._diagnostic(line)

    def _diagnostic(self, line: str) -> None:
        _LOG.info("%s", line)
        if self._diagnostic_sink is not None:
            try:
                self._diagnostic_sink(line)
            except OSError as exc:
                error_text = str(exc)
                if error_text != self._diagnostic_error:
                    self._diagnostic_error = error_text
                    _LOG.warning("Microphone diagnostic write failed: %s", exc)

    def tick(self) -> None:
        """Bound volume reads to two seconds and peak work to ten updates per second."""
        now = self._clock()
        with self._lock:
            sampled_capture = self._capture
            generation = self._view.generation
        active = False
        failure: str | None = None
        if sampled_capture is not None:
            try:
                # Even stream-state queries stay outside the lock used by Tk.
                active = sampled_capture.active
            except Exception as exc:  # noqa: BLE001 -- disconnected streams can reject queries.
                failure = f"Microphone capture failed: {exc}"
            if not active and failure is None:
                failure = "Selected microphone capture stopped or was unplugged"
        with self._lock:
            if generation != self._view.generation or sampled_capture is not self._capture:
                return
            if failure is not None and failure != self._view.capture_failure:
                self._update(capture_failure=failure)
            write = self._pending_write
            if write is not None and now >= write[2]:
                self._pending_write = None
            else:
                write = None
            enforce = self._watch and active
            poll = (self._visible or enforce) and now >= self._next_volume
            if poll or write is not None:
                self._next_volume = now + VOLUME_INTERVAL
            capture = self._capture if self._meter and self._visible and active else None
            meter_due = capture is not None and now >= self._next_meter
            if meter_due:
                self._next_meter = now + METER_INTERVAL
            if not active and self._view.peak:
                self._update(peak=0.0)
        if write is not None:
            self._sample(write[0], write=write[1], enforce=False)
        elif poll:
            self._sample(generation, write=None, enforce=enforce)
        if meter_due and capture is not None:
            frame = capture.latest_meter_frame
            peak = 0.0 if frame is None or now - frame[0] > 0.25 else pcm_peak(frame[1])
            with self._lock:
                if (generation == self._view.generation and capture is self._capture
                        and self._visible and self._meter):
                    self._update(peak=peak)

    def _run(self) -> None:
        try:
            try:
                self._platform = self._factory()
                self._update(supported=self._platform.supported, detail=self._platform.detail)
            except Exception as exc:  # noqa: BLE001 -- report missing DLL/COM capability.
                self._platform_error = f"{type(exc).__name__}: {exc}"
                self._update(error=self._platform_error, detail=self._platform_error)
            while True:
                self._wake.clear()
                while True:
                    try:
                        job = self._jobs.get_nowait()
                    except queue.Empty:
                        break
                    job()
                with self._lock:
                    if self._closing:
                        return
                self.tick()
                self._wake.wait(timeout=0.025)
        finally:
            if self._platform is not None:
                self._platform.close()
