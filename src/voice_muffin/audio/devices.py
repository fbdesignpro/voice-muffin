# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stable microphone identities and platform-independent capture options."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class InputDevice:
    endpoint_id: str
    name: str
    is_default: bool = False


@dataclass(frozen=True)
class CaptureSelection:
    endpoint_id: str
    portaudio_index: int
    wasapi_auto_convert: bool = True


@dataclass(frozen=True)
class VolumeSnapshot:
    endpoint_id: str
    level: float
    muted: bool


class InputDeviceUnavailable(RuntimeError):
    """The concrete selected endpoint is absent or no longer active."""


class InputDevicePlatform(Protocol):
    supported: bool
    detail: str

    def enumerate(self, *, refresh: bool = False) -> tuple[InputDevice, ...]: ...
    def resolve_capture(self, endpoint_id: str) -> CaptureSelection: ...
    def read_volume(self, endpoint_id: str) -> VolumeSnapshot: ...
    def write_volume(self, endpoint_id: str, level: float) -> VolumeSnapshot: ...
    def close(self) -> None: ...


class UnsupportedInputDevices:
    supported = False
    detail = "Input device and volume controls are supported on Windows only."

    def enumerate(self, *, refresh: bool = False) -> tuple[InputDevice, ...]:
        return ()

    def resolve_capture(self, endpoint_id: str) -> CaptureSelection:
        raise RuntimeError(self.detail)

    def read_volume(self, endpoint_id: str) -> VolumeSnapshot:
        raise RuntimeError(self.detail)

    def write_volume(self, endpoint_id: str, level: float) -> VolumeSnapshot:
        raise RuntimeError(self.detail)

    def close(self) -> None:
        pass


def create_input_device_platform() -> InputDevicePlatform:
    # Import and COM apartment creation belong to the dedicated owner thread.
    if sys.platform == "win32":
        from voice_muffin.platform.windows.input_devices import WindowsInputDevices

        return WindowsInputDevices()
    return UnsupportedInputDevices()


def device_labels(devices: tuple[InputDevice, ...]) -> dict[str, str]:
    """Disambiguate duplicate friendly names without treating names as identities."""
    counts: dict[str, int] = {}
    labels: dict[str, str] = {}
    for device in devices:
        counts[device.name] = counts.get(device.name, 0) + 1
        suffix = f" ({counts[device.name]})" if counts[device.name] > 1 else ""
        label = device.name + suffix + (" — default" if device.is_default else "")
        while label in labels:
            label += " (device)"
        labels[label] = device.endpoint_id
    return labels
