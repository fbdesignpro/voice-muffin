# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""WASAPI identity mapping and endpoint volume, owned by one MTA worker."""

from __future__ import annotations

import ctypes
import threading
import uuid
from typing import Any

from voice_muffin.audio.devices import (
    CaptureSelection,
    InputDevice,
    InputDeviceUnavailable,
    VolumeSnapshot,
)
from voice_muffin.platform.windows.uia import RawOle32

_ENUMERATOR_CLASS = "bcde0395-e52f-467c-8e3d-c4579291692e"
_ENUMERATOR_IID = "a95664d2-9614-4f35-a746-de8db63617e6"
_VOLUME_IID = "5cdf2c82-841e-4546-9722-0cf74078229a"
_ENDPOINT_IID = "1be09788-6894-4089-8586-9a2a6c265ac5"


def _guid(value: str) -> Any:
    return (ctypes.c_ubyte * 16).from_buffer_copy(uuid.UUID(value).bytes_le)


def _call(pointer: ctypes.c_void_p, slot: int, types: tuple[Any, ...], *args: Any) -> int:
    # Raw vtable calls avoid comtypes' import-time apartment and generated wrappers.
    table = ctypes.cast(pointer, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    prototype = getattr(ctypes, "WINFUNCTYPE")(ctypes.c_long, ctypes.c_void_p, *types)  # noqa: B009 -- Windows-only export.
    return int(prototype(table[slot])(pointer, *args))


def _check(result: int, operation: str) -> None:
    if result < 0:
        raise OSError(f"{operation} failed: HRESULT=0x{result & 0xffffffff:08x}")


def _release(pointer: ctypes.c_void_p) -> None:
    if pointer.value:
        _call(pointer, 2, ())


class WindowsInputDevices:
    supported = True
    detail = "Windows WASAPI input volume"

    def __init__(self) -> None:
        self._owner = threading.get_ident()
        self._apartment = RawOle32()
        result = self._apartment.co_initialize_mta()
        _check(ctypes.c_long(result).value, "CoInitializeEx(MTA)")
        self._closed = False
        self._enumerator = ctypes.c_void_p()
        try:
            # sounddevice initializes PortAudio on first import. Own MTA first,
            # otherwise its WASAPI initialization can select STA on this worker.
            import sounddevice as sd

            self._sd = sd
            self._ole = getattr(ctypes, "WinDLL")("ole32")  # noqa: B009 -- Windows-only export.
            create = self._ole.CoCreateInstance
            create.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong,
                               ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))
            create.restype = ctypes.c_long
            _check(create(_guid(_ENUMERATOR_CLASS), None, 1, _guid(_ENUMERATOR_IID),
                          ctypes.byref(self._enumerator)), "CoCreateInstance")
            self._ole.CoTaskMemFree.argtypes = (ctypes.c_void_p,)
            self._ole.CoTaskMemFree.restype = None
            # Use precisely sounddevice's loaded DLL, never a separately found copy.
            self._portaudio = ctypes.CDLL(sd._libname)
            self._get_device = self._portaudio.PaWasapi_GetIMMDevice
            self._get_device.argtypes = (ctypes.c_int, ctypes.POINTER(ctypes.c_void_p))
            self._get_device.restype = ctypes.c_int
        except BaseException:
            self.close()
            raise

    def _assert_owner(self) -> None:
        if threading.get_ident() != self._owner:
            raise RuntimeError("Windows microphone objects must stay on their owner thread")

    def _id(self, pointer: ctypes.c_void_p) -> str:
        allocated = ctypes.c_void_p()
        _check(_call(pointer, 5, (ctypes.POINTER(ctypes.c_void_p),),
                     ctypes.byref(allocated)), "IMMDevice.GetId")
        try:
            return ctypes.wstring_at(allocated)
        finally:
            self._ole.CoTaskMemFree(allocated)

    def _default_id(self) -> str | None:
        pointer = ctypes.c_void_p()
        # eCapture=1, eConsole=0: the current Windows default recording endpoint.
        result = _call(self._enumerator, 4,
                       (ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)),
                       1, 0, ctypes.byref(pointer))
        if result < 0:
            return None
        try:
            return self._id(pointer)
        finally:
            _release(pointer)

    def _inventory(self) -> tuple[tuple[InputDevice, int], ...]:
        default_id = self._default_id()
        records: list[tuple[InputDevice, int]] = []
        apis = self._sd.query_hostapis()
        for index, device in enumerate(self._sd.query_devices()):
            if device["max_input_channels"] <= 0:
                continue
            if apis[device["hostapi"]]["name"] != "Windows WASAPI":
                continue
            pointer = ctypes.c_void_p()
            _check(self._get_device(index, ctypes.byref(pointer)), "PaWasapi_GetIMMDevice")
            # PortAudio lends this IMMDevice; it keeps ownership of the reference.
            if not self._is_capture(pointer):
                continue
            endpoint_id = self._id(pointer)
            records.append((InputDevice(endpoint_id, str(device["name"]),
                                        endpoint_id == default_id), index))
        return tuple(records)

    def _is_capture(self, pointer: ctypes.c_void_p) -> bool:
        endpoint = ctypes.c_void_p()
        # Query Windows data flow: loopback inputs belong to render endpoints.
        # The bundled PortAudio exports GetIMMDevice but not IsLoopback.
        _check(_call(pointer, 0, (ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)),
                     _guid(_ENDPOINT_IID), ctypes.byref(endpoint)), "QueryInterface(IMMEndpoint)")
        flow = ctypes.c_int()
        try:
            _check(_call(endpoint, 3, (ctypes.POINTER(ctypes.c_int),),
                         ctypes.byref(flow)), "IMMEndpoint.GetDataFlow")
            return flow.value == 1
        finally:
            _release(endpoint)

    def enumerate(self, *, refresh: bool = False) -> tuple[InputDevice, ...]:
        self._assert_owner()
        if refresh:
            # PortAudio's inventory is process-global. Call only after capture closes.
            self._sd._terminate()
            self._sd._initialize()
        return tuple(device for device, _index in self._inventory())

    def resolve_capture(self, endpoint_id: str) -> CaptureSelection:
        self._assert_owner()
        for device, index in self._inventory():
            if device.endpoint_id == endpoint_id:
                pointer = self._endpoint(endpoint_id)
                _release(pointer)
                return CaptureSelection(endpoint_id, index)
        raise InputDeviceUnavailable(f"Selected input device is unavailable: {endpoint_id}")

    def _endpoint(self, endpoint_id: str) -> ctypes.c_void_p:
        pointer = ctypes.c_void_p()
        result = _call(self._enumerator, 5,
                       (ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_void_p)),
                       endpoint_id, ctypes.byref(pointer))
        if result < 0:
            raise InputDeviceUnavailable(f"Selected input device is unavailable: {endpoint_id}")
        state = ctypes.c_ulong()
        try:
            _check(_call(pointer, 6, (ctypes.POINTER(ctypes.c_ulong),),
                         ctypes.byref(state)), "IMMDevice.GetState")
            if state.value != 1:
                raise InputDeviceUnavailable(f"Selected input device is inactive: {endpoint_id}")
        except BaseException:
            _release(pointer)
            raise
        return pointer

    def _volume(self, endpoint_id: str) -> ctypes.c_void_p:
        endpoint = self._endpoint(endpoint_id)
        volume = ctypes.c_void_p()
        try:
            _check(_call(endpoint, 3,
                         (ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p,
                          ctypes.POINTER(ctypes.c_void_p)),
                         _guid(_VOLUME_IID), 23, None, ctypes.byref(volume)),
                   "IMMDevice.Activate(IAudioEndpointVolume)")
            return volume
        finally:
            _release(endpoint)

    def _read(self, endpoint_id: str, volume: ctypes.c_void_p) -> VolumeSnapshot:
        level = ctypes.c_float()
        muted = ctypes.c_int()
        _check(_call(volume, 9, (ctypes.POINTER(ctypes.c_float),), ctypes.byref(level)),
               "GetMasterVolumeLevelScalar")
        _check(_call(volume, 15, (ctypes.POINTER(ctypes.c_int),), ctypes.byref(muted)),
               "GetMute")
        return VolumeSnapshot(endpoint_id, float(level.value), bool(muted.value))

    def read_volume(self, endpoint_id: str) -> VolumeSnapshot:
        self._assert_owner()
        volume = self._volume(endpoint_id)
        try:
            return self._read(endpoint_id, volume)
        finally:
            _release(volume)

    def write_volume(self, endpoint_id: str, level: float) -> VolumeSnapshot:
        self._assert_owner()
        if not 0 <= level <= 1:
            raise ValueError("input volume must be between 0 and 1")
        volume = self._volume(endpoint_id)
        try:
            # Set only scalar volume; Windows mute state is observe-only here.
            _check(_call(volume, 7, (ctypes.c_float, ctypes.c_void_p), level, None),
                   "SetMasterVolumeLevelScalar")
            return self._read(endpoint_id, volume)
        finally:
            _release(volume)

    def close(self) -> None:
        self._assert_owner()
        if not self._closed:
            self._closed = True
            _release(self._enumerator)
            self._apartment.co_uninitialize()
