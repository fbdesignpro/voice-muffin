# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import ctypes
import gc
import queue
import struct
import sys
import threading
from dataclasses import replace
from tkinter import TclError
from types import SimpleNamespace
from typing import Any

import pytest

from tests.test_gui_workers_m103 import _environment, _FakeBuilder, _wait_for
from voice_muffin.audio import capture as capture_module
from voice_muffin.audio.capture import AudioCaptureService
from voice_muffin.audio.devices import (
    CaptureSelection,
    InputDevice,
    InputDeviceUnavailable,
    UnsupportedInputDevices,
    VolumeSnapshot,
    device_labels,
)
from voice_muffin.gui.microphone import MicrophoneWorker, pcm_peak
from voice_muffin.gui.preferences import GuiPreferences, load_gui_preferences, save_gui_preferences
from voice_muffin.gui.presenter import (
    BootstrapFailedMsg,
    InputDeviceChangedMsg,
    SessionReadyMsg,
    SessionStoppedMsg,
)
from voice_muffin.gui.workers import GuiWorkers
from voice_muffin.runtime.bootstrap import EnvironmentOptions, SessionOptions


class Clock:
    value = 100.0

    def __call__(self):
        return self.value


class Devices:
    supported = True
    detail = "Test Windows input devices"

    def __init__(self):
        self.indices = {"a": 7, "b": 9}
        self.levels = {"a": 0.33, "b": 0.5}
        self.writes = []
        self.reads = []
        self.muted = True
        self.quantize = False
        self.fail_volume = False
        self.closed = False
        self.owner = None

    def enumerate(self, *, refresh=False):
        return tuple(InputDevice(endpoint, "Same name", endpoint == "a") for endpoint in self.indices)

    def resolve_capture(self, endpoint_id):
        if endpoint_id not in self.indices:
            raise InputDeviceUnavailable(endpoint_id)
        return CaptureSelection(endpoint_id, self.indices[endpoint_id])

    def read_volume(self, endpoint_id):
        assert threading.get_ident() == self.owner
        self.reads.append(endpoint_id)
        if endpoint_id not in self.indices:
            raise InputDeviceUnavailable(endpoint_id)
        if self.fail_volume:
            raise OSError("volume unavailable")
        return VolumeSnapshot(endpoint_id, self.levels[endpoint_id], self.muted)

    def write_volume(self, endpoint_id, level):
        self.writes.append((endpoint_id, level))
        self.levels[endpoint_id] = round(level * 10) / 10 if self.quantize else level
        return self.read_volume(endpoint_id)

    def close(self):
        assert threading.get_ident() == self.owner
        self.closed = True


def worker(devices, clock, *, selected="a", targets=None, watch=False):
    def factory():
        devices.owner = threading.get_ident()
        return devices

    instance = MicrophoneWorker(selected, targets or {}, watch=watch,
                                platform_factory=factory, monotonic=clock)
    instance.refresh(refresh_inventory=False)
    return instance


def tick(instance):
    instance._submit(instance.tick)


class Stream:
    active = True

    def stop(self):
        self.active = False

    def close(self):
        self.active = False


def capture():
    service = AudioCaptureService()
    service.stream = Stream()
    return service


def test_preferences_preserve_all_microphone_settings_when_auto_start_changes(tmp_path):
    path = tmp_path / "gui.json"
    preferences = GuiPreferences(selected_input_device="a", input_volume_targets={"a": 0.7, "b": 0.23},
                                 watch_input_volume=True, show_input_level=True)
    save_gui_preferences(preferences, path)
    from tests.test_gui_auto_start import _shell

    shell = _shell(path)
    shell._auto_start_checkbox.value = 1
    shell._on_auto_start()
    assert load_gui_preferences(path) == replace(preferences, auto_start=True)
    assert not path.read_bytes().startswith(b"\xef\xbb\xbf")


@pytest.mark.parametrize("target", [True, -0.1, 1.1, float("nan"), "70"])
def test_preferences_reject_invalid_volume_targets(target):
    with pytest.raises((ValueError, TypeError)):
        GuiPreferences(input_volume_targets={"a": target})


def test_first_use_saved_identity_duplicates_reordered_indices_and_missing_device():
    devices, clock = Devices(), Clock()
    instance = worker(devices, clock, selected=None)
    try:
        assert instance.view.selected_id == "a"
        assert instance.view.desired == 0.33
        assert not devices.writes
        assert len(device_labels(instance.view.devices)) == 2
        devices.indices = {"b": 18, "a": 22}
        instance.refresh()
        assert instance.resolve("a").portaudio_index == 22
        del devices.indices["a"]
        instance.refresh()
        # "b" shares the name but was already listed beside "a": not a re-numbered "a".
        assert instance.view.selected_id == "a"
        assert instance.view.unavailable
        with pytest.raises(InputDeviceUnavailable):
            instance.resolve("a")
        devices.indices["a"] = 3
        instance.refresh()
        assert not instance.view.unavailable
        assert instance.resolve("a").portaudio_index == 3
    finally:
        instance.close()
    assert devices.closed


def test_coalesced_slider_writes_while_stopped_use_real_readback_and_preserve_mute():
    devices, clock = Devices(), Clock()
    devices.quantize = True
    instance = worker(devices, clock)
    try:
        instance.edit_volume(0.4)
        instance.edit_volume(0.66)
        tick(instance)
        assert not devices.writes
        instance.edit_volume(0.67, final=True)
        tick(instance)
        assert devices.writes == [("a", 0.67)]
        assert instance.view.desired == 0.67
        assert instance.view.actual.level == 0.7
        assert instance.view.actual.muted
        assert not instance.view.adjustment
    finally:
        instance.close()


def test_refresh_preserves_final_edit_and_visible_actual_polling_without_watch():
    devices, clock = Devices(), Clock()
    instance = worker(devices, clock)
    try:
        instance.edit_volume(0.7, final=True)
        instance.refresh()
        tick(instance)
        assert devices.writes == [("a", 0.7)]
        instance.configure(visible=True, watch=False, meter=False)
        tick(instance)
        devices.levels["a"] = 0.21
        clock.value += 1.99
        tick(instance)
        assert instance.view.actual.level == 0.7
        clock.value += 0.01
        tick(instance)
        assert instance.view.actual.level == 0.21
        assert len(devices.writes) == 1
    finally:
        instance.close()


def test_continuous_slider_drag_applies_latest_target_without_waiting_for_release():
    devices, clock = Devices(), Clock()
    instance = worker(devices, clock)
    try:
        instance.edit_volume(0.4)
        clock.value += 0.04
        instance.edit_volume(0.6)
        clock.value += 0.04
        tick(instance)
        assert devices.writes == [("a", 0.6)]
        instance.edit_volume(0.7, final=True)
        tick(instance)
        assert devices.writes[-1] == ("a", 0.7)
    finally:
        instance.close()


def test_watch_two_second_correction_timestamp_quantization_tray_and_stop(caplog):
    devices, clock = Devices(), Clock()
    devices.quantize = True
    instance = worker(devices, clock, targets={"a": 0.67}, watch=True)
    try:
        assert not devices.writes  # Loading preferences alone must never set volume.
        instance.attach_capture(capture())
        tick(instance)
        assert instance.view.actual.level == 0.7
        assert instance.view.desired == 0.67
        assert instance.view.adjustment.startswith("Adjusted from 33% at ")
        devices.levels["a"] = 0.2
        clock.value += 1.999
        tick(instance)
        assert len(devices.writes) == 1
        clock.value += 0.001
        tick(instance)
        assert len(devices.writes) == 2  # Hidden/tray still enforces a running capture.
        clock.value += 2
        tick(instance)
        assert len(devices.writes) == 2  # Attainable level avoids a quantization loop.
        instance.attach_capture(None)
        devices.levels["a"] = 0.2
        instance.configure(visible=True, watch=True, meter=False)
        tick(instance)
        assert instance.view.actual.level == 0.2
        assert len(devices.writes) == 2
        instance.configure(visible=False, watch=True, meter=False)
        reads = len(devices.reads)
        clock.value += 2
        tick(instance)
        assert len(devices.reads) == reads
    finally:
        instance.close()


def test_volume_errors_are_coalesced_and_capture_failure_suspends_watch(caplog):
    caplog.set_level("INFO", logger="voice_muffin.gui.microphone")
    devices, clock = Devices(), Clock()
    instance = worker(devices, clock, targets={"a": 0.7}, watch=True)
    live_capture = capture()
    try:
        devices.fail_volume = True
        instance.attach_capture(live_capture)
        tick(instance)
        assert "volume unavailable" in instance.view.error
        clock.value += 2
        tick(instance)
        assert sum("volume unavailable" in record.message for record in caplog.records) == 1
        assert not instance.view.capture_failure
        devices.fail_volume = False
        live_capture.stream.active = False
        clock.value += 2
        tick(instance)
        assert instance.view.capture_failure
        assert not devices.writes
    finally:
        instance.close()


def test_stale_inflight_read_and_queued_write_cannot_publish_after_session_change():
    devices, clock = Devices(), Clock()
    instance = worker(devices, clock, targets={"a": 0.7}, watch=True)
    entered, release = threading.Event(), threading.Event()
    read = devices.read_volume

    def blocked_read(endpoint):
        entered.set()
        assert release.wait(2)
        return read(endpoint)

    try:
        devices.read_volume = blocked_read
        instance.configure(visible=True, watch=True, meter=False)
        assert entered.wait(2)
        instance.attach_capture(None)
        generation = instance.view.generation
        release.set()
        tick(instance)
        assert instance.view.generation == generation
        assert not devices.writes
        instance.edit_volume(0.6)
        instance.select("b")
        clock.value += 1
        tick(instance)
        assert instance.view.selected_id == "b"
        assert instance.view.actual.endpoint_id == "b"
        assert not devices.writes
    finally:
        release.set()
        instance.close()


@pytest.mark.parametrize("value, peak", [(0, 0), (16384, 0.5), (-32768, 1), (32767, 32767 / 32768)])
def test_pcm_peak(value, peak):
    assert pcm_peak(struct.pack("<h", value) * 320) == peak
    assert pcm_peak(b"") == 0


def test_meter_is_bounded_opt_in_visible_and_does_not_consume_recognition_audio():
    devices, clock = Devices(), Clock()
    instance = worker(devices, clock)
    live_capture = capture()
    try:
        instance.attach_capture(live_capture)
        pcm = struct.pack("<h", 16384) * 320
        live_capture._callback(pcm, 320, None, None)
        assert live_capture.latest_meter_frame is None
        instance.configure(visible=True, watch=False, meter=True)
        live_capture._callback(pcm, 320, None, None)
        # Match the worker's injected clock; capture's default is real monotonic.
        live_capture.latest_meter_frame = (clock.value, pcm)
        tick(instance)
        assert instance.view.peak == 0.5
        live_capture.latest_meter_frame = (clock.value, bytes(640))
        clock.value += 0.099
        tick(instance)
        assert instance.view.peak == 0.5
        clock.value += 0.0011
        tick(instance)
        assert instance.view.peak == 0
        assert live_capture.queue.qsize() == 2
        assert live_capture.read_chunk(timeout=0).pcm == pcm
        instance.configure(visible=False, watch=False, meter=True)
        assert not live_capture.meter_enabled
        assert live_capture.latest_meter_frame is None
        instance.attach_capture(None)
        assert instance.view.peak == 0
    finally:
        instance.close()


def test_inflight_meter_calculation_cannot_repaint_after_home_is_hidden(monkeypatch):
    from voice_muffin.gui import microphone as module

    devices, clock = Devices(), Clock()
    instance = worker(devices, clock)
    live_capture = capture()
    entered, release = threading.Event(), threading.Event()

    def blocked_peak(pcm):
        entered.set()
        assert release.wait(2)
        return 1.0

    try:
        monkeypatch.setattr(module, "pcm_peak", blocked_peak)
        instance.attach_capture(live_capture)
        live_capture.latest_meter_frame = (clock.value, bytes(640))
        instance.configure(visible=True, watch=False, meter=True)
        assert entered.wait(2)
        instance.configure(visible=False, watch=False, meter=True)
        release.set()
        tick(instance)
        assert instance.view.peak == 0
        assert not live_capture.meter_enabled
    finally:
        release.set()
        instance.close()


def test_explicit_capture_passes_wasapi_conversion_without_changing_pcm(monkeypatch):
    arguments = {}
    settings = []

    class FakeStream(Stream):
        def start(self):
            pass

    def create(**kwargs):
        arguments.update(kwargs)
        return FakeStream()

    def wasapi(**kwargs):
        settings.append(kwargs)
        return "shared conversion"

    monkeypatch.setattr(capture_module, "_load_sounddevice", lambda: SimpleNamespace(
        RawInputStream=create, WasapiSettings=wasapi))
    service = AudioCaptureService(selection=CaptureSelection("endpoint", 22))
    service.start()
    service.stop()
    assert arguments["device"] == 22
    assert arguments["samplerate"] == 16000
    assert arguments["channels"] == 1
    assert arguments["dtype"] == "int16"
    assert settings == [{"exclusive": False, "auto_convert": True}]


def test_unsupported_platform_keeps_default_capture_and_never_imports_windows(monkeypatch):
    from voice_muffin.audio import devices as module

    monkeypatch.setattr(sys, "platform", "linux")
    assert isinstance(module.create_input_device_platform(), UnsupportedInputDevices)
    instance = MicrophoneWorker(None, {}, platform_factory=UnsupportedInputDevices)
    try:
        assert instance.refresh().selected_id is None
        assert instance.resolve(None) is None
        assert not instance.view.supported
    finally:
        instance.close()


def test_windows_mapping_uses_endpoint_ids_and_filters_other_host_apis(monkeypatch):
    from voice_muffin.platform.windows import input_devices as module

    adapter = object.__new__(module.WindowsInputDevices)
    adapter._owner = threading.get_ident()
    adapter._sd = SimpleNamespace(
        query_hostapis=lambda: ({"name": "MME"}, {"name": "Windows WASAPI"}),
        query_devices=lambda: (
            {"name": "Same", "max_input_channels": 1, "hostapi": 0},
            {"name": "Same", "max_input_channels": 1, "hostapi": 1},
            {"name": "Same", "max_input_channels": 1, "hostapi": 1},
            {"name": "Speaker", "max_input_channels": 0, "hostapi": 1},
            {"name": "Speaker loopback", "max_input_channels": 2, "hostapi": 1},
        ),
    )
    calls = []

    def mapping(index, out):
        calls.append(index)
        ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = index + 10
        return 0

    adapter._get_device = mapping
    adapter._is_capture = lambda pointer: pointer.value != 14
    adapter._default_id = lambda: "id-12"
    adapter._id = lambda pointer: f"id-{pointer.value}"
    adapter._endpoint = lambda endpoint: ctypes.c_void_p(1)
    monkeypatch.setattr(module, "_release", lambda pointer: None)
    assert adapter.enumerate() == (InputDevice("id-11", "Same"), InputDevice("id-12", "Same", True))
    assert adapter.resolve_capture("id-12").portaudio_index == 2
    assert calls == [1, 2, 4, 1, 2, 4]


def test_home_cards_stack_scroll_and_offer_keyboard_volume_controls():
    import customtkinter as ctk

    from voice_muffin.gui.flat_widgets import PaperScrollableFrame
    from voice_muffin.gui.layout import GuiLayout
    from voice_muffin.gui.microphone import MicrophoneView
    from voice_muffin.gui.presenter import Presenter
    from voice_muffin.gui.shell import _HOME_SIZE, VoiceMuffinShell

    shell = object.__new__(VoiceMuffinShell)
    card = None
    try:
        ctk.CTk.__init__(shell)
    except TclError:
        pytest.skip("Tk display unavailable")
    try:
        shell.withdraw()
        shell.wm_attributes("-alpha", 0)
        shell._preferences = GuiPreferences()
        shell._show_home_diagnostics = False
        shell._presenter = Presenter()
        layout = GuiLayout(shell)
        # Without the native resize observer, width commits wait out a 400 ms
        # debounce; marking it native commits them on the next idle instead.
        layout.native_available = True
        shell._home_page = PaperScrollableFrame(shell, layout=layout)
        shell._home_page.pack(fill="both", expand=True)
        shell._build_home_page()
        # Tk caps a window at the virtual screen by default; CI's is 1024 wide,
        # narrower than the side-by-side layout needs.
        shell.maxsize(4000, 4000)
        shell.deiconify()
        shell.geometry(f"{_HOME_SIZE[0]}x{_HOME_SIZE[1]}")
        shell.update()
        shell.update()
        assert not shell._home_stacked
        # Side by side, Model fills the left column under Status, ending with Audio.
        assert shell._model_island.grid_info()["row"] == 1
        assert shell._model_island.grid_info()["column"] == 0
        assert shell._microphone_card.grid_info()["rowspan"] == 2

        # Without a worker the same row reports GPU use but can't toggle it.
        toggle = shell._gpu_checkbox
        assert toggle.winfo_ismapped() and toggle.cget("state") == "disabled"
        assert toggle.cget("command") is None
        shell._applied_options = {}
        for active in (True, False):
            shell._presenter.state.cuda_in_use = active
            shell._render_cuda_state()
            assert bool(toggle.get()) == active

        def bottom(widget: Any) -> int:
            return int(widget.winfo_y() + widget.winfo_height())

        def right(widget: Any) -> int:
            return int(widget.winfo_x() + widget.winfo_width())

        assert right(shell._stats_island) == right(shell._microphone_card)
        help_card = shell._help_island
        assert help_card.winfo_y() == shell._stats_island.winfo_y()
        # A taller table must not stretch the buttons or leave blank space inside the card.
        assert help_card.winfo_height() == help_card.winfo_reqheight()
        assert help_card.winfo_x() == shell._settings_island.winfo_x()
        assert right(help_card) == right(shell._settings_island)
        # The bottom inset tracks the side inset even when Home has spare height.
        content = shell._home_page.content
        assert content.winfo_height() - bottom(shell._stats_island) == shell._stats_island.winfo_x()
        table = shell._usage_table
        count = ("voice_muffin_keys", "all_time", "count")
        average = ("voice_muffin_keys", "all_time", "average")
        normal_font = table.itemcget(table.item(average), "font")
        # The all-time keyboard total spans the full period, even as its digits grow.
        left, end = table.column_bounds(8)[0], table.column_bounds(9)[1]
        table.set_texts({
            count: "123,456,789,012",
            average: "88,888/day weekdays\n88,888/day weekends",
        })
        shell.update()
        assert (table.column_bounds(8)[0], table.column_bounds(9)[1]) == (left, end)
        assert table.coords(table.item(count))[0] == (left + end) // 2
        x0, _, x1, _ = table.bbox(table.item(count))
        assert left <= x0 < x1 <= end
        # Five-digit daily averages should fit without shrinking at Home's normal width.
        left, end = table.column_bounds(11)
        x0, _, x1, _ = table.bbox(table.item(average))
        assert left < x0 < x1 < end
        assert table.itemcget(table.item(average), "font") == normal_font
        assert right(shell._stats_island) == right(shell._microphone_card)
        assert bottom(shell._model_island) == bottom(shell._microphone_card)
        assert shell._status_island.winfo_height() < shell._microphone_card.winfo_height()
        shell.geometry("620x600")
        shell.update()
        shell.update()
        assert shell._home_stacked
        # Status, Model, Audio, then Settings, each as wide as the page.
        assert shell._model_island.grid_info()["row"] == 1
        assert shell._microphone_card.grid_info()["row"] == 2
        assert shell._settings_island.grid_info()["row"] == 3
        assert bottom(shell._settings_island) < help_card.winfo_y()
        assert bottom(help_card) < shell._stats_island.winfo_y()
        assert help_card.winfo_width() == shell._settings_island.winfo_width()
        assert shell._microphone_card.grid_info()["rowspan"] == 1
        assert shell._microphone_card.winfo_width() == shell._status_island.winfo_width()
        assert right(shell._stats_island) == right(shell._microphone_card)
        assert shell._home_page._parent_canvas.yview() != (0, 1)
        card = shell._microphone_card
        card.render(MicrophoneView(supported=True, selected_id="a", targets=(("a", 0.7),),
                                   actual=VolumeSnapshot("a", 0.33, True)), running=False, busy=False)
        edits = []
        card._volume = lambda level, final: edits.append((level, final))
        card._step(1)
        assert edits == [(0.71, True)]
        assert card.actual.cget("state") == "disabled"
        assert "33%" in card.actual_text.cget("text")
        assert "Windows muted" in card.actual_text.cget("text")
        # The status line reports problems only, never the routine watching state.
        assert card.status.winfo_manager() == ""
        card.watch.select()
        card.render(MicrophoneView(supported=True, error="Device unavailable"), running=False, busy=False)
        assert card.status.cget("text") == "Device unavailable"
        assert card.status.winfo_manager() == "grid"
        # The input level setting lives in Settings and shows or hides the Audio level bar.
        assert shell._meter_checkbox.master is shell._settings_island
        card.show_level(False)
        assert card.level.winfo_manager() == ""
        card.show_level(True)
        assert card.level.winfo_manager() == "grid"
    finally:
        shell.destroy()
        # Tk variables must be finalized on this thread before worker-side GC runs.
        card = None
        del shell
        gc.collect()


def test_microphone_evidence_persists_exact_fields_and_rotates(tmp_path, monkeypatch):
    from voice_muffin.gui import error_reporting

    path = tmp_path / "microphone.log"
    line = "input_volume device='exact endpoint' requested=0.7 observed=0.7 previous=0.33 corrected=True error=None"
    error_reporting.write_microphone_diagnostic(line, path=path)
    assert line in path.read_text(encoding="utf-8")
    monkeypatch.setattr(error_reporting, "_MAX_REPORT_BYTES", 1)
    error_reporting.write_microphone_diagnostic("next evidence", path=path)
    assert line in path.with_name("microphone.log.1").read_text(encoding="utf-8")
    assert "next evidence" in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("export_available", [False, True])
def test_bundle_verification_checks_export_from_sounddevices_exact_dll(monkeypatch, export_available):
    from voice_muffin.platform.windows import portable_entry

    sd = SimpleNamespace(_libname="exact-loaded-portaudio.dll", get_portaudio_version=lambda: (19, "PA"))
    loaded = []

    def load(path):
        loaded.append(path)
        return SimpleNamespace(PaWasapi_GetIMMDevice=object()) if export_available else SimpleNamespace()

    # Replace this verifier's module bindings without altering other native workers.
    monkeypatch.setattr(portable_entry, "importlib", SimpleNamespace(import_module=lambda name: sd))
    monkeypatch.setattr(portable_entry, "ctypes", SimpleNamespace(CDLL=load))
    if export_available:
        assert portable_entry._verify_portaudio()["wasapi_endpoint_mapping"] is True
    else:
        with pytest.raises(AttributeError):
            portable_entry._verify_portaudio()
    assert loaded == [sd._libname]


class DeviceBuilder(_FakeBuilder):
    def __init__(self):
        super().__init__()
        self.selections = []
        self.fail = set()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.block = False

    def __call__(self, environment, options, progress):
        bundle = super().__call__(environment, options, progress)
        self.selections.append(options.capture_selection)
        service = AudioCaptureService()
        bundle.session.audio_capture = service
        start, stop = bundle.session.start, bundle.session.stop

        def start_capture():
            assert not any(item.audio_capture.active for item in self.sessions)
            if options.capture_selection.endpoint_id in self.fail:
                raise OSError("cannot start this input")
            service.stream = Stream()
            if self.block:
                self.entered.set()
                assert self.release.wait(2)
            start()

        def stop_capture():
            service.stop()
            return stop()

        bundle.session.start, bundle.session.stop = start_capture, stop_capture
        return bundle


def session_workers(instance, builder):
    messages = queue.Queue()
    environment = _environment()
    workers = GuiWorkers(messages, EnvironmentOptions(), SessionOptions(), microphone=instance,
                         environment_loader=lambda options, progress: environment,
                         session_builder=builder)
    assert workers.bootstrap()
    _wait_for(messages, SessionReadyMsg)
    assert workers.start_session()
    _wait_for(messages, SessionReadyMsg)
    return workers, messages, environment


def test_switch_reuses_models_commits_on_start_and_restores_asleep_state():
    devices, clock = Devices(), Clock()
    instance = worker(devices, clock)
    builder = DeviceBuilder()
    workers, messages, environment = session_workers(instance, builder)
    try:
        builder.sessions[0].mic_state = "asleep"
        assert workers.change_input_device("b", running=True)
        changed, _ = _wait_for(messages, InputDeviceChangedMsg)
        assert changed.endpoint_id == "b"
        assert changed.error_text is None
        assert builder.sessions[0].stopped
        assert builder.sessions[-1].started
        assert builder.sessions[-1].mic_state == "asleep"
        assert workers.environment is environment
        assert all(item is environment for item in builder.environments)
        assert builder.selections[-1].endpoint_id == "b"
        assert instance.view.selected_id == "b"
    finally:
        workers.shutdown()
        _wait_for(messages, SessionStoppedMsg)


def test_saved_concrete_selection_is_resolved_before_gui_auto_start(tmp_path):
    from tests.test_gui_auto_start import _shell

    devices, clock = Devices(), Clock()
    instance = worker(devices, clock, selected="b")
    builder = DeviceBuilder()
    path = tmp_path / "gui.json"
    save_gui_preferences(GuiPreferences(auto_start=True, selected_input_device="b"), path)
    shell = _shell(path)
    environment = _environment()
    workers = GuiWorkers(shell._messages, EnvironmentOptions(), SessionOptions(), microphone=instance,
                         environment_loader=lambda options, progress: environment,
                         session_builder=builder)
    shell._workers = workers
    try:
        shell._begin_bootstrap()
        ready, _ = _wait_for(shell._messages, SessionReadyMsg)
        assert not builder.sessions[0].started
        shell._messages.put(ready)
        shell._pump_once()
        # The pump can also consume the start-ready message if the worker finishes quickly.
        if shell._presenter.state.phase != "running":
            started, _ = _wait_for(shell._messages, SessionReadyMsg)
            shell._messages.put(started)
            shell._pump_once()
        assert shell._presenter.state.phase == "running"
        assert builder.sessions[0].started
        assert builder.selections[0].endpoint_id == "b"
        assert instance.view.selected_id == "b"
    finally:
        workers.shutdown()
        _wait_for(shell._messages, SessionStoppedMsg)


@pytest.mark.parametrize("restore_fails", [False, True])
def test_switch_failure_rolls_back_or_leaves_retry(restore_fails):
    devices, clock = Devices(), Clock()
    instance = worker(devices, clock)
    builder = DeviceBuilder()
    workers, messages, _ = session_workers(instance, builder)
    try:
        builder.fail = {"a", "b"} if restore_fails else {"b"}
        assert workers.change_input_device("b", running=True)
        result, _ = _wait_for(messages, BootstrapFailedMsg if restore_fails else InputDeviceChangedMsg)
        assert result.error_text
        assert instance.view.selected_id == "a"
        assert (workers.bundle is None) == restore_fails
        if not restore_fails:
            assert builder.sessions[-1].started
    finally:
        workers.shutdown()
        _wait_for(messages, SessionStoppedMsg)


@pytest.mark.parametrize("exit_requested", [False, True])
def test_stop_and_exit_cancel_pending_switch_restart(exit_requested):
    devices, clock = Devices(), Clock()
    instance = worker(devices, clock)
    builder = DeviceBuilder()
    workers, messages, _ = session_workers(instance, builder)
    try:
        builder.block = True
        assert workers.change_input_device("b", running=True)
        assert builder.entered.wait(2)
        assert workers.shutdown() if exit_requested else workers.stop_session()
        builder.release.set()
        _wait_for(messages, SessionStoppedMsg)
        assert workers.bundle is None
        assert not any(item.audio_capture.active for item in builder.sessions)
        assert instance.view.selected_id == "a"
        assert not any(isinstance(message, InputDeviceChangedMsg) and message.endpoint_id == "b"
                       for message in list(messages.queue))
    finally:
        builder.release.set()
        if not exit_requested:
            workers.shutdown()
            _wait_for(messages, SessionStoppedMsg)


class NamedDevices(Devices):
    """Devices whose friendly names can differ, for re-finding a changed endpoint ID."""

    def __init__(self, names):
        super().__init__()
        self.names = names

    def enumerate(self, *, refresh=False):
        return tuple(InputDevice(endpoint, self.names[endpoint], endpoint == "a")
                     for endpoint in self.indices)


def named_worker(devices, *, selected="old", name="Headset", targets=None, lines=None):
    def factory():
        devices.owner = threading.get_ident()
        return devices

    return MicrophoneWorker(selected, targets or {}, selected_name=name, platform_factory=factory,
                            monotonic=Clock(), diagnostic_sink=None if lines is None else lines.append)


def test_preferences_round_trip_selected_device_name(tmp_path):
    path = tmp_path / "gui.json"
    preferences = GuiPreferences(selected_input_device="b", selected_input_device_name="Headset")
    save_gui_preferences(preferences, path)
    assert load_gui_preferences(path) == preferences
    with pytest.raises(ValueError):
        GuiPreferences(selected_input_device_name="")


def test_missing_saved_id_is_replaced_by_the_only_device_with_its_name():
    devices, lines = NamedDevices({"a": "Webcam", "b": "Headset"}), []
    instance = named_worker(devices, targets={"old": 0.99}, lines=lines)
    try:
        refreshed = instance.refresh(refresh_inventory=False)
        assert refreshed.selected_id == "b"
        assert "old" in refreshed.note and "b (Headset)" in refreshed.note
        assert instance.view.selected_id == "b"
        assert not instance.view.unavailable
        assert instance.view.desired == 0.99  # The same microphone keeps its desired volume.
        assert "Headset" in instance.view.notice
        assert instance.resolve("b").portaudio_index == 9
        assert instance.device_name("b") == instance.device_name("old") == "Headset"
        assert lines[0] == ("input_device_adopted previous='old' selected='b' name='Headset' "
                            "reason=saved_id_missing_unique_name")
        assert not devices.writes
        # A later refresh keeps the re-found device without reporting it again.
        assert instance.refresh().note is None
        instance.select("a")
        assert instance.view.notice == ""
    finally:
        instance.close()


def test_refresh_refinds_a_device_renumbered_while_running():
    devices = NamedDevices({"a": "Webcam", "b": "Headset", "c": "Headset"})
    devices.indices = {"a": 7, "b": 9}
    instance = named_worker(devices, selected="b")
    try:
        instance.refresh(refresh_inventory=False)
        devices.indices, devices.levels["c"] = {"a": 7, "c": 11}, 0.4  # e.g. another USB port
        refreshed = instance.refresh()
        assert refreshed.selected_id == "c"
        assert "b is missing" in refreshed.note
    finally:
        instance.close()


@pytest.mark.parametrize("names, saved_name", [
    ({"a": "Headset", "b": "Headset"}, "Headset"),  # Ambiguous: never guess between twins.
    ({"a": "Webcam", "b": "Speakerphone"}, "Headset"),
    ({"a": "Webcam", "b": "Headset"}, None),
])
def test_missing_saved_id_stays_missing_without_a_unique_name_match(names, saved_name):
    lines = []
    instance = named_worker(NamedDevices(names), name=saved_name, targets={"old": 0.99}, lines=lines)
    try:
        refreshed = instance.refresh(refresh_inventory=False)
        assert refreshed.selected_id == "old"
        assert refreshed.note is None
        assert instance.view.selected_id == "old"
        assert instance.view.unavailable
        assert instance.view.notice == ""
        assert instance.device_name("old") == saved_name
        assert not any(line.startswith("input_device_adopted") for line in lines)
    finally:
        instance.close()


def test_bootstrap_starts_on_the_refound_device_and_reports_it():
    instance = named_worker(NamedDevices({"a": "Webcam", "b": "Headset"}))
    builder = DeviceBuilder()
    messages = queue.Queue()
    workers = GuiWorkers(messages, EnvironmentOptions(), SessionOptions(), microphone=instance,
                         environment_loader=lambda options, progress: _environment(),
                         session_builder=builder)
    try:
        assert workers.bootstrap()
        _ready, delivered = _wait_for(messages, SessionReadyMsg)
        changed = next(message for message in delivered if isinstance(message, InputDeviceChangedMsg))
        assert changed.endpoint_id == "b"
        assert "old" in changed.note
        assert builder.selections[0].endpoint_id == "b"
    finally:
        workers.shutdown()
        _wait_for(messages, SessionStoppedMsg)


def test_device_change_saves_endpoint_name_and_keeps_name_of_missing_device(tmp_path):
    from tests.test_gui_auto_start import _shell

    path = tmp_path / "gui.json"
    save_gui_preferences(GuiPreferences(selected_input_device="old",
                                        selected_input_device_name="Headset"), path)
    instance = named_worker(NamedDevices({"a": "Webcam", "b": "Speakerphone"}))
    shell = _shell(path)
    shell._microphone = instance
    shell._microphone_save_after = None
    shell._input_transition = True
    shell._pump_microphone = lambda: None
    try:
        instance.refresh(refresh_inventory=False)
        shell._messages.put(InputDeviceChangedMsg("old"))
        shell._pump_once()
        assert load_gui_preferences(path).selected_input_device_name == "Headset"
        shell._messages.put(InputDeviceChangedMsg("b"))
        shell._pump_once()
        saved = load_gui_preferences(path)
        assert (saved.selected_input_device, saved.selected_input_device_name) == ("b", "Speakerphone")
        shell._messages.put(InputDeviceChangedMsg("old", note="re-found"))
        shell._pump_once()
        assert shell._presenter.state.activity[-1] == "input_device note='re-found'"
    finally:
        instance.close()


@pytest.mark.parametrize("auto_start", [False, True])
def test_failure_screen_picker_appears_only_for_missing_microphone_and_honors_auto_start(
        tmp_path, auto_start):
    from tests.test_gui_auto_start import _shell

    path = tmp_path / "gui.json"
    save_gui_preferences(GuiPreferences(auto_start=auto_start), path)
    instance = named_worker(NamedDevices({"a": "Webcam", "b": "Speakerphone"}))
    shell = _shell(path)
    shell._microphone = instance
    shell._input_transition = False
    switches = []

    def change_input_device(endpoint_id, *, running):
        switches.append((endpoint_id, running))
        return True

    shell._workers.change_input_device = change_input_device
    try:
        instance.refresh(refresh_inventory=False)
        state = shell._presenter.state
        state.phase = "failed"
        assert not shell._splash_microphone_missing()  # The runtime must be loaded first.
        state.environment_ready = True
        assert shell._splash_microphone_missing()
        shell._splash_microphone_menu = SimpleNamespace(get=lambda: "Speakerphone")
        shell._splash_microphone_labels = {"Webcam — default": "a", "Speakerphone": "b"}
        shell._on_splash_microphone()
        assert switches == [("b", auto_start)]
        assert state.phase == ("starting" if auto_start else "loading")
        instance.select("a")
        assert not shell._splash_microphone_missing()
    finally:
        instance.close()


def test_failure_screen_picker_lists_devices_and_preselects_windows_default():
    import customtkinter as ctk

    from voice_muffin.gui.microphone import MicrophoneView
    from voice_muffin.gui.shell import VoiceMuffinShell

    shell = object.__new__(VoiceMuffinShell)
    try:
        ctk.CTk.__init__(shell)
    except TclError:
        pytest.skip("Tk display unavailable")
    try:
        shell.withdraw()
        shell._applied_options = {}
        shell._input_transition = False
        devices = (InputDevice("a", "Webcam"), InputDevice("b", "Headset", True))
        shell._microphone = SimpleNamespace(view=MicrophoneView(supported=True, devices=devices,
                                                                 selected_id="old"))
        frame = ctk.CTkFrame(shell)
        shell._build_splash_microphone(frame)
        shell._render_splash_microphone()
        menu = shell._splash_microphone_menu
        assert menu.get() == "Headset — default"
        assert shell._splash_microphone_labels[menu.get()] == "b"
        assert shell._splash_microphone_use.cget("state") == "normal"
        shell._cycle_splash_microphone(1)
        assert menu.get() == "Webcam"
        shell._microphone = SimpleNamespace(view=MicrophoneView(supported=True, selected_id="old"))
        shell._render_splash_microphone()
        assert menu.get() == "No microphones found"
        assert shell._splash_microphone_use.cget("state") == "disabled"
    finally:
        shell.destroy()
        del shell
        gc.collect()
