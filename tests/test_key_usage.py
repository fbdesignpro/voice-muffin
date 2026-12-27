# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import importlib
import json
import threading
import time
from datetime import date
from unittest.mock import Mock

import pytest

from voice_muffin.commands.model import Chord
from voice_muffin.gui.key_stats_worker import KeyStatsWorker
from voice_muffin.gui.usage_stats import KeyUsage, UsageStatsRecorder
from voice_muffin.platform.windows.input_monitor import PhysicalKeySnapshot, WindowsInputMonitor
from voice_muffin.platform.windows.keyboard import (
    KeyboardController,
    MarkedKeyEvent,
    SendInputError,
)


def test_generated_keys_include_all_submission_paths_and_exclude_ups_and_mouse() -> None:
    counts: list[int] = []
    keyboard = KeyboardController(
        send_input=lambda requested, *_: requested, key_down_observer=counts.append,
    )
    keyboard.type_text("a\U0001f600\n")  # UTF-16 surrogate pair emits two key downs.
    keyboard.tap_chord(Chord(key="c", mods=("ctrl",)), repeat=3)
    keyboard.modifier_down("shift")
    keyboard.modifier_down("shift")
    keyboard.modifier_up("shift")
    keyboard.send_marked_key_events((MarkedKeyEvent("left", "down"), MarkedKeyEvent("left", "up")))
    keyboard.deliver_text(
        "ab", cancel=None, deadline_monotonic=time.monotonic() + 10, chunk_utf16_units=2,
    )
    keyboard.click_mouse("left")
    keyboard.wheel_mouse("up")
    assert sum(counts) == 12


@pytest.mark.parametrize("inserted, expected", [(0, 0), (1, 1), (2, 1), (3, 2)])
def test_only_inserted_downs_count_even_when_delivery_fails(inserted, expected) -> None:
    counts: list[int] = []
    calls = 0

    def send(requested, *_):
        nonlocal calls
        calls += 1
        return inserted if calls == 1 else requested

    keyboard = KeyboardController(send_input=send, key_down_observer=counts.append)
    with pytest.raises(SendInputError):
        keyboard.send_marked_key_events((
            MarkedKeyEvent("shift", "down"), MarkedKeyEvent("shift", "up"),
            MarkedKeyEvent("right", "down"), MarkedKeyEvent("right", "up"),
        ))
    assert sum(counts) == expected


def test_reporting_failure_cannot_interrupt_input() -> None:
    observer = Mock(side_effect=RuntimeError("unavailable"))
    keyboard = KeyboardController(send_input=lambda requested, *_: requested,
                                  key_down_observer=observer)
    keyboard.tap_chord(Chord(key="enter"))
    observer.assert_called_once_with(1)


def test_daily_totals_and_distinct_active_weekday_weekend_averages(tmp_path) -> None:
    day = [date(2026, 11, 13)]  # Friday.
    recorder = UsageStatsRecorder.load(tmp_path / "stats.json", today=lambda: day[0])
    for when, count in ((day[0], 10), (day[0], 20), (date(2026, 11, 14), 8),
                        (date(2026, 11, 16), 50), (date(2026, 12, 1), 40)):
        recorder.record_keys("voice_muffin", count, day=when)
    recorder.record_keys("physical", 9, day=day[0])
    usage = recorder.stats.voice_muffin_keys
    assert usage.count("today", day[0]) == 30
    assert usage.count("month", day[0]) == 88
    assert usage.count("all_time", day[0]) == 128
    assert usage.daily_average(weekend=False) == 40
    assert usage.daily_average(weekend=True) == 8
    assert recorder.stats.physical_keys.daily_average(weekend=True) == 0
    recorder.flush()
    reloaded = UsageStatsRecorder.load(tmp_path / "stats.json", today=lambda: day[0])
    assert reloaded.stats == recorder.stats
    day[0] = date(2027, 1, 1)
    assert recorder.stats.voice_muffin_keys.count("today", day[0]) == 0
    assert recorder.stats.voice_muffin_keys.count("month", day[0]) == 0
    assert recorder.stats.voice_muffin_keys.count("all_time", day[0]) == 128
    assert recorder.stats.all_time.total.count == 0


def test_new_fields_start_empty_without_losing_audio_history(tmp_path) -> None:
    path = tmp_path / "stats.json"
    recorder = UsageStatsRecorder.load(path)
    recorder.record_voice_muffin_keys(2)
    recorder.flush()
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["all_time"]["text"] = {"count": 5, "audio_ms": 1234}
    del payload["voice_muffin_keys"], payload["physical_keys"]
    path.write_text(json.dumps(payload), encoding="utf-8")
    stats = UsageStatsRecorder.load(path).stats
    assert stats.voice_muffin_keys == stats.physical_keys == KeyUsage()
    assert stats.all_time.text.count == 5


def test_simultaneous_sources_and_flushes_cannot_lose_counts(tmp_path) -> None:
    path = tmp_path / "stats.json"
    recorder = UsageStatsRecorder.load(path)

    def record(source):
        for _ in range(100):
            recorder.record_keys(source, 1)
            recorder.flush()

    threads = [threading.Thread(target=record, args=(source,))
               for source in ("voice_muffin", "physical")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
        assert not thread.is_alive()
    stats = UsageStatsRecorder.load(path).stats
    assert sum(stats.voice_muffin_keys.by_day.values()) == 100
    assert sum(stats.physical_keys.by_day.values()) == 100


def test_worker_samples_without_a_voice_session_and_flushes_final_batch(tmp_path) -> None:
    recorder = UsageStatsRecorder.load(tmp_path / "stats.json", defer_saves=True)
    monitor = Mock(spec=WindowsInputMonitor)
    sampled = threading.Event()

    def sample():
        count = 1 if not sampled.is_set() else 0
        sampled.set()
        return PhysicalKeySnapshot({date(2026, 11, 13): count}, "ready")

    monitor.sample.side_effect = sample
    messages: list[object] = []
    worker = KeyStatsWorker(recorder, messages.append, monitor=monitor, physical_enabled=True)
    worker.start()
    assert sampled.wait(2)
    recorder.record_voice_muffin_keys(2)
    worker.close()
    monitor.stop.assert_called_once()
    stats = UsageStatsRecorder.load(tmp_path / "stats.json").stats
    assert sum(stats.physical_keys.by_day.values()) == 1
    assert sum(stats.voice_muffin_keys.by_day.values()) == 2
    assert messages


def test_unverified_physical_monitor_never_starts_but_generated_keys_are_saved(tmp_path) -> None:
    recorder = UsageStatsRecorder.load(tmp_path / "stats.json", defer_saves=True)
    monitor = Mock(spec=WindowsInputMonitor)
    worker = KeyStatsWorker(recorder, lambda _: None, monitor=monitor, physical_enabled=False)
    worker.start()
    recorder.record_voice_muffin_keys(3)
    worker.close()
    monitor.start.assert_not_called()
    monitor.sample.assert_not_called()
    assert sum(UsageStatsRecorder.load(tmp_path / "stats.json").stats.voice_muffin_keys.by_day.values()) == 3


def _start_monitor():
    pytest.importorskip("voice_muffin.platform.windows._hooks_native")
    monitor = WindowsInputMonitor()
    monitor.start()
    assert monitor.status == "ready"
    return monitor


def test_native_physical_filter_and_session_lifetime_are_independent() -> None:
    monitor = _start_monitor()
    native = importlib.import_module("voice_muffin.platform.windows._hooks_native")
    source = monitor._source
    assert source is not None
    handle = source._handle
    try:
        assert native._test_installed_mask(handle) == 2  # Only the keyboard hook while idle.
        native._test_keyboard_batch(handle, 3)
        native._test_keyboard_batch(handle, 4, 0x10)  # LLKHF_INJECTED, any process.
        native._test_keyboard_batch(handle, 5, 0, 0, 1)  # Key-up.
        assert sum(monitor.sample().by_day.values()) == 3
        assert monitor.sample().by_day == {}
        first = monitor.acquire(123).source
        assert first is not None
        assert first.diagnostics().running
        assert native._test_installed_mask(handle) == 7
        native._test_keyboard_batch(handle, 2, 0x10, 123)
        assert first.counts()["keyboard"] == 0  # Own injected input is not invalidation.
        native._test_keyboard_batch(handle, 2, 0x10, 456)
        assert first.counts()["keyboard"] == 2  # Other injection still invalidates context.
        assert monitor.sample().by_day == {}
        first.stop()
        assert native._test_installed_mask(handle) == 2
        native._test_keyboard_batch(handle, 7)
        assert sum(monitor.sample().by_day.values()) == 7
        assert not first.is_running()
        assert not first.diagnostics().running
        assert first.counts()["keyboard"] == 2
        second = monitor.acquire(789).source
        assert second is not None and second.counts()["keyboard"] == 0
        native._test_keyboard_batch(handle, 1)
        assert second.counts()["keyboard"] == 1
        assert first.counts()["keyboard"] == 2
        second.stop()
        second.stop()
    finally:
        monitor.stop()


def test_native_day_buckets_preserve_dates_across_midnight_and_count_bursts() -> None:
    monitor = _start_monitor()
    native = importlib.import_module("voice_muffin.platform.windows._hooks_native")
    source = monitor._source
    assert source is not None
    try:
        native._test_physical_day(source._handle, 20261231)
        native._test_physical_day(source._handle, 20270101)
        assert monitor.sample().by_day == {date(2026, 12, 31): 1, date(2027, 1, 1): 1}
        native._test_keyboard_batch(source._handle, 100000)
        assert sum(monitor.sample().by_day.values()) == 100000
    finally:
        monitor.stop()
