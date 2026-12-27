# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Compare key statistics with a baseline using an isolated F24 receiver window.

Run with the included venv: python -m voice_muffin.devtools.benchmark_key_stats
The receiver consumes the test keys; changing focus aborts the input phase.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib
import json
import math
import queue
import sys
import tempfile
import threading
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any

from voice_muffin.commands.model import Chord
from voice_muffin.gui.key_stats_worker import KeyStatsWorker
from voice_muffin.gui.usage_stats import UsageStatsRecorder
from voice_muffin.platform.windows.keyboard import KeyboardController


class _Memory(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD),
                *[(name, ctypes.c_size_t) for name in (
                    "peak_working", "working", "peak_paged", "paged", "peak_nonpaged",
                    "nonpaged", "pagefile", "peak_pagefile", "private",
                )]]


def _windows_library(name: str) -> Any:
    factory = getattr(ctypes, "WinDLL", None)
    if factory is None:
        raise OSError("This benchmark requires Windows")
    return factory(name, use_last_error=True)


def _windows_error() -> OSError:
    return getattr(ctypes, "WinError", OSError)(getattr(ctypes, "get_last_error", lambda: 0)())


def _private_bytes() -> int:
    kernel = _windows_library("kernel32")
    psapi = _windows_library("psapi")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.POINTER(_Memory), wintypes.DWORD)
    memory = _Memory()
    memory.cb = ctypes.sizeof(memory)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(memory), memory.cb):
        raise _windows_error()
    return int(memory.private)


class _Receiver:
    """A dedicated message loop acknowledges only the benchmark's F24 downs."""

    def __init__(self) -> None:
        self.ready = threading.Event()
        self.delivered = threading.Event()
        self.hwnd = 0
        self.sent_at = 0.0
        self.latencies: list[float] = []
        self.error: BaseException | None = None
        self.user = _windows_library("user32")
        self.user.GetForegroundWindow.restype = wintypes.HWND
        self.user.SetForegroundWindow.argtypes = (wintypes.HWND,)
        self.user.ShowWindow.argtypes = (wintypes.HWND, ctypes.c_int)
        self.user.PostMessageW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
        self.previous = self.user.GetForegroundWindow()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        try:
            user = self.user
            callback_type = getattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE)(
                ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
            )

            class WindowClass(ctypes.Structure):
                _fields_ = [("style", wintypes.UINT), ("proc", callback_type),
                            ("class_extra", ctypes.c_int), ("window_extra", ctypes.c_int),
                            ("instance", wintypes.HINSTANCE), ("icon", wintypes.HICON),
                            ("cursor", wintypes.HANDLE), ("background", wintypes.HBRUSH),
                            ("menu", wintypes.LPCWSTR), ("name", wintypes.LPCWSTR)]

            user.DefWindowProcW.argtypes = (
                wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
            )
            user.DefWindowProcW.restype = ctypes.c_ssize_t

            @callback_type
            def callback(hwnd, message, wparam, lparam):
                if message == 0x100 and wparam == 0x87:  # WM_KEYDOWN, VK_F24.
                    self.latencies.append((time.perf_counter() - self.sent_at) * 1000)
                    self.delivered.set()
                    return 0
                if message == 0x10:  # WM_CLOSE.
                    user.DestroyWindow(hwnd)
                    return 0
                if message == 2:  # WM_DESTROY.
                    user.PostQuitMessage(0)
                    return 0
                return user.DefWindowProcW(hwnd, message, wparam, lparam)

            window_class = WindowClass()
            window_class.proc = callback
            window_class.name = f"VoiceMuffinKeyBenchmark{threading.get_ident()}"
            user.RegisterClassW.argtypes = (ctypes.POINTER(WindowClass),)
            if not user.RegisterClassW(ctypes.byref(window_class)):
                raise _windows_error()
            user.CreateWindowExW.argtypes = (
                wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, ctypes.c_void_p,
            )
            user.CreateWindowExW.restype = wintypes.HWND
            self.hwnd = user.CreateWindowExW(
                0x80, window_class.name,
                "Voice Muffin key performance check - closes automatically; keep focus here",
                0x00CF0000, 100, 100, 740, 120, None, None, None, None,
            )
            if not self.hwnd:
                raise _windows_error()
            user.DestroyWindow.argtypes = (wintypes.HWND,)
            self.ready.set()
            message = wintypes.MSG()
            while user.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
                user.TranslateMessage(ctypes.byref(message))
                user.DispatchMessageW(ctypes.byref(message))
            user.UnregisterClassW(window_class.name, None)
        except Exception as error:  # noqa: BLE001 -- hand thread failures back to the caller.
            self.error = error
            self.ready.set()

    def start(self) -> None:
        self.thread.start()
        if not self.ready.wait(5) or self.error is not None:
            raise RuntimeError(f"receiver startup failed: {self.error}")

    def show(self) -> None:
        self.user.ShowWindow(self.hwnd, 5)
        self.user.SetForegroundWindow(self.hwnd)
        time.sleep(0.2)

    def send(self, keyboard: KeyboardController) -> None:
        if self.user.GetForegroundWindow() != self.hwnd:
            raise RuntimeError("Test receiver lost focus; no further keys were injected")
        self.delivered.clear()
        self.sent_at = time.perf_counter()
        keyboard.tap_chord(Chord(key="f24"))
        if not self.delivered.wait(1):
            raise RuntimeError("F24 delivery timed out")

    def close(self) -> None:
        if self.hwnd:
            self.user.PostMessageW(self.hwnd, 0x10, 0, 0)
        self.thread.join(2)
        if self.previous:
            self.user.SetForegroundWindow(self.previous)


def _percentile(values: list[float], fraction: float) -> float:
    return sorted(values)[max(0, math.ceil(len(values) * fraction) - 1)] if values else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--rate", type=int, default=20)
    parser.add_argument("--phase", choices=("all", "idle", "active"), default="all")
    parser.add_argument("--counter-only", action="store_true",
                        help="Replay native counters without desktop input; does not verify latency")
    args = parser.parse_args()
    if sys.platform != "win32" or args.seconds <= 0 or args.repeats < 1 or args.rate < 1:
        parser.error("requires Windows and positive duration, repeat count and rate")
    native = importlib.import_module("voice_muffin.platform.windows._hooks_native")
    receiver = None if args.counter_only else _Receiver()
    if receiver is not None:
        receiver.start()
    measurements: list[dict[str, Any]] = []
    try:
        with tempfile.TemporaryDirectory(prefix="voice-muffin-key-benchmark-") as directory:
            for repetition in range(args.repeats):
                phases = (False, True) if args.phase == "all" else (args.phase == "active",)
                for active in phases:
                    if active and receiver is not None:
                        receiver.show()
                    for enabled in (False, True):
                        messages: queue.Queue[Any] = queue.Queue()
                        recorder = UsageStatsRecorder.load(
                            Path(directory) / f"{repetition}-{active}-{enabled}.json", defer_saves=True,
                        )
                        worker = KeyStatsWorker(
                            recorder, messages.put, physical_enabled=True,
                        ) if enabled else None
                        memory_before = _private_bytes()
                        if worker is not None:
                            worker.start()
                            # Establish readiness before timing the steady-state pipeline.
                            deadline = time.monotonic() + 2
                            while worker.monitor.status == "not_started" and time.monotonic() < deadline:
                                time.sleep(0.01)
                            if worker.monitor.status != "ready":
                                raise RuntimeError(worker.monitor.status)
                        memory_delta = _private_bytes() - memory_before
                        keyboard = KeyboardController(
                            send_input=(lambda requested, *_: requested) if args.counter_only else None,
                            key_down_observer=recorder.record_voice_muffin_keys if enabled else None,
                        )
                        if receiver is not None:
                            receiver.latencies.clear()
                        count = 0
                        cpu = time.process_time()
                        started = time.perf_counter()
                        next_key = started
                        try:
                            while time.perf_counter() - started < args.seconds:
                                if active and time.perf_counter() >= next_key:
                                    if receiver is not None:
                                        receiver.send(keyboard)
                                    else:
                                        keyboard.tap_chord(Chord(key="f24"))
                                    if worker is not None:
                                        source = worker.monitor._source
                                        assert source is not None
                                        # Injected F24 probes measure OS delivery, while this
                                        # replay exercises physical classification/counting.
                                        native._test_keyboard_batch(source._handle, 1)
                                    count += 1
                                    next_key = started + count / args.rate
                                while not messages.empty():
                                    messages.get_nowait()
                                # Pace the workload itself; a 1 kHz harness poll
                                # would dominate CPU at only 20 input events/s.
                                time.sleep(max(0, next_key - time.perf_counter()) if active else 0.1)
                        finally:
                            elapsed = time.perf_counter() - started
                            cpu_ms = (time.process_time() - cpu) * 1000
                            if worker is not None:
                                worker.close()
                        stats = recorder.stats
                        if enabled and active:
                            assert sum(stats.physical_keys.by_day.values()) >= count
                            assert sum(stats.voice_muffin_keys.by_day.values()) == count
                        result = {
                            "repeat": repetition, "active": active, "enabled": enabled,
                            "seconds": elapsed, "cpu_percent_one_core": cpu_ms / (elapsed * 10),
                            "private_memory_delta": memory_delta, "keys": count,
                            "delivery_p99_ms": (
                                _percentile(receiver.latencies, .99) if receiver is not None else None
                            ),
                        }
                        measurements.append(result)
                        print(json.dumps(result), flush=True)
                    if receiver is not None:
                        receiver.user.ShowWindow(receiver.hwnd, 0)
    finally:
        if receiver is not None:
            receiver.close()
    pairs = [(measurements[i], measurements[i + 1]) for i in range(0, len(measurements), 2)]
    gates = {
        "idle_cpu": None if args.phase == "active" else all(
            b["cpu_percent_one_core"] - a["cpu_percent_one_core"] < .1
            for a, b in pairs if not a["active"]
        ),
        "active_cpu": None if args.phase == "idle" else all(
            b["cpu_percent_one_core"] - a["cpu_percent_one_core"] < .5
            for a, b in pairs if a["active"]
        ),
        "latency": None if args.counter_only or args.phase == "idle" else all(
            b["delivery_p99_ms"] - a["delivery_p99_ms"] < 1
            for a, b in pairs if a["active"]
        ),
        "memory": all(b["private_memory_delta"] < 2 * 1024 * 1024 for _, b in pairs),
    }
    print(json.dumps({"gates": gates, "passed": all(gates.values()),
                      "complete": not args.counter_only and args.phase == "all"}), flush=True)
    if any(value is False for value in gates.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
