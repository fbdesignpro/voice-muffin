# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Low-frequency aggregation and persistence, independent of voice sessions."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from voice_muffin.platform.windows.input_monitor import PhysicalKeySnapshot, WindowsInputMonitor

from .presenter import GuiMessage, UsageStatsUpdatedMsg
from .usage_stats import UsageStatsRecorder

# Physical collection stays off until the interactive latency gate has passed.
PHYSICAL_KEY_STATS_ENABLED = False


class KeyStatsWorker:
    def __init__(
        self, recorder: UsageStatsRecorder, publish: Callable[[GuiMessage], None],
        *, monitor: WindowsInputMonitor | None = None,
        physical_enabled: bool = PHYSICAL_KEY_STATS_ENABLED,
    ) -> None:
        self.recorder = recorder
        self.monitor = monitor or WindowsInputMonitor()
        self.physical_enabled = physical_enabled
        self._publish = publish
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="voice-muffin-key-stats", daemon=True)
        self._last: object = None
        self._flush_ok = False

    def start(self) -> None:
        self._thread.start()

    def _sample(self) -> None:
        snapshot = (
            self.monitor.sample() if self.physical_enabled
            else PhysicalKeySnapshot({}, "performance_not_verified")
        )
        for day, count in snapshot.by_day.items():
            self.recorder.record_keys("physical", count, day=day)
        current = (self.recorder.stats, snapshot.status)
        if current != self._last:
            self._publish(UsageStatsUpdatedMsg(*current))
            self._last = current

    def _run(self) -> None:
        """Sleep between aggregate reads; never perform per-key Python work."""
        try:
            if self.physical_enabled:
                self.monitor.start()
            saved_at = time.monotonic()
            while not self._stop.is_set():
                self._sample()
                now = time.monotonic()
                if now - saved_at >= 10:
                    self.recorder.flush()
                    saved_at = now
                self._stop.wait(1)
        except Exception as error:  # noqa: BLE001 -- diagnostics cannot stop the application.
            self._publish(UsageStatsUpdatedMsg(
                self.recorder.stats, f"monitor_failed:{type(error).__name__}:{error}",
            ))
        finally:
            try:
                self.monitor.stop()
                self._sample()
            except Exception as error:  # noqa: BLE001 -- retain generated counts after monitor failure.
                self._publish(UsageStatsUpdatedMsg(
                    self.recorder.stats, f"monitor_failed:{type(error).__name__}:{error}",
                ))
            finally:
                self._flush_ok = self.recorder.flush()

    def close(self) -> bool:
        """Stop only after runtime effects and event forwarding have drained."""
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2)
        return not self._thread.is_alive() and self._flush_ok
