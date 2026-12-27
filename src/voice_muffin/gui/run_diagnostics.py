# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Persistent evidence for abrupt GUI exits and the actions preceding them."""

from __future__ import annotations

import faulthandler
import json
import os
import sys
import threading
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path

from voice_muffin.runtime.events import (
    CommandMatched,
    CommandProgramStepOutcome,
    ContextStatusChanged,
    PlanExecuted,
    QualityRecognitionResolved,
    RecognitionArbitrated,
    RuntimeEvent,
    UtteranceOutcome,
    UtteranceRecognized,
)

from .build_info import display_version
from .error_reporting import append_gui_report, gui_log_folder, print_gui_notice


class GuiRunDiagnostics:
    def __init__(self) -> None:
        self._folder: Path | None = None
        self._lock = threading.Lock()
        self._resources = ExitStack()

    def start(self, config: Path, *, live: bool) -> None:
        """Arm fatal reporting before Tk starts, even when the GUI has no console."""
        try:
            self._folder = gui_log_folder()
            self._folder.mkdir(parents=True, exist_ok=True)
            self.record("gui_started", python=sys.version, executable=sys.executable,
                        version=display_version(), config=str(config), live=live)
            path = self._folder / "gui-faults.log"
            # Only roll at startup. Native fault handlers retain the open descriptor.
            header = f"\nGUI started {datetime.now(UTC).isoformat()} pid={os.getpid()}\n"
            append_gui_report(path, header.encode())
            report = self._resources.enter_context(path.open("ab", buffering=0))
            if not faulthandler.is_enabled():
                # Keep a handler installed by a debugger or the launching interpreter.
                faulthandler.enable(file=report, all_threads=True)
                self._resources.callback(faulthandler.disable)
            if sys.platform == "win32":
                from voice_muffin.platform.windows.crash_stderr import capture_missing_stderr

                self._resources.enter_context(capture_missing_stderr(report.fileno()))
        except (OSError, RuntimeError, AttributeError) as exc:
            # An unavailable log must never prevent a GUI launch.
            self.record("fault_capture_unavailable", error=str(exc))
            print_gui_notice(f"Voice Muffin crash reporting unavailable: {exc}")

    def record(self, event: str, **fields: object) -> None:
        """Commit one complete line before returning to the GUI or event forwarder."""
        with self._lock:
            if self._folder is None:
                return
            entry = dict(time=datetime.now(UTC).isoformat(), pid=os.getpid(), event=event, **fields)
            line = (json.dumps(entry, ensure_ascii=False) + "\n").encode("utf-8", "backslashreplace")
            try:
                append_gui_report(self._folder / "gui-activity.jsonl", line)
            except OSError:
                # Disk failures must not interrupt recognition or delay a requested exit.
                pass

    def observe(self, event: RuntimeEvent) -> None:
        """Use the session's already policy-filtered events from the ordered forwarder."""
        if isinstance(event, ContextStatusChanged) and event.source == "endpoint":
            # This identifies the foreground at speech end; focus can change before execution.
            self.record("endpoint_window", utterance_id=event.utterance_id,
                        app_name=event.app_name, window_title=event.window_title)
        elif isinstance(event, UtteranceRecognized):
            self.record(
                "recognized", utterance_id=event.utterance_id, source=event.source,
                status=event.status, text=event.text, text_length=event.text_length,
            )
        elif isinstance(event, QualityRecognitionResolved):
            self.record(
                "quality_recognized", utterance_id=event.utterance_id, use=event.use,
                status=event.status, text=event.text, text_length=event.text_length,
            )
        elif isinstance(event, RecognitionArbitrated):
            self.record("arbitrated", utterance_id=event.utterance_id, status=event.status,
                        selected_source=event.selected_source, reason=event.reason)
        elif isinstance(event, CommandMatched):
            self.record("matched", utterance_id=event.utterance_id, command_id=event.command_id)
        elif isinstance(event, PlanExecuted):
            self.record(
                "executed", utterance_id=event.utterance_id, command_id=event.command_id,
                status=event.status, executed_ops=event.platform_ops_executed,
                effect_evidence=event.effect_evidence,
            )
        elif isinstance(event, CommandProgramStepOutcome):
            self.record(
                "program_step", utterance_id=event.utterance_id, command_id=event.command_id,
                step_index=event.step_index, status=event.status, executed_ops=event.platform_ops_executed,
            )
        elif isinstance(event, UtteranceOutcome):
            self.record(
                "utterance_outcome", utterance_id=event.utterance_id, status=event.status,
                text=event.text, text_length=event.text_length, reason=event.primary_failure_reason,
            )

    def close(self) -> None:
        """Retire both writers before installed cleanup can remove personal data."""
        with self._lock:
            self._folder = None
        self._resources.close()
