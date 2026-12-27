# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from unittest.mock import Mock

import pytest

from voice_muffin.core.user_data import data_root_path
from voice_muffin.gui import run_diagnostics, shell
from voice_muffin.gui.run_diagnostics import GuiRunDiagnostics
from voice_muffin.runtime.context_status import ContextStatus
from voice_muffin.runtime.events import (
    CommandMatched,
    ContextStatusChanged,
    PlanExecuted,
    RecognitionArbitrated,
    UtteranceOutcome,
    UtteranceRecognized,
)


def test_activity_survives_relaunch_and_distinguishes_match_from_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    folder = data_root_path()
    phrase = 'close "window"\nsecond line \u00e9'

    def make_window(*, diagnostics: GuiRunDiagnostics, **kwargs: object) -> Mock:
        def mainloop() -> None:
            diagnostics.observe(ContextStatusChanged(
                "u1", "endpoint", ContextStatus("ok", "reliable", "document", "complete",
                                                 "none", "no_chain", 1, True),
                app_name="editor", window_title="First draft",
            ))
            diagnostics.observe(UtteranceRecognized("u1", phrase, 1, text_length=len(phrase)))
            diagnostics.observe(RecognitionArbitrated("u1", "selected", "general", "exact", 1))
            diagnostics.observe(CommandMatched("u1", "window.close", {}, ()))
            diagnostics.observe(PlanExecuted("u1", "window.close", "precondition_failed", "", 0, 0))
            diagnostics.observe(UtteranceOutcome(
                "u1", phrase, "precondition_failed", "s1", text_length=len(phrase),
            ))

        return Mock(mainloop=mainloop)

    monkeypatch.setattr(shell, "VoiceMuffinShell", make_window)
    shell.launch(config_path=Path("selected.toml"), live=False)
    path = folder / "gui-activity.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    assert [row["event"] for row in records] == [
        "gui_started", "endpoint_window", "recognized", "arbitrated", "matched", "executed",
        "utterance_outcome", "mainloop_returned",
    ]
    by_event = {row["event"]: row for row in records}
    assert by_event["endpoint_window"]["app_name"] == "editor"
    assert by_event["arbitrated"]["selected_source"] == "general"
    assert by_event["recognized"]["text"] == by_event["utterance_outcome"]["text"] == phrase
    assert by_event["matched"]["command_id"] == by_event["executed"]["command_id"] == "window.close"
    assert by_event["executed"]["status"] == "precondition_failed"
    assert by_event["executed"]["executed_ops"] == 0
    assert all(row["utterance_id"] == "u1" for row in records[1:-1])
    assert all(row["pid"] == os.getpid() for row in records)
    shell.launch(config_path=Path("selected.toml"), live=False)
    assert path.read_text(encoding="utf-8").splitlines()[:len(lines)] == lines


def test_unavailable_diagnostics_do_not_prevent_gui_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run_diagnostics, "gui_log_folder", Mock(side_effect=PermissionError()))
    window = Mock()
    monkeypatch.setattr(shell, "VoiceMuffinShell", Mock(return_value=window))
    shell.launch(config_path=Path("config.toml"), live=False)
    window.mainloop.assert_called_once()


@pytest.mark.skipif(sys.platform != "win32", reason="uses detached Windows pythonw")
def test_detached_pythonw_preserves_a_real_cpython_fatal_report() -> None:
    # Py_FatalError bypasses Python exception hooks and disables faulthandler.
    # Disable error dialogs and WER only in this deliberately terminating child.
    child = textwrap.dedent("""
        import ctypes
        import sys
        from pathlib import Path
        from voice_muffin.gui.run_diagnostics import GuiRunDiagnostics

        ctypes.windll.kernel32.SetErrorMode(0x8003)
        ctypes.CDLL("ucrtbase")._set_abort_behavior(0, 3)
        assert sys.stderr is None
        diagnostics = GuiRunDiagnostics()
        diagnostics.start(Path("test.toml"), live=False)
        diagnostics.record("before_fatal_probe")
        def intentional_fatal_error():
            ctypes.pythonapi.Py_FatalError(b"Voice Muffin diagnostic probe")
        intentional_fatal_error()
    """)
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    process = subprocess.run([str(pythonw), "-c", child], creationflags=subprocess.DETACHED_PROCESS,
                             timeout=30, check=False)
    assert process.returncode != 0
    folder = data_root_path()
    report = (folder / "gui-faults.log").read_text(encoding="utf-8")
    assert "Fatal Python error" in report and "Voice Muffin diagnostic probe" in report
    assert "intentional_fatal_error" in report
    activity = [json.loads(line) for line in (folder / "gui-activity.jsonl").read_bytes().splitlines()]
    assert [row["event"] for row in activity] == ["gui_started", "before_fatal_probe"]
