# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""GUI failures retain evidence and cannot silently terminate event delivery."""

from __future__ import annotations

import queue
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from tests.test_file_replace import held_open, windows_only
from voice_muffin.gui import error_reporting
from voice_muffin.gui.error_reporting import open_gui_log_folder, write_gui_error
from voice_muffin.gui.presenter import HotkeyDiagnosticsMsg, Presenter, ShutdownResultMsg
from voice_muffin.gui.shell import (
    _PUMP_INTERVAL_MS,
    _PUMP_MESSAGE_LIMIT,
    _PUMP_RECOVERY_INTERVAL_MS,
    VoiceMuffinShell,
)
from voice_muffin.gui.startup_surface import ShutdownCompleted


@pytest.fixture
def shell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(error_reporting, "user_data_dir", lambda: tmp_path)
    result: Any = object.__new__(VoiceMuffinShell)
    result._tk_thread_id = threading.get_ident()
    result._presenter = Presenter()
    result._messages = queue.Queue()
    result._closing = False
    result._pump_after_id = None
    result._pump_stopped = False
    result._render_pending = False
    result._applied_options = {}
    result._render = Mock()
    result._sync_tray = Mock()
    result._handle_grid_worker_recovery = Mock()
    result._command_recovery_active = False
    result._command_recovery_restart_used = False
    result._command_recovery_alerted = False
    result._command_problem_streak = 0
    result._command_problem_utterance_id = None
    result._modifier_recovery_active = False
    result._modifier_recovery_restart_used = False
    result._modifier_recovery_alerted = False
    result._gui_error_label = Mock()
    result.after = Mock(return_value="scheduled")
    return result


def test_failed_render_retries_without_new_messages_and_then_returns_to_idle(
    shell: Any, tmp_path: Path,
) -> None:
    shell._render.side_effect = [RuntimeError("blank panel — exact text"), None]
    shell._messages.put(HotkeyDiagnosticsMsg("first"))

    shell._pump_messages()

    shell.after.assert_called_once_with(_PUMP_RECOVERY_INTERVAL_MS, shell._pump_messages)
    assert shell._render_pending
    evidence = (tmp_path / "gui-errors.log").read_text(encoding="utf-8")
    assert "Traceback (most recent call last)" in evidence
    assert "RuntimeError: blank panel — exact text" in evidence
    assert "render phase=idle page=home log_revisions=[] queued_messages=0" in evidence
    assert str(tmp_path / "gui-errors.log") in shell._gui_error_label.configure.call_args.kwargs["text"]
    shell._gui_error_label.grid.assert_called_once()

    shell.after.reset_mock()
    shell._pump_messages()
    assert not shell._render_pending
    shell.after.assert_called_once_with(_PUMP_INTERVAL_MS, shell._pump_messages)
    shell._pump_messages()
    assert shell._render.call_count == 2
    shell._messages.put(HotkeyDiagnosticsMsg("later"))
    shell._pump_messages()
    assert shell._presenter.state.hotkey_status == "later"


def test_failed_message_is_not_replayed_and_later_messages_are_drained(shell: Any) -> None:
    first = HotkeyDiagnosticsMsg("partially handled")
    second = HotkeyDiagnosticsMsg("later")
    shell._handle_grid_worker_recovery.side_effect = [RuntimeError("handler failed"), None]
    shell._messages.put(first)
    shell._messages.put(second)

    shell._pump_messages()
    assert shell._messages.qsize() == 1
    shell._pump_messages()

    assert shell._messages.empty()
    assert shell._presenter.state.hotkey_status == "later"
    assert [call.args[0] for call in shell._handle_grid_worker_recovery.call_args_list] == [first, second]


def test_persistent_failure_backs_off_and_keeps_diagnostics_bounded(shell: Any) -> None:
    shell._render.side_effect = RuntimeError("persistent paint failure")
    shell._messages.put(HotkeyDiagnosticsMsg("trigger"))
    limit = shell._presenter.state.log_warnings.maxlen
    assert limit is not None
    for _ in range(limit + 3):
        shell._pump_messages()
    assert len(shell._presenter.state.log_warnings) == limit
    assert shell._presenter.state.worker_errors == ()
    assert all(call.args[0] == _PUMP_RECOVERY_INTERVAL_MS for call in shell.after.call_args_list)


def test_batch_limit_leaves_time_for_paint_and_does_not_drop_messages(shell: Any) -> None:
    for index in range(_PUMP_MESSAGE_LIMIT + 1):
        shell._messages.put(HotkeyDiagnosticsMsg(str(index)))
    shell._pump_messages()
    assert shell._messages.qsize() == 1
    shell._render.assert_called_once()
    shell._pump_messages()
    assert shell._messages.empty()
    assert shell._presenter.state.hotkey_status == str(_PUMP_MESSAGE_LIMIT)


def test_shutdown_completion_bypasses_broken_renderer_and_does_not_rearm(shell: Any) -> None:
    shell._closing = True
    shell._dispatch_surface = Mock()
    shell._render.side_effect = RuntimeError("broken renderer")
    shell._messages.put(ShutdownResultMsg("stopped"))
    shell._pump_messages()
    assert isinstance(shell._dispatch_surface.call_args.args[0], ShutdownCompleted)
    shell._render.assert_not_called()
    shell.after.assert_not_called()


def test_shutdown_during_dispatch_does_not_rearm_even_if_dispatch_raises(shell: Any) -> None:
    def stop_then_fail() -> bool:
        shell._pump_stopped = True
        raise RuntimeError("teardown error")

    shell._pump_once = stop_then_fail
    shell._pump_messages()
    shell.after.assert_not_called()


def test_tk_callback_error_persists_without_console(shell: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stderr", None)
    try:
        raise ValueError("callback text")
    except ValueError as exc:
        shell.report_callback_exception(type(exc), exc, exc.__traceback__)
    evidence = (tmp_path / "gui-errors.log").read_text(encoding="utf-8")
    assert "tk_callback" in evidence
    assert "ValueError: callback text" in evidence
    shell._pump_messages()
    shell._render.assert_called_once()


def test_log_folder_opener_creates_and_opens_shared_diagnostics_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    folder = tmp_path / "missing" / "Voice Muffin"
    monkeypatch.setattr(error_reporting, "user_data_dir", lambda: folder)
    opened: list[str] = []

    result = open_gui_log_folder(opener=opened.append)

    assert result == folder
    assert folder.is_dir()
    assert opened == [str(folder)]


def test_log_folder_button_reports_explorer_failure(
    shell: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "voice_muffin.gui.shell.open_gui_log_folder",
        Mock(side_effect=OSError("Explorer unavailable")),
    )

    shell._open_log_folder()

    notice = shell._presenter.state.log_warnings[-1]
    assert "GUI error: OSError: Explorer unavailable" in notice
    evidence = (tmp_path / "gui-errors.log").read_text(encoding="utf-8")
    assert "open_log_folder phase=idle page=home" in evidence
    assert "OSError: Explorer unavailable" in evidence


def test_reporting_failure_cannot_break_pump_recovery(shell: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "voice_muffin.gui.shell.write_gui_error", Mock(side_effect=OSError("disk unavailable")),
    )
    monkeypatch.setattr(sys, "stderr", Mock(write=Mock(side_effect=OSError("closed console"))))
    shell._gui_error_label.configure.side_effect = RuntimeError("destroyed widget")
    shell._render.side_effect = RuntimeError("render failed")
    shell._messages.put(HotkeyDiagnosticsMsg("trigger"))
    shell._pump_messages()
    shell.after.assert_called_once_with(_PUMP_RECOVERY_INTERVAL_MS, shell._pump_messages)
    notice = shell._presenter.state.log_warnings[-1]
    assert "render failed" in notice
    assert "Could not save error report: OSError: disk unavailable" in notice


def test_reports_append_and_rotate_without_truncating_tracebacks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "nested" / "gui-errors.log"
    for text in ("first", "second"):
        write_gui_error(ValueError, ValueError(text), None, context="test", path=path)
    old = path.read_bytes()
    assert b"first" in old and b"second" in old
    monkeypatch.setattr(error_reporting, "_MAX_REPORT_BYTES", len(old))
    write_gui_error(ValueError, ValueError("third"), None, context="test", path=path)
    assert path.with_name("gui-errors.log.1").read_bytes() == old
    assert "ValueError: third" in path.read_text(encoding="utf-8")


@windows_only
def test_reports_rotate_while_another_process_holds_the_previous_log_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "gui-errors.log"
    previous = path.with_name("gui-errors.log.1")
    previous.write_bytes(b"older")
    write_gui_error(ValueError, ValueError("first"), None, context="test", path=path)
    old = path.read_bytes()
    monkeypatch.setattr(error_reporting, "_MAX_REPORT_BYTES", len(old))
    with held_open(previous):
        write_gui_error(ValueError, ValueError("second"), None, context="test", path=path)
    assert previous.read_bytes() == old
    assert "ValueError: second" in path.read_text(encoding="utf-8")


def test_failed_widget_operations_remain_retryable(shell: Any) -> None:
    widget = Mock()
    widget.configure.side_effect = [RuntimeError("configure"), None]
    with pytest.raises(RuntimeError):
        shell._apply_options(widget, text="retained")
    shell._apply_options(widget, text="retained")
    assert widget.configure.call_count == 2
    widget.grid.side_effect = [RuntimeError("grid"), None]
    with pytest.raises(RuntimeError):
        shell._set_gridded(widget, True)
    shell._set_gridded(widget, True)
    assert widget.grid.call_count == 2


def test_failed_card_construction_destroys_partial_widget_tree(shell: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    frame = Mock()
    shell._logs_scroll = Mock()
    monkeypatch.setattr("voice_muffin.gui.shell.ctk.CTkFrame", Mock(return_value=frame))
    shell._populate_log_card = Mock(side_effect=RuntimeError("bad card"))
    with pytest.raises(RuntimeError, match="bad card"):
        shell._create_log_card(Mock())
    frame.destroy.assert_called_once()


def test_failed_card_revision_preserves_existing_card(shell: Any) -> None:
    key = (1, "utterance")
    previous = Mock()
    previous.update.side_effect = RuntimeError("update failed")
    shell._logs_warning_label = Mock()
    shell._logs_empty_label = Mock()
    shell._log_cards = {key: previous}
    shell._rendered_log_revisions = {key: 1}
    shell._rendered_log_rows = {key: 0}
    shell._create_log_card = Mock(side_effect=AssertionError("must update in place"))
    with pytest.raises(RuntimeError, match="update failed"):
        shell._render_log_records((SimpleNamespace(stable_key=key, revision=2),), ())
    # The card stays registered at its old revision so the retry re-diffs it.
    assert shell._log_cards[key] is previous
    assert shell._rendered_log_revisions[key] == 1
    previous.frame.destroy.assert_not_called()
