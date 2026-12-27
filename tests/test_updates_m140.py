# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue
import sys
import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.test_manager_presenter_m133 import hidden_root
from voice_muffin.core import updates
from voice_muffin.core.updates import Unavailable, UpdateOffer, VelopackUpdates
from voice_muffin.gui.preferences import GuiPreferences, load_gui_preferences
from voice_muffin.gui.presenter import (
    Presenter,
    SessionDisplayInfo,
    SessionReadyMsg,
    SessionStoppedMsg,
    ShutdownResultMsg,
    UpdateMsg,
)
from voice_muffin.gui.shell import VoiceMuffinShell
from voice_muffin.gui.startup_surface import ShutdownCompleted
from voice_muffin.gui.update_panel import UpdatePanel
from voice_muffin.gui.workers import GuiWorkers
from voice_muffin.release_identity import PACK_ID, UPDATE_URL

NEW = UpdateOffer("0.1.1", 4_000_000, "New commands", 210_000)
READY = replace(NEW, pending=True)


def _manager():
    target = SimpleNamespace(PackageId=PACK_ID, Type="Full", Version=NEW.version,
                             NotesMarkdown=NEW.notes, Size=NEW.full_bytes, FileName="target")
    info = SimpleNamespace(TargetFullRelease=target, IsDowngrade=False,
                           DeltasToTarget=[SimpleNamespace(Size=100_000), SimpleNamespace(Size=110_000)])
    manager = Mock()
    manager.get_app_id.return_value = PACK_ID
    manager.get_current_version.return_value = "0.1.0"
    manager.get_update_pending_restart.return_value = None
    manager.check_for_updates.return_value = info
    return manager, target


def test_explicit_download_then_restart_revalidates_pending_and_keeps_arguments():
    manager, target = _manager()
    args = ["--update-source", "local path", "--dry-run"]
    service = VelopackUpdates(manager, "local path", args)
    assert service.check() == NEW
    manager.download_updates.assert_not_called()
    with pytest.raises(ValueError, match="offer changed"):
        service.download(replace(NEW, version="0.1.2"), Mock())
    manager.download_updates.assert_not_called()
    with pytest.raises(ValueError, match="not ready"):
        service.restart(NEW)
    with pytest.raises(ValueError, match="Expected a downloaded"):
        service.download(NEW, Mock())
    manager.get_update_pending_restart.return_value = target
    progress = Mock()
    assert service.download(NEW, progress) == READY
    manager.download_updates.assert_called_with(manager.check_for_updates.return_value, progress)
    manager.wait_exit_then_apply_updates.assert_not_called()
    target.Version = "0.1.2"
    with pytest.raises(ValueError, match="Expected a downloaded"):
        service.restart(READY)
    manager.wait_exit_then_apply_updates.assert_not_called()
    target.Version = NEW.version
    service.restart(READY)
    manager.wait_exit_then_apply_updates.assert_called_once_with(target, restart=True, restart_args=args)


def test_pending_is_found_offline_before_any_feed_request():
    manager, target = _manager()
    manager.get_update_pending_restart.return_value = target
    service = VelopackUpdates(manager, "folder", [])
    assert service.check() == replace(READY, delta_bytes=0)
    manager.check_for_updates.assert_not_called()
    manager.download_updates.assert_not_called()


def test_foreign_or_rollback_offer_never_becomes_a_download():
    manager, target = _manager()
    service = VelopackUpdates(manager, "folder", [])
    target.PackageId = "DifferentProject"
    with pytest.raises(ValueError, match="package"):
        service.check()
    target.PackageId = PACK_ID
    manager.check_for_updates.return_value.IsDowngrade = True
    with pytest.raises(ValueError, match="downgrade"):
        service.check()
    manager.download_updates.assert_not_called()


def test_source_run_never_loads_sdk(monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    sdk = Mock(side_effect=AssertionError("SDK requested in source run"))
    monkeypatch.setattr(updates, "importlib", SimpleNamespace(import_module=sdk))
    assert isinstance(updates.application_updates(None, []), Unavailable)
    sdk.assert_not_called()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Velopack layouts")
@pytest.mark.parametrize("kind", ["installed", "portable", "onedir"])
def test_factory_uses_public_repository_or_explicit_folder(kind, tmp_path, monkeypatch):
    from voice_muffin.platform.windows import install_layout

    manager, _ = _manager()
    sdk = Mock()
    sdk.UpdateManager.return_value = manager
    monkeypatch.setattr(updates, "importlib", SimpleNamespace(import_module=lambda name: sdk))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(install_layout, "active_layout", SimpleNamespace(kind=kind))
    service = updates.application_updates(None, [])
    if kind == "onedir":
        assert isinstance(service, Unavailable)
        sdk.UpdateManager.assert_not_called()
        return
    assert service.source == UPDATE_URL
    sdk.GithubSource.assert_called_once_with(UPDATE_URL)
    sdk.UpdateManager.assert_called_once_with(sdk.GithubSource.return_value)
    assert updates.application_updates(tmp_path, []).source == str(tmp_path.resolve())
    sdk.UpdateManager.assert_called_with(str(tmp_path.resolve()))
    for bad in [tmp_path / "missing", type(tmp_path)("https://example.invalid/foo"),
                type(tmp_path)(r"\\server\share\folder")]:
        assert isinstance(updates.application_updates(bad, []), Unavailable)
    assert sdk.UpdateManager.call_count == 2
    sdk.UpdateManager.side_effect = RuntimeError("locator missing")
    assert "locator missing" in updates.application_updates(None, []).reason


def _shell(tmp_path, enabled=True):
    shell = object.__new__(VoiceMuffinShell)
    shell._tk_thread_id = threading.get_ident()
    shell._presenter = Presenter()
    shell._messages = queue.Queue()
    shell._preferences = GuiPreferences(check_for_updates=enabled, auto_start=True)
    shell._preferences_path = tmp_path / "preferences.json"
    shell._closing = shell._render_pending = False
    shell._main_visible = True
    shell._diagnostics = Mock()
    shell._restart_offer = None
    shell._applied_options = {}
    shell._reload_resume_mic_state = None
    for name in ("_workers", "_render", "_dispatch_surface", "_pump_layout", "_pump_microphone",
                 "_handle_grid_worker_recovery", "_handle_command_worker_recovery",
                 "_handle_modifier_state_recovery", "_sync_tray", "_record_startup_duration",
                 "after_cancel"):
        setattr(shell, name, Mock())
    shell.after = Mock(return_value="timer")
    service = Mock(current="0.1.0", source=UPDATE_URL)
    panel = shell._updates = UpdatePanel(shell, service)
    panel.indicator = Mock()
    panel.checkbox = Mock()
    return shell, panel, service


def test_startup_timer_download_and_page_changes(tmp_path):
    shell, panel, service = _shell(tmp_path)
    ready = SessionReadyMsg(SessionDisplayInfo(("vosk",), "", "", ""))
    shell._messages.put(ready)
    shell._messages.put(ready)
    assert shell._pump_once()
    panel.check()
    shell._workers.update_application.assert_called_once_with(service, None)
    assert panel.state.phase == "checking"
    shell._messages.put(UpdateMsg("available", NEW))
    assert shell._pump_once()
    panel.indicator.grid.assert_called_once()
    assert panel.next_check is not None
    shell.after.assert_called_once_with(12 * 60 * 60 * 1000, panel.check)
    assert shell._presenter.navigate_intent("debug")
    assert panel.state.offer == NEW
    assert shell._presenter.navigate_intent("home")
    assert panel.state.offer == NEW
    panel.primary()
    panel.primary()
    panel.check()
    assert panel.timer is None
    shell.after_cancel.assert_called_once_with("timer")
    assert shell._workers.update_application.call_count == 2
    shell._workers.update_application.assert_called_with(service, NEW)
    shell._messages.put(UpdateMsg("downloading", NEW, progress=100))
    assert shell._pump_once()
    assert panel.state.busy
    shell._messages.put(UpdateMsg("ready", READY))
    assert shell._pump_once()
    assert panel.state.offer == READY and panel.timer is None
    service.restart.assert_not_called()


def test_preference_disables_schedule_but_allows_manual_check(tmp_path):
    shell, panel, service = _shell(tmp_path, enabled=False)
    panel.start()
    shell.after.assert_not_called()
    shell._workers.update_application.assert_not_called()
    panel.check()
    shell._workers.update_application.assert_called_once_with(service, None)
    shell._messages.put(UpdateMsg("current"))
    shell._pump_once()
    assert panel.timer is None
    panel.checkbox.get.return_value = 1
    panel.toggle()
    assert load_gui_preferences(shell._preferences_path) == GuiPreferences(auto_start=True)
    assert panel.state.phase == "checking"
    panel.checkbox.get.return_value = 0
    panel.toggle()
    assert not load_gui_preferences(shell._preferences_path).check_for_updates
    shell._messages.put(UpdateMsg("current"))
    shell._pump_once()
    assert panel.timer is None
    shell.after.assert_not_called()


def test_preference_failure_restores_checkbox_and_leaves_timer(tmp_path, monkeypatch):
    shell, panel, _ = _shell(tmp_path)
    monkeypatch.setattr("voice_muffin.gui.update_panel.save_gui_preferences",
                        Mock(side_effect=PermissionError("locked file")))
    panel.timer = "timer"
    panel.checkbox.get.return_value = 0
    panel.toggle()
    assert shell._preferences.check_for_updates and panel.timer == "timer"
    panel.checkbox.select.assert_called_once()
    assert "locked file" in shell._presenter.state.status_note


def test_offline_check_is_quiet_and_retried(tmp_path):
    shell, panel, _ = _shell(tmp_path)
    panel.start()
    before = shell._presenter.state.status_note
    shell._messages.put(UpdateMsg("failed", error="TimeoutError: offline"))
    shell._pump_once()
    assert shell._presenter.state.status_note == before
    assert not panel.dialog and not panel.state.offer
    assert "TimeoutError: offline" in panel.log[-1] and UPDATE_URL in panel.log[-1]
    panel.indicator.grid.assert_not_called()
    assert panel.timer and panel.next_check
    shell.after.call_args.args[1]()
    assert panel.state.busy and shell._workers.update_application.call_count == 2


def test_worker_posts_even_if_microphone_generation_changes():
    workers = object.__new__(GuiWorkers)
    workers._lock = threading.RLock()
    workers._thread_factory = threading.Thread
    workers._operation_threads = set()
    workers._messages = queue.Queue()
    workers._shutdown = False
    workers._generation = 1
    manager, target = _manager()
    service = VelopackUpdates(manager, "folder", [])
    workers.update_application(service, None)
    assert workers._messages.get(timeout=5) == UpdateMsg("available", NEW)

    def transfer(info, notify):
        assert threading.current_thread() is not threading.main_thread()
        workers._generation += 1
        notify(70)
        manager.get_update_pending_restart.return_value = target

    manager.download_updates.side_effect = OSError("disk full")
    workers.update_application(service, NEW)
    assert workers._messages.get(timeout=5) == UpdateMsg("failed", NEW, "OSError: disk full")
    manager.download_updates.side_effect = transfer
    workers.update_application(service, NEW)
    assert workers._messages.get(timeout=5) == UpdateMsg("downloading", NEW, progress=70)
    assert workers._messages.get(timeout=5) == UpdateMsg("ready", READY)


def test_manager_veto_cannot_arm_next_ordinary_exit(tmp_path):
    shell, panel, service = _shell(tmp_path)
    shell._presenter.apply(UpdateMsg("ready", READY))
    shell._manager = Mock()
    panel.primary()
    shell._manager.close_then.assert_called_once()
    assert not shell._closing and shell._restart_offer is None
    shell._manager = None
    shell._begin_shutdown()
    shell._messages.put(ShutdownResultMsg("done"))
    assert not shell._pump_once()
    service.restart.assert_not_called()


@pytest.mark.parametrize("failure", ["decoder", "writer", "timeout", None])
def test_restart_requires_exact_successful_shutdown_after_teardown(tmp_path, failure):
    shell, panel, service = _shell(tmp_path)
    shell._presenter.apply(UpdateMsg("ready", READY))
    panel.primary()
    request = shell._shutdown_request_id
    assert request
    shell._workers.shutdown.assert_called_once_with(request)
    shell._messages.put(SessionStoppedMsg("ordinary stop"))
    shell._messages.put(ShutdownResultMsg("unrelated", (), "other"))
    assert shell._pump_once()
    service.restart.assert_not_called()
    if failure == "timeout":
        shell._shutdown_surface = "main"
        shell._on_shutdown_deadline()

    def teardown(event):
        assert isinstance(event, ShutdownCompleted)
        service.restart.assert_not_called()
        if failure == "writer":
            shell._shutdown_errors.append("stats failed")

    shell._dispatch_surface.side_effect = teardown
    errors = ("Decoder shutdown: still running",) if failure == "decoder" else ()
    shell._messages.put(ShutdownResultMsg("done", errors, request))
    assert not shell._pump_once()
    if failure:
        service.restart.assert_not_called()
        assert "restart_blocked" in panel.log[-1]
    else:
        service.restart.assert_called_once_with(READY)


def test_controls_show_only_real_offers_and_reopen_during_download():
    root = hidden_root()
    try:
        root._preferences = GuiPreferences()
        root._presenter = Presenter()
        root._workers = Mock()
        root._closing = False
        root._diagnostics = None
        root._report_caption = Mock()
        root._applied_options = {}
        root._set_gridded = VoiceMuffinShell._set_gridded.__get__(root)
        panel = UpdatePanel(root, Mock(current="0.1.0", source=UPDATE_URL))
        panel.build_indicator(root)
        panel.build_settings(root)
        assert panel.checkbox.get()
        assert not panel.indicator.winfo_manager()
        root._presenter.apply(UpdateMsg("available", NEW))
        panel.changed()
        assert panel.indicator.winfo_manager() == "grid"
        panel.open()
        assert NEW.notes in panel.dialog.body.get("1.0", "end")
        panel.dialog.action.invoke()
        panel.close()
        assert panel.state.busy
        panel.open()
        assert not panel.dialog.action.winfo_manager()
        root._presenter.apply(UpdateMsg("ready", READY))
        panel.changed()
        assert panel.dialog.action.winfo_manager() == "grid"
        assert "Restart" in panel.dialog.action.cget("text")
        panel.close()
    finally:
        root.destroy()
