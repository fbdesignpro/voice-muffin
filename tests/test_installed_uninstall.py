# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from voice_muffin.core import data_lock
from voice_muffin.core.user_data import data_root_path
from voice_muffin.platform.windows import install_layout as layouts
from voice_muffin.platform.windows import installed_uninstall as uninstall
from voice_muffin.release_identity import PACK_ID


def _layout(root: Path) -> layouts.InstallLayout:
    current = root / "current"
    current.mkdir(parents=True)
    (current / "VoiceMuffin.exe").write_bytes(b"exe")
    (current / "sq.version").write_text(f"<package><metadata><id>{PACK_ID}</id></metadata></package>")
    (root / "Voice Muffin.exe").write_bytes(b"stub")
    (root / "Update.exe").write_bytes(b"updater")
    return layouts.InstallLayout("installed", root, current)


def test_identity_requires_registration_and_location(tmp_path, monkeypatch):
    local = tmp_path / "local"
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    installed = _layout(local / PACK_ID)
    exe = installed.current / "VoiceMuffin.exe"
    monkeypatch.setattr(layouts, "registered", lambda _: False)
    assert layouts.inspect_layout(exe, local).kind == "onedir"
    monkeypatch.setattr(layouts, "registered", lambda _: True)
    assert layouts.inspect_layout(exe, local) == installed
    copy = _layout(tmp_path / "copy")
    assert layouts.inspect_layout(copy.current / "VoiceMuffin.exe", local).kind == "onedir"
    (copy.root / ".portable").touch()
    assert layouts.inspect_layout(copy.current / "VoiceMuffin.exe", local).kind == "portable"
    (copy.current / "sq.version").write_text("<package><id>Other</id></package>")
    assert layouts.inspect_layout(copy.current / "VoiceMuffin.exe", local).kind == "onedir"


def test_read_only_portable_fails_before_locator(tmp_path, monkeypatch):
    installed = _layout(tmp_path / "portable")
    (installed.root / ".portable").touch()
    local = tmp_path / "local"
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    monkeypatch.setattr(layouts.tempfile, "NamedTemporaryFile", Mock(side_effect=PermissionError()))
    with pytest.raises(ValueError, match="writable portable"):
        layouts.inspect_layout(installed.current / "VoiceMuffin.exe", local)


def test_reject_report_and_custom_store_beneath_managed_root(tmp_path, monkeypatch):
    installed = _layout(tmp_path / "install")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.chdir(installed.current)
    with pytest.raises(ValueError, match="report"):
        layouts.validate_report_path(Path("../packages/report.json"), installed.current)
    # The merged mapping is checked as the loader will use it, base and overlay alike.
    with pytest.raises(ValueError, match="transcription.punctuation_user_dir"):
        layouts.validate_effective_mapping(
            {"transcription": {"punctuation_user_dir": "../packages"}}, installed.root)
    with pytest.raises(ValueError, match="debug.trace_dir"):
        layouts.validate_effective_mapping({"debug": {"trace_dir": "../packages"}}, installed.root)
    # Wrong types are left for configuration validation to report.
    layouts.validate_effective_mapping(
        {"lexicon": "not a table", "commands": {"data_dir": 7}, "debug": []}, installed.root)
    layouts.validate_effective_mapping({"lexicon": {"data_dir": str(tmp_path / "x")}}, installed.root)
    layouts.validate_fixed_paths(installed.root)
    assert layouts.validate_report_path(tmp_path / "outside.json", installed.current) == tmp_path / "outside.json"


def test_owned_inventory_keeps_external_unrelated_and_reserved(tmp_path, monkeypatch):
    root = data_root_path()
    root.mkdir(parents=True)
    external = tmp_path / "external"
    custom = root / "custom"
    for folder in (root / "lexicon", root / "commands", root / "models", root / "runtimes", external, custom):
        folder.mkdir()
    remove = [root / "lexicon" / "vocabulary.json", root / "lexicon" / "vocabulary.json.bak2",
              root / "gui-preferences.json", custom / "commands.json",
              root / "gui-activity.jsonl", root / "gui-activity.jsonl.1",
              root / "gui-faults.log", root / "gui-faults.log.1"]
    keep = [root / "lexicon" / "unrelated.txt", root / "lexicon" / "vocabulary.json.bakcopy",
            external / "application-settings.json", root / "models" / "punctuation.json",
            root / "runtimes" / "marker.txt"]
    for path in remove + keep:
        path.write_text("sentinel")
    remove.append(root / "settings.toml")
    (root / "settings.toml").write_text("sentinel")
    config = SimpleNamespace(
        lexicon=SimpleNamespace(data_dir=""),
        commands=SimpleNamespace(data_dir=str(custom)),
        applications=SimpleNamespace(data_dir=str(external)),
        transcription=SimpleNamespace(punctuation_user_dir=str(root / "models")),
    )
    inventory = uninstall.store_inventory(config, root)
    assert uninstall.external_folders(inventory, root) == sorted([external, root / "models"])
    removed, kept = [], []
    uninstall.delete_owned(inventory, root, removed, kept)
    assert all(not p.exists() for p in remove)
    assert all(p.read_text() == "sentinel" for p in keep)
    assert set(removed) == set(map(str, remove))
    assert str(external) in kept


@pytest.fixture
def intent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = data_root_path()
    root.mkdir(parents=True)
    saved = root / "gui-preferences.json"
    saved.write_text("data")
    (root / "settings.toml").write_text("[models]\n")
    layout = _layout(tmp_path / "install")
    monkeypatch.setattr(uninstall, "revalidate", lambda _: None)
    monkeypatch.setattr(uninstall, "acquire_exclusive", lambda _: True)
    monkeypatch.setattr(uninstall, "downgrade", lambda _: None)
    launcher = Mock()
    failure = Mock()
    monkeypatch.setattr(uninstall, "launch_updater", launcher)
    monkeypatch.setattr(uninstall, "show_failure", failure)
    inventory = uninstall.store_inventory(None, root)
    request = uninstall.UninstallIntent(layout, inventory, True, "request", time.monotonic() + 10, root)
    return request, saved, launcher, failure


@pytest.mark.parametrize("personal", [True, False])
@pytest.mark.parametrize("downloads", [True, False])
def test_independent_uninstall_inventories(intent, personal, downloads, monkeypatch):
    from tests.test_model_download_m141a import Reply, Responses, service, small
    from voice_muffin.core import model_catalog

    request, settings, launcher, _ = intent
    monkeypatch.setattr(model_catalog, "SMALL", small())
    request.downloads, request.delete = downloads, personal
    svc = service(request.root, Responses(Reply()))
    result = svc.fetch()
    assert result.lease
    result.lease.close()
    manual = request.root / "models/manual.bin"
    manual.write_bytes(b"manual")
    cooldown = svc.store.control / "pypi.json"
    cooldown.write_bytes(b'{"expires_utc": 42}')
    assert request.complete("request", ())
    assert manual.read_bytes() == b"manual"
    assert settings.exists() != personal
    assert result.lease.path.exists() != downloads
    assert svc.store.marker.exists() != downloads
    assert svc.store.control.exists() != downloads
    launcher.assert_called_once()


def test_download_reader_blocks_uninstall_before_marker_removal(intent, monkeypatch):
    from tests.test_model_download_m141a import Reply, Responses, service, small
    from voice_muffin.core import model_catalog

    request, settings, launcher, failure = intent
    monkeypatch.setattr(model_catalog, "SMALL", small())
    request.downloads = True
    svc = service(request.root, Responses(Reply()))
    result = svc.fetch()
    with result.lease:
        assert not request.complete("request", ())
        assert svc.store.marker.exists() and settings.exists()
    failure.assert_called_once()
    launcher.assert_not_called()


def test_matching_completion_consumed_once(intent):
    request, saved, launcher, failure = intent
    assert not request.complete("ordinary-stop", ())
    assert saved.exists()
    assert request.complete("request", ())
    assert not saved.exists()
    assert not (request.root / "settings.toml").exists()
    assert not request.complete("request", ())
    launcher.assert_called_once_with(request.layout)
    failure.assert_not_called()


def test_keep_data(intent):
    request, saved, launcher, _ = intent
    request.delete = False
    assert request.complete("request", ())
    assert saved.read_text() == "data"
    assert (request.root / "settings.toml").read_text() == "[models]\n"
    launcher.assert_called_once()


def test_changed_inventory_refuses_the_dialog_choice(intent, tmp_path):
    request, saved, _, _ = intent
    changed = dict(request.inventory)
    changed["lexicon"] = changed["lexicon"] | {tmp_path / "moved"}
    with pytest.raises(ValueError, match="changed while the dialog was open"):
        uninstall.make_intent(request.layout, request.inventory, True, "again",
                              time.monotonic() + 10, current=changed)
    assert saved.exists()


def test_cancel_never_authorizes_later_exit(intent):
    request, saved, launcher, _ = intent
    request.cancel()
    assert not request.complete("request", ())
    launcher.assert_not_called()
    assert saved.exists()


@pytest.mark.parametrize("writer", ["statistics", "corrections"])
def test_writer_after_deadline(intent, writer, monkeypatch):
    import threading

    request, saved, launcher, failure = intent
    started = threading.Event()
    release = threading.Event()
    acknowledged = threading.Event()

    def held_writer():
        started.set()
        release.wait(5)
        acknowledged.set()

    thread = threading.Thread(target=held_writer)
    thread.start()
    try:
        assert started.wait(2)
        monkeypatch.setattr(uninstall, "time", SimpleNamespace(monotonic=lambda: request.deadline + 1))
        request.timeout(f"{writer} writer exceeded deadline")
        assert not acknowledged.is_set()
    finally:
        release.set()
        thread.join(5)
    assert acknowledged.is_set()
    assert not request.complete("request", ())
    launcher.assert_not_called()
    assert saved.read_text() == "data"
    report = next((request.root.parent / "Voice Muffin Uninstall Reports").glob("*.txt"))
    assert writer in report.read_text(encoding="utf-8")
    assert str(report) in failure.call_args.args[0]


def test_delayed_tk_timer_still_checks_deadline(intent, monkeypatch):
    request, saved, launcher, failure = intent
    monkeypatch.setattr(uninstall, "time", SimpleNamespace(monotonic=lambda: request.deadline + 1))
    assert not request.complete("request", ())
    launcher.assert_not_called()
    failure.assert_called_once()
    assert saved.exists()


def test_partial_delete_failure_skips_updater(intent, monkeypatch):
    request, saved, launcher, failure = intent
    locked = request.root / "usage-stats.json"
    locked.write_text("locked")
    unlink = Path.unlink

    def fail(path, *args, **kwargs):
        if path == locked:
            raise PermissionError("file held open")
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail)
    assert not request.complete("request", ())
    assert not saved.exists()
    assert locked.read_text() == "locked"
    launcher.assert_not_called()
    report = next((request.root.parent / "Voice Muffin Uninstall Reports").glob("*.txt"))
    assert str(saved) in report.read_text(encoding="utf-8")
    assert "file held open" in failure.call_args.args[0]


def test_updater_failure_remains_reportable_after_deletion(intent):
    request, saved, launcher, failure = intent
    launcher.side_effect = OSError("updater refused")
    assert not request.complete("request", ())
    assert not saved.exists()
    launcher.assert_called_once()
    assert "updater refused" in failure.call_args.args[0]
    assert not request.complete("request", ())


@pytest.mark.skipif(sys.platform != "win32", reason="requires real Windows file locks")
def test_shared_exclusive_lock_in_two_processes(tmp_path):
    root = tmp_path / "data"
    code = (
        "from pathlib import Path; import sys; "
        "from voice_muffin.core.data_lock import ensure_shared,acquire_exclusive; "
        "root=Path(sys.argv[1]); ensure_shared(root); "
        "print(acquire_exclusive(root) if sys.argv[2]=='exclusive' else 'shared',flush=True); "
        "input()"
    )
    child = subprocess.Popen([sys.executable, "-c", code, str(root), "shared"],
                             stdout=subprocess.PIPE, stdin=subprocess.PIPE, text=True)
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "shared"
        data_lock.ensure_shared(root)
        assert not data_lock.acquire_exclusive(root)
    finally:
        child.kill()
        child.wait(timeout=10)
    # Windows releases terminated-process byte-range locks asynchronously.
    deadline = time.monotonic() + 3
    while not data_lock.acquire_exclusive(root):
        if time.monotonic() >= deadline:
            pytest.fail("shared lock was not released after process death")
        time.sleep(0.05)
    denied = subprocess.run([sys.executable, "-c", code, str(root), "shared"],
                            input="", text=True, capture_output=True, timeout=10, check=False)
    assert denied.returncode != 0
    assert "in use" in denied.stderr
    data_lock.release_all()
    child = subprocess.Popen([sys.executable, "-c", code, str(root), "exclusive"],
                             stdout=subprocess.PIPE, stdin=subprocess.PIPE, text=True)
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "True"
        with pytest.raises(PermissionError):
            data_lock.ensure_shared(root)
    finally:
        child.kill()
        child.wait(timeout=10)
    deadline = time.monotonic() + 3
    while True:
        try:
            data_lock.ensure_shared(root)
            break
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.05)


def _shell_for_uninstall():
    import queue
    import threading

    from voice_muffin.gui.presenter import Presenter
    from voice_muffin.gui.shell import VoiceMuffinShell

    shell = object.__new__(VoiceMuffinShell)
    shell._tk_thread_id = threading.get_ident()
    shell._presenter = Presenter()
    shell._messages = queue.Queue()
    shell._closing = False
    shell._main_visible = True
    shell._render_pending = False
    shell._workers = Mock()
    shell._render = Mock()
    shell._dispatch_surface = Mock()
    shell._pump_layout = Mock()
    shell._pump_microphone = Mock()
    shell._handle_grid_worker_recovery = Mock()
    shell._handle_command_worker_recovery = Mock()
    shell._handle_modifier_state_recovery = Mock()
    shell.after = Mock(return_value="scheduled")
    return shell


def test_manager_veto_then_exit(intent, monkeypatch):
    request, saved, launcher, _ = intent
    shell = _shell_for_uninstall()
    shell._workers.environment = None
    monkeypatch.setattr(layouts, "active_layout", request.layout)
    # A declining manager discards the continuation; no pending uninstall
    # request has been staged and ordinary EXIT uses a new path.
    manager = Mock()
    shell._manager = manager
    shell._approve_uninstall(True, request.inventory)
    assert manager.close_then.call_count == 1
    assert "_uninstall_intent" not in shell.__dict__
    shell._manager = None
    shell._begin_shutdown()
    assert shell._closing
    shell._workers.shutdown.assert_called_once_with()
    assert saved.exists()
    launcher.assert_not_called()


def test_queued_stop_before_uninstall(intent, request: pytest.FixtureRequest):
    from voice_muffin.gui.presenter import SessionStoppedMsg, ShutdownResultMsg
    from voice_muffin.gui.run_diagnostics import GuiRunDiagnostics
    from voice_muffin.gui.startup_surface import ShutdownCompleted

    pending, saved, launcher, _ = intent
    shell = _shell_for_uninstall()
    diagnostics = GuiRunDiagnostics()
    request.addfinalizer(diagnostics.close)
    diagnostics.start(Path("config/default.toml"), live=False)
    shell._diagnostics = diagnostics
    shell._closing = True
    shell._uninstall_intent = pending
    shell._shutdown_request_id = pending.request_id
    shell._messages.put(SessionStoppedMsg("queued ordinary Stop"))
    assert shell._pump_once()
    assert saved.exists()
    launcher.assert_not_called()
    shell._messages.put(ShutdownResultMsg("unrelated completion", (), "another"))
    assert shell._pump_once()
    assert saved.exists()
    shell._messages.put(ShutdownResultMsg("shutdown complete", (), pending.request_id))
    assert not shell._pump_once()
    assert isinstance(shell._dispatch_surface.call_args.args[0], ShutdownCompleted)
    assert not saved.exists()
    diagnostics.record("mainloop_returned")
    assert not pending.root.exists()
    launcher.assert_called_once()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows session objects")
def test_installed_instance_signals_primary_before_window_exists(tmp_path):
    first = layouts.InstanceElection(tmp_path)
    try:
        assert first.primary
        # A secondary in a separate process signals before a GUI exists.
        code = (
            "from pathlib import Path; import sys; "
            "from voice_muffin.platform.windows.install_layout import InstanceElection; "
            "e=InstanceElection(Path(sys.argv[1])); print(e.primary); e.close()"
        )
        child = subprocess.run([sys.executable, "-c", code, str(tmp_path)],
                               capture_output=True, text=True, check=True, timeout=10)
        assert child.stdout.strip() == "False"
        assert first.requested()
        assert not first.requested()
    finally:
        first.close()
    next_primary = layouts.InstanceElection(tmp_path)
    try:
        assert next_primary.primary
    finally:
        next_primary.close()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows junction behavior")
def test_report_alias_and_redirected_data_folder_are_rejected(tmp_path, monkeypatch):
    installed = _layout(tmp_path / "install")
    packages = installed.root / "packages"
    packages.mkdir()
    alias = tmp_path / "alias"
    subprocess.run(["cmd.exe", "/c", "mklink", "/J", str(alias), str(packages)],
                   check=True, capture_output=True)
    with pytest.raises(ValueError, match="report"):
        layouts.validate_report_path(alias / "not-yet-created" / "report.json", installed.current)
    root = data_root_path()
    root.mkdir(parents=True)
    outside = root / "within-root"
    outside.mkdir()
    sentinel = outside / "vocabulary.json"
    sentinel.write_text("keep")
    subprocess.run(["cmd.exe", "/c", "mklink", "/J", str(root / "lexicon"), str(outside)],
                   check=True, capture_output=True)
    with pytest.raises(ValueError, match="redirected"):
        uninstall.delete_owned(uninstall.store_inventory(None, root), root, [], [])
    assert sentinel.read_text() == "keep"
    monkeypatch.setenv("LOCALAPPDATA", str(installed.root))
    with pytest.raises(ValueError, match="overlapping"):
        layouts.validate_fixed_paths(installed.root)
