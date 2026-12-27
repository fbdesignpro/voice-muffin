# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import queue
import threading
import tomllib
from dataclasses import asdict
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from tests.test_file_replace import held_open, windows_only
from voice_muffin.gui.assets import REFERENCE_SHEET_PATH, locate_gui_asset
from voice_muffin.gui.preferences import (
    GuiPreferences,
    default_gui_preferences_path,
    load_gui_preferences,
    save_gui_preferences,
)
from voice_muffin.gui.presenter import (
    BootstrapFailedMsg,
    Presenter,
    RuntimeEventMsg,
    SessionDisplayInfo,
    SessionReadyMsg,
    SessionStoppedMsg,
)
from voice_muffin.gui.shell import (
    VoiceMuffinShell,
    _command_worker_problem_detail,
    _grid_worker_unavailable_detail,
    _modifier_state_recovery_detail,
)
from voice_muffin.gui.startup_surface import StartupSurfaceAction
from voice_muffin.runtime.events import MixedTextConsumed, UtteranceRecognized


class _Widget:
    def __init__(self, *_args: object, **options: object) -> None:
        self.parent = _args[0] if _args else None
        self.options = options
        self.grid_options: dict[str, object] = {}
        self.value = 0

    def get(self) -> int:
        return self.value

    def select(self) -> None:
        self.value = 1

    def deselect(self) -> None:
        self.value = 0

    def grid(self, **options: object) -> None:
        self.grid_options.update(options)

    def grid_columnconfigure(self, *_args: object, **_options: object) -> None:
        pass

    def grid_rowconfigure(self, *_args: object, **_options: object) -> None:
        pass

    def grid_remove(self) -> None:
        pass

    def configure(self, **options: object) -> None:
        self.options.update(options)

    def bind(self, *_args: object, **_options: object) -> None:
        pass

    def place(self, **_options: object) -> None:
        pass

    def send_to_back(self) -> None:
        pass

    @property
    def _canvas(self) -> _Widget:
        # CTk checkboxes take Tab focus through their inner canvas.
        return _Widget()


class _Page(_Widget):
    """A paper scroll page: islands are gridded into ``content``."""

    def __init__(self, *args: object, **options: object) -> None:
        super().__init__(*args, **options)
        self.content = _Widget(self)


class _Caption:
    """A WindowCaption whose strip is a fake widget and whose frame does nothing."""

    def __init__(self, window: object) -> None:
        self.title_bar = _Widget(window)

    def install(self) -> None:
        pass

    def check(self) -> None:
        pass


def _fake_view_classes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace every widget the shell builders create with a recording fake."""

    for name in (
        "MicrophoneCard", "LayoutOptionMenu", "LayoutScrollableFrame", "PlainLabel",
        "UsageStatsTable", "Card", "CardHeading", "DottedPaper", "LogoMark", "PillButton",
        "StatusDiagram", "TextBox",
    ):
        monkeypatch.setattr(f"voice_muffin.gui.shell.{name}", _Widget)
    # The custom caption subclasses real native windows; fakes have none.
    monkeypatch.setattr(
        "voice_muffin.gui.shell.window_caption", lambda window, **_options: _Caption(window)
    )
    monkeypatch.setattr("voice_muffin.gui.shell.PaperScrollableFrame", _Page)
    monkeypatch.setattr("voice_muffin.gui.shell.follow_width", lambda *_args, **_options: None)
    for name in ("CTkFrame", "CTkButton", "CTkCheckBox", "CTkLabel", "CTkFont"):
        monkeypatch.setattr(f"voice_muffin.gui.shell.ctk.{name}", _Widget)


class _Workers:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def bootstrap(self) -> bool:
        self.calls.append("bootstrap")
        return True

    def start_session(self) -> bool:
        self.calls.append("start")
        return True

    def stop_session(self) -> bool:
        self.calls.append("stop")
        return True


def _shell(path: Path) -> Any:
    """Exercise real shell intents and message handling without a Tk display."""

    shell: Any = object.__new__(VoiceMuffinShell)
    shell._tk_thread_id = threading.get_ident()
    shell._preferences_path = path
    shell._preferences = load_gui_preferences(path)
    shell._welcome_scheduled = False
    shell._welcome_window = None
    shell._show_home_diagnostics = False
    shell._presenter = Presenter(auto_start=load_gui_preferences(path).auto_start)
    shell._workers = _Workers()
    shell._messages = queue.Queue()
    shell._closing = False
    shell._pump_after_id = None
    shell._auto_start_checkbox = _Widget()
    shell._auto_start_checkbox.value = int(shell._presenter.state.auto_start)
    shell._render = lambda: None
    shell._render_splash = lambda: None
    shell._ensure_uia_preload = lambda: None
    shell._record_startup_duration = lambda _model_id: None
    shell._timing_model_id = None
    shell._reload_resume_mic_state = None
    shell._grid_recovery_active = False
    shell._grid_recovery_restart_used = False
    shell._grid_recovery_alerted = False
    shell._command_recovery_active = False
    shell._command_recovery_restart_used = False
    shell._command_recovery_alerted = False
    shell._command_problem_streak = 0
    shell._command_problem_utterance_id = None
    shell._modifier_recovery_active = False
    shell._modifier_recovery_restart_used = False
    shell._modifier_recovery_alerted = False
    shell._main_visible = True
    shell._sync_tray = lambda: None
    shell._dispatch_surface = lambda _event: None
    shell.after = lambda _delay, _callback: "after-id"
    return shell


def _ready_message() -> SessionReadyMsg:
    return SessionReadyMsg(SessionDisplayInfo(
        recognition_sources=("general",),
        bias_vocabulary="command_plus_context",
        mixed_text_mode="live",
        quality_status="vosk",
    ))


def _running_shell(path: Path) -> Any:
    shell = _shell(path)
    shell._presenter.state.environment_ready = True
    assert shell._presenter.start_intent()
    shell._presenter.apply(_ready_message())
    return shell


def _disabled_grid_event(utterance_id: str = "grid-failure") -> UtteranceRecognized:
    return UtteranceRecognized(
        utterance_id,
        "",
        0.0,
        source="grid_label",
        status="deadline_exceeded",
        detail="grid label recognition deadline exceeded",
        configured_sources=("general", "grid_label"),
        enabled_sources=("general",),
        admitted_sources=("grid_label",),
        routing_mode="grid_transient",
    )


def _command_problem_event(
    utterance_id: str,
    *,
    status: str = "source_overloaded",
    disabled: bool = False,
) -> UtteranceRecognized:
    source = "general" if disabled else "command_bias"
    return UtteranceRecognized(
        utterance_id,
        "",
        0.0,
        source=source,  # type: ignore[arg-type]
        status=status,  # type: ignore[arg-type]
        detail=(
            "stream finalization deadline exceeded"
            if disabled
            else "streaming frame queue capacity exceeded"
        ),
        configured_sources=("general", "command_bias"),
        enabled_sources=(
            ("general",) if disabled else ("general", "command_bias")
        ),
        admitted_sources=(
            ("general",) if disabled else ("general", "command_bias")
        ),
    )


def _healthy_command_event(utterance_id: str) -> UtteranceRecognized:
    return UtteranceRecognized(
        utterance_id,
        "undo",
        0.0,
        source="command_bias",
        configured_sources=("general", "command_bias"),
        enabled_sources=("general", "command_bias"),
        admitted_sources=("general", "command_bias"),
        text_length=len("undo"),
    )


def _mixed_text_event(
    utterance_id: str,
    *,
    stale_modifier: bool,
) -> MixedTextConsumed:
    detail = (
        "modifiers_not_neutral; held=ctrl; Voice Muffin's keyboard controller "
        "still records ctrl as held by an earlier voice command"
        if stale_modifier
        else "delivered"
    )
    return MixedTextConsumed(
        utterance_id=utterance_id,
        program_id=f"{utterance_id}-program",
        consumer_id="live",
        status="rejected" if stale_modifier else "success",
        directive_ids=(),
        payload_present=True,
        payload_source="general_fallback",
        execution_observation_present=True,
        consumed=not stale_modifier,
        committed=not stale_modifier,
        details=detail,
        platform_text_effects_total=0 if stale_modifier else 1,
        platform_text_effects_executed=0 if stale_modifier else 1,
        failure_code="modifiers_not_neutral" if stale_modifier else None,
        text_delivery_details=detail,
    )


def test_grid_worker_unavailability_requires_persistent_failure_evidence() -> None:
    quarantined = UtteranceRecognized(
        "grid-quarantined",
        "",
        0.0,
        source="grid_label",
        status="recognizer_error",
        detail="recognition worker is quarantined after a reset/start failure",
        configured_sources=("general", "grid_label"),
        enabled_sources=("general", "grid_label"),
    )
    per_utterance_failure = UtteranceRecognized(
        "grid-finalize-failure",
        "",
        0.0,
        source="grid_label",
        status="recognizer_error",
        detail="adapter finalization failed: temporary decoder error",
        configured_sources=("general", "grid_label"),
        enabled_sources=("general", "grid_label"),
    )

    assert _grid_worker_unavailable_detail(_disabled_grid_event()) == (
        "grid label recognition deadline exceeded"
    )
    assert _grid_worker_unavailable_detail(quarantined) == quarantined.detail
    assert _grid_worker_unavailable_detail(per_utterance_failure) is None


@pytest.mark.parametrize(
    "status",
    (
        "deadline_exceeded",
        "disabled",
        "overflow",
        "recognizer_error",
        "source_overloaded",
        "stopped",
    ),
)
def test_command_worker_problem_detects_failures_and_persistent_disabled_state(
    status: str,
) -> None:
    problem = _command_problem_event("problem", status=status)
    disabled = _command_problem_event(
        "disabled",
        status="deadline_exceeded",
        disabled=True,
    )

    assert _command_worker_problem_detail(problem) == problem.detail
    assert _command_worker_problem_detail(disabled) == disabled.detail
    assert _command_worker_problem_detail(_healthy_command_event("healthy")) is None


def test_consecutive_command_worker_problems_trigger_one_bounded_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings: list[tuple[str, str]] = []
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "voice_muffin.gui.shell.messagebox.showwarning",
        lambda title, text, **_options: warnings.append((title, text)),
    )
    monkeypatch.setattr(
        "voice_muffin.gui.shell.messagebox.showerror",
        lambda title, text, **_options: errors.append((title, text)),
    )
    shell = _running_shell(tmp_path / "gui-preferences.json")

    shell._messages.put(RuntimeEventMsg(_command_problem_event("first")))
    shell._pump_messages()
    assert shell._workers.calls == []
    assert shell._command_problem_streak == 1

    # Multiple source events for one utterance are one health observation.
    shell._messages.put(RuntimeEventMsg(_command_problem_event(
        "second",
        status="deadline_exceeded",
        disabled=True,
    )))
    shell._messages.put(RuntimeEventMsg(_command_problem_event(
        "second",
        status="deadline_exceeded",
    )))
    shell._pump_messages()

    assert shell._workers.calls == ["stop"]
    assert shell._presenter.state.phase == "stopping"
    assert shell._command_recovery_active
    assert len(warnings) == 1
    assert warnings[0][0] == "Command recognition degraded"
    assert "2 consecutive utterances" in warnings[0][1]
    assert "Commands remain available" in warnings[0][1]
    assert errors == []

    shell._messages.put(SessionStoppedMsg("Stopped."))
    shell._pump_messages()
    assert shell._workers.calls == ["stop", "start"]
    assert shell._presenter.state.phase == "starting"

    shell._messages.put(_ready_message())
    shell._pump_messages()
    assert shell._presenter.state.phase == "running"
    assert not shell._command_recovery_active
    assert shell._command_recovery_restart_used

    shell._messages.put(RuntimeEventMsg(_command_problem_event("again-1")))
    shell._messages.put(RuntimeEventMsg(_command_problem_event("again-2")))
    shell._pump_messages()
    assert shell._workers.calls == ["stop", "start"]
    assert len(errors) == 1
    assert "will not restart again automatically" in errors[0][1]

    shell._messages.put(RuntimeEventMsg(_healthy_command_event("recovered")))
    shell._messages.put(RuntimeEventMsg(_command_problem_event("later-1")))
    shell._messages.put(RuntimeEventMsg(_command_problem_event("later-2")))
    shell._pump_messages()
    assert shell._workers.calls == ["stop", "start", "stop"]
    assert len(warnings) == 2


def test_healthy_command_result_breaks_the_problem_streak(tmp_path: Path) -> None:
    shell = _running_shell(tmp_path / "gui-preferences.json")

    shell._messages.put(RuntimeEventMsg(_command_problem_event("first")))
    shell._messages.put(RuntimeEventMsg(_healthy_command_event("healthy")))
    shell._messages.put(RuntimeEventMsg(_command_problem_event("later")))
    shell._pump_messages()

    assert shell._workers.calls == []
    assert shell._command_problem_streak == 1
    assert shell._command_problem_utterance_id == "later"


def test_stale_modifier_state_warns_and_performs_one_bounded_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings: list[tuple[str, str]] = []
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "voice_muffin.gui.shell.messagebox.showwarning",
        lambda title, text, **_options: warnings.append((title, text)),
    )
    monkeypatch.setattr(
        "voice_muffin.gui.shell.messagebox.showerror",
        lambda title, text, **_options: errors.append((title, text)),
    )
    shell = _running_shell(tmp_path / "gui-preferences.json")
    problem = _mixed_text_event("stale", stale_modifier=True)

    assert _modifier_state_recovery_detail(problem) == problem.text_delivery_details
    shell._messages.put(RuntimeEventMsg(problem))
    shell._pump_messages()

    assert shell._workers.calls == ["stop"]
    assert shell._presenter.state.phase == "stopping"
    assert shell._modifier_recovery_active
    assert warnings[0][0] == "Keyboard state needs recovery"
    assert "restart the session automatically" in warnings[0][1]
    assert "loaded recognition models will be reused" in warnings[0][1]
    assert "held=ctrl" in warnings[0][1]
    assert errors == []

    shell._messages.put(SessionStoppedMsg("Stopped."))
    shell._pump_messages()
    assert shell._workers.calls == ["stop", "start"]
    assert shell._presenter.state.phase == "starting"

    shell._messages.put(_ready_message())
    shell._pump_messages()
    assert shell._presenter.state.phase == "running"
    assert not shell._modifier_recovery_active
    assert shell._modifier_recovery_restart_used

    shell._messages.put(RuntimeEventMsg(
        _mixed_text_event("stale-again", stale_modifier=True)
    ))
    shell._pump_messages()
    assert shell._workers.calls == ["stop", "start"]
    assert len(errors) == 1
    assert "will not restart again automatically" in errors[0][1]

    shell._messages.put(RuntimeEventMsg(
        _mixed_text_event("healthy", stale_modifier=False)
    ))
    shell._messages.put(RuntimeEventMsg(
        _mixed_text_event("later", stale_modifier=True)
    ))
    shell._pump_messages()
    assert shell._workers.calls == ["stop", "start", "stop"]
    assert len(warnings) == 2


def test_grid_worker_failure_warns_and_performs_one_bounded_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings: list[tuple[str, str]] = []
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "voice_muffin.gui.shell.messagebox.showwarning",
        lambda title, text, **_options: warnings.append((title, text)),
    )
    monkeypatch.setattr(
        "voice_muffin.gui.shell.messagebox.showerror",
        lambda title, text, **_options: errors.append((title, text)),
    )
    shell = _running_shell(tmp_path / "gui-preferences.json")

    shell._messages.put(RuntimeEventMsg(_disabled_grid_event()))
    shell._messages.put(RuntimeEventMsg(_disabled_grid_event("duplicate")))
    shell._pump_messages()

    assert shell._workers.calls == ["stop"]
    assert shell._presenter.state.phase == "stopping"
    assert shell._grid_recovery_active
    assert len(warnings) == 1
    assert warnings[0][0] == "Grid recognition unavailable"
    assert "No mouse action was performed." in warnings[0][1]
    assert errors == []

    shell._messages.put(SessionStoppedMsg("Stopped."))
    shell._pump_messages()
    assert shell._workers.calls == ["stop", "start"]
    assert shell._presenter.state.phase == "starting"

    shell._messages.put(_ready_message())
    shell._pump_messages()
    assert shell._presenter.state.phase == "running"
    assert not shell._grid_recovery_active
    assert shell._grid_recovery_restart_used

    shell._messages.put(RuntimeEventMsg(_disabled_grid_event("failed-again")))
    shell._messages.put(RuntimeEventMsg(_disabled_grid_event("failed-again-2")))
    shell._pump_messages()
    assert shell._workers.calls == ["stop", "start"]
    assert len(errors) == 1
    assert "will not restart again automatically" in errors[0][1]

    shell._messages.put(RuntimeEventMsg(UtteranceRecognized(
        "grid-healthy",
        "two k k",
        0.0,
        source="grid_label",
        configured_sources=("general", "grid_label"),
        enabled_sources=("general", "grid_label"),
        admitted_sources=("grid_label",),
        routing_mode="grid_transient",
        text_length=len("two k k"),
    )))
    shell._messages.put(RuntimeEventMsg(_disabled_grid_event("later-failure")))
    shell._pump_messages()
    assert shell._workers.calls == ["stop", "start", "stop"]
    assert len(warnings) == 2


def test_preferences_use_the_existing_per_user_storage_location(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert default_gui_preferences_path() == tmp_path / "Voice Muffin" / "gui-preferences.json"
    monkeypatch.delenv("LOCALAPPDATA")
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: tmp_path))
    assert default_gui_preferences_path() == (
        tmp_path / ".voice-muffin" / "Voice Muffin" / "gui-preferences.json"
    )


def test_preferences_round_trip_both_values_without_a_bom(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "gui-preferences.json"
    assert load_gui_preferences(path) == GuiPreferences(auto_start=False)
    for enabled in (True, False):
        save_gui_preferences(GuiPreferences(auto_start=enabled), path)
        assert load_gui_preferences(path) == GuiPreferences(auto_start=enabled)
        assert not path.read_bytes().startswith(b"\xef\xbb\xbf")
        assert json.loads(path.read_text(encoding="utf-8")) == asdict(GuiPreferences(auto_start=enabled))


@pytest.mark.parametrize("payload", [
    "broken json", "null", "[]", "true", "{}", '{"auto_start": null}',
    '{"auto_start": "true"}', '{"auto_start": 1}', '{"auto_start": []}',
])
def test_invalid_preferences_never_enable_auto_start(tmp_path: Path, payload: str) -> None:
    path = tmp_path / "gui-preferences.json"
    path.write_text(payload, encoding="utf-8")
    assert load_gui_preferences(path) == GuiPreferences(auto_start=False)


def test_unreadable_preferences_default_to_manual_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def denied(*_args: object, **_kwargs: object) -> str:
        raise PermissionError("unreadable settings")

    monkeypatch.setattr(Path, "read_text", denied)
    assert load_gui_preferences(tmp_path / "gui-preferences.json") == GuiPreferences()


def test_failed_atomic_save_preserves_previous_settings_and_cleans_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "gui-preferences.json"
    save_gui_preferences(GuiPreferences(auto_start=True), path)

    def denied(*_args: object, **_kwargs: object) -> None:
        raise PermissionError("cannot replace settings")

    monkeypatch.setattr("voice_muffin.gui.preferences.replace_file", denied)
    with pytest.raises(PermissionError, match="cannot replace settings"):
        save_gui_preferences(GuiPreferences(auto_start=False), path)

    assert load_gui_preferences(path) == GuiPreferences(auto_start=True)
    assert tuple(tmp_path.iterdir()) == (path,)


@windows_only
def test_a_save_lands_while_another_process_holds_the_settings_open(tmp_path: Path) -> None:
    # A scanner opens the file right after a save; the legacy rename was then
    # refused and the checkbox change was lost.
    path = tmp_path / "gui-preferences.json"
    save_gui_preferences(GuiPreferences(auto_start=False), path)
    with held_open(path):
        save_gui_preferences(GuiPreferences(auto_start=True), path)
    assert load_gui_preferences(path) == GuiPreferences(auto_start=True)
    assert tuple(tmp_path.iterdir()) == (path,)


@pytest.mark.parametrize("enabled", [False, True])
def test_home_checkbox_restores_the_preference_and_wires_its_handler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool,
) -> None:
    path = tmp_path / "gui-preferences.json"
    save_gui_preferences(GuiPreferences(auto_start=enabled), path)
    shell = _shell(path)
    shell._home_page = _Page()
    _fake_view_classes(monkeypatch)

    shell._build_home_page()

    checkbox = shell._auto_start_checkbox
    assert checkbox.options["text"] == "Auto start"
    assert checkbox.options["command"] == shell._on_auto_start
    assert checkbox.get() == int(enabled)
    # Auto start lives in the Settings island beside Always on top.
    assert checkbox.parent is shell._settings_island
    assert shell._topmost_checkbox.parent is shell._settings_island
    assert shell._workers.calls == []


@pytest.mark.parametrize("build_date", [None, "2026-08-28 14:03:02 UTC"])
def test_debug_shows_the_build_date_beside_the_logs_only_when_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, build_date: str | None,
) -> None:
    shell = _shell(tmp_path / "gui-preferences.json")
    shell._debug_page = _Widget()
    shell._layout = None
    _fake_view_classes(monkeypatch)
    monkeypatch.setattr("voice_muffin.gui.shell.packaged_build_date", lambda: build_date)

    shell._build_debug_page()

    label = shell._build_date_label
    if build_date is None:
        assert label is None
    else:
        assert label.options["text"] == f"Build date: {build_date}"
        # The date sits in the RECOGNITION LOGS island on DEBUG, not HOME.
        assert label.parent is shell._logs_warning_label.parent
        assert label.parent.parent is shell._debug_page


@pytest.mark.parametrize("show", [False, True])
def test_context_is_always_at_top_of_debug_and_never_on_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, show: bool,
) -> None:
    shell = _shell(tmp_path / "gui-preferences.json")
    shell._show_home_diagnostics = show
    shell.bind = lambda *_args, **_options: None
    shell.configure = lambda **_options: None
    _fake_view_classes(monkeypatch)
    parents: dict[str, Any] = {}
    status_row = VoiceMuffinShell._status_row

    def record(parent: Any, row: int, column: int, title: str, **options: Any) -> Any:
        parents[title] = parent
        return status_row(parent, row, column, title, **options)

    monkeypatch.setattr(VoiceMuffinShell, "_status_row", staticmethod(record))

    shell._build_controls()

    status, context = parents["Engine"], parents["Field editable?"]
    assert parents["Worker errors"] is status and parents["Special"] is context
    assert status.parent is shell._home_page.content
    assert bool(status.grid_options) == show
    assert context.parent is shell._debug_page
    assert context.grid_options["row"] < shell._logs_scroll.grid_options["row"]
    assert list(shell._nav_buttons) == [
        "home", "vocabulary", "commands", "applications", "debug",
    ]
    debug = shell._nav_buttons["debug"]
    assert debug.options["text"].casefold() == "debug"


def test_documentation_panel_opens_local_and_online_guides_without_leaving_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    shell = _shell(tmp_path / "gui-preferences.json")
    shell.bind = lambda *_args, **_options: None
    shell.configure = lambda **_options: None
    _fake_view_classes(monkeypatch)
    buttons: list[_Widget] = []

    def record(*args: Any, **kwargs: Any) -> _Widget:
        button = _Widget(*args, **kwargs)
        buttons.append(button)
        return button

    monkeypatch.setattr("voice_muffin.gui.shell.PillButton", record)
    shell._build_controls()
    actions = [button.options["command"] for button in buttons if button.parent is shell._help_island]
    assert actions == [
        shell._open_reference_sheet, shell._open_manual, shell._on_about, shell._on_welcome, shell._open_discord,
    ]
    assert not any(button.options.get("command") == shell._on_about
                   for button in buttons if button.parent is shell._settings_island)
    opened: list[str] = []
    monkeypatch.setattr("voice_muffin.gui.shell.webbrowser.open", lambda url: opened.append(url) or True)
    actions[0]()
    actions[1]()
    actions[-1]()
    # CI tests the installed wheel, which opens its own copy of the page.
    sheet = locate_gui_asset(REFERENCE_SHEET_PATH)
    assert sheet is not None and sheet.is_file()
    # Follow the published manual and its current invite if either address changes.
    config = Path(__file__).resolve().parents[1] / "zensical.toml"
    project = tomllib.loads(config.read_text(encoding="utf-8"))["project"]
    invite = next(item["link"] for item in project["extra"]["social"] if "discord" in item["icon"])
    assert opened == [sheet.as_uri(), project["site_url"], invite]
    assert shell._presenter.state.active_page == "home"


def test_reference_sheet_uses_local_bundle_path_and_handles_failed_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    shell = _shell(tmp_path / "gui-preferences.json")
    install = tmp_path / "Voice Muffin #1"
    sheet = install / "manual/reference-sheet.html"
    sheet.parent.mkdir(parents=True)
    monkeypatch.setattr("sys.frozen", True, raising=False)
    monkeypatch.setattr("sys.executable", str(install / "VoiceMuffin.exe"))
    messages: list[str] = []
    opened: list[str] = []
    monkeypatch.setattr("voice_muffin.gui.shell.messagebox.showerror",
                        lambda title, text, parent: messages.append(text))
    monkeypatch.setattr("voice_muffin.gui.shell.webbrowser.open", lambda url: opened.append(url) or False)

    shell._open_reference_sheet()
    assert messages and not opened
    sheet.write_text("offline", encoding="utf-8")
    shell._open_reference_sheet()
    assert opened == [sheet.as_uri()]
    assert len(messages) == 2 and str(sheet) in messages[-1]


def test_welcome_only_counts_the_first_three_successful_launches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "gui-preferences.json"
    save_gui_preferences(GuiPreferences(auto_start=True, show_input_level=True), path)
    startup = StartupSurfaceAction("attempt_main", target="main", handoff=True)
    restore = StartupSurfaceAction("attempt_main", target="main", explicit=True)
    for launch in range(1, 5):
        shell = _shell(path)
        dialog = Mock()
        monkeypatch.setattr("voice_muffin.gui.shell.WelcomeDialog", dialog)
        shell.after_idle = lambda callback: callback()
        shell._display_main = Mock(side_effect=OSError("display failed"))
        shell._attempt_main_display(startup)
        dialog.assert_not_called()
        shell._display_main = Mock()
        shell._attempt_main_display(startup)
        shell._attempt_main_display(restore)
        # A reload can need the splash again, even after Welcome has been dismissed.
        shell._attempt_main_display(startup)
        assert dialog.call_count == int(launch <= 3)
        dialog.return_value.deiconify.assert_not_called()
        shell._on_welcome()
        shell._on_welcome()
        dialog.assert_called_once()
        assert dialog.return_value.deiconify.call_count == (2 if launch <= 3 else 1)
        assert load_gui_preferences(path) == shell._preferences == GuiPreferences(
            auto_start=True, show_input_level=True, welcome_shown=min(launch, 3),
        )


@pytest.mark.parametrize("value", [True, "1", -1, 4, 1.5])
def test_invalid_welcome_count_is_rejected(value: Any) -> None:
    with pytest.raises(ValueError, match="welcome_shown"):
        GuiPreferences(welcome_shown=value)


def test_default_startup_loads_but_does_not_listen(tmp_path: Path) -> None:
    shell = _shell(tmp_path / "gui-preferences.json")
    shell._begin_bootstrap()
    shell._messages.put(_ready_message())
    shell._pump_messages()

    assert shell._workers.calls == ["bootstrap"]
    assert shell._presenter.state.phase == "ready"
    assert shell._presenter.state.mic_state is None


def test_saved_auto_start_waits_for_readiness_and_starts_only_once(tmp_path: Path) -> None:
    path = tmp_path / "gui-preferences.json"
    save_gui_preferences(GuiPreferences(auto_start=True), path)
    shell = _shell(path)
    shell._begin_bootstrap()
    assert shell._workers.calls == ["bootstrap"]
    assert shell._presenter.state.start_requested_after_loading

    shell._messages.put(_ready_message())
    shell._pump_messages()
    assert shell._workers.calls == ["bootstrap", "start"]
    assert shell._presenter.state.phase == "starting"
    assert not shell._presenter.state.start_requested_after_loading

    shell._messages.put(_ready_message())
    shell._messages.put(_ready_message())
    shell._pump_messages()
    assert shell._presenter.state.phase == "running"
    assert shell._presenter.state.mic_state == "awake"
    assert shell._workers.calls == ["bootstrap", "start"]

    shell._on_stop()
    shell._messages.put(SessionStoppedMsg("Stopped."))
    shell._pump_messages()
    assert shell._presenter.state.phase == "ready"
    assert shell._workers.calls == ["bootstrap", "start", "stop"]
    assert load_gui_preferences(path).auto_start


@pytest.mark.parametrize("cancel", [False, True])
def test_failed_or_cancelled_loading_does_not_auto_start(
    tmp_path: Path, cancel: bool,
) -> None:
    path = tmp_path / "gui-preferences.json"
    save_gui_preferences(GuiPreferences(auto_start=True), path)
    shell = _shell(path)
    shell._begin_bootstrap()
    if cancel:
        shell._on_stop()
        shell._messages.put(SessionStoppedMsg("Loading cancelled."))
    else:
        shell._messages.put(BootstrapFailedMsg("model", "missing model"))
    shell._messages.put(_ready_message())
    shell._pump_messages()

    assert "start" not in shell._workers.calls
    assert not shell._presenter.state.start_requested_after_loading
    assert shell._presenter.state.phase == ("idle" if cancel else "failed")


def test_changing_checkbox_saves_without_starting_or_stopping_current_session(tmp_path: Path) -> None:
    path = tmp_path / "gui-preferences.json"
    shell = _shell(path)
    shell._presenter.state.phase = "running"
    for enabled in (True, False):
        shell._auto_start_checkbox.value = int(enabled)
        shell._on_auto_start()
        assert load_gui_preferences(path).auto_start is enabled
        assert shell._presenter.state.auto_start is enabled
        assert shell._presenter.state.phase == "running"
        assert shell._presenter.state.status_note.startswith("Auto start saved:")
        assert shell._workers.calls == []

    # A later launch must see the last saved choice, not the current engine state.
    reopened = _shell(path)
    reopened._begin_bootstrap()
    reopened._messages.put(_ready_message())
    reopened._pump_messages()
    assert reopened._workers.calls == ["bootstrap"]


@pytest.mark.parametrize("saved", [False, True])
def test_save_failure_restores_checkbox_and_reports_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, saved: bool,
) -> None:
    path = tmp_path / "gui-preferences.json"
    save_gui_preferences(GuiPreferences(auto_start=saved), path)
    shell = _shell(path)
    shell._auto_start_checkbox.value = int(not saved)

    def failed_save(*_args: object, **_kwargs: object) -> None:
        raise OSError("settings disk full")

    monkeypatch.setattr("voice_muffin.gui.shell.save_gui_preferences", failed_save)
    shell._on_auto_start()

    assert shell._auto_start_checkbox.get() == int(saved)
    assert shell._presenter.state.auto_start is saved
    assert load_gui_preferences(path).auto_start is saved
    assert "Auto start setting could not be saved" in shell._presenter.state.status_note
    assert "settings disk full" in shell._presenter.state.worker_errors[-1]
    assert shell._workers.calls == []


def test_meter_setting_shows_the_audio_level_bar_and_keeps_the_watch_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    shell = _shell(tmp_path / "gui-preferences.json")
    shell._preferences = replace(
        shell._preferences, watch_input_volume=True, show_input_level=False,
    )
    shown: list[bool] = []
    shell._microphone_card = type("Card", (), {"show_level": staticmethod(shown.append)})()
    saved: list[dict[str, bool]] = []
    shell._set_input_options = lambda **options: saved.append(options)
    shell._meter_checkbox = _Widget()
    shell._meter_checkbox.select()

    shell._on_meter_option()

    assert shown == [True]
    assert saved == [{"watch": True, "meter": True}]
