# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Settings for the two overlays and the microphone keyboard shortcut."""

from __future__ import annotations

import queue
from dataclasses import replace
from pathlib import Path

import pytest

from tests.test_gui_model_config import _snapshot
from tests.test_gui_workers_m103 import (
    _environment,
    _FakeBuilder,
    _FakeHotkeyFactory,
    _FakeHotkeyListener,
    _wait_for,
)
from voice_muffin.core.config import GridConfig, ShowConfig, load_settings, parse_hotkey_binding
from voice_muffin.core.overlay_colors import LABEL_COLORS
from voice_muffin.gui.model_config import MoreSettings, prepare_more_settings
from voice_muffin.gui.more_settings import captured_shortcut, label_previews
from voice_muffin.gui.presenter import (
    EnvironmentAppliedMsg,
    GuiMessage,
    HotkeyDiagnosticsMsg,
    Presenter,
    RuntimeEventMsg,
    SessionReadyMsg,
    SessionStoppedMsg,
)
from voice_muffin.gui.workers import GuiWorkers
from voice_muffin.platform.hotkeys import HotkeyDiagnostics
from voice_muffin.runtime.bootstrap import EnvironmentOptions, SessionOptions
from voice_muffin.runtime.events import MicStateChanged


@pytest.mark.parametrize("section", [GridConfig, ShowConfig])
def test_bad_style_rejected(section):
    with pytest.raises(ValueError, match="label_style"):
        section(label_style="unrecognized")


def test_previews_have_both_overlays_and_preserve_the_show_silhouette(tmp_path):
    snapshot, _ = _snapshot(tmp_path)
    samples = label_previews(snapshot.config)
    for kind in ("grid", "show"):
        assert len({samples[kind, key].tobytes() for key in LABEL_COLORS}) == len(LABEL_COLORS)
        white = samples[kind, "white_outline"]
        assert white.getpixel((white.width // 2, white.height // 2))[3] > 0
        # Outlined white must have both light fill and contrasting dark ink.
        pixels = [pixel for _, pixel in white.getcolors(65536)]
        assert (0, 0, 0, 255) in pixels
        assert any(r == g == b == 255 and a for r, g, b, a in pixels)
    assert samples["grid", "white_outline"].getpixel((0, 0)) == (0, 0, 0, 255)
    assert samples["show", "default"].getbbox() == samples["show", "white_outline"].getbbox()


def test_capture_uses_the_global_shortcut_grammar():
    assert captured_shortcut("Control_L", 0) is None
    assert captured_shortcut("M", 4 | 0x20000) == parse_hotkey_binding("ctrl+alt+m")
    assert captured_shortcut("F10", 1, win=True) == parse_hotkey_binding("shift+win+f10")
    with pytest.raises(ValueError):
        captured_shortcut("b", 0)


def test_more_settings_commit_preserves_other_personal_keys(tmp_path):
    snapshot, root = _snapshot(tmp_path, b'# my note\n[grid]\ncell_size_dip = 47\n')
    selected = MoreSettings("black", "dark_purple", captured_shortcut("K", 4 | 1))
    change = prepare_more_settings(snapshot, selected, data_root=root)
    change.commit()
    reloaded = load_settings(snapshot.base_path, overlay_path=change.settings_path)
    assert MoreSettings.from_config(reloaded.config) == selected
    assert reloaded.config.grid.cell_size_dip == 47
    assert change.settings_path.read_bytes().startswith(b"# my note")


@pytest.mark.parametrize("case", ["both", "shortcut_only", "occupied", "file_changed"])
def test_apply_preserves_sleep_and_keeps_old_shortcut_on_failure(
    tmp_path: Path, case: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot, root = _snapshot(tmp_path)
    environment = replace(_environment(), settings=snapshot, config=snapshot.config)
    messages: queue.Queue[GuiMessage] = queue.Queue()
    factory = _FakeHotkeyFactory()
    builder = _FakeBuilder()
    workers = GuiWorkers(
        messages, EnvironmentOptions(), SessionOptions(live=False),
        environment_loader=lambda _options, _progress: environment,
        session_builder=builder, hotkey_factory=factory,
    )
    assert workers.bootstrap()
    try:
        _wait_for(messages, SessionReadyMsg)
        assert workers.start_session()
        _wait_for(messages, SessionReadyMsg)
        first = factory.listener
        assert first is not None
        builder.sessions[-1].mic_state = "asleep"
        workers.recording_shortcut(True)
        first.callback()
        workers.recording_shortcut(False)
        assert not builder.sessions[-1].mic_requests
        if case == "occupied":
            monkeypatch.setattr(
                _FakeHotkeyListener, "diagnostics",
                lambda self: HotkeyDiagnostics("registration_failed", self.binding, "in use"),
            )
        choices = MoreSettings("white_outline", "black", parse_hotkey_binding("ctrl+shift+k"))
        if case == "shortcut_only":
            choices = replace(MoreSettings.from_config(snapshot.config), shortcut=choices.shortcut)
        change = prepare_more_settings(snapshot, choices, data_root=root)
        if case == "file_changed":
            change.settings_path.write_bytes(b"# concurrent edit\n")
        assert workers.apply_saved_configuration(change)
        result, delivered = _wait_for(messages, EnvironmentAppliedMsg)
        assert result.more_settings and result.mic_state == "asleep"
        assert not change.staged_path.exists()
        assert factory.listener is not None
        if case == "file_changed":
            assert result.outcome == "restored"
            assert change.settings_path.read_bytes() == b"# concurrent edit\n"
            assert not first.stopped and factory.listener.stopped
            assert workers.environment is environment and workers.settings is snapshot
            assert builder.sessions[-1].mic_state == "asleep"
            first.callback()
            assert builder.sessions[-1].mic_requests == [("toggle", "hotkey")]
        elif case == "occupied":
            assert result.outcome == "rejected" and "in use" in result.error_text
            assert not first.stopped and factory.listener.stopped
            assert not change.settings_path.exists()
            assert workers.environment is environment
            assert len(builder.sessions) == 1
        else:
            assert result.outcome == "applied"
            assert first.stopped and not factory.listener.stopped
            assert workers.settings is change.candidate
            assert builder.sessions[-1].mic_state == "asleep"
            assert MoreSettings.from_config(workers.environment.config) == choices
            if case == "shortcut_only":
                assert len(builder.sessions) == 1
            else:
                assert MoreSettings.from_config(builder.environments[-1].config) == choices
            assert any(isinstance(m, HotkeyDiagnosticsMsg) and m.shortcut == "Ctrl+Shift+K"
                       for m in delivered)
            factory.listener.callback()
            assert builder.sessions[-1].mic_requests == [("toggle", "hotkey")]
    finally:
        workers.shutdown()
        _wait_for(messages, SessionStoppedMsg)


def test_helper_tracks_the_current_command_phrases_and_mic_state():
    from tests.test_gui_presenter_m103 import _display

    presenter = Presenter()
    display = replace(_display(), sleep_phrases=("go to sleep", "quiet please"),
                      wake_phrases=("wake up", "listen to me"))
    presenter.begin_loading()
    presenter.apply(SessionReadyMsg(display))
    presenter.start_intent()
    presenter.apply(SessionReadyMsg(display))
    assert presenter.state.status_note == 'Say "go to sleep" or "quiet please".'
    presenter.apply(RuntimeEventMsg(MicStateChanged("awake", "asleep", "", origin="hotkey")))
    assert presenter.state.status_note == 'Say "wake up" or "listen to me".'
    presenter.apply(RuntimeEventMsg(MicStateChanged("asleep", "awake", "1", origin="command")))
    assert presenter.state.status_note == 'Say "go to sleep" or "quiet please".'
    assert "origin=command" in presenter.state.activity[-1]
