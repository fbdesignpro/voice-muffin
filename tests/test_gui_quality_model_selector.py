# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.model_fakes import complete_model_tree
from voice_muffin.core.config import AppConfig, load_config, load_settings
from voice_muffin.core.user_data import user_settings_path
from voice_muffin.gui.presenter import (
    CudaAvailabilityMsg,
    Presenter,
    QualityModelReloadedMsg,
    SessionDisplayInfo,
    SessionReadyMsg,
)
from voice_muffin.gui.shell import VoiceMuffinShell
from voice_muffin.gui.startup_surface import ReloadStarted
from voice_muffin.recognition.cuda_runtime import CudaAvailability
from voice_muffin.runtime.bootstrap import EnvironmentOptions


class _Menu:
    def __init__(self) -> None:
        self.options: dict[str, object] = {}
        self.value = ""

    def configure(self, **options: object) -> None:
        self.options.update(options)

    def set(self, value: str) -> None:
        self.value = value


class _Workers:
    def __init__(self, config_path: Path, config: AppConfig) -> None:
        self.environment = SimpleNamespace(config=config)
        self.environment_options = EnvironmentOptions(
            config_path=config_path,
            settings_path=user_settings_path(),
        )
        # The running snapshot the handler stages against.
        self.settings = load_settings(config_path, overlay_path=user_settings_path())
        self.prepared: list[Any] = []
        self.reload_mic_states: list[str] = []
        self.start_calls = 0
        self.mic_requests: list[tuple[str, str]] = []

    def reload_quality_model(
        self,
        prepared: Any,
        *,
        initial_mic_state: str = "awake",
    ) -> bool:
        self.prepared.append(prepared)
        self.reload_mic_states.append(initial_mic_state)
        return True

    def start_session(self) -> bool:
        self.start_calls += 1
        return True

    def request_mic_change(self, action: str, *, origin: str) -> bool:
        self.mic_requests.append((action, origin))
        return True


def _shell(config_path: Path, config: AppConfig) -> Any:
    shell: Any = object.__new__(VoiceMuffinShell)
    shell._tk_thread_id = threading.get_ident()
    shell._config_path = config_path
    shell._presenter = Presenter()
    shell._presenter.begin_loading()
    shell._presenter.apply(
        SessionReadyMsg(
            SessionDisplayInfo(
                recognition_sources=("general",),
                bias_vocabulary="command_plus_context",
                mixed_text_mode="live",
                quality_status="whisper",
                quality_model_id=config.models.quality_model,
                quality_model_availability=config.models.availability(),
            )
        )
    )
    shell._workers = _Workers(config_path, config)
    shell._quality_model_menu = _Menu()
    shell._model_menu_labels = {}
    shell._rendered_model_menu_value = None
    shell._applied_options = {}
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
    shell._timing_model_id = None
    shell._startup_started_monotonic = None
    shell._messages = queue.Queue()
    shell._closing = False
    shell._pump_after_id = None
    shell._render = lambda: None
    shell._render_splash = lambda: None
    shell._sync_tray = lambda: None
    shell._record_model_duration = lambda _model_id, _duration: None
    shell._record_startup_duration = lambda _model_id: None
    shell.after = lambda _delay, _callback: "after-id"
    shell._surface_events = []
    shell._dispatch_surface = shell._surface_events.append
    shell._render_quality_model_selector()
    return shell


def _config(
    tmp_path: Path,
    *,
    complete_vosk: bool = False,
    complete_whisper: bool = True,
) -> tuple[Path, AppConfig]:
    vosk = tmp_path / "vosk-big"
    if complete_vosk:
        complete_model_tree(vosk, "vosk")
    whisper = tmp_path / "base.en"
    if complete_whisper:
        complete_model_tree(whisper, "whisper")
    config_path = tmp_path / "active.toml"
    config_path.write_text(
        "[models]\n"
        'quality_model = "whisper-base"\n'
        'vosk_small_path = "models/vosk/vosk-model-small-en-us-0.15"\n'
        f'vosk_big_path = "{vosk.as_posix()}"\n'
        f'whisper_base_path = "{whisper.as_posix()}"\n'
        f'whisper_small_path = "{(tmp_path / "small.en").as_posix()}"\n',
        encoding="utf-8",
    )
    return config_path, load_config(config_path)


def test_selector_shows_installed_and_missing_entries_in_catalog_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, config = _config(tmp_path)
    shell = _shell(config_path, config)
    # Selection is an upcoming feature: the menu only shows the current model.
    assert shell._quality_model_menu.options["state"] == "disabled"
    monkeypatch.setattr("voice_muffin.gui.shell._MODEL_SELECTION_ENABLED", True)
    shell._render_quality_model_selector()

    assert shell._quality_model_menu.options["values"] == [
        "Vosk Big — English (not installed)",
        "Whisper Base — English",
        "Whisper Small — English (not installed)",
    ]
    assert shell._quality_model_menu.value == "Whisper Base — English"
    assert shell._quality_model_menu.options["state"] == "normal"


def test_missing_selection_rescans_reports_exact_detail_and_resets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, config = _config(tmp_path)
    original = config_path.read_bytes()
    shell = _shell(config_path, config)
    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "voice_muffin.gui.shell.messagebox.showwarning",
        lambda title, detail, **_options: warnings.append((title, detail)),
    )

    # CustomTkinter updates the visible value before invoking its command.
    shell._quality_model_menu.value = "Vosk Big — English (not installed)"
    shell._on_quality_model_selected("Vosk Big — English (not installed)")

    assert shell._quality_model_menu.value == "Whisper Base — English"
    assert warnings == [
        (
            "Quality model not installed",
            (
                f"Vosk Big is not installed ({(tmp_path / 'vosk-big').as_posix()}); "
                f"looked in {tmp_path / 'vosk-big'}: missing model directory"
            ),
        )
    ]
    assert not shell._workers.prepared
    assert config_path.read_bytes() == original


def test_same_model_and_cancelled_confirmation_are_no_ops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, config = _config(tmp_path, complete_vosk=True)
    shell = _shell(config_path, config)
    confirmations: list[str] = []
    monkeypatch.setattr(
        "voice_muffin.gui.shell.messagebox.askokcancel",
        lambda _title, detail, **_options: confirmations.append(detail) or False,
    )

    shell._on_quality_model_selected("Whisper Base — English")
    shell._quality_model_menu.value = "Vosk Big — English"
    shell._on_quality_model_selected("Vosk Big — English")

    assert len(confirmations) == 1
    assert "Recognition will stop while the model reloads" in confirmations[0]
    assert shell._quality_model_menu.value == "Whisper Base — English"
    assert not shell._workers.prepared


def test_confirmed_available_selection_stages_active_config_and_disables_menu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, config = _config(tmp_path, complete_vosk=True)
    shell = _shell(config_path, config)
    monkeypatch.setattr(
        "voice_muffin.gui.shell.messagebox.askokcancel",
        lambda *_args, **_options: True,
    )

    shell._on_quality_model_selected("Vosk Big — English")
    shell._render_quality_model_selector()

    assert len(shell._workers.prepared) == 1
    prepared = shell._workers.prepared[0]
    # The choice is staged for the personal settings; the active file is the base only.
    assert prepared.settings_path == user_settings_path()
    assert prepared.original.base_path == config_path
    assert prepared.candidate_config.models.quality_model == "vosk-big"
    assert not prepared.settings_path.exists()
    assert shell._surface_events == [ReloadStarted()]
    assert shell._presenter.state.phase == "loading"
    assert shell._quality_model_menu.value == "Vosk Big — English"
    assert shell._quality_model_menu.options["state"] == "disabled"
    prepared.discard()


def test_initial_missing_selection_remains_visible_with_runtime_fallback(
    tmp_path: Path,
) -> None:
    config_path, config = _config(tmp_path, complete_whisper=False)
    shell = _shell(config_path, config)

    assert shell._presenter.state.phase == "ready"
    assert shell._quality_model_menu.value == "Whisper Base — English (not installed)"


def test_running_reload_resumes_and_restores_asleep_microphone_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, config = _config(tmp_path, complete_vosk=True)
    shell = _shell(config_path, config)
    assert shell._presenter.start_intent()
    shell._presenter.apply(
        SessionReadyMsg(
            SessionDisplayInfo(
                recognition_sources=("general",),
                bias_vocabulary="command_plus_context",
                mixed_text_mode="live",
                quality_status="whisper",
                quality_model_id="whisper-base",
                quality_model_availability=config.models.availability(),
                initial_mic_state="asleep",
            )
        )
    )
    monkeypatch.setattr(
        "voice_muffin.gui.shell.messagebox.askokcancel",
        lambda *_args, **_options: True,
    )
    shell._on_quality_model_selected("Vosk Big — English")
    prepared = shell._workers.prepared[0]
    candidate = prepared.candidate_config
    display = SessionDisplayInfo(
        recognition_sources=("general",),
        bias_vocabulary="command_plus_context",
        mixed_text_mode="live",
        quality_status="vosk",
        quality_model_id="vosk-big",
        quality_model_availability=candidate.models.availability(),
        initial_mic_state="asleep",
    )

    shell._messages.put(
        QualityModelReloadedMsg(
            display,
            requested_model_id="vosk-big",
            restored=False,
            duration_seconds=1.0,
        )
    )
    shell._pump_messages()

    assert shell._workers.start_calls == 1
    assert shell._presenter.state.phase == "starting"

    shell._messages.put(SessionReadyMsg(display))
    shell._pump_messages()

    assert shell._presenter.state.phase == "running"
    assert shell._workers.reload_mic_states == ["asleep"]
    assert not shell._workers.mic_requests
    prepared.discard()


def test_failed_candidate_records_only_the_successful_restoration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, config = _config(tmp_path, complete_vosk=True)
    shell = _shell(config_path, config)
    recorded: list[tuple[str, float]] = []
    shell._record_model_duration = (
        lambda model_id, duration: recorded.append((model_id, duration))
    )
    monkeypatch.setattr(
        "voice_muffin.gui.shell.messagebox.showerror",
        lambda *_args, **_options: None,
    )
    assert shell._presenter.quality_model_reload_intent("vosk-big")

    shell._messages.put(
        QualityModelReloadedMsg(
            SessionDisplayInfo(
                recognition_sources=("general",),
                bias_vocabulary="command_plus_context",
                mixed_text_mode="live",
                quality_status="whisper",
                quality_model_id="whisper-base",
                quality_model_availability=config.models.availability(),
            ),
            requested_model_id="vosk-big",
            restored=True,
            duration_seconds=1.25,
            error_text="MemoryError: candidate allocation failed",
        )
    )

    shell._pump_messages()

    assert recorded == [("whisper-base", 1.25)]
    assert shell._presenter.state.quality_model_id == "whisper-base"


def test_cuda_note_follows_the_loaded_session_and_explains_the_probe(
    tmp_path: Path,
) -> None:
    config_path, config = _config(tmp_path)
    shell = _shell(config_path, config)
    shell._cuda_note = _Menu()

    shell._presenter.apply(
        CudaAvailabilityMsg(CudaAvailability(False, "No NVIDIA GPU found."))
    )
    shell._render_cuda_state()
    assert shell._cuda_note.options["text"] == "No NVIDIA GPU found."

    # A session decoding on CUDA outranks the probe's answer.
    assert shell._presenter.start_intent()
    shell._presenter.apply(
        SessionReadyMsg(
            SessionDisplayInfo(
                recognition_sources=("general",),
                bias_vocabulary="command_plus_context",
                mixed_text_mode="live",
                quality_status="whisper",
                quality_model_id=config.models.quality_model,
                quality_model_availability=config.models.availability(),
                cuda_in_use=True,
            )
        )
    )
    shell._render_cuda_state()
    assert shell._cuda_note.options["text"] == "Whisper is decoding on the GPU."
