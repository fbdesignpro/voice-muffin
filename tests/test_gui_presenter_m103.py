# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace

import pytest

from voice_muffin.gui.presenter import (
    BootstrapFailedMsg,
    BootstrapStageMsg,
    HotkeyDiagnosticsMsg,
    InternalErrorMsg,
    Presenter,
    QualityModelReloadedMsg,
    QualityModelReloadPhaseMsg,
    RuntimeEventMsg,
    SessionDisplayInfo,
    SessionReadyMsg,
    SessionStoppedMsg,
)
from voice_muffin.gui.status_diagram import status_view
from voice_muffin.runtime.bootstrap import (
    BOOTSTRAP_STAGES,
    BootstrapProgress,
    BootstrapStage,
)
from voice_muffin.runtime.events import MicChangeOrigin, MicStateChanged, UtteranceOutcome


def test_cold_bootstrap_and_start_sequence_reaches_running() -> None:
    presenter = Presenter()

    assert presenter.begin_loading()
    for stage in BOOTSTRAP_STAGES:
        presenter.apply(
            BootstrapStageMsg(BootstrapProgress(stage, "started", f"begin {stage}"))
        )
        presenter.apply(
            BootstrapStageMsg(BootstrapProgress(stage, "completed", f"end {stage}"))
        )

    presenter.apply(SessionReadyMsg(_display()))

    assert presenter.state.phase == "ready"
    assert presenter.state.progress_fraction == 1.0
    assert presenter.state.environment_ready
    assert presenter.state.mic_state is None
    assert presenter.state.start_enabled

    assert presenter.start_intent()
    assert presenter.state.phase == "starting"
    presenter.apply(SessionReadyMsg(_display()))

    assert presenter.state.phase == "running"
    assert presenter.state.mic_state == "awake"
    assert presenter.state.mic_enabled
    assert presenter.state.consumer_status == "live"
    assert presenter.state.quality_status == "vosk"


@pytest.mark.parametrize("show", [False, True])
def test_running_note_appears_only_when_engine_status_is_shown(show: bool) -> None:
    presenter = Presenter(show_home_diagnostics=show)
    assert presenter.begin_loading()
    presenter.apply(SessionReadyMsg(_display()))
    assert presenter.start_intent()
    presenter.apply(SessionReadyMsg(_display()))

    assert presenter.state.phase == "running"
    # Hidden, the note is cleared rather than left on the startup text.
    assert presenter.state.status_note == (
        "Engine running; recognition sources=general,command_bias" if show else ""
    )


def test_unavailable_quality_status_names_the_active_fast_fallback() -> None:
    presenter = Presenter()
    assert presenter.begin_loading()

    presenter.apply(
        SessionReadyMsg(
            replace(
                _display(),
                quality_status="enabled",
                quality_unavailable_detail="RuntimeError: quality model failed",
            )
        )
    )

    assert presenter.state.quality_status == (
        "Unavailable; dictation uses fast Vosk fallback. "
        "Details: RuntimeError: quality model failed"
    )


def test_restart_returns_to_ready_and_retains_loaded_environment() -> None:
    presenter = _running_presenter()

    assert presenter.stop_intent()
    presenter.apply(SessionStoppedMsg("Session stopped. timed_out=-"))

    assert presenter.state.phase == "ready"
    assert presenter.state.environment_ready
    assert presenter.state.mic_state is None
    assert presenter.start_intent()
    assert presenter.state.phase == "starting"


_STOP_RESULT = "Session stopped. timed_out=- revoked_pending=0"


@pytest.mark.parametrize("errors", [(), ("session component timed out: capture",)])
def test_stopping_shows_plain_words_and_keeps_the_exact_result(
    errors: tuple[str, ...],
) -> None:
    presenter = _running_presenter()

    assert presenter.stop_intent()
    presenter.apply(SessionStoppedMsg(_STOP_RESULT, errors))

    note = presenter.state.status_note
    assert "timed_out" not in note and "revoked_pending" not in note
    assert "is off" in note and "ACTIVE" in note
    # A stop with errors must not read like a clean one.
    assert ("problem" in note) is bool(errors)
    assert any(_STOP_RESULT in line for line in presenter.state.activity)


def test_stopping_shows_the_exact_result_in_home_diagnostics() -> None:
    presenter = Presenter(show_home_diagnostics=True)
    assert presenter.begin_loading()
    presenter.apply(SessionReadyMsg(_display()))
    assert presenter.start_intent()
    presenter.apply(SessionReadyMsg(_display()))

    assert presenter.stop_intent()
    presenter.apply(SessionStoppedMsg(_STOP_RESULT))

    assert presenter.state.status_note == _STOP_RESULT


def test_stop_result_while_quitting_keeps_the_closing_note() -> None:
    presenter = _running_presenter()

    presenter.quit_intent()
    closing = presenter.state.status_note
    presenter.apply(SessionStoppedMsg(f"Shutdown complete. {_STOP_RESULT}"))

    assert presenter.state.status_note == closing


@pytest.mark.parametrize("running", [False, True])
def test_quality_model_reload_returns_to_ready_and_retains_resume_intent(
    running: bool,
) -> None:
    presenter = _running_presenter() if running else _ready_presenter()

    assert presenter.quality_model_reload_intent("whisper-small")
    assert presenter.state.phase == "loading"
    assert not presenter.state.model_selector_enabled
    assert not presenter.state.stop_enabled
    assert presenter.state.start_requested_after_loading is running

    presenter.apply(QualityModelReloadPhaseMsg("reloading", "whisper-small"))
    presenter.apply(
        QualityModelReloadedMsg(
            replace(_display(), quality_model_id="whisper-small"),
            requested_model_id="whisper-small",
            restored=False,
            duration_seconds=2.0,
        )
    )

    assert presenter.state.phase == "ready"
    assert presenter.state.quality_model_id == "whisper-small"
    assert presenter.state.start_requested_after_loading is running
    assert presenter.state.model_selector_enabled


def test_quality_model_failure_reports_restored_model_and_retryable_rollback_failure() -> None:
    presenter = _ready_presenter()
    assert presenter.quality_model_reload_intent("vosk-big")
    presenter.apply(QualityModelReloadPhaseMsg("restoring", "whisper-base"))
    presenter.apply(
        QualityModelReloadedMsg(
            _display(),
            requested_model_id="vosk-big",
            restored=True,
            duration_seconds=1.0,
            error_text="MemoryError: candidate failed",
        )
    )

    assert presenter.state.phase == "ready"
    assert "restored Whisper Base" in presenter.state.status_note

    assert presenter.quality_model_reload_intent("vosk-big")
    presenter.apply(QualityModelReloadPhaseMsg("restoring", "whisper-base"))
    presenter.apply(BootstrapFailedMsg("model", "restore failed"))

    assert presenter.state.phase == "failed"
    assert not presenter.state.environment_ready
    assert presenter.state.retry_enabled


def test_stop_during_start_lands_idle_but_can_start_from_retained_environment() -> None:
    presenter = _ready_presenter()
    assert presenter.start_intent()

    assert presenter.stop_intent()
    presenter.apply(SessionStoppedMsg("Session startup cancelled."))

    assert presenter.state.phase == "idle"
    assert presenter.state.environment_ready
    assert presenter.state.start_enabled


def test_stop_during_cold_loading_does_not_claim_a_cancelled_environment() -> None:
    presenter = Presenter()
    assert presenter.begin_loading()
    presenter.apply(
        BootstrapStageMsg(BootstrapProgress("model", "completed", "loaded"))
    )
    assert presenter.state.environment_ready

    assert presenter.stop_intent()
    presenter.apply(SessionStoppedMsg("Loading cancelled."))

    assert presenter.state.phase == "idle"
    assert not presenter.state.environment_ready
    assert presenter.state.start_enabled
    assert presenter.start_intent()
    assert presenter.state.phase == "loading"


def test_start_before_cold_load_records_followup_start_intent() -> None:
    presenter = Presenter()

    assert presenter.start_intent()
    assert presenter.state.phase == "loading"
    assert presenter.state.start_requested_after_loading
    presenter.apply(SessionReadyMsg(_display()))

    assert presenter.state.phase == "ready"
    assert presenter.state.start_requested_after_loading
    assert presenter.start_intent()
    assert presenter.state.phase == "starting"
    assert not presenter.state.start_requested_after_loading


@pytest.mark.parametrize("origin", ["command", "hotkey", "gui", "api"])
def test_mic_display_changes_only_when_event_arrives(origin: MicChangeOrigin) -> None:
    presenter = _running_presenter()

    assert presenter.mic_toggle_intent() == "asleep"
    presenter.mic_request_result(True)
    assert presenter.state.mic_state == "awake"

    presenter.apply(
        RuntimeEventMsg(
            MicStateChanged(
                "awake",
                "asleep",
                "utterance-1" if origin == "command" else "",
                origin=origin,
            )
        )
    )

    assert presenter.state.mic_state == "asleep"
    assert presenter.state.activity[-1] == (
        f"mic_state origin={origin} old_state=awake new_state=asleep "
        f"utterance_id={'utterance-1' if origin == 'command' else ''!r}"
    )


def test_rejected_mic_request_keeps_state_and_surfaces_status() -> None:
    presenter = _running_presenter()

    assert presenter.mic_toggle_intent() == "asleep"
    presenter.mic_request_result(False)

    assert presenter.state.mic_state == "awake"
    assert "not accepted" in presenter.state.status_note


def test_activity_is_bounded_and_retains_exact_outcome_text() -> None:
    presenter = Presenter(activity_limit=200)

    for index in range(205):
        presenter.apply(
            RuntimeEventMsg(
                UtteranceOutcome(
                    utterance_id=f"utterance-{index}",
                    text=f"exact recognized text {index}",
                    status="success",
                    snapshot_id=f"snapshot-{index}",
                )
            )
        )

    assert len(presenter.state.activity) == 200
    assert "utterance-5" in presenter.state.activity[0]
    assert "exact recognized text 5" in presenter.state.activity[0]
    assert "utterance-204" in presenter.state.activity[-1]
    assert "exact recognized text 204" in presenter.state.activity[-1]


def test_failure_retry_uses_loaded_environment_only_after_model_completed() -> None:
    before_model = Presenter()
    assert before_model.begin_loading()
    before_model.apply(BootstrapFailedMsg("model", "model absent"))
    assert before_model.state.phase == "failed"
    assert before_model.state.failure_stage == "model"
    assert before_model.retry_intent() == "load"
    assert before_model.state.phase == "loading"
    assert before_model.state.failure_stage is None

    after_model = Presenter()
    assert after_model.begin_loading()
    after_model.apply(
        BootstrapStageMsg(BootstrapProgress("model", "completed", "loaded"))
    )
    after_model.apply(BootstrapFailedMsg("backend", "backend unavailable"))
    assert after_model.state.environment_ready
    assert after_model.state.failure_stage == "backend"
    assert after_model.retry_intent() == "start"
    assert after_model.state.phase == "starting"
    assert after_model.state.failure_stage is None


@pytest.mark.parametrize("stage", BOOTSTRAP_STAGES)
def test_every_bootstrap_failure_stage_is_retained_then_cleared(
    stage: BootstrapStage,
) -> None:
    presenter = Presenter()
    assert presenter.begin_loading()

    presenter.apply(BootstrapFailedMsg(stage, f"exact {stage} failure"))

    assert presenter.state.failure_stage == stage
    assert presenter.state.error_text == f"exact {stage} failure"
    assert presenter.retry_intent() == "load"
    assert presenter.state.failure_stage is None

    presenter.apply(SessionReadyMsg(_display()))
    assert presenter.state.failure_stage is None


def test_diagnostics_and_illegal_intents_are_rendered_without_crashing() -> None:
    presenter = Presenter()

    assert presenter.start_intent()
    assert presenter.state.phase == "loading"
    assert not presenter.start_intent()
    assert "Start ignored" in presenter.state.status_note
    assert presenter.stop_intent()
    assert presenter.state.phase == "stopping"
    assert "Stopping" in presenter.state.status_note
    assert not presenter.stop_intent()
    assert "Stop ignored" in presenter.state.status_note

    presenter.apply(
        HotkeyDiagnosticsMsg(
            "hotkey status=registration_failed binding=ctrl+alt+m detail=conflict"
        )
    )
    presenter.apply(InternalErrorMsg("audio worker failed exactly"))

    assert "registration_failed" in presenter.state.hotkey_status
    assert presenter.state.hotkey_shortcut == ""
    presenter.apply(HotkeyDiagnosticsMsg("hotkey status=registered", shortcut="Ctrl+Alt+M"))
    assert presenter.state.hotkey_shortcut == "Ctrl+Alt+M"
    assert status_view(presenter.state).sleep_hint == "Ctrl+Alt+M"
    assert presenter.state.worker_errors == ("audio worker failed exactly",)
    assert presenter.state.activity[-1] == (
        "worker_error text='audio worker failed exactly'"
    )


def test_headless_gui_imports_do_not_load_tk_modules() -> None:
    script = (
        "import sys; "
        "import voice_muffin.gui; "
        "import voice_muffin.gui.presenter; "
        "import voice_muffin.gui.startup_surface; "
        "import voice_muffin.gui.tray; "
        "import voice_muffin.gui.workers; "
        "assert 'tkinter' not in sys.modules; "
        "assert 'customtkinter' not in sys.modules; "
        "assert 'pystray' not in sys.modules; "
        "assert 'PIL' not in sys.modules"
    )
    completed = subprocess.run(
        (
            sys.executable,
            "-c",
            script,
        ),
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr


def _display() -> SessionDisplayInfo:
    return SessionDisplayInfo(
        recognition_sources=("general", "command_bias"),
        bias_vocabulary="command_plus_context",
        mixed_text_mode="live",
        quality_status="vosk",
        pack_diagnostics=("warning: commands.yaml: sample warning",),
    )


def _ready_presenter() -> Presenter:
    presenter = Presenter()
    assert presenter.begin_loading()
    presenter.apply(
        BootstrapStageMsg(BootstrapProgress("model", "completed", "loaded"))
    )
    presenter.apply(SessionReadyMsg(_display()))
    assert presenter.state.phase == "ready"
    return presenter


def _running_presenter() -> Presenter:
    presenter = _ready_presenter()
    assert presenter.start_intent()
    presenter.apply(SessionReadyMsg(_display()))
    assert presenter.state.phase == "running"
    return presenter
