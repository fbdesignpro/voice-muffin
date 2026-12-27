# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Controlled apply of saved configuration, and what a rebuilt environment keeps (V133-9)."""

from __future__ import annotations

import queue
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from tests.m133_helpers import config_at, homophone
from tests.model_fakes import assume_models_present
from tests.test_corrections_store_m132 import chosen
from tests.test_gui_workers_m103 import _environment, _FakeBuilder, _load_environment
from voice_muffin.commands.loader import PackDiagnostic
from voice_muffin.core.config import SettingsLoad
from voice_muffin.gui.presenter import (
    BootstrapFailedMsg,
    BootstrapStageMsg,
    EnvironmentAppliedMsg,
    EnvironmentApplyPhaseMsg,
    GuiMessage,
    InternalErrorMsg,
    Presenter,
    SessionReadyMsg,
    StartupEvidenceMsg,
)
from voice_muffin.gui.workers import GuiWorkers
from voice_muffin.lexicon.store import LexiconStore
from voice_muffin.runtime import bootstrap
from voice_muffin.runtime.bootstrap import (
    EnvironmentOptions,
    RuntimeEnvironment,
    SessionOptions,
    close_runtime_environment,
    compose_runtime_environment,
    recompose_runtime_environment,
)
from voice_muffin.transcription.punctuation import SpokenPunctuationEntry
from voice_muffin.transcription.punctuation_store import PunctuationStore

ARROW = SpokenPunctuationEntry("arrow", ("right arrow",), "->", "policy", "policy")


def has_arrow(environment: RuntimeEnvironment) -> bool:
    return any(
        value.id == "arrow" for value in environment.config.spoken_punctuation_catalog.entries
    )


class Harness:
    """GuiWorkers over fake sessions, with every collaborator of the apply replaceable."""

    def __init__(self, tmp_path: Path) -> None:
        self.messages: queue.Queue[GuiMessage] = queue.Queue()
        self.builder = _FakeBuilder()
        self.store = LexiconStore.from_app_config(config_at(tmp_path))
        self.environment = replace(_environment(), lexicon_store=self.store)
        self.new_config = replace(
            self.environment.config,
            spoken_punctuation_catalog=self._with_arrow(tmp_path),
        )
        self.load_config: Callable[[EnvironmentOptions], Any] = lambda _options: self.new_config
        self.recompose: Callable[..., RuntimeEnvironment] = (
            lambda previous, config, _options, _progress: replace(previous, config=config)
        )
        self.recomposed: list[RuntimeEnvironment] = []
        self.workers = GuiWorkers(
            self.messages,
            EnvironmentOptions(config_path=tmp_path / "config.toml"),
            SessionOptions(live=True),
            environment_loader=lambda options, progress: _load_environment(
                self.environment, options, progress
            ),
            session_builder=self.builder,
            environment_recomposer=self._recompose,
            config_loader=lambda options: self.load_config(options),
        )
        self.seen: list[GuiMessage] = []

    @staticmethod
    def _with_arrow(tmp_path: Path) -> Any:
        store = PunctuationStore.from_config(config_at(tmp_path).transcription)
        return store.save(ARROW).effective

    def _recompose(self, *args: Any) -> RuntimeEnvironment:
        environment = self.recompose(*args)
        self.recomposed.append(environment)
        return environment

    def wait(self, kind: type, timeout: float = 10.0) -> Any:
        while True:
            message = self.messages.get(timeout=timeout)
            self.seen.append(message)
            if isinstance(message, kind):
                return message

    def ready(self) -> None:
        assert self.workers.bootstrap()
        self.wait(SessionReadyMsg)

    def running(self) -> None:
        self.ready()
        assert self.workers.start_session()
        self.wait(SessionReadyMsg)

    def apply(self) -> EnvironmentAppliedMsg:
        self.seen.clear()
        assert self.workers.apply_saved_configuration()
        message = self.wait(EnvironmentAppliedMsg)
        assert isinstance(message, EnvironmentAppliedMsg)
        return message

    def phases(self) -> list[str]:
        return [v.phase for v in self.seen if isinstance(v, EnvironmentApplyPhaseMsg)]


@pytest.fixture
def harness(tmp_path: Path) -> Any:
    value = Harness(tmp_path)
    yield value
    value.workers.shutdown()
    while value.messages.qsize():
        value.messages.get_nowait()
    value.store.close()


@pytest.mark.parametrize("mic_state", ["awake", "asleep"])
def test_a_running_session_is_replaced_and_resumes_with_its_microphone_state(
    harness: Harness, mic_state: str
) -> None:
    harness.running()
    old = harness.builder.sessions[-1]
    old.mic_state = mic_state
    result = harness.apply()
    assert (result.outcome, result.running, result.mic_state) == ("applied", True, mic_state)
    assert harness.phases() == ["validating", "draining", "applying"]
    new = harness.builder.sessions[-1]
    # Stopping the old session is what closes its modes and its replay basis.
    assert old.stopped and new is not old
    assert new.started and not new.stopped
    assert harness.builder.initial_mic_states[-1] == mic_state
    assert has_arrow(harness.builder.environments[-1])
    installed = harness.workers.environment
    assert installed is not None and has_arrow(installed)


def test_a_stopped_runtime_stays_stopped(harness: Harness) -> None:
    harness.ready()
    result = harness.apply()
    assert (result.outcome, result.running) == ("applied", False)
    assert not any(session.started for session in harness.builder.sessions)
    installed = harness.workers.environment
    assert installed is not None and has_arrow(installed)


def test_the_loaded_models_and_the_store_survive_the_rebuild(harness: Harness) -> None:
    harness.running()
    harness.apply()
    installed = harness.workers.environment
    assert installed is not None
    assert installed.model is harness.environment.model
    assert installed.lexicon_store is harness.store
    assert not harness.store.closed


def test_an_invalid_configuration_is_rejected_before_anything_stops(harness: Harness) -> None:
    harness.running()
    session = harness.builder.sessions[-1]

    def invalid(_options: EnvironmentOptions) -> Any:
        raise ValueError("punctuation.json: names no base entry")

    harness.load_config = invalid
    result = harness.apply()
    assert result.outcome == "rejected"
    assert "names no base entry" in (result.error_text or "")
    assert harness.phases() == ["validating"]
    assert session.started and not session.stopped
    assert harness.workers.environment is harness.environment


def test_saved_commands_with_errors_are_rejected_before_anything_stops(
    harness: Harness,
) -> None:
    harness.running()
    session = harness.builder.sessions[-1]
    catalog = harness.new_config.command_catalog
    assert catalog is not None
    broken = PackDiagnostic(
        Path("commands.json"), "user.bad", "error", "deliberate", code="pattern"
    )
    harness.new_config = replace(
        harness.new_config,
        command_catalog=replace(catalog, diagnostics=(broken,)),
    )

    result = harness.apply()

    assert result.outcome == "rejected"
    assert "user.bad: deliberate" in (result.error_text or "")
    assert harness.phases() == ["validating"]
    assert session.started and not session.stopped
    assert harness.workers.environment is harness.environment


@pytest.mark.parametrize("running", [True, False])
def test_a_failed_rebuild_restores_the_previous_environment(
    harness: Harness, running: bool
) -> None:
    (harness.running if running else harness.ready)()

    def broken(*_args: Any) -> RuntimeEnvironment:
        raise RuntimeError("grammar could not be built")

    harness.recompose = broken
    result = harness.apply()
    assert result.outcome == "restored"
    assert "grammar could not be built" in (result.error_text or "")
    assert harness.phases()[-1] == "restoring"
    assert harness.workers.environment is harness.environment
    assert harness.builder.sessions[-1].started is running


def test_a_session_that_will_not_start_restores_the_previous_one(harness: Harness) -> None:
    harness.running()
    original = harness.builder.__call__
    attempts = 0

    def fail_first(environment: RuntimeEnvironment, options: Any, progress: Any) -> Any:
        nonlocal attempts
        attempts += 1
        bundle = original(environment, options, progress)
        if attempts == 1:
            def refuse() -> None:
                raise RuntimeError("microphone is busy")

            bundle.session.start = refuse  # type: ignore[method-assign]
        return bundle

    harness.workers._session_builder = fail_first
    result = harness.apply()
    assert result.outcome == "restored"
    assert "microphone is busy" in (result.error_text or "")
    # The failed candidate was torn down before the old environment returned.
    assert harness.builder.sessions[-2].stopped
    assert harness.builder.sessions[-1].started
    assert harness.workers.environment is harness.environment


def test_when_nothing_can_be_restored_recognition_is_stopped_with_the_reason(
    harness: Harness,
) -> None:
    harness.running()

    def broken(*_args: Any) -> Any:
        raise RuntimeError("no microphone")

    harness.workers._session_builder = broken
    result = harness.apply()
    assert result.outcome == "failed"
    failure = next(v for v in harness.seen if isinstance(v, BootstrapFailedMsg))
    assert "no microphone" in failure.error_text
    assert harness.workers.bundle is None


def test_there_is_never_a_second_running_session(harness: Harness) -> None:
    harness.running()
    running: list[int] = []
    original = harness.builder.__call__

    def counting(*args: Any) -> Any:
        running.append(
            sum(1 for s in harness.builder.sessions if s.started and not s.stopped)
        )
        return original(*args)

    harness.workers._session_builder = counting
    harness.apply()
    # Every session built during the apply found none still running.
    assert running and set(running) == {0}


@pytest.mark.parametrize("flushed", [True, False])
def test_learned_persistence_is_flushed_before_the_rebuild(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, flushed: bool
) -> None:
    harness.running()
    order: list[str] = []

    def observe(previous: RuntimeEnvironment, config: Any, *_args: Any) -> RuntimeEnvironment:
        order.append("recompose")
        return replace(previous, config=config)

    def flush(*_args: object) -> bool:
        order.append("flush")
        return flushed

    harness.recompose = observe
    # The call itself is observed: the writer may finish on its own in time,
    # which would let a missing flush look like a completed one.
    monkeypatch.setattr(harness.store, "flush", flush)
    assert harness.apply().outcome == "applied"
    assert order == ["flush", "recompose"]
    warnings = [v for v in harness.seen if isinstance(v, InternalErrorMsg)]
    # A save still pending is reported; the kept store goes on saving it.
    assert bool(warnings) is not flushed


def test_stop_then_start_does_not_apply(harness: Harness) -> None:
    harness.running()
    harness.workers.stop_session()
    from voice_muffin.gui.presenter import SessionStoppedMsg

    harness.wait(SessionStoppedMsg)
    assert harness.workers.start_session()
    harness.wait(SessionReadyMsg)
    assert harness.recomposed == []
    assert not has_arrow(harness.builder.environments[-1])


def test_there_is_nothing_to_apply_before_the_runtime_is_loaded(harness: Harness) -> None:
    assert not harness.workers.apply_saved_configuration()


# -- presenter ------------------------------------------------------------------


def presenter_in(phase: str, mic_state: str | None = None) -> Presenter:
    presenter = Presenter()
    presenter.state.phase = phase  # type: ignore[assignment]
    presenter.state.mic_state = mic_state  # type: ignore[assignment]
    presenter.state.environment_ready = True
    return presenter


def test_a_rejected_apply_returns_the_running_session_exactly_as_it_was() -> None:
    presenter = presenter_in("running", "asleep")
    assert presenter.environment_apply_intent()
    # Nothing may start, stop, or reload while the session changes hands.
    state = presenter.state
    assert not (state.stop_enabled or state.start_enabled or state.model_selector_enabled)
    presenter.apply(EnvironmentAppliedMsg("rejected", True, "asleep", "invalid"))
    assert (state.phase, state.mic_state) == ("running", "asleep")
    assert "invalid" in state.status_note


@pytest.mark.parametrize("phase", ["idle", "loading", "starting", "stopping", "failed"])
def test_apply_is_refused_away_from_a_safe_boundary(phase: str) -> None:
    presenter = presenter_in(phase)
    assert not presenter.environment_apply_intent()
    assert presenter.state.phase == phase


def test_an_apply_ends_even_when_the_application_is_quitting() -> None:
    presenter = presenter_in("running", "awake")
    presenter.environment_apply_intent()
    presenter.quit_intent()
    presenter.apply(EnvironmentAppliedMsg("applied", True, "awake"))
    assert not presenter.state.applying
    assert presenter.state.quitting


def test_stage_messages_during_an_apply_do_not_lose_the_environment() -> None:
    presenter = presenter_in("ready")
    presenter.environment_apply_intent()
    from voice_muffin.runtime.bootstrap import BootstrapProgress

    presenter.apply(BootstrapStageMsg(BootstrapProgress("session", "completed")))
    assert presenter.state.environment_ready


# -- what a rebuilt environment keeps -----------------------------------------------


@pytest.fixture
def composed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[RuntimeEnvironment, list[object], list[str]]:
    loaded: list[object] = []
    adopted: list[str] = []

    def load(_config: object) -> object:
        loaded.append(object())
        return loaded[-1]

    assume_models_present(monkeypatch, load)
    monkeypatch.setattr(bootstrap, "_load_quality_model", lambda *_a, **_k: (None, None))
    environment = compose_runtime_environment(
        config_at(tmp_path),
        EnvironmentOptions(before_store_adoption=lambda: adopted.append("adopt")),
    )
    return environment, loaded, adopted


def test_composition_takes_the_files_over_before_opening_them(composed: Any) -> None:
    environment, _loaded, adopted = composed
    assert adopted == ["adopt"]
    close_runtime_environment(environment)


def test_a_punctuation_change_reuses_the_models_the_store_and_the_worker(
    tmp_path: Path, composed: Any
) -> None:
    environment, loaded, _adopted = composed
    PunctuationStore.from_config(environment.config.transcription).save(ARROW)
    rebuilt = recompose_runtime_environment(
        environment, config_at(tmp_path), EnvironmentOptions()
    )
    assert has_arrow(rebuilt) and not has_arrow(environment)
    assert rebuilt.model is environment.model
    assert len(loaded) == 1
    assert rebuilt.lexicon_store is environment.lexicon_store
    assert rebuilt.lexicon_worker is environment.lexicon_worker
    # A semantic change is a new basis for every cross-stage check.
    assert (
        rebuilt.config.configuration_generation != environment.config.configuration_generation
    )
    close_runtime_environment(rebuilt)


def test_a_changed_lexicon_setting_hands_the_files_to_a_new_store(
    tmp_path: Path, composed: Any
) -> None:
    environment, _loaded, _adopted = composed
    old = environment.lexicon_store
    old.apply_correction(chosen(homophone("write", "right"), basis=old.counting_basis))
    changed = config_at(tmp_path, extra="[lexicon.chooser]\nmax_choices = 5\n")
    rebuilt = recompose_runtime_environment(environment, changed, EnvironmentOptions())
    store = rebuilt.lexicon_store
    assert store is not None and store is not old
    # Flushed and closed before the new owner opened the same files.
    assert old.closed and not old.corrections_status().dirty
    assert len(store.corrections()) == 1
    close_runtime_environment(rebuilt)


def test_a_handoff_that_cannot_save_learning_refuses_to_continue(
    tmp_path: Path, composed: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment, _loaded, _adopted = composed
    old = environment.lexicon_store
    with monkeypatch.context() as patch:
        patch.setattr(old, "flush", lambda _timeout: False)
        changed = config_at(tmp_path, extra="[lexicon.chooser]\nmax_choices = 5\n")
        with pytest.raises(RuntimeError, match="could not be saved"):
            recompose_runtime_environment(environment, changed, EnvironmentOptions())
    # The old owner keeps the files it could not flush.
    assert not old.closed
    close_runtime_environment(environment)


def test_a_changed_audio_configuration_reloads_the_models(
    tmp_path: Path, composed: Any
) -> None:
    environment, loaded, _adopted = composed
    changed = config_at(tmp_path, extra="[audio]\nblock_ms = 30\n")
    rebuilt = recompose_runtime_environment(environment, changed, EnvironmentOptions())
    assert rebuilt.model is not environment.model
    assert len(loaded) == 2
    close_runtime_environment(rebuilt)


# --- M138: the personal settings snapshot an apply loads -----------------------------


def _snapshot(config: Any, tmp_path: Path, state: str, **fields: Any) -> SettingsLoad:
    return SettingsLoad(
        config, tmp_path / "config.toml", b"", {}, tmp_path / "settings.toml", state, **fields
    )


def _evidence(harness: Harness) -> list[str]:
    return [
        record.line()
        for message in harness.seen
        if isinstance(message, StartupEvidenceMsg)
        for record in message.records
    ]


def test_a_newly_invalid_settings_file_is_rejected_before_anything_stops(
    harness: Harness, tmp_path: Path
) -> None:
    harness.running()
    session = harness.builder.sessions[-1]
    broken = _snapshot(
        harness.new_config, tmp_path, "rejected",
        overlay_bytes=b"[whisper]\nbeam_size = 0\n",
        error=ValueError("whisper.beam_size must be positive"),
    )
    harness.load_config = lambda _options: broken

    result = harness.apply()

    assert result.outcome == "rejected"
    assert "settings.toml is invalid" in (result.error_text or "")
    assert "whisper.beam_size must be positive" in (result.error_text or "")
    assert harness.phases() == ["validating"]
    assert session.started and not session.stopped
    assert harness.workers.environment is harness.environment
    # Nothing from the refused load reaches the startup details.
    assert _evidence(harness) == []


def test_running_on_the_same_ignored_file_still_applies_other_changes(
    harness: Harness, tmp_path: Path
) -> None:
    error = ValueError("whisper.beam_size must be positive")
    active = _snapshot(
        harness.environment.config, tmp_path, "rejected",
        overlay_bytes=b"[whisper]\nbeam_size = 0\n", error=error,
    )
    harness.environment = replace(harness.environment, settings=active)
    harness.ready()
    assert harness.workers.settings is active
    again = _snapshot(
        harness.new_config, tmp_path, "rejected",
        overlay_bytes=b"[whisper]\nbeam_size = 0\n", error=ValueError(str(error)),
    )
    harness.load_config = lambda _options: again

    result = harness.apply()

    assert result.outcome == "applied"
    assert harness.workers.settings is again
    assert _evidence(harness)[0].startswith("settings_load state=rejected write=blocked ")


def test_an_applied_snapshot_becomes_the_active_settings(
    harness: Harness, tmp_path: Path
) -> None:
    harness.ready()
    applied = _snapshot(harness.new_config, tmp_path, "applied", overlay_bytes=b"")
    harness.load_config = lambda _options: applied
    presenter = Presenter()

    result = harness.apply()
    for message in harness.seen:
        presenter.apply(message)

    assert result.outcome == "applied"
    assert harness.workers.settings is applied
    details = presenter.state.startup_details
    assert details.text().splitlines()[1].startswith("settings_load state=applied write=allowed")
    assert "Attempted change" not in details.text()
