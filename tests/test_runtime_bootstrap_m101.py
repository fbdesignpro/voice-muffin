# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import typer

from tests.model_fakes import assume_models_present, serve_config
from voice_muffin.commands.loader import PackDiagnostic
from voice_muffin.core.config import AppConfig, load_config
from voice_muffin.core.events import SpeechEnd, SpeechFrame, SpeechStart
from voice_muffin.devtools import run_commands
from voice_muffin.recognition.model import BiasVocabularyMode
from voice_muffin.runtime import bootstrap
from voice_muffin.runtime.bootstrap import (
    BOOTSTRAP_STAGES,
    BootstrapProgress,
    ConfigBootstrapError,
    EnvironmentOptions,
    ModelBootstrapError,
    ModelLoadBootstrapError,
    PackBootstrapError,
    RuntimeEnvironment,
    SessionOptions,
    build_session,
    load_runtime_environment,
)
from voice_muffin.runtime.events import RuntimeEvent
from voice_muffin.runtime.session import SessionState


def test_successful_composition_reports_every_stage_in_contract_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _with_vosk_quality(load_config())
    model = object()
    _install_environment_load(monkeypatch, config, model)
    reports: list[BootstrapProgress] = []
    event_queue: queue.Queue[RuntimeEvent] = queue.Queue()

    environment = load_runtime_environment(EnvironmentOptions(), reports.append)
    bundle = build_session(
        environment,
        SessionOptions(transcribe_only=True, event_queue=event_queue),
        reports.append,
    )

    assert tuple(report.stage for report in reports[::2]) == BOOTSTRAP_STAGES
    assert all(report.status == "started" for report in reports[::2])
    assert tuple(report.status for report in reports[1::2]) == (
        "completed",
        "completed",
        "completed",
        "completed",
        "completed",
        "completed",
        "skipped",
        "completed",
    )
    assert tuple(report.stage for report in reports[1::2]) == BOOTSTRAP_STAGES
    assert bundle.environment is environment
    assert bundle.session.events is event_queue
    assert bundle.mixed_text_mode == "unavailable"
    assert bundle.pack_diagnostics == environment.pack_diagnostics


def test_show_generation_ignores_synthetic_utterance_commit() -> None:
    environment = _runtime_environment(load_config())
    bundle = build_session(
        environment,
        SessionOptions(transcribe_only=True),
    )
    session = bundle.session
    generation = session._generation
    controller = bundle.show_controller

    generation.increment("utterance_transaction")
    capture = bundle.show_target_enumerator.enumerate(1, float("inf"))

    assert generation.generation() == 1
    assert capture.environment_generation == 0
    assert controller._generation_sampler is not None
    assert controller._generation_sampler() == 0


def test_separate_quality_model_loads_once_and_is_reused_across_sessions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _with_vosk_quality(
        load_config(),
        model_path="models/test-separate-quality",
    )
    loaded_paths: list[Path] = []
    loaded_models: list[object] = []
    serve_config(monkeypatch, config)
    assume_models_present(monkeypatch)

    def load_model(selected_config: AppConfig, *, model_path: Path) -> object:
        del selected_config
        model = object()
        loaded_paths.append(model_path)
        loaded_models.append(model)
        return model

    monkeypatch.setattr(bootstrap, "load_vosk_model", load_model)

    environment = load_runtime_environment(EnvironmentOptions())
    first = build_session(environment, SessionOptions(transcribe_only=True))
    second = build_session(environment, SessionOptions(transcribe_only=True))

    assert loaded_paths == [
        Path(config.models.vosk_small_path).absolute(),
        Path(config.models.vosk_big_path).absolute(),
    ]
    assert environment.model is loaded_models[0]
    assert environment.quality_model is loaded_models[1]
    assert first.quality_manager is not second.quality_manager
    assert first.quality_manager.diagnostics().provider_id == "vosk"
    assert second.quality_manager.diagnostics().provider_id == "vosk"
    assert len(loaded_models) == 2


def test_config_failure_is_typed_and_stops_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failure = ValueError("invalid config")
    serve_config(monkeypatch, failure)
    reports: list[BootstrapProgress] = []

    with pytest.raises(ConfigBootstrapError) as exc_info:
        load_runtime_environment(EnvironmentOptions(), reports.append)

    assert exc_info.value.stage == "config"
    assert exc_info.value.underlying_exception is failure
    assert [(report.stage, report.status) for report in reports] == [
        ("config", "started"),
        ("config", "failed"),
    ]


def test_pack_diagnostics_failure_is_typed_and_retained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_config()
    diagnostic = PackDiagnostic(
        Path("broken.yaml"),
        "broken.command",
        "error",
        "deliberate pack failure",
    )
    assert config.command_catalog is not None
    # The configuration carries its compiled commands; a failing one is injected there.
    broken = replace(
        config,
        command_catalog=replace(config.command_catalog, diagnostics=(diagnostic,)),
    )
    serve_config(monkeypatch, broken)
    reports: list[BootstrapProgress] = []

    with pytest.raises(PackBootstrapError) as exc_info:
        load_runtime_environment(EnvironmentOptions(), reports.append)

    assert exc_info.value.stage == "packs"
    assert exc_info.value.diagnostics == (diagnostic,)
    assert [(report.stage, report.status) for report in reports] == [
        ("config", "started"),
        ("config", "completed"),
        ("packs", "started"),
        ("packs", "failed"),
    ]


def test_model_failure_is_typed_and_stops_before_session_stages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_config()
    failure = FileNotFoundError("model absent")
    _install_environment_load(monkeypatch, config, failure=failure)
    reports: list[BootstrapProgress] = []

    with pytest.raises(ModelBootstrapError) as exc_info:
        load_runtime_environment(EnvironmentOptions(), reports.append)

    assert exc_info.value.stage == "model"
    assert exc_info.value.underlying_exception is failure
    assert [(report.stage, report.status) for report in reports][-2:] == [
        ("model", "started"),
        ("model", "failed"),
    ]
    later_stages = {"backend", "recognition", "quality", "consumer", "session"}
    assert not (later_stages & {report.stage for report in reports})


def test_quality_factory_failure_degrades_and_session_still_builds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    environment = _runtime_environment(_with_vosk_quality(load_config()))

    def unavailable_provider(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise RuntimeError("quality model absent")

    monkeypatch.setattr(
        bootstrap,
        "create_vosk_quality_provider",
        unavailable_provider,
    )
    reports: list[BootstrapProgress] = []

    bundle = build_session(
        environment,
        SessionOptions(transcribe_only=True),
        reports.append,
    )

    assert bundle.quality_unavailable_detail == "RuntimeError: quality model absent"
    assert [
        (report.status, report.detail)
        for report in reports
        if report.stage == "quality"
    ] == [
        ("started", None),
        ("skipped", "RuntimeError: quality model absent"),
    ]
    assert bundle.session is not None
    bundle.session.stop()


def test_rebuilding_from_one_environment_yields_two_startable_sessions() -> None:
    loaded = load_config()
    recognition = replace(
        loaded.recognition,
        bias_vocabulary="off",
        quality=replace(loaded.recognition.quality, enabled=False),
    )
    environment = _runtime_environment(
        replace(loaded, recognition=recognition),
        selected_bias="off",
    )
    sources = [_EmptySpeechSource(), _EmptySpeechSource()]

    first = build_session(
        environment,
        SessionOptions(transcribe_only=True, audio_source=sources[0]),
    )
    second = build_session(
        environment,
        SessionOptions(transcribe_only=True, audio_source=sources[1]),
    )

    assert first.session is not second.session
    assert first.backend is not second.backend
    assert first.recognition_manager is not second.recognition_manager
    assert first.quality_manager is not second.quality_manager

    first.session.start()
    assert first.session.state is SessionState.RUNNING
    first.session.stop()
    assert first.session.state is SessionState.STOPPED
    assert sources[0].started and sources[0].stopped

    second.session.start()
    assert second.session.state is SessionState.RUNNING
    second.session.stop()
    assert second.session.state is SessionState.STOPPED
    assert sources[1].started and sources[1].stopped


def test_session_bundle_uses_the_requested_initial_microphone_state() -> None:
    loaded = load_config()
    environment = _runtime_environment(
        replace(
            loaded,
            recognition=replace(
                loaded.recognition,
                quality=replace(loaded.recognition.quality, enabled=False),
            ),
        )
    )
    source = _EmptySpeechSource()

    bundle = build_session(
        environment,
        SessionOptions(
            transcribe_only=True,
            initial_mic_state="asleep",
            audio_source=source,
        ),
    )

    assert bundle.session.mic_state == "asleep"
    bundle.session.start()
    assert bundle.session.mic_state == "asleep"
    bundle.session.stop()
    assert source.started and source.stopped


def test_session_options_reject_live_recording_conflict() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        SessionOptions(live=True, record_mixed_text=True)


def test_session_options_reject_unknown_initial_microphone_state() -> None:
    with pytest.raises(ValueError, match="initial_mic_state"):
        SessionOptions(initial_mic_state="muted")  # type: ignore[arg-type]


def test_run_commands_retains_model_failure_message_and_exit_code(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    failure = FileNotFoundError("configured model absent")

    def fail_environment(*args: object, **kwargs: object) -> RuntimeEnvironment:
        del args, kwargs
        raise ModelLoadBootstrapError(failure)

    monkeypatch.setattr(
        run_commands,
        "load_runtime_environment",
        fail_environment,
    )

    with pytest.raises(typer.Exit) as exc_info:
        run_commands.main(
            config_path=Path("config.toml"),
            packs_dir=None,
            grammar=False,
            context_grammar=False,
            bias_vocabulary=None,
            live=False,
            transcribe_only=True,
            record_mixed_text=False,
            explain=None,
            explain_only=None,
        )

    assert exc_info.value.exit_code == 1
    assert capsys.readouterr().out == (
        "recognizer startup failed: configured model absent\n"
    )


def _install_environment_load(
    monkeypatch: pytest.MonkeyPatch,
    config: AppConfig,
    model: object | None = None,
    *,
    failure: Exception | None = None,
) -> None:
    serve_config(monkeypatch, config)

    def load_model(config: AppConfig) -> object:
        del config
        if failure is not None:
            raise failure
        assert model is not None
        return model

    assume_models_present(monkeypatch, load_model)


def _with_vosk_quality(
    config: AppConfig,
    *,
    model_path: str = "",
) -> AppConfig:
    selected_path = model_path or config.models.vosk_small_path
    return replace(
        config,
        models=replace(
            config.models,
            quality_model="vosk-big",
            vosk_big_path=selected_path,
        ),
        recognition=replace(
            config.recognition,
            quality=replace(
                config.recognition.quality,
                enabled=True,
            ),
        ),
    )


def _runtime_environment(
    config: AppConfig,
    *,
    selected_bias: BiasVocabularyMode = "command_plus_context",
) -> RuntimeEnvironment:
    return RuntimeEnvironment(
        config=config,
        specs=(),
        pack_diagnostics=(),
        model=object(),
        grammar_words=("[unk]",),
        selected_bias=selected_bias,
    )


class _EmptySpeechSource:
    def __init__(self) -> None:
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def __iter__(self) -> Iterator[SpeechStart | SpeechFrame | SpeechEnd]:
        return iter(())
