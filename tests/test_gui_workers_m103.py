# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from voice_muffin.commands.loader import PackDiagnostic
from voice_muffin.context.model import ContextSnapshot
from voice_muffin.core.config import (
    HotkeyBinding,
    HotkeysConfig,
    load_config,
    load_settings,
    parse_hotkey_binding,
)
from voice_muffin.core.user_data import user_data_dir, user_settings_path
from voice_muffin.gui.model_config import (
    PreparedSettingsChange,
    prepare_quality_model_change,
)
from voice_muffin.gui.presenter import (
    BootstrapFailedMsg,
    BootstrapStageMsg,
    CudaAvailabilityMsg,
    GuiMessage,
    HotkeyDiagnosticsMsg,
    QualityModelReloadedMsg,
    RuntimeEventMsg,
    SessionReadyMsg,
    SessionStoppedMsg,
)
from voice_muffin.gui.workers import GuiWorkers, SessionEventForwarder, shortcut_label
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.platform.hotkeys import HotkeyDiagnostics
from voice_muffin.recognition.cuda_runtime import CudaAvailability
from voice_muffin.runtime.bootstrap import (
    BootstrapProgress,
    ConfigBootstrapError,
    EnvironmentOptions,
    RuntimeEnvironment,
    SessionBundle,
    SessionOptions,
)
from voice_muffin.runtime.events import MicStateChanged, RuntimeEvent, UtteranceOutcome
from voice_muffin.runtime.explanation import ExplanationCollectorDiagnostics
from voice_muffin.runtime.session import CommandSession, SessionStopResult


def test_forwarder_drains_events_published_before_stop_and_then_exits() -> None:
    source: queue.Queue[RuntimeEvent] = queue.Queue()
    destination: queue.Queue[GuiMessage] = queue.Queue()
    expected = tuple(
        MicStateChanged("awake", "asleep", f"utterance-{index}", origin="command")
        for index in range(3)
    )
    for event in expected:
        source.put(event)
    forwarder = SessionEventForwarder(source, destination.put, poll_seconds=0.01)

    forwarder.start()
    assert forwarder.stop(timeout=1.0)

    delivered = tuple(
        cast(RuntimeEventMsg, destination.get_nowait()).event for _ in expected
    )
    assert delivered == expected
    assert destination.empty()
    assert not forwarder.is_alive


def test_forwarder_suppression_prevents_delivery_after_teardown() -> None:
    source: queue.Queue[RuntimeEvent] = queue.Queue()
    destination: queue.Queue[GuiMessage] = queue.Queue()
    forwarder = SessionEventForwarder(source, destination.put, poll_seconds=0.01)
    forwarder.start()
    forwarder.suppress()
    source.put(MicStateChanged("awake", "asleep", "", origin="api"))

    assert forwarder.stop(timeout=1.0)
    assert destination.empty()


@pytest.mark.parametrize("save_event_log", [True, False])
def test_workers_bootstrap_start_stop_restart_reuses_environment(save_event_log: bool) -> None:
    messages: queue.Queue[GuiMessage] = queue.Queue()
    observed_events: list[RuntimeEvent] = []
    logged_events: list[RuntimeEvent] = []
    event_observed = threading.Event()

    def observe_event(event: RuntimeEvent) -> None:
        observed_events.append(event)
        event_observed.set()

    environment = _environment()
    config = environment.config
    environment = replace(
        environment, config=replace(config, debug=replace(config.debug, save_event_log=save_event_log)),
    )
    builder = _FakeBuilder()
    listener_factory = _FakeHotkeyFactory()
    workers = GuiWorkers(
        messages,
        EnvironmentOptions(),
        SessionOptions(live=False),
        environment_loader=lambda options, progress: _load_environment(
            environment,
            options,
            progress,
        ),
        session_builder=builder,
        hotkey_factory=listener_factory,
        runtime_event_observer=observe_event,
        runtime_event_log=logged_events.append,
    )

    assert workers.bootstrap()
    cold_ready, cold_messages = _wait_for(messages, SessionReadyMsg)

    assert cold_ready.bundle_display.mixed_text_mode == "live"
    assert cold_ready.bundle_display.recognition_sources == ("general",)
    assert any(isinstance(message, BootstrapStageMsg) for message in cold_messages)
    assert any(isinstance(message, HotkeyDiagnosticsMsg) for message in cold_messages)
    assert workers.environment is environment
    assert len(builder.sessions) == 1
    assert builder.public_event_policies[0].allow_sensitive_transcript_text
    assert builder.explanation_retention_floors == [40]
    first = builder.sessions[0]
    first_events = builder.event_queues[0]

    assert workers.start_session()
    _wait_for(messages, SessionReadyMsg)
    assert first.started

    runtime_event = MicStateChanged("awake", "asleep", "", origin="api")
    first_events.put(runtime_event)
    forwarded, _ = _wait_for(messages, RuntimeEventMsg)
    assert forwarded.event is runtime_event
    assert event_observed.wait(timeout=1.0)
    assert observed_events == [runtime_event]
    assert logged_events == ([runtime_event] if save_event_log else [])

    assert workers.request_mic_change("awake", origin="gui")
    assert first.mic_requests == [("awake", "gui")]

    assert workers.stop_session()
    stopped, _ = _wait_for(messages, SessionStoppedMsg)
    assert "Session stopped" in stopped.result_text
    assert first.stopped
    assert workers.bundle is None

    assert workers.start_session()
    _wait_for(messages, SessionReadyMsg)
    assert len(builder.sessions) == 2
    second = builder.sessions[1]
    assert second is not first
    assert second.started
    assert builder.environments == [environment, environment]
    assert builder.explanation_retention_floors == [40, 40]
    assert all(
        policy.allow_sensitive_transcript_text
        for policy in builder.public_event_policies
    )

    assert workers.shutdown()
    shutdown, _ = _wait_for(messages, SessionStoppedMsg)
    assert shutdown.result_text.startswith("Shutdown complete.")
    assert second.stopped
    assert listener_factory.listener is not None
    assert listener_factory.listener.started
    assert listener_factory.listener.stopped


def test_quality_model_reload_commits_only_after_new_runtime_is_ready(
    tmp_path: Path,
) -> None:
    messages: queue.Queue[GuiMessage] = queue.Queue()
    builder = _FakeBuilder()
    config_path = tmp_path / "custom.toml"
    original = _write_quality_model_config(config_path)
    environment = _environment(config_path)

    def compose(config, options, progress):  # type: ignore[no-untyped-def]
        del options, progress
        assert workers.environment is None
        assert workers.bundle is None
        assert old_session.stopped
        return replace(environment, config=config)

    workers = GuiWorkers(
        messages,
        EnvironmentOptions(config_path=config_path),
        SessionOptions(live=False),
        environment_loader=lambda options, progress: _load_environment(
            environment, options, progress
        ),
        environment_composer=compose,
        session_builder=builder,
        hotkey_factory=_FakeHotkeyFactory(),
    )
    assert workers.bootstrap()
    _wait_for(messages, SessionReadyMsg)
    old_session = builder.sessions[-1]
    prepared = _prepare_vosk_big(config_path)

    assert workers.reload_quality_model(prepared, initial_mic_state="asleep")
    reloaded, _delivered = _wait_for(messages, QualityModelReloadedMsg)

    assert not reloaded.restored
    assert reloaded.bundle_display.quality_model_id == "vosk-big"
    assert reloaded.bundle_display.initial_mic_state == "asleep"
    assert builder.initial_mic_states == ["awake", "asleep"]
    assert old_session.stopped
    assert workers.environment is not None
    assert workers.environment.config.models.quality_model == "vosk-big"
    assert 'quality_model = "vosk-big"' in user_settings_path().read_text(encoding="utf-8")
    assert config_path.read_bytes() == original
    assert workers.settings is prepared.candidate


def test_quality_model_candidate_failure_restores_previous_runtime_and_file(
    tmp_path: Path,
) -> None:
    messages: queue.Queue[GuiMessage] = queue.Queue()
    builder = _FakeBuilder()
    config_path = tmp_path / "default.toml"
    original = _write_quality_model_config(config_path)
    environment = _environment(config_path)

    def compose(config, options, progress):  # type: ignore[no-untyped-def]
        del options, progress
        if config.models.quality_model == "vosk-big":
            raise MemoryError("candidate allocation failed")
        return replace(environment, config=config)

    workers = GuiWorkers(
        messages,
        EnvironmentOptions(config_path=config_path),
        SessionOptions(),
        environment_loader=lambda options, progress: _load_environment(
            environment, options, progress
        ),
        environment_composer=compose,
        session_builder=builder,
        hotkey_factory=_FakeHotkeyFactory(),
    )
    assert workers.bootstrap()
    _wait_for(messages, SessionReadyMsg)

    assert workers.reload_quality_model(
        _prepare_vosk_big(config_path)
    )
    reloaded, _delivered = _wait_for(messages, QualityModelReloadedMsg)

    assert reloaded.restored
    assert reloaded.bundle_display.quality_model_id == "whisper-base"
    assert reloaded.error_text == "MemoryError: candidate allocation failed"
    assert config_path.read_bytes() == original
    assert not user_settings_path().exists()
    assert workers.environment is not None
    assert workers.environment.config.models.quality_model == "whisper-base"


def test_quality_model_commit_failure_stops_candidate_and_rolls_back(
    tmp_path: Path,
    monkeypatch,
) -> None:  # type: ignore[no-untyped-def]
    messages: queue.Queue[GuiMessage] = queue.Queue()
    builder = _FakeBuilder()
    config_path = tmp_path / "default.toml"
    original = _write_quality_model_config(config_path)
    environment = _environment(config_path)

    def compose(config, options, progress):  # type: ignore[no-untyped-def]
        del options, progress
        return replace(environment, config=config)

    def deny_commit(_prepared: PreparedSettingsChange) -> None:
        raise PermissionError("atomic replace denied")

    monkeypatch.setattr(PreparedSettingsChange, "commit", deny_commit)
    workers = GuiWorkers(
        messages,
        EnvironmentOptions(config_path=config_path),
        SessionOptions(),
        environment_loader=lambda options, progress: _load_environment(
            environment, options, progress
        ),
        environment_composer=compose,
        session_builder=builder,
        hotkey_factory=_FakeHotkeyFactory(),
    )
    assert workers.bootstrap()
    _wait_for(messages, SessionReadyMsg)

    assert workers.reload_quality_model(
        _prepare_vosk_big(config_path)
    )
    reloaded, _delivered = _wait_for(messages, QualityModelReloadedMsg)

    assert reloaded.restored
    assert reloaded.error_text == "PermissionError: atomic replace denied"
    assert builder.sessions[-2].stopped
    assert config_path.read_bytes() == original
    assert not user_settings_path().exists()


def test_quality_model_rollback_failure_leaves_runtime_stopped_for_retry(
    tmp_path: Path,
) -> None:
    messages: queue.Queue[GuiMessage] = queue.Queue()
    builder = _FakeBuilder()
    config_path = tmp_path / "default.toml"
    original = _write_quality_model_config(config_path)
    environment = _environment(config_path)

    def fail_compose(config, options, progress):  # type: ignore[no-untyped-def]
        del options, progress
        raise RuntimeError(f"cannot load {config.models.quality_model}")

    workers = GuiWorkers(
        messages,
        EnvironmentOptions(config_path=config_path),
        SessionOptions(),
        environment_loader=lambda options, progress: _load_environment(
            environment, options, progress
        ),
        environment_composer=fail_compose,
        session_builder=builder,
        hotkey_factory=_FakeHotkeyFactory(),
    )
    assert workers.bootstrap()
    _wait_for(messages, SessionReadyMsg)

    assert workers.reload_quality_model(
        _prepare_vosk_big(config_path)
    )
    failure, _delivered = _wait_for(messages, BootstrapFailedMsg)

    assert failure.stage == "model"
    assert "cannot load vosk-big" in failure.error_text
    assert "cannot load whisper-base" in failure.error_text
    assert workers.environment is None
    assert workers.bundle is None
    assert config_path.read_bytes() == original
    assert not user_settings_path().exists()


def test_shutdown_during_quality_model_reload_suppresses_stale_completion(
    tmp_path: Path,
) -> None:
    messages: queue.Queue[GuiMessage] = queue.Queue()
    builder = _FakeBuilder()
    config_path = tmp_path / "default.toml"
    original = _write_quality_model_config(config_path)
    environment = _environment(config_path)
    compose_entered = threading.Event()
    compose_release = threading.Event()

    def delayed_compose(config, options, progress):  # type: ignore[no-untyped-def]
        del options, progress
        compose_entered.set()
        assert compose_release.wait(timeout=2.0)
        return replace(environment, config=config)

    workers = GuiWorkers(
        messages,
        EnvironmentOptions(config_path=config_path),
        SessionOptions(),
        environment_loader=lambda options, progress: _load_environment(
            environment, options, progress
        ),
        environment_composer=delayed_compose,
        session_builder=builder,
        hotkey_factory=_FakeHotkeyFactory(),
    )
    assert workers.bootstrap()
    _wait_for(messages, SessionReadyMsg)
    prepared = _prepare_vosk_big(config_path)

    assert workers.reload_quality_model(prepared)
    assert compose_entered.wait(timeout=2.0)
    assert workers.shutdown()
    shutdown, delivered = _wait_for(messages, SessionStoppedMsg)
    compose_release.set()
    deadline = time.monotonic() + 2.0
    while prepared.staged_path.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    while not messages.empty():
        delivered.append(messages.get_nowait())

    assert shutdown.result_text.startswith("Shutdown complete")
    assert not prepared.staged_path.exists()
    assert not any(isinstance(item, QualityModelReloadedMsg) for item in delivered)
    assert config_path.read_bytes() == original
    assert not user_settings_path().exists()


def test_bootstrap_failure_is_typed_and_keeps_later_stages_unstarted() -> None:
    messages: queue.Queue[GuiMessage] = queue.Queue()
    failure = ValueError("invalid gui config")

    def fail_environment(
        options: EnvironmentOptions,
        progress: object,
    ) -> RuntimeEnvironment:
        del options, progress
        raise ConfigBootstrapError(failure)

    workers = GuiWorkers(
        messages,
        EnvironmentOptions(),
        SessionOptions(),
        environment_loader=fail_environment,
        session_builder=_FakeBuilder(),
        hotkey_factory=_FakeHotkeyFactory(),
    )

    assert workers.bootstrap()
    message, delivered = _wait_for(messages, BootstrapFailedMsg)

    assert message.stage == "config"
    assert message.error_text == "ValueError: invalid gui config"
    assert not any(isinstance(item, SessionReadyMsg) for item in delivered)
    assert workers.environment is None
    assert workers.shutdown()
    _wait_for(messages, SessionStoppedMsg)


def test_hotkey_start_failure_cleans_up_and_session_composition_continues() -> None:
    messages: queue.Queue[GuiMessage] = queue.Queue()
    environment = _environment()
    builder = _FakeBuilder()
    listener = _FailingHotkeyListener(environment.config.hotkeys.mic_toggle)

    workers = GuiWorkers(
        messages,
        EnvironmentOptions(),
        SessionOptions(),
        environment_loader=lambda options, progress: _load_environment(
            environment,
            options,
            progress,
        ),
        session_builder=builder,
        hotkey_factory=lambda binding, callback: listener,
    )

    assert workers.bootstrap()
    _, delivered = _wait_for(messages, SessionReadyMsg)
    hotkey = next(
        message for message in delivered if isinstance(message, HotkeyDiagnosticsMsg)
    )

    assert "status=start_failed" in hotkey.text
    assert "deliberate hotkey failure" in hotkey.text
    # A shortcut that does not work is not offered under SLEEP.
    assert hotkey.shortcut == ""
    assert listener.stopped
    assert len(builder.sessions) == 1
    assert workers.shutdown()
    _wait_for(messages, SessionStoppedMsg)


def test_a_registered_hotkey_offers_its_shortcut_as_a_person_reads_it() -> None:
    messages: queue.Queue[GuiMessage] = queue.Queue()
    environment = _environment()
    workers = GuiWorkers(
        messages,
        EnvironmentOptions(),
        SessionOptions(),
        environment_loader=lambda options, progress: _load_environment(
            environment,
            options,
            progress,
        ),
        session_builder=_FakeBuilder(),
        hotkey_factory=_FakeHotkeyFactory(),
    )

    assert workers.bootstrap()
    _, delivered = _wait_for(messages, SessionReadyMsg)
    hotkey = next(
        message for message in delivered if isinstance(message, HotkeyDiagnosticsMsg)
    )

    binding = environment.config.hotkeys.mic_toggle
    assert binding is not None
    assert "status=registered" in hotkey.text
    assert hotkey.shortcut == shortcut_label(binding)
    assert workers.shutdown()
    _wait_for(messages, SessionStoppedMsg)


@pytest.mark.parametrize(
    ("binding", "label"),
    [("ctrl+alt+m", "Ctrl+Alt+M"), ("win+shift+f12", "Shift+Win+F12"), ("ctrl+5", "Ctrl+5")],
)
def test_shortcut_labels_capitalize_modifiers_and_keys(binding: str, label: str) -> None:
    parsed = parse_hotkey_binding(binding)
    assert parsed is not None
    assert shortcut_label(parsed) == label


def test_pack_failure_retains_exact_diagnostics_for_the_presenter() -> None:
    messages: queue.Queue[GuiMessage] = queue.Queue()
    diagnostic = PackDiagnostic(
        Path("broken.yaml"),
        "broken.command",
        "error",
        "deliberate failure",
    )

    def fail_environment(
        options: EnvironmentOptions,
        progress: object,
    ) -> RuntimeEnvironment:
        del options, progress
        from voice_muffin.runtime.bootstrap import PackBootstrapError

        raise PackBootstrapError(ValueError("pack invalid"), (diagnostic,))

    workers = GuiWorkers(
        messages,
        EnvironmentOptions(),
        SessionOptions(),
        environment_loader=fail_environment,
        session_builder=_FakeBuilder(),
        hotkey_factory=_FakeHotkeyFactory(),
    )

    assert workers.bootstrap()
    message, _ = _wait_for(messages, BootstrapFailedMsg)

    assert message.pack_diagnostics == (
        "error: broken.yaml: broken.command: deliberate failure",
    )
    assert workers.shutdown()
    _wait_for(messages, SessionStoppedMsg)


def test_shutdown_suppresses_a_late_bootstrap_result() -> None:
    messages: queue.Queue[GuiMessage] = queue.Queue()
    entered = threading.Event()
    release = threading.Event()
    builder = _FakeBuilder()

    def delayed_environment(
        options: EnvironmentOptions,
        progress: object,
    ) -> RuntimeEnvironment:
        del options
        if callable(progress):
            progress(BootstrapProgress("config", "started", "delayed"))
        entered.set()
        assert release.wait(timeout=2.0)
        return _environment()

    workers = GuiWorkers(
        messages,
        EnvironmentOptions(),
        SessionOptions(),
        environment_loader=delayed_environment,
        session_builder=builder,
        hotkey_factory=_FakeHotkeyFactory(),
    )

    assert workers.bootstrap()
    assert entered.wait(timeout=1.0)
    assert workers.shutdown()
    _wait_for(messages, SessionStoppedMsg)
    release.set()
    time.sleep(0.1)

    assert messages.empty()
    assert builder.sessions == []
    assert workers.environment is None


def test_workers_reject_external_event_queue_and_diagnostic_sink() -> None:
    messages: queue.Queue[GuiMessage] = queue.Queue()
    runtime_events: queue.Queue[RuntimeEvent] = queue.Queue()

    try:
        GuiWorkers(
            messages,
            EnvironmentOptions(),
            SessionOptions(event_queue=runtime_events),
        )
    except ValueError as exc:
        assert "owns" in str(exc)
    else:
        raise AssertionError("external GUI runtime queue must be rejected")

    try:
        GuiWorkers(
            messages,
            EnvironmentOptions(),
            SessionOptions(diagnostic_event_sink=lambda event: None),
        )
    except ValueError as exc:
        assert "must not attach a sink" in str(exc)
    else:
        raise AssertionError("GUI diagnostic sink must be rejected")


def test_public_queue_policy_exposes_local_text_without_a_diagnostic_sink() -> None:
    loaded = load_config()
    config = replace(
        loaded,
        debug=replace(
            loaded.debug,
            allow_sensitive_transcript_text=True,
        ),
    )
    events: queue.Queue[RuntimeEvent] = queue.Queue()
    session = CommandSession(
        config,
        (),
        DryRunBackend(),
        event_queue=events,
        public_event_policy=config.debug.sensitive_policy,
    )
    utterance_id = "gui-visible-text"
    with session._privacy_lock:
        session._diagnostic_contexts[utterance_id] = ContextSnapshot(
            snapshot_id="gui-context",
            utterance_id=utterance_id,
        )

    session._emit(
        UtteranceOutcome(
            utterance_id=utterance_id,
            text="exact local GUI text",
            status="success",
            snapshot_id="gui-context",
        )
    )

    delivered = events.get_nowait()
    assert isinstance(delivered, UtteranceOutcome)
    assert delivered.text == "exact local GUI text"
    session.stop()


def _prepare_vosk_big(config_path: Path) -> PreparedSettingsChange:
    snapshot = load_settings(config_path, overlay_path=user_settings_path())
    return prepare_quality_model_change(snapshot, "vosk-big", data_root=user_data_dir())


def _write_quality_model_config(path: Path) -> bytes:
    source = b'[models]\nquality_model = "whisper-base"\n'
    path.write_bytes(source)
    return source


def _environment(config_path: Path | None = None) -> RuntimeEnvironment:
    loaded = load_config(config_path) if config_path is not None else load_config()
    return RuntimeEnvironment(
        config=replace(
            loaded,
            debug=replace(
                loaded.debug,
                allow_sensitive_transcript_text=True,
            ),
            hotkeys=HotkeysConfig(),
        ),
        specs=(),
        pack_diagnostics=(
            PackDiagnostic(Path("commands.yaml"), None, "warning", "sample warning"),
        ),
        model=object(),
        grammar_words=("[unk]",),
        selected_bias="off",
    )


def _load_environment(
    environment: RuntimeEnvironment,
    options: EnvironmentOptions,
    progress: object,
) -> RuntimeEnvironment:
    del options
    if callable(progress):
        progress(BootstrapProgress("config", "started", "config/default.toml"))
        progress(BootstrapProgress("config", "completed", "config/default.toml"))
        progress(BootstrapProgress("model", "started", "fake model"))
        progress(BootstrapProgress("model", "completed", "fake model"))
    return environment


@dataclass
class _FakeQualityDiagnostics:
    provider_id: str | None = None
    model_id: str | None = None
    policy_status: str | None = "disabled"
    enabled: bool = False


class _FakeQualityManager:
    def diagnostics(self) -> _FakeQualityDiagnostics:
        return _FakeQualityDiagnostics()


class _FakeRecognitionManager:
    configured_sources = ("general",)


class _FakeSession:
    def __init__(self) -> None:
        self.started = False
        self.stopped = False
        self.mic_state = "awake"
        self.startup_diagnostics: tuple[str, ...] = ()
        self.worker_errors: tuple[str, ...] = ()
        self.mic_requests: list[tuple[str, str]] = []
        self.explanation_collector = _FakeExplanationCollector()

    def start(self) -> None:
        self.started = True

    def stop(self) -> SessionStopResult:
        self.stopped = True
        now = time.monotonic()
        return SessionStopResult(now + 1.0, now)

    def request_mic_change(self, action: str, *, origin: str) -> bool:
        if not self.started or self.stopped:
            return False
        self.mic_requests.append((action, origin))
        return True


class _FakeExplanationCollector:
    def wait_for_finalized(self, utterance_id: str, timeout: float = 1.0) -> None:
        del utterance_id, timeout

    def wait_for_revision(
        self,
        utterance_id: str,
        after_revision: int,
        timeout: float = 1.0,
    ) -> None:
        del utterance_id, after_revision, timeout

    def get(self, utterance_id: str) -> None:
        del utterance_id

    def flush(self, timeout: float = 1.0) -> bool:
        del timeout
        return True

    def diagnostics(self) -> ExplanationCollectorDiagnostics:
        return ExplanationCollectorDiagnostics()


class _FakeBuilder:
    def __init__(self) -> None:
        self.sessions: list[_FakeSession] = []
        self.environments: list[RuntimeEnvironment] = []
        self.event_queues: list[queue.Queue[RuntimeEvent]] = []
        self.public_event_policies = []
        self.explanation_retention_floors: list[int | None] = []
        self.initial_mic_states: list[str] = []

    def __call__(
        self,
        environment: RuntimeEnvironment,
        options: SessionOptions,
        progress: object,
    ) -> SessionBundle:
        assert options.event_queue is not None
        if callable(progress):
            progress(BootstrapProgress("backend", "started", "dry-run"))
            progress(BootstrapProgress("backend", "completed", "dry-run"))
            progress(BootstrapProgress("session", "started"))
            progress(BootstrapProgress("session", "completed"))
        session = _FakeSession()
        session.mic_state = options.initial_mic_state
        self.sessions.append(session)
        self.environments.append(environment)
        self.event_queues.append(options.event_queue)
        self.public_event_policies.append(options.public_event_policy)
        self.explanation_retention_floors.append(
            options.explanation_retention_floor
        )
        self.initial_mic_states.append(options.initial_mic_state)
        return cast(
            SessionBundle,
            SimpleNamespace(
                session=session,
                backend=SimpleNamespace(),
                recognition_manager=_FakeRecognitionManager(),
                quality_manager=_FakeQualityManager(),
                mixed_text_mode="live",
                quality_unavailable_detail=None,
                pack_diagnostics=environment.pack_diagnostics,
                environment=environment,
            ),
        )


class _FakeHotkeyListener:
    def __init__(self, binding: HotkeyBinding, callback: object) -> None:
        self.binding = binding
        self.callback = callback
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def diagnostics(self) -> HotkeyDiagnostics:
        return HotkeyDiagnostics("registered", self.binding)


class _FailingHotkeyListener:
    def __init__(self, binding: HotkeyBinding | None) -> None:
        assert binding is not None
        self.binding = binding
        self.stopped = False

    def start(self) -> None:
        raise RuntimeError("deliberate hotkey failure")

    def stop(self) -> None:
        self.stopped = True

    def diagnostics(self) -> HotkeyDiagnostics:
        raise AssertionError("failed listener diagnostics must not be sampled")


class _FakeHotkeyFactory:
    def __init__(self) -> None:
        self.listener: _FakeHotkeyListener | None = None

    def __call__(
        self,
        binding: HotkeyBinding,
        callback: object,
    ) -> _FakeHotkeyListener:
        self.listener = _FakeHotkeyListener(binding, callback)
        return self.listener


def _wait_for(
    messages: queue.Queue[GuiMessage],
    expected_type: type[
        SessionReadyMsg
        | SessionStoppedMsg
        | RuntimeEventMsg
        | BootstrapFailedMsg
        | QualityModelReloadedMsg
    ],
    *,
    timeout: float = 2.0,
) -> tuple[
    SessionReadyMsg
    | SessionStoppedMsg
    | RuntimeEventMsg
    | BootstrapFailedMsg
    | QualityModelReloadedMsg,
    list[GuiMessage],
]:
    deadline = time.monotonic() + timeout
    delivered: list[GuiMessage] = []
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise AssertionError(f"timed out waiting for {expected_type.__name__}")
        message = messages.get(timeout=remaining)
        delivered.append(message)
        if isinstance(message, expected_type):
            return message, delivered


def test_cuda_probe_runs_once_on_its_own_thread_and_reports_a_message() -> None:
    messages: queue.Queue[GuiMessage] = queue.Queue()
    environment = _environment()
    availability = CudaAvailability(False, "No NVIDIA GPU found.")
    threads: list[str] = []

    def probe() -> CudaAvailability:
        threads.append(threading.current_thread().name)
        return availability

    workers = GuiWorkers(
        messages,
        EnvironmentOptions(),
        SessionOptions(live=False),
        environment_loader=lambda options, progress: _load_environment(
            environment, options, progress
        ),
        session_builder=_FakeBuilder(),
        hotkey_factory=_FakeHotkeyFactory(),
        cuda_probe=probe,
    )

    assert workers.bootstrap()
    ready, delivered = _wait_for(messages, SessionReadyMsg)
    deadline = time.monotonic() + 2.0
    while not any(isinstance(message, CudaAvailabilityMsg) for message in delivered):
        assert time.monotonic() < deadline, "timed out waiting for CudaAvailabilityMsg"
        try:
            delivered.append(messages.get(timeout=0.05))
        except queue.Empty:
            continue

    reports = [m.availability for m in delivered if isinstance(m, CudaAvailabilityMsg)]
    assert reports == [availability]
    # Off the bootstrap thread, so a slow driver query never delays loading.
    assert threads == ["voice-muffin-gui-cuda-probe"]
    assert ready.bundle_display.cuda_in_use is False
    assert workers.shutdown()
