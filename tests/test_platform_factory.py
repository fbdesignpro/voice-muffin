# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from pathlib import Path
from typing import Any

import pytest

from tests.model_fakes import assume_models_present
from voice_muffin.core.config import ActionsConfig, ContextConfig
from voice_muffin.devtools import command_repl, run_commands, show_context
from voice_muffin.platform.dryrun import DryRunBackend
from voice_muffin.platform.factory import create_platform_backend
from voice_muffin.runtime import bootstrap


def test_platform_factory_forwards_frozen_windows_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = ContextConfig(value_preview_max_chars=17)
    actions = ActionsConfig(
        target_context_chars=19,
        semantic_text_strategy="keyboard_only",
        semantic_keyboard_max_steps=23,
    )
    observed: list[tuple[ContextConfig, ActionsConfig]] = []
    sentinel = DryRunBackend()

    def fake_windows_backend(
        *,
        context_config: ContextConfig,
        actions_config: ActionsConfig,
        key_down_observer=None,
        hook_source_factory=None,
        effect_authority=None,
    ) -> DryRunBackend:
        observed.append((context_config, actions_config))
        return sentinel

    monkeypatch.setattr(
        "voice_muffin.platform.windows.executor.WindowsBackend",
        fake_windows_backend,
    )

    backend = create_platform_backend(
        live=True,
        context_config=context,
        actions_config=actions,
    )

    assert backend is sentinel
    assert observed == [(context, actions)]


def test_platform_factory_retains_dryrun_action_and_context_configuration() -> None:
    context = ContextConfig(selection_max_chars=17)
    actions = ActionsConfig(
        target_context_chars=19,
        semantic_text_strategy="uia_only",
        semantic_keyboard_max_steps=23,
    )

    backend = create_platform_backend(
        live=False,
        context_config=context,
        actions_config=actions,
    )

    assert isinstance(backend, DryRunBackend)
    assert backend.context_config is context
    assert backend.actions_config is actions


def test_command_repl_constructs_one_retained_backend_and_samples_info_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, packs = _fixture_files(tmp_path)
    backend = _CountingDryRun()
    calls: list[object] = []

    def factory(**kwargs: object) -> DryRunBackend:
        calls.append(kwargs)
        return backend

    monkeypatch.setattr(command_repl, "create_platform_backend", factory)

    command_repl.main(
        packs_dir=packs,
        utterance="hello",
        live=False,
        config_path=config_path,
        app=None,
        window_title=None,
    )

    assert len(calls) == 1
    assert backend.info_calls == 1
    assert len(backend.plans) == 1


def test_show_context_constructs_one_retained_backend_and_samples_info_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text("", encoding="utf-8")
    backend = _CountingDryRun()
    calls: list[object] = []

    def factory(**kwargs: object) -> DryRunBackend:
        calls.append(kwargs)
        return backend

    monkeypatch.setattr(show_context, "create_platform_backend", factory)

    show_context.main(
        config_path=config_path,
        json_output=True,
        raw=False,
        watch=False,
        interval=1.0,
    )

    assert len(calls) == 1
    assert backend.info_calls == 1


def test_run_commands_constructs_one_backend_for_the_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, packs = _fixture_files(tmp_path)
    config_path.write_text(
        """
[context]
capture_timeout_ms = 350
full_document_max_chars = 12345
uia_call_timeout_ms = 41

[actions]
semantic_timeout_ms = 777
target_context_chars = 21
semantic_text_strategy = "keyboard_only"
semantic_keyboard_max_steps = 37

[recognition]
stream_finalize_timeout_ms = 321
bias_vocabulary = "command"

[recognition.quality]
enabled = false
""",
        encoding="utf-8",
    )
    backend = _CountingDryRun()
    calls: list[object] = []
    sessions: list[_FakeSession] = []

    def factory(**kwargs: object) -> DryRunBackend:
        calls.append(kwargs)
        return backend

    def session_factory(*args: Any, **kwargs: Any) -> _FakeSession:
        session = _FakeSession(*args, **kwargs)
        sessions.append(session)
        return session

    monkeypatch.setattr(bootstrap, "create_platform_backend", factory)
    assume_models_present(monkeypatch)
    monkeypatch.setattr(bootstrap, "CommandSession", session_factory)

    run_commands.main(
        config_path=config_path,
        packs_dir=packs,
        grammar=False,
        live=False,
        transcribe_only=False,
    )

    assert len(calls) == 1
    assert len(sessions) == 1
    call = calls[0]
    session = sessions[0]
    assert call["live"] is False
    assert call["context_config"] is session.config.context
    assert call["actions_config"] is session.config.actions
    assert session.config.context.capture_timeout_ms == 350
    assert session.config.context.full_document_max_chars == 12345
    assert session.config.context.uia_call_timeout_ms == 41
    assert session.config.actions.semantic_timeout_ms == 777
    assert session.config.actions.target_context_chars == 21
    assert session.config.actions.semantic_text_strategy == "keyboard_only"
    assert session.config.actions.semantic_keyboard_max_steps == 37
    assert session.config.recognition.stream_finalize_timeout_ms == 321
    assert session.recognition_manager.configured_sources == (
        "general",
        "command_bias",
        "show_number",
        "grid_label",
        "correction_number",
    )
    assert callable(session.diagnostic_event_sink)
    assert session.backend is backend
    assert session.started
    assert session.stopped


class _CountingDryRun(DryRunBackend):
    def __init__(self) -> None:
        super().__init__()
        self.info_calls = 0

    def info(self) -> object:
        self.info_calls += 1
        return super().info()


class _InterruptingQueue:
    def get(self, timeout: float) -> object:
        del timeout
        raise KeyboardInterrupt


class _FakeSession:
    def __init__(self, config: object, specs: object, backend: object, *args: Any, **kwargs: Any):
        del specs, args
        self.config = config
        self.backend = backend
        self.recognition_manager = kwargs["recognition_manager"]
        self.diagnostic_event_sink = kwargs["diagnostic_event_sink"]
        self.events = _InterruptingQueue()
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True


def _fixture_files(tmp_path: Path) -> tuple[Path, Path]:
    config = tmp_path / "config.toml"
    config.write_text("", encoding="utf-8")
    packs = tmp_path / "packs"
    packs.mkdir()
    (packs / "commands.yaml").write_text(
        """
schema_version: 1
category:
  id: test_1
  label: Test 1
commands:
  hello:
    spoken: ["hello"]
    auto_release: false
    do: [{ text: hello }]
""",
        encoding="utf-8",
    )
    return config, packs
