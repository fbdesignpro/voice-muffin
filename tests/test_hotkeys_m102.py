# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import queue
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from voice_muffin.core.config import (
    AppConfig,
    AudioConfig,
    DebugConfig,
    EndpointingConfig,
    HotkeyBinding,
    HotkeyBindingError,
    HotkeysConfig,
    load_config,
    parse_hotkey_binding,
)
from voice_muffin.devtools import run_commands
from voice_muffin.platform.hotkeys import (
    HotkeyDiagnostics,
    UnavailableHotkeyListener,
    create_hotkey_listener,
)
from voice_muffin.platform.windows.hotkey import (
    MOD_ALT,
    MOD_CONTROL,
    MOD_NOREPEAT,
    WM_HOTKEY,
    WindowsHotkeyListener,
)
from voice_muffin.runtime.events import MicStateChanged
from voice_muffin.runtime.explanation import (
    ExplanationCollector,
    project_runtime_event,
)


@pytest.mark.parametrize(
    ("text", "modifiers", "key", "rendered"),
    [
        ("ctrl+alt+m", frozenset({"ctrl", "alt"}), "m", "ctrl+alt+m"),
        (" Shift + F24 ", frozenset({"shift"}), "f24", "shift+f24"),
        ("WIN+7", frozenset({"win"}), "7", "win+7"),
    ],
)
def test_hotkey_binding_parser_normalizes_supported_bindings(
    text: str,
    modifiers: frozenset[str],
    key: str,
    rendered: str,
) -> None:
    binding = parse_hotkey_binding(text)

    assert binding is not None
    assert binding.modifiers == modifiers
    assert binding.key == key
    assert str(binding) == rendered


@pytest.mark.parametrize(
    ("text", "offending"),
    [
        ("ctrl+meta+m", "meta"),
        ("ctrl+ctrl+m", "ctrl"),
        ("ctrl+m+n", "n"),
        ("ctrl+f25", "f25"),
        ("ctrl+f01", "f01"),
        ("m", "m"),
    ],
)
def test_hotkey_binding_parser_reports_the_offending_token(
    text: str,
    offending: str,
) -> None:
    with pytest.raises(HotkeyBindingError) as caught:
        parse_hotkey_binding(text)

    assert caught.value.token == offending
    assert offending in str(caught.value)


def test_hotkey_binding_parser_requires_a_key_and_rejects_duplicate_modifiers() -> None:
    with pytest.raises(HotkeyBindingError, match="one key token is required"):
        parse_hotkey_binding("ctrl+alt")

    with pytest.raises(HotkeyBindingError, match="duplicate modifier"):
        parse_hotkey_binding("ctrl+CTRL+m")


def test_empty_or_none_hotkey_binding_disables_cleanly(tmp_path: Path) -> None:
    assert parse_hotkey_binding(None) is None
    assert parse_hotkey_binding("  ") is None

    config_path = tmp_path / "disabled.toml"
    config_path.write_text('[hotkeys]\nmic_toggle = ""\n', encoding="utf-8")

    assert load_config(config_path).hotkeys == HotkeysConfig(mic_toggle=None)


def test_default_config_exposes_the_reviewed_mic_toggle_binding() -> None:
    config = AppConfig(
        audio=AudioConfig(),
        endpointing=EndpointingConfig(),
        debug=DebugConfig(),
    )

    assert config.hotkeys.mic_toggle == HotkeyBinding(
        frozenset({"ctrl", "alt"}),
        "m",
    )


class _FakeHotkeyApi:
    def __init__(self, *, register_result: bool = True) -> None:
        self.register_result = register_result
        self.register_calls: list[tuple[int, int, int]] = []
        self.unregister_calls: list[int] = []
        self.posted_thread_ids: list[int] = []
        self.messages: queue.Queue[tuple[int, int] | None] = queue.Queue()
        self.message_loop_exited = threading.Event()

    def current_thread_id(self) -> int:
        return 2718

    def initialize_message_queue(self) -> None:
        return

    def register_hotkey(
        self,
        identifier: int,
        modifiers: int,
        virtual_key: int,
    ) -> bool:
        self.register_calls.append((identifier, modifiers, virtual_key))
        return self.register_result

    def get_message(self) -> tuple[int, int] | None:
        result = self.messages.get(timeout=2)
        if result is None:
            self.message_loop_exited.set()
        return result

    def unregister_hotkey(self, identifier: int) -> bool:
        self.unregister_calls.append(identifier)
        return True

    def post_quit(self, thread_id: int) -> bool:
        self.posted_thread_ids.append(thread_id)
        self.messages.put(None)
        return True

    def last_error(self) -> int:
        return 1409


def test_windows_listener_registers_norepeat_fires_and_stops_with_fake_api() -> None:
    binding = _binding()
    native = _FakeHotkeyApi()
    fired = threading.Event()
    listener = WindowsHotkeyListener(binding, fired.set, native=native)

    listener.start()
    identifier, modifiers, virtual_key = native.register_calls[0]
    native.messages.put((WM_HOTKEY, identifier))

    assert fired.wait(timeout=1)
    assert listener.diagnostics() == HotkeyDiagnostics(
        "registered",
        binding,
    )
    assert modifiers == MOD_NOREPEAT | MOD_CONTROL | MOD_ALT
    assert virtual_key == ord("M")

    listener.stop()
    listener.stop()

    assert native.message_loop_exited.wait(timeout=1)
    assert native.posted_thread_ids == [2718]
    assert native.unregister_calls == [identifier]
    assert listener.diagnostics() == HotkeyDiagnostics("stopped", binding)


def test_windows_listener_registration_failure_is_diagnostic_and_nonraising() -> None:
    binding = _binding()
    native = _FakeHotkeyApi(register_result=False)
    listener = WindowsHotkeyListener(binding, lambda: None, native=native)

    listener.start()

    diagnostics = listener.diagnostics()
    assert diagnostics.status == "registration_failed"
    assert diagnostics.binding == binding
    assert diagnostics.detail == "RegisterHotKey failed with Win32 error 1409"
    listener.stop()
    assert native.unregister_calls == []


def test_windows_listener_thread_start_failure_remains_stoppable() -> None:
    class StartFailThread:
        def start(self) -> None:
            raise RuntimeError("thread start failed")

        def join(self, timeout: float | None = None) -> None:
            del timeout
            raise AssertionError("an unstarted thread must not be joined")

        def is_alive(self) -> bool:
            return False

    binding = _binding()
    listener = WindowsHotkeyListener(
        binding,
        lambda: None,
        native=_FakeHotkeyApi(),
        thread_factory=lambda **kwargs: StartFailThread(),  # type: ignore[arg-type]
    )

    listener.start()
    listener.stop()

    diagnostics = listener.diagnostics()
    assert diagnostics.status == "start_failed"
    assert diagnostics.detail == "RuntimeError: thread start failed"


def test_non_windows_factory_returns_reasoned_unavailable_stub() -> None:
    binding = _binding()

    listener = create_hotkey_listener(
        binding,
        lambda: None,
        platform_name="linux",
    )

    assert isinstance(listener, UnavailableHotkeyListener)
    listener.start()
    assert listener.diagnostics() == HotkeyDiagnostics(
        "unavailable",
        binding,
        "global hotkeys are unavailable on platform linux",
    )
    listener.stop()


def test_external_mic_event_is_counted_not_projected_into_a_phantom_bucket() -> None:
    collector = ExplanationCollector()
    collector.start()

    accepted = collector.submit(
        MicStateChanged("awake", "asleep", "", origin="api")
    )

    assert not accepted
    assert collector.last() == ()
    diagnostics = collector.diagnostics()
    assert diagnostics.empty_utterance_id_drops == 1
    assert diagnostics.events_submitted == 0
    assert diagnostics.projection_errors == 0
    assert collector.shutdown()


def test_voice_mic_projection_includes_origin() -> None:
    entries = project_runtime_event(
        MicStateChanged("awake", "asleep", "utterance", origin="command")
    )

    assert len(entries) == 1
    assert entries[0].field("origin") == "command"


class _InterruptingQueue:
    def get(self, timeout: float) -> object:
        del timeout
        raise KeyboardInterrupt


class _FakeSession:
    def __init__(self, calls: list[object]) -> None:
        self.calls = calls
        self.events = _InterruptingQueue()
        self.startup_diagnostics: tuple[str, ...] = ()
        self.explanation_collector = ExplanationCollector()

    def start(self) -> None:
        self.calls.append("session.start")

    def request_mic_change(self, action: str, *, origin: str) -> bool:
        self.calls.append(("mic", action, origin))
        return True

    def stop(self) -> None:
        self.calls.append("session.stop")


class _FakeListener:
    def __init__(
        self,
        binding: HotkeyBinding,
        callback: Any,
        calls: list[object],
    ) -> None:
        self.binding = binding
        self.callback = callback
        self.calls = calls

    def start(self) -> None:
        self.calls.append("hotkey.start")
        self.callback()

    def stop(self) -> None:
        self.calls.append("hotkey.stop")

    def diagnostics(self) -> HotkeyDiagnostics:
        return HotkeyDiagnostics("registered", self.binding)


def test_run_commands_wires_and_stops_the_enabled_hotkey(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[object] = []
    config = AppConfig(
        audio=AudioConfig(),
        endpointing=EndpointingConfig(),
        debug=DebugConfig(),
    )
    session = _FakeSession(calls)
    environment = SimpleNamespace(config=config, selected_bias="command")
    quality_diagnostics = SimpleNamespace(
        provider_id=None,
        policy_status="disabled",
        transport=None,
        eager_permitted=False,
    )
    bundle = SimpleNamespace(
        session=session,
        recognition_manager=SimpleNamespace(configured_sources=("general",)),
        quality_manager=SimpleNamespace(
            diagnostics=lambda: quality_diagnostics,
        ),
        mixed_text_mode="disabled",
    )

    monkeypatch.setattr(
        run_commands,
        "load_runtime_environment",
        lambda *args: environment,
    )
    monkeypatch.setattr(run_commands, "build_session", lambda *args: bundle)

    def listener_factory(
        binding: HotkeyBinding,
        callback: Any,
    ) -> _FakeListener:
        return _FakeListener(binding, callback, calls)

    monkeypatch.setattr(
        run_commands,
        "create_hotkey_listener",
        listener_factory,
    )

    run_commands.main(hotkey=True)

    assert calls == [
        "session.start",
        "hotkey.start",
        ("mic", "toggle", "hotkey"),
        "hotkey.stop",
        "session.stop",
    ]
    assert "hotkey status=registered binding=ctrl+alt+m detail=-" in capsys.readouterr().out


def _binding() -> HotkeyBinding:
    binding = parse_hotkey_binding("ctrl+alt+m")
    assert binding is not None
    return binding
