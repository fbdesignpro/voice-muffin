# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import gc
import queue
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol, cast

from voice_muffin.audio.capture import AudioCaptureService
from voice_muffin.authoring.service import AuthoringService
from voice_muffin.commands.loader import PackDiagnostic
from voice_muffin.commands.model import MicState
from voice_muffin.core.config import AppConfig, HotkeyBinding, SettingsLoad
from voice_muffin.core.startup_evidence import settings_records
from voice_muffin.core.updates import UpdateOffer, UpdateService
from voice_muffin.platform.hotkeys import (
    HotkeyDiagnostics,
    HotkeyListener,
    create_hotkey_listener,
)
from voice_muffin.recognition.cuda_runtime import CudaAvailability
from voice_muffin.recognition.gpu import Decoder
from voice_muffin.recognition.quality_whisper import create_whisper_quality_provider
from voice_muffin.runtime.bootstrap import (
    BootstrapError,
    BootstrapProgress,
    EnvironmentOptions,
    PackBootstrapError,
    RuntimeEnvironment,
    SessionBundle,
    SessionOptions,
    build_session,
    close_runtime_environment,
    compose_runtime_environment,
    load_environment_settings,
    load_runtime_environment,
    recompose_runtime_environment,
)
from voice_muffin.runtime.events import MicChangeOrigin, RuntimeEvent
from voice_muffin.runtime.session import MicChangeAction, SessionStopResult

from .acceleration import AccelerationTask
from .authoring_host import AuthoringHost, AuthoringResult, AuthoringWorker, adopting_options
from .explanation_watch import ExplanationWatchManager
from .logs import GUI_EXPLANATION_RETENTION_FLOOR
from .microphone import MicrophoneWorker
from .model_config import PreparedSettingsChange, save_acceleration
from .presenter import (
    ApplicationsPublishedMsg,
    AuthoringResultMsg,
    BootstrapFailedMsg,
    BootstrapStageMsg,
    CudaAvailabilityMsg,
    EnvironmentAppliedMsg,
    EnvironmentApplyPhase,
    EnvironmentApplyPhaseMsg,
    ExplanationWatchWarningMsg,
    GuiMessage,
    HotkeyDiagnosticsMsg,
    InputDeviceChangedMsg,
    InternalErrorMsg,
    LexiconPublishedMsg,
    QualityModelReloadedMsg,
    QualityModelReloadPhaseMsg,
    RuntimeEventMsg,
    SessionDisplayInfo,
    SessionReadyMsg,
    SessionStoppedMsg,
    ShutdownResultMsg,
    StartupEvidenceMsg,
    UpdateMsg,
)

_FORWARDER_POLL_SECONDS = 0.05
_FORWARDER_JOIN_SECONDS = 2.0
_PRE_STOP_SETTLE_SECONDS = 0.5
_WATCHER_JOIN_SECONDS = 0.5


@dataclass(frozen=True)
class _ForwarderBarrier:
    reached: threading.Event


class ThreadFactory(Protocol):
    def __call__(
        self,
        *,
        target: Callable[[], None],
        name: str,
        daemon: bool = False,
    ) -> threading.Thread: ...


class SessionEventForwarder:
    """Move one session's consume-once runtime queue into the GUI queue."""

    def __init__(
        self,
        source: queue.Queue[RuntimeEvent],
        destination: Callable[[GuiMessage], None],
        *,
        event_observer: Callable[[RuntimeEvent], None] | None = None,
        thread_factory: ThreadFactory = threading.Thread,
        poll_seconds: float = _FORWARDER_POLL_SECONDS,
    ) -> None:
        if poll_seconds <= 0:
            raise ValueError("poll_seconds must be positive")
        self._source = source
        self._destination = destination
        self._event_observer = event_observer
        self._poll_seconds = poll_seconds
        self._stop_requested = threading.Event()
        self._delivery_lock = threading.Lock()
        self._delivery_enabled = True
        self._thread = thread_factory(
            target=self._run,
            name="voice-muffin-gui-events",
            daemon=True,
        )
        self._started = False

    @property
    def is_alive(self) -> bool:
        return self._started and self._thread.is_alive()

    def start(self) -> None:
        if self._started:
            raise RuntimeError("session event forwarder is one-shot")
        self._started = True
        self._thread.start()

    def stop(self, *, timeout: float = _FORWARDER_JOIN_SECONDS) -> bool:
        if timeout < 0:
            raise ValueError("forwarder stop timeout must be non-negative")
        self._stop_requested.set()
        if self._started and self._thread is not threading.current_thread():
            self._thread.join(timeout=timeout)
        stopped = not self.is_alive
        if not stopped:
            # A timed-out old session may never publish into a later session's view.
            with self._delivery_lock:
                self._delivery_enabled = False
        return stopped

    def barrier(self, *, timeout: float) -> bool:
        """Wait until every runtime event queued before this call is delivered."""

        if timeout < 0:
            raise ValueError("forwarder barrier timeout must be non-negative")
        if not self._started or self._stop_requested.is_set():
            return False
        barrier = _ForwarderBarrier(threading.Event())
        cast(queue.Queue[object], self._source).put_nowait(barrier)
        return barrier.reached.wait(timeout=timeout)

    def suppress(self) -> None:
        with self._delivery_lock:
            self._delivery_enabled = False
        self._stop_requested.set()

    def _run(self) -> None:
        while True:
            try:
                item = cast(queue.Queue[object], self._source).get(
                    timeout=self._poll_seconds
                )
            except queue.Empty:
                if self._stop_requested.is_set():
                    return
                continue
            self._deliver_item(item)
            if not self._stop_requested.is_set():
                continue
            # Session shutdown happens before this flag is set. Drain every
            # already-published event, then terminate without inventing a sentinel.
            while True:
                try:
                    item = cast(queue.Queue[object], self._source).get_nowait()
                except queue.Empty:
                    return
                self._deliver_item(item)

    def _deliver_item(self, item: object) -> None:
        if isinstance(item, _ForwarderBarrier):
            item.reached.set()
            return
        event = cast(RuntimeEvent, item)
        if not self._deliver(RuntimeEventMsg(event)):
            return
        observer = self._event_observer
        if observer is None:
            return
        try:
            observer(event)
        except Exception as exc:  # noqa: BLE001
            # A card projection failure must not interrupt the runtime-event stream.
            self._deliver(
                InternalErrorMsg(
                    "explanation watcher notification failed: "
                    f"{_exception_text(exc)}"
                )
            )

    def _deliver(self, message: GuiMessage) -> bool:
        with self._delivery_lock:
            if not self._delivery_enabled:
                return False
            self._destination(message)
            return True


class GuiWorkers:
    """Own GUI-facing runtime resources and every potentially blocking call."""

    def __init__(
        self,
        messages: queue.Queue[GuiMessage],
        environment_options: EnvironmentOptions,
        session_options: SessionOptions,
        *,
        environment_loader: Callable[
            [EnvironmentOptions, Callable[[BootstrapProgress], None] | None],
            RuntimeEnvironment,
        ] = load_runtime_environment,
        environment_composer: Callable[
            [
                AppConfig,
                EnvironmentOptions,
                Callable[[BootstrapProgress], None] | None,
            ],
            RuntimeEnvironment,
        ] = compose_runtime_environment,
        session_builder: Callable[
            [
                RuntimeEnvironment,
                SessionOptions,
                Callable[[BootstrapProgress], None] | None,
            ],
            SessionBundle,
        ] = build_session,
        environment_recomposer: Callable[
            [
                RuntimeEnvironment,
                AppConfig,
                EnvironmentOptions,
                Callable[[BootstrapProgress], None] | None,
            ],
            RuntimeEnvironment,
        ] = recompose_runtime_environment,
        # A SettingsLoad carries the settings evidence; a bare AppConfig (test
        # stand-ins) applies without it.
        config_loader: Callable[
            [EnvironmentOptions], SettingsLoad | AppConfig
        ] = load_environment_settings,
        hotkey_factory: Callable[
            [HotkeyBinding, Callable[[], None]], HotkeyListener
        ] = create_hotkey_listener,
        thread_factory: ThreadFactory = threading.Thread,
        monotonic: Callable[[], float] = time.monotonic,
        runtime_event_observer: Callable[[RuntimeEvent], None] | None = None,
        runtime_event_log: Callable[[RuntimeEvent], None] | None = None,
        microphone: MicrophoneWorker | None = None,
        cuda_probe: Callable[[], CudaAvailability] | None = None,
    ) -> None:
        if session_options.event_queue is not None:
            raise ValueError("GuiWorkers owns the per-session runtime event queue")
        if session_options.diagnostic_event_sink is not None:
            raise ValueError(
                "the GUI consumes the runtime event queue and must not attach a sink"
            )
        self._messages = messages
        self._authoring_host = AuthoringHost(
            environment_options,
            lambda: self.environment,
            published=self._lexicon_published,
            applications_published=self._applications_published,
        )
        self._authoring_worker = AuthoringWorker(
            self._authoring_host,
            self._post_authoring_result,
            thread_factory=thread_factory,
        )
        self._publication_pending = False
        self._applications_pending = False
        # Every composition takes the files over from the authoring host first.
        self._environment_options = adopting_options(environment_options, self._authoring_host)
        self._session_options = session_options
        self._environment_loader = environment_loader
        self._environment_composer = environment_composer
        self._session_builder = session_builder
        self._environment_recomposer = environment_recomposer
        self._config_loader = config_loader
        self._hotkey_factory = hotkey_factory
        self._thread_factory = thread_factory
        self._monotonic = monotonic
        self._runtime_event_observer = runtime_event_observer
        self._runtime_event_log = runtime_event_log
        self._microphone = microphone
        self._cuda_probe = cuda_probe
        self.acceleration: AccelerationTask | None = None
        self._switching = False
        self._applying = False
        self._last_acceleration_operation = 0
        self._shutdown_deadline = 0.0
        self._capture_transition = threading.RLock()
        self._last_start_error: str | None = None
        self._unclosed_capture: AudioCaptureService | None = None

        self._lock = threading.RLock()
        self._generation = 0
        self._shutdown = False
        self._environment: RuntimeEnvironment | None = None
        # The settings snapshot the installed environment was built from (M138).
        self._settings: SettingsLoad | None = None
        self._bundle: SessionBundle | None = None
        self._bundle_generation: int | None = None
        self._session_generation = 0
        self._log_ordinal = 0
        self._runtime_events: queue.Queue[RuntimeEvent] | None = None
        self._forwarder: SessionEventForwarder | None = None
        self._watch_manager: ExplanationWatchManager | None = None
        self._hotkey_listener: HotkeyListener | None = None
        self._hotkey_initialized = False
        self._recording_shortcut = False
        self._operation_threads: set[threading.Thread] = set()

    @property
    def environment(self) -> RuntimeEnvironment | None:
        with self._lock:
            return self._environment

    @property
    def bundle(self) -> SessionBundle | None:
        with self._lock:
            return self._bundle

    @property
    def settings(self) -> SettingsLoad | None:
        """The settings snapshot of the installed runtime; None before one loads."""

        with self._lock:
            return self._settings

    @property
    def environment_options(self) -> EnvironmentOptions:
        return self._environment_options

    def update_application(self, service: UpdateService, download: UpdateOffer | None) -> None:
        """Post through the application queue. Mic changes must not retire an update."""
        def run() -> None:
            try:
                if download is None:
                    offer = service.check()
                else:
                    offer = service.download(download, lambda percent: self._post(
                        UpdateMsg("downloading", download, progress=percent)))
                if offer is None:
                    self._post(UpdateMsg("current"))
                else:
                    self._post(UpdateMsg("ready" if offer.pending else "available", offer))
            except Exception as exc:  # noqa: BLE001 - SDK and network failures stay on DEBUG.
                self._post(UpdateMsg("failed", download, _exception_text(exc)))

        self._spawn(run, name="voice-muffin-update")

    def bootstrap(self) -> bool:
        token = self._begin_operation()
        if token is None:
            return False
        self._spawn(
            lambda: self._run_bootstrap(token),
            name="voice-muffin-gui-bootstrap",
        )
        probe, self._cuda_probe = self._cuda_probe, None
        if probe is not None:
            # Display-only GPU check, once per process, off the startup path.
            self._spawn(
                lambda: self._post(CudaAvailabilityMsg(probe())),
                name="voice-muffin-gui-cuda-probe",
            )
        return True

    def start_session(self) -> bool:
        token = self._begin_operation()
        if token is None:
            return False
        with self._lock:
            if self._environment is None:
                self._post_locked(
                    InternalErrorMsg("Cannot start because the runtime is not loaded.")
                )
                return False
        self._spawn(
            lambda: self._run_start(token),
            name="voice-muffin-gui-start",
        )
        return True

    def stop_session(self, *, error_text: str | None = None) -> bool:
        token = self._begin_operation()
        if token is None:
            return False
        if self._microphone is not None:
            self._microphone.attach_capture(None)
        self._spawn(
            lambda: self._run_stop(token, error_text=error_text),
            name="voice-muffin-gui-stop",
        )
        return True

    def reload_quality_model(
        self,
        prepared: PreparedSettingsChange,
        *,
        initial_mic_state: MicState = "awake",
    ) -> bool:
        """Replace the retained runtime through one rollback-capable operation."""

        token = self._begin_operation()
        if token is None:
            prepared.discard()
            return False
        if self._microphone is not None:
            self._microphone.attach_capture(None)
        with self._lock:
            if self._environment is None or self._bundle is None:
                prepared.discard()
                self._post_locked(
                    InternalErrorMsg("Cannot reload because the runtime is not ready.")
                )
                return False
        self._spawn(
            lambda: self._run_quality_model_reload(
                token,
                prepared,
                initial_mic_state,
            ),
            name="voice-muffin-gui-model-reload",
        )
        return True

    def submit_authoring(
        self, action: Callable[[AuthoringService], object]
    ) -> int | None:
        """Run one authoring operation off the Tk thread; see `AuthoringResultMsg`."""

        return self._authoring_worker.submit(action)

    def acknowledge_publication(self) -> None:
        """The GUI read a publication notice; the next one may be posted."""

        with self._lock:
            self._publication_pending = False

    def acknowledge_applications_publication(self) -> None:
        """The GUI read an applications notice; the next one may be posted."""

        with self._lock:
            self._applications_pending = False

    def apply_saved_configuration(self, prepared: PreparedSettingsChange | None = None) -> bool:
        """Rebuild the environment from the saved files, or keep the one that works.

        The explicit boundary at which configuration-scoped edits (punctuation
        today, command packs in M133B) reach recognition.
        """

        token = self._begin_operation()
        if token is None:
            return False
        with self._lock:
            if self._environment is None or self._applying:
                return False
            self._applying = True
        self._spawn(
            lambda: self._run_environment_apply(token, prepared),
            name="voice-muffin-gui-apply",
        )
        return True

    def request_mic_change(
        self,
        action: MicChangeAction,
        *,
        origin: MicChangeOrigin,
    ) -> bool:
        with self._lock:
            if self._shutdown or self._bundle is None:
                return False
            session = self._bundle.session
        return session.request_mic_change(action, origin=origin)

    def change_input_device(self, endpoint_id: str, *, running: bool) -> bool:
        token = self._begin_operation()
        if token is None or self._microphone is None:
            return False
        self._microphone.attach_capture(None)
        self._spawn(lambda: self._run_device_change(token, endpoint_id, running),
                    name="voice-muffin-gui-input-switch")
        return True

    def refresh_input_devices(self) -> bool:
        token = self._begin_operation()
        if token is None or self._microphone is None:
            return False
        self._microphone.attach_capture(None)
        self._spawn(lambda: self._run_input_refresh(token),
                    name="voice-muffin-gui-input-refresh")
        return True

    def _drain_input_session(self) -> None:
        """Close capture before reinitializing PortAudio or resolving new indices."""
        with self._lock:
            bundle, forwarder, watcher = self._bundle, self._forwarder, self._watch_manager
        errors = self._cleanup_failed_start(bundle, forwarder, watcher)
        self._close_previous_capture()
        for error in errors:
            self._post(InternalErrorMsg(error))

    def _close_previous_capture(self) -> None:
        # A provider close failure must never orphan a stream and permit a second one.
        capture = self._unclosed_capture
        if capture is not None:
            capture.stop()
            if capture.stream is not None:
                raise RuntimeError("Previous microphone capture could not be closed")
            self._unclosed_capture = None

    def _run_input_refresh(self, token: int) -> None:
        assert self._microphone is not None
        with self._capture_transition:
            try:
                if not self._is_current(token):
                    return
                self._drain_input_session()
                refreshed = self._microphone.refresh()
                self._post_for_token(token, InputDeviceChangedMsg(
                    refreshed.selected_id, note=refreshed.note,
                ))
            except Exception as exc:  # noqa: BLE001 -- inventory failures are recoverable.
                self._post_for_token(token, InputDeviceChangedMsg(
                    self._microphone.view.selected_id, _exception_text(exc),
                ))

    def _run_device_change(self, token: int, endpoint_id: str, running: bool) -> None:
        """Drain, try one device, and restore the old session on failed startup."""
        assert self._microphone is not None
        with self._capture_transition:
            previous = self._microphone.view.selected_id
            committed = False
            with self._lock:
                environment = self._environment
                mic_state = self._bundle.session.mic_state if self._bundle is not None else "awake"
            if environment is None:
                self._post_for_token(token, InputDeviceChangedMsg(
                    previous, "Retry loading with ACTIVE before changing input devices.",
                ))
                return
            try:
                if not self._is_current(token):
                    return
                self._drain_input_session()
                # Restore the post-refresh device: a missing saved ID may have
                # just been re-found under its new endpoint ID.
                previous = self._microphone.refresh().selected_id
                if not self._is_current(token):
                    return
                self._microphone.select(endpoint_id)
                if running:
                    if not self._run_start_locked(token, report_failure=False,
                                                  initial_mic_state=mic_state):
                        raise RuntimeError(self._last_start_error or "Device startup cancelled")
                else:
                    bundle, events = self._build_bundle(token, environment)
                    if bundle is None or events is None:
                        return
                    if not self._install_bundle(token, bundle, events):
                        self._stop_discarded_bundle(bundle)
                        return
                    self._post_for_token(token, SessionReadyMsg(_display_info(bundle)))
                with self._lock:
                    if self._is_current_locked(token):
                        committed = True
                        self._post_locked(InputDeviceChangedMsg(endpoint_id))
            except Exception as exc:  # noqa: BLE001 -- device switch is transactional.
                if not self._is_current(token):
                    return
                error = _exception_text(exc)
                self._microphone.attach_capture(None)
                try:
                    self._drain_input_session()
                    self._microphone.select(previous)
                    restored = not running or self._run_start_locked(
                        token, report_failure=False, initial_mic_state=mic_state,
                    )
                    if not running:
                        bundle, events = self._build_bundle(token, environment)
                        if bundle is not None and events is not None:
                            self._install_bundle(token, bundle, events)
                            self._post_for_token(token, SessionReadyMsg(_display_info(bundle)))
                except Exception as restore_exc:  # noqa: BLE001 -- leave Retry after failed rollback.
                    restored = False
                    self._last_start_error = _exception_text(restore_exc)
                if restored:
                    self._post_for_token(token, InputDeviceChangedMsg(
                        previous, f"Input-device switch failed; restored previous device. {error}",
                    ))
                else:
                    self._post_for_token(token, BootstrapFailedMsg(
                        "session", f"Input-device switch and restoration failed: "
                        f"switch={error}; restore={self._last_start_error}",
                    ))
            finally:
                if not committed and self._microphone.view.selected_id != previous:
                    self._microphone.select(previous)

    def accelerate(self, action: str, target_check: Callable[[Path], None] | None = None) -> None:
        """Start acceleration work after the GUI's initial CPU or fallback session."""
        opts = self._environment_options
        roots = opts.model_roots
        with self._lock:
            env = self._environment
            if (self._shutdown or self._applying or not env or not self._settings
                    or not roots or not roots.user):
                return
            if self.acceleration is None:
                self.acceleration = AccelerationTask(
                    roots.application, roots.user, self._settings,
                    env.model_selection.quality if env.model_selection else None,
                    self._post, lambda enabled, digest: self._save_consent(enabled, digest, target_check),
                    self._pause_acceleration, self._decoder_lost)
                self.acceleration.operation = self._last_acceleration_operation
            task = self.acceleration
        task.start(action, lambda run: self._spawn(run, name="gpu-operation"))

    def _save_consent(self, enabled: bool, digest: str | None,
                      target_check: Callable[[Path], None] | None) -> SettingsLoad:
        with self._capture_transition:
            opts = self._environment_options
            task = self.acceleration
            if not task or self._shutdown or self._settings is not task.settings:
                raise RuntimeError("Acceleration settings superseded")
            settings = save_acceleration(
                task.settings, enabled, digest, data_root=task.profile, path_policy=opts.path_policy,
                target_check=target_check, punctuation_data_dir=opts.punctuation_data_dir,
                command_packs_dir=opts.packs_dir, command_data_dir=opts.command_data_dir)
            with self._lock:
                self._settings = settings
                if self._environment:
                    self._environment = replace(self._environment, settings=settings)
            return settings

    @contextmanager
    def _pause_acceleration(self) -> Iterator[None]:
        """Drain accepted speech, tear down capture, and rebuild with the tested provider."""
        with self._capture_transition:
            task = self.acceleration
            env = self._environment
            if not task or not task.supervisor or self._shutdown or not env:
                raise RuntimeError("Model switch superseded")
            with self._lock:
                self._switching = True
                token = self._generation
                running = self._forwarder is not None
                bundle = self._bundle
            try:
                if running and bundle:
                    task.show("Waiting for current speech to finish")
                    bundle.session.pause_at_boundary(time.monotonic() + 40, task.cancel.is_set)
                mic = bundle.session.mic_state if bundle else "awake"
                if self._microphone:
                    self._microphone.attach_capture(None)
                errors = self._cleanup_failed_start(bundle, self._forwarder, self._watch_manager)
                try:
                    if errors:
                        raise RuntimeError("Could not drain recognition: " + ", ".join(errors))
                    task.modal("Initializing recognition model", "switch")
                    yield
                finally:
                    if not self._shutdown:
                        task.modal("Resuming recognition", "resume")
                        effective = replace(env, decoder=task.supervisor.active, settings=self._settings)
                        self._resume_environment(token, effective, running, mic)
            finally:
                with self._lock:
                    self._switching = False

    def _decoder_lost(self, decoder: Decoder) -> None:
        # An unexpected exit must not stop Vosk, re-admit a ticket, or reopen capture.
        with self._capture_transition:
            task, env = self.acceleration, self._environment
            if not task or not task.supervisor or task.supervisor.active is not decoder or not env:
                return
            with self._lock:
                # Abandon any pending Small download if Base dies in the meantime.
                task.cancel.set()
                self._environment = replace(env, decoder=None)
                if self._bundle:
                    fallback = (create_whisper_quality_provider(env.config, env.quality_model)
                                if env.quality_model is not None else None)
                    self._bundle.quality_manager.retire_failed_decoder(fallback)
            task.supervisor.release(time.monotonic() + 2)
            task.emit("quality_switch", device="cpu", reason="decoder_exit", pid=decoder.peer.proc.pid,
                      model_id="base.en" if env.quality_model else "immediate")
            task.show("Decoder exited. Retry locally.", "idle")

    def shutdown(self, request_id: str = "") -> bool:
        with self._lock:
            if self._shutdown:
                return False
            self._shutdown = True
            self._shutdown_deadline = time.monotonic() + 6.5
            self._generation += 1
        if self.acceleration:
            self.acceleration.interrupt()
        if self._microphone is not None:
            self._microphone.attach_capture(None)
        self._spawn(lambda: self._run_shutdown(request_id), name="voice-muffin-gui-shutdown")
        return True

    def _run_environment_apply(
        self, token: int, prepared: PreparedSettingsChange | None = None,
    ) -> None:
        with self._capture_transition:
            try:
                if prepared is None:
                    self._run_environment_apply_locked(token)
                else:
                    result = self._apply_more_settings(token, prepared)
            finally:
                with self._lock:
                    self._applying = False
                if prepared is None:
                    self._authoring_host.end_handoff()
                else:
                    prepared.discard()
            if prepared is not None:
                self._post(replace(result, more_settings=True))

    def _apply_more_settings(
        self, token: int, prepared: PreparedSettingsChange,
    ) -> EnvironmentAppliedMsg:
        """Swap only the label renderers' session and the changed global shortcut."""

        with self._lock:
            previous, bundle = self._environment, self._bundle
            running = self._forwarder is not None
            mic = bundle.session.mic_state if bundle else "awake"
        if (previous is None or self._settings is not prepared.original
                or not self._is_current(token)):
            return EnvironmentAppliedMsg("rejected", running, mic, "Settings changed. Try again.")
        task = self.acceleration
        if task and not task.done.is_set():
            return EnvironmentAppliedMsg("rejected", running, mic, "Finish acceleration first.")
        old, new = previous.config, prepared.candidate_config
        binding = new.hotkeys.mic_toggle
        changed = old.hotkeys.mic_toggle != binding
        listener: HotkeyListener | None = None
        restart = False
        try:
            # Reserve the new chord before releasing the old one. An occupied
            # chord must leave the saved file and working shortcut untouched.
            if changed and binding is not None:
                listener = self._hotkey_factory(binding, self._request_hotkey_toggle)
                listener.start()
                diagnostics = listener.diagnostics()
                if diagnostics.status != "registered":
                    raise RuntimeError(
                        f"Cannot register {shortcut_label(binding)}. "
                        f"Choose another shortcut. {diagnostics.detail or diagnostics.status}"
                    )
            # Retain loaded models, catalogs and stores. Unapplied edits in
            # other files must not become active through the color picker.
            config = replace(old, grid=new.grid, show=new.show, hotkeys=new.hotkeys)
            candidate = replace(previous, config=config, settings=prepared.candidate)
            if old.grid != new.grid or old.show != new.show:
                restart = True
                if self._microphone:
                    self._microphone.attach_capture(None)
                self._drain_input_session()
                self._resume_environment(token, candidate, running, mic)
            with self._lock:
                if not self._is_current_locked(token):
                    raise RuntimeError("Settings change cancelled.")
                prepared.commit()
                self._settings = prepared.candidate
                self._environment = candidate
                if task:
                    task.settings = prepared.candidate
                old_listener = self._hotkey_listener
                if changed:
                    self._hotkey_listener = listener
        except Exception as exc:  # noqa: BLE001 - roll back OS registration, capture or file failures.
            error = _exception_text(exc) + self._stop_failed_hotkey(listener)
            if not restart:
                return EnvironmentAppliedMsg("rejected", running, mic, error)
            try:
                self._drain_input_session()
                self._resume_environment(token, previous, running, mic)
            except Exception as restore:  # noqa: BLE001 - preserve both errors for Retry.
                detail = f"{error}. Could not resume: {_exception_text(restore)}"
                self._post_for_token(token, BootstrapFailedMsg("session", detail))
                return EnvironmentAppliedMsg("failed", running, mic, detail)
            return EnvironmentAppliedMsg("restored", running, mic, error)
        if changed:
            cleanup = self._stop_failed_hotkey(old_listener)
            if cleanup:
                self._post_for_token(token, InternalErrorMsg(f"Old shortcut{cleanup}"))
            self._post_for_token(token, HotkeyDiagnosticsMsg(
                _format_hotkey_diagnostics(diagnostics) if listener else "hotkey status=disabled",
                shortcut=shortcut_label(binding) if binding else "",
            ))
        self._post_for_token(token, StartupEvidenceMsg(settings_records(prepared.candidate)))
        return EnvironmentAppliedMsg("applied", running, mic)

    def _run_environment_apply_locked(self, token: int) -> None:
        """Validate, drain, rebuild and resume; restore the old environment on failure."""

        with self._lock:
            previous = self._environment
            bundle = self._bundle
            # Only a started session has a forwarder; a ready bundle has none.
            running = self._forwarder is not None
            mic_state = bundle.session.mic_state if bundle is not None else "awake"
        assert previous is not None

        def phase(value: EnvironmentApplyPhase) -> None:
            self._post_for_token(token, EnvironmentApplyPhaseMsg(value))

        def finish(message: EnvironmentAppliedMsg) -> None:
            with self._lock:
                self._applying = False
            # Never token-gated: the editor waiting for this must always hear.
            self._post(message)

        task = self.acceleration
        if task and not task.done.is_set():
            finish(EnvironmentAppliedMsg("rejected", running, mic_state,
                                         "Finish or cancel acceleration before applying changes."))
            return
        phase("validating")
        try:
            loaded = self._config_loader(self._environment_options)
        except Exception as exc:  # noqa: BLE001 -- any invalid file rejects the apply.
            finish(EnvironmentAppliedMsg("rejected", running, mic_state, _exception_text(exc)))
            return
        settings = loaded if isinstance(loaded, SettingsLoad) else None
        config = loaded.config if isinstance(loaded, SettingsLoad) else loaded
        if settings is not None:
            rejection = self._newly_rejected_settings(settings)
            if rejection is not None:
                # Refused before the drain: the working session keeps its snapshot.
                finish(EnvironmentAppliedMsg("rejected", running, mic_state, rejection))
                return
            self._post_for_token(token, StartupEvidenceMsg(settings_records(settings)))
        catalog = config.command_catalog
        if catalog is not None and catalog.has_errors:
            # Rejected here, while the session still runs: composing would only
            # fail after the drain had already stopped it.
            errors = tuple(value for value in catalog.diagnostics if value.severity == "error")
            finish(EnvironmentAppliedMsg(
                "rejected", running, mic_state,
                "the saved commands have errors: " + "; ".join(_format_pack_diagnostics(errors)),
            ))
            return
        if not self._is_current(token):
            finish(EnvironmentAppliedMsg(
                "rejected", running, mic_state, "another operation replaced the apply"
            ))
            return
        # From here edits wait: the store may change hands, and a replacement
        # environment must never meet a half-written one.
        self._authoring_host.begin_handoff("Saved changes are being applied; try again shortly.")
        if self._microphone is not None:
            self._microphone.attach_capture(None)
        candidate: RuntimeEnvironment | None = None
        try:
            phase("draining")
            # Stopping the session closes its transient modes and ends its
            # utterances, so no old replay basis meets the new catalog.
            self._drain_input_session()
            if task:
                # Reassess the new overlay, selection and consent even on rollback.
                previous = replace(previous, decoder=None)
                task.close(time.monotonic() + 4)
                with self._lock:
                    self._last_acceleration_operation = task.operation
                    self.acceleration = None
            store = previous.lexicon_store
            if store is not None and not store.flush():
                # Nothing is lost: the store keeps the entries and its writer
                # goes on saving, unless a handoff refuses to continue below.
                self._post_for_token(token, InternalErrorMsg(
                    "Learned corrections were not fully saved before applying changes."
                ))
            phase("applying")
            candidate = self._environment_recomposer(
                previous, config, self._environment_options, self._evidence_progress(token)
            )
            self._resume_environment(token, candidate, running, mic_state)
            if settings is not None:
                with self._lock:
                    self._settings = settings
            finish(EnvironmentAppliedMsg("applied", running, mic_state))
            return
        except Exception as exc:  # noqa: BLE001 -- composition crosses model and OS providers.
            error = _exception_text(exc)
        phase("restoring")
        restored = previous
        try:
            self._drain_input_session()
            if previous.lexicon_store is not None and previous.lexicon_store.closed:
                # The files already changed hands; reopen them for the old
                # configuration rather than run without a store.
                if candidate is not None:
                    _close_environment(candidate)
                restored = self._environment_recomposer(
                    previous, previous.config, self._pinned_options(previous), None
                )
            self._resume_environment(token, restored, running, mic_state)
            finish(EnvironmentAppliedMsg("restored", running, mic_state, error))
        except Exception as restore_exc:  # noqa: BLE001 -- leave Retry after a failed rollback.
            if restored is not previous and not self._is_current(token):
                _close_environment(restored)
            restore_error = _exception_text(restore_exc)
            detail = f"apply={error}; restore={restore_error}"
            self._post_for_token(token, BootstrapFailedMsg(
                "session", f"Applying changes failed and the previous state was not restored: {detail}"
            ))
            finish(EnvironmentAppliedMsg("failed", running, mic_state, detail))

    def _newly_rejected_settings(self, settings: SettingsLoad) -> str | None:
        """Why an apply must stop at a settings file the running snapshot did not reject."""

        if settings.state != "rejected":
            return None
        with self._lock:
            active = self._settings
        if (
            active is not None
            and active.state == "rejected"
            and active.overlay_bytes == settings.overlay_bytes
            and str(active.error) == str(settings.error)
        ):
            # Already running on the startup fallback with this same file.
            return None
        error = settings.error
        return (
            f"The personal settings file {settings.overlay_path} is invalid "
            f"({type(error).__name__}: {error}). Fix or remove it, then apply again."
        )

    def _evidence_progress(self, token: int) -> Callable[[BootstrapProgress], None]:
        """Forward only lookup evidence; an apply drives no startup progress."""

        def forward(progress: BootstrapProgress) -> None:
            if progress.evidence:
                self._post_for_token(token, StartupEvidenceMsg(progress.evidence))

        return forward

    def _pinned_options(self, environment: RuntimeEnvironment) -> EnvironmentOptions:
        """Options that restore exactly the model trees `environment` loaded."""

        selection = getattr(environment, "model_selection", None)
        return replace(self._environment_options, pinned_models=selection)

    def _resume_environment(
        self,
        token: int,
        environment: RuntimeEnvironment,
        running: bool,
        mic_state: MicState,
    ) -> None:
        """Install an environment and return to the running or ready state it had."""

        if not self._install_environment(token, environment):
            raise RuntimeError("another operation replaced the apply")
        if running:
            if not self._run_start_locked(
                token, report_failure=False, initial_mic_state=mic_state
            ):
                raise RuntimeError(self._last_start_error or "session startup was cancelled")
            return
        bundle, events = self._build_bundle(token, environment, initial_mic_state=mic_state)
        if bundle is None or events is None:
            raise RuntimeError("session could not be built")
        if not self._install_bundle(token, bundle, events):
            self._stop_discarded_bundle(bundle)
            raise RuntimeError("another operation replaced the apply")
        self._post_for_token(token, SessionReadyMsg(_display_info(bundle)))

    def _post_authoring_result(self, result: AuthoringResult) -> None:
        self._post(AuthoringResultMsg(result))

    def _lexicon_published(self, revision: int) -> None:
        """Runs under the store lock, so it only posts; a burst becomes one notice."""

        with self._lock:
            if self._shutdown or self._publication_pending:
                return
            self._publication_pending = True
            self._post_locked(LexiconPublishedMsg(revision))

    def _applications_published(self) -> None:
        """Called from any thread after a store change; a burst becomes one notice."""

        with self._lock:
            if self._shutdown or self._applications_pending:
                return
            self._applications_pending = True
            self._post_locked(ApplicationsPublishedMsg())

    def _run_bootstrap(self, token: int) -> None:
        try:
            if self._microphone is not None:
                with self._capture_transition:
                    refreshed = self._microphone.refresh(refresh_inventory=False)
                self._post_for_token(token, InputDeviceChangedMsg(
                    refreshed.selected_id, note=refreshed.note,
                ))
            environment = self._environment_loader(
                self._environment_options,
                lambda progress: self._post_for_token(
                    token,
                    BootstrapStageMsg(progress),
                ),
            )
            if not self._install_environment(token, environment):
                return
            with self._lock:
                self._settings = getattr(environment, "settings", None)
            self._ensure_hotkey(token, environment)
            bundle, runtime_events = self._build_bundle(token, environment)
            if bundle is None or runtime_events is None:
                return
            if not self._install_bundle(token, bundle, runtime_events):
                self._stop_discarded_bundle(bundle)
                return
            self._post_for_token(
                token,
                SessionReadyMsg(_display_info(bundle)),
            )
        except BootstrapError as exc:
            self._post_bootstrap_failure(token, exc)
        except Exception as exc:  # noqa: BLE001
            # Worker boundaries render provider failures instead of losing a thread.
            self._post_for_token(
                token,
                BootstrapFailedMsg("session", _exception_text(exc)),
            )
        finally:
            self._authoring_host.end_handoff()

    def _run_start(self, token: int) -> None:
        with self._capture_transition:
            self._run_start_locked(token)

    def _run_start_locked(
        self, token: int, *, report_failure: bool = True,
        initial_mic_state: MicState | None = None,
    ) -> bool:
        bundle: SessionBundle | None = None
        forwarder: SessionEventForwarder | None = None
        watch_manager: ExplanationWatchManager | None = None
        try:
            with self._lock:
                if not self._is_current_locked(token):
                    return False
                environment = self._environment
                bundle = self._bundle
                runtime_events = self._runtime_events
            if environment is None:
                raise RuntimeError("runtime environment disappeared before Start")
            self._close_previous_capture()
            if bundle is None:
                bundle, runtime_events = self._build_bundle(
                    token, environment, initial_mic_state=initial_mic_state,
                )
                if bundle is None or runtime_events is None:
                    return False
                if not self._install_bundle(token, bundle, runtime_events):
                    self._stop_discarded_bundle(bundle)
                    return False
            assert runtime_events is not None
            with self._lock:
                session_generation = self._bundle_generation
            if session_generation is None:
                raise RuntimeError("session generation disappeared before Start")
            watch_manager = ExplanationWatchManager(
                bundle.session.explanation_collector,
                self._post,
                session_generation=session_generation,
                next_ordinal=self._next_log_ordinal,
                thread_factory=self._thread_factory,
                monotonic=self._monotonic,
            )
            forwarder = SessionEventForwarder(
                runtime_events,
                self._post,
                event_observer=self._combined_event_observer(
                    watch_manager, save_event_log=environment.config.debug.save_event_log,
                ),
                thread_factory=self._thread_factory,
            )
            if not self._install_forwarder(
                token,
                bundle,
                forwarder,
                watch_manager,
            ):
                watch_manager.stop()
                self._stop_discarded_bundle(bundle)
                return False
            forwarder.start()
            bundle.session.start()
            with self._lock:
                current = self._is_current_locked(token)
                if current and self._microphone is not None:
                    self._microphone.attach_capture(bundle.session.audio_capture)
            if not current:
                self._cleanup_failed_start(bundle, forwarder, watch_manager)
                return False
            for diagnostic in bundle.session.startup_diagnostics:
                self._post_for_token(
                    token,
                    InternalErrorMsg(f"startup diagnostic: {diagnostic}"),
                )
            self._post_for_token(
                token,
                SessionReadyMsg(_display_info(bundle)),
            )
            return True
        except BootstrapError as exc:
            for cleanup_error in self._cleanup_failed_start(
                bundle,
                forwarder,
                watch_manager,
            ):
                self._post_for_token(token, InternalErrorMsg(cleanup_error))
            self._last_start_error = _exception_text(exc)
            if report_failure:
                self._post_bootstrap_failure(token, exc)
            return False
        except Exception as exc:  # noqa: BLE001
            # Session startup also crosses audio and OS provider boundaries.
            for cleanup_error in self._cleanup_failed_start(
                bundle,
                forwarder,
                watch_manager,
            ):
                self._post_for_token(token, InternalErrorMsg(cleanup_error))
            self._last_start_error = _exception_text(exc)
            if report_failure:
                self._post_for_token(
                    token,
                    BootstrapFailedMsg("session", self._last_start_error),
                )
            return False

    def _combined_event_observer(
        self,
        watch_manager: ExplanationWatchManager,
        *,
        save_event_log: bool,
    ) -> Callable[[RuntimeEvent], None]:
        """Notify GUI projections from the forwarder's single ordered stream."""

        def observe(event: RuntimeEvent) -> None:
            if save_event_log and self._runtime_event_log is not None:
                self._runtime_event_log(event)
            watch_manager.on_runtime_event(event)
            if self._runtime_event_observer is not None:
                self._runtime_event_observer(event)

        return observe

    def _run_stop(self, token: int, *, error_text: str | None = None) -> None:
        with self._capture_transition:
            self._run_stop_locked(token)
            if error_text is not None:
                self._post_for_token(token, BootstrapFailedMsg("session", error_text))

    def _run_stop_locked(self, token: int) -> None:
        with self._lock:
            bundle = self._bundle
            forwarder = self._forwarder
            watch_manager = self._watch_manager
        result, worker_errors = self._stop_bundle(
            bundle,
            forwarder,
            watch_manager,
        )
        with self._lock:
            if self._bundle is bundle:
                self._bundle = None
                self._bundle_generation = None
                self._runtime_events = None
            if self._forwarder is forwarder:
                self._forwarder = None
            if self._watch_manager is watch_manager:
                self._watch_manager = None
        self._post_for_token(
            token,
            SessionStoppedMsg(result, worker_errors),
        )

    def _run_quality_model_reload(
        self,
        token: int,
        prepared: PreparedSettingsChange,
        initial_mic_state: MicState,
    ) -> None:
        """Drain the old runtime, then install or roll back one model change."""

        # The old environment closes its store before the new one opens it.
        self._authoring_host.begin_handoff()
        requested_model_id = prepared.candidate_config.models.quality_model
        previous_model_id = prepared.original_config.models.quality_model
        with self._lock:
            previous_environment = self._environment
        # Restoration reloads these exact trees, never a newer winner.
        restore_options = (
            self._environment_options
            if previous_environment is None
            else self._pinned_options(previous_environment)
        )
        candidate_started = self._monotonic()
        candidate_bundle: SessionBundle | None = None
        candidate_environment: RuntimeEnvironment | None = None
        candidate_error: str | None = None
        try:
            try:
                self._post_for_token(
                    token,
                    QualityModelReloadPhaseMsg("reloading", requested_model_id),
                )
                self._post_for_token(
                    token, StartupEvidenceMsg(settings_records(prepared.candidate))
                )
                stop_errors = self._drain_runtime_for_reload(token)
                if stop_errors is None:
                    return
                for error in stop_errors:
                    self._post_for_token(
                        token,
                        InternalErrorMsg(f"model-reload stop: {error}"),
                    )
                if not self._is_current(token):
                    return

                candidate_environment = self._compose_environment(
                    token,
                    prepared.candidate_config,
                )
                self._require_selected_quality(candidate_environment)
                candidate_bundle, candidate_events = self._build_bundle(
                    token,
                    candidate_environment,
                    initial_mic_state=initial_mic_state,
                )
                if candidate_bundle is None or candidate_events is None:
                    _close_environment(candidate_environment)
                    return
                self._require_selected_quality(
                    candidate_bundle.environment,
                    unavailable_detail=candidate_bundle.quality_unavailable_detail,
                )
                candidate_display = _display_info(candidate_bundle)
                if not self._commit_and_install_bundle(
                    token,
                    prepared,
                    candidate_environment,
                    candidate_bundle,
                    candidate_events,
                ):
                    self._stop_discarded_bundle(candidate_bundle)
                    _close_environment(candidate_environment)
                    return
            except Exception as candidate_exc:  # noqa: BLE001
                candidate_error = _exception_text(candidate_exc)
            # Published or abandoned by now: no stage may outlive the reported outcome.
            prepared.discard()

            if candidate_error is None:
                assert candidate_bundle is not None
                duration = max(0.0, self._monotonic() - candidate_started)
                self._post_for_token(
                    token,
                    QualityModelReloadedMsg(
                        candidate_display,
                        requested_model_id=requested_model_id,
                        restored=False,
                        duration_seconds=duration,
                    ),
                )
                candidate_bundle = None
                return

            if candidate_bundle is not None:
                cleanup_error = self._stop_discarded_bundle(candidate_bundle)
                if cleanup_error is not None:
                    self._post_for_token(token, InternalErrorMsg(cleanup_error))
            candidate_bundle = None
            if candidate_environment is not None:
                _close_environment(candidate_environment)
            candidate_environment = None
            # Session-to-quality callbacks form a cycle; collect it before a
            # restoration allocates another resident native model.
            gc.collect()
            if not self._is_current(token):
                return
            self._post_for_token(
                token,
                QualityModelReloadPhaseMsg("restoring", previous_model_id),
            )
            restore_started = self._monotonic()
            restored_bundle: SessionBundle | None = None
            restored_environment: RuntimeEnvironment | None = None
            try:
                restored_environment = self._compose_environment(
                    token,
                    prepared.original_config,
                    options=restore_options,
                )
                self._require_selected_quality(restored_environment)
                restored_bundle, restored_events = self._build_bundle(
                    token,
                    restored_environment,
                    initial_mic_state=initial_mic_state,
                )
                if restored_bundle is None or restored_events is None:
                    _close_environment(restored_environment)
                    return
                self._require_selected_quality(
                    restored_bundle.environment,
                    unavailable_detail=restored_bundle.quality_unavailable_detail,
                )
                restored_display = _display_info(restored_bundle)
                if not self._install_runtime(
                    token,
                    restored_environment,
                    restored_bundle,
                    restored_events,
                ):
                    self._stop_discarded_bundle(restored_bundle)
                    _close_environment(restored_environment)
                    return
                duration = max(0.0, self._monotonic() - restore_started)
                restored_bundle = None
                # Installed: the runtime owns it now, so no cleanup may close it.
                restored_environment = None
                self._post_for_token(
                    token,
                    QualityModelReloadedMsg(
                        restored_display,
                        requested_model_id=requested_model_id,
                        restored=True,
                        duration_seconds=duration,
                        error_text=candidate_error,
                    ),
                )
            except Exception as restore_exc:  # noqa: BLE001
                if restored_bundle is not None:
                    cleanup_error = self._stop_discarded_bundle(restored_bundle)
                    if cleanup_error is not None:
                        self._post_for_token(token, InternalErrorMsg(cleanup_error))
                if restored_environment is not None:
                    _close_environment(restored_environment)
                restore_error = _exception_text(restore_exc)
                self._post_for_token(
                    token,
                    BootstrapFailedMsg(
                        "model",
                        "quality-model switch failed and the previous model could "
                        f"not be restored; switch={candidate_error}; "
                        f"restore={restore_error}",
                    ),
                )
        finally:
            prepared.discard()
            self._authoring_host.end_handoff()

    def _run_shutdown(self, request_id: str) -> None:
        self._decoder_shutdown_errors: list[str] = []
        if self.acceleration:
            try:
                self.acceleration.close(self._shutdown_deadline)
            except Exception as exc:  # noqa: BLE001
                self._decoder_shutdown_errors.append(f"Decoder shutdown: {exc}")
        try:
            with self._capture_transition:
                self._run_shutdown_locked(request_id)
        except Exception as exc:  # noqa: BLE001 -- report shutdown failure explicitly.
            self._messages.put(ShutdownResultMsg("Shutdown failed", (_exception_text(exc),), request_id))

    def _run_shutdown_locked(self, request_id: str) -> None:
        with self._lock:
            bundle = self._bundle
            forwarder = self._forwarder
            watch_manager = self._watch_manager
            listener = self._hotkey_listener
            environment = self._environment
        # Let the edit in flight finish while its store is still open.
        errors = list(self._decoder_shutdown_errors)
        if self._authoring_worker.close() is False:
            errors.append("authoring writer did not terminate")
        result, worker_errors = self._stop_bundle(
            bundle,
            forwarder,
            watch_manager,
        )
        if self._authoring_host.close() is False:
            errors.append("authoring store did not close")
        if environment is not None and close_runtime_environment(environment) is False:
            errors.append("corrections writer did not terminate or flush")
        if self._microphone is not None and self._microphone.close() is False:
            errors.append("microphone writer did not terminate")
        errors.extend(worker_errors)
        try:
            self._close_previous_capture()
        except Exception as exc:  # noqa: BLE001 -- surface an OS close failure on exit.
            errors.append(f"microphone close: {_exception_text(exc)}")
        if listener is not None:
            try:
                listener.stop()
            except Exception as exc:  # noqa: BLE001
                # Hotkey teardown is optional and must not strand the GUI window.
                errors.append(f"hotkey stop: {_exception_text(exc)}")
        if forwarder is not None:
            forwarder.suppress()
        with self._lock:
            self._bundle = None
            self._bundle_generation = None
            self._runtime_events = None
            self._forwarder = None
            self._watch_manager = None
            self._hotkey_listener = None
            # Shutdown is the only direct final enqueue: all ordinary posts are
            # already suppressed, and every session/forwarder resource is joined.
            self._messages.put(
                ShutdownResultMsg(
                    f"Shutdown complete. {result}",
                    tuple(errors),
                    request_id,
                )
            )

    def _build_bundle(
        self,
        token: int,
        environment: RuntimeEnvironment,
        *,
        initial_mic_state: MicState | None = None,
    ) -> tuple[SessionBundle | None, queue.Queue[RuntimeEvent] | None]:
        runtime_events: queue.Queue[RuntimeEvent] = queue.Queue()
        options = replace(
            self._session_options,
            event_queue=runtime_events,
            explanation_retention_floor=max(
                self._session_options.explanation_retention_floor or 0,
                GUI_EXPLANATION_RETENTION_FLOOR,
            ),
            # M103 is a local diagnostic surface; honor the loaded config while
            # keeping event forwarding off the utterance callback path.
            public_event_policy=environment.config.debug.sensitive_policy,
            initial_mic_state=(
                self._session_options.initial_mic_state
                if initial_mic_state is None
                else initial_mic_state
            ),
            capture_selection=(
                self._session_options.capture_selection
                if self._microphone is None
                else self._microphone.resolve(self._microphone.view.selected_id)
            ),
        )
        bundle = self._session_builder(
            environment,
            options,
            lambda progress: self._post_for_token(
                token,
                BootstrapStageMsg(progress),
            ),
        )
        with self._lock:
            if not self._is_current_locked(token):
                return bundle, runtime_events
        return bundle, runtime_events

    def _install_environment(
        self,
        token: int,
        environment: RuntimeEnvironment,
    ) -> bool:
        with self._lock:
            if not self._is_current_locked(token):
                return False
            self._environment = environment
            return True

    def _install_bundle(
        self,
        token: int,
        bundle: SessionBundle,
        runtime_events: queue.Queue[RuntimeEvent],
    ) -> bool:
        with self._lock:
            if not self._is_current_locked(token):
                return False
            self._session_generation += 1
            self._bundle = bundle
            self._bundle_generation = self._session_generation
            self._runtime_events = runtime_events
            return True

    def _detach_runtime(
        self,
        token: int,
    ) -> tuple[
        RuntimeEnvironment,
        SessionBundle,
        SessionEventForwarder | None,
        ExplanationWatchManager | None,
    ] | None:
        """Remove all model-owning references before a reload starts."""

        with self._lock:
            if not self._is_current_locked(token):
                return None
            environment = self._environment
            bundle = self._bundle
            if environment is None or bundle is None:
                raise RuntimeError("runtime disappeared before model reload")
            forwarder = self._forwarder
            watch_manager = self._watch_manager
            self._environment = None
            self._bundle = None
            self._bundle_generation = None
            self._runtime_events = None
            self._forwarder = None
            self._watch_manager = None
            return environment, bundle, forwarder, watch_manager

    def _drain_runtime_for_reload(self, token: int) -> tuple[str, ...] | None:
        with self._capture_transition:
            return self._drain_runtime_for_reload_locked(token)

    def _drain_runtime_for_reload_locked(self, token: int) -> tuple[str, ...] | None:
        """Stop and release the old model graph before loading its replacement."""

        detached = self._detach_runtime(token)
        if detached is None:
            return None
        environment, bundle, forwarder, watch_manager = detached
        del detached
        _result, errors = self._stop_bundle(bundle, forwarder, watch_manager)
        # The replacement composes its own environment; this one is done.
        _close_environment(environment)
        # Clear owning locals and collect session-to-quality callback cycles so
        # native model memory is released before composition resumes.
        del environment, bundle, forwarder, watch_manager
        gc.collect()
        return errors

    def _compose_environment(
        self,
        token: int,
        config: AppConfig,
        *,
        options: EnvironmentOptions | None = None,
    ) -> RuntimeEnvironment:
        environment = self._environment_composer(
            config,
            self._environment_options if options is None else options,
            lambda progress: self._post_for_token(
                token,
                BootstrapStageMsg(progress),
            ),
        )
        if not self._is_current(token):
            raise RuntimeError("quality-model reload was superseded")
        return environment

    @staticmethod
    def _require_selected_quality(
        environment: RuntimeEnvironment,
        *,
        unavailable_detail: str | None = None,
    ) -> None:
        detail = unavailable_detail or environment.quality_unavailable_detail
        if environment.config.recognition.quality.enabled and detail is not None:
            selected = environment.config.models.selected_definition
            raise RuntimeError(
                f"{selected.display_name} could not be loaded: "
                f"{detail}"
            )

    def _commit_and_install_bundle(
        self,
        token: int,
        prepared: PreparedSettingsChange,
        environment: RuntimeEnvironment,
        bundle: SessionBundle,
        runtime_events: queue.Queue[RuntimeEvent],
    ) -> bool:
        """Make the file and retained runtime visible in one generation gate."""

        with self._lock:
            if not self._is_current_locked(token):
                return False
            # Published only after the candidate proved usable; any conflict
            # raises here and the caller restores the previous runtime.
            prepared.commit()
            self._settings = prepared.candidate
            return self._install_runtime_locked(environment, bundle, runtime_events)

    def _install_runtime(
        self,
        token: int,
        environment: RuntimeEnvironment,
        bundle: SessionBundle,
        runtime_events: queue.Queue[RuntimeEvent],
    ) -> bool:
        with self._lock:
            if not self._is_current_locked(token):
                return False
            return self._install_runtime_locked(environment, bundle, runtime_events)

    def _install_runtime_locked(
        self,
        environment: RuntimeEnvironment,
        bundle: SessionBundle,
        runtime_events: queue.Queue[RuntimeEvent],
    ) -> bool:
        self._session_generation += 1
        self._environment = environment
        self._bundle = bundle
        self._bundle_generation = self._session_generation
        self._runtime_events = runtime_events
        return True

    def _install_forwarder(
        self,
        token: int,
        bundle: SessionBundle,
        forwarder: SessionEventForwarder,
        watch_manager: ExplanationWatchManager,
    ) -> bool:
        with self._lock:
            if not self._is_current_locked(token) or self._bundle is not bundle:
                return False
            self._forwarder = forwarder
            self._watch_manager = watch_manager
            return True

    def _ensure_hotkey(
        self,
        token: int,
        environment: RuntimeEnvironment,
    ) -> None:
        with self._lock:
            if not self._is_current_locked(token) or self._hotkey_initialized:
                return
            self._hotkey_initialized = True
            binding = environment.config.hotkeys.mic_toggle
        if binding is None:
            self._post_for_token(
                token,
                HotkeyDiagnosticsMsg(
                    "hotkey status=disabled binding=- "
                    "detail=no_binding_configured"
                ),
            )
            return
        listener: HotkeyListener | None = None
        try:
            listener = self._hotkey_factory(binding, self._request_hotkey_toggle)
            listener.start()
            with self._lock:
                if not self._is_current_locked(token):
                    listener.stop()
                    return
                self._hotkey_listener = listener
            diagnostics = listener.diagnostics()
            self._post_for_token(
                token,
                HotkeyDiagnosticsMsg(
                    _format_hotkey_diagnostics(diagnostics),
                    shortcut=(
                        shortcut_label(binding) if diagnostics.status == "registered" else ""
                    ),
                ),
            )
        except Exception as exc:  # noqa: BLE001
            # Registration failure degrades to voice/button mic control.
            cleanup_detail = self._stop_failed_hotkey(listener)
            self._post_for_token(
                token,
                HotkeyDiagnosticsMsg(
                    "hotkey status=start_failed "
                    f"binding={binding} detail={_exception_text(exc)}"
                    f"{cleanup_detail}"
                ),
            )

    @staticmethod
    def _stop_failed_hotkey(listener: HotkeyListener | None) -> str:
        if listener is None:
            return ""
        try:
            listener.stop()
        except Exception as exc:  # noqa: BLE001
            # Preserve both registration and cleanup evidence in one status line.
            return f"; cleanup={_exception_text(exc)}"
        return ""

    def recording_shortcut(self, recording: bool) -> None:
        with self._lock:
            self._recording_shortcut = recording

    def _request_hotkey_toggle(self) -> None:
        # Windows routes the existing chord to RegisterHotKey before Tk sees it.
        with self._lock:
            if self._recording_shortcut or self._applying:
                return
        accepted = self.request_mic_change("toggle", origin="hotkey")
        if not accepted:
            self._post(
                InternalErrorMsg(
                    "Hotkey microphone request was not accepted by the session."
                )
            )

    def _cleanup_failed_start(
        self,
        bundle: SessionBundle | None,
        forwarder: SessionEventForwarder | None,
        watch_manager: ExplanationWatchManager | None,
    ) -> tuple[str, ...]:
        _, stop_errors = self._stop_bundle(bundle, forwarder, watch_manager)
        errors = [f"failed-start cleanup: {error}" for error in stop_errors]
        with self._lock:
            if self._bundle is bundle:
                self._bundle = None
                self._bundle_generation = None
                self._runtime_events = None
            if self._forwarder is forwarder:
                self._forwarder = None
            if self._watch_manager is watch_manager:
                self._watch_manager = None
        return tuple(errors)

    def _stop_discarded_bundle(self, bundle: SessionBundle) -> str | None:
        try:
            bundle.session.stop()
        except Exception as exc:  # noqa: BLE001
            # A superseded worker has no UI authority; best-effort teardown only.
            return f"superseded-session cleanup: {_exception_text(exc)}"
        return None

    def _stop_bundle(
        self,
        bundle: SessionBundle | None,
        forwarder: SessionEventForwarder | None,
        watch_manager: ExplanationWatchManager | None,
    ) -> tuple[str, tuple[str, ...]]:
        errors: list[str] = []
        if bundle is None:
            if forwarder is not None and not forwarder.stop():
                errors.append("session event forwarder did not terminate")
            if watch_manager is not None:
                unresolved = watch_manager.stop(timeout=_WATCHER_JOIN_SECONDS)
                errors.extend(f"explanation watcher still running: {name}" for name in unresolved)
            return "No active session.", tuple(errors)
        result: SessionStopResult | None = None

        # The barrier is deliberately ahead of session.stop(): terminal outcomes
        # already published to the GUI queue must notify their watchers while the
        # explanation collector still accepts and can flush their source events.
        pre_stop_deadline = self._monotonic() + _PRE_STOP_SETTLE_SECONDS
        if forwarder is not None:
            remaining = max(0.0, pre_stop_deadline - self._monotonic())
            if not forwarder.barrier(timeout=remaining):
                self._post(
                    ExplanationWatchWarningMsg(
                        "Runtime-event forwarding did not reach the pre-stop "
                        "barrier; the newest Logs card may be partial."
                    )
                )
        if watch_manager is not None:
            remaining = max(0.0, pre_stop_deadline - self._monotonic())
            watch_manager.settle(remaining)
        try:
            result = bundle.session.stop()
        except Exception as exc:  # noqa: BLE001
            # Stop must always advance to forwarder and hotkey cleanup.
            errors.append(f"session stop: {_exception_text(exc)}")
        if forwarder is not None and not forwarder.stop():
            errors.append("session event forwarder did not stop before its timeout")
        if watch_manager is not None:
            # A stopped collector remains readable. Use snapshots, not blocking
            # revision waits, to capture quality updates that landed in teardown.
            watch_manager.finalize_stopped()
            watch_manager.surface_diagnostics()
            unresolved = watch_manager.stop(timeout=_WATCHER_JOIN_SECONDS)
            errors.extend(f"explanation watcher still running: {name}" for name in unresolved)
        errors.extend(bundle.session.worker_errors)
        if self._microphone is not None:
            capture = bundle.session.audio_capture
            if capture is not None and capture.stream is not None:
                self._unclosed_capture = capture
        if result is not None:
            errors.extend(result.errors)
            errors.extend(f"session component timed out: {name}" for name in result.timed_out_components)
        return _format_stop_result(result), tuple(dict.fromkeys(errors))

    def _post_bootstrap_failure(self, token: int, exc: BootstrapError) -> None:
        diagnostics = (
            _format_pack_diagnostics(exc.diagnostics)
            if isinstance(exc, PackBootstrapError)
            else ()
        )
        self._post_for_token(
            token,
            BootstrapFailedMsg(
                exc.stage,
                _exception_text(exc.underlying_exception),
                diagnostics,
            ),
        )

    def _begin_operation(self) -> int | None:
        with self._lock:
            if self._shutdown or self._switching:
                return None
            self._generation += 1
            return self._generation

    def _next_log_ordinal(self) -> int:
        with self._lock:
            self._log_ordinal += 1
            return self._log_ordinal

    def _is_current_locked(self, token: int) -> bool:
        return not self._shutdown and token == self._generation

    def _is_current(self, token: int) -> bool:
        with self._lock:
            return self._is_current_locked(token)

    def _post_for_token(self, token: int, message: GuiMessage) -> None:
        with self._lock:
            if not self._is_current_locked(token):
                return
            self._post_locked(message)

    def _post(self, message: GuiMessage) -> None:
        with self._lock:
            if self._shutdown:
                return
            self._post_locked(message)

    def _post_locked(self, message: GuiMessage) -> None:
        self._messages.put(message)

    def _spawn(self, action: Callable[[], None], *, name: str) -> None:
        def run() -> None:
            try:
                action()
            finally:
                with self._lock:
                    self._operation_threads.discard(threading.current_thread())

        thread = self._thread_factory(target=run, name=name, daemon=True)
        with self._lock:
            self._operation_threads.add(thread)
        thread.start()


def _display_info(bundle: SessionBundle) -> SessionDisplayInfo:
    # Read the active pack so hidden commands and customized phrases stay accurate.
    phrases = {
        spec.id: tuple(text for text in spec.spoken_patterns if not any(c in text for c in "<[{"))
        for spec in getattr(bundle.environment, "specs", ())
        if spec.active and spec.id in {"meta.sleep", "meta.wake"}
    }
    quality = bundle.quality_manager.diagnostics()
    device = "cuda" if getattr(bundle.environment, "decoder", None) else bundle.environment.config.whisper.device
    quality_status = _format_quality_status(
        provider_id=quality.provider_id,
        model_id=quality.model_id,
        policy_status=quality.policy_status,
        enabled=quality.enabled,
        whisper_device=device,
    )
    return SessionDisplayInfo(
        recognition_sources=tuple(bundle.recognition_manager.configured_sources),
        bias_vocabulary=bundle.environment.selected_bias,
        mixed_text_mode=bundle.mixed_text_mode,
        quality_status=str(quality_status),
        quality_model_id=("whisper-small" if quality.model_id == "small.en"
                          else bundle.environment.config.models.quality_model),
        quality_model_availability=(
            bundle.environment.quality_model_availability
        ),
        quality_unavailable_detail=bundle.quality_unavailable_detail,
        cuda_in_use=(
            quality.provider_id == "whisper"
            and device == "cuda"
        ),
        pack_diagnostics=_format_pack_diagnostics(bundle.pack_diagnostics),
        initial_mic_state=bundle.session.mic_state,
        sleep_phrases=phrases.get("meta.sleep", ()),
        wake_phrases=phrases.get("meta.wake", ()),
        context_status_stale_after_s=(
            bundle.environment.config.context_status.stale_after_s
        ),
        context_status_sampling=(
            bundle.environment.config.context_status.enabled
            and bundle.environment.config.context_status.sampling
        ),
    )


def _format_quality_status(
    *,
    provider_id: str | None,
    model_id: str | None,
    policy_status: str | None,
    enabled: bool,
    whisper_device: str,
) -> str:
    """Show the active model without crowding the home card with its full path."""

    if provider_id is not None:
        label = provider_id
        if model_id is not None:
            # Provider model IDs may be config paths; only the final folder identifies
            # the model while keeping the compact status row readable.
            model_label = model_id.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
            if model_label:
                label = f"{provider_id} ({model_label})"
        if provider_id == "whisper":
            # Use the loaded environment, not the file which may have changed.
            # Whisper warms this explicit device at startup without CPU fallback.
            accelerator = "CUDA enabled" if whisper_device == "cuda" else "CUDA disabled (CPU)"
            label = f"{label} · {accelerator}"
        return label
    return str(policy_status or ("enabled" if enabled else "disabled"))


def _format_pack_diagnostics(
    diagnostics: tuple[PackDiagnostic, ...],
) -> tuple[str, ...]:
    return tuple(
        f"{diagnostic.severity}: {diagnostic.file}: "
        f"{diagnostic.command_id or '-'}: {diagnostic.message}"
        for diagnostic in diagnostics
    )


def shortcut_label(binding: HotkeyBinding) -> str:
    """``ctrl+alt+m`` as a person reads it: Ctrl+Alt+M, and F5 for f5."""
    return "+".join(
        part.upper() if len(part) == 1 or part[1:].isdigit() else part.capitalize()
        for part in str(binding).split("+")
    )


def _format_hotkey_diagnostics(diagnostics: HotkeyDiagnostics) -> str:
    return (
        f"hotkey status={diagnostics.status} binding={diagnostics.binding} "
        f"detail={diagnostics.detail or '-'}"
    )


def _format_stop_result(result: SessionStopResult | None) -> str:
    if result is None:
        return "Session stop failed; cleanup continued."
    timed_out = ",".join(result.timed_out_components) or "-"
    return (
        "Session stopped. "
        f"timed_out={timed_out} revoked_pending={result.revoked_pending_leases}"
    )


def _exception_text(exc: BaseException) -> str:
    detail = " ".join(str(exc).split())
    return f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__


def _close_environment(environment: RuntimeEnvironment) -> None:
    """Release a dropped environment's own resources; never blocks or raises."""

    try:
        close_runtime_environment(environment)
    except Exception:  # noqa: BLE001
        # Closing abandons a thread; a failure there must not strand the GUI.
        return


__all__ = ["GuiWorkers", "SessionEventForwarder", "ThreadFactory", "shortcut_label"]
