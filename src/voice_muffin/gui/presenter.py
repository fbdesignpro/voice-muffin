# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal, TypeAlias

from voice_muffin.commands.model import MicState
from voice_muffin.core.acceleration import Offer
from voice_muffin.core.config import ContextStatusConfig
from voice_muffin.core.quality_models import (
    QUALITY_MODEL_IDS,
    QualityModelAvailability,
    QualityModelId,
    quality_model_definition,
)
from voice_muffin.core.startup_evidence import EvidenceRecord
from voice_muffin.core.updates import UpdateOffer
from voice_muffin.recognition.cuda_runtime import CudaAvailability
from voice_muffin.runtime.bootstrap import (
    BOOTSTRAP_STAGES,
    BootstrapProgress,
    BootstrapStage,
)
from voice_muffin.runtime.context_status import (
    NOT_SAMPLED_YET,
    ContinuityStatus,
    Freshness,
    StatusSource,
    TargetStatus,
    TextStatus,
    TrayDotState,
    tray_dot_state,
    what_works,
)
from voice_muffin.runtime.events import (
    ContextStatusChanged,
    MicStateChanged,
    MixedTextConsumed,
    RuntimeEvent,
    UtteranceOutcome,
)
from voice_muffin.runtime.explanation_wording import (
    hint_wording,
    status_source_wording,
    target_status_reason_wording,
    text_status_reason_wording,
)

from .logs import (
    GUI_PAGES,
    LOG_CARD_LIMIT,
    GuiLogKey,
    GuiLogRecord,
    GuiPage,
    record_is_meaningful,
)
from .startup_details import StartupDetails
from .tray import (
    TrayIntent,
    TrayIntentMsg,
    TrayPresentation,
    TrayState,
    TrayUnavailableMsg,
)
from .usage_stats import UsageStats

if TYPE_CHECKING:
    from .authoring_host import AuthoringResult

EnginePhase: TypeAlias = Literal[
    "idle",
    "loading",
    "ready",
    "starting",
    "running",
    "stopping",
    "failed",
]
RetryAction: TypeAlias = Literal["load", "start"]
WindowCloseAction: TypeAlias = Literal["hide", "quit"]

ACTIVITY_LIMIT = 200
LOG_WARNING_LIMIT = 20


@dataclass(frozen=True)
class SessionDisplayInfo:
    """The stable, presentation-only portion of one composed session bundle."""

    recognition_sources: tuple[str, ...]
    bias_vocabulary: str
    mixed_text_mode: str
    quality_status: str
    quality_model_id: QualityModelId = "whisper-base"
    quality_model_availability: tuple[QualityModelAvailability, ...] = ()
    quality_unavailable_detail: str | None = None
    # Whisper loaded as the quality provider with device = "cuda".
    cuda_in_use: bool = False
    pack_diagnostics: tuple[str, ...] = ()
    initial_mic_state: MicState = "awake"
    sleep_phrases: tuple[str, ...] = ()
    wake_phrases: tuple[str, ...] = ()
    # The presenter never reads configuration; the session bundle carries
    # the stale rule and the M123 sampling flag (always False before M123).
    context_status_stale_after_s: float = ContextStatusConfig().stale_after_s
    context_status_sampling: bool = False


@dataclass(frozen=True)
class BootstrapStageMsg:
    progress: BootstrapProgress


@dataclass(frozen=True)
class BootstrapFailedMsg:
    stage: BootstrapStage
    error_text: str
    pack_diagnostics: tuple[str, ...] = ()


@dataclass(frozen=True)
class SessionReadyMsg:
    bundle_display: SessionDisplayInfo


@dataclass(frozen=True)
class SessionStoppedMsg:
    result_text: str
    worker_errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class ShutdownResultMsg(SessionStoppedMsg):
    """Completion of a distinct shutdown request, never an ordinary Stop."""

    request_id: str = ""


@dataclass(frozen=True)
class InputDeviceChangedMsg:
    endpoint_id: str | None
    error_text: str | None = None
    note: str | None = None


@dataclass(frozen=True)
class QualityModelReloadPhaseMsg:
    phase: Literal["reloading", "restoring"]
    model_id: QualityModelId


@dataclass(frozen=True)
class QualityModelReloadedMsg:
    bundle_display: SessionDisplayInfo
    requested_model_id: QualityModelId
    restored: bool
    duration_seconds: float
    error_text: str | None = None


EnvironmentApplyPhase: TypeAlias = Literal["validating", "draining", "applying", "restoring"]
# `rejected` never touched the running session; `restored` brought the previous
# environment back; `failed` left recognition stopped.
EnvironmentApplyOutcome: TypeAlias = Literal["applied", "rejected", "restored", "failed"]


@dataclass(frozen=True)
class EnvironmentApplyPhaseMsg:
    phase: EnvironmentApplyPhase


@dataclass(frozen=True)
class EnvironmentAppliedMsg:
    outcome: EnvironmentApplyOutcome
    # What the session was before the apply, for returning to it unchanged.
    running: bool
    mic_state: MicState | None = None
    error_text: str | None = None
    more_settings: bool = False


@dataclass(frozen=True)
class AuthoringResultMsg:
    result: AuthoringResult


@dataclass(frozen=True)
class LexiconPublishedMsg:
    """The lexicon store published; learning and refreshes arrive this way too."""

    revision: int


@dataclass(frozen=True)
class ApplicationsPublishedMsg:
    """The application store published: an edit here, a taught name, or a reload."""


@dataclass(frozen=True)
class RuntimeEventMsg:
    event: RuntimeEvent


@dataclass(frozen=True)
class ExplanationUpdatedMsg:
    record: GuiLogRecord


@dataclass(frozen=True)
class ExplanationWatchWarningMsg:
    text: str

    def __post_init__(self) -> None:
        if not self.text:
            raise ValueError("explanation warning text must not be empty")


@dataclass(frozen=True)
class HotkeyDiagnosticsMsg:
    text: str
    # The registered sleep/wake shortcut as a person reads it; empty when none works.
    shortcut: str = ""


@dataclass(frozen=True)
class InternalErrorMsg:
    text: str


@dataclass(frozen=True)
class UsageStatsUpdatedMsg:
    stats: UsageStats
    physical_status: str | None = None


@dataclass(frozen=True)
class CudaAvailabilityMsg:
    availability: CudaAvailability


@dataclass(frozen=True)
class StartupEvidenceMsg:
    """Settings or model-lookup records not carried by a bootstrap stage (M138)."""

    records: tuple[EvidenceRecord, ...]


@dataclass(frozen=True)
class AccelerationMsg:
    operation: int
    phase: str
    text: str
    offer: Offer | None = None
    active: str | None = None
    scope: str = ""
    enabled: bool = False
    rendered: threading.Event | None = None
    # A transfer and its installation are running, so Cancel stops a download.
    downloading: bool = False


@dataclass(frozen=True)
class UpdateMsg:
    phase: Literal["idle", "checking", "current", "available", "downloading", "ready", "failed"]
    offer: UpdateOffer | None = None
    error: str = ""
    progress: int | None = None

    @property
    def busy(self) -> bool:
        return self.phase in {"checking", "downloading"}


GuiMessage: TypeAlias = (
    AccelerationMsg
    | UpdateMsg
    | BootstrapStageMsg
    | BootstrapFailedMsg
    | SessionReadyMsg
    | SessionStoppedMsg
    | InputDeviceChangedMsg
    | QualityModelReloadPhaseMsg
    | QualityModelReloadedMsg
    | EnvironmentApplyPhaseMsg
    | EnvironmentAppliedMsg
    | AuthoringResultMsg
    | LexiconPublishedMsg
    | ApplicationsPublishedMsg
    | RuntimeEventMsg
    | ExplanationUpdatedMsg
    | ExplanationWatchWarningMsg
    | HotkeyDiagnosticsMsg
    | InternalErrorMsg
    | UsageStatsUpdatedMsg
    | CudaAvailabilityMsg
    | StartupEvidenceMsg
    | TrayIntentMsg
    | TrayUnavailableMsg
)


# Answers the card's "Field editable?" row.
_TARGET_LABELS: dict[str, str] = {
    "ok": "Yes",
    "noneditable": "No",
    "unknown_editability": "Unknown",
    "no_target": "No target",
}
_TEXT_LABELS: dict[str, str] = {
    "document": "Complete document",
    "near_caret": "Near the caret",
    "none": "None",
    "unknown": "Unknown",
}


@dataclass(frozen=True)
class ContextStatusView:
    """Display projection of the last ``ContextStatusChanged`` plus freshness."""

    target: TargetStatus
    target_reason: str
    text: TextStatus
    text_reason: str
    continuity: ContinuityStatus
    continuity_reason: str
    source: StatusSource
    environment_generation: int
    captured_monotonic: float | None
    received_monotonic: float
    app_name: str | None
    window_title: str | None
    focus_role: str | None
    hint_ids: tuple[str, ...]
    is_password: bool | None
    insertion_mode_line: str
    selection_line: str
    # Beside each hint id: the application it is credited to, and its note.
    hint_labels: tuple[str, ...] = ()
    hint_notes: tuple[str, ...] = ()
    # Insertion and selection detail for the tray tooltip.
    dot: TrayDotState = "unknown"
    # A generation notice (M123) marks the evidence stale until new evidence.
    generation_advanced: bool = False
    age_s: int = 0
    stale: bool = False
    freshness: Freshness = "sampling_off"

    @property
    def anchor_monotonic(self) -> float:
        """The evidence time the age counts from."""

        if self.captured_monotonic is None:
            return self.received_monotonic
        return self.captured_monotonic

    # Card rows are prose only; reason codes stay on the verbose line and
    # the log card, where they can be matched against the code.
    @property
    def target_text(self) -> str:
        if self.target_reason == NOT_SAMPLED_YET:
            return "TBD: not sampled yet"
        text = _TARGET_LABELS[self.target]
        if self.target != "ok":
            text += f": {target_status_reason_wording(self.target_reason)}"
        if self.is_password is True:
            # Observe-only evidence: displayed, never acted on.
            text += ", password field"
        return text

    @property
    def text_text(self) -> str:
        if self.text_reason == NOT_SAMPLED_YET:
            return "TBD: not sampled yet"
        text = _TEXT_LABELS[self.text]
        if self.text in {"none", "unknown"}:
            text += f": {text_status_reason_wording(self.text_reason)}"
        return text

    @property
    def source_text(self) -> str:
        source = status_source_wording(self.source)
        if self.stale:
            return f"{source} (stale, {self.age_s} s ago)"
        return f"{source}, {self.age_s} s ago"

    @property
    def hint_text(self) -> str:
        if not self.hint_ids:
            return "None"
        labels = self.hint_labels or ("",) * len(self.hint_ids)
        notes = self.hint_notes or ("",) * len(self.hint_ids)
        parts: list[str] = []
        for hint_id, label, note in zip(self.hint_ids, labels, notes, strict=True):
            text = hint_wording(hint_id)
            if label and not text.startswith(label):
                text = f"{label}: {text}"
            # Only warnings carry a note: it says what to do about them.
            parts.append(f"{text} (Note: {note})" if note else text)
        return "; ".join(parts)


def context_status_view(
    event: ContextStatusChanged,
    *,
    received_monotonic: float,
) -> ContextStatusView:
    status = event.status
    insertion_mode, selection = what_works(status)
    return ContextStatusView(
        target=status.target,
        target_reason=status.target_reason,
        text=status.text,
        text_reason=status.text_reason,
        continuity=status.continuity,
        continuity_reason=status.continuity_reason,
        source=event.source,
        environment_generation=status.environment_generation,
        captured_monotonic=event.captured_monotonic,
        received_monotonic=received_monotonic,
        app_name=event.app_name,
        window_title=event.window_title,
        focus_role=event.focus_role,
        hint_ids=tuple(hint.id for hint in event.hints),
        hint_labels=tuple(hint.application_label for hint in event.hints),
        hint_notes=tuple(hint.application_note for hint in event.hints),
        is_password=status.is_password,
        insertion_mode_line=insertion_mode,
        selection_line=selection,
        dot=tray_dot_state(status),
    )


@dataclass
class PresenterState:
    active_page: GuiPage = "home"
    phase: EnginePhase = "idle"
    mic_state: MicState | None = None
    sleep_phrases: tuple[str, ...] = ()
    wake_phrases: tuple[str, ...] = ()
    progress: BootstrapProgress | None = None
    progress_fraction: float = 0.0
    activity: deque[str] = field(
        default_factory=lambda: deque(maxlen=ACTIVITY_LIMIT)
    )
    log_records: tuple[GuiLogRecord, ...] = ()
    log_warnings: deque[str] = field(
        default_factory=lambda: deque(maxlen=LOG_WARNING_LIMIT)
    )
    engine_status: str = "Idle"
    quality_status: str = "Not loaded"
    quality_model_id: QualityModelId | None = None
    quality_model_availability: tuple[QualityModelAvailability, ...] = ()
    # None until the background GPU probe answers.
    cuda: CudaAvailability | None = None
    acceleration: AccelerationMsg | None = None
    update: UpdateMsg = field(default_factory=lambda: UpdateMsg("idle"))
    cuda_in_use: bool = False
    reload_target_model_id: QualityModelId | None = None
    reload_phase: Literal["reloading", "restoring"] | None = None
    consumer_status: str = "Not loaded"
    hotkey_status: str = "Not initialized"
    # Shown under SLEEP once the global mic toggle is registered.
    hotkey_shortcut: str = ""
    pack_diagnostics: tuple[str, ...] = ()
    worker_errors: tuple[str, ...] = ()
    status_note: str = "Loading has not started."
    error_text: str | None = None
    failure_stage: BootstrapStage | None = None
    environment_ready: bool = False
    topmost: bool = False
    auto_start: bool = False
    window_shown: bool = True
    tray_available: bool | None = None
    tray_status: str = "Starting"
    quitting: bool = False
    stop_requested_while_starting: bool = False
    stop_requested_while_loading: bool = False
    start_requested_after_loading: bool = False
    usage_stats: UsageStats | None = None
    physical_key_status: str = "starting"
    context_status: ContextStatusView | None = None
    context_status_stale_after_s: float = ContextStatusConfig().stale_after_s
    context_status_sampling: bool = False
    # An environment apply is in progress; it always ends with its own message.
    applying: bool = False
    # DEBUG → Startup details and the ignored-settings warning (M138).
    startup_details: StartupDetails = field(default_factory=StartupDetails)

    @property
    def start_enabled(self) -> bool:
        return not self.quitting and self.phase in {"idle", "ready"}

    @property
    def stop_enabled(self) -> bool:
        return (
            not self.quitting
            and self.phase in {"loading", "starting", "running"}
            and not self.applying
            and not (self.phase == "loading" and self.reload_phase is not None)
        )

    @property
    def retry_enabled(self) -> bool:
        return not self.quitting and self.phase == "failed"

    @property
    def mic_enabled(self) -> bool:
        return (
            not self.quitting
            and self.phase == "running"
            and self.mic_state is not None
        )

    @property
    def model_selector_enabled(self) -> bool:
        return not self.quitting and self.phase in {"ready", "running"}

    @property
    def tray_state(self) -> TrayState:
        return derive_tray_state(self)

    @property
    def tray_presentation(self) -> TrayPresentation:
        return derive_tray_presentation(self)


class Presenter:
    """Headless owner of GUI application state and intent sequencing."""

    def __init__(
        self,
        *,
        activity_limit: int = ACTIVITY_LIMIT,
        auto_start: bool = False,
        clock: Callable[[], float] = time.monotonic,
        show_home_diagnostics: bool = False,
    ) -> None:
        if activity_limit <= 0:
            raise ValueError("activity_limit must be positive")
        if type(auto_start) is not bool:
            raise TypeError("auto_start must be a boolean")
        self.state = PresenterState(
            activity=deque(maxlen=activity_limit),
            auto_start=auto_start,
        )
        self._show_home_diagnostics = show_home_diagnostics
        self._seen_log_keys: set[GuiLogKey] = set()
        # Same clock as the capture builder's captured_monotonic (one process).
        self._clock = clock

    def navigate_intent(self, page: GuiPage) -> bool:
        if page not in GUI_PAGES:
            return self._reject(f"Unknown GUI page: {page!r}.")
        self.state.active_page = page
        if page == "debug":
            # The first visible context card must reflect its current evidence age.
            self.tick()
        return True

    def begin_loading(self) -> bool:
        if self.state.quitting:
            return self._reject("Load ignored while the application is closing.")
        if self.state.phase not in {"idle", "failed"}:
            return self._reject(
                f"Load ignored while engine phase is {self.state.phase}."
            )
        self._enter_loading()
        return True

    def start_intent(self) -> bool:
        if self.state.quitting:
            return self._reject("Start ignored while the application is closing.")
        if self.state.phase not in {"idle", "ready"}:
            return self._reject(
                f"Start ignored while engine phase is {self.state.phase}."
            )
        if not self.state.environment_ready:
            self._enter_loading()
            self.state.start_requested_after_loading = True
            self.state.status_note = "Loading the runtime before Start..."
            return True
        self.state.phase = "starting"
        self.state.engine_status = "Starting"
        self.state.progress = None
        self.state.progress_fraction = 0.0
        self.state.status_note = "Starting a fresh command session..."
        self.state.error_text = None
        self.state.failure_stage = None
        self.state.stop_requested_while_starting = False
        self.state.start_requested_after_loading = False
        return True

    def stop_intent(self) -> bool:
        if self.state.quitting:
            return self._reject("Stop ignored while the application is closing.")
        if self.state.phase not in {"loading", "starting", "running"}:
            return self._reject(
                f"Stop ignored while engine phase is {self.state.phase}."
            )
        self.state.stop_requested_while_starting = self.state.phase == "starting"
        self.state.stop_requested_while_loading = self.state.phase == "loading"
        self.state.phase = "stopping"
        self.state.engine_status = "Stopping"
        self.state.status_note = "Stopping in the background..."
        return True

    def retry_intent(self) -> RetryAction | None:
        if self.state.quitting:
            self._reject("Retry ignored while the application is closing.")
            return None
        if self.state.phase != "failed":
            self._reject(
                f"Retry ignored while engine phase is {self.state.phase}."
            )
            return None
        if self.state.environment_ready:
            self.state.phase = "starting"
            self.state.engine_status = "Starting"
            self.state.progress = None
            self.state.progress_fraction = 0.0
            self.state.status_note = "Retrying with the loaded runtime..."
            self.state.error_text = None
            self.state.failure_stage = None
            self.state.stop_requested_while_starting = False
            return "start"
        self._enter_loading()
        return "load"

    def mic_toggle_intent(self) -> MicState | None:
        if not self.state.mic_enabled:
            self._reject(
                f"Microphone change ignored while engine phase is {self.state.phase}."
            )
            return None
        assert self.state.mic_state is not None
        target: MicState = (
            "asleep" if self.state.mic_state == "awake" else "awake"
        )
        self.state.status_note = f"Requesting microphone state {target}..."
        return target

    def mic_request_result(self, accepted: bool, *, origin: str = "gui") -> None:
        if accepted:
            self.state.status_note = (
                f"Microphone request accepted from {origin}; waiting for its event."
            )
            return
        self.state.status_note = (
            f"Microphone request from {origin} was not accepted by the session."
        )

    def set_topmost_intent(self, enabled: bool) -> None:
        self.state.topmost = bool(enabled)
        self.state.status_note = (
            "Always on top enabled." if enabled else "Always on top disabled."
        )

    def set_auto_start_intent(self, enabled: bool) -> None:
        self.state.auto_start = bool(enabled)
        self.state.status_note = (
            "Auto start saved: recognition will start when Voice Muffin opens."
            if enabled
            else "Auto start saved: select ACTIVE to begin recognition."
        )

    def quality_model_reload_intent(self, model_id: QualityModelId) -> bool:
        if self.state.quitting or self.state.phase not in {"ready", "running"}:
            return self._reject(
                f"Quality-model change ignored while engine phase is {self.state.phase}."
            )
        self.state.start_requested_after_loading = self.state.phase == "running"
        self.state.phase = "loading"
        self.state.engine_status = "Reloading"
        self.state.environment_ready = False
        self.state.mic_state = None
        self.state.progress = None
        self.state.progress_fraction = 0.0
        self.state.error_text = None
        self.state.failure_stage = None
        self.state.reload_target_model_id = model_id
        self.state.reload_phase = "reloading"
        self.state.context_status = None
        self.state.status_note = (
            f"Reloading {quality_model_definition(model_id).display_name}..."
        )
        return True

    def environment_apply_intent(self) -> bool:
        """Enter the apply operation, remembering what to return to."""

        if self.state.quitting or self.state.phase not in {"ready", "running"}:
            return self._reject(
                f"Apply ignored while engine phase is {self.state.phase}."
            )
        self.state.phase = "starting" if self.state.phase == "running" else "loading"
        self.state.engine_status = "Applying changes"
        self.state.progress = None
        self.state.progress_fraction = 0.0
        self.state.error_text = None
        self.state.failure_stage = None
        self.state.mic_state = None
        self.state.applying = True
        self.state.status_note = "Checking the saved changes..."
        return True

    def quality_model_availability_scanned(
        self,
        availability: QualityModelAvailability,
    ) -> None:
        """Refresh one menu record after an explicit user selection rescan."""

        current = {
            record.model_id: record
            for record in self.state.quality_model_availability
        }
        current[availability.model_id] = availability
        self.state.quality_model_availability = tuple(
            current[model_id]
            for model_id in QUALITY_MODEL_IDS
            if model_id in current
        )

    def tray_started(self) -> None:
        self.state.tray_available = True
        self.state.tray_status = "Available"

    def close_window_intent(self) -> WindowCloseAction:
        if self.state.quitting:
            self._reject("Window close ignored while the application is closing.")
            return "quit"
        if self.state.tray_available is True:
            self.state.window_shown = False
            self.state.status_note = (
                "Window hidden; Voice Muffin remains available in the tray."
            )
            return "hide"
        self.quit_intent()
        return "quit"

    def show_window_intent(self) -> bool:
        if self.state.quitting:
            return self._reject("Show window ignored while the application is closing.")
        self.state.window_shown = True
        self.state.status_note = "Voice Muffin window restored from the tray."
        return True

    def quit_intent(self) -> None:
        self.state.quitting = True
        if self.state.phase not in {"idle", "ready", "failed"}:
            self.state.phase = "stopping"
            self.state.engine_status = "Stopping"
        self.state.status_note = "Closing Voice Muffin..."

    # Friendly request-style aliases keep view and test callers readable.
    request_start = start_intent
    request_stop = stop_intent
    request_retry = retry_intent
    request_mic_toggle = mic_toggle_intent
    request_quit = quit_intent
    request_window_close = close_window_intent
    request_show_window = show_window_intent
    request_navigation = navigate_intent

    def apply(self, message: GuiMessage) -> PresenterState:
        self._track_startup_details(message)
        if isinstance(message, BootstrapStageMsg):
            self._apply_bootstrap_stage(message.progress)
        elif isinstance(message, BootstrapFailedMsg):
            self._apply_bootstrap_failure(message)
        elif isinstance(message, SessionReadyMsg):
            self._apply_session_ready(message.bundle_display)
        elif isinstance(message, SessionStoppedMsg):
            self._apply_session_stopped(message)
        elif isinstance(message, InputDeviceChangedMsg):
            self.state.status_note = message.error_text or message.note or "Input device selected."
            if message.error_text:
                self._append_activity(f"input_device error={message.error_text!r}")
            if message.note:
                self._append_activity(f"input_device note={message.note!r}")
        elif isinstance(message, QualityModelReloadPhaseMsg):
            self._apply_quality_model_reload_phase(message)
        elif isinstance(message, QualityModelReloadedMsg):
            self._apply_quality_model_reloaded(message)
        elif isinstance(message, EnvironmentApplyPhaseMsg):
            self._apply_environment_phase(message)
        elif isinstance(message, EnvironmentAppliedMsg):
            self._apply_environment_applied(message)
        elif isinstance(message, RuntimeEventMsg):
            self._apply_runtime_event(message.event)
        elif isinstance(message, ExplanationUpdatedMsg):
            self._apply_explanation_updated(message.record)
        elif isinstance(message, ExplanationWatchWarningMsg):
            self.state.log_warnings.append(message.text)
        elif isinstance(message, HotkeyDiagnosticsMsg):
            self.state.hotkey_status = message.text
            self.state.hotkey_shortcut = message.shortcut
            self.state.status_note = message.text
        elif isinstance(message, InternalErrorMsg):
            self.state.status_note = message.text
            self.state.worker_errors = (*self.state.worker_errors, message.text)
            self._append_activity(f"worker_error text={message.text!r}")
        elif isinstance(message, UpdateMsg):
            # Application checks never change the recognition status or its error banner.
            if not self.state.quitting:
                self.state.update = message
        elif isinstance(message, AccelerationMsg):
            if not self.state.acceleration or message.operation >= self.state.acceleration.operation:
                self.state.acceleration = message
                self.state.cuda_in_use = bool(message.active)
                if message.active:
                    self.state.quality_status = f"Whisper {message.active} — GPU"
                elif message.scope == "automatic":
                    self.state.quality_status = "Whisper Base — CPU"
                elif message.scope:
                    self.state.quality_status = "Fast recognition fallback"
        elif isinstance(message, CudaAvailabilityMsg):
            self.state.cuda = message.availability
        elif isinstance(message, StartupEvidenceMsg):
            pass  # Recorded by _track_startup_details above.
        elif isinstance(message, UsageStatsUpdatedMsg):
            self.state.usage_stats = message.stats
            if message.physical_status is not None:
                self.state.physical_key_status = message.physical_status
        elif isinstance(message, TrayIntentMsg):
            self._apply_tray_intent(message.intent)
        elif isinstance(message, TrayUnavailableMsg):
            self.state.tray_available = False
            self.state.tray_status = f"Unavailable: {message.reason}"
            self.state.status_note = (
                f"Tray icon unavailable: {message.reason}. "
                "Closing the window will exit."
            )
        return self.state

    reduce = apply

    def _enter_loading(self) -> None:
        self.state.phase = "loading"
        self.state.engine_status = "Loading"
        self.state.mic_state = None
        self.state.progress = None
        self.state.progress_fraction = 0.0
        self.state.status_note = "Loading the runtime in the background..."
        self.state.error_text = None
        self.state.failure_stage = None
        self.state.environment_ready = False
        self.state.stop_requested_while_starting = False
        self.state.stop_requested_while_loading = False
        self.state.start_requested_after_loading = False
        self.state.reload_target_model_id = None
        self.state.reload_phase = None
        self.state.context_status = None

    def _apply_bootstrap_stage(self, progress: BootstrapProgress) -> None:
        if self.state.phase not in {"loading", "starting"}:
            return
        self.state.progress = progress
        stage_index = BOOTSTRAP_STAGES.index(progress.stage)
        terminal = progress.status in {"completed", "failed", "skipped"}
        self.state.progress_fraction = (
            (stage_index + (1 if terminal else 0)) / len(BOOTSTRAP_STAGES)
        )
        detail = f": {progress.detail}" if progress.detail else ""
        self.state.status_note = (
            f"{progress.stage} {progress.status}{detail}"
        )
        if progress.stage == "model" and progress.status == "completed":
            # M101 defines config, packs, and model as the retained environment.
            self.state.environment_ready = True
        if progress.stage == "quality" and progress.status == "skipped":
            self.state.quality_status = progress.detail or "disabled"

    def _apply_bootstrap_failure(self, message: BootstrapFailedMsg) -> None:
        if self.state.phase == "stopping" or self.state.quitting:
            return
        self.state.phase = "failed"
        self.state.engine_status = "Failed"
        self.state.error_text = message.error_text
        self.state.failure_stage = message.stage
        self.state.start_requested_after_loading = False
        if self.state.reload_phase is not None:
            # A reload environment is not retained until its session is also ready.
            self.state.environment_ready = False
        self.state.status_note = (
            f"Startup failed at {message.stage}: {message.error_text}"
        )
        self.state.pack_diagnostics = message.pack_diagnostics
        self._append_activity(
            "worker_error "
            f"stage={message.stage} text={message.error_text!r}"
        )

    def _mic_hint(self) -> str:
        """Suggest only literal commands available in the current listening state."""
        state = self.state
        phrases = state.sleep_phrases if state.mic_state == "awake" else state.wake_phrases
        if not phrases or state.mic_state is None:
            return ""
        quoted = [f'"{phrase}"' for phrase in phrases[:3]]
        if len(quoted) == 1:
            return f"Say {quoted[0]}."
        return f"Say {', '.join(quoted[:-1])} or {quoted[-1]}."

    def _apply_session_ready(self, display: SessionDisplayInfo) -> None:
        if self.state.quitting or self.state.phase not in {"loading", "starting"}:
            return
        was_starting = self.state.phase == "starting"
        self.state.phase = "running" if was_starting else "ready"
        self.state.engine_status = "Running" if was_starting else "Ready"
        self.state.environment_ready = True
        self.state.progress_fraction = 1.0
        self.state.quality_status = display.quality_status
        self.state.quality_model_id = display.quality_model_id
        self.state.quality_model_availability = display.quality_model_availability
        self.state.cuda_in_use = display.cuda_in_use
        if display.quality_unavailable_detail:
            # A failed optional quality provider leaves the immediate Vosk lanes active.
            self.state.quality_status = (
                "Unavailable; dictation uses fast Vosk fallback. Details: "
                + display.quality_unavailable_detail
            )
        self.state.consumer_status = display.mixed_text_mode
        self.state.pack_diagnostics = display.pack_diagnostics
        self.state.sleep_phrases = display.sleep_phrases
        self.state.wake_phrases = display.wake_phrases
        self.state.context_status_stale_after_s = display.context_status_stale_after_s
        self.state.context_status_sampling = display.context_status_sampling
        self.state.error_text = None
        self.state.failure_stage = None
        self.state.stop_requested_while_starting = False
        self.state.stop_requested_while_loading = False
        if was_starting:
            self.state.mic_state = display.initial_mic_state
            # Keep the detailed engine line available in diagnostics mode.
            self.state.status_note = (
                "Engine running; recognition sources="
                + ",".join(display.recognition_sources)
                if self._show_home_diagnostics
                else self._mic_hint()
            )
        else:
            self.state.mic_state = None
            self.state.status_note = (
                "Runtime ready. Select ACTIVE to begin listening."
            )

    def _track_startup_details(self, message: GuiMessage) -> None:
        """Route records to the active details or to the attempt in progress."""

        details = self.state.startup_details
        if isinstance(message, QualityModelReloadPhaseMsg):
            if message.phase == "reloading":
                details.begin_attempt()
            elif details.collecting:
                # Restoration starts: the candidate did not take effect.
                details.fail_attempt()
        elif isinstance(message, QualityModelReloadedMsg):
            if message.restored:
                details.fail_attempt()
            else:
                details.commit_attempt()
        elif isinstance(message, EnvironmentApplyPhaseMsg):
            if message.phase == "validating" and not details.collecting:
                details.begin_attempt()
            elif message.phase == "restoring" and details.collecting:
                details.fail_attempt()
        elif isinstance(message, EnvironmentAppliedMsg):
            if message.outcome == "applied":
                details.commit_attempt()
            else:
                details.fail_attempt()
        elif isinstance(message, BootstrapFailedMsg) and details.collecting:
            details.fail_attempt()
        elif isinstance(message, BootstrapStageMsg) and message.progress.evidence:
            details.record(message.progress.evidence)
        elif isinstance(message, StartupEvidenceMsg):
            details.record(message.records)

    def _apply_quality_model_reload_phase(
        self,
        message: QualityModelReloadPhaseMsg,
    ) -> None:
        if self.state.quitting or self.state.phase != "loading":
            return
        self.state.reload_phase = message.phase
        self.state.reload_target_model_id = message.model_id
        self.state.progress = None
        self.state.progress_fraction = 0.0
        action = "Reloading" if message.phase == "reloading" else "Restoring"
        self.state.engine_status = action
        self.state.status_note = (
            f"{action} {quality_model_definition(message.model_id).display_name}..."
        )

    def _apply_quality_model_reloaded(
        self,
        message: QualityModelReloadedMsg,
    ) -> None:
        if self.state.quitting or self.state.phase != "loading":
            return
        should_resume = self.state.start_requested_after_loading
        self._apply_session_ready(message.bundle_display)
        self.state.start_requested_after_loading = should_resume
        self.state.reload_target_model_id = None
        self.state.reload_phase = None
        if message.restored:
            active_name = quality_model_definition(
                message.bundle_display.quality_model_id
            ).display_name
            self.state.status_note = (
                f"Could not switch quality models; restored {active_name}."
            )

    def _apply_environment_phase(self, message: EnvironmentApplyPhaseMsg) -> None:
        if not self.state.applying or self.state.quitting:
            return
        self.state.status_note = {
            "validating": "Checking the saved changes...",
            "draining": "Stopping the session to apply changes...",
            "applying": "Applying the saved changes...",
            "restoring": "Restoring the previous configuration...",
        }[message.phase]

    def _apply_environment_applied(self, message: EnvironmentAppliedMsg) -> None:
        if not self.state.applying:
            return
        self.state.applying = False
        if self.state.quitting:
            return
        if message.outcome == "rejected" or (message.more_settings and message.outcome == "applied"):
            # Rejections and shortcut-only saves can finish without a SessionReadyMsg.
            self.state.phase = "running" if message.running else "ready"
            self.state.engine_status = "Running" if message.running else "Ready"
            self.state.mic_state = message.mic_state if message.running else None
            self.state.progress_fraction = 1.0
        if message.outcome == "applied":
            hint = self._mic_hint() if message.more_settings else ""
            self.state.status_note = hint or "Saved changes are now active."
            return
        prefix = {
            "rejected": "Changes were not applied",
            "restored": "Changes could not be applied; the previous configuration is active",
            "failed": "Changes could not be applied and recognition is stopped",
        }[message.outcome]
        self.state.status_note = f"{prefix}: {message.error_text}"
        self._append_activity(
            f"environment_apply outcome={message.outcome} error={message.error_text!r}"
        )

    def _apply_session_stopped(self, message: SessionStoppedMsg) -> None:
        if not self.state.quitting:
            if self.state.stop_requested_while_loading:
                self.state.phase = "idle"
                self.state.engine_status = "Idle"
                self.state.environment_ready = False
            elif self.state.stop_requested_while_starting:
                self.state.phase = "idle"
                self.state.engine_status = "Idle"
            elif self.state.environment_ready:
                self.state.phase = "ready"
                self.state.engine_status = "Ready"
            else:
                self.state.phase = "idle"
                self.state.engine_status = "Idle"
        self.state.mic_state = None
        # The next status can only come from a new session, so clear it.
        self.state.context_status = None
        self.state.status_note = self._stopped_note(message)
        # Home shows plain words, so the exact teardown result is kept here.
        self._append_activity(f"session_stopped result={message.result_text!r}")
        self.state.worker_errors = message.worker_errors
        self.state.stop_requested_while_starting = False
        self.state.stop_requested_while_loading = False
        self.state.start_requested_after_loading = False
        for error in message.worker_errors:
            self._append_activity(f"worker_error text={error!r}")

    def _stopped_note(self, message: SessionStoppedMsg) -> str:
        """Say what OFF means for the user; teardown counters are for diagnostics."""

        if self._show_home_diagnostics:
            return message.result_text
        if self.state.quitting:
            return self.state.status_note  # Already says the app is closing.
        if message.worker_errors:
            return (
                "Voice Muffin is off after a problem. Select ACTIVE to try again, "
                "or restart Voice Muffin if that doesn't help."
            )
        return "Voice Muffin is off. Select ACTIVE to begin listening."

    def _apply_runtime_event(self, event: RuntimeEvent) -> None:
        if isinstance(event, MicStateChanged):
            self.state.mic_state = event.new_state
            self.state.status_note = self._mic_hint()
        elif isinstance(event, ContextStatusChanged):
            self._apply_context_status(event)
        line = _format_activity_event(event)
        if line is not None:
            self._append_activity(line)

    def tick(self, now: float | None = None) -> bool:
        """Re-evaluate age and staleness; True when the card or tray must repaint."""

        view = self.state.context_status
        if view is None:
            return False
        refreshed = self._refresh_context_status(view, now)
        if refreshed is view:
            return False
        self.state.context_status = refreshed
        return True

    def _apply_context_status(self, event: ContextStatusChanged) -> None:
        now = self._clock()
        current = self.state.context_status
        if event.source == "generation" and current is not None:
            # A generation notice carries no new evidence: keep every axis and
            # only mark the displayed evidence stale (decision 5).
            view = replace(current, generation_advanced=True)
        else:
            view = context_status_view(event, received_monotonic=now)
        self.state.context_status = self._refresh_context_status(view, now)

    def _refresh_context_status(
        self,
        view: ContextStatusView,
        now: float | None,
    ) -> ContextStatusView:
        if now is None:
            now = self._clock()
        elapsed = max(0.0, now - view.anchor_monotonic)
        # Age-based staleness only applies while nothing refreshes the status
        # between utterances; with M123 sampling on, only a generation notice
        # can make it stale.
        stale = view.generation_advanced or (
            not self.state.context_status_sampling
            and elapsed > self.state.context_status_stale_after_s
        )
        freshness: Freshness = (
            "stale"
            if stale
            else "fresh"
            if self.state.context_status_sampling
            else "sampling_off"
        )
        age_s = int(elapsed)
        # The tray needs timely staleness even on Home, but most 50 ms ticks
        # don't change the age or any other displayed value.
        if age_s == view.age_s and stale == view.stale and freshness == view.freshness:
            return view
        return replace(
            view,
            age_s=age_s,
            stale=stale,
            freshness=freshness,
        )

    def _apply_explanation_updated(self, record: GuiLogRecord) -> None:
        if not record_is_meaningful(record):
            return
        key = record.stable_key
        existing_index = next(
            (
                index
                for index, existing in enumerate(self.state.log_records)
                if existing.stable_key == key
            ),
            None,
        )
        if existing_index is not None:
            existing = self.state.log_records[existing_index]
            if (
                record.revision <= existing.revision
                or record.ordinal != existing.ordinal
            ):
                return
            records = list(self.state.log_records)
            records[existing_index] = record
            self.state.log_records = tuple(records)
            return
        if key in self._seen_log_keys:
            # A late revision cannot resurrect a card already outside the fixed view.
            return
        self._seen_log_keys.add(key)
        records = sorted(
            (*self.state.log_records, record),
            key=lambda candidate: candidate.ordinal,
            reverse=True,
        )
        self.state.log_records = tuple(records[:LOG_CARD_LIMIT])

    def _append_activity(self, line: str) -> None:
        self.state.activity.append(line)

    def _apply_tray_intent(self, intent: TrayIntent) -> None:
        if intent == TrayIntent.SHOW_WINDOW:
            self.show_window_intent()
        elif intent == TrayIntent.MIC_TOGGLE:
            self.mic_toggle_intent()
        elif intent == TrayIntent.QUIT:
            self.quit_intent()
        else:
            raise ValueError(f"unknown tray intent: {intent!r}")

    def _reject(self, note: str) -> bool:
        self.state.status_note = note
        return False


def _format_activity_event(event: RuntimeEvent) -> str | None:
    if isinstance(event, MicStateChanged):
        return (
            f"mic_state origin={event.origin} old_state={event.old_state} "
            f"new_state={event.new_state} utterance_id={event.utterance_id!r}"
        )
    if isinstance(event, UtteranceOutcome):
        return (
            f"utterance_outcome utterance_id={event.utterance_id!r} "
            f"status={event.status} stage={event.terminal_stage or '-'} "
            f"reason={event.primary_failure_reason or '-'} text={event.text!r} "
            f"text_length={event.text_length} "
            f"text_classes={event.text_character_classes or '-'}"
        )
    if isinstance(event, MixedTextConsumed):
        return (
            f"mixed_text status={event.status} committed={event.committed} "
            f"consumed={event.consumed} consumer={event.consumer_id} "
            f"utterance_id={event.utterance_id!r}"
        )
    if isinstance(event, ContextStatusChanged):
        status = event.status
        return (
            f"context_status source={event.source} "
            f"target={status.target}/{status.target_reason} "
            f"text={status.text}/{status.text_reason} "
            f"continuity={status.continuity}/{status.continuity_reason} "
            f"app={event.app_name or '-'} utterance_id={event.utterance_id!r}"
        )
    return None


def derive_tray_state(state: PresenterState) -> TrayState:
    """Map presenter state to the complete M104 tray-state vocabulary."""

    if state.phase == "running":
        if state.mic_state == "awake":
            return TrayState.AWAKE
        if state.mic_state == "asleep":
            return TrayState.ASLEEP
        raise ValueError("running presenter state requires a microphone state")
    if state.phase in {
        "idle",
        "loading",
        "ready",
        "starting",
        "stopping",
        "failed",
    }:
        return TrayState.OFF
    # Keep additions to EnginePhase visible here instead of silently showing off.
    raise ValueError(f"unknown engine phase: {state.phase!r}")


def derive_tray_presentation(state: PresenterState) -> TrayPresentation:
    """Combine microphone and context status for the tray icon and tooltip."""

    mic = derive_tray_state(state)
    view = state.context_status
    if view is None:
        return TrayPresentation(mic)
    return TrayPresentation(
        mic,
        target_blocked=view.target == "noneditable",
        dot=view.dot,
        stale=view.stale,
    )


__all__ = [
    "ACTIVITY_LIMIT",
    "ApplicationsPublishedMsg",
    "AuthoringResultMsg",
    "BootstrapFailedMsg",
    "BootstrapStageMsg",
    "ContextStatusView",
    "EnginePhase",
    "EnvironmentAppliedMsg",
    "EnvironmentApplyPhaseMsg",
    "ExplanationUpdatedMsg",
    "ExplanationWatchWarningMsg",
    "GuiMessage",
    "GuiPage",
    "HotkeyDiagnosticsMsg",
    "InternalErrorMsg",
    "LexiconPublishedMsg",
    "Presenter",
    "PresenterState",
    "QualityModelReloadPhaseMsg",
    "QualityModelReloadedMsg",
    "RetryAction",
    "RuntimeEventMsg",
    "SessionDisplayInfo",
    "SessionReadyMsg",
    "SessionStoppedMsg",
    "StartupEvidenceMsg",
    "TrayIntent",
    "TrayIntentMsg",
    "TrayPresentation",
    "TrayState",
    "TrayUnavailableMsg",
    "WindowCloseAction",
    "context_status_view",
    "derive_tray_presentation",
    "derive_tray_state",
]
