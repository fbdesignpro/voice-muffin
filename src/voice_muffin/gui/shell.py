# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import os
import queue
import sys
import threading
import time
import traceback
import uuid
import webbrowser
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from tkinter import TclError
from types import TracebackType
from typing import TYPE_CHECKING, Any, Literal, NoReturn, Protocol, TypeAlias

import customtkinter as ctk

from voice_muffin.audio.devices import device_labels
from voice_muffin.commands.model import MicState
from voice_muffin.core.config import PathPolicy
from voice_muffin.core.model_paths import ModelSearchRoots
from voice_muffin.core.quality_models import (
    QUALITY_MODELS,
    QualityModelId,
    inspect_quality_model,
    quality_model_definition,
)
from voice_muffin.core.startup_evidence import EvidenceRecord
from voice_muffin.core.updates import Unavailable, UpdateOffer, UpdateService
from voice_muffin.recognition.cuda_runtime import probe_cuda_acceleration
from voice_muffin.release_identity import COPYRIGHT
from voice_muffin.runtime.bootstrap import EnvironmentOptions, SessionOptions
from voice_muffin.runtime.events import (
    ContextStatusChanged,
    MixedTextConsumed,
    RuntimeEvent,
    UtteranceRecognized,
)

from . import messagebox
from .applications.presenter import ApplicationsPresenter
from .applications.window import ApplicationsWindow
from .assets import REFERENCE_SHEET_PATH, locate_gui_asset, set_window_icon
from .build_info import display_version, packaged_build_date
from .buttons import PillButton
from .cards import Card, CardHeading
from .commands.presenter import CommandsPresenter
from .commands.window import CommandsWindow
from .dialogs import PAD, CardDialog
from .error_reporting import (
    open_file,
    open_folder,
    open_gui_log_folder,
    print_gui_notice,
    write_gui_error,
    write_gui_font_diagnostic,
    write_microphone_diagnostic,
)
from .flat_widgets import DottedPaper, LogoMark, PaperScrollableFrame, follow_width
from .fonts import heading_font, initialize_gui_fonts
from .garbage import TkGarbageCollector, manual_collection
from .key_stats_worker import PHYSICAL_KEY_STATS_ENABLED, KeyStatsWorker
from .layout import GuiLayout, LayoutOptionMenu, LayoutScrollableFrame
from .log_card import LogCardView
from .logs import (
    GUI_EXPLANATION_RETENTION_FLOOR,
    GuiLogKey,
    GuiLogRecord,
    GuiPage,
    LogCopyController,
    logs_window_size,
)
from .manager.presenter import ManagerPresenter
from .manager.window import ManagerWindow
from .microphone import MicrophoneWorker
from .microphone_card import MicrophoneCard
from .model_config import (
    MoreSettings,
    PreparedSettingsChange,
    prepare_more_settings,
    prepare_quality_model_change,
)
from .monitor import fitted_geometry, kept_geometry, minimum_size, work_area
from .plain_widgets import PlainLabel
from .preferences import WELCOME_LIMIT, load_gui_preferences, save_gui_preferences
from .presenter import (
    ApplicationsPublishedMsg,
    AuthoringResultMsg,
    BootstrapFailedMsg,
    BootstrapStageMsg,
    EnvironmentAppliedMsg,
    ExplanationUpdatedMsg,
    ExplanationWatchWarningMsg,
    GuiMessage,
    InputDeviceChangedMsg,
    InternalErrorMsg,
    LexiconPublishedMsg,
    Presenter,
    QualityModelReloadedMsg,
    QualityModelReloadPhaseMsg,
    RuntimeEventMsg,
    SessionReadyMsg,
    SessionStoppedMsg,
    ShutdownResultMsg,
    StartupEvidenceMsg,
    TrayIntentMsg,
    TrayUnavailableMsg,
    UpdateMsg,
    UsageStatsUpdatedMsg,
)
from .run_diagnostics import GuiRunDiagnostics
from .startup_surface import (
    MainDisplayFailed,
    MainDisplaySucceeded,
    QuitStarted,
    ReloadCompleted,
    ReloadStarted,
    RetryDisplayRequested,
    ShowRequested,
    ShutdownCompleted,
    ShutdownDeadlineElapsed,
    SplashDeadlineElapsed,
    StartupFailed,
    StartupReady,
    StartupSurfaceAction,
    StartupSurfaceController,
    StartupSurfaceEvent,
    SurfaceTarget,
)
from .startup_timing import (
    DEFAULT_STARTUP_TARGET_SECONDS,
    load_startup_timing_history,
    save_startup_timing_history,
)
from .status_diagram import StatusDiagram, StatusNode, status_view
from .text_fields import TextBox
from .theme import (
    CARD_INSET,
    CARD_SHADOW,
    DANGER,
    DANGER_TEXT,
    DIM,
    FEEDBACK_FILL,
    FIELD_RADIUS,
    GUTTER,
    INK,
    ISLAND_PAD,
    LIST_EDGE,
    OUTER_PAD,
    PAPER,
    STATUS_BG,
    STATUS_TEXT,
    SURFACE,
    TAN,
    WARNING,
    checkbox_options,
    display_font,
    install_ctk_theme,
    meter_options,
    option_menu_options,
    scrollbar_options,
)
from .title_bar import (
    CAPTION_BUTTONS,
    CaptionButton,
    CloseTip,
    TitleBar,
    WindowCaption,
    window_caption,
)
from .tray import PystrayTrayIcon, TrayIcon, TrayIntent, TrayStatusPublisher
from .update_panel import UpdatePanel
from .usage_stats import UsageStatsRecorder
from .usage_table import UsageStatsTable
from .welcome import WelcomeDialog
from .workers import GuiWorkers

if TYPE_CHECKING:
    from voice_muffin.platform.windows.installed_uninstall import UninstallIntent
    from voice_muffin.platform.windows.window_resize import WindowResizeObserver

_PUMP_INTERVAL_MS = 50
_PUMP_RECOVERY_INTERVAL_MS = 1_000
_PUMP_MESSAGE_LIMIT = 200
_SPLASH_DELAY_MS = 150
_SHUTDOWN_DEADLINE_MS = 7_000
_SPLASH_WIDTH = 600
_SPLASH_COMPACT_HEIGHT = 124
_SPLASH_CLOSING_HEIGHT = 220
_SPLASH_DIAGNOSTIC_HEIGHT = 440
_SHUTDOWN_TIMEOUT_DIAGNOSTIC = (
    "voice_muffin_shutdown_timeout timeout_seconds=7 "
    "action=force_exit exit_code=1"
)

_GRID_WORKER_PERSISTENT_FAILURE_PREFIXES = (
    "adapter start/reset failed:",
    "adapter abort/reset failed:",
    "recognition worker failed:",
    "recognition worker is quarantined",
    "required recognition source grid_label is disabled",
)
# One transient decoder miss should not churn the full recognition service.
_COMMAND_WORKER_FAILURE_THRESHOLD = 2
_COMMAND_WORKER_PROBLEM_STATUSES = frozenset(
    {
        "deadline_exceeded",
        "disabled",
        "overflow",
        "recognizer_error",
        "source_overloaded",
        "stopped",
    }
)


def _grid_worker_unavailable_detail(event: RuntimeEvent) -> str | None:
    """Return evidence only for failures that make the Grid lane unusable."""

    if not isinstance(event, UtteranceRecognized) or event.source != "grid_label":
        return None
    if event.status == "success":
        return None
    source_disabled = (
        "grid_label" in event.configured_sources
        and "grid_label" not in event.enabled_sources
    )
    detail = event.detail or ""
    worker_quarantined = event.status == "recognizer_error" and detail.startswith(
        _GRID_WORKER_PERSISTENT_FAILURE_PREFIXES
    )
    if not source_disabled and not worker_quarantined:
        return None
    return detail or f"grid_label recognition ended with status={event.status}"


def _command_worker_problem_detail(event: RuntimeEvent) -> str | None:
    """Return evidence that the command-optimized lane needs recovery."""

    if not isinstance(event, UtteranceRecognized):
        return None
    source_disabled = (
        "command_bias" in event.configured_sources
        and "command_bias" not in event.enabled_sources
    )
    if (
        source_disabled
        and event.routing_mode == "normal"
        and event.source in {"general", "command_bias"}
    ):
        return event.detail or (
            "command_bias recognition is configured but disabled after an "
            "earlier finalization deadline miss"
        )
    if (
        event.source == "command_bias"
        and event.status in _COMMAND_WORKER_PROBLEM_STATUSES
    ):
        return event.detail or (
            f"command_bias recognition ended with status={event.status}"
        )
    return None


def _command_worker_completed_normally(event: RuntimeEvent) -> bool:
    return (
        isinstance(event, UtteranceRecognized)
        and event.source == "command_bias"
        and event.status in {"success", "no_speech", "no_text"}
    )


def _modifier_state_recovery_detail(event: RuntimeEvent) -> str | None:
    """Return the retained-controller evidence that requires a fresh backend."""

    if (
        not isinstance(event, MixedTextConsumed)
        or event.failure_code != "modifiers_not_neutral"
    ):
        return None
    return event.text_delivery_details or event.details or event.failure_code


def _text_delivery_completed_normally(event: RuntimeEvent) -> bool:
    return (
        isinstance(event, MixedTextConsumed)
        and event.committed
        and event.platform_text_effects_executed > 0
    )


# CustomTkinter repaints a widget's whole canvas on every ``configure`` call for
# colors, border width, and state, whether or not the value changed. Rendering
# is therefore diffed against this sentinel-backed cache; without it the 50 ms
# pump repaints the window twenty times a second and the result reads as
# constant flicker.
_UNSET: object = object()
_GRIDDED = "__gridded__"

_LABEL_TEXT_COLOR = tuple(ctk.ThemeManager.theme["CTkLabel"]["text_color"])
# Dimmed context-card text for a stale status; an authored preference.
_STALE_TEXT_COLOR = ("#64748b", "#94a3b8")
# CTkLabel defaults to a 28 px box, which leaves a blank band under every
# single-line HOME row; wrapped values still grow past this minimum.
_COMPACT_LINE_HEIGHT = 20
# Home's Status column keeps the status diagram's own width, so EXIT never
# drifts away from ACTIVE; Audio and Settings share the rest 4:3.
_HOME_COLUMN_WEIGHTS = (0, 4, 3)
# Below this page width the islands stack, where the audio controls and the
# settings notes beside the fixed Status column would grow too narrow.
_HOME_STACK_WIDTH = 1040
# Keep room for a two-line GPU note at normal scaling without moving the stats.
_HOME_SIZE = (1080, 712)
_HOME_BUTTONS: tuple[CaptionButton, ...] = ("minimize", "close")
# Model and language selection is an upcoming feature: the menu is shown
# disabled while the transactional reload behind it stays wired for later.
_MODEL_SELECTION_ENABLED = False


NavigationItem: TypeAlias = GuiPage | Literal["vocabulary", "commands", "applications"]
_MANUAL_URL = "https://fbdesignpro.github.io/voice-muffin/"
_DISCORD_URL = "https://discord.gg/fbg5M6WEUu"


class _StartupSplash(ctk.CTkToplevel):
    # The splash draws its own caption. CTk otherwise runs a nested update()
    # to recolor the native one, including from a timer during shutdown.
    _deactivate_windows_window_header_manipulation = True


class _SplashWindowAdapter(Protocol):
    def title(self, text: str) -> object: ...

    def geometry(self, geometry: str) -> object: ...

    def resizable(self, width: bool, height: bool) -> object: ...

    def protocol(self, name: str, callback: Callable[[], None]) -> object: ...


class _PackableAdapter(Protocol):
    def pack(self, **kwargs: object) -> object: ...


class _TkClipboardAdapter:
    def __init__(self, owner: VoiceMuffinShell) -> None:
        self._owner = owner

    def copy_text(self, text: str) -> None:
        self._owner.clipboard_clear()
        self._owner.clipboard_append(text)
        self._owner.update_idletasks()


class _TkSchedulerAdapter:
    def __init__(self, owner: VoiceMuffinShell) -> None:
        self._owner = owner

    def call_later(self, delay_ms: int, callback: Callable[[], None]) -> object:
        return self._owner.after(delay_ms, callback)

    def cancel(self, handle: object) -> None:
        self._owner.after_cancel(str(handle))


def _configure_startup_splash(
    window: _SplashWindowAdapter,
    on_close: Callable[[], None],
) -> None:
    """Configure only standard window-manager behavior for the splash."""

    window.title("Voice Muffin — Starting")
    window.geometry(f"{_SPLASH_WIDTH}x{_SPLASH_COMPACT_HEIGHT}")
    window.resizable(False, False)
    window.protocol("WM_DELETE_WINDOW", on_close)


def _install_full_bleed_frame(frame: _PackableAdapter) -> None:
    frame.pack(fill="both", expand=True)


def _preload_uia_definitions() -> str | None:
    """Import comtypes and the UIA definitions on the interpreter main thread.

    ComtypesLoader refuses the first comtypes import off the main thread, and
    GuiWorkers builds the platform backend on worker threads; without this
    main-thread preload every live focus capture degrades to
    ``focus_owner_unavailable``. Returns a diagnostic when rich UIA capture
    will be unavailable, and ``None`` on success or on non-Windows platforms.
    """

    if sys.platform != "win32":
        return None
    from voice_muffin.platform.windows.uia import ComtypesLoader

    result = ComtypesLoader().preload()
    if result.available:
        return None
    return result.diagnostic or "uia_preload_unavailable"


def _exception_text(exc: BaseException) -> str:
    detail = " ".join(str(exc).split())
    return f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__


class VoiceMuffinShell(ctk.CTk):
    """Main window, standard startup splash, and optional tray shell."""

    # We draw the Windows caption. CTk's native recoloring calls update(), which
    # can dispatch a queued shutdown and then access the destroyed root.
    _deactivate_windows_window_header_manipulation = True
    _diagnostics: GuiRunDiagnostics | None = None
    # Set by launch(): NVIDIA acceleration through the separate decoder program.
    _acceleration_enabled = False

    def __init__(
        self,
        *,
        config_path: Path,
        live: bool = True,
        tray_icon: TrayIcon | None = None,
        preferences_path: Path | None = None,
        show_home_diagnostics: bool = False,
        diagnostics: GuiRunDiagnostics | None = None,
        settings_path: Path | None = None,
        model_roots: ModelSearchRoots | None = None,
        path_policy: PathPolicy | None = None,
        updates: UpdateService | Unavailable | None = None,
        acceleration: bool = False,
    ) -> None:
        self._diagnostics = diagnostics
        self._acceleration_enabled = acceleration
        # Before any widget: CTk reads its theme as each one is created.
        install_ctk_theme()
        super().__init__()
        # The HOME engine status card and running note are hidden for
        # now at the user's request; --show-home-diagnostics brings them back for testing.
        self._show_home_diagnostics = show_home_diagnostics
        # Nothing should map until the splash gate or a successful handoff wins.
        self.withdraw()
        set_window_icon(self)
        # Register the shipped faces before any CTkFont or native widget is created.
        self._initialize_fonts()
        self._tk_thread_id = threading.get_ident()
        self._messages: queue.Queue[GuiMessage] = queue.Queue()
        self._config_path = config_path
        self._preferences_path = preferences_path
        preferences = load_gui_preferences(preferences_path)
        self._preferences = preferences
        self._welcome_scheduled = False
        self._welcome_window: WelcomeDialog | None = None
        self._microphone = MicrophoneWorker(
            preferences.selected_input_device, preferences.input_volume_targets,
            selected_name=preferences.selected_input_device_name,
            watch=preferences.watch_input_volume, meter=preferences.show_input_level,
            diagnostic_sink=write_microphone_diagnostic,
        )
        self._manager: ManagerWindow | None = None
        # Outlives the manager window: a dismissed notice stays dismissed.
        self._manager_dismissed: set[str] = set()
        self._applications_manager: ApplicationsWindow | None = None
        self._applications_dismissed: set[str] = set()
        self._commands_manager: CommandsWindow | None = None
        self._commands_dismissed: set[str] = set()
        self._microphone_save_after: str | None = None
        self._microphone_revision = -1
        self._rendered_microphone_key: tuple[object, ...] | None = None
        self._input_transition = False
        self._presenter = Presenter(
            auto_start=preferences.auto_start, show_home_diagnostics=show_home_diagnostics,
        )
        if updates is not None:
            self._updates = UpdatePanel(self, updates)
        self._restart_offer: UpdateOffer | None = None
        self._usage_stats_recorder = UsageStatsRecorder.load(defer_saves=True)
        self._presenter.apply(UsageStatsUpdatedMsg(self._usage_stats_recorder.stats))
        self._key_stats_worker = KeyStatsWorker(self._usage_stats_recorder, self._messages.put)
        self._key_stats_worker.start()
        self._workers = GuiWorkers(
            self._messages,
            # The personal overlay, model roots and path policy decided at
            # launch (M138 P7); no lower layer infers them.
            EnvironmentOptions(
                config_path=config_path,
                settings_path=settings_path,
                model_roots=model_roots,
                path_policy=path_policy,
                cuda_through_decoder=acceleration,
            ),
            SessionOptions(
                live=live,
                key_down_observer=self._usage_stats_recorder.record_voice_muffin_keys,
                hook_source_factory=(
                    self._key_stats_worker.monitor.acquire if PHYSICAL_KEY_STATS_ENABLED else None
                ),
                explanation_retention_floor=(
                    GUI_EXPLANATION_RETENTION_FLOOR
                ),
            ),
            runtime_event_observer=self._observe_usage_event,
            runtime_event_log=diagnostics.observe if diagnostics is not None else None,
            microphone=self._microphone,
            # The acceleration panel runs its own probe in the decoder program.
            cuda_probe=None if acceleration else probe_cuda_acceleration,
        )
        self._tray = TrayStatusPublisher(tray_icon or PystrayTrayIcon())
        self._surface_controller = StartupSurfaceController()
        self._startup_timing_history = load_startup_timing_history()
        self._startup_started_monotonic: float | None = None
        self._timing_model_id: QualityModelId | None = None
        self._reload_resume_mic_state: MicState | None = None
        self._grid_recovery_active = False
        self._grid_recovery_restart_used = False
        self._grid_recovery_alerted = False
        self._command_recovery_active = False
        self._command_recovery_restart_used = False
        self._command_recovery_alerted = False
        self._command_problem_streak = 0
        self._command_problem_utterance_id: str | None = None
        self._modifier_recovery_active = False
        self._modifier_recovery_restart_used = False
        self._modifier_recovery_alerted = False
        self._closing = False
        self._main_visible = False
        self._pump_after_id: str | None = None
        self._pump_stopped = False
        self._render_pending = False
        self._splash_after_id: str | None = None
        self._shutdown_after_id: str | None = None
        self._shutdown_surface: SurfaceTarget | None = None
        self._force_exit_available = False
        self._live = live
        self._uia_preload_attempted = False
        self._rendered_page: GuiPage | None = None
        self._applied_options: dict[Any, dict[str, object]] = {}
        self._rendered_log_revisions: dict[GuiLogKey, int] = {}
        self._rendered_log_rows: dict[GuiLogKey, int] = {}
        self._rendered_splash_diagnostics: str | None = None
        self._model_menu_labels: dict[str, QualityModelId] = {}
        self._rendered_model_menu_value: str | None = None
        self._log_cards: dict[GuiLogKey, LogCardView] = {}
        self._log_feedback: dict[GuiLogKey, str] = {}
        self._copy_controller = LogCopyController(
            _TkClipboardAdapter(self),
            _TkSchedulerAdapter(self),
            self._set_copy_feedback,
        )

        self._splash: ctk.CTkToplevel | None = None
        self._splash_unavailable_error: str | None = None
        self._splash_title_label: ctk.CTkLabel | None = None
        self._splash_progress_bar: ctk.CTkProgressBar | None = None
        self._splash_details: ctk.CTkFrame | None = None
        self._splash_stage_label: ctk.CTkLabel | None = None
        self._splash_detail_label: ctk.CTkLabel | None = None
        self._splash_diagnostics: ctk.CTkTextbox | None = None
        self._splash_retry_button: PillButton | None = None
        self._splash_quit_button: PillButton | None = None
        self._splash_force_exit_button: PillButton | None = None
        self._splash_microphone: ctk.CTkFrame | None = None
        self._splash_microphone_menu: LayoutOptionMenu | None = None
        self._splash_microphone_use: PillButton | None = None
        self._splash_microphone_refresh: PillButton | None = None
        self._splash_microphone_labels: dict[str, str] = {}
        self._splash_caption: WindowCaption | None = None

        self.title("Voice Muffin")
        self.resizable(False, False)
        self._home_area = work_area(self)
        self.minsize(*minimum_size((620, 520), self._home_area))
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.grid_columnconfigure(0, weight=1)
        # Rows: title bar (Windows only), navigation island, page, error banner.
        self.grid_rowconfigure(2, weight=1)

        self._build_controls()
        # The custom caption turns native frame pixels into client space on Windows.
        self.geometry(fitted_geometry(*_HOME_SIZE, self._home_area))
        self.bind("<Configure>", self._request_monitor_fit, add="+")
        self._start_tray()
        self._render()
        self._splash_after_id = self.after(
            _SPLASH_DELAY_MS,
            self._on_splash_deadline,
        )
        # The former paint delay is unnecessary while both surfaces are hidden.
        self.after_idle(self._begin_bootstrap)
        self._pump_after_id = self.after(_PUMP_INTERVAL_MS, self._pump_messages)

    def _monitor_scale_pending(self) -> bool:
        """Windows can resize the client before CTk polls the destination monitor."""
        if sys.platform != "win32":
            return False
        tracker = ctk.ScalingTracker
        monitor_scale = tracker.get_window_dpi_scaling(self) * tracker.window_scaling
        return bool(monitor_scale != self._get_window_scaling())

    def _update_dimensions_event(self, event: Any = None) -> None:
        """Keep the last logical client size until CTk catches up with a monitor move."""
        # The toplevel binding also receives each child's Configure events.
        if event is not None and event.widget is not self:
            return
        # Dividing destination bounds by the old DPI would scale the window twice.
        if not self._monitor_scale_pending():
            super()._update_dimensions_event(event)

    # Match CTk's geometry() rounding both ways. Its resize callbacks otherwise
    # truncate fractional pixels on every trip between monitors.
    def _apply_window_scaling(self, value: float) -> int:
        return round(value * self._get_window_scaling())

    def _reverse_window_scaling(self, scaled_value: float) -> int:
        return round(scaled_value / self._get_window_scaling())

    def _initialize_fonts(self) -> None:
        try:
            evidence = initialize_gui_fonts(self)
        except (OSError, RuntimeError, TclError) as exc:
            # Missing or mismatched fonts must be diagnosable but not prevent startup.
            line = f"gui_fonts_fallback: {type(exc).__name__}: {exc}"
        else:
            line = (
                f"gui_fonts_loaded: {evidence!r}" if evidence
                else f"gui_fonts_platform_default: platform={sys.platform}"
            )
        print_gui_notice(line)
        try:
            write_gui_font_diagnostic(line)
        except OSError as exc:
            print_gui_notice(f"gui_font_diagnostic_write_failed: {exc}")

    def _build_controls(self) -> None:
        self._layout = GuiLayout(self)
        self._resize_observer: WindowResizeObserver | None = None
        self._resize_observer_failed = False
        self.bind("<Map>", self._verify_resize_observer, add="+")
        self.bind("<Unmap>", self._layout_unmapped, add="+")
        self.configure(fg_color=PAPER)
        # Window-wide dotted paper under the cards; pages paint matching paper.
        self._backdrop = DottedPaper(self)
        # Under every row but the title bar's: a click on the caption passes
        # through the strip to Windows, and a sibling beneath it would take it.
        self._backdrop.grid(row=1, column=0, rowspan=3, sticky="nsew")
        self._backdrop.send_to_back()
        # Replaces the native caption on Windows; elsewhere the platform's stays.
        self._caption: WindowCaption | None = window_caption(
            self, title="Voice Muffin", on_close=self._on_close, report=self._report_caption,
            buttons=_HOME_BUTTONS, close_tooltip=self._close_tip,
        )
        if self._caption is not None:
            self._caption.title_bar.grid(row=0, column=0, sticky="ew")

        self._home_page = PaperScrollableFrame(self, layout=self._layout)
        header = Card(self)
        header.grid(row=1, column=0, padx=OUTER_PAD, pady=(OUTER_PAD, 0), sticky="ew")
        header.grid_columnconfigure(2, weight=1)
        # Lift the mark by half the shadow to centre it on the cream face.
        lift = CARD_SHADOW / 2
        LogoMark(header, size=48).grid(
            row=0, column=0, rowspan=2, padx=(12, 10), pady=(8 - lift, 8 + lift),
        )
        wordmark = PlainLabel(
            header, text="Voice Muffin", font=display_font(20),
            text_color=INK, anchor="sw", height=26,
        )
        wordmark.grid(row=0, column=1, pady=(10, 0), sticky="sw")
        version = PlainLabel(
            header, text=display_version(), font=ctk.CTkFont(size=11),
            text_color=DIM, anchor="nw", height=16,
        )
        version.grid(row=1, column=1, pady=(0, 10), sticky="nw")

        if "_updates" in self.__dict__:
            self._updates.build_indicator(header)

        self._nav_buttons: dict[NavigationItem, PillButton] = {}
        navigation_items: tuple[tuple[NavigationItem, str], ...] = (
            ("home", "Home"),
            ("vocabulary", "Vocabulary"),
            ("commands", "Commands"),
            ("applications", "Applications"),
            ("debug", "Debug"),
        )
        navigation_font = heading_font(13)
        last = len(navigation_items) - 1
        for index, (page, title) in enumerate(navigation_items):
            button = PillButton(
                header,
                text=title,
                font=navigation_font,
                width=32,
                height=32,
                inset=12,
                subdued=page == "debug",
                command=partial(self._on_navigate, page),
            )
            # Tabs sit at the far right of the bar, after the weighted spacer column.
            button.grid(
                row=0, column=3 + index, rowspan=2,
                padx=(0, ISLAND_PAD if index == last else 2),
            )
            self._nav_buttons[page] = button

        # Keep room for the update notice on narrow windows.
        def fit_header(event: Any) -> None:
            if event.width < header._apply_widget_scaling(740):
                wordmark.grid_remove()
                version.grid_remove()
            elif not wordmark.winfo_manager():
                wordmark.grid()
                version.grid()

        header.bind("<Configure>", fit_header, add="+")

        self._debug_page = DottedPaper(self)
        # Navigation maps each page with its full layout when it becomes active.
        self._build_home_page()
        self._build_debug_page()
        # PlainLabel rescales hidden rows without remapping two empty banners.
        self._gui_error_label = PlainLabel(
            self,
            text="",
            text_color=DANGER,
            anchor="w",
            justify="left",
            wraplength=850,
        )
        self._gui_error_label.grid(row=3, column=0, padx=16, pady=4, sticky="ew")
        self._gui_error_label.grid_remove()
        # On every page while the personal settings file is being ignored (M138).
        self._settings_warning_label = PlainLabel(
            self,
            text="",
            text_color=WARNING,
            anchor="w",
            justify="left",
            wraplength=850,
        )
        self._settings_warning_label.grid(row=4, column=0, padx=16, pady=4, sticky="ew")
        self._settings_warning_label.grid_remove()
        self._startup_details_window: ctk.CTkToplevel | None = None
        self._startup_details_text: ctk.CTkTextbox | None = None
        self._rendered_startup_details: int | None = None
        # The decorated window exists already (CTk withdraws and updates while
        # constructing), so the caption is replaced before the window first shows.
        self._install_custom_frame()

    def _install_custom_frame(self) -> None:
        caption = self.__dict__.get("_caption")
        if caption is not None:
            caption.install()

    def _report_caption(self, exc: BaseException, context: str) -> None:
        self._report_gui_exception(type(exc), exc, exc.__traceback__, context=context)

    def _build_home_page(self) -> None:
        content = self._home_page.content
        self._home_stacked: bool | None = None

        status = self._status_island = Card(content)
        status.grid_columnconfigure(0, weight=1)
        # The spare height of a tall row goes above Force Exit, pinning it to the bottom.
        status.grid_rowconfigure(2, weight=1)
        self._status_title = CardHeading(
            status, "STATUS: IDLE", "status", STATUS_BG, STATUS_TEXT,
        )
        self._status_diagram = StatusDiagram(
            status, on_select=self._on_status_node, on_exit=self._begin_shutdown,
        )
        self._status_diagram.grid(row=1, column=0, padx=ISLAND_PAD, pady=(10, 4), sticky="w")
        self._note_label = PlainLabel(
            status,
            text="",
            height=16,
            font=ctk.CTkFont(size=11),
            text_color=DIM,
            anchor="nw",
            justify="left",
            wraplength=200,
        )
        self._note_label.grid(row=2, column=0, padx=ISLAND_PAD, pady=(0, ISLAND_PAD), sticky="new")
        follow_width(status, (self._note_label,), inset=2 * ISLAND_PAD)
        # EXIT is a box in the diagram; this appears only while a shutdown hangs.
        self._main_force_exit_button = PillButton(
            status, text="Force Exit", command=self._force_exit, role="danger", height=28,
        )
        self._main_force_exit_button.grid(
            row=3, column=0, padx=ISLAND_PAD, pady=(0, ISLAND_PAD), sticky="w",
        )
        self._main_force_exit_button.grid_remove()

        self._build_model_island(content)

        self._microphone_card = MicrophoneCard(
            content,
            watch=self._preferences.watch_input_volume,
            meter=self._preferences.show_input_level,
            on_select=self._on_input_selected,
            on_refresh=self._on_input_refresh,
            on_volume=self._on_input_volume,
            on_watch=self._on_watch_option,
        )

        settings = self._settings_island = Card(content)
        settings.grid_columnconfigure(0, weight=1)
        CardHeading(settings, "Settings", "settings", TAN)
        self._topmost_checkbox = ctk.CTkCheckBox(
            settings,
            text="Always on top",
            command=self._on_topmost,
            **checkbox_options(),
        )
        self._topmost_checkbox.grid(row=1, column=0, padx=ISLAND_PAD, pady=(4, 4), sticky="w")
        self._auto_start_checkbox = ctk.CTkCheckBox(
            settings,
            text="Auto start",
            command=self._on_auto_start,
            **checkbox_options(),
        )
        self._auto_start_checkbox.grid(row=2, column=0, padx=ISLAND_PAD, pady=(8, 0), sticky="w")
        if self._presenter.state.auto_start:
            self._auto_start_checkbox.select()
        auto_start_note = PlainLabel(
            settings,
            text="Start recognition when Voice Muffin opens.",
            wraplength=200,
            height=16,
            font=ctk.CTkFont(size=11),
            text_color=DIM,
            anchor="w",
            justify="left",
        )
        # Indented to the checkbox text: an 18 px box plus CTk's 6 px gap.
        auto_start_note.grid(
            row=3, column=0, padx=(ISLAND_PAD + 24, ISLAND_PAD), pady=(0, 4), sticky="ew",
        )
        self._meter_checkbox = ctk.CTkCheckBox(
            settings,
            text="Show input level",
            command=self._on_meter_option,
            **checkbox_options(),
        )
        self._meter_checkbox.grid(row=4, column=0, padx=ISLAND_PAD, pady=(8, 0), sticky="w")
        if self._preferences.show_input_level:
            self._meter_checkbox.select()
        meter_note = PlainLabel(
            settings,
            text="Live microphone level in the AUDIO island.",
            wraplength=200,
            height=16,
            font=ctk.CTkFont(size=11),
            text_color=DIM,
            anchor="w",
            justify="left",
        )
        meter_note.grid(
            row=5, column=0, padx=(ISLAND_PAD + 24, ISLAND_PAD), pady=(0, ISLAND_PAD), sticky="ew",
        )
        follow_width(settings, (auto_start_note, meter_note), inset=2 * ISLAND_PAD + 24)
        updates = "_updates" in self.__dict__ and not isinstance(self._updates.service, Unavailable)
        if updates:
            self._updates.build_settings(settings)
        installed = False
        if sys.platform == "win32":
            from voice_muffin.platform.windows.install_layout import active_layout
            installed = active_layout is not None and active_layout.kind == "installed"
        if updates or installed:
            # Share one row so the installed app keeps the same space for statistics.
            actions = ctk.CTkFrame(settings, fg_color=SURFACE, corner_radius=0)
            actions.grid(row=8, column=0, padx=ISLAND_PAD, pady=(6, ISLAND_PAD), sticky="ew")
            actions.grid_columnconfigure(0, weight=1)
            if updates:
                PillButton(actions, text="Updates…", outlined=True, height=26, inset=6,
                           command=self._updates.open).grid(row=0, column=0, sticky="ew")
            if installed:
                if updates:
                    actions.grid_columnconfigure(1, weight=1)
                PillButton(actions, text="Uninstall Voice Muffin…", outlined=True, height=26,
                           inset=6, command=self._request_uninstall).grid(
                    row=0, column=1 if updates else 0, padx=(6 if updates else 0, 0), sticky="ew",
                )
        self._more_settings_button = PillButton(
            settings, text="More settings", command=self._on_more_settings, outlined=True,
        )
        settings.grid_rowconfigure(10, weight=1)
        self._more_settings_button.grid(
            row=10, column=0, padx=ISLAND_PAD, pady=(0, ISLAND_PAD), sticky="sew",
        )
        # CTk canvases need explicit Tab/key bindings for keyboard-only operation.
        for checkbox in (self._topmost_checkbox, self._auto_start_checkbox, self._meter_checkbox):
            checkbox._canvas.configure(takefocus=1)
            checkbox.bind("<space>", lambda _event, box=checkbox: box.toggle(), add="+")

        diagnostics = self._diagnostics_island = Card(content)
        diagnostics.grid_columnconfigure(1, weight=1)
        diagnostics.grid_columnconfigure(3, weight=1)
        self._engine_value = self._status_row(
            diagnostics, 0, 0, "Engine", pady=(6, 1),
        )
        self._mic_value = self._status_row(
            diagnostics, 0, 2, "Microphone", pady=(6, 1),
        )
        self._consumer_value = self._status_row(diagnostics, 1, 0, "Mixed text")
        self._quality_value = self._status_row(diagnostics, 1, 2, "Quality")
        self._hotkey_value = self._status_row(diagnostics, 2, 0, "Hotkey", span=3)
        self._tray_value = self._status_row(diagnostics, 3, 0, "Tray", span=3)
        self._pack_value = self._status_row(diagnostics, 4, 0, "Command packs", span=3)
        self._worker_value = self._status_row(
            diagnostics, 5, 0, "Worker errors", span=3, pady=(1, 6),
        )

        stats = self._stats_island = Card(content)
        stats.grid_columnconfigure(0, weight=1)
        # No title band: the column heads already say what the table holds.
        # One canvas replaces about 60 labels (180 native windows) of fixed text.
        self._usage_table = UsageStatsTable(stats, physical_keys=PHYSICAL_KEY_STATS_ENABLED)
        # Keep the table canvas clear of the rounded outline and shadow.
        self._usage_table.grid(row=0, column=0, sticky="ew", padx=8, pady=8)

        self._build_help_island(content)
        self._place_home_islands(stacked=False)
        content.bind("<Configure>", self._request_home_layout, add="+")

    def _build_help_island(self, content: Any) -> None:
        """Keep both guides and the community links together under Settings."""
        help_card = self._help_island = Card(content)
        for column in (0, 1):
            help_card.grid_columnconfigure(column, weight=1, uniform="links")
        CardHeading(help_card, "Documentation & feedback", "book", TAN).grid(columnspan=2)
        for index, (label, action) in enumerate((
            ("?  Reference sheet", self._open_reference_sheet),
            ("📖  Manual", self._open_manual),
            ("About", self._on_about),
            ("Welcome", self._on_welcome),
        )):
            row, column = divmod(index, 2)
            PillButton(help_card, text=label, command=action, outlined=True, inset=6,
                       font=heading_font(12) if row == 0 else None).grid(
                row=row + 1, column=column, sticky="ew", pady=(10 if row == 0 else 6, 0),
                padx=(4, ISLAND_PAD) if column else (ISLAND_PAD, 4),
            )
        PillButton(help_card, text="Questions? Feedback?  ·  Discord", command=self._open_discord,
                   font=heading_font(12), outlined=True, inset=6, fill_color=FEEDBACK_FILL,
                   icon="discord").grid(
            row=3, column=0, columnspan=2, sticky="ew", padx=ISLAND_PAD, pady=(6, ISLAND_PAD),
        )

    def _place_home_islands(self, *, stacked: bool) -> None:
        """Grid Status over Model, then Audio and Settings, side by side or stacked."""

        self._home_stacked = stacked
        content = self._home_page.content
        half = GUTTER // 2
        for column, weight in enumerate(_HOME_COLUMN_WEIGHTS):
            # Stacked, the first column alone spans the page and takes all of it.
            content.grid_columnconfigure(
                column,
                weight=(1 if column == 0 else 0) if stacked else weight,
                uniform="" if stacked or not weight else "home",
            )
        # Side by side, Status keeps its natural height and Model takes the rest
        # of the left column, so both columns end on the Audio island's edge.
        content.grid_rowconfigure(0, weight=0)
        content.grid_rowconfigure(1, weight=0 if stacked else 1)
        if stacked:
            order = (self._status_island, self._model_island, self._microphone_card,
                     self._settings_island, self._help_island)
            for row, island in enumerate(order):
                island.grid(row=row, column=0, columnspan=3, rowspan=1, padx=OUTER_PAD,
                            pady=(GUTTER, 0), sticky="nsew")
        else:
            self._status_island.grid(row=0, column=0, columnspan=1, rowspan=1,
                                     padx=(OUTER_PAD, half), pady=(GUTTER, 0), sticky="nsew")
            self._model_island.grid(row=1, column=0, columnspan=1, rowspan=1,
                                    padx=(OUTER_PAD, half), pady=(GUTTER, 0), sticky="nsew")
            self._microphone_card.grid(row=0, column=1, columnspan=1, rowspan=2,
                                       padx=half, pady=(GUTTER, 0), sticky="nsew")
            self._settings_island.grid(row=0, column=2, columnspan=1, rowspan=2,
                                       padx=(half, OUTER_PAD), pady=(GUTTER, 0), sticky="nsew")
        below = 5 if stacked else 2
        # Built and kept current even when hidden, so the flag only decides placement.
        if self._show_home_diagnostics:
            self._diagnostics_island.grid(row=below, column=0, columnspan=3, padx=OUTER_PAD,
                                          pady=(GUTTER, 0), sticky="ew")
        # Line up the tops without stretching the guides to the height of the statistics.
        if not stacked:
            self._help_island.grid(row=below + 1, column=2, columnspan=1, padx=(half, OUTER_PAD),
                                   pady=(GUTTER, OUTER_PAD), sticky="new")
        self._stats_island.grid(row=below + 1, column=0, columnspan=3 if stacked else 2,
                                padx=(OUTER_PAD, OUTER_PAD if stacked else half),
                                pady=(GUTTER, OUTER_PAD), sticky="nsew")

    def _build_model_island(self, content: Any) -> None:
        """Show the effective model and GPU status, with acceleration actions when enabled."""

        from .acceleration_panel import TITLE, AccelerationPanel

        model = self._model_island = Card(content)
        model.grid_columnconfigure(0, weight=1)
        CardHeading(model, "Model", "model", TAN)
        self._model_menu_labels = {
            definition.menu_label: definition.model_id for definition in QUALITY_MODELS
        }
        self._quality_model_menu = LayoutOptionMenu(
            model,
            values=list(self._model_menu_labels),
            command=self._on_quality_model_selected,
            dynamic_resizing=False,
            state="disabled",
            **option_menu_options(),
        )
        self._quality_model_menu.grid(row=1, column=0, padx=ISLAND_PAD, sticky="ew")
        model_note = PlainLabel(
            model,
            text="Model and language selection is an upcoming feature.",
            wraplength=200,
            height=16,
            font=ctk.CTkFont(size=11),
            text_color=DIM,
            anchor="w",
            justify="left",
        )
        model_note.grid(row=2, column=0, padx=ISLAND_PAD, pady=(2, 0), sticky="ew")
        # Keep the same row without an acceleration worker. Only the active
        # panel connects a command or gives the checkbox keyboard focus.
        self._gpu_checkbox = ctk.CTkCheckBox(
            model, text=TITLE, state="disabled", **checkbox_options(),
        )
        self._gpu_checkbox.grid(row=3, column=0, padx=ISLAND_PAD, pady=(6, 0), sticky="w")
        self._cuda_note = PlainLabel(
            model,
            text="Checking for an NVIDIA GPU…",
            wraplength=200,
            height=16,
            font=ctk.CTkFont(size=11),
            text_color=DIM,
            anchor="w",
            justify="left",
        )
        self._cuda_note.grid(
            row=4, column=0, padx=(ISLAND_PAD + 24, ISLAND_PAD), pady=(2, ISLAND_PAD), sticky="ew",
        )
        follow_width(model, (model_note,), inset=2 * ISLAND_PAD)
        follow_width(model, (self._cuda_note,), inset=2 * ISLAND_PAD + 24)
        if self._acceleration_enabled:
            self._acceleration_panel = AccelerationPanel(
                self, model, self._cuda_note, self._gpu_checkbox,
            )

    def _build_debug_page(self) -> None:
        page = self._debug_page
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(1, weight=1)
        context = Card(page)
        context.grid(row=0, column=0, padx=OUTER_PAD, pady=(GUTTER, 0),
                     sticky="ew")
        context.grid_columnconfigure(1, weight=1)
        context.grid_columnconfigure(3, weight=1)
        CardHeading(context, "Context", "context", TAN, tools=True).grid(columnspan=3)
        if "_updates" in self.__dict__:
            PillButton(context, text="Updates", outlined=True, height=26, bg_color=TAN,
                       command=partial(self._updates.open, details=True)).grid(
                row=0, column=3, padx=ISLAND_PAD, pady=(0, 4), sticky="e",
            )
        # Prose-only rows; the application, the continuity axis, and every
        # reason code stay on the tray tooltip, the log card, and the verbose
        # line, where they can be matched against the code.
        self._context_values: dict[str, PlainLabel] = {
            "target": self._status_row(context, 1, 0, "Field editable?"),
            "source": self._status_row(context, 1, 2, "Source"),
            "text": self._status_row(context, 2, 0, "Surrounding text", span=3),
            "insertion_mode": self._status_row(context, 3, 0, "Insertion mode", span=3),
            "selection": self._status_row(context, 4, 0, "Selection", span=3),
            "hint": self._status_row(
                context, 5, 0, "Special", span=3, pady=(1, 8),
            ),
        }

        # The logs scroll inside their own card. A paper canvas under them would
        # have to be as tall as every card, and freshly inserted cards briefly
        # fit themselves to a narrow width (tens of thousands of pixels), a
        # size at which Tk's canvas redraw stalls the whole window.
        logs = Card(page)
        logs.grid(row=1, column=0, padx=OUTER_PAD, pady=GUTTER, sticky="nsew")
        logs.grid_columnconfigure(1, weight=1)
        logs.grid_rowconfigure(2, weight=1)
        CardHeading(logs, "Recognition Logs", "logs", TAN, tools=True)
        # Packaged builds name their build beside the logs, for bug reports.
        self._build_date_label: PlainLabel | None = None
        build_date = packaged_build_date()
        if build_date is not None:
            self._build_date_label = PlainLabel(
                logs,
                text=f"Build date: {build_date}",
                font=ctk.CTkFont(size=11),
                height=16,
                text_color=INK,
                bg_color=TAN,
                anchor="e",
            )
            self._build_date_label.grid(row=0, column=1, padx=(12, 0), pady=(0, 4), sticky="e")
        tools: list[tuple[str, Callable[[], None]]] = [
            ("Startup details", self._open_startup_details),
            ("Open log folder", self._open_log_folder),
        ]
        if "_acceleration_panel" in self.__dict__:
            tools += [(name, partial(self._acceleration_panel.evidence, name))
                      for name in ("Downloads", "Acceleration")]
        for column, (text, command) in enumerate(tools, start=2):
            last = column == len(tools) + 1
            PillButton(logs, text=text, command=command, outlined=True, height=26,
                       bg_color=TAN).grid(
                row=0, column=column, padx=(8, ISLAND_PAD if last else 0), pady=(0, 4), sticky="e",
            )
        columns = len(tools) + 2
        self._logs_warning_label = PlainLabel(
            logs,
            text="",
            height=20,
            anchor="w",
            justify="left",
            text_color=WARNING,
            wraplength=860,
        )
        self._logs_warning_label.grid(
            row=1, column=0, columnspan=columns, padx=ISLAND_PAD, pady=(0, ISLAND_PAD // 2),
            sticky="ew",
        )
        # Shown only while a warning exists, so the bar stays one row tall.
        self._logs_warning_label.grid_remove()
        # The scrollbar column is the card's right margin, its thin thumb centred in it.
        self._logs_scroll = LayoutScrollableFrame(
            logs,
            layout=self._layout,
            corner_radius=0,
            border_width=0,
            bg_color=SURFACE,
            fg_color=SURFACE,
            scrollbar=scrollbar_options(SURFACE),
        )
        self._logs_scroll.grid(
            row=2, column=0, columnspan=columns, padx=CARD_INSET, pady=(0, CARD_INSET + CARD_SHADOW),
            sticky="nsew",
        )
        self._logs_scroll.grid_columnconfigure(0, weight=1)
        self._logs_empty_label = PlainLabel(
            self._logs_scroll,
            text="No meaningful recognitions yet.",
            font=ctk.CTkFont(size=16),
            text_color=DIM,
        )
        self._logs_empty_label.grid(row=0, column=0, padx=20, pady=80)

    def _open_startup_details(self) -> None:
        """Show the settings and model-lookup records in a copyable window (M138)."""

        self._assert_tk_thread()
        window = self.__dict__.get("_startup_details_window")
        if window is not None and window.winfo_exists():
            window.deiconify()
            window.lift()
            window.focus_force()
            self._render_startup_details()
            return
        def close() -> None:
            self._startup_details_window = None
            self._startup_details_text = None
            details.destroy()

        window = details = CardDialog(self, title="Voice Muffin startup details", on_close=close)
        window.transient(self)
        card = window.card
        card.grid_rowconfigure(0, weight=1)
        text = TextBox(card, wrap="word", font=ctk.CTkFont(family="Consolas", size=12))
        text.grid(row=0, column=0, columnspan=2, padx=PAD, pady=(PAD, 6), sticky="nsew")
        status = PlainLabel(card, text="", anchor="w")
        status.grid(row=1, column=0, padx=PAD, pady=(0, PAD), sticky="ew")

        def copy() -> None:
            self.clipboard_clear()
            self.clipboard_append(self._presenter.state.startup_details.text())
            status.configure(text="Copied.")

        PillButton(card, text="Copy", command=copy, outlined=True, width=92).grid(
            row=1, column=1, padx=PAD, pady=(0, PAD), sticky="e"
        )
        window.bind("<Escape>", lambda _event: close())
        self._startup_details_window = window
        self._startup_details_text = text
        self._rendered_startup_details = None
        self._render_startup_details()
        window.open_over(self, 900, 420)

    def _render_startup_details(self) -> None:
        """Repaint the open details window only when its records changed."""

        details = self._presenter.state.startup_details
        text = self.__dict__.get("_startup_details_text")
        if text is None or self.__dict__.get("_rendered_startup_details") == details.revision:
            return
        text.configure(state="normal")
        text.delete("1.0", "end")
        text.insert("1.0", details.text())
        # Read-only, but still selectable and copyable.
        text.configure(state="disabled")
        self._rendered_startup_details = details.revision

    def _report_startup_evidence(self, records: tuple[EvidenceRecord, ...]) -> None:
        """The same lines on the console, and structured in the GUI activity log."""

        for record in records:
            print_gui_notice(record.line())
            if self._diagnostics is not None:
                self._diagnostics.record(record.event, **record.structured())

    def _open_log_folder(self) -> None:
        """Open persistent GUI diagnostics and report an Explorer failure in place."""

        try:
            open_gui_log_folder()
        except Exception as exc:  # noqa: BLE001 -- this is a Tk callback boundary.
            self._report_gui_exception(
                type(exc),
                exc,
                exc.__traceback__,
                context="open_log_folder",
            )

    def _on_open_manager(self) -> None:
        """Open the one management window, or bring the open one forward."""

        self._assert_tk_thread()
        if self._closing:
            return
        if self._manager is not None:
            self._manager.bring_forward()
            return
        presenter = ManagerPresenter(
            self._workers.submit_authoring,
            changed=self._on_manager_changed,
            active_punctuation_digest=self._active_punctuation_digest,
            request_apply=self._request_environment_apply,
            dismissed=self._manager_dismissed,
        )
        # The shell may be asked for a refresh before the window is stored.
        self._manager = ManagerWindow(
            self,
            presenter,
            geometry=self._preferences.vocabulary_manager_geometry,
            on_closed=self._on_manager_closed,
            open_folder=_open_folder,
            open_file=open_file,
        )

    def _on_open_applications(self) -> None:
        """Open the Applications window, or bring the open one forward."""

        self._assert_tk_thread()
        if self._closing:
            return
        if self._applications_manager is not None:
            self._applications_manager.bring_forward()
            return
        presenter = ApplicationsPresenter(
            self._workers.submit_authoring,
            changed=self._on_applications_changed,
            dismissed=self._applications_dismissed,
        )
        # The shell may be asked for a refresh before the window is stored.
        self._applications_manager = ApplicationsWindow(
            self,
            presenter,
            geometry=self._preferences.applications_manager_geometry,
            on_closed=self._on_applications_closed,
            open_folder=_open_folder,
            open_file=open_file,
        )

    def _on_open_commands(self) -> None:
        """Open the Commands window, or bring the open one forward."""

        self._assert_tk_thread()
        if self._closing:
            return
        if self._commands_manager is not None:
            self._commands_manager.bring_forward()
            return
        presenter = CommandsPresenter(
            self._workers.submit_authoring,
            changed=self._on_commands_changed,
            dismissed=self._commands_dismissed,
            active_digest=self._active_command_digest,
            request_apply=self._request_environment_apply,
        )
        # The shell may be asked for a refresh before the window is stored.
        self._commands_manager = CommandsWindow(
            self,
            presenter,
            geometry=self._preferences.commands_manager_geometry,
            on_closed=self._on_commands_closed,
            open_folder=_open_folder,
            open_file=open_file,
        )

    def _on_commands_changed(self) -> None:
        if self._commands_manager is not None:
            self._commands_manager.schedule_render()

    def _on_commands_closed(self, geometry: str) -> None:
        window, self._commands_manager = self._commands_manager, None
        self._preferences = replace(self._preferences, commands_manager_geometry=geometry)
        try:
            save_gui_preferences(
                replace(
                    load_gui_preferences(self._preferences_path),
                    commands_manager_geometry=geometry,
                ),
                self._preferences_path,
            )
        except OSError as exc:
            self._presenter.apply(
                InternalErrorMsg(f"Commands window geometry could not be saved: {exc}")
            )
        if (
            window is not None
            and window.presenter.pending_apply
            # Closing on the way to quitting must not start a rebuild.
            and not window.continuing
            and not self._closing
            and self._workers.environment is not None
        ):
            # Saved commands are applied when the window closes, as decided for M133B.
            self._request_environment_apply()

    def _active_command_digest(self) -> str | None:
        """The command identity recognition uses now; None while no environment is loaded."""

        environment = self._workers.environment
        if environment is None:
            return None
        return environment.config.command_pack_digest

    def _on_applications_changed(self) -> None:
        if self._applications_manager is not None:
            self._applications_manager.schedule_render()

    def _on_applications_closed(self, geometry: str) -> None:
        self._applications_manager = None
        self._preferences = replace(
            self._preferences, applications_manager_geometry=geometry
        )
        try:
            save_gui_preferences(
                replace(
                    load_gui_preferences(self._preferences_path),
                    applications_manager_geometry=geometry,
                ),
                self._preferences_path,
            )
        except OSError as exc:
            self._presenter.apply(
                InternalErrorMsg(f"Applications window geometry could not be saved: {exc}")
            )

    def _on_manager_changed(self) -> None:
        if self._manager is not None:
            self._manager.schedule_render()

    def _on_manager_closed(self, geometry: str) -> None:
        self._manager = None
        self._preferences = replace(
            self._preferences, vocabulary_manager_geometry=geometry
        )
        try:
            save_gui_preferences(
                replace(
                    load_gui_preferences(self._preferences_path),
                    vocabulary_manager_geometry=geometry,
                ),
                self._preferences_path,
            )
        except OSError as exc:
            self._presenter.apply(
                InternalErrorMsg(f"Vocabulary Manager geometry could not be saved: {exc}")
            )

    def _active_punctuation_digest(self) -> str | None:
        """The identity recognition uses now; None while no environment is loaded."""

        environment = self._workers.environment
        if environment is None:
            return None
        return environment.config.spoken_punctuation_catalog.identity.semantic_digest

    def _request_environment_apply(self, prepared: PreparedSettingsChange | None = None) -> bool:
        """Start the explicit apply of saved, configuration-scoped edits."""

        self._assert_tk_thread()
        mic_state = self._presenter.state.mic_state
        if self._input_transition or not self._presenter.environment_apply_intent():
            return False
        accepted = (
            self._workers.apply_saved_configuration() if prepared is None
            else self._workers.apply_saved_configuration(prepared)
        )
        if not accepted:
            # Shutdown can win between the intent and the worker dispatch.
            self._presenter.apply(
                EnvironmentAppliedMsg(
                    "rejected", self._presenter.state.phase == "starting", mic_state,
                    error_text="the runtime is not available",
                )
            )
            return False
        self._render()
        return True

    def _handle_manager_message(self, message: GuiMessage) -> None:
        """Route worker results and store changes to the open manager."""

        if isinstance(message, LexiconPublishedMsg):
            # Acknowledged even with no manager open, or no later notice would come.
            self._workers.acknowledge_publication()
        if isinstance(message, ApplicationsPublishedMsg):
            self._workers.acknowledge_applications_publication()
        applications = self.__dict__.get("_applications_manager")
        if applications is not None:
            if isinstance(message, AuthoringResultMsg):
                # Each presenter ignores operation ids it did not issue.
                applications.presenter.on_result(message.result)
            elif isinstance(message, ApplicationsPublishedMsg):
                applications.presenter.published()
            elif isinstance(
                message, (SessionReadyMsg, QualityModelReloadedMsg, BootstrapFailedMsg)
            ):
                # The files may have a new owner, and a loaded model checks words.
                applications.presenter.refresh()
        commands = self.__dict__.get("_commands_manager")
        if commands is not None:
            if isinstance(message, AuthoringResultMsg):
                commands.presenter.on_result(message.result)
            elif isinstance(message, EnvironmentAppliedMsg):
                commands.presenter.applied(
                    "" if message.outcome == "applied" else message.error_text or ""
                )
            elif isinstance(
                message, (SessionReadyMsg, QualityModelReloadedMsg, BootstrapFailedMsg)
            ):
                # A new environment has another active digest and loaded model.
                commands.presenter.refresh()
        manager = self.__dict__.get("_manager")
        if manager is None:
            return
        presenter = manager.presenter
        if isinstance(message, AuthoringResultMsg):
            presenter.on_result(message.result)
        elif isinstance(message, LexiconPublishedMsg):
            presenter.published()
        elif isinstance(message, EnvironmentAppliedMsg):
            presenter.applied("" if message.outcome == "applied" else message.error_text or "")
        elif isinstance(
            message, (SessionReadyMsg, QualityModelReloadedMsg, BootstrapFailedMsg)
        ):
            # The files may have a new owner; reread them through it.
            presenter.refresh()

    @staticmethod
    def _status_row(
        parent: ctk.CTkFrame,
        row: int,
        column: int,
        title: str,
        *,
        span: int = 1,
        pady: int | tuple[int, int] = 1,
    ) -> PlainLabel:
        PlainLabel(
            parent,
            text=f"{title}:",
            height=_COMPACT_LINE_HEIGHT,
            font=ctk.CTkFont(weight="bold"),
            anchor="w",
        ).grid(row=row, column=column, padx=(14, 6), pady=pady, sticky="nw")
        value = PlainLabel(
            parent,
            text="-",
            height=_COMPACT_LINE_HEIGHT,
            anchor="w",
            justify="left",
            wraplength=500 if span > 1 else 220,
        )
        value.grid(
            row=row,
            column=column + 1,
            columnspan=span,
            padx=(0, 14),
            pady=pady,
            sticky="ew",
        )
        return value

    def _create_splash(self) -> ctk.CTkToplevel:
        if self._splash_unavailable_error is not None:
            raise RuntimeError(self._splash_unavailable_error)
        if self._splash is not None:
            return self._splash

        window: ctk.CTkToplevel | None = None
        try:
            window = _StartupSplash(self)
            self._splash = window
            set_window_icon(window)
            _configure_startup_splash(window, self._on_splash_close)
            # Close only: the splash has a fixed size, and Tk cannot minimize
            # a window owned by the (withdrawn) main window.
            caption = window_caption(
                window, title="Voice Muffin — Starting", on_close=self._on_splash_close,
                report=self._report_caption, buttons=("close",),
            )
            self._splash_caption = caption
            if caption is not None:
                # Packed before the content, so nothing but the root lies under it.
                caption.title_bar.pack(side="top", fill="x")
            frame = ctk.CTkFrame(window, corner_radius=0, fg_color=PAPER)
            _install_full_bleed_frame(frame)
            frame.grid_columnconfigure(0, weight=1)
            frame.grid_rowconfigure(0, weight=1)
            backdrop = DottedPaper(frame)
            backdrop.grid(row=0, column=0, sticky="nsew")
            backdrop.send_to_back()
            island = Card(frame)
            island.grid(row=0, column=0, padx=OUTER_PAD, pady=OUTER_PAD, sticky="nsew")
            island.grid_columnconfigure(1, weight=1)
            island.grid_rowconfigure(1, weight=1)

            LogoMark(island).grid(
                row=0, column=0, padx=(ISLAND_PAD, 12), pady=(ISLAND_PAD, 10), sticky="w",
            )
            self._splash_title_label = ctk.CTkLabel(
                island,
                text="Starting Voice Muffin…",
                font=display_font(20),
                anchor="w",
            )
            self._splash_title_label.grid(
                row=0, column=1, padx=(0, ISLAND_PAD), pady=(ISLAND_PAD, 10), sticky="ew",
            )
            # The outlined meter the main window uses for the input level.
            self._splash_progress_bar = ctk.CTkProgressBar(island, **meter_options())
            # Only errors and shutdown need the extra rows below the title.
            details = self._splash_details = ctk.CTkFrame(island, fg_color="transparent")
            details.grid_columnconfigure(0, weight=1)
            details.grid_rowconfigure(3, weight=1)
            self._splash_stage_label = ctk.CTkLabel(
                details,
                text="",
                anchor="w",
                font=heading_font(13),
            )
            self._splash_stage_label.grid(row=0, column=0, pady=(2, 0), sticky="ew")
            self._splash_detail_label = ctk.CTkLabel(
                details,
                text="",
                anchor="nw",
                justify="left",
                wraplength=_SPLASH_WIDTH - 2 * (OUTER_PAD + ISLAND_PAD) - 8,
                text_color=DIM,
            )
            self._splash_detail_label.grid(row=1, column=0, pady=(0, 10), sticky="ew")
            self._build_splash_microphone(details)
            self._splash_diagnostics = TextBox(
                details,
                height=145,
                wrap="word",
            )
            self._splash_diagnostics.grid(row=3, column=0, pady=(4, 10), sticky="nsew")
            self._splash_diagnostics.configure(state="disabled")

            # An empty CTkFrame otherwise reserves 200 px before Force Exit appears.
            actions = ctk.CTkFrame(details, fg_color="transparent", height=1)
            actions.grid(row=4, column=0, sticky="ew")
            actions.grid_columnconfigure(0, weight=1)
            self._splash_retry_button = PillButton(
                actions,
                text="Retry",
                width=120,
                command=self._on_retry,
                role="primary",
            )
            self._splash_retry_button.grid(row=0, column=1, padx=(8, 0))
            self._splash_quit_button = PillButton(
                actions,
                text="Quit",
                width=120,
                outlined=True,
                command=partial(self._begin_shutdown, "splash_exit_button"),
            )
            self._splash_quit_button.grid(row=0, column=2, padx=(8, 0))
            self._splash_force_exit_button = PillButton(
                actions,
                text="Force Exit",
                width=120,
                command=self._force_exit,
                role="danger",
            )
            self._splash_force_exit_button.grid(row=0, column=3, padx=(8, 0))
            self._splash_retry_button.grid_remove()
            self._splash_quit_button.grid_remove()
            self._splash_force_exit_button.grid_remove()
            if caption is not None:
                caption.install()
                def remapped(event: Any, caption: WindowCaption = caption) -> None:
                    # Tk recreates the decorated window for a few wm commands.
                    if event.widget is window:
                        caption.install()

                window.bind("<Map>", remapped, add="+")
                # The size was applied around the native caption; once the
                # posted frame change has run, apply it again (as the managers do).
                window.after_idle(self._resize_splash_for_caption)
            return window
        except Exception as exc:
            error = _exception_text(exc)
            if window is not None:
                try:
                    window.withdraw()
                except Exception as withdraw_exc:  # noqa: BLE001
                    error += (
                        "; partial splash withdrawal failed: "
                        f"{_exception_text(withdraw_exc)}"
                    )
            self._splash_unavailable_error = error
            raise RuntimeError(error) from exc

    def _build_splash_microphone(self, frame: ctk.CTkFrame) -> None:
        """Failure-screen picker: Retry alone cannot recover from a missing saved microphone."""

        row = ctk.CTkFrame(frame, fg_color="transparent")
        row.grid(row=2, column=0, pady=(2, 8), sticky="ew")
        row.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(row, text="Microphone:", anchor="w").grid(row=0, column=0, padx=(0, 8))
        menu = LayoutOptionMenu(row, values=["No microphones found"], dynamic_resizing=False)
        menu.grid(row=0, column=1, sticky="ew")
        use = PillButton(row, text="Use this microphone", outlined=True,
                         command=self._on_splash_microphone)
        use.grid(row=0, column=2, padx=(8, 0))
        refresh = PillButton(row, text="Refresh", outlined=True, command=self._on_input_refresh)
        refresh.grid(row=0, column=3, padx=(8, 0))
        # A CTk canvas needs explicit Tab/key bindings for keyboard-only operation.
        menu._canvas.configure(takefocus=1)
        menu.bind("<Up>", lambda _event: self._cycle_splash_microphone(-1), add="+")
        menu.bind("<Down>", lambda _event: self._cycle_splash_microphone(1), add="+")
        row.grid_remove()
        self._splash_microphone = row
        self._splash_microphone_menu = menu
        self._splash_microphone_use = use
        self._splash_microphone_refresh = refresh

    def _splash_microphone_missing(self) -> bool:
        """True when startup cannot use the saved microphone but another can be chosen."""

        microphone = self.__dict__.get("_microphone")
        if microphone is None or not self._presenter.state.environment_ready:
            return False
        view = microphone.view
        return view.supported and all(
            device.endpoint_id != view.selected_id for device in view.devices
        )

    def _render_splash_microphone(self) -> None:
        menu = self._splash_microphone_menu
        use = self._splash_microphone_use
        refresh = self._splash_microphone_refresh
        if menu is None or use is None or refresh is None:
            return
        view = self._microphone.view
        labels = device_labels(view.devices)
        self._splash_microphone_labels = labels
        idle = not self._input_transition
        self._apply_options(menu, values=list(labels) or ["No microphones found"],
                            state="normal" if labels and idle else "disabled")
        if menu.get() not in labels:
            # Preselect the Windows default: it is the likeliest replacement.
            default_id = next((device.endpoint_id for device in view.devices if device.is_default), None)
            menu.set(next((label for label, endpoint in labels.items() if endpoint == default_id),
                          next(iter(labels), "No microphones found")))
        self._apply_options(use, state="normal" if labels and idle else "disabled")
        self._apply_options(refresh, state="normal" if idle else "disabled")

    def _cycle_splash_microphone(self, step: int) -> None:
        menu = self._splash_microphone_menu
        labels = list(self._splash_microphone_labels)
        if menu is None or not labels or menu.cget("state") == "disabled":
            return
        current = labels.index(menu.get()) if menu.get() in labels else 0
        menu.set(labels[(current + step) % len(labels)])

    def _on_splash_microphone(self) -> None:
        menu = self._splash_microphone_menu
        endpoint_id = None if menu is None else self._splash_microphone_labels.get(menu.get())
        if endpoint_id is not None:
            # Resume the interrupted startup: start recognition only if Auto start asked for it.
            self._on_input_selected(endpoint_id, start=self._presenter.state.auto_start)

    def _ensure_uia_preload(self) -> None:
        """Run the one-time main-thread UIA preload before backend workers."""

        self._assert_tk_thread()
        if self._uia_preload_attempted or not self._live:
            return
        self._uia_preload_attempted = True
        diagnostic = _preload_uia_definitions()
        if diagnostic is not None:
            self._presenter.apply(
                InternalErrorMsg(
                    "UIA preload unavailable; live focus capture will fail: "
                    f"{diagnostic}"
                )
            )

    def _begin_bootstrap(self) -> None:
        self._assert_tk_thread()
        if self._closing:
            return
        # Use the normal Start intent so readiness, cancellation, and failures
        # share the manual path; a saved preference is not a restart loop.
        accepted = (
            self._presenter.start_intent()
            if self._presenter.state.auto_start
            else self._presenter.begin_loading()
        )
        if accepted:
            self._startup_started_monotonic = time.monotonic()
            # This synchronous import can make the 150 ms gate best-effort.
            self._ensure_uia_preload()
            self._workers.bootstrap()
        self._render()

    def _on_splash_deadline(self) -> None:
        self._assert_tk_thread()
        self._splash_after_id = None
        self._dispatch_surface(
            SplashDeadlineElapsed(
                loading=self._presenter.state.phase in {"loading", "starting"}
            )
        )

    def _pump_messages(self) -> None:
        """Rearm after failures without replaying a possibly executed intent."""

        self._assert_tk_thread()
        self._pump_after_id = None
        keep_running = True
        delay = _PUMP_INTERVAL_MS
        try:
            keep_running = self._pump_once()
        except Exception as exc:  # noqa: BLE001 -- isolate the Tk dispatch boundary.
            delay = _PUMP_RECOVERY_INTERVAL_MS
            self._report_gui_exception(
                type(exc), exc, exc.__traceback__,
                context=self.__dict__.get("_pump_context", "message_pump"),
            )
        finally:
            # Schedule after dispatch: modal dialogs run nested Tk loops and must
            # not let a second pump reenter a partially handled lifecycle message.
            if keep_running and not self.__dict__.get("_pump_stopped", False):
                self._pump_after_id = self.after(delay, self._pump_messages)

    def report_callback_exception(
        self,
        exc: type[BaseException],
        val: BaseException,
        tb: TracebackType | None,
    ) -> None:
        """Tk catches callback failures before the launcher's exception boundary."""

        self._report_gui_exception(exc, val, tb, context="tk_callback")

    def _report_gui_exception(
        self,
        exc_type: type[BaseException],
        exc: BaseException,
        tb: TracebackType | None,
        *,
        context: str,
    ) -> None:
        """Report independently of the normal renderer and never recurse on failure."""

        self._render_pending = True
        # Rendering can fail after partially changing a widget. Retry from its
        # full state instead of treating a partial write as a completed render.
        self._rendered_splash_diagnostics = None
        self._rendered_page = None
        self.__dict__.get("_applied_options", {}).clear()
        presenter = self.__dict__.get("_presenter")
        if presenter is not None:
            state = presenter.state
            context += (
                f" phase={state.phase} page={state.active_page}"
                f" log_revisions={[(r.stable_key, r.revision) for r in state.log_records]!r}"
            )
        messages = self.__dict__.get("_messages")
        if messages is not None:
            context += f" queued_messages={messages.qsize()}"
        notice = f"GUI error: {_exception_text(exc)}"
        try:
            path = write_gui_error(exc_type, exc, tb, context=context)
            notice += f"\nError report: {path}"
        except Exception as report_exc:  # noqa: BLE001 -- disk errors cannot kill recovery.
            notice += f"\nCould not save error report: {_exception_text(report_exc)}"
        try:
            if sys.stderr is not None:
                print(f"{notice}\n{context}", file=sys.stderr, flush=True)
                traceback.print_exception(exc_type, exc, tb, file=sys.stderr)
        except Exception:  # noqa: BLE001, S110 -- a closed console is not a second GUI failure.
            pass
        if presenter is not None:
            # This deque is bounded; do not grow worker_errors on every retry.
            presenter.state.log_warnings.append(notice)
        try:
            banner = self.__dict__.get("_gui_error_label")
            if banner is not None:
                banner.configure(text=notice)
                banner.grid()
        except Exception:  # noqa: BLE001, S110 -- reporting must survive broken/destroyed widgets.
            pass

    def _pump_once(self) -> bool:
        """Drain a bounded batch so busy producers still leave Tk time to paint."""

        self._assert_tk_thread()
        self._pump_layout()
        if sys.platform == "win32":
            from voice_muffin.platform.windows.install_layout import show_requested
            if show_requested():
                self._dispatch_surface(ShowRequested())
        shutdown_complete = False
        shutdown_result: ShutdownResultMsg | None = None
        render_needed = False
        for _ in range(_PUMP_MESSAGE_LIMIT):
            try:
                message = self._messages.get_nowait()
            except queue.Empty:
                break
            self._pump_context = f"message={message!r}"
            self._presenter.apply(message)
            if "_updates" in self.__dict__ and not self._closing:
                if isinstance(message, (SessionReadyMsg, BootstrapFailedMsg)):
                    self._updates.start()
                elif isinstance(message, UpdateMsg):
                    self._updates.changed()
                    continue
            if "_acceleration_panel" in self.__dict__ and not self._closing:
                from .presenter import AccelerationMsg

                if (isinstance(message, SessionReadyMsg) or (
                        isinstance(message, EnvironmentAppliedMsg)
                        and message.outcome in {"applied", "restored"})
                ) and self._workers.acceleration is None:
                    self._workers.accelerate("startup", _settings_target_check())
                if isinstance(message, AccelerationMsg):
                    self._acceleration_panel.apply(message)
                    if message.rendered:
                        message.rendered.set()
                    continue
            if isinstance(message, StartupEvidenceMsg):
                self._report_startup_evidence(message.records)
            elif isinstance(message, BootstrapStageMsg) and message.progress.evidence:
                self._report_startup_evidence(message.progress.evidence)
            if isinstance(message, (ExplanationUpdatedMsg, ExplanationWatchWarningMsg)):
                # Retain every revision even on Home, but only Debug displays it.
                render_needed |= self._presenter.state.active_page == "debug"
                continue
            if isinstance(message, RuntimeEventMsg) and isinstance(message.event, ContextStatusChanged):
                # The live tray still needs context changes when Debug is hidden.
                tray_available = self._presenter.state.tray_available
                self._sync_tray()
                render_needed |= (
                    self._presenter.state.active_page == "debug"
                    or self._presenter.state.tray_available != tray_available
                )
                continue
            render_needed = True
            if isinstance(message, InputDeviceChangedMsg):
                self._input_transition = False
                if self.__dict__.get("_microphone") is not None:
                    self._preferences = replace(
                        self._preferences, selected_input_device=message.endpoint_id,
                        selected_input_device_name=self._microphone.device_name(message.endpoint_id),
                    )
                    self._save_microphone_preferences()
            if isinstance(message, (SessionReadyMsg, SessionStoppedMsg, BootstrapFailedMsg)):
                self._input_transition = False
            if isinstance(message, EnvironmentAppliedMsg) and message.more_settings:
                if message.error_text and not self._closing:
                    messagebox.showerror("Could not save settings", message.error_text, parent=self)
            elif (
                self.__dict__.get("_manager") is not None
                or self.__dict__.get("_applications_manager") is not None
                or self.__dict__.get("_commands_manager") is not None
                or isinstance(message, (LexiconPublishedMsg, ApplicationsPublishedMsg))
            ):
                self._handle_manager_message(message)
            self._handle_grid_worker_recovery(message)
            self._handle_command_worker_recovery(message)
            self._handle_modifier_state_recovery(message)
            if (
                isinstance(message, BootstrapStageMsg)
                and message.progress.quality_model_id is not None
            ):
                self._timing_model_id = message.progress.quality_model_id
            if isinstance(message, QualityModelReloadPhaseMsg):
                self._timing_model_id = message.model_id
                self._startup_started_monotonic = time.monotonic()
            if isinstance(message, SessionReadyMsg):
                if message.bundle_display.quality_unavailable_detail is None:
                    self._record_startup_duration(
                        message.bundle_display.quality_model_id
                    )
                else:
                    # A fallback-ready runtime is usable but not a successful
                    # timing sample for the selected quality model.
                    self._startup_started_monotonic = None
            if isinstance(message, QualityModelReloadedMsg):
                self._record_model_duration(
                    message.bundle_display.quality_model_id,
                    message.duration_seconds,
                )
                self._startup_started_monotonic = None
                self._timing_model_id = message.bundle_display.quality_model_id
            self._sync_tray()
            if isinstance(message, BootstrapFailedMsg):
                self._startup_started_monotonic = None
                self._reload_resume_mic_state = None
                self._dispatch_surface(StartupFailed())
            elif isinstance(message, QualityModelReloadedMsg):
                self._dispatch_surface(ReloadCompleted())
                if message.restored and message.error_text is not None:
                    restored_name = quality_model_definition(
                        message.bundle_display.quality_model_id
                    ).display_name
                    messagebox.showerror(
                        "Quality model switch failed",
                        f"{message.error_text}\n\nRestored {restored_name}.",
                        parent=self,
                    )
            elif (
                isinstance(message, SessionReadyMsg)
                and self._presenter.state.phase in {"ready", "running"}
            ):
                self._dispatch_surface(StartupReady())
            if isinstance(message, TrayIntentMsg):
                self._perform_tray_intent(message.intent)
            if (
                isinstance(message, (SessionReadyMsg, QualityModelReloadedMsg))
                and self._presenter.state.start_requested_after_loading
                and self._presenter.start_intent()
            ):
                self._workers.start_session()
            if (
                isinstance(message, SessionReadyMsg)
                and self._presenter.state.phase == "running"
                and self._reload_resume_mic_state is not None
            ):
                resume_mic_state = self._reload_resume_mic_state
                self._reload_resume_mic_state = None
                if self._presenter.state.mic_state != resume_mic_state:
                    self._request_mic_target(resume_mic_state)
            if (self._closing and isinstance(message, ShutdownResultMsg)
                    and message.request_id == self.__dict__.get("_shutdown_request_id", "")):
                shutdown_complete = True
                shutdown_result = message
                break
        # Finish shutdown before rendering: a broken Debug widget must not consume
        # the final stop event and strand a session that already stopped.
        if shutdown_complete:
            self._pump_context = "shutdown_complete"
            # Destroy all Tk callbacks and stop the final writer before consuming
            # this exact result. _finish_shutdown alone never grants authority.
            intent: UninstallIntent | None = self.__dict__.pop("_uninstall_intent", None)
            try:
                self._dispatch_surface(ShutdownCompleted())
                if intent is not None and intent.delete and self._diagnostics is not None:
                    # The uninstall continuation deletes logs before mainloop returns.
                    self._diagnostics.close()
            except Exception as exc:
                if intent is not None:
                    intent.complete(intent.request_id, (f"GUI teardown: {exc}",))
                raise
            if shutdown_result is not None:
                errors = (*shutdown_result.worker_errors,
                          *self.__dict__.get("_shutdown_errors", ()))
                if intent is not None:
                    intent.complete(shutdown_result.request_id, errors)
                elif self.__dict__.get("_restart_offer") is not None:
                    self._handoff_update(errors)
            return False
        self._pump_context = "render"
        self._pump_microphone()
        # Only a delivered message can change presenter state on this path, and
        # every intent handler renders for itself; rendering an unchanged state
        # twenty times a second is what made the window look perpetually busy.
        if render_needed or self.__dict__.get("_render_pending", False):
            self._render()
            self._render_pending = False
            return True
        if self._presenter.tick():
            # Age and staleness move without a message; only Debug shows the age.
            if self._presenter.state.active_page == "debug":
                self._render_context_status()
            self._sync_tray()
        if self._presenter.state.phase == "loading":
            # The elapsed-time target advances even while a bootstrap stage is busy.
            self._render_splash()
        return True

    def _handle_grid_worker_recovery(self, message: GuiMessage) -> None:
        """Advance the bounded stop/start recovery from ordered GUI messages."""

        if isinstance(message, RuntimeEventMsg):
            event = message.event
            if (
                isinstance(event, UtteranceRecognized)
                and event.source == "grid_label"
                and event.status == "success"
                and not self._grid_recovery_active
            ):
                # One proven-healthy Grid result rearms recovery for a later outage.
                self._grid_recovery_restart_used = False
                self._grid_recovery_alerted = False
                return
            detail = _grid_worker_unavailable_detail(event)
            if (
                detail is None
                or self._presenter.state.phase != "running"
                or self._grid_recovery_active
                or self._grid_recovery_alerted
                or self._closing
            ):
                return
            if self._grid_recovery_restart_used:
                # Do not create an automatic restart/dialog loop when a fresh
                # recognition session immediately loses the same worker.
                self._grid_recovery_alerted = True
                self._show_grid_recovery_failed(detail)
                return
            self._grid_recovery_restart_used = True
            self._grid_recovery_active = True
            if not self._workers.stop_session():
                self._grid_recovery_active = False
                self._grid_recovery_alerted = True
                self._show_grid_recovery_failed(
                    f"Could not begin the automatic stop. {detail}"
                )
                return
            if not self._presenter.stop_intent():
                self._grid_recovery_active = False
                self._grid_recovery_alerted = True
                self._show_grid_recovery_failed(
                    f"Could not enter the automatic restart state. {detail}"
                )
                return
            self._show_grid_recovery_started(detail)
            return

        if isinstance(message, SessionStoppedMsg) and self._grid_recovery_active:
            if (
                not self._closing
                and self._presenter.state.phase == "ready"
                and self._presenter.start_intent()
                and self._workers.start_session()
            ):
                return
            self._grid_recovery_active = False
            self._grid_recovery_alerted = True
            self._show_grid_recovery_failed(
                "The recognition session stopped, but its automatic restart "
                "could not begin."
            )
            return

        if isinstance(message, SessionReadyMsg):
            if self._grid_recovery_active and self._presenter.state.phase == "running":
                self._grid_recovery_active = False
            elif not self._grid_recovery_active:
                # A user-requested Stop/Start is an explicit fresh recovery attempt.
                self._grid_recovery_restart_used = False
                self._grid_recovery_alerted = False
            return

        if isinstance(message, BootstrapFailedMsg) and self._grid_recovery_active:
            self._grid_recovery_active = False
            self._grid_recovery_alerted = True
            self._show_grid_recovery_failed(
                f"The automatic recognition restart failed: {message.error_text}"
            )

    def _show_grid_recovery_started(self, detail: str) -> None:
        """Make the automatic Grid restart impossible to miss."""

        if not self._main_visible:
            self._display_main(explicit=True)
        messagebox.showwarning(
            "Grid recognition unavailable",
            "The Grid recognition worker became unresponsive. Voice Muffin "
            "will restart the recognition session automatically.\n\n"
            "No mouse action was performed.\n\n"
            f"Details: {detail}",
            parent=self,
        )

    def _show_grid_recovery_failed(self, detail: str) -> None:
        """Report a persistent Grid failure without starting a restart loop."""

        if not self._main_visible:
            self._display_main(explicit=True)
        messagebox.showerror(
            "Grid recognition still unavailable",
            "The Grid recognition worker is still unavailable after an "
            "automatic recovery attempt. Voice Muffin will not restart again "
            "automatically until Grid works once or you use Stop and Start.\n\n"
            f"Details: {detail}",
            parent=self,
        )

    def _handle_command_worker_recovery(self, message: GuiMessage) -> None:
        """Restart once after consecutive command-lane health failures."""

        if isinstance(message, RuntimeEventMsg):
            event = message.event
            detail = _command_worker_problem_detail(event)
            if detail is None:
                if (
                    _command_worker_completed_normally(event)
                    and not self._command_recovery_active
                ):
                    # A completed decode proves the replacement worker is healthy
                    # and makes one future bounded recovery safe again.
                    self._command_problem_streak = 0
                    self._command_problem_utterance_id = None
                    self._command_recovery_restart_used = False
                    self._command_recovery_alerted = False
                return
            if (
                self._presenter.state.phase != "running"
                or self._command_recovery_active
                or self._command_recovery_alerted
                or self._closing
            ):
                return
            if event.utterance_id == self._command_problem_utterance_id:
                # One utterance publishes a result for each admitted lane; count
                # its shared disabled-state evidence only once.
                return
            self._command_problem_utterance_id = event.utterance_id
            self._command_problem_streak += 1
            if self._command_problem_streak < _COMMAND_WORKER_FAILURE_THRESHOLD:
                return
            if self._command_recovery_restart_used:
                # A fresh session must prove command recognition healthy before
                # another automatic restart can be attempted.
                self._command_recovery_alerted = True
                self._show_command_recovery_failed(detail)
                return
            self._command_recovery_restart_used = True
            self._command_recovery_active = True
            if not self._workers.stop_session():
                self._command_recovery_active = False
                self._command_recovery_alerted = True
                self._show_command_recovery_failed(
                    f"Could not begin the automatic stop. {detail}"
                )
                return
            if not self._presenter.stop_intent():
                self._command_recovery_active = False
                self._command_recovery_alerted = True
                self._show_command_recovery_failed(
                    f"Could not enter the automatic restart state. {detail}"
                )
                return
            self._show_command_recovery_started(detail)
            return

        if isinstance(message, SessionStoppedMsg) and self._command_recovery_active:
            if (
                not self._closing
                and self._presenter.state.phase == "ready"
                and self._presenter.start_intent()
                and self._workers.start_session()
            ):
                return
            self._command_recovery_active = False
            self._command_recovery_alerted = True
            self._show_command_recovery_failed(
                "The recognition service stopped, but its automatic restart "
                "could not begin."
            )
            return

        if isinstance(message, SessionReadyMsg):
            self._command_problem_streak = 0
            self._command_problem_utterance_id = None
            if (
                self._command_recovery_active
                and self._presenter.state.phase == "running"
            ):
                self._command_recovery_active = False
            elif not self._command_recovery_active:
                # A user-requested Stop/Start is an explicit fresh recovery attempt.
                self._command_recovery_restart_used = False
                self._command_recovery_alerted = False
            return

        if isinstance(message, BootstrapFailedMsg) and self._command_recovery_active:
            self._command_recovery_active = False
            self._command_recovery_alerted = True
            self._show_command_recovery_failed(
                f"The automatic recognition restart failed: {message.error_text}"
            )

    def _show_command_recovery_started(self, detail: str) -> None:
        """Explain why the command-recognition service is restarting."""

        if not self._main_visible:
            self._display_main(explicit=True)
        messagebox.showwarning(
            "Command recognition degraded",
            "The command-optimized recognizer had problems on "
            f"{_COMMAND_WORKER_FAILURE_THRESHOLD} consecutive utterances. "
            "Voice Muffin will restart the recognition service automatically.\n\n"
            "Commands remain available through the general recognizer while "
            "recovery begins.\n\n"
            f"Details: {detail}",
            parent=self,
        )

    def _show_command_recovery_failed(self, detail: str) -> None:
        """Report repeated command-lane failure without a restart loop."""

        if not self._main_visible:
            self._display_main(explicit=True)
        messagebox.showerror(
            "Command recognition still degraded",
            "The command-optimized recognizer still has problems after an "
            "automatic recovery attempt. Voice Muffin will not restart again "
            "automatically until command recognition works once or you use "
            "Stop and Start.\n\n"
            "Commands can still use the general recognizer, but recognition may "
            "be less reliable.\n\n"
            f"Details: {detail}",
            parent=self,
        )

    def _handle_modifier_state_recovery(self, message: GuiMessage) -> None:
        """Replace stale keyboard-controller state through one bounded restart."""

        if isinstance(message, RuntimeEventMsg):
            event = message.event
            detail = _modifier_state_recovery_detail(event)
            if detail is None:
                if (
                    _text_delivery_completed_normally(event)
                    and not self._modifier_recovery_active
                ):
                    # A committed text effect proves the replacement controller
                    # is neutral and makes one future bounded recovery safe again.
                    self._modifier_recovery_restart_used = False
                    self._modifier_recovery_alerted = False
                return
            if (
                self._presenter.state.phase != "running"
                or self._modifier_recovery_active
                or self._modifier_recovery_alerted
                or self._closing
            ):
                return
            if self._modifier_recovery_restart_used:
                # Require a successful text delivery or an explicit fresh session
                # before another automatic restart, preventing a dialog loop.
                self._modifier_recovery_alerted = True
                self._show_modifier_recovery_failed(detail)
                return
            self._modifier_recovery_restart_used = True
            self._modifier_recovery_active = True
            if not self._workers.stop_session():
                self._modifier_recovery_active = False
                self._modifier_recovery_alerted = True
                self._show_modifier_recovery_failed(
                    f"Could not begin the automatic stop. {detail}"
                )
                return
            if not self._presenter.stop_intent():
                self._modifier_recovery_active = False
                self._modifier_recovery_alerted = True
                self._show_modifier_recovery_failed(
                    f"Could not enter the automatic restart state. {detail}"
                )
                return
            self._show_modifier_recovery_started(detail)
            return

        if isinstance(message, SessionStoppedMsg) and self._modifier_recovery_active:
            if (
                not self._closing
                and self._presenter.state.phase == "ready"
                and self._presenter.start_intent()
                and self._workers.start_session()
            ):
                return
            self._modifier_recovery_active = False
            self._modifier_recovery_alerted = True
            self._show_modifier_recovery_failed(
                "The session stopped, but its automatic restart could not begin."
            )
            return

        if isinstance(message, SessionReadyMsg):
            if (
                self._modifier_recovery_active
                and self._presenter.state.phase == "running"
            ):
                self._modifier_recovery_active = False
            elif not self._modifier_recovery_active:
                # Any explicit fresh session installs a new keyboard controller.
                self._modifier_recovery_restart_used = False
                self._modifier_recovery_alerted = False
            return

        if isinstance(message, BootstrapFailedMsg) and self._modifier_recovery_active:
            self._modifier_recovery_active = False
            self._modifier_recovery_alerted = True
            self._show_modifier_recovery_failed(
                f"The automatic session restart failed: {message.error_text}"
            )

    def _show_modifier_recovery_started(self, detail: str) -> None:
        """Explain the automatic restart that replaces stale keyboard state."""

        if not self._main_visible:
            self._display_main(explicit=True)
        messagebox.showwarning(
            "Keyboard state needs recovery",
            "Voice Muffin still records a modifier key as held by an earlier "
            "voice command, so no text was typed. Voice Muffin will stop and "
            "restart the session automatically with a fresh keyboard controller.\n\n"
            "The loaded recognition models will be reused.\n\n"
            f"Details: {detail}",
            parent=self,
        )

    def _show_modifier_recovery_failed(self, detail: str) -> None:
        """Report recurring stale state without creating an automatic loop."""

        if not self._main_visible:
            self._display_main(explicit=True)
        messagebox.showerror(
            "Keyboard state still needs recovery",
            "Voice Muffin still detected stale modifier-key state after an "
            "automatic recovery attempt. It will not restart again automatically "
            "until text is delivered successfully or you use Stop and Start.\n\n"
            f"Details: {detail}",
            parent=self,
        )

    def _dispatch_surface(self, event: StartupSurfaceEvent) -> None:
        self._assert_tk_thread()
        for action in self._surface_controller.dispatch(event):
            self._perform_surface_action(action)

    def _perform_surface_action(self, action: StartupSurfaceAction) -> None:
        if action.kind == "show_splash":
            self._show_startup_splash(explicit=action.explicit)
        elif action.kind == "attempt_main":
            self._attempt_main_display(action)
        elif action.kind == "withdraw_splash":
            self._withdraw_splash()
        elif action.kind == "show_closing":
            assert action.target is not None
            self._show_closing_surface(action.target)
        elif action.kind == "show_force_exit":
            self._show_force_exit(action.target)
        elif action.kind == "finish":
            self._finish_shutdown()
        else:
            raise ValueError(f"unknown startup-surface action: {action.kind!r}")

    def _show_startup_splash(self, *, explicit: bool) -> None:
        try:
            splash = self._create_splash()
            self._render_splash()
            splash.deiconify()
        except Exception as exc:  # noqa: BLE001
            self._handle_startup_splash_failure(_exception_text(exc))
            return
        if explicit:
            try:
                splash.lift()
                if sys.platform == "win32":
                    from voice_muffin.platform.windows.install_layout import active_layout
                    if active_layout is not None and active_layout.kind == "installed":
                        self._activate_installed_window(splash)
            except Exception as exc:  # noqa: BLE001
                self._presenter.apply(
                    InternalErrorMsg(
                        "Startup splash raise failed: "
                        f"{_exception_text(exc)}"
                    )
                )

    def _handle_startup_splash_failure(self, splash_error: str) -> None:
        diagnostic = f"Startup splash display failed: {splash_error}"
        self._presenter.apply(InternalErrorMsg(diagnostic))
        try:
            self._display_main(explicit=False)
        except Exception as main_exc:  # noqa: BLE001
            main_error = _exception_text(main_exc)
            self._presenter.apply(
                InternalErrorMsg(f"Main window display also failed: {main_error}")
            )
            print_gui_notice(diagnostic)
            print_gui_notice(f"Main window display also failed: {main_error}")
            self._begin_shutdown("display_failure")
            return
        self._dispatch_surface(MainDisplaySucceeded(fallback=True))

    def _attempt_main_display(self, action: StartupSurfaceAction) -> None:
        try:
            self._display_main(explicit=action.explicit)
        except Exception as exc:  # noqa: BLE001
            error = _exception_text(exc)
            if action.handoff:
                self._dispatch_surface(MainDisplayFailed(error))
            else:
                self._presenter.apply(
                    InternalErrorMsg(f"Window restore failed: {error}")
                )
            return
        if action.handoff:
            self._dispatch_surface(MainDisplaySucceeded())
            # A failed reload can return through the startup splash in the same run.
            if not self._welcome_scheduled and self._preferences.welcome_shown < WELCOME_LIMIT:
                self._welcome_scheduled = True
                self.after_idle(self._welcome_on_startup)

    def _display_main(self, *, explicit: bool) -> None:
        self._render()
        # Paint the completed splash before the main window replaces it.
        self.update_idletasks()
        self.deiconify()
        self._main_visible = True
        if explicit:
            try:
                # Raising is reserved for a user-requested Show or display retry.
                self.lift()
                if sys.platform == "win32":
                    from voice_muffin.platform.windows.install_layout import active_layout
                    if active_layout is not None and active_layout.kind == "installed":
                        self._activate_installed_window(self)
            except Exception as exc:  # noqa: BLE001
                self._presenter.apply(
                    InternalErrorMsg(f"Window raise failed: {_exception_text(exc)}")
                )

    def _activate_installed_window(self, window: Any) -> None:
        import ctypes

        if window.state() == "iconic":
            window.state("normal")
        modal = self.grab_current()
        target = modal.winfo_toplevel() if modal is not None else window
        if modal is None:
            # Windows manager windows disable their owner rather than taking
            # a Tk grab, so grab_current alone cannot identify the active modal.
            for name in ("_manager", "_applications_manager", "_commands_manager"):
                manager = self.__dict__.get(name)
                if manager is not None and manager.winfo_exists():
                    target = manager
                    break
        if target.state() == "iconic":
            target.state("normal")
        target.deiconify()
        target.lift()
        target.focus_force()
        if sys.platform != "win32":
            return
        user = ctypes.WinDLL("user32")
        user.GetAncestor.restype = ctypes.c_void_p
        user.GetAncestor.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        user.SetForegroundWindow.argtypes = [ctypes.c_void_p]
        user.SetForegroundWindow(user.GetAncestor(target.winfo_id(), 2))

    def _withdraw_splash(self) -> None:
        self._cancel_splash_deadline()
        if self._splash is None:
            return
        try:
            # Retain the withdrawn CTkToplevel until root teardown: CTk 6.0.0
            # schedules icon/scaling callbacks that may outlive a fast handoff.
            self._splash.withdraw()
        except Exception as exc:  # noqa: BLE001
            self._presenter.apply(
                InternalErrorMsg(
                    f"Startup splash withdrawal failed: {_exception_text(exc)}"
                )
            )

    def _on_start(self) -> None:
        self._assert_tk_thread()
        needs_bootstrap = not self._presenter.state.environment_ready
        if self._presenter.start_intent():
            self._ensure_uia_preload()
            if needs_bootstrap:
                self._workers.bootstrap()
            else:
                self._workers.start_session()
        self._render()

    def _on_stop(self) -> None:
        self._assert_tk_thread()
        if self._presenter.stop_intent():
            self._workers.stop_session()
        self._render()

    def _welcome_on_startup(self) -> None:
        if self._closing or not self._main_visible:
            return
        self._on_welcome()
        self._preferences = replace(self._preferences, welcome_shown=self._preferences.welcome_shown + 1)
        try:
            save_gui_preferences(self._preferences, self._preferences_path)
        except OSError as exc:
            # A later preference save can still persist the count for this run.
            print_gui_notice(f"Could not save the welcome count: {_exception_text(exc)}")

    def _on_welcome(self) -> None:
        if self._closing:
            return
        window = self._welcome_window
        if window is not None and window.winfo_exists():
            window.deiconify()
            window.lift()
            return
        self._welcome_window = WelcomeDialog(
            self, reference_sheet=self._open_reference_sheet, manual=self._open_manual, discord=self._open_discord,
        )

    def _open_manual(self) -> None:
        self._open_in_browser("Manual", _MANUAL_URL)

    def _open_discord(self) -> None:
        self._open_in_browser("Discord", _DISCORD_URL)

    def _open_reference_sheet(self) -> None:
        """Open the same offline page in the checkout, wheel and Windows builds."""
        if self._closing:
            return
        sheet = locate_gui_asset(REFERENCE_SHEET_PATH)
        if sheet is None:
            messagebox.showerror(
                "Reference sheet", "The reference sheet is missing. Reinstall Voice Muffin to restore it.",
                parent=self,
            )
            return
        self._open_in_browser("Reference sheet", sheet.as_uri(), path=sheet)

    def _open_in_browser(self, title: str, url: str, *, path: Path | None = None) -> None:
        if self._closing:
            return
        try:
            if webbrowser.open(url):
                return
        except (OSError, webbrowser.Error):
            pass
        messagebox.showerror(
            title, f"Could not open your browser. Open this address in a browser instead.\n\n{path or url}",
            parent=self,
        )

    def _on_navigate(self, page: NavigationItem) -> None:
        self._assert_tk_thread()
        if page == "vocabulary":
            # This button opens an owned window; Home/Debug stay selected underneath.
            self._on_open_manager()
            return
        if page == "applications":
            self._on_open_applications()
            return
        if page == "commands":
            self._on_open_commands()
            return
        previous = self._presenter.state.active_page
        if self._presenter.navigate_intent(page) and page != previous:
            self._size_for_page(page)
        self._render()

    def _size_for_page(self, page: GuiPage) -> None:
        """Keep the controls fixed on Home and allow more room for Debug logs."""
        debug = page == "debug"
        if not debug and self.state() == "zoomed":
            self.state("normal")
        self.resizable(debug, debug)
        if self._caption is not None:
            self._caption.title_bar.set_buttons(CAPTION_BUTTONS if debug else _HOME_BUTTONS)
        area = work_area(self)
        self.minsize(*minimum_size((620, 520), area))
        if debug:
            # CTk geometry uses logical sizes, even though Tk reports physical pixels.
            width, height = logs_window_size(
                self._reverse_window_scaling(self.winfo_width()),
                self._reverse_window_scaling(self.winfo_height()),
                *area.room,
            )
        else:
            self._home_area = area
            width, height = _HOME_SIZE
        self.geometry(kept_geometry(width, height, self.winfo_x(), self.winfo_y(), area))

    def _request_monitor_fit(self, event: Any) -> None:
        # Coalesce moves so a fixed Home remains usable on smaller monitors.
        if event.widget is self and self._presenter.state.active_page == "home":
            self._layout.request("home_monitor", self._fit_home_monitor, delay_ms=250)

    def _fit_home_monitor(self) -> None:
        if self._presenter.state.active_page == "home" and work_area(self) != self._home_area:
            self._size_for_page("home")

    def _copy_log_record(self, key: GuiLogKey) -> None:
        self._assert_tk_thread()
        record = next(
            (
                candidate
                for candidate in self._presenter.state.log_records
                if candidate.stable_key == key
            ),
            None,
        )
        if record is not None:
            self._copy_controller.copy(record)

    def _set_copy_feedback(self, key: GuiLogKey, text: str | None) -> None:
        if text is None:
            self._log_feedback.pop(key, None)
        else:
            self._log_feedback[key] = text
        # Keep feedback state, but don't paint hidden cards from clipboard timers.
        if self._presenter.state.active_page != "debug":
            return
        # Feedback expiry removes a grid row, so it must obey the resize gate
        # even though it comes from a clipboard timer rather than a log update.
        if self._defer_page_paint("render", self._render):
            return
        view = self._log_cards.get(key)
        if view is not None:
            view.set_feedback(text or "")

    def _on_retry(self) -> None:
        self._assert_tk_thread()
        action = self._presenter.retry_intent()
        if action is not None:
            self._ensure_uia_preload()
        if action == "load":
            self._startup_started_monotonic = time.monotonic()
            self._workers.bootstrap()
        elif action == "start":
            self._workers.start_session()
        self._render()

    def _on_retry_display(self) -> None:
        self._assert_tk_thread()
        self._dispatch_surface(RetryDisplayRequested())

    def _on_mic_toggle(self) -> None:
        self._assert_tk_thread()
        target = self._presenter.mic_toggle_intent()
        if target is not None:
            self._request_mic_target(target)
        self._render()

    def _on_topmost(self) -> None:
        self._assert_tk_thread()
        enabled = bool(self._topmost_checkbox.get())
        self._presenter.set_topmost_intent(enabled)
        try:
            self.wm_attributes("-topmost", enabled)
        except Exception as exc:  # noqa: BLE001
            # Window-manager support varies; render failure without a dialog.
            self._presenter.apply(
                InternalErrorMsg(f"Always-on-top change failed: {exc}")
            )
        self._render()

    def _on_about(self) -> None:
        messagebox.showinfo(
            "About Voice Muffin",
            f"Voice Muffin {display_version()}\n{COPYRIGHT}\n\n"
            "Voice Muffin's original code is free software under the GNU General Public "
            "License, version 3 or later (GPL-3.0-or-later). It comes without warranty.\n\n"
            "See LICENSE for the full terms. Third-party components retain their own licenses.",
            parent=self,
        )

    def _on_more_settings(self) -> None:
        """Save against the same personal settings snapshot the dialog displayed."""
        from voice_muffin.core.user_data import user_data_dir

        from .more_settings import MoreSettingsDialog

        snapshot = self._workers.settings
        if snapshot is None or not snapshot.write_allowed:
            messagebox.showerror(
                "More settings", "Personal settings are disabled or could not be loaded.",
                parent=self,
            )
            return
        dialog = MoreSettingsDialog(self, snapshot.config, recording=self._workers.recording_shortcut)
        if dialog.ask() is None or self._closing:
            return
        if dialog.choices == MoreSettings.from_config(snapshot.config):
            return
        options = self._workers.environment_options
        try:
            prepared = prepare_more_settings(
                snapshot, dialog.choices, data_root=user_data_dir(), path_policy=options.path_policy,
                target_check=_settings_target_check(), punctuation_data_dir=options.punctuation_data_dir,
                command_packs_dir=options.packs_dir, command_data_dir=options.command_data_dir,
            )
        except Exception as exc:  # noqa: BLE001 - preserve the active settings on staging failure.
            messagebox.showerror("Could not save settings", _exception_text(exc), parent=self)
            return
        if not self._request_environment_apply(prepared):
            prepared.discard()
            if not self._closing:
                messagebox.showerror("More settings", "The engine is busy. Try again.", parent=self)

    def _on_auto_start(self) -> None:
        """Persist only the next-launch choice without changing a live session."""

        self._assert_tk_thread()
        enabled = bool(self._auto_start_checkbox.get())
        try:
            preferences = replace(load_gui_preferences(self._preferences_path), auto_start=enabled)
            save_gui_preferences(preferences, self._preferences_path)
        except OSError as exc:
            # Keep the checkbox truthful if its new value could not be saved.
            if self._presenter.state.auto_start:
                self._auto_start_checkbox.select()
            else:
                self._auto_start_checkbox.deselect()
            self._presenter.apply(
                InternalErrorMsg(f"Auto start setting could not be saved: {_exception_text(exc)}")
            )
        else:
            self._preferences = preferences
            self._presenter.set_auto_start_intent(enabled)
        self._render()

    def _request_home_layout(self, _event: Any) -> None:
        # The old content width and new DPI can coexist until the drag ends.
        # Wait for the viewport width job before deciding how many columns fit.
        self._home_page.layout.request((self, "home_columns"), self._layout_home_islands)

    def _layout_home_islands(self) -> None:
        """Stack only at the breakpoint, avoiding Configure feedback loops."""
        page = self._home_page
        if not page.ready:
            return
        width = page._parent_canvas.winfo_width()
        stacked = width < _HOME_STACK_WIDTH * page.content._get_widget_scaling()
        # Keyboard moves can change the viewport before the DPI poll, without a drag.
        if stacked != self._home_stacked and not self._monitor_scale_pending():
            self._place_home_islands(stacked=stacked)

    def _on_status_node(self, node: StatusNode) -> None:
        """Run what the status diagram offers for ``node``, judged on current state."""
        self._assert_tk_thread()
        view = status_view(
            self._presenter.state, busy=self.__dict__.get("_input_transition", False),
        )
        action = view.action(node)
        if action == "start":
            self._on_start()
        elif action == "stop":
            self._on_stop()
        elif action == "retry":
            self._on_retry()
        elif action in {"wake", "sleep"}:
            self._on_mic_toggle()

    def _on_input_selected(self, endpoint_id: str, *, start: bool | None = None) -> None:
        """Switch devices; ``start`` overrides keeping the current running state."""
        state = self._presenter.state
        if (self._closing or self._input_transition or state.phase not in {"ready", "running", "failed"}
                or endpoint_id == self._microphone.view.selected_id):
            return
        if not state.environment_ready:
            state.status_note = "Retry loading with ACTIVE before changing input devices."
            self._microphone_card.render(self._microphone.view, running=False, busy=False)
            self._render()
            return
        running = state.phase == "running" if start is None else start
        if self._workers.change_input_device(endpoint_id, running=running):
            self._input_transition = True
            state.phase = "starting" if running else "loading"
            state.engine_status = "Switching input device"
            state.status_note = "Switching input device…"
            state.mic_state = None
            self._render()

    def _on_input_refresh(self) -> None:
        if self._closing or self._input_transition or self._presenter.state.phase not in {"ready", "failed"}:
            return
        self._input_transition = self._workers.refresh_input_devices()
        self._render()

    def _on_input_volume(self, level: float, final: bool) -> None:
        self._microphone.edit_volume(level, final=final)
        if self._microphone_save_after is not None:
            self.after_cancel(self._microphone_save_after)
        self._microphone_save_after = self.after(0 if final else 250, self._save_microphone_preferences)

    def _on_watch_option(self, watch: bool) -> None:
        self._set_input_options(watch=watch, meter=self._preferences.show_input_level)

    def _on_meter_option(self) -> None:
        meter = bool(self._meter_checkbox.get())
        self._microphone_card.show_level(meter)
        self._set_input_options(watch=self._preferences.watch_input_volume, meter=meter)

    def _set_input_options(self, *, watch: bool, meter: bool) -> None:
        self._preferences = replace(self._preferences, watch_input_volume=watch, show_input_level=meter)
        self._save_microphone_preferences()
        self._pump_microphone()

    def _save_microphone_preferences(self) -> None:
        self._microphone_save_after = None
        preferences = replace(self._preferences, input_volume_targets=dict(self._microphone.view.targets))
        try:
            save_gui_preferences(preferences, self._preferences_path)
        except OSError as exc:
            self._presenter.apply(InternalErrorMsg(f"Microphone preferences could not be saved: {exc}"))
            if self._closing:
                self._shutdown_errors.append(f"microphone preferences: {exc}")
        else:
            self._preferences = preferences

    def _pump_microphone(self) -> None:
        """Paint bounded worker snapshots even while recognition is hidden in the tray."""
        microphone = self.__dict__.get("_microphone")
        if microphone is None or self._closing:
            return
        state = self._presenter.state
        visible = self._main_visible and state.active_page == "home" and self.state() != "iconic"
        microphone.configure(visible=visible, watch=self._preferences.watch_input_volume,
                             meter=self._preferences.show_input_level)
        view = microphone.view
        running = state.phase == "running"
        if (view.unavailable or view.capture_failure is not None) and running:
            # A missing endpoint must stop capture, never fall through to the default.
            self._presenter.stop_intent()
            self._workers.stop_session(error_text=view.capture_failure or view.error)
            self._presenter.state.status_note = "Selected microphone is unavailable. Refresh after reconnecting."
            running = False
        if view.revision != self._microphone_revision:
            self._microphone_revision = view.revision
            if dict(view.targets) != self._preferences.input_volume_targets and self._microphone_save_after is None:
                self._microphone_save_after = self.after(250, self._save_microphone_preferences)
        busy = self._input_transition or state.phase in {"idle", "loading", "starting", "stopping"}
        key = (view.revision, running, busy)
        if key != self._rendered_microphone_key:
            if self._defer_page_paint("microphone", self._pump_microphone):
                return
            self._microphone_card.render(view, running=running, busy=busy)
            # The meter setting lives in Settings but follows the Audio controls' state.
            self._apply_options(
                self._meter_checkbox,
                state="normal" if view.supported and not busy else "disabled",
            )
            self._rendered_microphone_key = key

    def _on_quality_model_selected(self, label: str) -> None:
        """Validate one menu choice before staging a transactional reload."""

        self._assert_tk_thread()
        if self.__dict__.get("_input_transition", False):
            self._render_quality_model_selector()
            return
        model_id = self._model_menu_labels.get(label)
        state = self._presenter.state
        current_model_id = state.quality_model_id
        environment = self._workers.environment
        if model_id is None or current_model_id is None or environment is None:
            self._render_quality_model_selector()
            return

        definition = quality_model_definition(model_id)
        options = self._workers.environment_options
        # The same ordered roots the runtime loads from (M138 L4).
        availability = inspect_quality_model(
            definition,
            environment.config.models.path_for(model_id),
            options.model_roots,
        )
        self._presenter.quality_model_availability_scanned(availability)
        if not availability.available:
            self._render_quality_model_selector()
            messagebox.showwarning(
                "Quality model not installed",
                availability.detail,
                parent=self,
            )
            return
        if model_id == current_model_id:
            self._render_quality_model_selector()
            return

        current_name = quality_model_definition(current_model_id).display_name
        resume_text = (
            "Recognition will resume automatically afterward."
            if state.phase == "running"
            else "The runtime will return to Ready afterward."
        )
        confirmed = messagebox.askokcancel(
            "Reload quality model",
            f"Switch from {current_name} to {definition.display_name}?\n\n"
            "Recognition will stop while the model reloads. "
            f"{resume_text}",
            parent=self,
        )
        if not confirmed:
            self._render_quality_model_selector()
            return

        try:
            from voice_muffin.core.user_data import user_data_dir

            # Against the running runtime's own snapshot, never a fresh read.
            prepared = prepare_quality_model_change(
                self._workers.settings,
                model_id,
                data_root=user_data_dir(),
                path_policy=options.path_policy,
                target_check=_settings_target_check(),
                punctuation_data_dir=options.punctuation_data_dir,
                command_packs_dir=options.packs_dir,
                command_data_dir=options.command_data_dir,
            )
        except Exception as exc:  # noqa: BLE001
            error_text = _exception_text(exc)
            self._presenter.apply(
                InternalErrorMsg(
                    f"Quality-model configuration could not be staged: {error_text}"
                )
            )
            self._render_quality_model_selector()
            messagebox.showerror(
                "Could not change quality model",
                error_text,
                parent=self,
            )
            self._render()
            return

        previous_mic_state = state.mic_state if state.phase == "running" else None
        if not self._presenter.quality_model_reload_intent(model_id):
            prepared.discard()
            self._render_quality_model_selector()
            self._render()
            return
        self._reload_resume_mic_state = previous_mic_state
        self._timing_model_id = model_id
        self._startup_started_monotonic = time.monotonic()
        self._dispatch_surface(ReloadStarted())
        if not self._workers.reload_quality_model(
            prepared,
            initial_mic_state=previous_mic_state or "awake",
        ):
            # Shutdown can win between the confirmation and worker dispatch.
            prepared.discard()
        self._render()

    def _on_splash_close(self) -> None:
        self._assert_tk_thread()
        # A startup surface closes the process; it must never hide to tray.
        self._begin_shutdown("splash_close")

    def _close_tip(self) -> CloseTip | None:
        state = self._presenter.state
        if state.quitting:
            return None
        # Match the close intent: hiding is only possible when the tray is available.
        if state.tray_available is not True:
            return (
                "Exits Voice Muffin",
                "The system tray is unavailable, so closing this window leaves the application.",
            )
        return (
            "Closes window ONLY",
            (
                "Voice Muffin keeps running in the system tray. To leave it, use EXIT, or"
                " right-click the tray icon and choose Exit."
            ),
        )

    def _on_close(self) -> None:
        self._assert_tk_thread()
        if self._closing:
            return
        action = self._presenter.close_window_intent()
        if action == "hide":
            try:
                self.withdraw()
            except Exception as exc:  # noqa: BLE001
                # If hiding fails, quitting avoids leaving an unreachable app.
                self._presenter.apply(
                    InternalErrorMsg(f"Window hide failed; closing instead: {exc}")
                )
                self._begin_shutdown("hide_failed")
            else:
                self._main_visible = False
                self._record_lifecycle("window_hidden", source="window_close")
                # A broken console after a successful hide must never trigger shutdown.
                print_gui_notice(
                    "Voice Muffin window hidden to the notification tray; the "
                    "process is still running. Use the tray icon's Exit item, "
                    "or the window's Exit button, to quit."
                )
        else:
            self._begin_shutdown("window_close")
        self._render()

    def _request_uninstall(self) -> None:
        from voice_muffin.platform.windows.install_layout import active_layout
        from voice_muffin.platform.windows.installed_uninstall import uninstall_dialog

        if active_layout is None or active_layout.kind != "installed" or self._closing:
            return
        if self._update_downloading():
            messagebox.showinfo("Voice Muffin", "Wait for the update download to finish first.",
                                parent=self)
            return
        inventory = self._store_inventory()
        try:
            choice = uninstall_dialog(self, active_layout, inventory)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Uninstall Voice Muffin", str(exc), parent=self)
            return
        if choice is not None:
            self._approve_uninstall(choice[0], inventory, downloads=choice[1])

    def _store_inventory(self) -> dict[str, frozenset[Path]]:
        """The store folders of the running, validated configuration (M138)."""

        from voice_muffin.core.user_data import data_root_path
        from voice_muffin.platform.windows.installed_uninstall import store_inventory

        environment = self._workers.environment
        return store_inventory(None if environment is None else environment.config,
                               data_root_path())

    def _approve_uninstall(self, delete: bool, inventory: dict[str, frozenset[Path]],
                           *, downloads: bool = False) -> None:
        """Keep intent in the manager continuation, not in the ordinary exit path."""
        if self._closing:
            return
        for name in ("_manager", "_applications_manager", "_commands_manager"):
            manager = self.__dict__.get(name)
            if manager is not None:
                manager.close_then(lambda: self._approve_uninstall(delete, inventory, downloads=downloads))
                return
        if self._update_downloading():
            return
        from voice_muffin.platform.windows.install_layout import active_layout
        from voice_muffin.platform.windows.installed_uninstall import make_intent

        if active_layout is None:
            return
        request_id = uuid.uuid4().hex
        try:
            # The dialog's inventory, refused if a manager Apply changed it since.
            intent = make_intent(active_layout, inventory, delete, request_id,
                                 time.monotonic() + _SHUTDOWN_DEADLINE_MS / 1000,
                                 current=self._store_inventory(), downloads=downloads)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Uninstall Voice Muffin", str(exc), parent=self)
            return
        self._uninstall_intent = intent
        self._shutdown_request_id = request_id
        self._begin_shutdown("uninstall")

    def _record_lifecycle(self, event: str, *, source: str | None = None) -> None:
        if self._diagnostics is not None:
            state = self._presenter.state
            self._diagnostics.record(event, source=source, phase=state.phase, page=state.active_page)

    def _update_downloading(self) -> bool:
        return ("_updates" in self.__dict__
                and self._updates.state.phase == "downloading")

    def _handoff_update(self, errors: tuple[str, ...]) -> None:
        """Only the matching shutdown result after GUI teardown authorizes a restart."""
        offer, self._restart_offer = self._restart_offer, None
        service = self._updates.service
        if errors:
            self._updates.record("restart_blocked", " | ".join(errors))
        elif offer is not None and not isinstance(service, Unavailable):
            try:
                service.restart(offer)
            except Exception as exc:  # noqa: BLE001 - Tk has closed, retain exact SDK evidence.
                self._updates.record("restart_failed", _exception_text(exc))
            else:
                self._updates.record("restart_requested")

    def _begin_shutdown(self, source: str = "exit_button") -> None:
        self._assert_tk_thread()
        if self._closing:
            return
        for name in ("_manager", "_applications_manager", "_commands_manager"):
            manager = self.__dict__.get(name)
            if manager is not None:
                # An unsaved draft is asked about first; declining keeps the app open.
                manager.close_then(partial(self._begin_shutdown, source))
                return
        if source == "restart_update":
            # Arm only after every manager agreed. A cancelled close must leave Exit ordinary.
            update = self._presenter.state.update
            if update.phase != "ready" or update.offer is None or not update.offer.pending:
                return
            self._shutdown_request_id = uuid.uuid4().hex
            self._restart_offer = update.offer
        self._closing = True
        if "_updates" in self.__dict__:
            self._updates.cancel_timer()
            self._updates.close()
        self._record_lifecycle("shutdown_requested", source=source)
        self._shutdown_errors: list[str] = []
        if self.__dict__.get("_microphone_save_after") is not None:
            self.after_cancel(self._microphone_save_after)
            self._save_microphone_preferences()
        if not self._presenter.state.quitting:
            self._presenter.quit_intent()
        self._shutdown_after_id = self.after(
            _SHUTDOWN_DEADLINE_MS,
            self._on_shutdown_deadline,
        )
        self._dispatch_surface(
            QuitStarted(main_visible=self._main_visible)
        )
        try:
            request_id = self.__dict__.get("_shutdown_request_id", "")
            if request_id:
                self._workers.shutdown(request_id)
            else:
                self._workers.shutdown()
        except Exception as exc:  # noqa: BLE001
            self._presenter.apply(
                InternalErrorMsg(
                    f"Worker shutdown request failed: {_exception_text(exc)}"
                )
            )
        self._render()

    def _show_closing_surface(self, target: SurfaceTarget) -> None:
        self._force_exit_available = False
        if self._try_show_closing_surface(target):
            return
        fallback: SurfaceTarget = "main" if target == "splash" else "splash"
        if self._try_show_closing_surface(fallback):
            return
        self._shutdown_surface = None
        print_gui_notice(
            "Voice Muffin shutdown has no reachable GUI surface; "
            "waiting for graceful completion or the seven-second hard-exit deadline."
        )

    def _try_show_closing_surface(self, target: SurfaceTarget) -> bool:
        try:
            self._shutdown_surface = target
            if target == "main":
                self._display_main(explicit=False)
            else:
                splash = self._create_splash()
                self._render_splash()
                splash.deiconify()
            return True
        except Exception as exc:  # noqa: BLE001
            error = f"Closing surface {target} failed: {_exception_text(exc)}"
            self._presenter.apply(
                InternalErrorMsg(error)
            )
            print_gui_notice(error)
            return False

    def _on_shutdown_deadline(self) -> None:
        self._assert_tk_thread()
        self._shutdown_after_id = None
        if self.__dict__.get("_restart_offer") is not None:
            self._restart_offer = None
            self._updates.record("restart_blocked", "Shutdown deadline expired")
        intent = self.__dict__.pop("_uninstall_intent", None)
        if intent is not None:
            intent.timeout("shutdown deadline expired before all writer acknowledgments")
        self._dispatch_surface(
            ShutdownDeadlineElapsed(
                reachable_surface=self._shutdown_surface,
            )
        )

    def _show_force_exit(self, target: SurfaceTarget | None) -> None:
        self._force_exit_available = True
        if target is not None and self._try_show_force_exit(target):
            return
        if target is not None:
            fallback: SurfaceTarget = "main" if target == "splash" else "splash"
            if self._try_show_force_exit(fallback):
                return
        self._shutdown_surface = None
        self._force_exit("shutdown_deadline")

    def _try_show_force_exit(self, target: SurfaceTarget) -> bool:
        try:
            self._shutdown_surface = target
            if target == "main":
                self._render()
                self.deiconify()
                self._main_visible = True
            else:
                splash = self._create_splash()
                self._render_splash()
                splash.deiconify()
            return True
        except Exception as exc:  # noqa: BLE001
            error = f"Force Exit surface {target} failed: {_exception_text(exc)}"
            self._presenter.apply(
                InternalErrorMsg(error)
            )
            print_gui_notice(error)
            return False

    def _force_exit(self, source: str = "force_exit_button") -> NoReturn:
        self._record_lifecycle("force_exit", source=source)
        intent = self.__dict__.pop("_uninstall_intent", None)
        if intent is not None:
            intent.timeout("Force Exit before writers terminated")
        print_gui_notice(_SHUTDOWN_TIMEOUT_DIAGNOSTIC)
        os._exit(1)

    def _start_tray(self) -> None:
        self._assert_tk_thread()
        if self._tray.start(self._enqueue_tray_intent):
            self._presenter.tray_started()
            self._sync_tray()
            return
        self._presenter.apply(
            TrayUnavailableMsg(
                self._tray.unavailable_reason or "tray backend unavailable"
            )
        )

    def _enqueue_tray_intent(self, intent: TrayIntent) -> None:
        # This method runs on pystray's thread and therefore may only enqueue.
        self._messages.put(TrayIntentMsg(intent))

    def _perform_tray_intent(self, intent: TrayIntent) -> None:
        self._assert_tk_thread()
        if intent == TrayIntent.SHOW_WINDOW:
            if self._presenter.state.window_shown:
                self._dispatch_surface(ShowRequested())
        elif intent == TrayIntent.MIC_TOGGLE:
            state = self._presenter.state
            if state.mic_enabled:
                assert state.mic_state is not None
                target: MicState = (
                    "asleep" if state.mic_state == "awake" else "awake"
                )
                self._request_mic_target(target)
        elif intent == TrayIntent.QUIT:
            self._begin_shutdown("tray_exit")

    def _request_mic_target(self, target: MicState) -> None:
        accepted = self._workers.request_mic_change(target, origin="gui")
        self._presenter.mic_request_result(accepted)

    def _sync_tray(self) -> None:
        self._assert_tk_thread()
        if self._presenter.state.tray_available is not True:
            return
        try:
            self._tray.publish(self._presenter.state.tray_presentation)
        except Exception as exc:  # noqa: BLE001
            # A failed update makes hide-to-tray unsafe, so restore close-as-exit.
            reason = f"tray status update failed: {type(exc).__name__}: {exc}"
            try:
                self._tray.stop()
            except Exception as stop_exc:  # noqa: BLE001
                reason += f"; tray stop failed: {type(stop_exc).__name__}: {stop_exc}"
            self._presenter.apply(TrayUnavailableMsg(reason))

    def _finish_shutdown(self) -> None:
        self._assert_tk_thread()
        self._pump_stopped = True
        self._cancel_splash_deadline()
        self._cancel_after("_shutdown_after_id")
        self._cancel_after("_pump_after_id")
        try:
            self._tray.stop()
        except Exception as exc:  # noqa: BLE001
            # Tray teardown failure must not strand the process or its window.
            self._presenter.apply(
                InternalErrorMsg(f"Tray icon stop failed during shutdown: {exc}")
            )
        self._copy_controller.close()
        key_stats = self.__dict__.get("_key_stats_worker")
        if key_stats is not None and key_stats.close() is False and "_shutdown_errors" in self.__dict__:
            self._shutdown_errors.append("statistics writer did not terminate or flush")
        self.destroy()
        self._record_lifecycle("shutdown_completed")

    def _verify_resize_observer(self, event: Any) -> None:
        """Attach to the current decorated HWND only after the main window maps."""
        if event.widget is not self:
            return
        self._layout_hidden = False
        if self.__dict__.pop("_layout_hidden_dirty", False):
            self._render_pending = True
        if sys.platform != "win32":
            return
        # Tk recreates the decorated window for a few wm commands; follow it.
        self._install_custom_frame()
        if self._resize_observer_failed:
            return
        try:
            if self._resize_observer is None:
                from voice_muffin.platform.windows.window_resize import WindowResizeObserver

                self._resize_observer = WindowResizeObserver(
                    self._layout.begin_resize, self._layout.end_resize,
                )
            self._resize_observer.attach(self.winfo_id())
            self._layout.native_available = True
        except Exception as exc:  # noqa: BLE001 -- optional native integration.
            self._resize_observer_failed = True
            self._layout.native_available = False
            self._layout.end_resize()
            self._report_gui_exception(type(exc), exc, exc.__traceback__,
                                       context="resize_observer fallback=debounce")

    def _layout_unmapped(self, event: Any) -> None:
        if event.widget is not self:
            return
        self._layout_hidden = True
        self._layout_hidden_dirty = True
        self._layout.cancel_all()
        self._layout.end_resize()
        # The presenter still holds the latest state; Map requests a refresh.

    def _pump_layout(self) -> None:
        """Observe native callback errors and resize exit outside WindowProc."""
        layout = self.__dict__.get("_layout")
        if layout is None:
            return
        observer = self._resize_observer
        if observer is not None and observer.error is not None:
            exc, observer.error = observer.error, None
            self._resize_observer_failed = True
            layout.native_available = False
            layout.end_resize()
            try:
                observer.close()
            except Exception as close_error:  # noqa: BLE001 -- retain failed native detach.
                self._report_gui_exception(
                    type(close_error), close_error, close_error.__traceback__,
                    context="resize_observer_detach",
                )
            self._report_gui_exception(type(exc), exc, exc.__traceback__,
                                       context="resize_observer_callback fallback=debounce")
        caption = self.__dict__.get("_caption")
        if caption is not None:
            caption.check()
        layout.pump()

    def _defer_page_paint(self, key: str, callback: Callable[[], None]) -> bool:
        layout = self.__dict__.get("_layout")
        if self.__dict__.get("_layout_hidden", False):
            self._layout_hidden_dirty = True
            return True
        if layout is None or not layout.resizing:
            return False
        layout.request((self, key), callback)
        return True

    def destroy(self) -> None:
        """Retire layout callbacks before destroying their widgets or native window."""
        key_stats = self.__dict__.get("_key_stats_worker")
        if key_stats is not None:
            key_stats.close()
        layout = self.__dict__.get("_layout")
        if layout is not None:
            layout.close()
        observer = self.__dict__.get("_resize_observer")
        try:
            if observer is not None:
                observer.close()
        except Exception as exc:  # noqa: BLE001 -- window destruction still must proceed.
            write_gui_error(type(exc), exc, exc.__traceback__, context="resize_observer_destroy")
        finally:
            super().destroy()
            # WM_NCDESTROY may have cleared a handle whose explicit detach failed.
            if observer is not None and not observer.hwnd:
                observer.close()

    def _cancel_splash_deadline(self) -> None:
        self._cancel_after("_splash_after_id")

    def _cancel_after(self, attribute: str) -> None:
        after_id = getattr(self, attribute)
        if after_id is None:
            return
        setattr(self, attribute, None)
        try:
            self.after_cancel(after_id)
        except Exception:  # noqa: BLE001
            # Tk may already be dispatching the callback being cancelled.
            return

    def _apply_options(self, widget: Any, **options: object) -> None:
        """Configure ``widget`` with the subset of options that changed."""

        cache = self._applied_options.setdefault(widget, {})
        changed = {
            name: value
            for name, value in options.items()
            if cache.get(name, _UNSET) != value
        }
        if not changed:
            return
        widget.configure(**changed)
        # A failed Tk operation must remain eligible for the next render retry.
        cache.update(changed)

    def _set_gridded(self, widget: Any, visible: bool, **placement: Any) -> None:
        """Show or hide ``widget`` only when its visibility actually changed."""

        cache = self._applied_options.setdefault(widget, {})
        if cache.get(_GRIDDED, _UNSET) == visible:
            return
        if visible:
            widget.grid(**placement)
        elif placement:
            # Forget CTk's saved grid call so a scale change cannot show a hidden control.
            widget.grid_forget()
        else:
            widget.grid_remove()
        cache[_GRIDDED] = visible

    def _render(self) -> None:
        self._assert_tk_thread()
        if self._defer_page_paint("render", self._render):
            # Only page painting is deferred; startup/shutdown surfaces and
            # tray status must still reflect runtime transitions while hidden.
            self._render_splash()
            self._sync_tray()
            return
        state = self._presenter.state
        self._render_navigation(state.active_page)
        view = status_view(state, busy=self.__dict__.get("_input_transition", False))
        # The status bar turns red only for a failure: the one alarm on Home.
        self._apply_options(
            self._status_title,
            text=view.title.title(),
            bg_color=DANGER if view.failed else STATUS_BG,
            text_color=DANGER_TEXT if view.failed else STATUS_TEXT,
        )
        self._status_diagram.render(view)
        self._apply_options(self._engine_value, text=state.engine_status)
        self._apply_options(
            self._mic_value,
            text=state.mic_state or "Unavailable",
        )
        self._apply_options(self._consumer_value, text=state.consumer_status)
        self._apply_options(self._quality_value, text=state.quality_status)
        self._apply_options(self._hotkey_value, text=state.hotkey_status)
        self._apply_options(self._tray_value, text=state.tray_status)
        pack_text = (
            f"{len(state.pack_diagnostics)} diagnostic(s): "
            + " | ".join(state.pack_diagnostics[:3])
            if state.pack_diagnostics
            else "No diagnostics"
        )
        self._apply_options(self._pack_value, text=pack_text)
        self._apply_options(
            self._worker_value,
            text=" | ".join(state.worker_errors) if state.worker_errors else "None",
        )
        self._render_usage_stats()

        note = state.status_note
        if state.error_text:
            stage = f" [{state.failure_stage}]" if state.failure_stage else ""
            note = f"{note}\nError{stage}: {state.error_text}"
        self._apply_options(self._note_label, text=note)

        self._set_gridded(
            self._main_force_exit_button,
            self._force_exit_available
            and self._closing
            and self._shutdown_surface == "main",
        )

        self._apply_options(
            self._topmost_checkbox,
            state="disabled" if state.quitting else "normal",
        )
        self._apply_options(
            self._auto_start_checkbox,
            state=(
                "disabled"
                if state.quitting or state.phase in {"loading", "starting", "stopping"}
                else "normal"
            ),
        )
        if "_more_settings_button" in self.__dict__:
            self._apply_options(
                self._more_settings_button,
                state="normal" if state.phase in {"ready", "running"}
                and not (state.quitting or state.applying or self._input_transition) else "disabled",
            )
        self._render_quality_model_selector()
        warning = state.startup_details.settings_warning()
        settings_label = self.__dict__.get("_settings_warning_label")
        if settings_label is not None:
            self._apply_options(settings_label, text=warning or "")
            self._set_gridded(settings_label, warning is not None)
        self._render_startup_details()

        self._render_splash()
        if state.active_page == "debug":
            self._render_context_status()
            self._render_latest_logs()
        self._sync_tray()

    def _render_latest_logs(self) -> None:
        """Wait for initial canvas sizing without flushing Tk inside a render."""
        state = self._presenter.state
        if state.active_page != "debug":
            return
        if not self._logs_scroll.ready:
            self._logs_scroll.when_ready(self._render_latest_logs)
            return
        self._render_log_records(state.log_records, tuple(state.log_warnings))

    def _render_context_status(self) -> None:
        """Paint the Debug Context card from presenter state only."""

        # A deferred age update may run after the user has returned to Home.
        if self._presenter.state.active_page != "debug":
            return
        if self._defer_page_paint("context", self._render_context_status):
            return
        view = self._presenter.state.context_status
        if view is None:
            texts = {name: "-" for name in self._context_values}
            texts["target"] = "No status yet"
            color: object = _LABEL_TEXT_COLOR
        else:
            texts = {
                "target": view.target_text,
                "source": view.source_text,
                "text": view.text_text,
                "insertion_mode": view.insertion_mode_line,
                "selection": view.selection_line,
                "hint": view.hint_text,
            }
            color = _STALE_TEXT_COLOR if view.stale else _LABEL_TEXT_COLOR
        for name, label in self._context_values.items():
            self._apply_options(label, text=texts[name], text_color=color)

    def _render_quality_model_selector(self) -> None:
        state = self._presenter.state
        availability = state.quality_model_availability
        if availability:
            labels = [record.menu_label for record in availability]
            label_ids = {
                record.menu_label: record.model_id
                for record in availability
            }
        else:
            labels = [definition.menu_label for definition in QUALITY_MODELS]
            label_ids = {
                label: definition.model_id
                for label, definition in zip(labels, QUALITY_MODELS, strict=True)
            }
        self._model_menu_labels = label_ids
        self._apply_options(
            self._quality_model_menu,
            values=labels,
            state="normal" if _MODEL_SELECTION_ENABLED and state.model_selector_enabled
            and not self.__dict__.get("_input_transition", False) else "disabled",
        )
        displayed_model_id = (
            state.reload_target_model_id
            if state.reload_phase is not None
            and state.reload_target_model_id is not None
            else state.quality_model_id
        )
        selected = next(
            (
                label
                for label, model_id in label_ids.items()
                if model_id == displayed_model_id
            ),
            labels[0],
        )
        # CTkOptionMenu changes its visible value before calling our command.
        # Always put the presenter-owned choice back so rejected rows cannot linger.
        if "_acceleration_panel" in self.__dict__ and state.acceleration:
            if state.acceleration.active:
                selected = ("Whisper Small — GPU" if state.acceleration.active == "small.en"
                            else "Whisper Base — GPU")
            elif state.acceleration.scope == "automatic":
                selected = "Whisper Base — CPU"
            elif state.acceleration.scope:
                selected = "Fast recognition fallback"
        self._quality_model_menu.set(selected)
        self._rendered_model_menu_value = selected
        self._render_cuda_state()

    def _render_cuda_state(self) -> None:
        state = self._presenter.state
        if "_acceleration_panel" in self.__dict__ or "_cuda_note" not in self.__dict__:
            return
        # The loaded session outranks the probe: a model running on CUDA proves it.
        toggle = self.__dict__.get("_gpu_checkbox")
        if toggle is not None and bool(toggle.get()) != bool(state.cuda_in_use):
            if state.cuda_in_use:
                toggle.select()
            else:
                toggle.deselect()
        note = (
            "Whisper is decoding on the GPU." if state.cuda_in_use
            else "Checking for an NVIDIA GPU…" if state.cuda is None
            else "An NVIDIA GPU is available but not in use." if state.cuda.available
            else state.cuda.detail
        )
        self._apply_options(self._cuda_note, text=note)

    def _observe_usage_event(self, event: RuntimeEvent) -> None:
        """Record terminal usage off the Tk thread and request one UI refresh."""

        updated = self._usage_stats_recorder.observe(event)
        if updated is not None:
            self._messages.put(UsageStatsUpdatedMsg(updated))

    def _render_usage_stats(self) -> None:
        recorder = self.__dict__.get("_usage_stats_recorder")
        # Forwarded utterance snapshots may arrive after a newer keyboard sample.
        stats = recorder.stats if recorder is not None else self._presenter.state.usage_stats
        if stats is None:
            return
        self._usage_table.render(
            stats, physical_status=self._presenter.state.physical_key_status,
        )

    def _render_navigation(self, active_page: GuiPage) -> bool:
        """Map the active page; return whether the selection moved."""

        # The whole navigation strip is touched only when the selection moves.
        if active_page == self._rendered_page:
            return False
        page_frames: dict[GuiPage, Any] = {
            "home": self._home_page,
            "debug": self._debug_page,
        }
        for page, button in self._nav_buttons.items():
            self._apply_options(button, selected=page == active_page)
        # Inactive pages are unmapped rather than stacked under the active one,
        # so resizing Home never lays out hidden log cards.
        for page, frame in page_frames.items():
            visible = page == active_page
            cache = self._applied_options.setdefault(frame, {})
            if cache.get(_GRIDDED, _UNSET) == visible:
                continue
            if visible:
                # Pages share the window's row under the navigation island.
                frame.grid(row=2, column=0, sticky="nsew")
            else:
                # CTk scaling replays grid() even after grid_remove(); forgetting
                # clears that saved call, keeping inactive pages unmapped.
                frame.grid_forget()
            # Failed layout operations must remain eligible for a render retry.
            cache[_GRIDDED] = visible
        self._rendered_page = active_page
        return True

    def _render_log_records(
        self,
        records: tuple[GuiLogRecord, ...],
        warnings: tuple[str, ...],
    ) -> None:
        layout = self.__dict__.get("_layout")
        if layout is None:
            self._apply_log_records(records, warnings)
        elif layout.resizing:
            # A newer message may arrive before this job runs after release.
            # Re-read the presenter rather than retaining an older record tuple.
            layout.request((self, "logs"), self._render_latest_logs)
        else:
            with layout.batch():
                self._apply_log_records(records, warnings)

    def _apply_log_records(
        self, records: tuple[GuiLogRecord, ...], warnings: tuple[str, ...],
    ) -> None:
        """Apply one retained record batch; geometry settles after its mutations."""
        self._apply_options(
            self._logs_warning_label,
            text=f"Logs warning: {warnings[-1]}" if warnings else "",
        )
        self._set_gridded(self._logs_warning_label, bool(warnings))
        retained = {record.stable_key for record in records}
        for key in tuple(self._log_cards):
            if key in retained:
                continue
            self._discard_log_card(key)

        self._set_gridded(self._logs_empty_label, not records)

        for row, record in enumerate(records):
            key = record.stable_key
            view = self._log_cards.get(key)
            if self._rendered_log_revisions.get(key) != record.revision:
                if view is None:
                    view = self._create_log_card(record)
                    self._log_cards[key] = view
                else:
                    # Updated in place; a failure leaves the card registered so
                    # the retry diffs against the widgets actually on screen.
                    view.update(record)
                self._rendered_log_revisions[key] = record.revision
            assert view is not None
            view.set_feedback(self._log_feedback.get(key, ""))
            # Re-gridding an unmoved card forces the scrollable frame to
            # recompute its layout, so only a genuine row change is applied.
            if self._rendered_log_rows.get(key) == row:
                continue
            view.frame.grid(
                row=row,
                column=0,
                # Cards align with the island title; the scrollbar column is the right margin.
                padx=(ISLAND_PAD, 0),
                pady=(2, 4),
                sticky="ew",
            )
            self._rendered_log_rows[key] = row

    def _discard_log_card(self, key: GuiLogKey) -> None:
        view = self._log_cards.pop(key, None)
        if view is not None:
            view.frame.destroy()
        self._rendered_log_revisions.pop(key, None)
        self._rendered_log_rows.pop(key, None)
        # Cards persist across revisions, so only eviction clears copy feedback.
        self._log_feedback.pop(key, None)

    def _create_log_card(self, record: GuiLogRecord) -> LogCardView:
        # CTkFrame defaults to a 200-unit requested height; a minimal request
        # lets the grid derive each card's height solely from its visible rows.
        frame = ctk.CTkFrame(
            self._logs_scroll,
            height=1,
            corner_radius=FIELD_RADIUS,
            border_width=1,
            border_color=LIST_EDGE,
        )
        try:
            return self._populate_log_card(record, frame)
        except Exception:
            # Retries must not leak half-built widget trees.
            frame.destroy()
            raise

    def _populate_log_card(
        self,
        record: GuiLogRecord,
        frame: ctk.CTkFrame,
    ) -> LogCardView:
        """Build the persistent card; later revisions update it in place."""

        key = record.stable_key
        return LogCardView(
            frame,
            record,
            feedback_text=self._log_feedback.get(key, ""),
            on_copy=lambda: self._copy_log_record(key),
        )

    def _record_startup_duration(self, model_id: QualityModelId) -> None:
        """Save one successful cold bootstrap in the selected model's bucket."""

        started = self._startup_started_monotonic
        if started is None:
            return
        self._startup_started_monotonic = None
        duration_seconds = max(0.0, time.monotonic() - started)
        self._record_model_duration(model_id, duration_seconds)

    def _record_model_duration(
        self,
        model_id: QualityModelId,
        duration_seconds: float,
    ) -> None:
        """Persist one successful bootstrap, reload, or restoration duration."""

        self._startup_timing_history = self._startup_timing_history.record(
            model_id,
            duration_seconds,
        )
        save_startup_timing_history(self._startup_timing_history)

    def _splash_progress_fraction(self) -> float:
        """Estimate loading progress from the mean duration of the last two runs."""

        started = self._startup_started_monotonic
        if self._presenter.state.phase != "loading" or started is None:
            return max(0.0, min(1.0, self._presenter.state.progress_fraction))
        elapsed_seconds = max(0.0, time.monotonic() - started)
        model_id = self._timing_model_id
        target_seconds = (
            self._startup_timing_history.history_for(model_id).target_seconds
            if model_id is not None
            else DEFAULT_STARTUP_TARGET_SECONDS
        )
        if target_seconds <= 0:
            return 1.0
        # Let the estimate fill the bar; worker readiness still controls handoff.
        return min(1.0, elapsed_seconds / target_seconds)

    def _render_splash(self) -> None:
        widgets = (
            self._splash,
            self._splash_title_label,
            self._splash_progress_bar,
            self._splash_details,
            self._splash_stage_label,
            self._splash_detail_label,
            self._splash_diagnostics,
            self._splash_retry_button,
            self._splash_quit_button,
            self._splash_force_exit_button,
        )
        if any(widget is None for widget in widgets):
            return
        splash = self._splash
        title_label = self._splash_title_label
        progress_bar = self._splash_progress_bar
        details = self._splash_details
        stage_label = self._splash_stage_label
        detail_label = self._splash_detail_label
        diagnostics = self._splash_diagnostics
        retry_button = self._splash_retry_button
        quit_button = self._splash_quit_button
        force_exit_button = self._splash_force_exit_button
        assert splash is not None
        assert title_label is not None
        assert progress_bar is not None
        assert details is not None
        assert stage_label is not None
        assert detail_label is not None
        assert diagnostics is not None
        assert retry_button is not None
        assert quit_button is not None
        assert force_exit_button is not None

        splash_caption = self.__dict__.get("_splash_caption")
        if splash_caption is not None:
            splash_caption.check()
        state = self._presenter.state
        handoff_error = self._surface_controller.handoff_error
        show_details = self._closing or state.phase == "failed" or handoff_error is not None
        # Swap the entire row so a retry or DPI change cannot expose stale diagnostics.
        self._set_gridded(
            details, show_details, row=1, column=0, columnspan=2,
            padx=ISLAND_PAD, pady=(0, ISLAND_PAD), sticky="nsew",
        )
        self._set_gridded(
            progress_bar, not show_details, row=1, column=0, columnspan=2,
            padx=ISLAND_PAD, pady=(4, ISLAND_PAD), sticky="ew",
        )
        if not show_details:
            self._set_splash_progress(progress_bar, self._splash_progress_fraction())
        show_microphone = (
            state.phase == "failed"
            and not self._closing
            and handoff_error is None
            and self._splash_microphone_missing()
        )
        if self._splash_microphone is not None:
            self._set_gridded(self._splash_microphone, show_microphone)
            if show_microphone:
                self._render_splash_microphone()

        if self._closing:
            self._set_splash_height(splash, _SPLASH_CLOSING_HEIGHT)
            self._set_splash_title(splash, "Voice Muffin — Closing")
            self._apply_options(title_label, text="Closing Voice Muffin…")
            self._apply_options(
                stage_label,
                text="Waiting for background workers to stop",
            )
            self._apply_options(
                detail_label,
                text=(
                    "A Force Exit option appears if shutdown exceeds seven seconds."
                ),
            )
            self._set_gridded(diagnostics, False)
            self._set_gridded(retry_button, False)
            self._set_gridded(quit_button, False)
            self._set_gridded(
                force_exit_button,
                self._force_exit_available and self._shutdown_surface == "splash",
            )
            return

        if state.phase == "loading" and state.reload_phase is not None:
            action = "Reloading" if state.reload_phase == "reloading" else "Restoring"
            target = state.reload_target_model_id
            target_name = (
                quality_model_definition(target).display_name
                if target is not None
                else "quality model"
            )
            self._set_splash_title(splash, f"Voice Muffin — {action}")
            self._apply_options(title_label, text=f"{action} {target_name}…")
        else:
            self._set_splash_title(splash, "Voice Muffin — Starting")
            self._apply_options(title_label, text="Starting Voice Muffin…")
        self._set_gridded(force_exit_button, False)
        if handoff_error is not None:
            self._set_splash_height(splash, _SPLASH_DIAGNOSTIC_HEIGHT)
            self._apply_options(stage_label, text="Display stage: main_window")
            self._apply_options(detail_label, text=handoff_error)
            self._set_splash_diagnostics(
                "stage=main_window\n"
                f"exception={handoff_error}\n"
                "retry_scope=display_only"
            )
            self._set_gridded(diagnostics, True)
            self._apply_options(
                retry_button,
                text="Retry display",
                command=self._on_retry_display,
            )
            self._set_gridded(retry_button, True)
            self._set_gridded(quit_button, True)
            return

        if state.phase == "failed":
            self._set_splash_height(splash, _SPLASH_DIAGNOSTIC_HEIGHT)
            failure_stage = state.failure_stage or "unknown"
            error_text = state.error_text or "Unknown startup failure"
            self._apply_options(
                stage_label,
                text=f"Failure stage: {failure_stage}",
            )
            self._apply_options(detail_label, text=error_text)
            diagnostic_lines = [
                f"stage={failure_stage}",
                f"exception={error_text}",
                "pack_diagnostics:",
            ]
            diagnostic_lines.extend(state.pack_diagnostics or ("(none)",))
            self._set_splash_diagnostics("\n".join(diagnostic_lines))
            self._set_gridded(diagnostics, True)
            self._apply_options(retry_button, text="Retry", command=self._on_retry)
            self._set_gridded(retry_button, True)
            self._set_gridded(quit_button, True)
            return

        self._set_splash_height(splash, _SPLASH_COMPACT_HEIGHT)

    def _set_splash_progress(self, progress_bar: Any, fraction: float) -> None:
        # CTkProgressBar.set repaints unconditionally, including at rest.
        cache = self._applied_options.setdefault(progress_bar, {})
        if cache.get("fraction", _UNSET) == fraction:
            return
        cache["fraction"] = fraction
        progress_bar.set(fraction)

    def _set_splash_title(self, splash: Any, text: str) -> None:
        # Re-setting the window-manager title on every pump makes the splash
        # title bar visibly churn on Windows.
        cache = self._applied_options.setdefault(splash, {})
        if cache.get("title", _UNSET) == text:
            return
        cache["title"] = text
        splash.title(text)
        caption = self.__dict__.get("_splash_caption")
        if caption is not None:
            caption.title_bar.set_title(text)

    def _set_splash_height(self, splash: Any, height: int) -> None:
        """Resize only when switching between compact and diagnostic splash views."""

        caption = self.__dict__.get("_splash_caption")
        # With its own caption the window's size includes the title bar.
        strip = TitleBar.HEIGHT if caption is not None and not caption.failed else 0
        geometry = f"{_SPLASH_WIDTH}x{height + strip}"
        cache = self._applied_options.setdefault(splash, {})
        if cache.get("geometry", _UNSET) == geometry:
            return
        cache["geometry"] = geometry
        splash.geometry(geometry)

    def _resize_splash_for_caption(self) -> None:
        splash, caption = self._splash, self.__dict__.get("_splash_caption")
        if splash is None or caption is None or caption.failed:
            return
        geometry = self._applied_options.get(splash, {}).get("geometry")
        if isinstance(geometry, str):
            splash.geometry(geometry)

    def _set_splash_diagnostics(self, text: str) -> None:
        diagnostics = self._splash_diagnostics
        if diagnostics is None:
            return
        if self._rendered_splash_diagnostics == text:
            return
        diagnostics.configure(state="normal")
        diagnostics.delete("1.0", "end")
        diagnostics.insert("1.0", text)
        diagnostics.configure(state="disabled")
        self._rendered_splash_diagnostics = text

    def _assert_tk_thread(self) -> None:
        if threading.get_ident() != self._tk_thread_id:
            raise RuntimeError("GUI widgets may only be touched on the Tk main thread")


def _settings_target_check() -> Callable[[Path], None] | None:
    """Keep the settings writer out of a frozen copy's managed application root."""

    if sys.platform != "win32" or not getattr(sys, "frozen", False):
        return None
    from voice_muffin.platform.windows.install_layout import active_layout, within

    layout = active_layout
    if layout is None:
        return None

    def check(target: Path) -> None:
        if within(target, layout.root):
            raise ValueError(f"settings file resolves inside the application root: {target}")

    return check


def _open_folder(path: Path) -> None:
    """Show a store's folder in the file manager; the user edits nothing by this."""

    path.mkdir(parents=True, exist_ok=True)
    open_folder(path)


def launch(
    *,
    config_path: Path,
    live: bool = True,
    show_home_diagnostics: bool = False,
    settings_path: Path | None = None,
    model_roots: ModelSearchRoots | None = None,
    path_policy: PathPolicy | None = None,
    updates: UpdateService | Unavailable | None = None,
    acceleration: bool = False,
) -> None:
    diagnostics = GuiRunDiagnostics()
    try:
        diagnostics.start(config_path, live=live)
        with manual_collection():
            app = VoiceMuffinShell(
                config_path=config_path, live=live, show_home_diagnostics=show_home_diagnostics,
                diagnostics=diagnostics, settings_path=settings_path, model_roots=model_roots,
                path_policy=path_policy, updates=updates, acceleration=acceleration,
            )
            TkGarbageCollector(app)
            app.mainloop()
        diagnostics.record("mainloop_returned")
    finally:
        diagnostics.close()


__all__ = ["VoiceMuffinShell", "launch"]
