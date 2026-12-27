# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Clickable, nonactivating Windows correction chooser."""

from __future__ import annotations

import ctypes
import math
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from ctypes import wintypes
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol

from voice_muffin.context.model import Rect
from voice_muffin.core.grid import FontScaleMultipliers, normalize_font_scale_multipliers
from voice_muffin.platform.caret_geometry import CaretAnchor
from voice_muffin.platform.correction_chooser import (
    ChooserPlacementKind,
    ColumnLayout,
    CorrectionChooserAck,
    CorrectionChooserChoice,
    CorrectionChooserColumnLayout,
    CorrectionChooserColumnView,
    CorrectionChooserDiagnostics,
    CorrectionChooserInputObservation,
    CorrectionChooserPicks,
    CorrectionChooserRow,
    CorrectionChooserSnapshot,
    CorrectionChooserTextLayout,
    PanelLayout,
    PanelText,
    PanelTextRole,
    chooser_text_layout_evidence,
    column_hit_rects,
    effective_chooser_font_px,
    hit_test_chooser_rows,
    layout_chooser_panel,
    layout_column_view,
    place_correction_chooser,
    size_column_popup,
    validate_chooser_notice,
    validate_chooser_snapshot,
)
from voice_muffin.platform.correction_text import (
    CHOOSER_HEADING_FONT_FAMILY,
    CHOOSER_PROSE_FONT_FAMILY,
    build_utf16_index_map,
    expand_span_to_graphemes,
    locate_chooser_font,
)
from voice_muffin.platform.windows.card_frame import (
    CardShape,
    Pixel,
    card_edges,
    round_card_corners,
)
from voice_muffin.platform.windows.layered_window import (
    _AC_SRC_ALPHA,
    _AC_SRC_OVER,
    _BI_RGB,
    _BITMAPINFO,
    _BITMAPINFOHEADER,
    _BLENDFUNCTION,
    _CLIP_DEFAULT_PRECIS,
    _DEFAULT_CHARSET,
    _DIB_RGB_COLORS,
    _DT_CENTER,
    _DT_SINGLELINE,
    _DT_VCENTER,
    _FW_NORMAL,
    _HWND_TOPMOST,
    _MDT_EFFECTIVE_DPI,
    _MONITOR_DEFAULTTONEAREST,
    _OUT_DEFAULT_PRECIS,
    _POINT,
    _SIZE,
    _SWP_NOACTIVATE,
    _SWP_SHOWWINDOW,
    _ULW_ALPHA,
    CORRECTION_CHOOSER_WINDOW_EX_STYLE,
    LayeredWindowHost,
    RendererSurface,
    _handle_value,
    _win_error,
)
from voice_muffin.platform.windows.uniscribe import (
    ScriptSize,
    ShapedLine,
    ShapedParagraph,
    UniscribeAnalysis,
    UniscribeTextShaper,
)

_FR_PRIVATE = 0x10
_DEFAULT_QUALITY = 0
_DEFAULT_PITCH = 0
_WM_MOUSEMOVE = 0x0200
_WM_LBUTTONDOWN = 0x0201
_WM_LBUTTONUP = 0x0202
_WM_MOUSEWHEEL = 0x020A
_WM_MOUSELEAVE = 0x02A3
_TME_LEAVE = 0x00000002
_MK_LBUTTON = 0x0001
_TRANSPARENT = 1
_OPAQUE = 2
_MONITORINFOF_PRIMARY = 1
_MAX_CHOOSER_COMMANDS = 16
_MAX_CHOICES_QUEUED = 32
# Compact layout: rows nearly touch; alternating row fills keep them distinct.
_ROW_PADDING_DIP = 1
# Clears the outline above the content, and the outline and its shadow below it.
_VERTICAL_MARGIN_DIP = 6
_NOTICE_PADDING_X_DIP = 12
_NOTICE_PADDING_Y_DIP = 6
# The GUI cards' measures (gui/theme.py), with a tighter corner for a small pop-up.
_CARD_RADIUS_DIP, _CARD_STROKE_DIP, _CARD_SHADOW_DIP = 10, 2, 3
# The naming panel is as large as a GUI card; its tiles look like GUI buttons.
_PANEL_RADIUS_DIP, _PANEL_TILE_RADIUS_DIP = 14, 9
_BADGE_RADIUS_DIP = 3
# Column view (M132D): at rest an alternative is a tile with its label on a
# badge; on hover or when picked the whole tile, label included, takes one
# colour. The word a pick replaces is dimmed and struck, and the Done footer
# sits below the scrolled content.
_COLUMN_GAP_DIP = 3
_COLUMN_LABEL_GAP_DIP = 4
_COLUMN_LABEL_PADDING_DIP = 3
# Clear room each side of a contested word, inside its column's rules.
_COLUMN_SLOT_MARGIN_DIP = 6
_DONE_FOOTER_DIP = 28
# The footer is also the Done button; it tells a speaker what to say.
_DONE_CAPTION = 'Say letters or numbers to toggle, then "done" or "cancel"'
_DT_WORDBREAK = 0x00000010
_DT_CALCRECT = 0x00000400
_DT_NOPREFIX = 0x00000800
_DT_EDITCONTROL = 0x00002000
_DT_END_ELLIPSIS = 0x00008000
_FW_SEMIBOLD = 600
# Prompt panel (the application prompt). Wrapped text breaks between words,
# and like an edit control inside a word too long for the line (a path).
_PANEL_WRAPPED = _DT_WORDBREAK | _DT_EDITCONTROL | _DT_NOPREFIX
_PANEL_SINGLE_LINE = _DT_SINGLELINE | _DT_NOPREFIX
# Its spacing is designed around a 14 px body and grows with the chooser font.
_PANEL_DESIGN_FONT_PX = 14
_PANEL_MAX_WIDTH = 840
_PANEL_SCREEN_MARGIN = 16
# Each text role's size as a multiple of the chooser font, and whether it is
# set in the heading face.
_PANEL_ROLES: dict[PanelTextRole, tuple[float, bool]] = {
    "heading": (1.7, True), "label": (0.8, True), "strong": (1.5, True), "body": (1.15, False),
    "dim": (1.0, False), "tile": (1.43, True), "note": (0.93, False), "footer": (1.0, False),
}
# Premultiplied black at this alpha dims the work area behind a panel.
_PANEL_BACKDROP_ALPHA = 115


@dataclass(frozen=True)
class ChooserPalette:
    """Every colour the chooser paints, as 0xRRGGBB (`_fill` takes these; text
    colours go through `_colorref`)."""

    background: int
    outline: int
    text: int
    # Prompt panel: the title band along its top.
    heading_fill: int
    heading_text: int
    # Column view: the band behind each line of the dictated text, its text,
    # and the dimmed, struck word a pick replaces.
    sentence_fill: int
    sentence_text: int
    struck: int
    # Column view: the band behind each column, from the top of its line's
    # alternatives down to its word, and the rules on its two sides; None
    # draws neither.
    column_fill: int | None
    column_rule: int | None
    tile: int
    hover: int
    picked: int
    picked_text: int
    label: int
    label_text: int
    footer: int
    footer_text: int
    row_even: int
    row_odd: int
    tag_text: int
    marker: int
    scroll: int
    scroll_idle: int
    scroll_text: int
    scroll_text_idle: int
    # Prompt panel: the hairlines between its sections and beside its tiles.
    # Its tiles use tile/hover.
    rule: int


# The GUI's light theme (gui/theme.py): a cream card outlined in dark brown, with
# gold for picks. The dictated text is reversed out of a dark band so it holds
# the eye, each contested word's column is a beige band ruled on both sides, and
# the Done footer recedes.
CHOOSER_PALETTE = ChooserPalette(
    background=0xFFFBF2, outline=0x35221A, text=0x35221A,
    heading_fill=0xFFE19B, heading_text=0x35221A,
    sentence_fill=0x35221A, sentence_text=0xFFFBF2, struck=0xA89686,
    column_fill=0xF3EADD, column_rule=0xBFA181, rule=0xDFD1BD,
    # A pick is a deeper gold than the pointer's butter, so both read at once.
    tile=0xF3EADD, hover=0xFFE19B, picked=0xF2B544, picked_text=0x35221A,
    label=0x35221A, label_text=0xFFFBF2,
    footer=0xFBF2E1, footer_text=0x69584C,
    row_even=0xFFFBF2, row_odd=0xFBF2E1, tag_text=0x69584C, marker=0xD90000,
    scroll=0xEAC6A2, scroll_idle=0xF3EADD, scroll_text=0x35221A, scroll_text_idle=0xBFA181,
)


class _TRACKMOUSEEVENT(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("hwndTrack", wintypes.HWND),
        ("dwHoverTime", wintypes.DWORD),
    ]


class _MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
    ]


@dataclass(frozen=True)
class ChooserPaintResult:
    popup_rect: Rect
    work_area: Rect
    dpi: int
    placement: ChooserPlacementKind
    scroll_position: int
    row_rects: tuple[tuple[int, Rect], ...]
    layouts: tuple[CorrectionChooserTextLayout, ...]
    selected_multiplier: int | float
    effective_font_px: int
    layout_ms: float = 0.0
    paint_ms: float = 0.0
    present_ms: float = 0.0
    # Column view only: the Done footer's hit target and the painted geometry.
    done_rect: Rect | None = None
    column_layout: CorrectionChooserColumnLayout | None = None


@dataclass(frozen=True)
class NativeChooserEvent:
    kind: Literal["choice", "scroll", "observation", "hover", "notice_dismissed"]
    choice: CorrectionChooserChoice | None = None
    scroll_delta: int = 0
    observation: CorrectionChooserInputObservation | None = None

    def __post_init__(self) -> None:
        if self.kind == "choice" and self.choice is None:
            raise ValueError("a native chooser choice event requires a choice")
        if self.kind == "scroll" and self.scroll_delta == 0:
            raise ValueError("a native chooser scroll event requires a delta")
        if self.kind == "observation" and self.observation is None:
            raise ValueError("a native chooser observation needs input evidence")


class CorrectionChooserBindings(Protocol):
    """Native seam kept fakeable without transporting HWND/COM ownership."""

    def initialize(
        self,
        font_size_px: int,
        font_scale_multipliers: FontScaleMultipliers,
    ) -> RendererSurface: ...

    def paint(self, snapshot: CorrectionChooserSnapshot) -> ChooserPaintResult: ...

    def paint_notice(self, anchor: CaretAnchor, text: str) -> ChooserPaintResult: ...

    def scroll(self, delta: int) -> ChooserPaintResult | None: ...

    def refresh_hover(self) -> ChooserPaintResult | None: ...

    def update_picks(self, picks: tuple[int, ...]) -> ChooserPaintResult | None: ...

    def hide(self) -> None: ...

    def pump_messages(self) -> bool: ...

    def drain_events(self) -> tuple[NativeChooserEvent, ...]: ...

    def request_stop(self) -> None: ...

    def destroy(self) -> None: ...


@dataclass
class _ChooserCommand:
    action: Literal["show", "hide", "scroll", "stop", "notice", "update"]
    token: int
    snapshot: CorrectionChooserSnapshot | None = None
    picks: CorrectionChooserPicks | None = None
    scroll_delta: int = 0
    notice: tuple[CaretAnchor, str, float] | None = None
    done: threading.Event | None = None
    cancelled: threading.Event | None = None
    ack: CorrectionChooserAck | None = None


class WindowsCorrectionChooserRenderer:
    """Epoch-addressed popup and message loop on one native UI thread."""

    def __init__(
        self,
        *,
        font_size_px: int,
        font_scale_multipliers: FontScaleMultipliers,
        max_choices: int,
        acknowledgement_timeout_ms: int,
        bindings: CorrectionChooserBindings | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        thread_factory: Callable[..., threading.Thread] = threading.Thread,
    ) -> None:
        for name, value in (
            ("font_size_px", font_size_px),
            ("max_choices", max_choices),
            ("acknowledgement_timeout_ms", acknowledgement_timeout_ms),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if max_choices > 99:
            raise ValueError("max_choices must not exceed 99")
        self._font_size_px = font_size_px
        self._font_scale_multipliers = normalize_font_scale_multipliers(
            font_scale_multipliers,
            field="lexicon.chooser.font_scale_multipliers",
        )
        self._max_choices = max_choices
        self._ack_timeout = acknowledgement_timeout_ms / 1000.0
        self._bindings = bindings or CtypesCorrectionChooserBindings(
            monotonic=monotonic,
        )
        self._monotonic = monotonic
        self._thread_factory = thread_factory
        self._commands: queue.Queue[_ChooserCommand] = queue.Queue(
            maxsize=_MAX_CHOOSER_COMMANDS
        )
        self._choices: deque[CorrectionChooserChoice] = deque(
            maxlen=_MAX_CHOICES_QUEUED
        )
        self._input_observations: deque[CorrectionChooserInputObservation] = deque(maxlen=128)
        self._lock = threading.RLock()
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._stop_requested = False
        self._running = False
        self._visible = False
        self._window_handle: int | None = None
        self._current_epoch: int | None = None
        self._highest_submitted_epoch = 0
        self._token = 0
        self._paint_result: ChooserPaintResult | None = None
        # Renderer-thread only: when the transient notice must hide itself.
        self._notice_deadline: float | None = None
        self._commands_processed = 0
        self._rejected_stale_clicks = 0
        self._coalesced_scrolls = 0
        self._failures = 0
        self._last_error = ""
        self._requested_prose_face = CHOOSER_PROSE_FONT_FAMILY
        self._resolved_prose_face = ""
        self._prose_font_fallback = False
        self._prose_font_detail = ""

    def start(self) -> CorrectionChooserDiagnostics:
        with self._lock:
            if self._thread is not None:
                return self._diagnostics_locked()
            thread = self._thread_factory(
                target=self._run,
                name="voice-muffin-correction-chooser",
                daemon=False,
            )
            self._thread = thread
            thread.start()
        if not self._ready.wait(self._ack_timeout):
            self._record_failure("correction_chooser_start_timeout")
        return self.diagnostics()

    def show(self, snapshot: CorrectionChooserSnapshot) -> CorrectionChooserAck:
        validate_chooser_snapshot(snapshot, max_choices=self._max_choices)
        with self._lock:
            if snapshot.epoch <= self._highest_submitted_epoch:
                return self._ack(
                    "show",
                    "stale",
                    requested_epoch=snapshot.epoch,
                    detail="correction_chooser_stale_epoch",
                )
            self._highest_submitted_epoch = snapshot.epoch
            self._token += 1
            token = self._token
            self._choices.clear()
            self._input_observations.clear()
        if self._thread is None:
            self.start()
        return self._submit(_ChooserCommand("show", token, snapshot=snapshot))

    def hide(self) -> CorrectionChooserAck:
        with self._lock:
            self._token += 1
            token = self._token
            self._choices.clear()
            self._input_observations.clear()
            thread = self._thread
        if thread is None:
            return self._ack("hide", "hidden")
        return self._submit(_ChooserCommand("hide", token))

    def update(self, picks: CorrectionChooserPicks) -> CorrectionChooserAck:
        """Redraw the open column view's picks in place: same epoch, layout, scroll and targets (C112)."""
        if not isinstance(picks, CorrectionChooserPicks):
            raise TypeError("chooser update request must be CorrectionChooserPicks")
        with self._lock:
            if not self._visible or picks.epoch != self._current_epoch:
                return self._ack(
                    "update", "stale", requested_epoch=picks.epoch,
                    detail="correction_chooser_update_not_current",
                )
            # Neither queued clicks nor input evidence are cleared: the offer is unchanged.
            token = self._token
        return self._submit(_ChooserCommand("update", token, picks=picks))

    def show_notice(
        self, anchor: CaretAnchor, text: str, duration_s: float,
    ) -> CorrectionChooserAck:
        """Replace any frame with one choice-free line; it hides on its timer or a direct click."""
        validate_chooser_notice(anchor, text, duration_s)
        with self._lock:
            self._token += 1
            token = self._token
            self._choices.clear()
            self._input_observations.clear()
        if self._thread is None:
            self.start()
        return self._submit(
            _ChooserCommand("notice", token, notice=(anchor, text, float(duration_s)))
        )

    def scroll(self, delta: int) -> CorrectionChooserAck:
        """Internal/devtool scroll request; positive values move content down."""

        if type(delta) is not int or delta == 0:
            raise ValueError("chooser scroll delta must be a nonzero integer")
        with self._lock:
            token = self._token
        return self._submit(_ChooserCommand("scroll", token, scroll_delta=delta))

    def drain_choices(self) -> tuple[CorrectionChooserChoice, ...]:
        with self._lock:
            current = self._current_epoch if self._visible else None
            accepted = tuple(
                choice for choice in self._choices if choice.epoch == current
            )
            self._rejected_stale_clicks += len(self._choices) - len(accepted)
            self._choices.clear()
            return accepted

    def drain_input_observations(self) -> tuple[CorrectionChooserInputObservation, ...]:
        with self._lock:
            accepted = tuple(self._input_observations)
            self._input_observations.clear()
            return accepted

    def diagnostics(self) -> CorrectionChooserDiagnostics:
        with self._lock:
            return self._diagnostics_locked()

    def stop(self, deadline_monotonic: float) -> bool:
        if (
            not isinstance(deadline_monotonic, int | float)
            or isinstance(deadline_monotonic, bool)
        ):
            raise TypeError("renderer stop deadline must be numeric")
        with self._lock:
            thread = self._thread
            running = self._running
            self._stop_requested = True
            self._token += 1
            token = self._token
            self._choices.clear()
        if thread is None:
            return True
        if running:
            remaining = max(0.0, deadline_monotonic - self._monotonic())
            wait_timeout = min(self._ack_timeout, remaining)
            command = _ChooserCommand("stop", token)
            self._submit(command, timeout=wait_timeout)
        remaining = max(0.0, deadline_monotonic - self._monotonic())
        thread.join(timeout=remaining)
        if thread.is_alive():
            try:
                self._bindings.request_stop()
            except Exception as error:  # noqa: BLE001
                self._record_failure(_exception_detail("chooser_stop_request", error))
            return False
        return True

    def _submit(
        self,
        command: _ChooserCommand,
        *,
        timeout: float | None = None,
    ) -> CorrectionChooserAck:
        with self._lock:
            if not self._running:
                return self._ack(
                    command.action,
                    "failed",
                    requested_epoch=(
                        _requested_epoch(command)
                    ),
                    detail=self._last_error or "correction_chooser_not_running",
                )
        done = threading.Event()
        cancelled = threading.Event()
        command.done = done
        command.cancelled = cancelled
        try:
            self._commands.put_nowait(command)
        except queue.Full:
            self._record_failure("correction_chooser_command_queue_full")
            return self._ack(
                command.action,
                "failed",
                requested_epoch=_requested_epoch(command),
                detail="correction_chooser_command_queue_full",
            )
        wait_timeout = self._ack_timeout if timeout is None else max(0.0, timeout)
        if not done.wait(wait_timeout):
            cancelled.set()
            self._record_failure(f"correction_chooser_{command.action}_ack_timeout")
            return self._ack(
                command.action,
                "timeout",
                requested_epoch=_requested_epoch(command),
                detail=f"correction_chooser_{command.action}_ack_timeout",
            )
        assert command.ack is not None
        return command.ack

    def _run(self) -> None:
        try:
            surface = self._bindings.initialize(
                self._font_size_px,
                self._font_scale_multipliers,
            )
            self._refresh_font_diagnostics()
            with self._lock:
                self._running = not self._stop_requested
                self._window_handle = surface.window_handle
            self._ready.set()
            keep_running = not self._stop_requested
            while keep_running:
                try:
                    command = self._commands.get(timeout=0.008)
                except queue.Empty:
                    command = None
                if command is not None:
                    keep_running = self._process_command(command)
                if keep_running:
                    if not self._bindings.pump_messages():
                        raise RuntimeError("chooser message loop exited unexpectedly")
                    self._process_native_events()
                    self._expire_notice()
        except Exception as error:  # noqa: BLE001
            self._record_failure(_exception_detail("chooser_renderer_thread", error))
        finally:
            try:
                self._bindings.destroy()
            except Exception as error:  # noqa: BLE001
                self._record_failure(_exception_detail("chooser_renderer_destroy", error))
            with self._lock:
                self._running = False
                self._visible = False
                self._window_handle = None
                self._current_epoch = None
                self._paint_result = None
                self._choices.clear()
            self._ready.set()
            self._fail_waiting_commands()

    def _process_command(self, command: _ChooserCommand) -> bool:
        started = self._monotonic()
        status: Literal["shown", "hidden", "stopped", "stale", "failed"]
        detail = ""
        keep_running = True
        result: ChooserPaintResult | None = None
        requested_epoch = _requested_epoch(command)
        try:
            if command.cancelled is not None and command.cancelled.is_set():
                status, detail = "stale", "correction_chooser_request_cancelled"
            elif command.action == "show":
                assert command.snapshot is not None
                with self._lock:
                    current_token = self._token
                if command.token != current_token:
                    status, detail = "stale", "correction_chooser_replaced_before_paint"
                else:
                    # A real offer replaces the notice; its timer must not hide the offer.
                    self._notice_deadline = None
                    result = self._bindings.paint(command.snapshot)
                    self._refresh_font_diagnostics()
                    with self._lock:
                        current_token = self._token
                    if (
                        command.token != current_token
                        or command.cancelled is not None
                        and command.cancelled.is_set()
                    ):
                        # A timed-out/replaced frame can never become visible again.
                        self._bindings.hide()
                        status, detail = "stale", "correction_chooser_late_frame_discarded"
                    else:
                        status = "shown"
                        with self._lock:
                            self._visible = True
                            self._current_epoch = command.snapshot.epoch
                            self._paint_result = result
            elif command.action == "notice":
                assert command.notice is not None
                anchor, text, duration_s = command.notice
                with self._lock:
                    current_token = self._token
                if command.token != current_token:
                    status, detail = "stale", "correction_chooser_replaced_before_paint"
                else:
                    self._notice_deadline = None
                    # Notice geometry is evidence for this ack only, never an offer layout.
                    result = self._bindings.paint_notice(anchor, text)
                    with self._lock:
                        current_token = self._token
                        # A notice carries no rows, so it never counts as a visible offer.
                        self._visible = False
                        self._current_epoch = None
                        self._paint_result = None
                    if (
                        command.token != current_token
                        or command.cancelled is not None
                        and command.cancelled.is_set()
                    ):
                        self._bindings.hide()
                        status, detail = "stale", "correction_chooser_late_frame_discarded"
                    else:
                        status = "shown"
                        self._notice_deadline = self._monotonic() + duration_s
            elif command.action == "hide":
                self._notice_deadline = None
                self._bindings.hide()
                status = "hidden"
                with self._lock:
                    self._visible = False
                    self._current_epoch = None
                    self._paint_result = None
                    self._choices.clear()
            elif command.action == "update":
                assert command.picks is not None
                with self._lock:
                    current_token = self._token
                    current = self._visible and command.picks.epoch == self._current_epoch
                if command.token != current_token or not current:
                    status, detail = "stale", "correction_chooser_update_not_current"
                else:
                    result = self._bindings.update_picks(command.picks.picks)
                    if result is None:
                        status, detail = "stale", "correction_chooser_update_not_column_view"
                    else:
                        status = "shown"
                        with self._lock:
                            self._paint_result = result
            elif command.action == "scroll":
                with self._lock:
                    current_token = self._token
                    visible = self._visible
                if command.token != current_token or not visible:
                    status, detail = "stale", "correction_chooser_scroll_not_visible"
                else:
                    result = self._bindings.scroll(command.scroll_delta)
                    if result is None:
                        status, detail = "stale", "correction_chooser_scroll_at_edge"
                    else:
                        status = "shown"
                        with self._lock:
                            self._paint_result = result
            else:
                self._notice_deadline = None
                self._bindings.hide()
                status = "stopped"
                keep_running = False
                with self._lock:
                    self._visible = False
                    self._current_epoch = None
                    self._paint_result = None
                    self._choices.clear()
        except Exception as error:  # noqa: BLE001
            status = "failed"
            detail = _exception_detail(f"correction_chooser_{command.action}", error)
            self._record_failure(detail)
            if command.action in {"show", "scroll", "notice"}:
                self._notice_deadline = None
                try:
                    self._bindings.hide()
                except Exception as hide_error:  # noqa: BLE001
                    hide_detail = _exception_detail(
                        "correction_chooser_failure_hide",
                        hide_error,
                    )
                    detail = _bounded(f"{detail}; {hide_detail}")
                    self._record_failure(hide_detail)
                with self._lock:
                    self._visible = False
                    self._current_epoch = None
                    self._paint_result = None
                    self._choices.clear()
        with self._lock:
            self._commands_processed += 1
            if result is None:
                result = self._paint_result
            rendered_epoch = self._current_epoch
        command.ack = self._ack(
            command.action,
            status,
            requested_epoch=requested_epoch,
            rendered_epoch=rendered_epoch,
            detail=detail,
            elapsed_ms=max(0.0, (self._monotonic() - started) * 1000.0),
            result=result,
        )
        if command.done is not None:
            command.done.set()
        return keep_running

    def _expire_notice(self) -> None:
        deadline = self._notice_deadline
        if deadline is not None and self._monotonic() >= deadline:
            self._hide_notice("chooser_notice_expire")

    def _hide_notice(self, operation: str) -> None:
        self._notice_deadline = None
        try:
            self._bindings.hide()
        except Exception as error:  # noqa: BLE001
            self._record_failure(_exception_detail(operation, error))

    def _process_native_events(self) -> None:
        events = self._bindings.drain_events()
        if not events:
            return
        scroll_delta = sum(
            event.scroll_delta for event in events if event.kind == "scroll"
        )
        scroll_count = sum(event.kind == "scroll" for event in events)
        hover_changed = any(event.kind == "hover" for event in events)
        if scroll_count > 1:
            with self._lock:
                self._coalesced_scrolls += scroll_count - 1
        if scroll_delta or hover_changed:
            operation = "chooser_native_scroll" if scroll_delta else "chooser_native_hover"
            try:
                result = (
                    self._bindings.scroll(scroll_delta) if scroll_delta else None
                )
                # A scroll repaint already reflects the pointer's current row.
                if result is None and hover_changed:
                    result = self._bindings.refresh_hover()
            except Exception as error:  # noqa: BLE001
                self._record_failure(_exception_detail(operation, error))
                try:
                    self._bindings.hide()
                except Exception as hide_error:  # noqa: BLE001
                    self._record_failure(
                        _exception_detail("chooser_native_scroll_hide", hide_error)
                    )
                with self._lock:
                    self._visible = False
                    self._current_epoch = None
                    self._paint_result = None
                    self._choices.clear()
            else:
                if result is not None:
                    with self._lock:
                        self._paint_result = result
        for event in events:
            if event.kind == "notice_dismissed":
                # A deadline exists only while a notice is on screen; nothing else hides here.
                if self._notice_deadline is not None:
                    self._hide_notice("chooser_notice_dismiss")
                continue
            if event.kind == "observation" and event.observation is not None:
                with self._lock:
                    self._input_observations.append(event.observation)
                continue
            if event.kind != "choice" or event.choice is None:
                continue
            choice = event.choice
            with self._lock:
                # Every accepted click is delivered, several per epoch: the
                # column view stays open after a pick (C124). Only a click on
                # a replaced or hidden frame is stale.
                if not self._visible or choice.epoch != self._current_epoch:
                    self._rejected_stale_clicks += 1
                    continue
                if len(self._choices) == self._choices.maxlen:
                    self._choices.popleft()
                    self._rejected_stale_clicks += 1
                self._choices.append(choice)

    def _ack(
        self,
        action: Literal["show", "hide", "scroll", "stop", "notice", "update"],
        status: Literal[
            "ready", "shown", "hidden", "stopped", "stale", "unavailable", "failed", "timeout"
        ],
        *,
        requested_epoch: int | None = None,
        rendered_epoch: int | None = None,
        detail: str = "",
        elapsed_ms: float = 0.0,
        result: ChooserPaintResult | None = None,
    ) -> CorrectionChooserAck:
        with self._lock:
            window_handle = self._window_handle
            if rendered_epoch is None:
                rendered_epoch = self._current_epoch
            if result is None:
                result = self._paint_result
        return CorrectionChooserAck(
            action,
            status,
            requested_epoch,
            rendered_epoch,
            window_handle,
            max(0.0, self._monotonic()),
            elapsed_ms,
            _bounded(detail),
            None if result is None else result.popup_rect,
            None if result is None else result.work_area,
            None if result is None else result.dpi,
            None if result is None else result.placement,
            0.0 if result is None else result.layout_ms,
            0.0 if result is None else result.paint_ms,
            0.0 if result is None else result.present_ms,
        )

    def _diagnostics_locked(self) -> CorrectionChooserDiagnostics:
        result = self._paint_result
        return CorrectionChooserDiagnostics(
            True,
            running=self._running,
            visible=self._visible,
            window_handle=self._window_handle,
            current_epoch=self._current_epoch,
            popup_rect=None if result is None else result.popup_rect,
            work_area=None if result is None else result.work_area,
            dpi=None if result is None else result.dpi,
            scroll_position=0 if result is None else result.scroll_position,
            rejected_stale_clicks=self._rejected_stale_clicks,
            commands_processed=self._commands_processed,
            coalesced_scrolls=self._coalesced_scrolls,
            failures=self._failures,
            last_error=self._last_error,
            requested_prose_face=self._requested_prose_face,
            resolved_prose_face=self._resolved_prose_face,
            prose_font_fallback=self._prose_font_fallback,
            prose_font_detail=self._prose_font_detail,
            font_size_px=self._font_size_px,
            selected_multiplier=(
                None if result is None else result.selected_multiplier
            ),
            effective_font_px=None if result is None else result.effective_font_px,
            layouts=() if result is None else result.layouts,
            column_layout=None if result is None else result.column_layout,
        )

    def _fail_waiting_commands(self) -> None:
        while True:
            try:
                command = self._commands.get_nowait()
            except queue.Empty:
                return
            command.ack = self._ack(
                command.action,
                "failed",
                requested_epoch=_requested_epoch(command),
                detail=self._last_error or "correction_chooser_stopped",
            )
            if command.done is not None:
                command.done.set()

    def _record_failure(self, detail: str) -> None:
        with self._lock:
            self._failures += 1
            self._last_error = _bounded(detail)

    def _refresh_font_diagnostics(self) -> None:
        font_details = getattr(self._bindings, "font_diagnostics", None)
        if not callable(font_details):
            return
        details = tuple(font_details())
        if len(details) == 3:
            requested, resolved, fallback = details
            detail = ""
        elif len(details) == 4:
            requested, resolved, fallback, detail = details
        else:
            raise ValueError("chooser font diagnostics must contain three or four values")
        if (
            not isinstance(requested, str)
            or not isinstance(resolved, str)
            or type(fallback) is not bool
            or not isinstance(detail, str)
        ):
            raise TypeError("chooser font diagnostics contain invalid values")
        with self._lock:
            self._requested_prose_face = requested
            self._resolved_prose_face = resolved
            self._prose_font_fallback = fallback
            self._prose_font_detail = detail


@dataclass
class _NativeFrame:
    dc: int
    bitmap: int
    previous_bitmap: int
    bits: int
    width: int
    height: int
    stride: int


@dataclass
class _RowLayout:
    choice_index: int
    label: str
    text: str
    source: str
    changed_span: tuple[int, int]
    display_span: tuple[int, int]
    y: int
    height: int
    paragraph: ShapedParagraph
    tag: UniscribeAnalysis
    tag_size: ScriptSize

    def close(self) -> None:
        try:
            self.paragraph.close()
        finally:
            self.tag.close()


@dataclass
class _ColumnDraw:
    """Column-view runs shaped on the frame DC, and the layout that places them."""

    layout: ColumnLayout
    view: CorrectionChooserColumnView
    rows: tuple[CorrectionChooserRow, ...]
    origin: tuple[int, int]  # popup-local content (0, 0) before scrolling
    footer_height: int
    pieces: list[list[UniscribeAnalysis | None]]  # per piece, per text line
    labels: list[UniscribeAnalysis | None]  # by choice index
    texts: list[list[UniscribeAnalysis | None]]  # by choice index, per text line
    done: UniscribeAnalysis | None = None

    def close(self) -> None:
        failure: Exception | None = None
        analyses = (
            *(analysis for line in self.pieces for analysis in line), *self.labels,
            *(analysis for line in self.texts for analysis in line), self.done,
        )
        for analysis in analyses:
            if analysis is None:
                continue
            try:
                analysis.close()
            except Exception as error:  # noqa: BLE001
                failure = failure or error
        if failure is not None:
            raise failure


class CtypesCorrectionChooserBindings(LayeredWindowHost):
    """Opaque DIB painting, Uniscribe prose, and local row hit testing."""

    def __init__(
        self,
        user32: Any | None = None,
        gdi32: Any | None = None,
        usp10: Any | None = None,
        *,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        win_dll = getattr(ctypes, "WinDLL", None)
        if win_dll is None:
            raise OSError("ctypes.WinDLL is unavailable on this platform")
        self._win_dll = win_dll
        self._user32 = user32 or win_dll("user32", use_last_error=True)
        self._gdi32 = gdi32 or win_dll("gdi32", use_last_error=True)
        self._kernel32 = win_dll("kernel32", use_last_error=True)
        try:
            self._shcore = win_dll("shcore", use_last_error=True)
        except OSError:
            self._shcore = None
        super().__init__(
            self._user32,
            self._gdi32,
            self._win_dll,
            shcore=self._shcore,
            title="Voice Muffin Correction Chooser",
            interactive=True,
            initial_bounds=Rect(0, 0, 1, 1),
            message_handler=self._handle_input_message,
        )
        from voice_muffin.platform.windows.uniscribe import UniscribeApi

        self._shaper = UniscribeTextShaper(UniscribeApi(usp10))
        self._monotonic = monotonic
        self._font_size_px = 16
        self._font_scale_multipliers: FontScaleMultipliers = ((100, 1),)
        self._registered_fonts: list[str] = []
        self._fonts: dict[tuple[str, int, int, int], int] = {}  # family, dpi, size, weight
        self._heading_face_loaded = False
        self._frame: _NativeFrame | None = None
        self._measure_dc = 0
        self._snapshot: CorrectionChooserSnapshot | None = None
        self._rows: list[_RowLayout] = []
        self._content_height = 0
        self._viewport_top = 0
        self._viewport_height = 0
        self._content_origin_y = 0
        self._paint_result: ChooserPaintResult | None = None
        self._events: deque[NativeChooserEvent] = deque(maxlen=128)
        self._press: tuple[str, int, int] | None = None
        # Client-space pointer and the row painted as hovered for it.
        self._pointer: tuple[int, int] | None = None
        self._hovered_choice: int | None = None
        self._tracking_leave = False
        self._shown = False
        # While the notice is up, a press and release both on it dismiss it.
        self._notice_visible = False
        self._notice_press = False
        self._scroll_up_rect: Rect | None = None
        self._scroll_down_rect: Rect | None = None
        self._scroll_captions: dict[str, UniscribeAnalysis] = {}
        self._selected_fonts = (0, 0)
        self._current_effective_font_px = 1
        self._presented_input_timestamp_ms = 0
        # Column view (M132D): the picks drawn now, the shaped pieces, and Done.
        self._picks: tuple[int, ...] = ()
        self._column: _ColumnDraw | None = None
        self._done_rect: Rect | None = None
        # Prompt panel: its layout, where it sits in the frame, a font per role.
        self._panel: PanelLayout | None = None
        self._panel_origin = (0, 0)
        self._panel_fonts: dict[PanelTextRole, int] = {}
        self._requested_prose_face = CHOOSER_PROSE_FONT_FAMILY
        self._resolved_prose_face = ""
        self._prose_font_fallback = False
        self._prose_font_detail = ""
        self._configure_chooser_ctypes()

    def _configure_chooser_ctypes(self) -> None:
        self._gdi32.AddFontResourceExW.argtypes = (
            wintypes.LPCWSTR,
            wintypes.DWORD,
            ctypes.c_void_p,
        )
        self._gdi32.AddFontResourceExW.restype = ctypes.c_int
        self._gdi32.RemoveFontResourceExW.argtypes = (
            wintypes.LPCWSTR,
            wintypes.DWORD,
            ctypes.c_void_p,
        )
        self._gdi32.RemoveFontResourceExW.restype = wintypes.BOOL
        self._gdi32.CreateSolidBrush.argtypes = (wintypes.COLORREF,)
        self._gdi32.CreateSolidBrush.restype = wintypes.HBRUSH
        self._gdi32.GdiFlush.argtypes = ()
        self._gdi32.GdiFlush.restype = wintypes.BOOL
        self._user32.FillRect.argtypes = (
            wintypes.HDC,
            wintypes.LPRECT,
            wintypes.HBRUSH,
        )
        self._user32.FillRect.restype = ctypes.c_int
        self._user32.GetMonitorInfoW.argtypes = (
            wintypes.HMONITOR,
            ctypes.POINTER(_MONITORINFO),
        )
        self._user32.GetMonitorInfoW.restype = wintypes.BOOL
        self._user32.MonitorFromRect.argtypes = (
            wintypes.LPRECT,
            wintypes.DWORD,
        )
        self._user32.MonitorFromRect.restype = wintypes.HMONITOR
        self._user32.GetMessageTime.argtypes = ()
        self._user32.GetMessageTime.restype = wintypes.LONG
        self._kernel32.GetTickCount.argtypes = ()
        self._kernel32.GetTickCount.restype = wintypes.DWORD
        self._gdi32.SaveDC.argtypes = (wintypes.HDC,)
        self._gdi32.SaveDC.restype = ctypes.c_int
        self._gdi32.RestoreDC.argtypes = (wintypes.HDC, ctypes.c_int)
        self._gdi32.RestoreDC.restype = wintypes.BOOL
        self._gdi32.IntersectClipRect.argtypes = (
            wintypes.HDC,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        )
        self._gdi32.IntersectClipRect.restype = ctypes.c_int
        self._user32.TrackMouseEvent.argtypes = (ctypes.POINTER(_TRACKMOUSEEVENT),)
        self._user32.TrackMouseEvent.restype = wintypes.BOOL

    def initialize(
        self,
        font_size_px: int,
        font_scale_multipliers: FontScaleMultipliers,
    ) -> RendererSurface:
        self._font_size_px = font_size_px
        self._font_scale_multipliers = normalize_font_scale_multipliers(
            font_scale_multipliers
        )
        self._load_fonts()
        surface = self.initialize_window()
        self._measure_dc = _handle_value(self._gdi32.CreateCompatibleDC(0))
        if not self._measure_dc:
            raise _win_error()
        _multiplier, startup_size = effective_chooser_font_px(
            self._font_size_px,
            96,
            self._font_scale_multipliers,
        )
        # Resolve the private face during start so first offer does no font I/O.
        self._font(96, startup_size)
        return surface

    def font_diagnostics(self) -> tuple[str, str, bool, str]:
        return (
            self._requested_prose_face,
            self._resolved_prose_face,
            self._prose_font_fallback,
            self._prose_font_detail,
        )

    def paint(self, snapshot: CorrectionChooserSnapshot) -> ChooserPaintResult:
        # A click queued against the prior frame must not target replacement rows.
        super().hide()
        self._press = None
        self._shown = False
        self._end_notice()
        self._reset_hover()
        self._close_layout()
        self._snapshot = snapshot
        self._picks = snapshot.picks
        self._viewport_top = 0
        result = self._layout_and_paint(snapshot)
        self._shown = True
        return result

    def paint_notice(self, anchor: CaretAnchor, text: str) -> ChooserPaintResult:
        """Paint one caret-anchored line; no snapshot or rows, so nothing is choosable."""
        super().hide()
        self._press = None
        self._shown = False
        self._end_notice()
        self._reset_hover()
        self._close_layout()
        layout_started = self._monotonic()
        _monitor, work_area, dpi = self._monitor_geometry(anchor.rect)
        multiplier, font_px = effective_chooser_font_px(
            self._font_size_px, dpi, self._font_scale_multipliers,
        )
        prose_font = self._font(dpi, font_px)
        scale = lambda dip: max(1, round(dip * dpi / 96))
        utf16_length = len(text.encode("utf-16-le")) // 2
        extent = _SIZE()
        previous_font = _handle_value(self._gdi32.SelectObject(self._measure_dc, prose_font))
        if not previous_font:
            raise _win_error()
        try:
            if not self._gdi32.GetTextExtentPoint32W(
                self._measure_dc, text, utf16_length, ctypes.byref(extent),
            ):
                raise _win_error()
        finally:
            self._gdi32.SelectObject(self._measure_dc, previous_font)
        placement = place_correction_chooser(
            anchor.rect,
            (
                int(extent.cx) + 2 * scale(_NOTICE_PADDING_X_DIP) + scale(_CARD_SHADOW_DIP),
                max(int(extent.cy), font_px) + 2 * scale(_NOTICE_PADDING_Y_DIP)
                + scale(_CARD_SHADOW_DIP),
            ),
            work_area,
            gap_px=scale(6),
        )
        rect = placement.popup_rect
        self._ensure_frame(rect.width, rect.height)
        frame = self._require_frame()
        layout_ms = max(0.0, (self._monotonic() - layout_started) * 1000.0)
        paint_started = self._monotonic()
        self._fill(frame.dc, Rect(0, 0, frame.width, frame.height), CHOOSER_PALETTE.background)
        old_font = _handle_value(self._gdi32.SelectObject(frame.dc, prose_font))
        if not old_font:
            raise _win_error()
        try:
            self._gdi32.SetBkMode(frame.dc, _TRANSPARENT)
            self._gdi32.SetTextColor(frame.dc, _colorref(CHOOSER_PALETTE.text))
            # Centred on the card's face, not on its shadow.
            shadow = scale(_CARD_SHADOW_DIP)
            native = _to_native_rect(Rect(0, 0, frame.width - shadow, frame.height - shadow))
            self._user32.DrawTextW(
                frame.dc, text, -1, ctypes.byref(native),
                _DT_CENTER | _DT_VCENTER | _DT_SINGLELINE,
            )
        finally:
            self._gdi32.SelectObject(frame.dc, old_font)
        self._finish_card(frame, dpi)
        paint_ms = max(0.0, (self._monotonic() - paint_started) * 1000.0)
        present_started = self._monotonic()
        # The window is exactly the notice, so clicks beside it reach the app below.
        self._present(frame, rect)
        present_ms = max(0.0, (self._monotonic() - present_started) * 1000.0)
        self._notice_visible = True
        return ChooserPaintResult(
            rect, work_area, dpi, placement.placement, 0, (), (), multiplier, font_px,
            layout_ms=layout_ms, paint_ms=paint_ms, present_ms=present_ms,
        )

    def scroll(self, delta: int) -> ChooserPaintResult | None:
        snapshot = self._snapshot
        current = self._paint_result
        if snapshot is None or current is None:
            return None
        maximum = max(0, self._content_height - self._viewport_height)
        updated = min(max(0, self._viewport_top + delta), maximum)
        if updated == self._viewport_top:
            return None
        self._viewport_top = updated
        return self._paint_current(current)

    def refresh_hover(self) -> ChooserPaintResult | None:
        """Repaint only when the row under the pointer differs from the painted one."""
        current = self._paint_result
        # A hidden popup must stay hidden; presenting would show it again.
        if not self._shown or self._snapshot is None or current is None:
            return None
        if self._pointer_choice(current.row_rects) == self._hovered_choice:
            return None
        return self._paint_current(current, refresh_input_boundary=False)

    def update_picks(self, picks: tuple[int, ...]) -> ChooserPaintResult | None:
        """Redraw the open column view with new picks, moving nothing (C112)."""
        current = self._paint_result
        snapshot = self._snapshot
        if not self._shown or snapshot is None or snapshot.column_view is None or current is None:
            return None
        self._picks = picks
        # Layout, scroll offset, hover and any press in progress are kept, and
        # the input boundary is not advanced, so a click queued during the
        # redraw still lands on the target it was aimed at (C112, C137).
        return self._paint_current(current, refresh_input_boundary=False)

    def hide(self) -> None:
        self._press = None
        self._shown = False
        self._end_notice()
        self._reset_hover()
        super().hide()

    def _end_notice(self) -> None:
        self._notice_visible = False
        self._notice_press = False

    def _reset_hover(self) -> None:
        self._pointer = None
        self._hovered_choice = None
        self._tracking_leave = False

    def _pointer_choice(self, row_rects: tuple[tuple[int, Rect], ...]) -> int | None:
        pointer = self._pointer
        return None if pointer is None else hit_test_chooser_rows(pointer, row_rects)

    def drain_events(self) -> tuple[NativeChooserEvent, ...]:
        events = tuple(self._events)
        self._events.clear()
        return events

    def destroy(self) -> None:
        layout_error: Exception | None = None
        try:
            self._close_layout()
        except Exception as error:  # noqa: BLE001
            layout_error = error
        finally:
            if self._frame is not None:
                self._release_frame(self._frame)
                self._frame = None
            for font in self._fonts.values():
                self._gdi32.DeleteObject(font)
            self._fonts.clear()
            if self._measure_dc:
                self._gdi32.DeleteDC(self._measure_dc)
                self._measure_dc = 0
            try:
                super().destroy()
            finally:
                self._unload_fonts()
        if layout_error is not None:
            raise layout_error

    def _layout_and_paint(
        self,
        snapshot: CorrectionChooserSnapshot,
        *,
        monitor_retry: int = 0,
    ) -> ChooserPaintResult:
        if snapshot.column_view is not None:
            return self._layout_and_paint_columns(snapshot, monitor_retry=monitor_retry)
        if snapshot.panel is not None:
            return self._layout_and_paint_panel(snapshot, monitor_retry=monitor_retry)
        layout_started = self._monotonic()
        monitor, work_area, dpi = self._monitor_geometry(snapshot.anchor.rect)
        multiplier, effective_font_px = effective_chooser_font_px(
            self._font_size_px,
            dpi,
            self._font_scale_multipliers,
        )
        prose_font = self._font(dpi, effective_font_px)
        # Badges share the sentence face and size so the chooser reads as one style.
        badge_font = prose_font
        self._current_effective_font_px = effective_font_px
        scale = lambda dip: max(1, round(dip * dpi / 96))
        margin = scale(8)
        gap = scale(6)
        vertical_margin = scale(_VERTICAL_MARGIN_DIP)
        row_padding = scale(_ROW_PADDING_DIP)
        scroll_height = scale(24)
        popup_width = min(work_area.width, scale(560))
        badge_width = max(scale(34), effective_font_px * 3)
        tag_width = max(scale(76), effective_font_px * 6)
        text_width = popup_width - 2 * margin - badge_width - tag_width - 2 * gap
        if text_width <= 0:
            raise ValueError("cluster_exceeds_viewport")

        previous_font = _handle_value(
            self._gdi32.SelectObject(self._measure_dc, prose_font)
        )
        if not previous_font:
            raise _win_error()
        y = 0
        layouts: list[CorrectionChooserTextLayout] = []
        try:
            for row in snapshot.rows:
                paragraph = self._shaper.wrap(self._measure_dc, row.text, text_width)
                # Other modal prompts share this renderer without correction-source badges.
                source_label = row.source if snapshot.show_sources else " "
                tag = self._shaper.analyse(self._measure_dc, source_label)
                try:
                    line_height = max(
                        effective_font_px,
                        *(line.size.height for line in paragraph.lines),
                    )
                    content_height = max(
                        effective_font_px,
                        tag.size.height,
                        line_height * len(paragraph.lines),
                    )
                    height = content_height + 2 * row_padding
                    display_span = expand_span_to_graphemes(
                        row.text,
                        row.changed_span,
                    )
                    self._rows.append(
                        _RowLayout(
                            row.choice_index,
                            row.label,
                            row.text,
                            source_label,
                            row.changed_span,
                            display_span,
                            y,
                            height,
                            paragraph,
                            tag,
                            tag.size,
                        )
                    )
                    layouts.append(
                        chooser_text_layout_evidence(
                            snapshot,
                            row,
                            tuple(line.python_span for line in paragraph.lines),
                        )
                    )
                except BaseException:
                    paragraph.close()
                    tag.close()
                    raise
                y += height
            captions: dict[str, UniscribeAnalysis] = {}
            try:
                for caption in ("▲", "▼"):
                    captions[caption] = self._shaper.analyse(
                        self._measure_dc,
                        caption,
                    )
            except BaseException:
                for analysis in captions.values():
                    analysis.close()
                raise
            self._scroll_captions = captions
        finally:
            self._gdi32.SelectObject(self._measure_dc, previous_font)
        current_monitor, current_work_area, current_dpi = self._monitor_geometry(
            snapshot.anchor.rect
        )
        if (current_monitor, current_work_area, current_dpi) != (
            monitor,
            work_area,
            dpi,
        ):
            self._release_layout_analyses()
            self._snapshot = snapshot
            if monitor_retry >= 1:
                raise RuntimeError("chooser_monitor_changed_repeatedly_during_layout")
            # Reflow once against the monitor state that will own presentation.
            return self._layout_and_paint(snapshot, monitor_retry=monitor_retry + 1)
        self._content_height = y
        max_height = min(work_area.height, scale(420))
        overflow = self._content_height + 2 * vertical_margin > max_height
        controls = 2 * scroll_height if overflow else 0
        desired_height = self._content_height + 2 * vertical_margin + controls
        popup_height = min(work_area.height, max_height, desired_height)
        self._content_origin_y = vertical_margin + (scroll_height if overflow else 0)
        self._viewport_height = max(
            1,
            popup_height - 2 * vertical_margin - controls,
        )
        placement = place_correction_chooser(
            snapshot.anchor.rect,
            (popup_width, popup_height),
            work_area,
            gap_px=gap,
        )
        self._ensure_frame(placement.popup_rect.width, placement.popup_rect.height)
        self._bind_draw_analyses_to_frame(prose_font)
        self._selected_fonts = (prose_font, badge_font)
        layout_ms = max(0.0, (self._monotonic() - layout_started) * 1000.0)
        base = ChooserPaintResult(
            placement.popup_rect,
            work_area,
            dpi,
            placement.placement,
            self._viewport_top,
            (),
            tuple(layouts),
            multiplier,
            effective_font_px,
            layout_ms=layout_ms,
        )
        return self._paint_current(base)

    def _layout_and_paint_columns(
        self,
        snapshot: CorrectionChooserSnapshot,
        *,
        monitor_retry: int = 0,
    ) -> ChooserPaintResult:
        """Lay out and paint the column view: the text once, alternatives stacked above each column."""
        view = snapshot.column_view
        assert view is not None
        layout_started = self._monotonic()
        monitor, work_area, dpi = self._monitor_geometry(snapshot.anchor.rect)
        multiplier, effective_font_px = effective_chooser_font_px(
            self._font_size_px, dpi, self._font_scale_multipliers,
        )
        prose_font = self._font(dpi, effective_font_px)
        self._current_effective_font_px = effective_font_px
        scale = lambda dip: max(1, round(dip * dpi / 96))
        margin = scale(8)
        vertical_margin = scale(_VERTICAL_MARGIN_DIP)
        scroll_height = scale(24)
        footer_height = scale(_DONE_FOOTER_DIP)
        popup_width = min(work_area.width, scale(560))
        content_width = popup_width - 2 * margin
        if content_width <= 0:
            raise ValueError("cluster_exceeds_viewport")
        previous_font = _handle_value(self._gdi32.SelectObject(self._measure_dc, prose_font))
        if not previous_font:
            raise _win_error()
        try:
            line_height = max(effective_font_px, self._measure("Ag").height)
            layout = layout_column_view(
                view, snapshot.rows, lambda value: self._measure(value).width, self._wrap_spans,
                content_width=content_width, line_height=line_height,
                alternative_gap=scale(_COLUMN_GAP_DIP),
                label_gap=scale(_COLUMN_LABEL_GAP_DIP),
                label_padding=scale(_COLUMN_LABEL_PADDING_DIP),
                slot_margin=scale(_COLUMN_SLOT_MARGIN_DIP),
            )
        finally:
            self._gdi32.SelectObject(self._measure_dc, previous_font)
        if self._monitor_geometry(snapshot.anchor.rect) != (monitor, work_area, dpi):
            if monitor_retry >= 1:
                raise RuntimeError("chooser_monitor_changed_repeatedly_during_layout")
            # Reflow once against the monitor state that will own presentation.
            return self._layout_and_paint_columns(snapshot, monitor_retry=monitor_retry + 1)
        self._content_height = layout.content_height
        size = size_column_popup(
            layout.content_height, max_height=min(work_area.height, scale(420)),
            vertical_margin=vertical_margin, scroll_height=scroll_height, footer_height=footer_height,
        )
        self._content_origin_y = size.content_origin_y
        self._viewport_height = size.viewport_height
        placement = place_correction_chooser(
            snapshot.anchor.rect, (popup_width, size.height), work_area, gap_px=scale(6),
        )
        self._ensure_frame(placement.popup_rect.width, placement.popup_rect.height)
        self._column = self._shape_columns(
            view, snapshot.rows, layout, prose_font, (margin, self._content_origin_y), footer_height,
        )
        self._selected_fonts = (prose_font, prose_font)
        layout_ms = max(0.0, (self._monotonic() - layout_started) * 1000.0)
        base = ChooserPaintResult(
            placement.popup_rect, work_area, dpi, placement.placement, self._viewport_top,
            (), (), multiplier, effective_font_px, layout_ms=layout_ms,
        )
        return self._paint_current(base)

    def _layout_and_paint_panel(
        self,
        snapshot: CorrectionChooserSnapshot,
        *,
        monitor_retry: int = 0,
    ) -> ChooserPaintResult:
        """Lay out a prompt panel centred in its monitor's work area, over a dimmed backdrop."""
        panel = snapshot.panel
        assert panel is not None
        layout_started = self._monotonic()
        monitor, work_area, dpi = self._monitor_geometry(snapshot.anchor.rect)
        multiplier, font_px = effective_chooser_font_px(
            self._font_size_px, dpi, self._font_scale_multipliers,
        )
        self._current_effective_font_px = font_px
        unit = lambda value: max(1, round(value * font_px / _PANEL_DESIGN_FONT_PX))
        fonts: dict[PanelTextRole, int] = {}
        for role, (factor, heading) in _PANEL_ROLES.items():
            size = max(1, round(font_px * factor))
            fonts[role] = self._heading_font(dpi, size) if heading else self._font(dpi, size)
        width = min(work_area.width - 2 * unit(_PANEL_SCREEN_MARGIN), unit(_PANEL_MAX_WIDTH))
        if width <= 0:
            raise ValueError("cluster_exceeds_viewport")
        layout = layout_chooser_panel(
            panel, tuple(row.text for row in snapshot.rows),
            lambda role, text, wrap: self._measure_panel_text(fonts[role], text, wrap),
            width=width, scale=unit,
        )
        if self._monitor_geometry(snapshot.anchor.rect) != (monitor, work_area, dpi):
            if monitor_retry >= 1:
                raise RuntimeError("chooser_monitor_changed_repeatedly_during_layout")
            # Reflow once against the monitor state that will own presentation.
            return self._layout_and_paint_panel(snapshot, monitor_retry=monitor_retry + 1)
        # The window is the whole work area: the dimmed backdrop around the
        # panel holds the user's attention and takes the clicks that cancel.
        # A panel taller than the work area keeps its top on screen.
        origin = (
            (work_area.width - layout.width) // 2, max(0, (work_area.height - layout.height) // 2),
        )
        self._ensure_frame(work_area.width, work_area.height)
        self._panel, self._panel_origin, self._panel_fonts = layout, origin, fonts
        self._content_height = self._viewport_height = 0  # nothing scrolls
        self._selected_fonts = (fonts["body"], fonts["body"])
        # Only tiles with a click form are targets; a spoken-only tile is a hint.
        row_rects = tuple(
            (index, Rect(origin[0] + tile.x, origin[1] + tile.y, tile.width, tile.height))
            for index, tile in layout.tiles if panel.clickable[index]
        )
        layout_ms = max(0.0, (self._monotonic() - layout_started) * 1000.0)
        base = ChooserPaintResult(
            work_area, work_area, dpi, "centered", 0, row_rects, (), multiplier, font_px,
            layout_ms=layout_ms,
        )
        return self._paint_current(base)

    def _measure_panel_text(self, font: int, text: str, width: int | None) -> tuple[int, int]:
        """Size of `text` as DrawTextW sets it: on one line, or wrapped to `width`."""
        if not text:
            return 0, 0
        previous_font = _handle_value(self._gdi32.SelectObject(self._measure_dc, font))
        if not previous_font:
            raise _win_error()
        try:
            native = wintypes.RECT(0, 0, width or 0, 0)
            flags = (_PANEL_SINGLE_LINE if width is None else _PANEL_WRAPPED) | _DT_CALCRECT
            if not self._user32.DrawTextW(self._measure_dc, text, -1, ctypes.byref(native), flags):
                raise _win_error()
            return int(native.right - native.left), int(native.bottom - native.top)
        finally:
            self._gdi32.SelectObject(self._measure_dc, previous_font)

    def _paint_panel(
        self,
        base: ChooserPaintResult,
        *,
        refresh_input_boundary: bool,
        alert: bool,
    ) -> ChooserPaintResult:
        """Paint the backdrop and the panel; only the hovered tile changes between paints."""
        frame = self._require_frame()
        layout = self._panel
        if layout is None:
            raise RuntimeError("chooser panel layout is unavailable")
        paint_started = self._monotonic()
        palette = CHOOSER_PALETTE
        dc = frame.dc
        stroke = max(1, round(base.dpi / 96))
        origin_x, origin_y = self._panel_origin
        hovered = self._pointer_choice(base.row_rects)

        def placed(rect: Rect) -> Rect:
            return Rect(origin_x + rect.x, origin_y + rect.y, rect.width, rect.height)

        if not self._gdi32.GdiFlush():
            raise _win_error()
        _fill_premultiplied_black(frame, _PANEL_BACKDROP_ALPHA)
        panel_rect = placed(Rect(0, 0, layout.width, layout.height))
        self._fill(dc, panel_rect, palette.background)
        heading = placed(layout.heading_band)
        self._fill(dc, heading, palette.heading_fill)
        self._fill(dc, Rect(heading.x, heading.y + heading.height, heading.width, 2 * stroke), palette.outline)
        # An answer to what the user just said takes the accent, not the quiet footer.
        self._fill(dc, placed(layout.footer_band), palette.picked if alert else palette.footer)
        for rule in layout.rules:
            self._fill(dc, placed(rule), palette.rule)
        for index, tile in layout.tiles:
            box = placed(tile)
            self._fill(dc, box, palette.hover if index == hovered else palette.tile)
            # A click target looks like a button; a phrase that can only be said stays flat.
            button = any(index == target for target, _rect in base.row_rects)
            shape = CardShape.fitted(
                box, base.dpi, radius=_PANEL_TILE_RADIUS_DIP, stroke=1.5 if button else 0,
                shadow=2 if button else 0,
            )
            for edge in card_edges(box, shape) if button else ():
                self._fill(dc, edge, palette.outline)
            if not self._gdi32.GdiFlush():
                raise _win_error()
            round_card_corners(
                frame.bits, (frame.width, frame.height, frame.stride), box, shape,
                edge=_pixel(palette.outline if button else palette.tile),
                behind=_pixel(palette.background),
            )
        colors: dict[PanelTextRole, int] = {
            "heading": palette.heading_text, "label": palette.tag_text, "strong": palette.text,
            "body": palette.text, "dim": palette.tag_text, "tile": palette.text,
            "note": palette.tag_text, "footer": palette.picked_text if alert else palette.footer_text,
        }
        self._gdi32.SetBkMode(dc, _TRANSPARENT)
        for text in layout.texts:
            self._draw_panel_text(dc, text, placed(text.rect), colors[text.role])
        self._finish_card(
            frame, base.dpi, rect=panel_rect, radius=_PANEL_RADIUS_DIP,
            behind=(0, 0, 0, _PANEL_BACKDROP_ALPHA),
        )
        paint_ms = max(0.0, (self._monotonic() - paint_started) * 1000.0)
        present_started = self._monotonic()
        self._present(frame, base.popup_rect, refresh_input_boundary=refresh_input_boundary)
        present_ms = max(0.0, (self._monotonic() - present_started) * 1000.0)
        result = replace(base, paint_ms=paint_ms, present_ms=present_ms)
        self._paint_result = result
        self._hovered_choice = hovered
        return result

    def _draw_panel_text(self, dc: int, text: PanelText, rect: Rect, color: int) -> None:
        if not text.text:
            return
        previous_font = _handle_value(self._gdi32.SelectObject(dc, self._panel_fonts[text.role]))
        if not previous_font:
            raise _win_error()
        try:
            self._gdi32.SetTextColor(dc, _colorref(color))
            flags = (_PANEL_WRAPPED if text.wrapped else _PANEL_SINGLE_LINE | _DT_END_ELLIPSIS) | (
                _DT_CENTER if text.centered else 0
            )
            native = _to_native_rect(rect)
            if not self._user32.DrawTextW(dc, text.text, -1, ctypes.byref(native), flags):
                raise _win_error()
        finally:
            self._gdi32.SelectObject(dc, previous_font)

    def _panel_contains(self, x: int, y: int) -> bool:
        layout = self._panel
        if layout is None:
            return False
        origin_x, origin_y = self._panel_origin
        return _contains(Rect(origin_x, origin_y, layout.width, layout.height), x, y)

    def _measure(self, text: str) -> ScriptSize:
        """Shaped size of one run in the measuring DC's current font."""
        if not text:
            return ScriptSize(0, 0)
        analysis = self._shaper.analyse(self._measure_dc, text)
        try:
            return analysis.size
        finally:
            analysis.close()

    def _wrap_spans(self, text: str, width: int) -> tuple[tuple[int, int], ...]:
        paragraph = self._shaper.wrap(self._measure_dc, text, width)
        try:
            return tuple(line.python_span for line in paragraph.lines)
        finally:
            paragraph.close()

    def _shape_columns(
        self,
        view: CorrectionChooserColumnView,
        rows: tuple[CorrectionChooserRow, ...],
        layout: ColumnLayout,
        prose_font: int,
        origin: tuple[int, int],
        footer_height: int,
    ) -> _ColumnDraw:
        """Shape every drawn run on the frame DC, which ScriptStringOut paints into."""
        frame_dc = self._require_frame().dc
        previous_font = _handle_value(self._gdi32.SelectObject(frame_dc, prose_font))
        if not previous_font:
            raise _win_error()
        draw = _ColumnDraw(layout, view, rows, origin, footer_height, [], [], [])
        captions: dict[str, UniscribeAnalysis] = {}

        def shape(value: str) -> UniscribeAnalysis | None:
            return self._shaper.analyse(frame_dc, value) if value else None

        try:
            for piece in layout.pieces:
                draw.pieces.append([])
                for start, end in piece.lines:
                    draw.pieces[-1].append(shape(view.text[start:end]))
            for row in rows:
                draw.labels.append(shape(row.label))
            for alternative in layout.alternatives:
                draw.texts.append([])
                text = rows[alternative.choice_index].text
                for start, end in alternative.lines:
                    draw.texts[-1].append(shape(text[start:end]))
            draw.done = shape(_DONE_CAPTION)
            for caption in ("▲", "▼"):
                captions[caption] = self._shaper.analyse(frame_dc, caption)
        except BaseException:
            try:
                draw.close()
            finally:
                for analysis in captions.values():
                    analysis.close()
            raise
        finally:
            self._gdi32.SelectObject(frame_dc, previous_font)
        self._scroll_captions = captions
        return draw

    def _paint_columns(
        self,
        base: ChooserPaintResult,
        snapshot: CorrectionChooserSnapshot,
        *,
        refresh_input_boundary: bool,
    ) -> ChooserPaintResult:
        """Paint the shaped column view at the current scroll and picks; geometry never changes here."""
        frame = self._require_frame()
        draw = self._column
        view = snapshot.column_view
        if draw is None or view is None:
            raise RuntimeError("chooser column layout is unavailable")
        paint_started = self._monotonic()
        dc = frame.dc
        self._fill(dc, Rect(0, 0, frame.width, frame.height), CHOOSER_PALETTE.background)
        layout = draw.layout
        origin_x, origin_y = draw.origin
        top = self._viewport_top
        hit_rects = column_hit_rects(
            layout, origin=draw.origin, viewport_top=top, viewport_height=self._viewport_height,
        )
        hovered = self._pointer_choice(hit_rects)
        picks = set(self._picks)
        replaced = {value.column for value in layout.alternatives if value.choice_index in picks}
        stroke = max(1, round(base.dpi / 96))
        prose_font = self._selected_fonts[0]
        saved = int(self._gdi32.SaveDC(dc))
        if saved == 0:
            raise _win_error()
        try:
            if not self._gdi32.IntersectClipRect(
                dc, 0, origin_y, frame.width, origin_y + self._viewport_height,
            ):
                raise _win_error()
            if not _handle_value(self._gdi32.SelectObject(dc, prose_font)):
                raise _win_error()
            self._gdi32.SetBkMode(dc, _TRANSPARENT)
            self._draw_column_bands(dc, layout, origin_x, origin_y - top, frame.width, stroke)
            for piece, analyses in zip(layout.pieces, draw.pieces, strict=True):
                x = origin_x + piece.rect.x
                y = origin_y + piece.rect.y - top
                # The word a pick replaces stays in place, dimmed and struck (C107).
                struck = piece.kind == "slot" and piece.column in replaced
                self._gdi32.SetTextColor(
                    dc, _colorref(CHOOSER_PALETTE.struck if struck else CHOOSER_PALETTE.sentence_text),
                )
                for number, analysis in enumerate(analyses):
                    if analysis is None:
                        continue
                    line_y = y + number * layout.line_height
                    analysis.draw(dc, x, line_y)
                    if struck:
                        self._fill(dc, Rect(
                            x, line_y + layout.line_height // 2,
                            max(1, analysis.size.width), stroke,
                        ), CHOOSER_PALETTE.struck)
            for alternative in layout.alternatives:
                self._draw_column_alternative(
                    dc, draw, alternative.choice_index, origin_x, origin_y - top, stroke, base.dpi,
                    picked=alternative.choice_index in picks,
                    hovered=alternative.choice_index == hovered,
                )
        finally:
            self._gdi32.RestoreDC(dc, saved)
        footer = Rect(0, frame.height - draw.footer_height, frame.width, draw.footer_height)
        self._draw_done(dc, draw, footer, prose_font, base.dpi)
        self._draw_scroll_controls(dc, base.dpi, bottom_inset=draw.footer_height)
        self._finish_card(frame, base.dpi)
        paint_ms = max(0.0, (self._monotonic() - paint_started) * 1000.0)
        present_started = self._monotonic()
        self._present(frame, base.popup_rect, refresh_input_boundary=refresh_input_boundary)
        present_ms = max(0.0, (self._monotonic() - present_started) * 1000.0)
        self._done_rect = footer
        result = replace(
            base,
            scroll_position=top,
            row_rects=hit_rects,
            paint_ms=paint_ms,
            present_ms=present_ms,
            done_rect=footer,
            column_layout=CorrectionChooserColumnLayout(
                snapshot.epoch, view.text, layout, draw.origin, top, tuple(self._picks), footer,
            ),
        )
        self._paint_result = result
        self._hovered_choice = hovered
        return result

    def _draw_column_bands(
        self, dc: int, layout: ColumnLayout, origin_x: int, origin_y: int, width: int, stroke: int,
    ) -> None:
        """Paint each text line's full-width band, then each column's band and side rules."""
        palette = CHOOSER_PALETTE
        for text_line in layout.lines:
            self._fill(dc, Rect(
                0, origin_y + text_line.text_top, width, text_line.text_height,
            ), palette.sentence_fill)
        # A column's fill runs down through its word unless the text has its own
        # band, which keeps the sentence in one colour; its rules always run
        # through the word, so they isolate it inside the band too.
        through_word = palette.sentence_fill == palette.background
        margin = layout.slot_margin
        bands: list[tuple[int, int, int, int]] = []  # left, right, top, height
        for piece in layout.pieces:
            if piece.kind != "slot":
                continue
            line = next(
                (value for value in layout.lines
                 if value.text_top <= piece.rect.y < value.text_top + value.text_height),
                None,
            )
            band_top = piece.rect.y if line is None else line.top
            left = origin_x + piece.rect.x - margin
            right = origin_x + piece.rect.x + piece.rect.width + margin
            y = origin_y + band_top
            height = piece.rect.y + piece.rect.height - band_top
            bands.append((left, right, y, height))
            fill_height = height if through_word else piece.rect.y - band_top
            if palette.column_fill is not None and fill_height > 0:
                self._fill(dc, Rect(left, y, right - left, fill_height), palette.column_fill)
        if palette.column_rule is None:
            return
        # Rules go on after every fill. Neighbouring columns' bands meet at one
        # edge (the layout puts their slots two margins apart): one rule there.
        right_edges: set[tuple[int, int]] = set()
        for left, right, y, height in bands:
            if (left, y) not in right_edges:
                self._fill(dc, Rect(left - stroke, y, stroke, height), palette.column_rule)
            self._fill(dc, Rect(right, y, stroke, height), palette.column_rule)
            right_edges.add((right, y))

    def _draw_column_alternative(
        self,
        dc: int,
        draw: _ColumnDraw,
        index: int,
        origin_x: int,
        origin_y: int,
        stroke: int,
        dpi: int,
        *,
        picked: bool,
        hovered: bool,
    ) -> None:
        """One alternative: its tile and label, its text with the changed part underlined."""
        alternative = draw.layout.alternatives[index]
        line_height = draw.layout.line_height
        x = origin_x + alternative.rect.x
        y = origin_y + alternative.rect.y
        palette = CHOOSER_PALETTE
        fill = palette.picked if picked else palette.hover if hovered else palette.tile
        self._fill_badge(
            dc, Rect(x, y, alternative.rect.width, alternative.rect.height), fill, dpi,
        )
        if not (picked or hovered):
            # At rest the label stands out on its own badge. Hover and pick tint
            # the whole tile, label included, so its state reads at a glance;
            # nothing else paints a background over the tile.
            self._fill_badge(
                dc, Rect(x, y, max(1, alternative.label_width), line_height), palette.label, dpi,
            )
        label_color = (
            palette.picked_text if picked else palette.text if hovered else palette.label_text
        )
        text_color = palette.picked_text if picked else palette.text
        self._gdi32.SetTextColor(dc, _colorref(label_color))
        label = draw.labels[index]
        if label is not None:
            label.draw(dc, x + max(0, (alternative.label_width - label.size.width) // 2), y)
        row = draw.rows[index]
        text_x = origin_x + alternative.text_x
        self._gdi32.SetTextColor(dc, _colorref(text_color))
        display = expand_span_to_graphemes(row.text, row.changed_span)
        mapping = build_utf16_index_map(row.text)
        changed = (mapping.to_utf16(display[0]), mapping.to_utf16(display[1]))
        mark = text_color
        for number, ((start, end), analysis) in enumerate(
            zip(alternative.lines, draw.texts[index], strict=True)
        ):
            line_y = y + number * line_height
            if analysis is not None:
                analysis.draw(dc, text_x, line_y)
                line_start, line_end = mapping.to_utf16(start), mapping.to_utf16(end)
                first = max(changed[0], line_start) - line_start
                last = min(changed[1], line_end) - line_start
                if last > first:
                    # Underlined, not highlighted: a selection highlight paints its
                    # own background and would hide the tile's state.
                    left = _caret_x(analysis, first)
                    right = _caret_x(analysis, last)
                    self._fill(dc, Rect(
                        text_x + min(left, right), line_y + line_height - 2 * stroke,
                        max(1, abs(right - left)), stroke,
                    ), mark)
            if row.changed_span[0] == row.changed_span[1] and start <= display[0] <= end:
                # A deletion has no text to mark: show where the text went (C107).
                offset = 0 if analysis is None else _caret_x(
                    analysis, build_utf16_index_map(row.text[start:end]).to_utf16(display[0] - start),
                )
                self._fill(dc, Rect(text_x + offset, line_y, stroke, line_height), mark)

    def _draw_done(
        self, dc: int, draw: _ColumnDraw, footer: Rect, prose_font: int, dpi: int,
    ) -> None:
        # The band also takes the margin under the content, as deep as the card's
        # lower outline and shadow, so its caption is centred on what is visible.
        margin = max(1, round(_VERTICAL_MARGIN_DIP * dpi / 96))
        edge = max(1, round((_CARD_STROKE_DIP + _CARD_SHADOW_DIP) * dpi / 96))
        band = Rect(footer.x, footer.y - margin, footer.width, footer.height + margin)
        self._fill(dc, band, CHOOSER_PALETTE.footer)
        caption = draw.done
        if caption is None:
            return
        previous_font = _handle_value(self._gdi32.SelectObject(dc, prose_font))
        if not previous_font:
            raise _win_error()
        try:
            self._gdi32.SetBkMode(dc, _TRANSPARENT)
            self._gdi32.SetTextColor(dc, _colorref(CHOOSER_PALETTE.footer_text))
            caption.draw(
                dc,
                band.x + max(0, (band.width - caption.size.width) // 2),
                band.y + max(0, (band.height - edge - caption.size.height) // 2),
            )
        finally:
            self._gdi32.SelectObject(dc, previous_font)

    def _bind_draw_analyses_to_frame(self, prose_font: int) -> None:
        """Recreate measured glyphs on the DIB context that ScriptStringOut paints."""
        frame_dc = self._require_frame().dc
        previous_font = _handle_value(self._gdi32.SelectObject(frame_dc, prose_font))
        if not previous_font:
            raise _win_error()
        rows: list[_RowLayout] = []
        captions: dict[str, UniscribeAnalysis] = {}
        try:
            for row in self._rows:
                lines: list[ShapedLine] = []
                try:
                    for line in row.paragraph.lines:
                        start, end = line.python_span
                        analysis = (
                            self._shaper.analyse(frame_dc, row.text[start:end])
                            if start < end else None
                        )
                        lines.append(ShapedLine(
                            line.python_span, line.utf16_span, analysis, line.size,
                        ))
                    paragraph = ShapedParagraph(row.text, tuple(lines))
                except BaseException:
                    for line in lines:
                        if line.analysis is not None:
                            line.analysis.close()
                    raise
                try:
                    tag = self._shaper.analyse(frame_dc, row.source)
                except BaseException:
                    paragraph.close()
                    raise
                rows.append(replace(row, paragraph=paragraph, tag=tag))
            for caption_text in self._scroll_captions:
                captions[caption_text] = self._shaper.analyse(frame_dc, caption_text)
        except BaseException:
            for row in rows:
                row.close()
            for analysis in captions.values():
                analysis.close()
            raise
        finally:
            self._gdi32.SelectObject(frame_dc, previous_font)
        self._release_layout_analyses()
        self._rows = rows
        self._scroll_captions = captions

    def _paint_current(
        self,
        base: ChooserPaintResult,
        *,
        refresh_input_boundary: bool = True,
    ) -> ChooserPaintResult:
        frame = self._require_frame()
        snapshot = self._snapshot
        if snapshot is None:
            raise RuntimeError("chooser snapshot is unavailable")
        if snapshot.column_view is not None:
            return self._paint_columns(base, snapshot, refresh_input_boundary=refresh_input_boundary)
        if snapshot.panel is not None:
            return self._paint_panel(
                base, refresh_input_boundary=refresh_input_boundary, alert=snapshot.panel.alert,
            )
        paint_started = self._monotonic()
        self._fill(frame.dc, Rect(0, 0, frame.width, frame.height), CHOOSER_PALETTE.background)
        prose_font, badge_font = self._selected_fonts
        row_rects: list[tuple[int, Rect]] = []
        content_bottom = self._content_origin_y + self._viewport_height
        margin = max(1, round(8 * base.dpi / 96))
        gap = max(1, round(6 * base.dpi / 96))
        badge_width = max(
            max(1, round(34 * base.dpi / 96)),
            self._current_effective_font_px * 3,
        )
        tag_width = max(
            max(1, round(76 * base.dpi / 96)),
            self._current_effective_font_px * 6,
        )
        text_x = margin + badge_width + gap
        text_width = frame.width - 2 * margin - badge_width - tag_width - 2 * gap
        tag_x = frame.width - margin - tag_width
        visible_rows: list[tuple[int, _RowLayout, int, Rect]] = []
        for index, row in enumerate(self._rows):
            local_y = self._content_origin_y + row.y - self._viewport_top
            visible_top = max(local_y, self._content_origin_y)
            visible_bottom = min(local_y + row.height, content_bottom)
            if visible_bottom <= visible_top:
                continue
            row_rect = Rect(0, visible_top, frame.width, visible_bottom - visible_top)
            visible_height = visible_bottom - visible_top
            visible_rows.append((index, row, local_y, row_rect))
            row_rects.extend(
                (
                    (
                        row.choice_index,
                        Rect(margin, visible_top, badge_width, visible_height),
                    ),
                    (
                        row.choice_index,
                        Rect(text_x, visible_top, text_width, visible_height),
                    ),
                    (
                        row.choice_index,
                        Rect(tag_x, visible_top, tag_width, visible_height),
                    ),
                )
            )
        # Hover uses the click hit rects, so it previews exactly what a click picks.
        hovered = self._pointer_choice(tuple(row_rects))
        for index, row, local_y, row_rect in visible_rows:
            if row.choice_index == hovered:
                fill = CHOOSER_PALETTE.hover
            else:
                fill = CHOOSER_PALETTE.row_even if index % 2 == 0 else CHOOSER_PALETTE.row_odd
            self._fill(frame.dc, row_rect, fill)
            self._draw_row(
                frame.dc,
                row,
                local_y,
                prose_font,
                badge_font,
                base.dpi,
                clip_rect=row_rect,
            )
        self._draw_scroll_controls(frame.dc, base.dpi)
        self._finish_card(frame, base.dpi)
        paint_ms = max(0.0, (self._monotonic() - paint_started) * 1000.0)
        present_started = self._monotonic()
        self._present(
            frame, base.popup_rect, refresh_input_boundary=refresh_input_boundary,
        )
        present_ms = max(0.0, (self._monotonic() - present_started) * 1000.0)
        result = replace(
            base,
            scroll_position=self._viewport_top,
            row_rects=tuple(row_rects),
            paint_ms=paint_ms,
            present_ms=present_ms,
        )
        self._paint_result = result
        self._hovered_choice = hovered
        return result

    def _draw_row(
        self,
        dc: int,
        row: _RowLayout,
        y: int,
        prose_font: int,
        badge_font: int,
        dpi: int,
        *,
        clip_rect: Rect,
    ) -> None:
        saved = int(self._gdi32.SaveDC(dc))
        if saved == 0:
            raise _win_error()
        try:
            if not self._gdi32.IntersectClipRect(
                dc,
                clip_rect.x,
                clip_rect.y,
                clip_rect.x + clip_rect.width,
                clip_rect.y + clip_rect.height,
            ):
                raise _win_error()
            self._draw_row_content(dc, row, y, prose_font, badge_font, dpi)
        finally:
            self._gdi32.RestoreDC(dc, saved)

    def _draw_row_content(
        self,
        dc: int,
        row: _RowLayout,
        y: int,
        prose_font: int,
        badge_font: int,
        dpi: int,
    ) -> None:
        scale = lambda dip: max(1, round(dip * dpi / 96))
        margin = scale(8)
        gap = scale(6)
        padding = scale(_ROW_PADDING_DIP)
        badge_width = max(scale(34), self._current_effective_font_px * 3)
        tag_width = max(scale(76), self._current_effective_font_px * 6)
        badge_rect = Rect(margin, y + padding, badge_width, row.height - 2 * padding)
        self._fill_badge(dc, badge_rect, CHOOSER_PALETTE.label, dpi)
        old_font = _handle_value(self._gdi32.SelectObject(dc, badge_font))
        if not old_font:
            raise _win_error()
        self._gdi32.SetBkMode(dc, _TRANSPARENT)
        self._gdi32.SetTextColor(dc, _colorref(CHOOSER_PALETTE.label_text))
        native_badge = _to_native_rect(badge_rect)
        self._user32.DrawTextW(
            dc,
            row.label,
            -1,
            ctypes.byref(native_badge),
            _DT_CENTER | _DT_VCENTER | _DT_SINGLELINE,
        )
        self._gdi32.SelectObject(dc, prose_font)
        self._gdi32.SetTextColor(dc, _colorref(CHOOSER_PALETTE.text))
        text_x = margin + badge_width + gap
        text_y = y + padding
        mapping = build_utf16_index_map(row.text)
        display_start = mapping.to_utf16(row.display_span[0])
        display_end = mapping.to_utf16(row.display_span[1])
        for line in row.paragraph.lines:
            analysis = line.analysis
            if analysis is None:
                continue
            line_start, line_end = line.utf16_span
            selection_start = max(display_start, line_start) - line_start
            selection_end = min(display_end, line_end) - line_start
            selection = (
                (selection_start, selection_end)
                if selection_end > selection_start
                else None
            )
            if selection is not None:
                # Uniscribe's own selection is always painted in the system's blue.
                left, right = sorted(_caret_x(analysis, offset) for offset in selection)
                self._fill(dc, Rect(
                    text_x + left, text_y, max(1, right - left),
                    max(self._current_effective_font_px, line.size.height),
                ), CHOOSER_PALETTE.picked)
            analysis.draw(dc, text_x, text_y)
            text_y += max(self._current_effective_font_px, line.size.height)
        if row.changed_span[0] == row.changed_span[1]:
            self._draw_deletion_marker(dc, row, text_x, y + padding, dpi)
        tag_x = self._require_frame().width - margin - tag_width
        self._gdi32.SetTextColor(dc, _colorref(CHOOSER_PALETTE.tag_text))
        row.tag.draw(dc, tag_x, y + padding)
        self._gdi32.SelectObject(dc, old_font)

    def _draw_deletion_marker(
        self,
        dc: int,
        row: _RowLayout,
        text_x: int,
        text_y: int,
        dpi: int,
    ) -> None:
        position = row.display_span[0]
        for line in row.paragraph.lines:
            start, end = line.python_span
            if start <= position <= end and line.analysis is not None:
                mapping = build_utf16_index_map(row.text[start:end])
                local = mapping.to_utf16(position - start)
                # A deletion at the end of a line sits after its last character.
                x = _caret_x(line.analysis, local)
                self._fill(
                    dc,
                    Rect(
                        text_x + x,
                        text_y,
                        max(1, round(dpi / 96)),
                        max(2, line.size.height),
                    ),
                    CHOOSER_PALETTE.marker,
                )
                return
            text_y += max(self._current_effective_font_px, line.size.height)
        # An all-text deletion has no native analysis, but still needs a caret mark.
        self._fill(
            dc,
            Rect(
                text_x,
                text_y,
                max(1, round(dpi / 96)),
                max(2, self._current_effective_font_px),
            ),
            CHOOSER_PALETTE.marker,
        )

    def _finish_card(
        self, frame: _NativeFrame, dpi: int, *, rect: Rect | None = None,
        radius: float = _CARD_RADIUS_DIP, behind: Pixel = (0, 0, 0, 0),
    ) -> None:
        """Outline the painted `rect`, by default the whole frame, as a card and make it opaque."""
        # Drawn last, over strips and footer, so the popup reads as one card.
        if rect is None:
            rect = Rect(0, 0, frame.width, frame.height)
        shape = CardShape.fitted(
            rect, dpi, radius=radius, stroke=_CARD_STROKE_DIP, shadow=_CARD_SHADOW_DIP,
        )
        for edge in card_edges(rect, shape):
            self._fill(frame.dc, edge, CHOOSER_PALETTE.outline)
        if not self._gdi32.GdiFlush():
            raise _win_error()
        # GDI clears alpha where it paints; anything around the card keeps its own.
        force_opaque_alpha(
            ctypes.c_void_p(frame.bits), frame.width, frame.height, stride=frame.stride,
            rect=Rect(rect.x, rect.y, min(rect.width, frame.width - rect.x),
                      min(rect.height, frame.height - rect.y)),
        )
        round_card_corners(
            frame.bits, (frame.width, frame.height, frame.stride), rect, shape,
            edge=_pixel(CHOOSER_PALETTE.outline), behind=behind,
        )

    def _fill_badge(self, dc: int, rect: Rect, color: int, dpi: int) -> None:
        """Fill a label or tile with softened corners.

        Stepped fills, not blended pixels: they honour the clip region while the
        view scrolls and cost next to nothing on a hover repaint.
        """
        radius = max(1, round(_BADGE_RADIUS_DIP * dpi / 96))
        row = 0
        for row in range(min(radius, (rect.height - 1) // 2)):
            inset = radius - round(math.sqrt(radius ** 2 - (radius - row - 0.5) ** 2))
            if inset <= 0 or 2 * inset >= rect.width:
                break
            for y in (rect.y + row, rect.y + rect.height - 1 - row):
                self._fill(dc, Rect(rect.x + inset, y, rect.width - 2 * inset, 1), color)
        self._fill(dc, Rect(rect.x, rect.y + row, rect.width, rect.height - 2 * row), color)

    def _draw_scroll_controls(self, dc: int, dpi: int, *, bottom_inset: int = 0) -> None:
        frame = self._require_frame()
        maximum = max(0, self._content_height - self._viewport_height)
        if maximum <= 0:
            self._scroll_up_rect = self._scroll_down_rect = None
            return
        height = max(1, round(24 * dpi / 96))
        self._scroll_up_rect = Rect(0, 0, frame.width, height)
        # The column view's Done footer sits below the down strip.
        self._scroll_down_rect = Rect(0, frame.height - bottom_inset - height, frame.width, height)
        prose_font, _badge_font = self._selected_fonts
        previous_font = _handle_value(self._gdi32.SelectObject(dc, prose_font))
        if not previous_font:
            raise _win_error()
        try:
            for rect, caption, enabled in (
                (self._scroll_up_rect, "▲", self._viewport_top > 0),
                (self._scroll_down_rect, "▼", self._viewport_top < maximum),
            ):
                self._fill(dc, rect, CHOOSER_PALETTE.scroll if enabled else CHOOSER_PALETTE.scroll_idle)
                self._gdi32.SetBkMode(dc, _TRANSPARENT)
                self._gdi32.SetTextColor(
                    dc,
                    _colorref(CHOOSER_PALETTE.scroll_text if enabled else CHOOSER_PALETTE.scroll_text_idle),
                )
                analysis = self._scroll_captions[caption]
                analysis.draw(
                    dc,
                    rect.x + max(0, (rect.width - analysis.size.width) // 2),
                    rect.y + max(0, (rect.height - analysis.size.height) // 2),
                )
        finally:
            self._gdi32.SelectObject(dc, previous_font)

    def _handle_input_message(
        self,
        hwnd: int,
        message: int,
        wparam: int,
        lparam: int,
    ) -> int | None:
        if message in {_WM_MOUSEMOVE, _WM_MOUSELEAVE}:
            return self._handle_pointer_motion(hwnd, message, lparam)
        if message not in {_WM_LBUTTONDOWN, _WM_LBUTTONUP, _WM_MOUSEWHEEL}:
            return None
        input_timestamp = int(self._user32.GetMessageTime()) & 0xFFFFFFFF
        if _timestamp_precedes(input_timestamp, self._presented_input_timestamp_ms):
            # Messages queued for the old frame cannot select replacement rows.
            self._press = None
            return 0
        if self._notice_visible:
            return self._handle_notice_input(message)
        if message == _WM_MOUSEWHEEL:
            snapshot = self._snapshot
            if snapshot is not None:
                wheel_point = (
                    _signed_word(lparam & 0xFFFF),
                    _signed_word((lparam >> 16) & 0xFFFF),
                )
                self._append_event(NativeChooserEvent(
                    "observation", observation=CorrectionChooserInputObservation(
                        "wheel", snapshot.epoch, hwnd, wheel_point, input_timestamp,
                    ),
                ))
            delta = _signed_word((wparam >> 16) & 0xFFFF)
            if delta:
                self._append_event(NativeChooserEvent("scroll", scroll_delta=-delta // 2))
            return 0
        x, y = _signed_word(lparam & 0xFFFF), _signed_word((lparam >> 16) & 0xFFFF)
        hit = self._hit_token((x, y))
        snapshot = self._snapshot
        result = self._paint_result
        if snapshot is None or result is None:
            self._press = None
            return 0
        point = (result.popup_rect.x + x, result.popup_rect.y + y)
        if message == _WM_LBUTTONDOWN:
            self._append_event(NativeChooserEvent(
                "observation", observation=CorrectionChooserInputObservation(
                    "down", snapshot.epoch, hwnd, point, input_timestamp,
                ),
            ))
            self._press = None if hit is None else (hit[0], hit[1], snapshot.epoch)
            return 0
        pressed = self._press
        self._press = None
        if pressed is None or hit is None or pressed != (hit[0], hit[1], snapshot.epoch):
            # The column view stays open, so a click on its text or a press
            # released elsewhere must not end it (C139); the one-shot list
            # keeps `cancelled`, which closes it. A prompt panel ignores a
            # click on itself; one on the dimmed backdrop around it cancels.
            unmatched: Literal["cancelled", "ignored_up"] = (
                "ignored_up"
                if snapshot.column_view is not None or self._panel_contains(x, y)
                else "cancelled"
            )
            self._append_event(NativeChooserEvent(
                "observation", observation=CorrectionChooserInputObservation(
                    unmatched, snapshot.epoch, hwnd, point, input_timestamp,
                ),
            ))
            return 0
        kind, value = hit
        if kind == "done":
            self._append_event(NativeChooserEvent(
                "observation", observation=CorrectionChooserInputObservation(
                    "accepted_up", snapshot.epoch, hwnd, point, input_timestamp,
                ),
            ))
            self._append_event(NativeChooserEvent("choice", CorrectionChooserChoice(
                snapshot.epoch, 0, "", hwnd, point, input_timestamp, target="done",
            )))
            return 0
        if kind == "scroll":
            self._append_event(NativeChooserEvent(
                "observation", observation=CorrectionChooserInputObservation(
                    "scroll_up", snapshot.epoch, hwnd, point, input_timestamp,
                ),
            ))
            step = max(1, self._viewport_height // 2)
            self._append_event(
                NativeChooserEvent("scroll", scroll_delta=value * step)
            )
            return 0
        row = snapshot.rows[value]
        self._append_event(NativeChooserEvent(
            "observation", observation=CorrectionChooserInputObservation(
                "accepted_up", snapshot.epoch, hwnd, point, input_timestamp,
            ),
        ))
        self._append_event(
            NativeChooserEvent(
                "choice",
                CorrectionChooserChoice(
                    snapshot.epoch,
                    row.choice_index,
                    row.label,
                    hwnd,
                    point,
                    input_timestamp,
                ),
            )
        )
        return 0

    def _handle_notice_input(self, message: int) -> int:
        """Eat every click on the notice; a press and release both on it dismiss it."""
        if message == _WM_LBUTTONDOWN:
            self._notice_press = True
        elif message == _WM_LBUTTONUP and self._notice_press:
            # Dismissing on release, not press, keeps the button-up off the app below.
            self._notice_press = False
            self._append_event(NativeChooserEvent("notice_dismissed"))
        return 0

    def _handle_pointer_motion(self, hwnd: int, message: int, lparam: int) -> int:
        """Track the pointer for hover; motion is never input evidence for a choice."""
        if message == _WM_MOUSELEAVE:
            self._tracking_leave = False
            self._pointer = None
        else:
            if not self._tracking_leave:
                # Leave notifications are one-shot and must be re-armed after each.
                request = _TRACKMOUSEEVENT(
                    ctypes.sizeof(_TRACKMOUSEEVENT), _TME_LEAVE, hwnd, 0,
                )
                self._tracking_leave = bool(
                    self._user32.TrackMouseEvent(ctypes.byref(request))
                )
            self._pointer = (
                _signed_word(lparam & 0xFFFF),
                _signed_word((lparam >> 16) & 0xFFFF),
            )
        result = self._paint_result
        if result is not None and self._pointer_choice(result.row_rects) != (
            self._hovered_choice
        ):
            self._append_event(NativeChooserEvent("hover"))
        return 0

    def _hit_token(self, point: tuple[int, int]) -> tuple[str, int] | None:
        x, y = point
        if self._scroll_up_rect is not None and _contains(self._scroll_up_rect, x, y):
            return "scroll", -1
        if self._scroll_down_rect is not None and _contains(
            self._scroll_down_rect, x, y
        ):
            return "scroll", 1
        result = self._paint_result
        if result is None:
            return None
        if result.done_rect is not None and _contains(result.done_rect, x, y):
            return "done", 0
        choice_index = hit_test_chooser_rows(point, result.row_rects)
        if choice_index is None:
            return None
        snapshot = self._snapshot
        return ("alternative" if snapshot is not None and snapshot.column_view is not None
                else "row", choice_index)

    def _append_event(self, event: NativeChooserEvent) -> None:
        if len(self._events) == self._events.maxlen:
            self._events.popleft()
        self._events.append(event)

    def _monitor_geometry(self, anchor: Rect) -> tuple[int, Rect, int]:
        native = wintypes.RECT(
            anchor.x,
            anchor.y,
            anchor.x + anchor.width,
            anchor.y + anchor.height,
        )
        monitor = _handle_value(
            self._user32.MonitorFromRect(
                ctypes.byref(native),
                _MONITOR_DEFAULTTONEAREST,
            )
        )
        if not monitor:
            raise _win_error()
        info = _MONITORINFO()
        info.cbSize = ctypes.sizeof(info)
        if not self._user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
            raise _win_error()
        work = info.rcWork
        work_area = Rect(
            int(work.left),
            int(work.top),
            int(work.right - work.left),
            int(work.bottom - work.top),
        )
        if work_area.width <= 0 or work_area.height <= 0:
            raise OSError("chooser monitor work area is empty")
        return monitor, work_area, self._dpi_for_monitor(monitor)

    def _dpi_for_monitor(self, monitor: int) -> int:
        if self._shcore is not None:
            x = wintypes.UINT()
            y = wintypes.UINT()
            if self._shcore.GetDpiForMonitor(
                monitor,
                _MDT_EFFECTIVE_DPI,
                ctypes.byref(x),
                ctypes.byref(y),
            ) == 0 and x.value > 0:
                return int(x.value)
        getter = getattr(self._user32, "GetDpiForSystem", None)
        return max(1, int(getter())) if getter is not None else 96

    def _load_fonts(self) -> None:
        try:
            heading_path = str(locate_chooser_font("heading"))
        except (FileNotFoundError, OSError):
            heading_path = ""
        # Without its own face, a prompt panel sets headings in the prose face, semibold.
        if heading_path and self._gdi32.AddFontResourceExW(heading_path, _FR_PRIVATE, None) > 0:
            self._registered_fonts.append(heading_path)
            self._heading_face_loaded = True
        try:
            prose_path = str(locate_chooser_font("prose"))
        except (FileNotFoundError, OSError) as error:
            self._use_system_prose_fallback("<unresolved>", error)
            return
        if self._gdi32.AddFontResourceExW(prose_path, _FR_PRIVATE, None) <= 0:
            # A usable Windows UI face is the documented failure fallback.
            self._use_system_prose_fallback(prose_path, _win_error())
            return
        self._registered_fonts.append(prose_path)

    def _use_system_prose_fallback(self, asset: str, error: BaseException) -> None:
        self._prose_font_fallback = True
        self._resolved_prose_face = "Segoe UI"
        self._prose_font_detail = _bounded(
            f"chooser_prose_font_fallback:asset={asset}:"
            f"{type(error).__name__}:{error}"
        )

    def _unload_fonts(self) -> None:
        while self._registered_fonts:
            path = self._registered_fonts.pop()
            self._gdi32.RemoveFontResourceExW(path, _FR_PRIVATE, None)

    def _font(self, dpi: int, size: int) -> int:
        family = "Segoe UI" if self._prose_font_fallback else CHOOSER_PROSE_FONT_FAMILY
        key = (family, dpi, size, _FW_NORMAL)
        cached = self._fonts.get(key)
        if cached is not None:
            return cached
        handle = self._create_font(family, size, _FW_NORMAL)
        resolved = self._selected_font_family(handle)
        self._resolved_prose_face = resolved
        if not self._prose_font_fallback and resolved != CHOOSER_PROSE_FONT_FAMILY:
            self._gdi32.DeleteObject(handle)
            self._use_system_prose_fallback(
                str(locate_chooser_font("prose")),
                ValueError(
                    "chooser_prose_font_mismatch: "
                    f"expected {CHOOSER_PROSE_FONT_FAMILY!r}, got {resolved!r}"
                ),
            )
            return self._font(dpi, size)
        self._fonts[key] = handle
        return handle

    def _heading_font(self, dpi: int, size: int) -> int:
        """The panel's semibold heading face, or the prose face at semibold without it."""
        if self._heading_face_loaded:
            key = (CHOOSER_HEADING_FONT_FAMILY, dpi, size, _FW_SEMIBOLD)
            cached = self._fonts.get(key)
            if cached is not None:
                return cached
            handle = self._create_font(CHOOSER_HEADING_FONT_FAMILY, size, _FW_SEMIBOLD)
            if self._selected_font_family(handle) == CHOOSER_HEADING_FONT_FAMILY:
                self._fonts[key] = handle
                return handle
            # GDI substituted another face: use the prose face from now on.
            self._gdi32.DeleteObject(handle)
            self._heading_face_loaded = False
        self._font(dpi, size)  # settles the prose face, or its fallback
        family = "Segoe UI" if self._prose_font_fallback else CHOOSER_PROSE_FONT_FAMILY
        key = (family, dpi, size, _FW_SEMIBOLD)
        cached = self._fonts.get(key)
        if cached is None:
            cached = self._fonts[key] = self._create_font(family, size, _FW_SEMIBOLD)
        return cached

    def _create_font(self, family: str, size: int, weight: int) -> int:
        handle = _handle_value(
            self._gdi32.CreateFontW(
                -size,
                0,
                0,
                0,
                weight,
                0,
                0,
                0,
                _DEFAULT_CHARSET,
                _OUT_DEFAULT_PRECIS,
                _CLIP_DEFAULT_PRECIS,
                # Windows' own smoothing setting (normally ClearType), as the GUI's
                # text uses. Forced greyscale splits an unhinted stem between two
                # pixels, so at 100% scaling half the letters came out faint.
                _DEFAULT_QUALITY,
                _DEFAULT_PITCH,
                family,
            )
        )
        if not handle:
            raise _win_error()
        return handle

    def _selected_font_family(self, font: int) -> str:
        dc = _handle_value(self._gdi32.CreateCompatibleDC(0))
        if not dc:
            raise _win_error()
        previous = 0
        try:
            previous = _handle_value(self._gdi32.SelectObject(dc, font))
            if not previous:
                raise _win_error()
            family = ctypes.create_unicode_buffer(64)
            if not self._gdi32.GetTextFaceW(dc, len(family), family):
                raise _win_error()
            return family.value
        finally:
            if previous:
                self._gdi32.SelectObject(dc, previous)
            self._gdi32.DeleteDC(dc)

    def _ensure_frame(self, width: int, height: int) -> None:
        if self._frame is not None and (self._frame.width, self._frame.height) == (
            width,
            height,
        ):
            return
        if self._frame is not None:
            self._release_frame(self._frame)
        self._frame = self._create_frame(width, height)

    def _create_frame(self, width: int, height: int) -> _NativeFrame:
        dc = _handle_value(self._gdi32.CreateCompatibleDC(0))
        if not dc:
            raise _win_error()
        frame = _NativeFrame(dc, 0, 0, 0, width, height, width * 4)
        try:
            header = _BITMAPINFOHEADER(
                ctypes.sizeof(_BITMAPINFOHEADER),
                width,
                -height,
                1,
                32,
                _BI_RGB,
                width * height * 4,
                0,
                0,
                0,
                0,
            )
            info = _BITMAPINFO(header)
            bits = ctypes.c_void_p()
            frame.bitmap = _handle_value(
                self._gdi32.CreateDIBSection(
                    dc,
                    ctypes.byref(info),
                    _DIB_RGB_COLORS,
                    ctypes.byref(bits),
                    0,
                    0,
                )
            )
            frame.bits = _handle_value(bits)
            if not frame.bitmap or not frame.bits:
                raise _win_error()
            frame.previous_bitmap = _handle_value(
                self._gdi32.SelectObject(dc, frame.bitmap)
            )
            if not frame.previous_bitmap:
                raise _win_error()
            return frame
        except BaseException:
            self._release_frame(frame)
            raise

    def _release_frame(self, frame: _NativeFrame) -> None:
        if frame.previous_bitmap and frame.dc:
            self._gdi32.SelectObject(frame.dc, frame.previous_bitmap)
        if frame.bitmap:
            self._gdi32.DeleteObject(frame.bitmap)
        if frame.dc:
            self._gdi32.DeleteDC(frame.dc)

    def _fill(self, dc: int, rect: Rect, color: int) -> None:
        brush = _handle_value(self._gdi32.CreateSolidBrush(_colorref(color)))
        if not brush:
            raise _win_error()
        try:
            native = _to_native_rect(rect)
            if not self._user32.FillRect(dc, ctypes.byref(native), brush):
                raise _win_error()
        finally:
            self._gdi32.DeleteObject(brush)

    def _present(
        self,
        frame: _NativeFrame,
        bounds: Rect,
        *,
        refresh_input_boundary: bool = True,
    ) -> None:
        surface = self._require_surface()
        screen_dc = _handle_value(self._user32.GetDC(0))
        if not screen_dc:
            raise _win_error()
        try:
            destination = _POINT(bounds.x, bounds.y)
            size = _SIZE(bounds.width, bounds.height)
            source = _POINT(0, 0)
            blend = _BLENDFUNCTION(_AC_SRC_OVER, 0, 255, _AC_SRC_ALPHA)
            if not self._user32.UpdateLayeredWindow(
                surface.window_handle,
                screen_dc,
                ctypes.byref(destination),
                ctypes.byref(size),
                frame.dc,
                ctypes.byref(source),
                0,
                ctypes.byref(blend),
                _ULW_ALPHA,
            ):
                raise _win_error()
            if not self._user32.SetWindowPos(
                surface.window_handle,
                wintypes.HWND(_HWND_TOPMOST),
                bounds.x,
                bounds.y,
                bounds.width,
                bounds.height,
                _SWP_NOACTIVATE | _SWP_SHOWWINDOW,
            ):
                raise _win_error()
            # Hover repaints keep rows in place, so clicks queued before them
            # remain valid and must not be rejected as targeting an old frame.
            if refresh_input_boundary:
                self._presented_input_timestamp_ms = (
                    int(self._kernel32.GetTickCount()) & 0xFFFFFFFF
                )
        finally:
            self._user32.ReleaseDC(0, screen_dc)

    def _close_layout(self) -> None:
        try:
            self._release_layout_analyses()
        finally:
            self._snapshot = None
            self._paint_result = None
            self._press = None
            self._picks = ()
            self._done_rect = None
            self._panel = None
            self._panel_fonts = {}

    def _release_layout_analyses(self) -> None:
        rows, self._rows = self._rows, []
        captions = tuple(self._scroll_captions.values())
        self._scroll_captions.clear()
        column, self._column = self._column, None
        failure: Exception | None = None

        def close_resource(resource: _RowLayout | _ColumnDraw | UniscribeAnalysis) -> None:
            nonlocal failure
            try:
                resource.close()
            except Exception as error:  # noqa: BLE001
                if failure is None:
                    failure = error

        for row in rows:
            close_resource(row)
        for analysis in captions:
            close_resource(analysis)
        if column is not None:
            close_resource(column)
        if failure is not None:
            raise failure

    def _require_frame(self) -> _NativeFrame:
        if self._frame is None:
            raise RuntimeError("chooser frame is not initialized")
        return self._frame

def force_opaque_alpha(
    bits: ctypes.c_void_p,
    width: int,
    height: int,
    *,
    stride: int | None = None,
    rect: Rect | None = None,
    alpha: int = 255,
) -> None:
    """Set alpha in bulk while preserving every native-painted RGB byte.

    A partial `alpha` is only valid over pixels already premultiplied by it,
    as black is: the prompt panel's dimmed backdrop.
    """

    if type(alpha) is not int or not 0 <= alpha <= 255:
        raise ValueError("alpha must be an integer from 0 to 255")
    address = int(bits.value or 0)
    if address <= 0:
        raise ValueError("DIB buffer pointer must not be null")
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise ValueError("DIB dimensions must be positive integers")
    selected_stride = width * 4 if stride is None else stride
    if type(selected_stride) is not int or selected_stride < width * 4:
        raise ValueError("DIB stride is smaller than its pixel width")
    area = Rect(0, 0, width, height) if rect is None else rect
    if (
        area.width <= 0
        or area.height <= 0
        or area.x < 0
        or area.y < 0
        or area.x + area.width > width
        or area.y + area.height > height
    ):
        raise ValueError("opaque-alpha rectangle is outside the DIB")
    buffer = (ctypes.c_ubyte * (selected_stride * height)).from_address(address)
    value = bytes((alpha,))
    if (
        area.x == 0
        and area.y == 0
        and area.width == width
        and area.height == height
        and selected_stride == width * 4
    ):
        buffer[3 : selected_stride * height : 4] = value * (width * height)  # type: ignore[call-overload]
        return
    row = value * area.width
    for y in range(area.y, area.y + area.height):
        start = y * selected_stride + area.x * 4 + 3
        stop = start + area.width * 4
        buffer[start:stop:4] = row  # type: ignore[call-overload]


def _fill_premultiplied_black(frame: _NativeFrame, alpha: int) -> None:
    """Write every pixel of `frame` as black at `alpha`.

    Premultiplied black is black at any alpha, so the bytes are written
    directly: GDI cannot paint alpha.
    """
    if frame.stride != frame.width * 4:
        raise RuntimeError("chooser frame rows must be packed")
    pixels = bytes((0, 0, 0, alpha)) * (frame.width * frame.height)
    ctypes.memmove(frame.bits, pixels, len(pixels))


def _caret_x(analysis: UniscribeAnalysis, offset: int) -> int:
    """The x of a caret position in a shaped line, its end included."""
    length = analysis.index_map.python_to_utf16[-1]
    # ScriptStringCPtoX takes character positions only, so the end of the
    # line is the last character's trailing edge.
    if offset >= length:
        return 0 if length == 0 else analysis.x_for_utf16(length - 1, trailing=True)
    return analysis.x_for_utf16(offset)


def _requested_epoch(command: _ChooserCommand) -> int | None:
    if command.snapshot is not None:
        return command.snapshot.epoch
    return None if command.picks is None else command.picks.epoch


def _contains(rect: Rect, x: int, y: int) -> bool:
    return rect.x <= x < rect.x + rect.width and rect.y <= y < rect.y + rect.height


def _to_native_rect(rect: Rect) -> wintypes.RECT:
    return wintypes.RECT(rect.x, rect.y, rect.x + rect.width, rect.y + rect.height)


def _pixel(rgb: int) -> Pixel:
    """An opaque 0xRRGGBB colour as the frame's own bytes."""
    return rgb & 0xFF, rgb >> 8 & 0xFF, rgb >> 16, 255


def _colorref(rgb: int) -> int:
    return ((rgb & 0xFF) << 16) | (rgb & 0x00FF00) | ((rgb >> 16) & 0xFF)


def _signed_word(value: int) -> int:
    return value - 0x10000 if value & 0x8000 else value


def _timestamp_precedes(candidate: int, boundary: int) -> bool:
    """Compare wrapping 32-bit Windows input timestamps."""

    if boundary == 0:
        return False
    difference = (candidate - boundary) & 0xFFFFFFFF
    return bool(difference & 0x80000000)


def _bounded(value: str) -> str:
    return " ".join(str(value).split())[:512]


def _exception_detail(operation: str, error: BaseException) -> str:
    return _bounded(f"{operation}:{type(error).__name__}:{error}")


__all__ = [
    "CORRECTION_CHOOSER_WINDOW_EX_STYLE",
    "ChooserPaintResult",
    "CorrectionChooserBindings",
    "CtypesCorrectionChooserBindings",
    "NativeChooserEvent",
    "WindowsCorrectionChooserRenderer",
    "force_opaque_alpha",
]
