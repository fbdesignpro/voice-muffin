# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import ctypes
import queue
import threading
import time
from collections.abc import Callable, Sequence
from ctypes import wintypes
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from voice_muffin.context.model import Rect
from voice_muffin.core.grid import (
    DEFAULT_FONT_SCALE_MULTIPLIERS,
    GRID_FONT_FAMILY,
    GRID_FONT_SIZE_PX,
    FontScaleMultipliers,
    normalize_font_scale_multipliers,
    pixel_font_scale,
)
from voice_muffin.core.overlay_colors import LABEL_COLORS
from voice_muffin.core.show_numbers import show_target_numbers
from voice_muffin.platform.grid_text import locate_grid_font
from voice_muffin.platform.show_hints import ShowHintAck, ShowHintDiagnostics
from voice_muffin.platform.show_targets import PhysicalPoint, ShowTarget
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
    _FF_MODERN,
    _FIXED_PITCH,
    _FW_NORMAL,
    _HWND_TOPMOST,
    _MDT_EFFECTIVE_DPI,
    _MONITOR_DEFAULTTONEAREST,
    _NONANTIALIASED_QUALITY,
    _OUT_DEFAULT_PRECIS,
    _POINT,
    _RGBQUAD,
    _SIZE,
    _SWP_NOACTIVATE,
    _SWP_NOMOVE,
    _SWP_NOSIZE,
    _SWP_SHOWWINDOW,
    _TRANSPARENT,
    _ULW_ALPHA,
    _WINFUNCTYPE,
    SHOW_HINT_WINDOW_EX_STYLE,
    LayeredWindowHost,
    RendererSurface,
    _handle_value,
    _win_error,
)

if TYPE_CHECKING:
    from voice_muffin.runtime.show_controller import ShowTargetSnapshot

_FR_PRIVATE = 0x10
_ANTIALIASED_QUALITY = 4
_MONITORENUMPROC = _WINFUNCTYPE(
    wintypes.BOOL,
    wintypes.HMONITOR,
    wintypes.HDC,
    wintypes.LPRECT,
    wintypes.LPARAM,
)


class ShowSnapshotLike(Protocol):
    @property
    def epoch(self) -> int: ...

    @property
    def revision(self) -> int: ...

    @property
    def targets(self) -> tuple[ShowTarget, ...]: ...


@dataclass(frozen=True)
class BadgeMetrics:
    font_px: int
    padding_x: int
    padding_y: int
    corner_radius: int
    stroke_px: int


@dataclass(frozen=True)
class BadgeBackground:
    width: int
    height: int
    rgba: bytes
    hotspot: PhysicalPoint
    dpi: int = 96
    label_style: str = "default"


@dataclass(frozen=True)
class BadgeRaster:
    width: int
    height: int
    premultiplied_bgra: bytes
    hotspot: PhysicalPoint
    foreground: int = 0xFFFFFF


@dataclass
class _NativeFrame:
    dc: int
    bitmap: int
    previous_bitmap: int
    bits: int
    width: int
    height: int


class ShowHintBindings(Protocol):
    """Native seam kept small enough for deterministic renderer tests."""

    def initialize(self, font_size_px: int) -> RendererSurface: ...

    def paint(self, snapshot: ShowSnapshotLike) -> None: ...

    def hide(self) -> None: ...

    def pump_messages(self) -> bool: ...

    def request_stop(self) -> None: ...

    def destroy(self) -> None: ...


@dataclass
class _RendererCommand:
    action: Literal["show", "hide", "stop"]
    snapshot: ShowSnapshotLike | None = None
    done: threading.Event | None = None
    ack: ShowHintAck | None = None


class WindowsShowHintRenderer:
    """One click-through layered window on a dedicated message-loop thread."""

    def __init__(
        self,
        *,
        font_size_px: int,
        font_scale_multipliers: FontScaleMultipliers = DEFAULT_FONT_SCALE_MULTIPLIERS,
        badge_background_path: str,
        badge_hotspot: tuple[int, int],
        badge_overlap_threshold_x_px: int,
        badge_overlap_threshold_y_px: int,
        acknowledgement_timeout_ms: int,
        label_style: str = "default",
        bindings: ShowHintBindings | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        thread_factory: Callable[..., threading.Thread] = threading.Thread,
    ) -> None:
        for name, value in (
            ("font_size_px", font_size_px),
            ("badge_overlap_threshold_x_px", badge_overlap_threshold_x_px),
            ("badge_overlap_threshold_y_px", badge_overlap_threshold_y_px),
            ("acknowledgement_timeout_ms", acknowledgement_timeout_ms),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self._font_size_px = font_size_px
        self._font_scale_multipliers = normalize_font_scale_multipliers(
            font_scale_multipliers
        )
        self._ack_timeout = acknowledgement_timeout_ms / 1000
        self._bindings = bindings or CtypesShowHintBindings(
            font_scale_multipliers=self._font_scale_multipliers,
            badge_background_path=badge_background_path,
            label_style=label_style,
            badge_hotspot=badge_hotspot,
            badge_overlap_threshold_x_px=badge_overlap_threshold_x_px,
            badge_overlap_threshold_y_px=badge_overlap_threshold_y_px,
        )
        self._monotonic = monotonic
        self._thread_factory = thread_factory
        self._commands: queue.Queue[_RendererCommand] = queue.Queue()
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._running = False
        self._visible = False
        self._window_handle: int | None = None
        self._rendered_epoch: int | None = None
        self._rendered_revision: int | None = None
        self._pending_epoch: int | None = None
        self._pending_revision: int | None = None
        self._highest_submitted_epoch = 0
        self._highest_submitted_revision = 0
        self._commands_processed = 0
        self._stale_commands = 0
        self._failures = 0
        self._last_error = ""
        self._paint_ms = 0.0

    def start(self) -> ShowHintDiagnostics:
        with self._lock:
            thread = self._thread
            if thread is not None:
                return self._diagnostics_locked()
            thread = self._thread_factory(
                target=self._run,
                name="voice-muffin-show-hints",
                daemon=False,
            )
            self._thread = thread
            thread.start()
        if not self._ready.wait(self._ack_timeout):
            self._record_failure("show_hint_renderer_start_timeout")
        return self.diagnostics()

    def show(self, snapshot: ShowTargetSnapshot) -> ShowHintAck:
        epoch = getattr(snapshot, "epoch", None)
        if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch <= 0:
            raise ValueError("Show snapshot epoch must be positive")
        revision = getattr(snapshot, "revision", None)
        if (
            not isinstance(revision, int)
            or isinstance(revision, bool)
            or revision <= 0
        ):
            raise ValueError("Show snapshot revision must be positive")
        with self._lock:
            new_epoch = epoch > self._highest_submitted_epoch
            expected_revision = (
                1 if new_epoch else self._highest_submitted_revision + 1
            )
            if epoch < self._highest_submitted_epoch or revision != expected_revision:
                self._stale_commands += 1
                return ShowHintAck(
                    "show",
                    "stale",
                    epoch=epoch,
                    revision=revision,
                    rendered_epoch=self._rendered_epoch,
                    rendered_revision=self._rendered_revision,
                    window_handle=self._window_handle,
                    completed_at_monotonic=max(0.0, self._monotonic()),
                    detail="show_hint_stale_address",
                )
            self._highest_submitted_epoch = epoch
            self._highest_submitted_revision = revision
            self._pending_epoch = epoch
            self._pending_revision = revision
        if self._thread is None:
            self.start()
        return self._submit(
            _RendererCommand("show", snapshot=snapshot),
            epoch=epoch,
            revision=revision,
        )

    def hide(self) -> ShowHintAck:
        if self._thread is None:
            return ShowHintAck(
                "hide",
                "hidden",
                completed_at_monotonic=max(0.0, self._monotonic()),
            )
        return self._submit(_RendererCommand("hide"))

    def diagnostics(self) -> ShowHintDiagnostics:
        with self._lock:
            return self._diagnostics_locked()

    def stop(self, deadline_monotonic: float) -> bool:
        if not isinstance(deadline_monotonic, int | float) or isinstance(
            deadline_monotonic, bool
        ):
            raise TypeError("renderer stop deadline must be numeric")
        with self._lock:
            thread = self._thread
            running = self._running
        if thread is None:
            return True
        if running:
            done = threading.Event()
            command = _RendererCommand("stop", done=done)
            self._commands.put(command)
            remaining = max(0.0, deadline_monotonic - self._monotonic())
            if remaining > 0:
                done.wait(remaining)
        remaining = max(0.0, deadline_monotonic - self._monotonic())
        thread.join(timeout=remaining)
        if thread.is_alive():
            # WM_CLOSE is only a wake-up/cleanup request; it never activates the window.
            try:
                self._bindings.request_stop()
            except Exception as error:
                self._record_failure(_exception_detail("renderer_stop_request", error))
            return False
        return True

    def _submit(
        self,
        command: _RendererCommand,
        *,
        epoch: int | None = None,
        revision: int | None = None,
    ) -> ShowHintAck:
        with self._lock:
            if not self._running:
                return ShowHintAck(
                    command.action,
                    "failed",
                    epoch=epoch,
                    revision=revision,
                    rendered_epoch=self._rendered_epoch,
                    rendered_revision=self._rendered_revision,
                    window_handle=self._window_handle,
                    completed_at_monotonic=max(0.0, self._monotonic()),
                    detail=self._last_error or "show_hint_renderer_not_running",
                )
        done = threading.Event()
        command.done = done
        self._commands.put(command)
        if not done.wait(self._ack_timeout):
            self._record_failure(f"show_hint_{command.action}_ack_timeout")
            return ShowHintAck(
                command.action,
                "timeout",
                epoch=epoch,
                revision=revision,
                rendered_epoch=self.diagnostics().rendered_epoch,
                rendered_revision=self.diagnostics().rendered_revision,
                window_handle=self.diagnostics().window_handle,
                completed_at_monotonic=max(0.0, self._monotonic()),
                detail=f"show_hint_{command.action}_ack_timeout",
            )
        assert command.ack is not None
        return command.ack

    def _run(self) -> None:
        try:
            surface = self._bindings.initialize(self._font_size_px)
            with self._lock:
                self._running = True
                self._window_handle = surface.window_handle
            self._ready.set()
            keep_running = True
            while keep_running:
                try:
                    command = self._commands.get(timeout=0.02)
                except queue.Empty:
                    if not self._bindings.pump_messages():
                        raise RuntimeError("show hint message loop exited unexpectedly")
                    continue
                keep_running = self._process_command(command)
                if keep_running and not self._bindings.pump_messages():
                    raise RuntimeError("show hint message loop exited unexpectedly")
        except BaseException as error:
            self._record_failure(_exception_detail("show_hint_renderer_thread", error))
        finally:
            try:
                self._bindings.destroy()
            except BaseException as error:
                self._record_failure(_exception_detail("show_hint_renderer_destroy", error))
            with self._lock:
                self._running = False
                self._visible = False
                self._window_handle = None
                self._rendered_epoch = None
                self._rendered_revision = None
                self._pending_epoch = None
                self._pending_revision = None
            self._ready.set()
            self._fail_waiting_commands()

    def _process_command(self, command: _RendererCommand) -> bool:
        status: Literal["shown", "hidden", "stopped", "stale", "failed"]
        detail = ""
        epoch: int | None = None
        revision: int | None = None
        paint_ms = 0.0
        keep_running = True
        try:
            if command.action == "show":
                snapshot = command.snapshot
                assert snapshot is not None
                epoch = snapshot.epoch
                revision = snapshot.revision
                with self._lock:
                    rendered_address = (
                        self._rendered_epoch,
                        self._rendered_revision,
                    )
                rendered_epoch, rendered_revision = rendered_address
                if rendered_epoch is not None and (
                    epoch < rendered_epoch
                    or (
                        epoch == rendered_epoch
                        and rendered_revision is not None
                        and revision <= rendered_revision
                    )
                ):
                    status = "stale"
                    detail = "show_hint_stale_render_address"
                    with self._lock:
                        self._stale_commands += 1
                else:
                    # Capture only native paint work; enumeration is timed separately.
                    paint_started = self._monotonic()
                    try:
                        self._bindings.paint(snapshot)
                    finally:
                        paint_ms = max(
                            0.0,
                            (self._monotonic() - paint_started) * 1000.0,
                        )
                        with self._lock:
                            self._paint_ms = paint_ms
                    status = "shown"
                    with self._lock:
                        self._visible = True
                        self._rendered_epoch = epoch
                        self._rendered_revision = revision
            elif command.action == "hide":
                self._bindings.hide()
                status = "hidden"
                with self._lock:
                    self._visible = False
                    self._rendered_epoch = None
                    self._rendered_revision = None
            else:
                self._bindings.hide()
                status = "stopped"
                keep_running = False
                with self._lock:
                    self._visible = False
                    self._rendered_epoch = None
                    self._rendered_revision = None
        except BaseException as error:
            status = "failed"
            detail = _exception_detail(f"show_hint_{command.action}", error)
            self._record_failure(detail)
        with self._lock:
            self._commands_processed += 1
            if (
                command.action == "show"
                and self._pending_epoch == epoch
                and self._pending_revision == revision
            ):
                self._pending_epoch = None
                self._pending_revision = None
            rendered_epoch = self._rendered_epoch
            rendered_revision = self._rendered_revision
            window_handle = self._window_handle
        command.ack = ShowHintAck(
            command.action,
            status,
            epoch=epoch,
            revision=revision,
            rendered_epoch=rendered_epoch,
            rendered_revision=rendered_revision,
            window_handle=window_handle,
            completed_at_monotonic=max(0.0, self._monotonic()),
            detail=detail,
            paint_ms=paint_ms,
        )
        if command.done is not None:
            command.done.set()
        return keep_running

    def _fail_waiting_commands(self) -> None:
        while True:
            try:
                command = self._commands.get_nowait()
            except queue.Empty:
                return
            epoch = None if command.snapshot is None else command.snapshot.epoch
            revision = (
                None if command.snapshot is None else command.snapshot.revision
            )
            command.ack = ShowHintAck(
                command.action,
                "failed",
                epoch=epoch,
                revision=revision,
                completed_at_monotonic=max(0.0, self._monotonic()),
                detail=self._last_error or "show_hint_renderer_stopped",
            )
            if command.done is not None:
                command.done.set()

    def _record_failure(self, detail: str) -> None:
        with self._lock:
            self._failures += 1
            self._last_error = _bounded_detail(detail)

    def _diagnostics_locked(self) -> ShowHintDiagnostics:
        return ShowHintDiagnostics(
            True,
            running=self._running,
            visible=self._visible,
            window_handle=self._window_handle,
            rendered_epoch=self._rendered_epoch,
            rendered_revision=self._rendered_revision,
            pending_epoch=self._pending_epoch,
            pending_revision=self._pending_revision,
            submitted_revision=(
                None
                if self._highest_submitted_epoch == 0
                else self._highest_submitted_revision
            ),
            commands_processed=self._commands_processed,
            stale_commands=self._stale_commands,
            failures=self._failures,
            last_error=self._last_error,
            paint_ms=self._paint_ms,
        )


class CtypesShowHintBindings(LayeredWindowHost):
    def __init__(
        self,
        user32: Any | None = None,
        gdi32: Any | None = None,
        *,
        font_scale_multipliers: FontScaleMultipliers,
        badge_background_path: str,
        badge_hotspot: tuple[int, int],
        badge_overlap_threshold_x_px: int,
        badge_overlap_threshold_y_px: int,
        label_style: str = "default",
    ) -> None:
        win_dll = getattr(ctypes, "WinDLL", None)
        if win_dll is None:
            raise OSError("ctypes.WinDLL is unavailable on this platform")
        self._win_dll = win_dll
        self._user32 = user32 or win_dll("user32", use_last_error=True)
        self._gdi32 = gdi32 or win_dll("gdi32", use_last_error=True)
        try:
            self._shcore = win_dll("shcore", use_last_error=True)
        except OSError:
            self._shcore = None
        super().__init__(self._user32, self._gdi32, self._win_dll,
                         shcore=self._shcore, title="Voice Muffin Show Hints")
        self._fonts_by_dpi: dict[int, int] = {}
        self._font_resource_path: str | None = None
        self._badge_rasters: dict[tuple[int, int, int], BadgeRaster] = {}
        self._tiles: dict[tuple[str, int], BadgeRaster] = {}
        self._tile_scratch: dict[tuple[int, int], _NativeFrame] = {}
        self._resident_canvas: _NativeFrame | None = None
        self._badge_background_path = badge_background_path
        self._label_style = label_style
        self._badge_hotspot = badge_hotspot
        self._badge_overlap_threshold_x_px = badge_overlap_threshold_x_px
        self._badge_overlap_threshold_y_px = badge_overlap_threshold_y_px
        self._badge_background: BadgeBackground | None = None
        self._font_size_px = GRID_FONT_SIZE_PX
        self._font_scale_multipliers = normalize_font_scale_multipliers(
            font_scale_multipliers
        )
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
        self._user32.EnumDisplayMonitors.argtypes = (
            wintypes.HDC,
            wintypes.LPRECT,
            _MONITORENUMPROC,
            wintypes.LPARAM,
        )
        self._user32.EnumDisplayMonitors.restype = wintypes.BOOL

    def initialize(self, font_size_px: int) -> RendererSurface:
        self._font_size_px = font_size_px
        self._load_private_font()
        self._badge_background = load_badge_background(
            self._badge_background_path, self._badge_hotspot, self._label_style,
        )
        surface = self.initialize_window()
        bounds = surface.virtual_screen
        self._resident_canvas = self._create_frame(bounds.width, bounds.height)
        # First Show must not pay GDI text rasterization for its common labels.
        for dpi in self._display_dpis():
            for number in show_target_numbers(120):
                self._tile(str(number), dpi)
        return surface

    def paint(self, snapshot: ShowSnapshotLike) -> None:
        surface = self._require_surface()
        frame = self._require_resident_canvas()
        bounds = surface.virtual_screen
        if (frame.width, frame.height) != (bounds.width, bounds.height):
            raise RuntimeError("show resident canvas dimensions do not match the surface")
        screen_dc = _handle_value(self._user32.GetDC(0))
        if not screen_dc:
            raise _win_error()
        try:
            ctypes.memset(frame.bits, 0, bounds.width * bounds.height * 4)
            painted: list[Rect] = []
            monitor_dpis: dict[int, int] = {}
            for target in snapshot.targets:
                dpi = self._dpi_for_point(target.click_point, monitor_dpis)
                tile = self._tile(str(target.number), dpi)
                badge = place_badge(
                    target,
                    bounds,
                    tile.width,
                    tile.height,
                    tile.hotspot,
                )
                local = virtual_rect_to_local(badge, bounds)
                # Keep both crowding axes independent of DPI-scaled badge bounds;
                # otherwise larger badges silently remove more vertical targets.
                if badge_has_nearby_neighbor(
                    local,
                    painted,
                    self._badge_overlap_threshold_x_px,
                    self._badge_overlap_threshold_y_px,
                ):
                    continue
                destination_pixels = _capture_bgra_region(
                    ctypes.c_void_p(frame.bits),
                    bounds.width,
                    bounds.height,
                    local,
                )
                if destination_pixels == bytes(len(destination_pixels)):
                    # Empty destination pixels make source-over exactly a row copy.
                    _blit_badge_raster(
                        ctypes.c_void_p(frame.bits),
                        bounds.width,
                        bounds.height,
                        local,
                        tile,
                    )
                else:
                    _blend_badge_raster(
                        ctypes.c_void_p(frame.bits),
                        bounds.width,
                        bounds.height,
                        local,
                        tile,
                    )
                painted.append(local)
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
                0,
                0,
                0,
                0,
                _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE | _SWP_SHOWWINDOW,
            ):
                raise _win_error()
        finally:
            self._user32.ReleaseDC(0, screen_dc)

    def destroy(self) -> None:
        for frame in self._tile_scratch.values():
            self._release_frame(frame)
        self._tile_scratch.clear()
        if self._resident_canvas is not None:
            self._release_frame(self._resident_canvas)
            self._resident_canvas = None
        for font in self._fonts_by_dpi.values():
            self._gdi32.DeleteObject(font)
        self._fonts_by_dpi.clear()
        self._tiles.clear()
        self._badge_rasters.clear()
        self._badge_background = None
        try:
            super().destroy()
        finally:
            self._unload_private_font()

    def _create_frame(self, width: int, height: int) -> _NativeFrame:
        """Allocate a retained top-down 32-bit DIB and its memory DC."""

        dc = _handle_value(self._gdi32.CreateCompatibleDC(0))
        if not dc:
            raise _win_error()
        frame = _NativeFrame(dc, 0, 0, 0, width, height)
        try:
            header = _BITMAPINFOHEADER(
                ctypes.sizeof(_BITMAPINFOHEADER),
                width,
                -height,
                1,
                32,
                _BI_RGB,
                0,
                0,
                0,
                0,
                0,
            )
            bitmap_info = _BITMAPINFO(header, (_RGBQUAD * 1)())
            bits = ctypes.c_void_p()
            frame.bitmap = _handle_value(
                self._gdi32.CreateDIBSection(
                    dc,
                    ctypes.byref(bitmap_info),
                    _DIB_RGB_COLORS,
                    ctypes.byref(bits),
                    0,
                    0,
                )
            )
            if not frame.bitmap or not bits.value:
                raise _win_error()
            frame.bits = bits.value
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

    def _tile(self, text: str, dpi: int) -> BadgeRaster:
        """Measure and rasterize one reusable label tile for a monitor DPI."""

        key = (text, dpi)
        cached = self._tiles.get(key)
        if cached is not None:
            return cached
        bounds = self._require_surface().virtual_screen
        background = self._require_badge_background()
        canvas = self._require_resident_canvas()
        metrics = badge_metrics(
            self._font_size_px,
            dpi,
            self._font_scale_multipliers,
        )
        font = self._font_for_dpi(dpi, metrics.font_px)
        previous_font = _handle_value(self._gdi32.SelectObject(canvas.dc, font))
        if not previous_font:
            raise _win_error()
        try:
            extent = _SIZE()
            if not self._gdi32.GetTextExtentPoint32W(
                canvas.dc,
                text,
                len(text),
                ctypes.byref(extent),
            ):
                raise _win_error()
        finally:
            self._gdi32.SelectObject(canvas.dc, previous_font)
        # The middle half of the PNG holds the label. Grow only its center
        # for longer numbers so the pointer and corner radii stay at monitor scale.
        base_width = min(
            bounds.width, max(1, round(background.width * dpi / background.dpi))
        )
        width = min(
            bounds.width,
            max(
                base_width,
                metrics.font_px + 2 * metrics.padding_x,
                base_width // 2 + int(extent.cx) + 2 * metrics.padding_x,
            ),
        )
        height = min(
            bounds.height,
            max(
                max(1, round(background.height * dpi / background.dpi)),
                metrics.font_px + 2 * metrics.padding_y,
                int(extent.cy) + 2 * metrics.padding_y,
            ),
        )
        raster = self._badge_raster(width, height, base_width)
        scratch = self._tile_scratch.get((width, height))
        if scratch is None:
            scratch = self._create_frame(width, height)
            self._tile_scratch[(width, height)] = scratch
        # GDI centers the line box, including uneven blank rows at different
        # zoom levels. Draw white on black to measure just the visible digits.
        ctypes.memset(scratch.bits, 0, width * height * 4)
        self._gdi32.SetBkMode(scratch.dc, _TRANSPARENT)
        self._gdi32.SetTextColor(scratch.dc, _rgb(255, 255, 255))
        previous_font = _handle_value(self._gdi32.SelectObject(scratch.dc, font))
        if not previous_font:
            raise _win_error()
        try:
            text_rect = wintypes.RECT(0, 0, width, height)
            self._user32.DrawTextW(
                scratch.dc,
                text,
                len(text),
                ctypes.byref(text_rect),
                _DT_CENTER | _DT_VCENTER | _DT_SINGLELINE,
            )
        finally:
            self._gdi32.SelectObject(scratch.dc, previous_font)
        # Grayscale white on black gives the same coverage in every color channel.
        mask = ctypes.string_at(scratch.bits, width * height * 4)[::4]
        tile = _center_badge_digits(raster, mask)
        self._tiles[key] = tile
        return tile

    def _display_dpis(self) -> tuple[int, ...]:
        handles: list[int] = []

        def remember(monitor: int, dc: int, rect: object, data: int) -> bool:
            del dc, rect, data
            handles.append(_handle_value(monitor))
            return True

        callback = _MONITORENUMPROC(remember)
        if not self._user32.EnumDisplayMonitors(0, None, callback, 0):
            raise _win_error()
        return tuple(dict.fromkeys(self._dpi_for_monitor(handle) for handle in handles))

    def _load_private_font(self) -> None:
        """Make the bundled face available only to this Voice Muffin process."""

        if self._font_resource_path is not None:
            return
        path = str(locate_grid_font())
        if self._gdi32.AddFontResourceExW(path, _FR_PRIVATE, None) <= 0:
            raise OSError(f"show_font_load_failed: {path}")
        self._font_resource_path = path

    def _unload_private_font(self) -> None:
        path = self._font_resource_path
        if path is None:
            return
        if not self._gdi32.RemoveFontResourceExW(path, _FR_PRIVATE, None):
            raise OSError(f"show_font_remove_failed: {path}")
        self._font_resource_path = None

    def _dpi_for_point(
        self,
        point: PhysicalPoint,
        monitor_dpis: dict[int, int] | None = None,
    ) -> int:
        monitor = _handle_value(
            self._user32.MonitorFromPoint(
                _POINT(point.x, point.y),
                _MONITOR_DEFAULTTONEAREST,
            )
        )
        if monitor_dpis is not None and monitor in monitor_dpis:
            return monitor_dpis[monitor]
        dpi = self._dpi_for_monitor(monitor)
        if monitor_dpis is not None:
            monitor_dpis[monitor] = dpi
        return dpi

    def _dpi_for_monitor(self, monitor: int) -> int:
        if monitor and self._shcore is not None:
            dpi_x = wintypes.UINT()
            dpi_y = wintypes.UINT()
            result = self._shcore.GetDpiForMonitor(
                monitor,
                _MDT_EFFECTIVE_DPI,
                ctypes.byref(dpi_x),
                ctypes.byref(dpi_y),
            )
            if result == 0 and dpi_x.value > 0:
                return int(dpi_x.value)
        return self._system_dpi()

    def _system_dpi(self) -> int:
        getter = getattr(self._user32, "GetDpiForSystem", None)
        if getter is not None:
            value = int(getter())
            if value > 0:
                return value
        return 96

    def _font_for_dpi(self, dpi: int, font_px: int) -> int:
        cached = self._fonts_by_dpi.get(dpi)
        if cached is not None:
            return cached
        if self._font_resource_path is None:
            raise RuntimeError("show font resource is not loaded")
        handle = _handle_value(
            self._gdi32.CreateFontW(
                -font_px,
                0,
                0,
                0,
                _FW_NORMAL,
                0,
                0,
                0,
                _DEFAULT_CHARSET,
                _OUT_DEFAULT_PRECIS,
                _CLIP_DEFAULT_PRECIS,
                # Proggy Tiny has a 16 px grid. Between whole multiples GDI
                # snaps strokes unevenly, so request grayscale coverage there.
                _ANTIALIASED_QUALITY
                if font_px % GRID_FONT_SIZE_PX
                else _NONANTIALIASED_QUALITY,
                _FIXED_PITCH | _FF_MODERN,
                GRID_FONT_FAMILY,
            )
        )
        if not handle:
            raise _win_error()
        try:
            actual_family = self._selected_font_family(handle)
        except BaseException:
            self._gdi32.DeleteObject(handle)
            raise
        if actual_family != GRID_FONT_FAMILY:
            self._gdi32.DeleteObject(handle)
            raise ValueError(
                f"show_font_mismatch: expected {GRID_FONT_FAMILY!r}, "
                f"got {actual_family!r}"
            )
        self._fonts_by_dpi[dpi] = handle
        return handle

    def _selected_font_family(self, font: int) -> str:
        """Resolve GDI's physical face so a mapper fallback cannot pass silently."""

        dc = _handle_value(self._gdi32.CreateCompatibleDC(0))
        if not dc:
            raise _win_error()
        previous_font = 0
        try:
            previous_font = _handle_value(self._gdi32.SelectObject(dc, font))
            if not previous_font:
                raise _win_error()
            family = ctypes.create_unicode_buffer(64)
            if not self._gdi32.GetTextFaceW(dc, len(family), family):
                raise _win_error()
            return family.value
        finally:
            if previous_font:
                self._gdi32.SelectObject(dc, previous_font)
            self._gdi32.DeleteDC(dc)

    def _badge_raster(self, width: int, height: int, base_width: int) -> BadgeRaster:
        """Cache each distinct combination of monitor scale and label width."""

        key = (width, height, base_width)
        cached = self._badge_rasters.get(key)
        if cached is not None:
            return cached
        raster = render_badge_background(
            self._require_badge_background(),
            width,
            height,
            base_width=base_width,
        )
        self._badge_rasters[key] = raster
        return raster

    def _require_badge_background(self) -> BadgeBackground:
        if self._badge_background is None:
            raise RuntimeError("Show badge background is not initialized")
        return self._badge_background

    def _require_resident_canvas(self) -> _NativeFrame:
        if self._resident_canvas is None:
            raise RuntimeError("Show resident canvas is not initialized")
        return self._resident_canvas


def badge_metrics(
    font_size_px: int,
    dpi: int,
    font_scale_multipliers: FontScaleMultipliers = DEFAULT_FONT_SCALE_MULTIPLIERS,
) -> BadgeMetrics:
    """Scale badge geometry by DPI and apply the selected font multiplier."""

    for name, value in (("font_size_px", font_size_px), ("dpi", dpi)):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")

    def scale(dip: int) -> int:
        return max(1, round(dip * dpi / 96))

    return BadgeMetrics(
        font_px=max(
            1,
            round(font_size_px * pixel_font_scale(dpi, font_scale_multipliers)),
        ),
        padding_x=scale(2),
        padding_y=scale(1),
        corner_radius=scale(2),
        stroke_px=scale(1),
    )


def load_badge_background(
    path: str | Path,
    hotspot: tuple[int, int],
    label_style: str = "default",
) -> BadgeBackground:
    """Load one configurable RGBA PNG and validate its source-pixel hotspot."""

    from PIL import Image

    selected = Path(path).expanduser()
    with Image.open(selected) as source:
        if source.format != "PNG":
            raise ValueError(f"Show badge background is not a PNG: {selected}")
        # PNG stores pixels per metre, so a 384 DPI export reads as 383.9972.
        dpi = round(source.info.get("dpi", (96, 96))[0]) or 96
        image = source.convert("RGBA")
        image.load()
    width, height = image.size
    x, y = hotspot
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError(
            "show.badge_hotspot must be inside the badge background: "
            f"hotspot={hotspot}:size={width}x{height}"
        )
    return BadgeBackground(width, height, image.tobytes(), PhysicalPoint(x, y), dpi, label_style)


def render_badge_background(
    background: BadgeBackground,
    width: int,
    height: int,
    *,
    base_width: int | None = None,
) -> BadgeRaster:
    """Resize an RGBA badge and convert it to layered-window premultiplied BGRA."""

    if width <= 0 or height <= 0:
        raise ValueError("rendered badge dimensions must be positive")
    from PIL import Image

    image = Image.frombytes(
        "RGBA",
        (background.width, background.height),
        background.rgba,
    )
    if base_width is None:
        base_width = width
    if not 0 < base_width <= width:
        raise ValueError("base width must fit within the rendered badge")
    if image.size != (base_width, height):
        # Bilinear filtering avoids a darker rim from alpha overshoot at flat edges.
        image = image.resize((base_width, height), Image.Resampling.BILINEAR)
    hotspot_x = min(
        base_width - 1, round(background.hotspot.x * base_width / background.width)
    )
    if width > base_width:
        # Repeat one center column. A hotspot on the right cap travels with it.
        split = base_width // 2
        extra = width - base_width
        expanded = Image.new("RGBA", (width, height))
        expanded.paste(image, (0, 0))
        column = image.crop((split, 0, split + 1, height))
        strip = column.resize((extra, height), Image.Resampling.NEAREST)
        expanded.paste(strip, (split, 0))
        expanded.paste(image.crop((split, 0, base_width, height)), (split + extra, 0))
        image = expanded
        if hotspot_x > split:
            hotspot_x += extra
        elif hotspot_x == split and split:
            hotspot_x += extra // 2
    colors = LABEL_COLORS[background.label_style]
    if colors.background is not None:
        # Tint the finished silhouette once per cached size. An inner edge
        # keeps the arrow tip and click point fixed even on the outlined style.
        alpha_mask = image.getchannel("A")
        image = Image.new("RGB", image.size, f"#{colors.background:06x}")
        if colors.outline is not None:
            from PIL import ImageFilter

            interior = alpha_mask.filter(ImageFilter.MinFilter(3)).point(
                lambda value: 255 if value >= 96 else 0
            )
            edge = Image.new("RGB", image.size, f"#{colors.outline:06x}")
            image = Image.composite(image, edge, interior)
        image.putalpha(alpha_mask)
    rgba = image.tobytes()
    premultiplied = bytearray(len(rgba))
    for offset in range(0, len(rgba), 4):
        red, green, blue, alpha = rgba[offset : offset + 4]
        premultiplied[offset] = (blue * alpha + 127) // 255
        premultiplied[offset + 1] = (green * alpha + 127) // 255
        premultiplied[offset + 2] = (red * alpha + 127) // 255
        premultiplied[offset + 3] = alpha
    hotspot = PhysicalPoint(
        hotspot_x,
        min(
            height - 1,
            max(0, round(background.hotspot.y * height / background.height)),
        ),
    )
    return BadgeRaster(width, height, bytes(premultiplied), hotspot, colors.foreground)


def place_badge(
    target: ShowTarget,
    virtual_screen: Rect,
    width: int,
    height: int,
    hotspot: PhysicalPoint | None = None,
) -> Rect:
    """Align a full-size badge hotspot to its target and clamp it to the screen."""

    if width <= 0 or height <= 0:
        raise ValueError("badge dimensions must be positive")
    selected_hotspot = hotspot or PhysicalPoint(width // 2, height // 2)
    if not (0 <= selected_hotspot.x < width and 0 <= selected_hotspot.y < height):
        raise ValueError("badge hotspot must be inside the badge")
    if _intersect(target.visible_rect, virtual_screen) is None:
        raise ValueError("target visible rectangle is outside the virtual screen")
    # UIA targets can be narrower than their number; shrinking to that rectangle
    # clips otherwise identical labels, so only the physical screen bounds size it.
    rendered_width = min(width, virtual_screen.width)
    rendered_height = min(height, virtual_screen.height)
    rendered_hotspot_x = min(
        rendered_width - 1,
        round(selected_hotspot.x * rendered_width / width),
    )
    rendered_hotspot_y = min(
        rendered_height - 1,
        round(selected_hotspot.y * rendered_height / height),
    )
    desired_x = target.click_point.x - rendered_hotspot_x
    desired_y = target.click_point.y - rendered_hotspot_y
    x = min(
        max(desired_x, virtual_screen.x),
        virtual_screen.x + virtual_screen.width - rendered_width,
    )
    y = min(
        max(desired_y, virtual_screen.y),
        virtual_screen.y + virtual_screen.height - rendered_height,
    )
    return Rect(x, y, rendered_width, rendered_height)


def badge_has_nearby_neighbor(
    badge: Rect,
    painted: Sequence[Rect],
    threshold_x_px: int,
    threshold_y_px: int,
) -> bool:
    """Detect a badge within both configured physical center distances."""

    for name, value in (
        ("badge overlap X threshold", threshold_x_px),
        ("badge overlap Y threshold", threshold_y_px),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    center_x_twice = 2 * badge.x + badge.width
    center_y_twice = 2 * badge.y + badge.height
    for other in painted:
        other_center_x_twice = 2 * other.x + other.width
        other_center_y_twice = 2 * other.y + other.height
        if (
            abs(center_x_twice - other_center_x_twice) < 2 * threshold_x_px
            and abs(center_y_twice - other_center_y_twice) < 2 * threshold_y_px
        ):
            return True
    return False


def virtual_point_to_local(point: PhysicalPoint, virtual_screen: Rect) -> PhysicalPoint:
    return PhysicalPoint(point.x - virtual_screen.x, point.y - virtual_screen.y)


def virtual_rect_to_local(rect: Rect, virtual_screen: Rect) -> Rect:
    return replace(rect, x=rect.x - virtual_screen.x, y=rect.y - virtual_screen.y)


def _intersect(left: Rect, right: Rect) -> Rect | None:
    x1 = max(left.x, right.x)
    y1 = max(left.y, right.y)
    x2 = min(left.x + left.width, right.x + right.width)
    y2 = min(left.y + left.height, right.y + right.height)
    if x2 <= x1 or y2 <= y1:
        return None
    return Rect(x1, y1, x2 - x1, y2 - y1)


def _blit_badge_raster(
    bits: ctypes.c_void_p,
    canvas_width: int,
    canvas_height: int,
    rect: Rect,
    raster: BadgeRaster,
) -> None:
    """Copy one premultiplied tile into a known-transparent destination."""

    if not bits.value:
        raise RuntimeError("layered bitmap bits are unavailable")
    _validate_local_rect(canvas_width, canvas_height, rect)
    if (rect.width, rect.height) != (raster.width, raster.height):
        raise ValueError("badge raster dimensions do not match its destination")
    expected = raster.width * raster.height * 4
    if len(raster.premultiplied_bgra) != expected:
        raise ValueError("badge raster pixel buffer has the wrong size")
    source_pointer = ctypes.c_char_p(raster.premultiplied_bgra)
    source_address = ctypes.cast(source_pointer, ctypes.c_void_p).value
    if not source_address:
        raise RuntimeError("badge raster pixels are unavailable")
    row_bytes = rect.width * 4
    for row in range(rect.height):
        ctypes.memmove(
            bits.value + ((rect.y + row) * canvas_width + rect.x) * 4,
            source_address + row * row_bytes,
            row_bytes,
        )


def _blend_badge_raster(
    bits: ctypes.c_void_p,
    canvas_width: int,
    canvas_height: int,
    rect: Rect,
    raster: BadgeRaster,
) -> None:
    """Source-over blend one premultiplied PNG raster into the layered DIB."""

    if not bits.value:
        raise RuntimeError("layered bitmap bits are unavailable")
    _validate_local_rect(canvas_width, canvas_height, rect)
    if (rect.width, rect.height) != (raster.width, raster.height):
        raise ValueError("badge raster dimensions do not match its destination")
    expected = raster.width * raster.height * 4
    if len(raster.premultiplied_bgra) != expected:
        raise ValueError("badge raster pixel buffer has the wrong size")
    buffer = (ctypes.c_ubyte * (canvas_width * canvas_height * 4)).from_address(
        bits.value
    )
    source = raster.premultiplied_bgra
    for row in range(rect.height):
        source_offset = row * rect.width * 4
        destination_offset = ((rect.y + row) * canvas_width + rect.x) * 4
        for column in range(rect.width):
            source_pixel = source_offset + column * 4
            destination_pixel = destination_offset + column * 4
            source_alpha = source[source_pixel + 3]
            inverse_alpha = 255 - source_alpha
            for channel in range(3):
                source_value = source[source_pixel + channel]
                destination_value = buffer[destination_pixel + channel]
                buffer[destination_pixel + channel] = min(
                    255,
                    source_value
                    + (destination_value * inverse_alpha + 127) // 255,
                )
            destination_alpha = buffer[destination_pixel + 3]
            buffer[destination_pixel + 3] = min(
                255,
                source_alpha
                + (destination_alpha * inverse_alpha + 127) // 255,
            )


def _capture_bgra_region(
    bits: ctypes.c_void_p,
    canvas_width: int,
    canvas_height: int,
    rect: Rect,
) -> bytes:
    if not bits.value:
        raise RuntimeError("layered bitmap bits are unavailable")
    _validate_local_rect(canvas_width, canvas_height, rect)
    buffer = (ctypes.c_ubyte * (canvas_width * canvas_height * 4)).from_address(
        bits.value
    )
    row_bytes = rect.width * 4
    captured = bytearray(row_bytes * rect.height)
    for row in range(rect.height):
        source_offset = ((rect.y + row) * canvas_width + rect.x) * 4
        destination_offset = row * row_bytes
        captured[destination_offset : destination_offset + row_bytes] = bytes(
            buffer[source_offset : source_offset + row_bytes]
        )
    return bytes(captured)


def _center_badge_digits(raster: BadgeRaster, coverage: bytes) -> BadgeRaster:
    """Center the GDI ink bounds, preserving the badge's translucent backing."""

    from PIL import Image

    size = (raster.width, raster.height)
    mask = Image.frombytes("L", size, coverage)
    ink = mask.getbbox()
    if ink is None:
        return raster
    digits = mask.crop(ink)
    origin = ((raster.width - digits.width) // 2, (raster.height - digits.height) // 2)
    # The buffer stays in premultiplied BGRA order. Blend opaque ink into
    # all four channels so partial coverage restores alpha on the glyphs.
    tile = Image.frombytes("RGBA", size, raster.premultiplied_bgra)
    blue, green, red = raster.foreground.to_bytes(3, "little")
    tile.paste((blue, green, red, 255), origin, digits)
    return replace(raster, premultiplied_bgra=tile.tobytes())


def _validate_local_rect(canvas_width: int, canvas_height: int, rect: Rect) -> None:
    if canvas_width <= 0 or canvas_height <= 0:
        raise ValueError("layered bitmap dimensions must be positive")
    if (
        rect.width <= 0
        or rect.height <= 0
        or rect.x < 0
        or rect.y < 0
        or rect.x + rect.width > canvas_width
        or rect.y + rect.height > canvas_height
    ):
        raise ValueError("badge rectangle is outside the layered bitmap")


def _rgb(red: int, green: int, blue: int) -> int:
    return red | (green << 8) | (blue << 16)


def _exception_detail(operation: str, error: BaseException) -> str:
    return _bounded_detail(f"{operation}:{type(error).__name__}:{error}")


def _bounded_detail(value: str) -> str:
    return " ".join(value.split())[:512]


__all__ = [
    "SHOW_HINT_WINDOW_EX_STYLE",
    "BadgeBackground",
    "BadgeMetrics",
    "BadgeRaster",
    "CtypesShowHintBindings",
    "RendererSurface",
    "ShowHintBindings",
    "WindowsShowHintRenderer",
    "badge_has_nearby_neighbor",
    "badge_metrics",
    "load_badge_background",
    "place_badge",
    "render_badge_background",
    "virtual_point_to_local",
    "virtual_rect_to_local",
]
