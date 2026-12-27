# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Serialized overlay rendering and a bounded, monitor-local full-frame cache."""

from __future__ import annotations

import queue
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol, TypeVar

from voice_muffin.core.grid import (
    DEFAULT_FONT_SCALE_MULTIPLIERS,
    GRID_ALPHABET,
    GRID_CACHE_BYTES,
    GRID_FONT_FAMILY,
    GRID_FONT_FILE,
    GRID_FONT_SIZE_PX,
    GRID_LABEL_BACKGROUND_ALPHA,
    GRID_LABEL_BACKGROUND_COLOR,
    GRID_LABEL_TEXT_COLOR,
    GRID_RENDER_VERSION,
    FontScaleMultipliers,
    GridDisplay,
    GridLayout,
    GridSnapshot,
    build_grid_layout,
)

T = TypeVar("T")


@dataclass(frozen=True)
class GridStyle:
    # Retain the config key; this is the source size before integer monitor scaling.
    font_size_px: int = GRID_FONT_SIZE_PX
    font_scale_multipliers: FontScaleMultipliers = DEFAULT_FONT_SCALE_MULTIPLIERS
    font_weight: int = 400
    font_file: str = GRID_FONT_FILE
    font_family: str = GRID_FONT_FAMILY
    text_padding_dip: int = 1
    foreground: int = GRID_LABEL_TEXT_COLOR
    background: int = GRID_LABEL_BACKGROUND_COLOR
    background_alpha: int = GRID_LABEL_BACKGROUND_ALPHA
    hotspot: int = 0xD000FF
    hotspot_radius_dip: int = 2
    # Keep the label backing clear of the enlarged hotspot.
    label_gap_dip: int = 3
    version: str = GRID_RENDER_VERSION
    alphabet: str = GRID_ALPHABET
    label_style: str = "default"


@dataclass(frozen=True)
class GridFrameKey:
    monitor_id: str
    width: int
    height: int
    dpi: int
    cell_size_px: int
    style: GridStyle
    offset_x_px: int = 0
    offset_y_px: int = 0


@dataclass(frozen=True)
class GridRenderStats:
    cache: Literal["miss", "bitmap_hit", "resident_hit"]
    cached_bytes: int
    raster_ms: float
    present_ms: float
    ack_ms: float


@dataclass(frozen=True)
class GridRenderResult:
    snapshot: GridSnapshot
    stats: GridRenderStats


class GridNativeBindings(Protocol):
    """All methods run on the owner thread; resources never cross into input code."""

    def initialize(self) -> None: ...
    def displays(self) -> tuple[GridDisplay, ...]: ...
    def foreground_monitor_id(self) -> str: ...
    def measure(self, display: GridDisplay, style: GridStyle) -> tuple[int, int]: ...
    def rasterize(self, layout: GridLayout, style: GridStyle) -> object: ...
    def present(self, frame: object, display: GridDisplay, *, upload: bool, visible: bool) -> None: ...
    def release(self, frame: object) -> None: ...
    def hide(self) -> None: ...
    def pump_messages(self) -> bool: ...
    def destroy(self) -> None: ...


@dataclass
class _Frame:
    key: GridFrameKey
    layout: GridLayout
    native: object

    @property
    def byte_count(self) -> int:
        return self.key.width * self.key.height * 4


class GridFrameCache:
    """Owned by one renderer thread, so same-key builds are naturally coalesced."""

    def __init__(self, bindings: GridNativeBindings, *, budget: int = GRID_CACHE_BYTES) -> None:
        if budget <= 0:
            raise ValueError("grid cache budget must be positive")
        self.bindings = bindings
        self.budget = budget
        self.frames: OrderedDict[GridFrameKey, _Frame] = OrderedDict()
        self.requests: dict[tuple[str, int, int, int, int, GridStyle, int, int], GridFrameKey] = {}
        self.resident: GridFrameKey | None = None
        self.visible: GridFrameKey | None = None

    @property
    def byte_count(self) -> int:
        return sum(frame.byte_count for frame in self.frames.values())

    def prepare(
        self, display: GridDisplay, cell_size_dip: int, style: GridStyle, *, visible: bool,
        layout: GridLayout | None = None,
    ) -> tuple[GridLayout, GridRenderStats]:
        started = time.perf_counter()
        bounds = display.bounds
        if layout is not None and (layout.width, layout.height, layout.dpi) != (
            bounds.width, bounds.height, display.dpi,
        ):
            raise ValueError("grid layout must match the rendering display")
        offsets = (0, 0) if layout is None else (layout.offset_x_px, layout.offset_y_px)
        request = (display.monitor_id, bounds.width, bounds.height, display.dpi, cell_size_dip, style,
                   *offsets)
        key = self.requests.get(request)
        frame = None if key is None else self.frames.get(key)
        raster_ms = 0.0
        cache: Literal["miss", "bitmap_hit", "resident_hit"] = "bitmap_hit"
        if frame is None:
            if layout is None:
                minimum_width, minimum_height = self.bindings.measure(display, style)
                layout = build_grid_layout(
                    bounds.width, bounds.height, display.dpi, cell_size_dip,
                    minimum_width_px=minimum_width, minimum_height_px=minimum_height,
                )
            key = GridFrameKey(display.monitor_id, bounds.width, bounds.height,
                               display.dpi, layout.cell_size_px, style, *offsets)
            frame = self.frames.get(key)
            if frame is None:
                raster_started = time.perf_counter()
                native = self.bindings.rasterize(layout, style)
                raster_ms = (time.perf_counter() - raster_started) * 1000
                frame = _Frame(key, layout, native)
                self.frames[key] = frame
                cache = "miss"
            self.requests[request] = key
        key = frame.key
        if self.resident == key:
            cache = "resident_hit"
        present_started = time.perf_counter()
        self.bindings.present(frame.native, display, upload=self.resident != key, visible=visible)
        present_ms = (time.perf_counter() - present_started) * 1000
        self.resident = key
        self.visible = key if visible else None
        self.frames.move_to_end(key)
        # The displayed frame may exceed the budget, but is released on hide.
        self._trim(protect=key if visible else None)
        return frame.layout, GridRenderStats(cache, self.byte_count, raster_ms,
                                             present_ms, (time.perf_counter() - started) * 1000)

    def hide(self) -> None:
        self.bindings.hide()
        self.visible = None
        self._trim()

    def remove_monitors(self, monitor_ids: set[str]) -> None:
        for key in tuple(self.frames):
            if key.monitor_id not in monitor_ids:
                self._evict(key)

    def clear(self) -> None:
        errors: list[Exception] = []
        for key in tuple(self.frames):
            try:
                self._evict(key)
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise ExceptionGroup("grid_cache_cleanup_failed", errors)

    def _trim(self, *, protect: GridFrameKey | None = None) -> None:
        for key in tuple(self.frames):
            if self.byte_count <= self.budget:
                break
            if key != protect and key != self.visible:
                self._evict(key)

    def _evict(self, key: GridFrameKey) -> None:
        frame = self.frames.pop(key)
        try:
            self.bindings.release(frame.native)
        finally:
            self.requests = {request: value for request, value in self.requests.items() if value != key}
            if self.resident == key:
                self.resident = None
            if self.visible == key:
                self.visible = None


class GridRenderer:
    """Hidden prewarming, display discovery and native rendering share one queue."""

    def __init__(
        self, bindings: GridNativeBindings | None, *, budget: int = GRID_CACHE_BYTES,
        timeout: float = 5.0, unavailable_reason: str = "grid_unavailable",
    ) -> None:
        self.bindings = bindings
        self.cache = None if bindings is None else GridFrameCache(bindings, budget=budget)
        self.timeout = timeout
        self.unavailable_reason = unavailable_reason
        self.style = GridStyle()
        self._queue: queue.Queue[tuple[Callable[[], Any], Future[Any]] | None] = queue.Queue()
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._stopped = False
        self._error = ""
        self._cleanup_failed = False
        self._rendered_epoch: int | None = None

    @property
    def available(self) -> bool:
        return self.bindings is not None and not self._stopped and not self._error

    def start(self, *, prewarm_cell_size_dip: int | None = None) -> None:
        with self._lock:
            if self._thread is not None or self.bindings is None or self._stopped:
                return
            self._thread = threading.Thread(target=self._run, name="voice-muffin-grid", daemon=False)
            if prewarm_cell_size_dip is not None:
                # This work cannot activate a mode or publish a selectable snapshot.
                self._queue.put((lambda: self._prepare(0, prewarm_cell_size_dip, None, False), Future()))
            try:
                self._thread.start()
            except RuntimeError as exc:
                self._thread = None
                self._error = f"grid_thread_start_failed: {exc}"

    def show(self, epoch: int, cell_size_dip: int, monitor_id: str | None = None, *,
             layout: GridLayout | None = None) -> GridRenderResult:
        if epoch <= 0:
            raise ValueError("grid activation epoch must be positive")
        started = time.perf_counter()
        result = self._call(lambda: self._prepare(epoch, cell_size_dip, monitor_id, True, layout))
        stats = result.stats
        return GridRenderResult(result.snapshot, GridRenderStats(
            stats.cache, stats.cached_bytes, stats.raster_ms, stats.present_ms,
            (time.perf_counter() - started) * 1000,
        ))

    def display(self, monitor_id: str) -> GridDisplay | None:
        return self._call(lambda: next((d for d in self._displays() if d.monitor_id == monitor_id), None))

    def validate(self, snapshot: GridSnapshot) -> str | None:
        return self._call(lambda: self._validate(snapshot))

    def redraw(self, epoch: int, cell_size_dip: int, snapshot: GridSnapshot,
               layout: GridLayout) -> GridRenderResult | str:
        """Recheck the admitted frame on the owner thread before replacing its pixels."""
        if epoch <= 0:
            raise ValueError("grid activation epoch must be positive")
        def redraw() -> GridRenderResult | str:
            reason = self._validate(snapshot)
            if reason is not None:
                # Display churn is a refused request, not a fatal native-thread error.
                return reason
            return self._render(epoch, cell_size_dip, snapshot.display, True, layout)
        started = time.perf_counter()
        result = self._call(redraw)
        if isinstance(result, str):
            return result
        return GridRenderResult(result.snapshot, replace(
            result.stats, ack_ms=(time.perf_counter() - started) * 1000,
        ))

    def _validate(self, snapshot: GridSnapshot) -> str | None:
        """Owner-thread validation shared by input checks and atomic redraw admission."""
        if self._rendered_epoch != snapshot.epoch:
            return "grid_snapshot_stale"
        display = next((d for d in self._displays() if d.monitor_id == snapshot.display.monitor_id), None)
        if display is None:
            return "grid_monitor_removed"
        return None if display == snapshot.display else "grid_display_changed"

    def hide(self) -> None:
        if self._thread is None or self.bindings is None:
            return
        def hide() -> None:
            self._rendered_epoch = None
            assert self.cache is not None
            self.cache.hide()
        self._call(hide)

    def stop(self, deadline_monotonic: float) -> bool:
        with self._lock:
            self._stopped = True
            thread = self._thread
            self._queue.put(None)
        if thread is None:
            return True
        thread.join(max(0.0, deadline_monotonic - time.monotonic()))
        return not thread.is_alive() and not self._cleanup_failed

    def _call(self, action: Callable[[], T]) -> T:
        with self._lock:
            if not self.available:
                raise RuntimeError(self._error or self.unavailable_reason)
            self.start()
            future: Future[T] = Future()
            self._queue.put((action, future))
        try:
            return future.result(self.timeout)
        except TimeoutError:
            # A timed-out presentation must never appear later as a live grid.
            self._error = "grid_renderer_ack_timeout"
            future.cancel()
            self._queue.put(None)
            raise

    def _prepare(self, epoch: int, dip: int, monitor_id: str | None, visible: bool,
                 layout: GridLayout | None = None) -> GridRenderResult:
        assert self.bindings is not None and self.cache is not None
        displays = self._displays()
        selected = monitor_id or self.bindings.foreground_monitor_id()
        display = next((item for item in displays if item.monitor_id == selected), None)
        if display is None:
            raise RuntimeError("grid_monitor_removed")
        if layout is not None and (layout.width, layout.height, layout.dpi) != (
            display.bounds.width, display.bounds.height, display.dpi,
        ):
            # Origin-only rebinds retain refinement; a new pixel geometry starts fresh.
            layout = None
        return self._render(epoch, dip, display, visible, layout)

    def _render(self, epoch: int, dip: int, display: GridDisplay, visible: bool,
                layout: GridLayout | None = None) -> GridRenderResult:
        """Publish the epoch only after the matching frame has been presented."""
        assert self.cache is not None
        layout, stats = self.cache.prepare(display, dip, self.style, visible=visible, layout=layout)
        self._rendered_epoch = epoch if visible else None
        return GridRenderResult(GridSnapshot(epoch, display, layout), stats)

    def _displays(self) -> tuple[GridDisplay, ...]:
        assert self.bindings is not None and self.cache is not None
        displays = self.bindings.displays()
        self.cache.remove_monitors({display.monitor_id for display in displays})
        return displays

    def _run(self) -> None:
        assert self.bindings is not None and self.cache is not None
        try:
            self.bindings.initialize()
            while not self._stopped and not self._error:
                try:
                    item = self._queue.get(timeout=0.02)
                except queue.Empty:
                    if not self.bindings.pump_messages():
                        raise RuntimeError("grid_message_loop_exited")
                    continue
                if item is None:
                    break
                action, future = item
                if not future.set_running_or_notify_cancel():
                    continue
                try:
                    result = action()
                except Exception as exc:
                    future.set_exception(exc)
                    # Native failures invalidate resident pixels and input authority.
                    raise
                else:
                    future.set_result(result)
                if not self.bindings.pump_messages():
                    raise RuntimeError("grid_message_loop_exited")
        except BaseException as exc:
            self._error = f"grid_renderer_failed: {type(exc).__name__}: {exc}"
        finally:
            self._rendered_epoch = None
            try:
                self.cache.clear()
            except Exception as exc:
                self._cleanup_failed = True
                self._error += f"; grid_cache_cleanup_failed: {exc}"
            try:
                self.bindings.destroy()
            except Exception as exc:
                self._cleanup_failed = True
                self._error += f"; grid_window_cleanup_failed: {exc}"
            self._stopped = True
            while True:
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
                if item is not None and not item[1].done():
                    item[1].set_exception(RuntimeError(self._error or "grid_renderer_stopped"))


def create_grid_renderer(*, enabled: bool, live: bool) -> GridRenderer:
    if not enabled or not live or sys.platform != "win32":
        return GridRenderer(None, unavailable_reason="grid_disabled" if not enabled else "grid_requires_live_windows")
    from voice_muffin.platform.windows.grid import CtypesGridBindings
    try:
        return GridRenderer(CtypesGridBindings())
    except (OSError, AttributeError) as exc:
        return GridRenderer(None, unavailable_reason=f"grid_native_unavailable: {exc}")
