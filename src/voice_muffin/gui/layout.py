# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Coalesce layout work without entering nested Tk paint loops."""

from __future__ import annotations

import math
import time
import tkinter
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import customtkinter as ctk
from PIL import Image, ImageDraw, ImageTk


class GuiLayout:
    """One main-thread queue; native callbacks only change its resize state."""

    def __init__(self, owner: Any, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.owner = owner
        self.clock = clock
        self.native_available = False
        self.resizing = False
        self.closed = False
        self._jobs: dict[object, tuple[float, int, Callable[[], None]]] = {}
        self._after: str | None = None
        self._due: float | None = None
        self._batch_depth = 0
        self._running = False
        self._retry_at = 0.0

    def begin_resize(self) -> None:
        # Called inside WindowProc: do not call Tk, including after_cancel here.
        self.resizing = True

    def end_resize(self) -> None:
        self.resizing = False

    def request(self, key: object, callback: Callable[[], None], *,
                delay_ms: int = 0, priority: int = 1) -> None:
        if self.closed:
            return
        self._jobs[key] = (self.clock() + delay_ms / 1000, priority, callback)
        self.pump()

    def cancel(self, key: object) -> None:
        self._jobs.pop(key, None)
        self.pump()

    @contextmanager
    def batch(self) -> Iterator[None]:
        self._batch_depth += 1
        try:
            yield
        finally:
            self._batch_depth -= 1
            self.pump()

    def pump(self) -> None:
        """Schedule the earliest job; resize exit is observed by the normal GUI pump."""
        if self.closed or self._running or self._batch_depth:
            return
        due = (
            max(min(job[0] for job in self._jobs.values()), self._retry_at)
            if self._jobs and not self.resizing else None
        )
        if self._after is not None and due == self._due:
            return
        if self._after is not None:
            self.owner.after_cancel(self._after)
            self._after = None
        self._due = due
        if due is not None:
            delay = max(0, math.ceil((due - self.clock()) * 1000))
            self._after = (self.owner.after(delay, self._run) if delay
                           else self.owner.after_idle(self._run))

    def _run(self) -> None:
        """Run a snapshot, retaining failed and newly requested work for a later turn."""
        self._after = None
        self._due = None
        if self.closed or self.resizing:
            return
        self._running = True
        try:
            # Commit viewport widths before deferred page content, regardless
            # of which native/message callback requested its work first.
            for key, job in sorted(self._jobs.items(), key=lambda item: item[1][1]):
                if self.resizing:
                    break
                if job[0] > self.clock() or self._jobs.get(key) != job:
                    continue
                del self._jobs[key]
                try:
                    job[2]()
                except Exception:
                    # Keep retries independent of shell rendering and avoid an idle spin.
                    self._jobs.setdefault(key, job)
                    self._retry_at = self.clock() + 1.0
                    raise
            self._retry_at = 0.0
        finally:
            self._running = False
            self.pump()

    def close(self) -> None:
        self.closed = True
        self.cancel_all()

    def cancel_all(self) -> None:
        self._jobs.clear()
        if self._after is not None:
            self.owner.after_cancel(self._after)
            self._after = None


@contextmanager
def _without_idle_flush(canvas: Any) -> Iterator[None]:
    """Suppress only this canvas's flush while CTk draws, preserving its renderer."""
    # CTk 6 scrollbars/menus call update_idletasks inside _draw. That reenters
    # layout midway through a batch; Tk's outer event loop already paints it.
    previous = canvas.__dict__.get("update_idletasks")
    had_override = "update_idletasks" in canvas.__dict__
    canvas.update_idletasks = lambda: None
    try:
        yield
    finally:
        if had_override:
            canvas.update_idletasks = previous
        else:
            del canvas.update_idletasks


class LayoutOptionMenu(ctk.CTkOptionMenu):
    """Keep the complete selection while fitting its display to a fixed-width menu."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._arrow_key: tuple[int, str] | None = None
        super().__init__(*args, **kwargs)
        self._text_label.bind("<Configure>", self._fit_label, add="+")

    def _draw(self, no_color_updates: bool = False) -> None:
        with _without_idle_flush(self._canvas):
            super()._draw(no_color_updates)
        # CTk's font glyph develops holes at fractional Windows scaling. Keep
        # its item for CTk's redraws, but show a single antialiased stroke.
        canvas = self._canvas
        canvas.itemconfigure("dropdown_arrow", state="hidden")
        height = self._apply_widget_scaling(self._current_height)
        size = max(1, round(height * 0.45))
        color = str(self._text_label.cget("fg"))
        if self._arrow_key != (size, color):
            # Tk also supplies named colours such as gray74 that Pillow doesn't know.
            ink = tuple(channel >> 8 for channel in self.winfo_rgb(color))
            icon = Image.new("RGBA", (96, 96))
            pen = ImageDraw.Draw(icon)
            pen.line((15, 32, 48, 65, 81, 32), fill=ink, width=14, joint="curve")
            for x in (15, 81):
                pen.ellipse((x - 7, 25, x + 7, 39), fill=ink)
            self._arrow = ImageTk.PhotoImage(
                icon.resize((size, size), Image.Resampling.BOX), master=self,
            )
            if self._arrow_key is None:
                self._arrow_item = canvas.create_image(0, 0, image=self._arrow)
            else:
                canvas.itemconfigure(self._arrow_item, image=self._arrow)
            self._arrow_key = (size, color)
        x = self._apply_widget_scaling(self._current_width) - height / 2
        canvas.coords(self._arrow_item, round(x), round(height / 2))

    def set(self, value: str) -> None:
        super().set(value)
        self._fit_label()

    def _dropdown_callback(self, value: str) -> None:
        super()._dropdown_callback(value)
        self._fit_label()

    def _fit_label(self, _event: object = None) -> None:
        """Ellipsize only the closed label, leaving selection and popup values intact."""
        label = self._text_label
        if self._dynamic_resizing or label.winfo_width() <= 1:
            return
        room = label.winfo_width() - 2 * int(label.cget("borderwidth"))
        room -= round(self._apply_widget_scaling(3))
        font = label.cget("font")

        def fits(text: str) -> bool:
            return int(self.tk.call("font", "measure", font, "-displayof", str(label), text)) <= room

        value = self.get()
        shown = value
        if not fits(value):
            # Reserve up to a third for complete suffixes like " (2)" or " — default".
            suffix = ""
            for i in range(len(value) * 2 // 3, len(value)):
                if value[i] in " )" and fits("…" + value[i:]):
                    suffix = value[i:]
                    break
            low, high = 0, len(value) - len(suffix)
            shown = "…" + suffix if fits("…") else ""
            while low + 1 < high:
                keep = (low + high) // 2
                candidate = value[:keep].rstrip() + "…" + suffix
                if fits(candidate):
                    shown, low = candidate, keep
                else:
                    high = keep
        if label.cget("text") != shown:
            label.configure(text=shown)


class LayoutScrollbar(ctk.CTkScrollbar):
    """CTk's scrollbar; ``autohide`` paints the thumb in the track colour while nothing scrolls."""

    def __init__(self, *args: Any, autohide: bool = False, **kwargs: Any) -> None:
        self.autohide = autohide
        super().__init__(*args, **kwargs)

    @property
    def idle(self) -> bool:
        return self.autohide and self._start_value <= 0.0 and self._end_value >= 1.0

    def _draw(self, no_color_updates: bool = False) -> None:
        with _without_idle_flush(self._canvas):
            super()._draw(no_color_updates)
        if self.idle:
            # CTk always draws a full-length thumb; with nothing to scroll it is noise.
            track = self._bg_color if self._fg_color == "transparent" else self._fg_color
            color = self._apply_appearance_mode(track)
            self._canvas.itemconfig("scrollbar_parts", fill=color, outline=color)

    def _on_enter(self, event: Any = 0) -> None:
        if not self.idle:
            super()._on_enter(event)

    def set(self, start_value: float, end_value: float) -> None:
        values = (float(start_value), float(end_value))
        if values != self.get():
            super().set(*values)


def _replace_scrollbar(
    frame: ctk.CTkScrollableFrame, scrollbar: Mapping[str, Any] | None,
) -> LayoutScrollbar:
    """Swap a vertical CTkScrollableFrame's scrollbar for a LayoutScrollbar; the caller regrids."""

    # CTk has no scrollbar factory. Replace just this instance, preserving
    # its appearance and the existing scrolling/geometry implementation.
    old: Any = frame._scrollbar
    options = {name: old.cget(name) for name in (
        "fg_color", "button_color", "button_hover_color", "corner_radius",
        "border_spacing", "minimum_pixel_length", "width", "height",
    )}
    # CTkScrollableFrame forwards only colours; ``scrollbar`` sets any
    # LayoutScrollbar option (thin, square, auto-hiding thumbs).
    options.update(scrollbar or {})
    canvas: Any = frame._parent_canvas
    bar = LayoutScrollbar(
        frame._parent_frame, orientation="vertical", command=canvas.yview, **options,
    )
    canvas.configure(yscrollcommand=bar.set)
    old.destroy()
    return bar


class IslandScrollableFrame(ctk.CTkScrollableFrame):
    """A scrolling area: content inset by ``pad`` and a thin thumb in the right-hand inset.

    CTk insets the content only by the corner radius plus the border, which is
    nothing on the square area inside a card.
    """

    _scrollbar: Any

    def __init__(
        self, master: Any, *, pad: int, scrollbar: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._island_pad = pad
        super().__init__(master, **kwargs)
        self._scrollbar = _replace_scrollbar(self, scrollbar)
        self._create_grid()

    def _create_grid(self) -> None:
        super()._create_grid()
        # CTk draws a square frame's right border a pixel inside its edge, so
        # the scrollbar keeps one more pixel clear, as CTk's own layout does.
        border = self._apply_widget_scaling(self._parent_frame.cget("border_width")) + 1
        pad = self._apply_widget_scaling(self._island_pad)
        self._parent_canvas.grid_configure(padx=(pad, 0), pady=pad)
        self._scrollbar.grid_configure(padx=(0, border), pady=border)


class LayoutScrollableFrame(ctk.CTkScrollableFrame):
    """Keep the viewport live while width changes wait for the resize gate."""

    _scrollbar: Any

    def __init__(
        self, master: Any, *, layout: GuiLayout, scrollbar: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.layout = layout
        self.ready = False
        self.width_commits = 0
        self._committed_width = 0
        self._ready_callback: Callable[[], None] | None = None
        super().__init__(master, **kwargs)
        self._scrollbar = _replace_scrollbar(self, scrollbar)
        self._create_grid()
        self.bind("<Configure>", self._request_region)
        # Content that shrinks out of the view is unmapped by the canvas, not
        # resized, so no <Configure> arrives; the region must still follow it.
        tkinter.Misc.bind(self, "<Unmap>", self._request_region, "+")
        self._parent_canvas.bind("<Map>", self._mapped, add="+")
        self._parent_canvas.bind("<Unmap>", self._unmapped, add="+")

    def when_ready(self, callback: Callable[[], None]) -> None:
        self._ready_callback = callback
        if self.ready:
            self.layout.request((self, "ready"), self._notify_ready)

    def _notify_ready(self) -> None:
        callback, self._ready_callback = self._ready_callback, None
        if callback is not None and self.ready and self.winfo_ismapped():
            callback()

    def _mapped(self, event: Any) -> None:
        self._fit_frame_dimensions_to_canvas(event)

    def _unmapped(self, event: Any) -> None:
        self.ready = False
        self._ready_callback = None
        for kind in ("width", "region", "ready"):
            self.layout.cancel((self, kind))

    def _fit_frame_dimensions_to_canvas(self, event: Any) -> None:
        if self.ready and self._parent_canvas.winfo_width() == self._committed_width:
            self.layout.cancel((self, "width"))
            return
        # Native resize end releases this job. Only the portable fallback uses
        # a quiet-period timer; first mapping must not wait for that timer.
        delay = 400 if self.ready and not self.layout.native_available else 0
        self.layout.request((self, "width"), self._commit_width, delay_ms=delay, priority=0)

    def _commit_width(self) -> None:
        if not self._parent_canvas.winfo_ismapped():
            return
        width = self._parent_canvas.winfo_width()
        if width <= 1:
            return
        if width != self._committed_width:
            # Canvas sizes are already physical pixels; CTk labels convert
            # their own logical wraplengths separately.
            self._parent_canvas.itemconfigure(self._create_window_id, width=width)
            self._committed_width = width
            self.width_commits += 1
        self.ready = True
        if self._ready_callback is not None:
            self.layout.request((self, "ready"), self._notify_ready)

    def _request_region(self, event: Any) -> None:
        self.layout.request((self, "region"), self._commit_region)

    def _commit_region(self) -> None:
        # Check the viewport: the content itself is unmapped while out of view.
        if self._parent_canvas.winfo_ismapped():
            self._parent_canvas.configure(scrollregion=self._parent_canvas.bbox("all"))

    def destroy(self) -> None:
        self._unmapped(None)
        super().destroy()
