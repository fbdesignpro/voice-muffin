# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Lightweight dotted paper, scroll page, logo, meter and slider for the GUI."""

from __future__ import annotations

import tkinter
from collections.abc import Callable, Mapping
from typing import Any

from PIL import ImageTk

from .assets import muffin_image
from .cards import rounded_face
from .layout import GuiLayout, LayoutScrollableFrame
from .plain_widgets import Color, PlainLabel, _CtkPlumbing, master_color
from .theme import (
    ACCENT,
    CONTROL_EDGE,
    DISABLED,
    DOT_STEP,
    FIELD,
    FIELD_EDGE,
    INK,
    OUTER_PAD,
    PAPER,
    PAPER_DOT,
    PEACH,
    PILL_STROKE,
    SCROLL_COLOR,
    SCROLL_THUMB,
    SCROLL_THUMB_MIN,
    meter_options,
)


class PaperPainter:
    """Dotted paper on any canvas, phased to the toplevel's own grid.

    Every painted surface measures its offset from the window's client origin,
    so the dots continue across the backdrop, pages, and scroll content.
    """

    def __init__(self, canvas: tkinter.Canvas, *, anchor: tkinter.Misc | None = None) -> None:
        self._canvas = canvas
        # Scroll content shares its viewport's canvas coordinates, so it is phased by it.
        self._anchor = canvas if anchor is None else anchor
        self._painted: tuple[int, int, int, str] | None = None
        self._covered = (0, 0)

    def paint(self, step: int, color: str) -> None:
        canvas = self._canvas
        step = max(4, step)
        top = self._anchor.winfo_toplevel()
        phase_x = (top.winfo_rootx() - self._anchor.winfo_rootx()) % step
        phase_y = (top.winfo_rooty() - self._anchor.winfo_rooty()) % step
        need = (
            max(canvas.winfo_width(), canvas.winfo_reqwidth()),
            max(canvas.winfo_height(), canvas.winfo_reqheight()),
        )
        key = (step, phase_x, phase_y, color)
        if key == self._painted and need[0] <= self._covered[0] and need[1] <= self._covered[1]:
            return
        # Cover at least the screen so ordinary resizes never repaint.
        width = max(need[0], canvas.winfo_screenwidth())
        height = max(need[1], canvas.winfo_screenheight())
        canvas.delete("paper")
        # Windows substitutes a stock dash pattern on long gaps. Tile one
        # transparent scanline instead of creating thousands of canvas items.
        dot = tkinter.PhotoImage(master=canvas, width=step, height=2)
        dot.put(color, to=(0, 0, 2, 2))
        self._dots = tkinter.PhotoImage(master=canvas, width=width, height=2)
        canvas.tk.call(self._dots, "copy", dot, "-to", 0, 0, width, 2)
        for y in range(phase_y, height, step):
            canvas.create_image(phase_x, y, image=self._dots, anchor="nw", tags=("paper",))
        canvas.tag_lower("paper")
        self._painted = key
        self._covered = (width, height)


class DottedPaper(_CtkPlumbing, tkinter.Canvas):
    """A canvas used as a container: children are gridded over its paper."""

    surface_color: Color = PAPER

    def __init__(self, master: Any, *, anchor: tkinter.Misc | None = None) -> None:
        tkinter.Canvas.__init__(
            self, master, width=1, height=1, borderwidth=0, highlightthickness=0, takefocus=0,
        )
        self._init_plumbing()
        self._painter = PaperPainter(self, anchor=anchor)
        self.bind("<Configure>", self.paint, add="+")
        self.bind("<Map>", self.paint, add="+")
        self._refresh_colors()

    def paint(self, _event: object = None) -> None:
        self._painter.paint(
            round(self._apply_widget_scaling(DOT_STEP)), self._apply_appearance_mode(PAPER_DOT),
        )

    def send_to_back(self) -> None:
        """Stack this window under its siblings (Canvas.lower only moves items)."""
        tkinter.Misc.lower(self)

    def _refresh_scaling(self) -> None:
        self.paint()

    def _refresh_colors(self) -> None:
        tkinter.Canvas.configure(self, bg=self._apply_appearance_mode(self.surface_color))
        self.paint()


class PaperScrollableFrame(LayoutScrollableFrame):
    """A scroll page whose content, and any viewport below it, is dotted paper.

    Grid children into ``content``; the inner frame itself would paint over
    the dots. Only for content of bounded height (Home): ``content`` is a
    canvas as tall as the page, and Tk's canvas redraw stalls the window once
    a canvas reaches tens of thousands of pixels.

    There is no scrollbar column: while the content overflows, a thin thumb is
    drawn on the content in its right margin (``gutter`` logical pixels), so
    the cards keep the page's full width and line up with the header.
    """

    def __init__(self, master: Any, *, layout: GuiLayout, gutter: int = OUTER_PAD) -> None:
        self._gutter = gutter
        super().__init__(master, layout=layout, fg_color=PAPER, corner_radius=0, border_width=0)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self.content = DottedPaper(self, anchor=self._parent_canvas)
        self.content.grid(row=0, column=0, sticky="nsew")
        self._viewport_paper = PaperPainter(self._parent_canvas)
        # Let Home's weighted row fill spare height above the stats. A minimum
        # keeps longer notices and stacked layouts naturally scrollable.
        self._parent_canvas.bind(
            "<Configure>", lambda event: self.grid_rowconfigure(0, minsize=event.height), add="+",
        )
        self._parent_canvas.bind("<Configure>", self._paint_paper, add="+")
        self._parent_canvas.bind("<Map>", self._paint_paper, add="+")
        # CTkFrame.bind targets its inner canvas; moving the page needs the frame.
        tkinter.Misc.bind(self._parent_frame, "<Configure>", self._paint_paper, "+")

        self._view = (0.0, 1.0)
        self._thumb_hot = False
        # Pointer screen y and first visible fraction when a thumb drag began.
        self._drag: tuple[int, float] | None = None
        self._parent_canvas.configure(yscrollcommand=self._scrolled)
        content = self.content
        content.bind("<Configure>", self._draw_thumb, add="+")
        content.bind("<Motion>", self._thumb_motion, add="+")
        content.bind("<Leave>", self._thumb_leave, add="+")
        content.bind("<ButtonPress-1>", self._thumb_press, add="+")
        content.bind("<B1-Motion>", self._thumb_drag, add="+")
        content.bind("<ButtonRelease-1>", self._thumb_release, add="+")

    def _create_grid(self) -> None:
        super()._create_grid()
        # CTk re-grids its scrollbar from __init__ and some configure calls;
        # this page shows the drawn thumb instead.
        self._scrollbar.grid_forget()

    @property
    def overflowing(self) -> bool:
        return self._view[0] > 0.0 or self._view[1] < 1.0

    def _scrolled(self, first: str | float, last: str | float) -> None:
        self._view = (float(first), float(last))
        self._draw_thumb()

    def _thumb_geometry(self) -> tuple[float, float, float, float, float]:
        """Thumb box in content pixels, plus how far it can travel."""
        content = self.content
        first, last = self._view
        total = max(1, content.winfo_height())
        top, bottom = first * total, last * total
        scale = content._apply_widget_scaling
        gutter = round(scale(self._gutter))
        width = max(2, round(scale(SCROLL_THUMB)))
        inset = (gutter - width) // 2
        right = content.winfo_width() - inset
        track = max(1.0, bottom - top - 2 * inset)
        length = min(track, max(scale(SCROLL_THUMB_MIN), (last - first) * track))
        travel = track - length
        hidden = max(1e-9, 1.0 - (last - first))
        y0 = top + inset + travel * min(1.0, first / hidden)
        return right - width, y0, right, y0 + length, travel

    def _draw_thumb(self, _event: object = None) -> None:
        content = self.content
        if not self.overflowing:
            content.delete("thumb")
            return
        x0, y0, x1, y1, _travel = self._thumb_geometry()
        color = self._apply_appearance_mode(INK if self._thumb_hot or self._drag else SCROLL_COLOR)
        if content.find_withtag("thumb"):
            content.coords("thumb", x0, y0, x1, y1)
            content.itemconfigure("thumb", fill=color)
        else:
            content.create_rectangle(x0, y0, x1, y1, fill=color, width=0, tags=("thumb",))

    def _in_gutter(self, x: int) -> bool:
        gutter = self.content._apply_widget_scaling(self._gutter)
        return self.overflowing and x >= self.content.winfo_width() - gutter

    def _thumb_motion(self, event: Any) -> None:
        hot = self._in_gutter(event.x)
        if hot != self._thumb_hot:
            self._thumb_hot = hot
            self._draw_thumb()

    def _thumb_leave(self, _event: object) -> None:
        if self._thumb_hot and self._drag is None:
            self._thumb_hot = False
            self._draw_thumb()

    def _thumb_press(self, event: Any) -> None:
        if not self._in_gutter(event.x):
            return
        _x0, y0, _x1, y1, _travel = self._thumb_geometry()
        if y0 <= event.y <= y1:
            self._drag = (event.y_root, self._view[0])
            self._draw_thumb()
        else:
            # Clicking the margin above or below the thumb pages, like a track.
            self._parent_canvas.yview_scroll(-1 if event.y < y0 else 1, "pages")

    def _thumb_drag(self, event: Any) -> None:
        if self._drag is None:
            return
        start_y, start_first = self._drag
        first, last = self._view
        travel = self._thumb_geometry()[4]
        hidden = 1.0 - (last - first)
        if travel > 0:
            target = start_first + (event.y_root - start_y) / travel * hidden
            self._parent_canvas.yview_moveto(min(hidden, max(0.0, target)))

    def _thumb_release(self, event: Any) -> None:
        if self._drag is not None:
            self._drag = None
            self._thumb_hot = self._in_gutter(event.x)
            self._draw_thumb()

    def _paint_paper(self, _event: object = None) -> None:
        self._viewport_paper.paint(
            round(self._apply_widget_scaling(DOT_STEP)), self._apply_appearance_mode(PAPER_DOT),
        )
        self.content.paint()

    def _commit_region(self) -> None:
        # The viewport's paper reaches past the content; only the content scrolls.
        if self._parent_canvas.winfo_ismapped():
            self._parent_canvas.configure(
                scrollregion=self._parent_canvas.bbox(self._create_window_id),
            )

    def _set_appearance_mode(self, mode_string: str) -> None:
        super()._set_appearance_mode(mode_string)
        self._paint_paper()
        self._draw_thumb()

    def _set_scaling(self, new_widget_scaling: float, new_window_scaling: float) -> None:
        super()._set_scaling(new_widget_scaling, new_window_scaling)
        self._paint_paper()
        self._draw_thumb()


class LogoMark(_CtkPlumbing, tkinter.Canvas):
    """The full-colour muffin shared by the main bar and startup splash."""

    SIZE = 44

    def __init__(self, master: Any, *, size: int = SIZE) -> None:
        tkinter.Canvas.__init__(
            self, master, width=1, height=1, borderwidth=0, highlightthickness=0, takefocus=0,
        )
        self._size = size
        self._init_plumbing()
        self._mark = self.create_image(0, 0, anchor="nw")
        self._bg_surface = master_color(master)
        self._refresh_scaling()
        self._refresh_colors()

    def _refresh_scaling(self) -> None:
        size = round(self._apply_widget_scaling(self._size))
        tkinter.Canvas.configure(self, width=size, height=size)
        # Tk keeps only the image name, so retain the photo across repaints.
        self._photo = ImageTk.PhotoImage(muffin_image(size), master=self)
        self.itemconfigure(self._mark, image=self._photo)

    def _refresh_colors(self) -> None:
        tkinter.Canvas.configure(self, bg=self._apply_appearance_mode(self._bg_surface))


class LevelMeter(_CtkPlumbing, tkinter.Canvas):
    """Microphone peak with a continuous outline, even at zero and full scale."""

    def __init__(self, master: Any) -> None:
        tkinter.Canvas.__init__(
            self, master, width=1, height=1, borderwidth=0, highlightthickness=0, takefocus=0,
        )
        self._init_plumbing()
        self._style = meter_options()
        self._value = 0.0
        self._pixels: int | None = None
        self._image = self.create_image(0, 0, anchor="nw")
        self.bind("<Configure>", self._rebuild, add="+")
        self._refresh_scaling()

    def _refresh_scaling(self) -> None:
        self.configure(height=round(self._apply_widget_scaling(self._style["height"])))
        self._refresh_colors()

    def _refresh_colors(self) -> None:
        self.configure(bg=self._apply_appearance_mode(self._style["bg_color"]))
        self._rebuild()

    def _rebuild(self, _event: object = None) -> None:
        """Prepare both ends of the range at the actual pixel size of the track."""
        size = self.winfo_width(), self.winfo_height()
        if min(size) < 4:
            return
        color, scale = self._apply_appearance_mode, self._apply_widget_scaling
        edge = color(self._style["border_color"])
        radius = round(scale(self._style["corner_radius"]))
        self._stroke = max(1, round(scale(self._style["border_width"])))
        # CTk's separate corner glyphs can leave gaps in the thin outline.
        # Both faces share one contour, so the fill can never cover the border.
        self._empty, self._full = (
            rounded_face(size, color(self._style[key]), edge, radius=radius, stroke=self._stroke)
            for key in ("fg_color", "progress_color")
        )
        self._photo = ImageTk.PhotoImage(self._empty, master=self)
        self.itemconfigure(self._image, image=self._photo)
        self._pixels = 0
        self.set(self._value)

    def set(self, value: float) -> None:
        self._value = min(1.0, max(0.0, value))
        # The first peak can arrive before Tk has assigned a usable size.
        if self._pixels is None:
            return
        pixels = round(self._value * (self._empty.width - 2 * self._stroke))
        if pixels != self._pixels:
            face = self._empty.copy()
            if pixels:
                face.paste(self._full.crop((0, 0, self._stroke + pixels, face.height)))
            self._photo.paste(face)
            self._pixels = pixels


class FlatSlider(_CtkPlumbing, tkinter.Canvas):
    """A thin track with a round thumb and a contrasting rollover.

    Replaces CTkSlider, whose knob draws a notched shape once its corner
    radius is zero. Mirrors the CTkSlider calls Home uses: ``get``, ``set``,
    ``state``, and a ``command`` called with each new value while dragging.
    """

    _TRACK = 4
    _KNOB = (18, 18)

    def __init__(
        self,
        master: Any,
        *,
        from_: float = 0.0,
        to: float = 1.0,
        number_of_steps: int | None = None,
        command: Callable[[float], object] | None = None,
        state: str = "normal",
        width: int = 120,
    ) -> None:
        tkinter.Canvas.__init__(
            self, master, width=1, height=1, borderwidth=0, highlightthickness=0,
            takefocus=0 if state == "disabled" else 1,
        )
        self._init_plumbing()
        self._from, self._to, self._steps = float(from_), float(to), number_of_steps
        self._fs_command = command
        self._fs_enabled = state != "disabled"
        self._fs_hover = False
        self._fs_focus = False
        self._fs_width = width
        self._value = self._from
        self._surface: Color = master_color(master)
        self._track = self.create_rectangle(0, 0, 0, 0, width=0)
        self._fill = self.create_rectangle(0, 0, 0, 0, width=0)
        self._knob = self.create_image(0, 0)
        for sequence, handler in (
            ("<Configure>", lambda _event: self._draw()),
            ("<ButtonPress-1>", self._dragged),
            ("<B1-Motion>", self._dragged),
            ("<Enter>", lambda _event: self._set_flag("_fs_hover", True)),
            ("<Leave>", lambda _event: self._set_flag("_fs_hover", False)),
            ("<FocusIn>", lambda _event: self._set_flag("_fs_focus", True)),
            ("<FocusOut>", lambda _event: self._set_flag("_fs_focus", False)),
        ):
            self.bind(sequence, handler, add="+")
        self._refresh_scaling()

    def get(self) -> float:
        return self._value

    def set(self, value: float) -> None:
        self._value = self._snap(value)
        self._draw()

    def _snap(self, value: float) -> float:
        low, high = min(self._from, self._to), max(self._from, self._to)
        value = min(high, max(low, float(value)))
        if self._steps and self._to != self._from:
            span = self._to - self._from
            value = self._from + round((value - self._from) / span * self._steps) / self._steps * span
        return value

    def _bounds(self) -> tuple[float, float]:
        half = self._apply_widget_scaling(self._KNOB[0]) / 2
        return half, max(half, self.winfo_width() - half)

    def _dragged(self, event: Any) -> None:
        if not self._fs_enabled:
            return
        left, right = self._bounds()
        fraction = 0.0 if right <= left else (event.x - left) / (right - left)
        value = self._snap(self._from + fraction * (self._to - self._from))
        if value != self._value:
            self._value = value
            self._draw()
            if self._fs_command is not None:
                self._fs_command(value)

    def _set_flag(self, name: str, value: bool) -> None:
        if getattr(self, name) != value:
            setattr(self, name, value)
            self._refresh_colors()

    def _draw(self) -> None:
        height = self.winfo_height() if self.winfo_ismapped() else self.winfo_reqheight()
        left, right = self._bounds()
        span = self._to - self._from
        fraction = 0.0 if span == 0 else (self._value - self._from) / span
        x = left + fraction * (right - left)
        middle = height / 2
        track = max(2, round(self._apply_widget_scaling(self._TRACK)))
        top = middle - track / 2
        self.coords(self._track, left, top, right, top + track)
        self.coords(self._fill, left, top, x, top + track)
        self.coords(self._knob, x, middle)

    def _refresh_scaling(self) -> None:
        tkinter.Canvas.configure(
            self, width=round(self._apply_widget_scaling(self._fs_width)),
            height=round(self._apply_widget_scaling(self._KNOB[1] + 2)),
        )
        self._draw()
        self._refresh_colors()

    def _refresh_colors(self) -> None:
        def color(pair: Color) -> str:
            return str(self._apply_appearance_mode(pair))

        ink = CONTROL_EDGE if self._fs_enabled else DISABLED
        knob = ACCENT if self._fs_enabled else FIELD
        if self._fs_enabled and (self._fs_hover or self._fs_focus):
            knob = PEACH
        tkinter.Canvas.configure(self, bg=color(self._surface))
        self.itemconfigure(self._track, fill=color(FIELD_EDGE))
        self.itemconfigure(self._fill, fill=color(ink))
        # Keep the antialiased thumb across value changes. Only its position moves.
        size = round(self._apply_widget_scaling(self._KNOB[0]))
        face = rounded_face((size, size), color(knob), color(ink), radius=size // 2,
                                 stroke=max(1, round(self._apply_widget_scaling(PILL_STROKE))))
        self._thumb = ImageTk.PhotoImage(face, master=self)
        self.itemconfigure(self._knob, image=self._thumb)

    def configure(  # type: ignore[override]
        self, cnf: Mapping[str, Any] | None = None, **kwargs: Any,
    ) -> Any:
        options = {**(cnf or {}), **kwargs}
        if not options:
            return tkinter.Canvas.configure(self)
        if "state" in options:
            self._fs_enabled = options.pop("state") != "disabled"
            tkinter.Canvas.configure(self, takefocus=1 if self._fs_enabled else 0)
            self._refresh_colors()
        if "command" in options:
            self._fs_command = options.pop("command")
        if options:
            tkinter.Canvas.configure(self, options)
        return None

    config = configure  # type: ignore[assignment]

    def cget(self, key: str) -> Any:
        if key == "state":
            return "normal" if self._fs_enabled else "disabled"
        return tkinter.Canvas.cget(self, key)


def follow_width(island: Any, labels: tuple[PlainLabel, ...], *, inset: int) -> None:
    """Wrap ``labels`` at the island's inner width as the island resizes.

    The labels must stretch with their column (sticky "ew").
    """

    # Ask for one character, so the text never widens the island it wraps to. Before
    # the hidden Home page has a viewport, the two would otherwise resize each other
    # forever and startup would hang (seen at 100% display scaling).
    for label in labels:
        label.configure(width=1)

    def configured(event: Any) -> None:
        scaling = island._get_widget_scaling()
        width = max(80, round(event.width / scaling) - inset)
        for label in labels:
            # Only a real change reconfigures, so a settled layout cannot loop.
            if label.cget("wraplength") != width:
                label.configure(wraplength=width)

    island.bind("<Configure>", configured, add="+")
