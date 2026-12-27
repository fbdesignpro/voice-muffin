# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The windows' own caption strip: the app name, then minimize, maximize and close.

On Windows ``platform.windows.custom_frame`` gives the native caption's rows to
this strip and lets Windows treat everything but the buttons as the caption,
so dragging, snapping and the system menu stay native. The canvas therefore
only sees the pointer over its buttons.
"""

from __future__ import annotations

import sys
import tkinter
from collections.abc import Callable
from typing import Any, Literal, TypeAlias

import customtkinter as ctk

from .plain_widgets import _CtkPlumbing
from .theme import (
    ACCENT,
    ACCENT_TEXT,
    BORDER,
    CAPTION,
    CAPTION_EDGE,
    CAPTION_TEXT,
    CONTROL_EDGE,
    DANGER,
    DANGER_TEXT,
    INK,
    ISLAND_PAD,
    OUTER_PAD,
    SURFACE,
    Color,
)

CaptionButton: TypeAlias = Literal["minimize", "maximize", "close"]
CAPTION_BUTTONS: tuple[CaptionButton, ...] = ("minimize", "maximize", "close")
# The close button's tip: a bold heading, then its explanation.
CloseTip: TypeAlias = tuple[str, str]


class TitleBar(_CtkPlumbing, tkinter.Canvas):
    """A dark brown strip over a hairline; one native window.

    Minimize and maximize light up gold, close red, like the EXIT box.
    """

    # Logical pixels. About as tall as the native caption it replaces, so the
    # window keeps its size and HOME keeps its room.
    HEIGHT = 30
    BUTTON_WIDTH = 46
    GLYPH = 10

    def __init__(
        self, master: Any, *, title: str, on_close: Callable[[], None],
        on_layout: Callable[[int], None] | None = None,
        buttons: tuple[CaptionButton, ...] = CAPTION_BUTTONS,
        close_tooltip: Callable[[], CloseTip | None] | None = None,
    ) -> None:
        tkinter.Canvas.__init__(
            self, master, width=1, height=1, borderwidth=0, highlightthickness=0, takefocus=0,
        )
        self._init_plumbing()
        self._toplevel = self.winfo_toplevel()
        self._on_close = on_close
        self._on_layout = on_layout
        self._close_tooltip = close_tooltip
        # The bordered tip, and its heading and explanation lines inside it.
        self._tooltip: tkinter.Frame | None = None
        self._tooltip_lines: tuple[tkinter.Label, ...] = ()
        self._tip_heading_font = ctk.CTkFont(size=12, weight="bold")
        self._tip_font = ctk.CTkFont(size=12)
        # Left to right; a window Tk cannot minimize (an owned one) leaves that out.
        self._buttons = tuple(name for name in CAPTION_BUTTONS if name in buttons)
        self._font = ctk.CTkFont(size=12, weight="bold")
        self._title = self.create_text(0, 0, text=title, anchor="w")
        self._hairline = self.create_rectangle(0, 0, 0, 0, width=0)
        self._faces = {name: self.create_rectangle(0, 0, 0, 0, width=0) for name in CAPTION_BUTTONS}
        self._hover: CaptionButton | None = None
        self._pressed: CaptionButton | None = None
        self._zoomed = False
        self.buttons_width = 0
        self.bind("<Configure>", self._layout, add="+")
        self.bind("<Enter>", self._moved, add="+")
        self.bind("<Motion>", self._moved, add="+")
        self.bind("<Leave>", lambda _event: self._set_hover(None), add="+")
        self.bind("<Unmap>", lambda _event: self._set_hover(None), add="+")
        # CTk focuses every clicked widget; a caption button must leave the
        # keyboard focus where it was, as a native one does.
        self.bind("<Button-1>", self._pressed_at, add="+")
        self.bind("<ButtonRelease-1>", self._released, add="+")
        self._toplevel.bind("<Configure>", self._toplevel_configured, add="+")
        self._refresh_scaling()

    def set_title(self, title: str) -> None:
        self.itemconfigure(self._title, text=title)

    @property
    def hover(self) -> CaptionButton | None:
        return self._hover

    @property
    def zoomed(self) -> bool:
        return self._zoomed

    def button_at(self, x: float, y: float) -> CaptionButton | None:
        height = self.winfo_height()
        if not 0 <= y < height:
            return None
        width = self._scaled(self.BUTTON_WIDTH)
        right = self.winfo_width()
        for index, name in enumerate(reversed(self._buttons)):
            if right - (index + 1) * width <= x < right - index * width:
                return name
        return None

    def set_buttons(self, buttons: tuple[CaptionButton, ...]) -> None:
        """Update both the painted controls and the native caption hit area."""
        self._pressed = None
        self._set_hover(None)
        self._buttons = tuple(name for name in CAPTION_BUTTONS if name in buttons)
        for name, face in self._faces.items():
            self.itemconfigure(face, state="normal" if name in self._buttons else "hidden")
        self._refresh_scaling()

    def invoke(self, name: CaptionButton) -> None:
        if name not in self._buttons:
            return
        # The pointer will not be over the button when the window comes back.
        self._set_hover(None)
        if name == "minimize":
            self._toplevel.iconify()
        elif name == "maximize":
            self._toplevel.state("normal" if self._toplevel.state() == "zoomed" else "zoomed")
        else:
            self._on_close()

    def _scaled(self, value: float) -> int:
        return round(self._apply_widget_scaling(value))

    def _moved(self, event: Any) -> None:
        self._set_hover(self.button_at(event.x, event.y))

    def _pressed_at(self, event: Any) -> str:
        self._dismiss_tooltip()
        self._pressed = self.button_at(event.x, event.y)
        return "break"

    def _released(self, event: Any) -> None:
        pressed, self._pressed = self._pressed, None
        # Like a native button: it acts on release, and only if still under the pointer.
        if pressed is not None and pressed == self.button_at(event.x, event.y):
            self.invoke(pressed)
        else:
            self._set_hover(self.button_at(event.x, event.y))

    def _set_hover(self, name: CaptionButton | None) -> None:
        if name != self._hover:
            self._dismiss_tooltip()
            self._hover = name
            self._restyle()
        if (
            name == "close" and self._pressed is None and self._close_tooltip is not None
            and self._tooltip is None
        ):
            self._show_tooltip()

    def _dismiss_tooltip(self) -> None:
        if self._tooltip is not None:
            self._tooltip.destroy()
            self._tooltip = None
            self._tooltip_lines = ()

    def _show_tooltip(self) -> None:
        """Show the current close action below X, without taking keyboard focus."""
        if self._hover != "close" or self._pressed is not None or not self.winfo_viewable():
            return
        tip = self._close_tooltip() if self._close_tooltip is not None else None
        if not tip:
            return
        # Place the tip inside the existing window instead of mapping another
        # native toplevel, which can interfere with caption hover and activation.
        self._tooltip = tkinter.Frame(self._toplevel, relief="flat", borderwidth=0, takefocus=0)
        self._tooltip_lines = tuple(
            tkinter.Label(
                self._tooltip, text=text, justify="left", anchor="w",
                relief="flat", borderwidth=0, takefocus=0,
            )
            for text in tip if text
        )
        for line in self._tooltip_lines:
            line.pack(fill="x")
        self._style_tooltip()

    def _style_tooltip(self) -> None:
        """Keep the overlay on top and aligned with the caption at its current DPI."""
        tip = self._tooltip
        if tip is None:
            return
        pad = self._scaled(8)
        edge = max(1, self._scaled(BORDER))
        surface = self._apply_appearance_mode(SURFACE)
        tip.configure(
            padx=pad, pady=pad, highlightthickness=edge, bg=surface,
            highlightbackground=self._apply_appearance_mode(CONTROL_EDGE),
            highlightcolor=self._apply_appearance_mode(CONTROL_EDGE),
        )
        wrap = max(1, min(self._scaled(320), self._toplevel.winfo_width() - 2 * (pad + edge)))
        for index, line in enumerate(self._tooltip_lines):
            heading = index == 0 and len(self._tooltip_lines) > 1
            line.configure(
                font=self._apply_font_scaling(self._tip_heading_font if heading else self._tip_font),
                wraplength=wrap, bg=surface, fg=self._apply_appearance_mode(INK), padx=0, pady=0,
            )
            if heading:
                line.pack_configure(pady=(0, self._scaled(4)))
        # place() overlays the existing grid without causing a window resize.
        tip.place(relx=1.0, y=self.winfo_y() + self._scaled(self.HEIGHT + 4), anchor="ne")
        tip.lift()

    def _release(self) -> None:
        self._dismiss_tooltip()

    def _toplevel_configured(self, event: Any) -> None:
        if event.widget is not self._toplevel:
            return
        # A Configure event does not imply the pointer has left the X; keep
        # the overlay visible while the button is still hovered.
        zoomed = self._toplevel.state() == "zoomed"
        if zoomed != self._zoomed:
            self._zoomed = zoomed
            self._draw_glyphs()

    def _layout(self, _event: object = None) -> None:
        width, height = self.winfo_width(), self._scaled(self.HEIGHT)
        border = max(1, self._scaled(BORDER))
        button = self._scaled(self.BUTTON_WIDTH)
        self.coords(self._hairline, 0, height - border, width, height)
        self.coords(self._title, self._scaled(OUTER_PAD + BORDER + ISLAND_PAD), (height - border) / 2)
        for index, name in enumerate(reversed(self._buttons)):
            self.coords(self._faces[name], width - (index + 1) * button, 0,
                        width - index * button, height - border)
        self._draw_glyphs()
        self._style_tooltip()

    def _draw_glyphs(self) -> None:
        self.delete("glyph")
        height = self._scaled(self.HEIGHT) - max(1, self._scaled(BORDER))
        button = self._scaled(self.BUTTON_WIDTH)
        half = self._scaled(self.GLYPH) // 2
        stroke = max(1, self._scaled(BORDER))
        cy = height // 2
        for index, name in enumerate(reversed(self._buttons)):
            cx = self.winfo_width() - index * button - button // 2
            tags = ("glyph", f"glyph_{name}")
            if name == "minimize":
                self.create_line(cx - half, cy, cx + half, cy, width=stroke, tags=tags)
            elif name == "close":
                # Tk draws wide diagonal lines one pixel thin; filled bands keep
                # the X as heavy as the other glyphs.
                for sign in (1, -1):
                    top, bottom = cy - sign * half, cy + sign * half
                    self.create_polygon(
                        cx - half, top, cx - half + stroke, top, cx + half, bottom - sign * stroke,
                        cx + half, bottom, cx + half - stroke, bottom, cx - half, top + sign * stroke,
                        width=0, tags=tags,
                    )
            elif self._zoomed:
                # Restore: a square behind a square, the front one masking the overlap.
                shift = max(2, self._scaled(2))
                self.create_rectangle(cx - half + shift, cy - half, cx + half, cy + half - shift,
                                      width=stroke, tags=tags)
                self.create_rectangle(cx - half, cy - half + shift, cx + half - shift, cy + half,
                                      width=stroke, tags=(*tags, "glyph_mask"))
            else:
                self.create_rectangle(cx - half, cy - half, cx + half, cy + half,
                                      width=stroke, tags=tags)
        self._restyle()

    def _style(self, name: CaptionButton) -> tuple[Color, Color]:
        """Return face and glyph colours for ``name``."""
        if name != self._hover:
            return CAPTION, CAPTION_TEXT
        # Closing is destructive: its rollover is red, as on the EXIT box.
        return (DANGER, DANGER_TEXT) if name == "close" else (ACCENT, ACCENT_TEXT)

    def _restyle(self) -> None:
        for name in self._buttons:
            face, glyph = (self._apply_appearance_mode(color) for color in self._style(name))
            self.itemconfigure(self._faces[name], fill=face)
            for item in self.find_withtag(f"glyph_{name}"):
                kind = self.type(item)
                if kind in {"line", "polygon"}:
                    self.itemconfigure(item, fill=glyph)
                else:
                    mask = "glyph_mask" in self.gettags(item)
                    self.itemconfigure(item, outline=glyph, fill=face if mask else "")

    def _refresh_scaling(self) -> None:
        tkinter.Canvas.configure(self, height=self._scaled(self.HEIGHT))
        self.itemconfigure(self._title, font=self._apply_font_scaling(self._font))
        self.buttons_width = len(self._buttons) * self._scaled(self.BUTTON_WIDTH)
        if self._on_layout is not None:
            self._on_layout(self.buttons_width)
        self._layout()
        self._refresh_colors()

    def _refresh_colors(self) -> None:
        tkinter.Canvas.configure(self, bg=self._apply_appearance_mode(CAPTION))
        self.itemconfigure(self._title, fill=self._apply_appearance_mode(CAPTION_TEXT))
        self.itemconfigure(self._hairline, fill=self._apply_appearance_mode(CAPTION_EDGE))
        self._restyle()
        self._style_tooltip()


_FRAME_CHANGE_POLL_MS = 10


class WindowCaption:
    """A toplevel's own caption: its TitleBar plus, on Windows, the custom frame.

    Call ``install`` once the window is built and again whenever it maps: Tk
    recreates the decorated window for a few wm commands. Call ``check`` now and
    then, outside any window procedure. On any failure the window gets its
    native caption back and ``report`` receives the error with a context.
    """

    def __init__(
        self, window: Any, *, title: str, on_close: Callable[[], None],
        report: Callable[[BaseException, str], None],
        buttons: tuple[CaptionButton, ...] = CAPTION_BUTTONS,
        close_tooltip: Callable[[], CloseTip | None] | None = None,
    ) -> None:
        self._window = window
        self._report = report
        self.frame: Any = None
        self.failed = False
        self.title_bar = TitleBar(
            window, title=title, on_close=on_close, on_layout=self._buttons_resized,
            buttons=buttons, close_tooltip=close_tooltip,
        )

    def install(self) -> None:
        if self.failed:
            return
        try:
            if self.frame is None:
                from voice_muffin.platform.windows.custom_frame import CustomFrame

                self.frame = CustomFrame()
            self.frame.buttons_width = self.title_bar.buttons_width
            self.frame.attach(self._window.winfo_id(), self.title_bar.winfo_id())
        except Exception as exc:  # noqa: BLE001 -- optional native integration.
            self._fall_back(exc, "custom_frame fallback=native_caption")

    def check(self) -> None:
        """Fall back if a window procedure has recorded an error since the last check."""
        frame = self.frame
        if frame is not None and frame.error is not None:
            exc, frame.error = frame.error, None
            self._fall_back(exc, "custom_frame_callback fallback=native_caption")

    def after_frame_change(self, callback: Callable[[], None]) -> None:
        """Run ``callback`` once Windows has given the caption's rows to the client area.

        The change is a posted message, which an idle callback can overtake. A size
        applied too early leaves the window one native caption too tall.
        """
        # On the root: a timer of a window that closes meanwhile would fail in Tcl.
        root = self._window._root()

        def wait() -> None:
            if self.failed or not self._window.winfo_exists():
                return
            if self.frame is not None and self.frame.applied:
                callback()
            else:
                root.after(_FRAME_CHANGE_POLL_MS, wait)

        root.after_idle(wait)

    def _buttons_resized(self, width: int) -> None:
        if self.frame is not None:
            self.frame.buttons_width = width

    def _fall_back(self, exc: BaseException, context: str) -> None:
        self.failed = True
        if self.frame is not None:
            try:
                self.frame.disable()
            except Exception as disable_error:  # noqa: BLE001 -- report both failures.
                self._report(disable_error, "custom_frame_disable")
        # The strip may be packed (the splash) or gridded (every other window).
        if self.title_bar.winfo_manager() == "pack":
            self.title_bar.pack_forget()
        else:
            self.title_bar.grid_forget()
        self._report(exc, context)


def window_caption(
    window: Any, *, title: str, on_close: Callable[[], None],
    report: Callable[[BaseException, str], None],
    buttons: tuple[CaptionButton, ...] = CAPTION_BUTTONS,
    close_tooltip: Callable[[], CloseTip | None] | None = None,
) -> WindowCaption | None:
    """The window's own caption on Windows; elsewhere None, keeping native decorations."""

    if sys.platform != "win32":
        return None
    return WindowCaption(
        window, title=title, on_close=on_close, report=report, buttons=buttons,
        close_tooltip=close_tooltip,
    )
