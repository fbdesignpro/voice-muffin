# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The pill button used by every window, on one native label."""

from __future__ import annotations

import tkinter
from collections.abc import Callable, Mapping
from functools import lru_cache
from typing import Any, Literal

import customtkinter as ctk
from PIL import Image, ImageTk

from .cards import Icon, draw_icon, rounded_face
from .plain_widgets import Color, PlainLabel
from .theme import (
    ACCENT,
    ACCENT_HOVER,
    ACCENT_TEXT,
    BORDER,
    CONTROL_EDGE,
    DANGER,
    DANGER_HOVER,
    DANGER_TEXT,
    DIM,
    DISABLED,
    INK,
    PILL_SHADOW,
    PILL_STROKE,
    SURFACE,
    WARNING,
    WARNING_HOVER,
)

Role = Literal["plain", "primary", "danger", "warning"]
# Half the height of the tallest one-line button.
MAX_RADIUS = 17
# Buttons in one bar share their size and colours, so most faces are repeats.
_pill_face = lru_cache(maxsize=256)(rounded_face)
# Tk centres the native caption over the face. Reserve two ems in that
# caption so the icon and text are centred as a unit at any DPI.
_ICON_SPACE = "\u2003\u2003"


class PillButton(PlainLabel):
    """A native label with a pill behind its text: gold with dark ink on rollover.

    A filled pill deepens its own colour instead.

    ``selected`` keeps the rollover colours (a navigation tab), ``outlined``
    draws the pill while idle, ``subdued`` dims idle text, and ``role`` fills
    the pill: gold for the main action, red to stop, and orange for attention.
    An outlined pill can have a custom idle fill and a leading icon.
    ``width`` is a minimum. ``takefocus=False`` keeps a button out of the Tab
    order where a form's fields are the stops.
    """

    _BUTTON_OPTIONS = frozenset({"state", "selected", "command", "role", "outlined"})

    def __init__(
        self,
        master: Any,
        *,
        text: str,
        command: Callable[[], object] | None = None,
        font: ctk.CTkFont | None = None,
        width: int = 0,
        height: int = 30,
        inset: int = 12,
        outlined: bool = False,
        subdued: bool = False,
        role: Role = "plain",
        state: str = "normal",
        takefocus: bool = True,
        bg_color: Color | None = None,
        fill_color: Color = SURFACE,
        icon: Icon | None = None,
    ) -> None:
        # Read by the overridden refresh methods during PlainLabel's construction.
        self._command = command
        self._enabled = state != "disabled"
        self._selected = False
        self._hover = False
        self._focused = False
        self._outlined = outlined
        self._fill_color = fill_color
        self._icon = icon
        self._subdued = subdued
        self._role: Role = role
        self._tab_stop = takefocus
        self._width = width
        self._painted: tuple[object, ...] | None = None
        caption = _ICON_SPACE + text if icon else text
        super().__init__(master, text=caption, height=height, font=font, text_color=INK,
                         inset=inset, bg_color=bg_color)
        self._sync_state()
        for sequence, handler in (
            ("<Enter>", lambda _event: self._set_flag("_hover", True)),
            ("<Leave>", lambda _event: self._set_flag("_hover", False)),
            ("<FocusIn>", lambda _event: self._set_flag("_focused", True)),
            ("<FocusOut>", lambda _event: self._set_flag("_focused", False)),
            ("<ButtonRelease-1>", self._released),
            ("<space>", self._pressed),
            ("<Return>", self._pressed),
            ("<Configure>", lambda _event: self._refresh_colors()),
            # Until it is mapped the face has the text's size, not the cell's.
            ("<Map>", lambda _event: self._refresh_colors()),
        ):
            self.bind(sequence, handler, add="+")

    def invoke(self) -> None:
        if self._enabled and self._command is not None:
            self._command()

    def _pressed(self, _event: object) -> str:
        self.invoke()
        # A dialog binds Return to its main action, which must not also run.
        return "break"

    def _released(self, event: Any) -> None:
        # Like a native button, releasing outside the widget cancels the click.
        if 0 <= event.x < self.winfo_width() and 0 <= event.y < self.winfo_height():
            self.invoke()

    def _set_flag(self, name: str, value: bool) -> None:
        if getattr(self, name) != value:
            setattr(self, name, value)
            self._refresh_colors()

    def _sync_state(self) -> None:
        # Disabled buttons leave the Tab order and drop the hand cursor.
        tkinter.Label.configure(
            self, takefocus=1 if self._enabled and self._tab_stop else 0,
            cursor="hand2" if self._enabled else "",
        )

    def _refresh_scaling(self) -> None:
        tkinter.Label.configure(self, font=self._apply_font_scaling(self._font))
        self._fit_height()

    def _fit_height(self) -> None:
        # The photo can be stretched by the grid. Measure only the native text
        # so a DPI change or new caption never incorporates the previous image.
        font = tkinter.Label.cget(self, "font")
        width = int(self.tk.call("font", "measure", font, tkinter.Label.cget(self, "text")))
        self._text_width = width
        height = int(self.tk.call("font", "metrics", font, "-linespace"))
        scale = self._apply_widget_scaling
        # Outlines stay crisp: whole pixels, never thinner than one.
        edge = max(1, round(scale(BORDER))) if self._outlined else 0
        self._natural = (
            max(round(scale(self._width)), width + 2 * (round(scale(self._inset)) + edge)),
            max(round(scale(self._height)), height + 2 * edge),
        )
        self._refresh_colors()

    def _colors(self) -> tuple[Color, Color, Color]:
        """The pill's fill, text and outline for its present state."""

        hot = self._hover or self._focused
        if not self._enabled:
            return SURFACE, DISABLED, DISABLED
        if self._role == "primary":
            return ACCENT_HOVER if hot else ACCENT, ACCENT_TEXT, ACCENT_TEXT
        # Never gold under the pointer: that is the colour of the safe choice.
        if self._role == "danger":
            return DANGER_HOVER if hot else DANGER, DANGER_TEXT, CONTROL_EDGE
        if self._role == "warning":
            return WARNING_HOVER if hot else WARNING, DANGER_TEXT, CONTROL_EDGE
        if self._selected or hot:
            return ACCENT, ACCENT_TEXT, ACCENT_TEXT
        return self._fill_color, DIM if self._subdued else INK, CONTROL_EDGE

    def _refresh_colors(self) -> None:
        color = self._apply_appearance_mode
        fill, text, edge = (color(pair) for pair in self._colors())
        size = (self.winfo_width(), self.winfo_height()) if self.winfo_ismapped() else self._natural
        if min(size) < 4:
            return
        scale = self._apply_widget_scaling
        filled = self._role != "plain" or self._selected
        shown = filled or self._outlined or (self._enabled and (self._hover or self._focused))
        shadow = round(scale(PILL_SHADOW)) if self._enabled else 0
        # A pill that is already filled needs another sign that it has the focus.
        ring = 1.0 if self._focused and filled else 0.0
        stroke = max(1, round(scale(PILL_STROKE + ring)))
        background = color(self._bg_color)
        key = (size, self._natural, self._text_width, fill, text, edge, background, shown, shadow, stroke)
        if key == self._painted:
            return
        if shown:
            # A button stretched over several rows is a rounded box, not a blob.
            radius = min(size[1] // 2, round(scale(MAX_RADIUS)))
            face = _pill_face(size, fill, edge, radius=radius, stroke=stroke,
                              shadow=shadow, centered=True)
            if self._icon is not None:
                font = tkinter.Label.cget(self, "font")
                space = int(self.tk.call("font", "measure", font, _ICON_SPACE))
                pixels = min(round(scale(16)), space - round(scale(5)))
                x = (size[0] - self._text_width) // 2
                if x >= round(scale(8)) and pixels > 0:
                    face = face.copy()  # Other buttons share the cached blank face.
                    face.alpha_composite(draw_icon(self._icon, pixels, text), (x, (size[1] - pixels) // 2))
        else:
            face = Image.new("RGBA", (1, 1))
        photo = ImageTk.PhotoImage(face, master=self)
        tkinter.Label.configure(
            self, image=photo, compound="center", width=self._natural[0],
            height=self._natural[1], fg=text, bg=background,
        )
        # Tk keeps only the image name, so retain the photo across repaints.
        self._photo = photo
        self._painted = key

    def configure(  # type: ignore[override]
        self, cnf: Mapping[str, Any] | None = None, **kwargs: Any,
    ) -> Any:
        options = {**(cnf or {}), **kwargs}
        if not options:
            return super().configure()
        own = {name: options.pop(name) for name in self._BUTTON_OPTIONS & options.keys()}
        self._command = own.get("command", self._command)
        self._selected = bool(own.get("selected", self._selected))
        self._role = own.get("role", self._role)
        self._outlined = bool(own.get("outlined", self._outlined))
        if "state" in own:
            self._enabled = own["state"] != "disabled"
            self._sync_state()
        if self._icon and "text" in options:
            options["text"] = _ICON_SPACE + options["text"]
        if options:
            super().configure(options)
        if "outlined" in own:
            self._fit_height()
        elif own.keys() - {"command"}:
            self._refresh_colors()
        return None

    config = configure  # type: ignore[assignment]

    def cget(self, key: str) -> Any:
        if key == "text" and self._icon:
            return str(super().cget(key)).removeprefix(_ICON_SPACE)
        if key == "state":
            return "normal" if self._enabled else "disabled"
        if key in self._BUTTON_OPTIONS:
            return getattr(self, f"_{key}")
        return super().cget(key)


__all__ = ["PillButton", "Role"]
