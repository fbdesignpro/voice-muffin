# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Message boxes in the app's own style, called like ``tkinter.messagebox``.

Each call waits for the answer while Tk keeps running, as the native box does.
Return and Escape answer it, Tab and the arrow keys move between the buttons,
and a button's first letter presses it.
"""

from __future__ import annotations

import tkinter
from collections.abc import Callable
from functools import partial
from typing import Any, Literal

from PIL import Image, ImageDraw, ImageFont, ImageTk

from . import theme
from .buttons import PillButton, Role
from .cards import rounded_face
from .dialogs import PAD, CardDialog, button_row
from .plain_widgets import Color, PlainLabel, _CtkPlumbing
from .text_fields import TextBox

Kind = Literal["info", "warning", "error", "question"]
_BADGES: dict[Kind, tuple[str, Color, Color]] = {
    "info": ("i", theme.BUTTER, theme.INK),
    "question": ("?", theme.BUTTER, theme.INK),
    "warning": ("!", theme.PEACH, theme.INK),
    "error": ("!", theme.DANGER, theme.DANGER_TEXT),
}
_BADGE = 36
_GAP = 14
_WRAP = 400
# The least a box is wide, and the most its text is tall before it scrolls.
_MIN_WIDTH = 330
_MAX_TEXT = 360


class _Badge(_CtkPlumbing, tkinter.Label):
    """The round mark at the left that says what kind of message this is."""

    def __init__(self, master: Any, kind: Kind) -> None:
        tkinter.Label.__init__(self, master, borderwidth=0, highlightthickness=0, takefocus=0)
        self._init_plumbing()
        self._kind: Kind = kind
        self._refresh_scaling()

    def _refresh_scaling(self) -> None:
        self._refresh_colors()

    def _refresh_colors(self) -> None:
        color, scale = self._apply_appearance_mode, self._apply_widget_scaling
        text, fill, ink = _BADGES[self._kind]
        size = round(scale(_BADGE))
        face = rounded_face((size, size), color(fill), color(theme.CONTROL_EDGE), radius=size // 2,
                            stroke=max(1, round(scale(theme.PILL_STROKE))),
                            shadow=round(scale(theme.PILL_SHADOW)))
        # Drawn large and reduced, so the mark is centred to a fraction of a pixel.
        mark = Image.new("L", (size * 4, size * 4))
        try:
            font: Any = ImageFont.truetype("seguibl.ttf", round(size * 2.3))
        except OSError:
            font = ImageFont.load_default(round(size * 2.3))
        center = (size - round(scale(theme.PILL_SHADOW))) * 2
        ImageDraw.Draw(mark).text((center, center), text, fill=255, font=font, anchor="mm")
        mark = mark.resize((size, size), Image.Resampling.LANCZOS)
        face.paste(Image.new("RGBA", face.size, color(ink)), mask=mark)
        self._photo = ImageTk.PhotoImage(face, master=self)
        self.configure(image=self._photo, bg=color(theme.SURFACE))


class MessageDialog(CardDialog):
    """One message with its buttons; ``answer`` is the text of the button chosen."""

    def __init__(
        self, parent: Any, *, title: str, message: str, kind: Kind, buttons: tuple[str, ...],
        cancel: str,
    ) -> None:
        super().__init__(parent, title=title, on_close=lambda: self._choose(cancel))
        self.answer = cancel
        if parent.winfo_viewable():
            # A transient of a hidden window would stay hidden with it; a warning
            # raised while the app is in the tray must still be seen.
            self.transient(parent)
        self.card.grid_columnconfigure(0, weight=0)
        self.card.grid_columnconfigure(1, weight=1)
        self.card.grid_rowconfigure(0, weight=1)
        _Badge(self.card, kind).grid(row=0, column=0, padx=(PAD, _GAP), pady=(PAD + 2, 0), sticky="n")
        text = PlainLabel(self.card, text=message, anchor="nw", justify="left", height=_BADGE,
                          wraplength=_WRAP)
        scale = text._get_widget_scaling()
        height = round(text.winfo_reqheight() / scale)
        width = round(text.winfo_reqwidth() / scale)
        if height > _MAX_TEXT:
            text.destroy()
            box = TextBox(self.card, wrap="word")
            box.insert("1.0", message)
            box.configure(state="disabled")
            box.grid(row=0, column=1, padx=(0, PAD), pady=(PAD, 0), sticky="nsew")
            height, width = _MAX_TEXT, _WRAP + 40
        else:
            text.grid(row=0, column=1, padx=(0, PAD), pady=(PAD + 6, 0), sticky="nw")
        choices: tuple[tuple[str, Callable[[], object], Role], ...] = tuple(
            (name, partial(self._choose, name), "plain" if index else "primary")
            for index, name in enumerate(buttons)
        )
        self._buttons: tuple[PillButton, ...] = button_row(self.card, 1, choices, columnspan=2)
        self.bind("<Return>", lambda _event: self._choose(buttons[0]))
        self.bind("<Escape>", lambda _event: self._choose(cancel))
        for step, key in ((1, "<Right>"), (-1, "<Left>")):
            self.bind(key, lambda _event, step=step: self._step(step))
        self.bind("<Key>", self._letter)
        # Hidden with its owner (Win+D, shutdown), it must not keep other windows
        # from being used, such as the closing screen's Force Exit.
        self.bind("<Map>", lambda event: self._hold(event, True), add="+")
        self.bind("<Unmap>", lambda event: self._hold(event, False), add="+")
        self.open_over(
            # The last units are room for each padding's own rounding to whole pixels.
            parent, max(_MIN_WIDTH, width + _BADGE + _GAP + 2 * PAD + 6), height + 2 * PAD + 58,
        )

    def ask(self) -> str:
        before = self.grab_current()
        try:
            self.wait_visibility()
            self.lift()
            self.grab_set()
            self._buttons[0].focus_force()
            self.wait_window()
        except tkinter.TclError:
            pass  # The application went away while it was asked: nobody answered.
        if before is not None:
            try:
                before.grab_set()
            except tkinter.TclError:
                pass
        return self.answer

    def _hold(self, event: Any, shown: bool) -> None:
        if event.widget is self:
            try:
                (self.grab_set if shown else self.grab_release)()
            except tkinter.TclError:
                pass  # Not viewable yet; ask() grabs once it is.

    def _choose(self, name: str) -> None:
        self.answer = name
        self.destroy()

    def _step(self, step: int) -> None:
        focused = self.focus_get()
        names = list(self._buttons)
        index = names.index(focused) if focused in names else 0
        names[(index + step) % len(names)].focus_set()

    def _letter(self, event: Any) -> None:
        for button in self._buttons:
            if event.char and str(button.cget("text"))[0].casefold() == event.char.casefold():
                button.invoke()
                return


def _ask(
    title: str, message: str, parent: Any, kind: Kind, buttons: tuple[str, ...], cancel: str,
) -> str:
    if kind in {"warning", "error"}:
        parent.bell()
    return MessageDialog(parent, title=title, message=message, kind=kind, buttons=buttons,
                         cancel=cancel).ask()


def showinfo(title: str, message: str, *, parent: Any) -> None:
    _ask(title, message, parent, "info", ("OK",), "OK")


def showwarning(title: str, message: str, *, parent: Any) -> None:
    _ask(title, message, parent, "warning", ("OK",), "OK")


def showerror(title: str, message: str, *, parent: Any) -> None:
    _ask(title, message, parent, "error", ("OK",), "OK")


def askokcancel(title: str, message: str, *, parent: Any) -> bool:
    return _ask(title, message, parent, "question", ("OK", "Cancel"), "Cancel") == "OK"


def askyesnocancel(title: str, message: str, *, parent: Any) -> bool | None:
    """True, False, or None when neither was chosen."""

    answer = _ask(title, message, parent, "question", ("Yes", "No", "Cancel"), "Cancel")
    return None if answer == "Cancel" else answer == "Yes"


__all__ = ["askokcancel", "askyesnocancel", "showerror", "showinfo", "showwarning"]
