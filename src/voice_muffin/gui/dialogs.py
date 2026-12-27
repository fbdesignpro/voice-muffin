# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The shared shape of a dialog: the app's caption, dotted paper, and one card."""

from __future__ import annotations

import sys
import tkinter
from collections.abc import Callable
from typing import Any

import customtkinter as ctk

from . import theme
from .buttons import PillButton, Role
from .cards import Card
from .flat_widgets import DottedPaper
from .placed_window import PlacedToplevel
from .plain_widgets import PlainLabel
from .text_fields import TextBox
from .title_bar import TitleBar, window_caption

# From a card's outline to the text and fields inside it.
PAD = 16


class CardDialog(PlacedToplevel):
    """A dialog whose content is gridded into ``card``.

    ``on_close`` answers the caption's X; by default the window just closes.
    """

    # CTk recolours a native caption by hiding and showing the window again;
    # this one has its own caption.
    _deactivate_windows_window_header_manipulation = True
    _place_after: str | None = None

    def __init__(self, owner: Any, *, title: str, on_close: Callable[[], None] | None = None) -> None:
        super().__init__(owner)
        close = self.destroy if on_close is None else on_close
        self._report_owner = owner
        self.title(title)
        self.protocol("WM_DELETE_WINDOW", close)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self.caption = window_caption(
            self, title=title, on_close=close, report=self._report_caption, buttons=("close",),
        )
        if self.caption is not None:
            self.caption.title_bar.grid(row=0, column=0, sticky="ew")
            self.caption.install()
            self.bind("<Map>", self._caption_mapped, add="+")
        # Under the card's row only: caption clicks must reach Windows.
        paper = DottedPaper(self)
        paper.grid(row=1, column=0, sticky="nsew")
        paper.send_to_back()
        self.card = Card(self)
        self.card.grid(row=1, column=0, padx=theme.OUTER_PAD, pady=theme.OUTER_PAD, sticky="nsew")
        self.card.grid_columnconfigure(0, weight=1)

    def open_over(self, owner: Any, width: int, height: int) -> None:
        """Open in the middle of ``owner``; the size is the card's, so it is what content needs."""

        super().open_over(owner, *self._around_card(width, height))
        if self.caption is not None and self._place_after is None:
            # Windows applies the caption's frame change as the window appears, with the
            # default corner position. Ask again once it has, or the dialog stays there.
            self._place_after = self.after_idle(self._place_again)

    def _place_again(self) -> None:
        self._place_after = None
        self.geometry(self._start)

    def destroy(self) -> None:
        if self._place_after is not None:
            self.after_cancel(self._place_after)
            self._place_after = None
        super().destroy()

    def resize_card(self, width: int, height: int) -> None:
        self.geometry("{}x{}".format(*self._around_card(width, height)))

    def _around_card(self, width: int, height: int) -> tuple[int, int]:
        chrome = TitleBar.HEIGHT if self.caption is not None else 0
        return width + 2 * theme.OUTER_PAD, height + 2 * theme.OUTER_PAD + chrome

    def _caption_mapped(self, event: Any) -> None:
        # Tk recreates the decorated window for a few wm commands; follow it.
        if event.widget is self and self.caption is not None:
            self.caption.install()

    def _report_caption(self, exc: BaseException, context: str) -> None:
        # Whichever window opened this one knows where GUI errors are recorded.
        report = getattr(self._report_owner.winfo_toplevel(), "_report_caption", None)
        if callable(report):
            report(exc, context)
        elif sys.stderr is not None:
            print(f"{context}: {type(exc).__name__}: {exc}", file=sys.stderr)


class QuestionDialog(CardDialog):
    """A modal question over its owner; `result` is None when cancelled."""

    result: str | None = None
    _first: Any = None

    def ask(self) -> str | None:
        # Grabbing before the window is viewable raises on some window managers.
        try:
            self.wait_visibility()
        except tkinter.TclError:
            # Closed before it was ever shown, as when its owner closes: no answer.
            return self.result
        self.grab_set()
        self._first.focus_set()
        self.wait_window()
        return self.result

    def _add_buttons(self, row: int, accept: str, command: Callable[[], None]) -> None:
        # The fields are the Tab stops: Return and Escape already answer the question.
        button_row(self.card, row, (("Cancel", self.destroy, "plain"), (accept, command, "primary")),
                   takefocus=False)
        self.bind("<Escape>", lambda _event: self.destroy())
        self.bind("<Return>", lambda _event: command())


def button_row(
    master: Any, row: int, buttons: tuple[tuple[str, Callable[[], object], Role], ...],
    *, column: int = 0, columnspan: int = 1, takefocus: bool = True,
) -> tuple[PillButton, ...]:
    """Pills at the bottom right of a card, in Windows' order with the main action marked."""

    bar = ctk.CTkFrame(master, fg_color="transparent")
    bar.grid(row=row, column=column, columnspan=columnspan, padx=(PAD, PAD - 2), pady=(8, PAD - 2),
             sticky="se")
    made = []
    for index, (text, command, role) in enumerate(buttons):
        button = PillButton(bar, text=text, command=command, role=role, outlined=True, width=92,
                            height=32, takefocus=takefocus)
        button.grid(row=0, column=index, padx=(8 if index else 0, 0))
        made.append(button)
    return tuple(made)


def dialog_heading(master: Any, text: str, *, size: int = 17, wraplength: int = 0) -> PlainLabel:
    """A dialog's own headline, in the display face of the main window."""

    return PlainLabel(master, text=text, font=theme.display_font(size), text_color=theme.INK,
                      anchor="w", justify="left", height=28, wraplength=wraplength)


class TextWindow(CardDialog):
    """Read-only text to look at, select and copy."""

    def __init__(
        self, owner: Any, *, title: str, text: str, size: tuple[int, int],
        fill: Callable[[Any, str], None] | None = None,
    ) -> None:
        super().__init__(owner, title=title)
        self.transient(owner)
        self.card.grid_rowconfigure(0, weight=1)
        self.box = TextBox(self.card, wrap="word")
        self.box.grid(row=0, column=0, padx=PAD, pady=(PAD, 0), sticky="nsew")
        if fill is None:
            self.box.insert("1.0", text)
            self.box.configure(state="disabled")
        else:
            fill(self.box, text)

        def copy() -> None:
            self.clipboard_clear()
            self.clipboard_append(text)

        button_row(self.card, 1, (("Copy", copy, "plain"),))
        self.bind("<Escape>", lambda _event: self.destroy())
        self.open_over(owner, *size)


__all__ = [
    "PAD",
    "CardDialog",
    "QuestionDialog",
    "TextWindow",
    "button_row",
    "dialog_heading",
]
