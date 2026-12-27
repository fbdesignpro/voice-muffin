# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The first-run welcome, also available from Home."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import customtkinter as ctk

from .dialogs import PAD, CardDialog, button_row
from .flat_widgets import LogoMark
from .plain_widgets import PlainLabel
from .theme import DIM, display_font


class WelcomeDialog(CardDialog):
    """A modeless introduction so recognition and the main controls stay available."""

    def __init__(
        self, owner: Any, *, reference_sheet: Callable[[], None], manual: Callable[[], None],
        discord: Callable[[], None],
    ) -> None:
        # Reuse the window so a quick dismissal leaves CTk's pending callbacks valid.
        super().__init__(owner, title="Welcome", on_close=self.withdraw)
        self.transient(owner)
        self.resizable(False, False)
        LogoMark(self.card, size=88).grid(row=0, column=0, pady=(PAD, 4))
        PlainLabel(self.card, text="Welcome to Voice Muffin!", font=display_font(24),
                   height=36).grid(row=1, column=0)
        intro = PlainLabel(
            self.card, font=ctk.CTkFont(size=14), wraplength=414,
            text="We hope you find it as useful as we do!\n"
                 "We dictate commands and text for about 40 hours\n"
                 "a month, saving roughly 300,000 keystrokes.",
        )
        intro.grid(row=2, column=0, padx=PAD, pady=(8, 0))
        PlainLabel(self.card, text="Questions or feedback? Come say hi on Discord!",
                   text_color=DIM).grid(row=3, column=0, pady=(8, 4))
        button_row(self.card, 4, (
            ("Reference sheet", reference_sheet, "plain"),
            ("Manual", manual, "plain"),
            ("Join Discord", discord, "plain"),
            ("Got it", self.withdraw, "primary"),
        ))
        self.bind("<Escape>", lambda _event: self.withdraw())
        self.bind("<Return>", lambda _event: self.withdraw())
        # The wrapped paragraph can take another line with fallback fonts.
        height = round(intro.winfo_reqheight() / intro._get_widget_scaling())
        self.open_over(owner, 478, 254 + height)
