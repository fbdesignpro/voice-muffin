# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The problem list's window: one card per problem, with its ways out."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import customtkinter as ctk

from ..buttons import PillButton
from ..dialogs import PAD, CardDialog
from ..layout import IslandScrollableFrame
from ..plain_widgets import PlainLabel
from ..text_fields import TextBox
from ..theme import (
    CARD_INSET,
    DANGER,
    DIM,
    FIELD_RADIUS,
    LIST_EDGE,
    SURFACE,
    TABLE_BAND,
    WARNING,
    scrollbar_options,
)
from .problem_model import Problem, ProblemHandler

PROBLEM_COLORS = {"error": DANGER, "attention": WARNING}
_MUTED_COLOR = DIM
_WRAP = 540


class ProblemsDialog(CardDialog):
    """Follows the presenter while open, so a fixed problem leaves the list."""

    def __init__(
        self, master: Any, *, on_action: ProblemHandler, on_closed: Callable[[], None]
    ) -> None:
        super().__init__(master, title="Problems", on_close=self.close)
        self.open_over(master, 640, 450)
        self._on_action = on_action
        self._on_closed = on_closed
        self._shown: object = None
        self._expanded: set[str] = set()
        self._problems: tuple[Problem, ...] = ()
        card = self.card
        card.grid_rowconfigure(0, weight=1)
        self._list = IslandScrollableFrame(
            card, pad=PAD - CARD_INSET, scrollbar=scrollbar_options(SURFACE), fg_color=SURFACE,
        )
        self._list.grid(row=0, column=0, columnspan=2, padx=CARD_INSET, pady=(CARD_INSET, 0),
                        sticky="nsew")
        self._list.grid_columnconfigure(0, weight=1)
        self._status = PlainLabel(
            card, text="", anchor="w", justify="left", wraplength=480, text_color=_MUTED_COLOR
        )
        self._status.grid(row=1, column=0, padx=PAD, pady=(6, PAD), sticky="ew")
        PillButton(card, text="Close", width=92, height=32, outlined=True, command=self.close,
                   takefocus=False).grid(row=1, column=1, padx=PAD, pady=(6, PAD))
        self.transient(master)

    def close(self) -> None:
        # The owner decides where focus goes, so it is asked while this one still has it.
        self._on_closed()
        self.destroy()

    def render(self, problems: tuple[Problem, ...], status: str) -> None:
        self._problems = problems
        if self._status.cget("text") != status:
            self._status.configure(text=status)
        shown = (problems, frozenset(self._expanded))
        if shown == self._shown:
            return
        self._shown = shown
        for child in self._list.winfo_children():
            child.destroy()
        if not problems:
            ctk.CTkLabel(self._list, text="Nothing needs your attention.").grid(
                row=0, column=0, pady=20
            )
        for row, problem in enumerate(problems):
            self._card(problem).grid(row=row, column=0, pady=(0, 8), sticky="ew")

    def _card(self, problem: Problem) -> ctk.CTkFrame:
        card = ctk.CTkFrame(self._list, corner_radius=FIELD_RADIUS, border_width=1,
                            border_color=LIST_EDGE, fg_color=TABLE_BAND)
        card.grid_columnconfigure(0, weight=1)
        PlainLabel(
            card, text=f"⚠ {problem.title}", anchor="w", justify="left", wraplength=_WRAP,
            font=ctk.CTkFont(weight="bold"), text_color=PROBLEM_COLORS[problem.severity],
        ).grid(row=0, column=0, padx=12, pady=(8, 0), sticky="ew")
        PlainLabel(
            card, text=problem.effect, anchor="w", justify="left", wraplength=_WRAP
        ).grid(row=1, column=0, padx=12, sticky="ew")
        buttons = ctk.CTkFrame(card, fg_color="transparent")
        buttons.grid(row=2, column=0, padx=10, pady=(4, 10), sticky="w")
        choices: list[tuple[str, Callable[[], object]]] = [
            (action.label, partial(self._on_action, problem, action)) for action in problem.actions
        ]
        if problem.detail:
            choices.append(("Details", partial(self._toggle, problem.id)))
        for column, (text, command) in enumerate(choices):
            PillButton(buttons, text=text, height=28, outlined=True, takefocus=False,
                       command=command).grid(row=0, column=column, padx=3)
        if problem.detail and problem.id in self._expanded:
            # Exact and selectable: it may have to be read out or searched for.
            detail = TextBox(card, height=70, wrap="word")
            detail.insert("1.0", f"{problem.detail}\n{problem.path}".strip())
            detail.configure(state="disabled")
            detail.grid(row=3, column=0, padx=12, pady=(0, 10), sticky="ew")
        return card

    def _toggle(self, problem_id: str) -> None:
        self._expanded ^= {problem_id}
        self.render(self._problems, self._status.cget("text"))


__all__ = ["PROBLEM_COLORS", "ProblemsDialog"]
