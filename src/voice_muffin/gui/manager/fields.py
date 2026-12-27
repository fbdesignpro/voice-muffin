# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""A manager editor's labeled fields; each widget knows how to show its draft value.

The form turns widget events into `edit(name, value)` calls and renders a
draft back into its widgets. A render never counts as an edit.
"""

from __future__ import annotations

import tkinter
from collections.abc import Callable
from typing import Any

import customtkinter as ctk

from ..layout import LayoutOptionMenu
from ..text_fields import TextBox, TextEntry
from ..theme import checkbox_options, radio_options
from .model import EditorView
from .problems_view import PROBLEM_COLORS
from .widgets import TextListEditor, apply_options

Options = tuple[tuple[str, str], ...]
ERROR_COLOR = PROBLEM_COLORS["error"]


def set_menu(menu: ctk.CTkOptionMenu, label: str) -> None:
    if menu.get() != label:
        menu.set(label)


class FieldForm(ctk.CTkFrame):
    """Labeled fields of one tab; each widget knows how to show its draft value."""

    def __init__(self, master: Any, edit: Callable[[str, object], None]) -> None:
        super().__init__(master, fg_color="transparent")
        self._on_edit = edit
        self.grid_columnconfigure(1, weight=1)
        self._labels: dict[str, ctk.CTkLabel] = {}
        self._renderers: dict[str, Callable[[Any, bool], None]] = {}
        self._row = 0
        # Set while values are written into widgets, so a render is not an edit.
        self._rendering = False
        # The draft being shown: another one starts from its own stored values.
        self._serial = 0

    def _label(
        self, name: str, text: str, *, anchor: str = "w", pady: Any = 4, height: int = 28
    ) -> None:
        label = ctk.CTkLabel(self, text=text, anchor="w", height=height)
        label.grid(row=self._row, column=0, padx=(0, 10), pady=pady, sticky=f"n{anchor}")
        self._labels[name] = label

    def _place(self, widget: Any, *, stretch: bool = True, pady: Any = 4) -> None:
        widget.grid(row=self._row, column=1, pady=pady, sticky="ew" if stretch else "w")
        self._row += 1

    def _edit(self, name: str, value: object) -> None:
        if not self._rendering:
            self._on_edit(name, value)

    def add_text(self, name: str, text: str, *, gap: int = 4) -> ctk.CTkEntry:
        """A one-line entry; `gap` is the space above it, to set it apart from a block."""

        self._label(name, text, pady=(gap, 4))
        variable = tkinter.StringVar(self)
        entry = TextEntry(self, textvariable=variable)
        variable.trace_add("write", lambda *_args: self._edit(name, variable.get()))

        def render(value: Any, enabled: bool) -> None:
            if variable.get() != value:
                variable.set(value)
            apply_options(entry, state="normal" if enabled else "disabled")

        self._place(entry, pady=(gap, 4))
        self._renderers[name] = render
        return entry

    def add_choice(self, name: str, text: str, options: Options) -> None:
        self._label(name, text)
        labels = {label: value for value, label in options}
        names = dict(options)
        menu = LayoutOptionMenu(
            self, values=list(labels), command=lambda label: self._edit(name, labels[label])
        )

        def render(value: Any, enabled: bool) -> None:
            set_menu(menu, names.get(value, str(value)))
            apply_options(menu, state="normal" if enabled else "disabled")

        self._place(menu, stretch=False)
        self._renderers[name] = render

    def add_check(self, name: str, text: str, *, caption: str = "") -> None:
        self._label(name, text)
        box = ctk.CTkCheckBox(self, text=caption, **checkbox_options())
        box.configure(command=lambda: self._edit(name, bool(box.get())))

        def render(value: Any, enabled: bool) -> None:
            if bool(box.get()) != bool(value):
                (box.select if value else box.deselect)()
            apply_options(box, state="normal" if enabled else "disabled")

        self._place(box, stretch=False)
        self._renderers[name] = render

    def add_radio(self, name: str, text: str, options: Options) -> None:
        """One choice among a few, each visible at once."""

        self._label(name, text)
        holder = ctk.CTkFrame(self, fg_color="transparent")
        variable = tkinter.StringVar(self)
        radios = []
        for column, (value, label) in enumerate(options):
            radio = ctk.CTkRadioButton(
                holder, text=label, variable=variable, value=value,
                command=lambda: self._edit(name, variable.get()), **radio_options(),
            )
            radio.grid(row=0, column=column, padx=(0, 14), pady=3, sticky="w")
            radios.append(radio)

        def render(value: Any, enabled: bool) -> None:
            if variable.get() != value:
                variable.set(value)
            for radio in radios:
                apply_options(radio, state="normal" if enabled else "disabled")

        self._place(holder, stretch=False)
        self._renderers[name] = render

    def add_multiline(self, name: str, text: str, *, height: int = 110) -> None:
        """Free text over several lines, kept exactly as typed."""

        self._label(name, text)
        box = TextBox(self, height=height, wrap="word")
        inner = box._textbox  # The Tk Text inside: it reports every change, typed or pasted.

        def changed(_event: object) -> None:
            if inner.edit_modified():
                inner.edit_modified(False)
                # A render's own insert repeats the draft's value, which edits nothing.
                self._edit(name, box.get("1.0", "end-1c"))

        inner.bind("<<Modified>>", changed, add="+")

        def render(value: Any, enabled: bool) -> None:
            wanted = "normal" if enabled else "disabled"
            if box.get("1.0", "end-1c") == value:
                apply_options(box, state=wanted)
                return
            # A disabled text box refuses inserts, even the program's own.
            box.configure(state="normal")
            box.delete("1.0", "end")
            box.insert("1.0", value)
            inner.edit_modified(False)
            box.configure(state=wanted)
            box.__dict__.setdefault("_manager_options", {})["state"] = wanted

        self._place(box)
        self._renderers[name] = render

    def add_readonly(self, name: str, text: str, *, tight: bool = False) -> None:
        """A value shown, never edited here; `tight` rows stack as one block of lines."""

        pady, height = (0, 22) if tight else (4, 28)
        self._label(name, text, pady=pady, height=height)
        value_label = ctk.CTkLabel(
            self, text="", anchor="w", justify="left", wraplength=520, height=height
        )

        def render(value: Any, enabled: bool) -> None:
            apply_options(value_label, text=str(value))

        self._place(value_label, pady=pady)
        self._renderers[name] = render

    def add_list(self, name: str, text: str, noun: str, **options: Any) -> None:
        """A list of texts; `options` go to `TextListEditor` (height, edit button, ...)."""

        self._label(name, text)
        editor = TextListEditor(
            self, noun=noun, on_change=lambda value: self._edit(name, value), **options
        )
        self._place(editor)
        self._renderers[name] = editor.render

    def add_category(self) -> None:
        self._label("category", "Category")
        ids: dict[str, str] = {}
        menu = LayoutOptionMenu(
            self, values=[""], command=lambda label: self._edit("category", ids[label])
        )
        self._place(menu, stretch=False)
        self._category = (menu, ids)

    def render_category(self, view: EditorView, enabled: bool) -> None:
        if view.draft is None or not hasattr(self, "_category"):
            return
        menu, ids = self._category
        ids.clear()
        ids.update({value.label: value.id for value in view.categories})
        value = view.draft.fields["category"]
        state = "normal" if enabled else "disabled"
        apply_options(menu, values=list(ids), state=state)
        set_menu(
            menu, next((label for label, v in ids.items() if v == value), f"unknown: {value}")
        )

    def show(self, view: EditorView, enabled: bool) -> None:
        draft = view.draft
        assert draft is not None
        self._rendering = True
        self._serial = draft.serial
        try:
            for name, render in self._renderers.items():
                render(draft.fields[name], enabled)
            self.render_category(view, enabled)
            normal = ctk.ThemeManager.theme["CTkLabel"]["text_color"]
            for name, label in self._labels.items():
                apply_options(
                    label, text_color=ERROR_COLOR if name in draft.error_fields else normal
                )
        finally:
            self._rendering = False


__all__ = ["FieldForm", "Options", "set_menu"]
