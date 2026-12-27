# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Modal dialogs that edit one part of a command: an action, a parameter, a version.

Each dialog draws the fields `commands.forms` lists and returns plain values;
nothing is validated or saved here. Saving the whole command does that.
"""

from __future__ import annotations

import tkinter
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Any

import customtkinter as ctk

from voice_muffin.commands.forms import ActionDraft, FormField, VariantDraft

from ..buttons import PillButton
from ..dialogs import PAD, QuestionDialog, button_row
from ..layout import LayoutOptionMenu
from ..manager.widgets import ChoiceDialog, apply_options
from ..plain_widgets import PlainLabel
from ..text_fields import TextBox, TextEntry
from ..theme import checkbox_options
from .keys import chord_from_key

ProgramSource = Callable[[], Sequence[str]]


class FormDialog(QuestionDialog):
    """Edit the values of a list of form fields; `ask()` returns them, or None."""

    def __init__(
        self,
        master: Any,
        *,
        title: str,
        fields: Sequence[FormField],
        values: Mapping[str, object],
        parameters: Mapping[str, str] = MappingProxyType({}),
        note: str = "",
    ) -> None:
        super().__init__(master, title=title)
        # Tall boxes for text and lists, one line for everything else.
        height = 70 + (40 if note else 0) + sum(
            160 if spec.kind in {"multiline", "list"} else 52 for spec in fields
        )
        self.open_over(master, 520, min(height, 720))
        self.card.grid_columnconfigure(0, weight=0)
        self.card.grid_columnconfigure(1, weight=1)
        self._values = dict(values)
        self._readers: dict[str, Callable[[], object]] = {}
        row = 0
        if note:
            PlainLabel(self.card, text=note, anchor="w", justify="left", wraplength=480).grid(
                row=row, column=0, columnspan=2, padx=PAD, pady=(PAD - 2, 4), sticky="ew"
            )
            row += 1
        first: Any = None
        for spec in fields:
            above = 4 if row else PAD
            PlainLabel(self.card, text=spec.label, anchor="w").grid(
                row=row, column=0, padx=(PAD, 8), pady=(above, 4), sticky="nw"
            )
            widget = self._widget(spec, values.get(spec.name, spec.default), parameters)
            widget.grid(row=row, column=1, padx=(0, PAD), pady=(above, 4), sticky="ew")
            first = first or widget
            row += 1
        self._first = first if first is not None else self
        self.card.grid_rowconfigure(row, weight=1)
        self._add_buttons_at(row)
        self.transient(master)

    def ask_values(self) -> dict[str, object] | None:
        return None if self.ask() is None else self._values

    def _add_buttons_at(self, row: int) -> None:
        # No Return binding: these forms have text boxes that take new lines.
        button_row(self.card, row, (("Cancel", self.destroy, "plain"), ("OK", self._accept, "primary")),
                   columnspan=2, takefocus=False)
        self.bind("<Escape>", lambda _event: self.destroy())

    def _accept(self) -> None:
        for name, read in self._readers.items():
            self._values[name] = read()
        self.result = "ok"
        self.destroy()

    def _widget(
        self, spec: FormField, value: object, parameters: Mapping[str, str]
    ) -> Any:
        if spec.kind == "multiline":
            box = TextBox(self.card, height=90, wrap="word")
            box.insert("1.0", "" if value is None else str(value))
            self._readers[spec.name] = lambda: box.get("1.0", "end-1c")
            return box
        if spec.kind == "check":
            box = ctk.CTkCheckBox(self.card, text="", **checkbox_options())
            if value:
                box.select()
            self._readers[spec.name] = lambda: bool(box.get())
            return box
        if spec.kind == "choice":
            labels = {label: key for key, label in spec.choices}
            names = dict(spec.choices)
            menu = LayoutOptionMenu(self.card, values=list(labels))
            menu.set(names.get(str(value), str(value)))
            self._readers[spec.name] = lambda: labels.get(menu.get(), menu.get())
            return menu
        if spec.kind == "parameter":
            options = [name for name, kind in parameters.items() if kind in spec.slot_types]
            current = "" if value is None else str(value)
            if current and current not in options:
                options.append(current)
            menu = LayoutOptionMenu(self.card, values=options or [""])
            menu.set(current or (options[0] if options else ""))
            self._readers[spec.name] = menu.get
            return menu
        if spec.kind == "list":
            return self._list_widget(spec, value)
        holder = ctk.CTkFrame(self.card, fg_color="transparent")
        holder.grid_columnconfigure(0, weight=1)
        variable = tkinter.StringVar(self, "" if value is None else str(value))
        entry = TextEntry(holder, textvariable=variable)
        entry.grid(row=0, column=0, sticky="ew")
        self._readers[spec.name] = variable.get
        if spec.kind == "chord":
            PillButton(
                holder, text="Record", width=80, height=28, outlined=True, takefocus=False,
                command=lambda: self._record(entry, variable),
            ).grid(row=0, column=1, padx=(6, 0))
        return holder

    def _list_widget(self, spec: FormField, value: object) -> Any:
        """One row per line; pairs (a choice's spoken words and value) as `words = value`."""

        rows = tuple(value) if isinstance(value, tuple | list) else ()
        pairs = bool(rows) and all(isinstance(row, tuple) and len(row) == 2 for row in rows)
        pairs = pairs or spec.name == "choices"
        box = TextBox(self.card, height=140, wrap="none")
        if pairs:
            originals = {str(spoken): stored for spoken, stored in rows}
            box.insert("1.0", "\n".join(f"{spoken} = {stored}" for spoken, stored in rows))

            def read_pairs() -> object:
                result: list[tuple[str, object]] = []
                for line in box.get("1.0", "end-1c").splitlines():
                    spoken, _, typed = line.partition("=")
                    spoken = spoken.strip()
                    typed = typed.strip()
                    if not spoken:
                        continue
                    original = originals.get(spoken)
                    # An untouched value keeps its stored type; an edited one is text.
                    result.append(
                        (spoken, original if original is not None and str(original) == typed
                         else typed)
                    )
                return tuple(result)

            self._readers[spec.name] = read_pairs
        else:
            box.insert("1.0", "\n".join(str(row) for row in rows))
            self._readers[spec.name] = lambda: tuple(
                line.strip() for line in box.get("1.0", "end-1c").splitlines() if line.strip()
            )
        return box

    def _record(self, entry: ctk.CTkEntry, variable: tkinter.StringVar) -> None:
        """Take the next key combination pressed in this dialog; nothing is sent."""

        apply_options(entry, placeholder_text="Press the keys…")
        previous = variable.get()
        variable.set("")
        entry.focus_set()

        def pressed(event: Any) -> str:
            chord = chord_from_key(str(event.keysym), int(event.state))
            if chord is None:
                return "break"  # a modifier alone: wait for the key it modifies
            variable.set(chord)
            entry.unbind("<KeyPress>", binding)
            return "break"

        binding = entry.bind("<KeyPress>", pressed, add="+")
        entry.bind(
            "<FocusOut>",
            lambda _event: variable.set(variable.get() or previous),
            add="+",
        )


class VariantDialog(QuestionDialog):
    """Edit one version: its program, its title text, and its own actions."""

    def __init__(
        self,
        master: Any,
        *,
        variant: VariantDraft,
        parameters: Mapping[str, str],
        programs: ProgramSource,
        action_list: Callable[[Any, Callable[[tuple[ActionDraft, ...]], None]], Any],
    ) -> None:
        super().__init__(master, title="Version of this command")
        self.open_over(master, 650, 500)
        card = self.card
        card.grid_columnconfigure(0, weight=0)
        card.grid_columnconfigure(1, weight=1)
        card.grid_rowconfigure(3, weight=1)
        self._actions = variant.actions
        self._app = tkinter.StringVar(self, variant.app)
        self._title_text = tkinter.StringVar(self, variant.window_title)
        PlainLabel(
            card,
            text="Leave both empty for the version used everywhere else (Otherwise).",
            anchor="w",
        ).grid(row=0, column=0, columnspan=2, padx=PAD, pady=(PAD - 2, 4), sticky="ew")
        PlainLabel(card, text="Program", anchor="w").grid(
            row=1, column=0, padx=(PAD, 8), pady=4, sticky="w"
        )
        program = ctk.CTkFrame(card, fg_color="transparent")
        program.grid(row=1, column=1, padx=(0, PAD), pady=4, sticky="ew")
        program.grid_columnconfigure(0, weight=1)
        self._first = TextEntry(program, textvariable=self._app)
        self._first.grid(row=0, column=0, sticky="ew")
        PillButton(
            program, text="Pick…", width=70, height=28, outlined=True, takefocus=False,
            command=lambda: _pick_program(self, programs, self._app),
        ).grid(row=0, column=1, padx=(6, 0))
        PlainLabel(card, text="Window title contains", anchor="w").grid(
            row=2, column=0, padx=(PAD, 8), pady=4, sticky="w"
        )
        TextEntry(card, textvariable=self._title_text).grid(
            row=2, column=1, padx=(0, PAD), pady=4, sticky="ew"
        )
        self._list = action_list(card, self._changed)
        self._list.grid(row=3, column=0, columnspan=2, padx=PAD, pady=4, sticky="nsew")
        self._list.render(self._actions, parameters, True)
        self._parameters = parameters
        button_row(card, 4, (("Cancel", self.destroy, "plain"), ("OK", self._accept, "primary")),
                   columnspan=2, takefocus=False)
        self.bind("<Escape>", lambda _event: self.destroy())
        self.transient(master)

    def _changed(self, actions: tuple[ActionDraft, ...]) -> None:
        self._actions = actions
        self._list.render(actions, self._parameters, True)

    def _accept(self) -> None:
        self.result = "ok"
        self.destroy()

    def ask_variant(self) -> VariantDraft | None:
        if self.ask() is None:
            return None
        # Kept as typed: a leading space in a title text is intentional.
        return VariantDraft(self._app.get().strip(), self._title_text.get(), self._actions)


def _pick_program(master: Any, programs: ProgramSource, target: tkinter.StringVar) -> None:
    known = tuple(programs())

    def options(search: str) -> tuple[tuple[str, str], ...]:
        needle = search.casefold().strip()
        return tuple((name, name) for name in known if needle in name.casefold())

    chosen = ChoiceDialog(
        master, title="Programs", prompt="Use which program name?", options=options
    ).ask()
    if chosen is not None:
        target.set(chosen)


def pick_program(master: Any, programs: ProgramSource) -> str | None:
    """Ask for one known program name: Applications entries and open windows."""

    variable = tkinter.StringVar(master, "")
    _pick_program(master, programs, variable)
    return variable.get() or None


__all__ = ["FormDialog", "VariantDialog", "pick_program"]
