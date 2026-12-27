# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The Vocabulary Manager window: its four tab editors over the shared manager chrome.

It renders presenter state and turns widget events into intents. It validates
nothing, reads no file, and calls no store.
"""

from __future__ import annotations

import tkinter
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import customtkinter as ctk

from voice_muffin.lexicon.model import VOCABULARY_MAX_PRONUNCIATIONS, Pronunciation

from ..buttons import PillButton
from ..fonts import heading_font
from ..layout import LayoutOptionMenu
from ..text_fields import TextEntry
from ..theme import FIELD_RADIUS, TABLE_BAND, radio_options
from .base_window import MUTED_COLOR, ManagerWindowBase, draft_button_options
from .fields import FieldForm, set_menu
from .model import CorrectionHistory, Draft, EditorView
from .presenter import ManagerPresenter
from .tabs import (
    BOOST_STEPS,
    CAPITALIZATION_OPTIONS,
    JOIN_OPTIONS,
    PUNCTUATION_JOIN_OPTIONS,
    TAB_DESCRIPTIONS,
    TAB_LABELS,
    TabName,
    boost_label,
    shown_pronunciations,
)
from .widgets import ChoiceDialog, Table, TextDialog, apply_options

_SOURCE_NAMES = {
    "auto": "Automatic", "sounds_like": "Sounds like", "recorded": "Recorded",
    "manual_phones": "Manual phones",
}


class _FieldForm(FieldForm):
    """The shared fields plus the two only vocabulary catalogs have."""

    def __init__(self, master: Any, presenter: ManagerPresenter) -> None:
        super().__init__(master, presenter.edit)

    def add_output(self, name: str, text: str) -> None:
        """Text, or one of the two outputs that cannot be seen or typed in a text box."""

        self._label(name, text)
        holder = ctk.CTkFrame(self, fg_color="transparent")
        holder.grid_columnconfigure(1, weight=1)
        exact = {"space": " ", "line": "\n"}
        kinds = {value: kind for kind, value in exact.items()}
        mode, typed = tkinter.StringVar(self, "text"), tkinter.StringVar(self)
        shown = -1

        def choose() -> None:
            # What was typed stays in its box, so returning to Text brings it back.
            self._edit(name, exact.get(mode.get(), typed.get()))
            if mode.get() == "text":
                entry.focus_set()

        radios = [
            ctk.CTkRadioButton(holder, text=label, variable=mode, value=kind, command=choose,
                               **radio_options())
            for kind, label in (
                ("text", "Text"), ("space", "Space"), ("line", "New line (presses Enter)")
            )
        ]
        for row, radio in enumerate(radios):
            radio.grid(
                row=row, column=0, columnspan=1 if row == 0 else 2, pady=3, sticky="w"
            )
        entry = TextEntry(holder, textvariable=typed)
        entry.grid(row=0, column=1, sticky="ew")
        typed.trace_add("write", lambda *_args: self._edit(name, typed.get()))

        def render(value: Any, enabled: bool) -> None:
            nonlocal shown
            kind = kinds.get(value, "text")
            # In Text the box decides: a space typed there must not jump to Space.
            follows = (
                typed.get() == value if mode.get() == "text" else exact[mode.get()] == value
            )
            if shown != self._serial or not follows:
                typed.set(value if kind == "text" else "")
                mode.set(kind)
                shown = self._serial
            for radio in radios:
                apply_options(radio, state="normal" if enabled else "disabled")
            apply_options(
                entry, state="normal" if enabled and mode.get() == "text" else "disabled"
            )

        self._place(holder)
        self._renderers[name] = render

    def add_boost(self, name: str, text: str) -> None:
        """Five steps, plus whatever other valid value was authored by hand."""

        self._label(name, text)
        values = {boost_label(value): value for value in BOOST_STEPS}
        menu = LayoutOptionMenu(
            self, values=list(values), command=lambda label: self._edit(name, values[label])
        )

        def render(value: Any, enabled: bool) -> None:
            shown = boost_label(value)
            values[shown] = value
            apply_options(
                menu,
                values=[boost_label(v) for v in sorted({*BOOST_STEPS, value})],
                state="normal" if enabled else "disabled",
            )
            set_menu(menu, shown)

        self._place(menu, stretch=False)
        self._renderers[name] = render


class _PronunciationTable(ctk.CTkFrame):
    """The vocabulary entry's pronunciations and their editing bar."""

    def __init__(self, master: Any, presenter: ManagerPresenter) -> None:
        super().__init__(master, fg_color="transparent")
        self._presenter = presenter
        self.grid_columnconfigure(0, weight=1)
        self._heading = ctk.CTkLabel(self, text="Pronunciations", anchor="w")
        self._heading.grid(row=0, column=0, sticky="w")
        self._table = Table(
            self,
            (("Source", 100), ("Sounds like", 150), ("Phones", 220), ("Status", 120)),
            height=5, on_edit=self._edit_row,
        )
        self._rows: tuple[Pronunciation, ...] = ()
        self._enabled = False
        self._table.grid(row=1, column=0, sticky="ew")
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.grid(row=2, column=0, pady=(4, 0), sticky="ew")
        bar.grid_columnconfigure(2, weight=1)
        self._entry = TextEntry(
            bar, placeholder_text="Sounds like"
        )
        self._entry.grid(row=0, column=0, columnspan=3, pady=(0, 4), sticky="ew")
        self._buttons: list[PillButton] = []
        for column, (text, command) in enumerate(
            (
                ("Add sounds like", self._add),
                ("Remove", self._remove),
            )
        ):
            button = PillButton(bar, text=text, width=90, height=28, command=command, outlined=True,
                                takefocus=False)
            button.grid(row=1, column=column, padx=(0, 6), sticky="w")
            self._buttons.append(button)

    def render(self, draft: Draft, enabled: bool) -> None:
        rows = shown_pronunciations(draft.fields)
        self._rows = rows
        self._enabled = enabled
        apply_options(
            self._heading,
            text=(f"Pronunciations: {len(rows)} (maximum {VOCABULARY_MAX_PRONUNCIATIONS})"
                  " · Double-click or F2 to edit"),
        )
        self._table.render(tuple(_pronunciation_row(value) for value in rows))
        for button in self._buttons:
            apply_options(button, state="normal" if enabled else "disabled")
        apply_options(self._entry, state="normal" if enabled else "disabled")

    def _text(self) -> str:
        return self._entry.get().strip()

    def _add(self) -> None:
        if self._text():
            self._presenter.add_pronunciation("sounds_like", self._text())
            self._entry.delete(0, "end")

    def _edit_row(self, index: int) -> None:
        if not self._enabled or not 0 <= index < len(self._rows):
            return
        row = self._rows[index]
        if row.source == "auto":
            # Automatic pronunciations are derived from the written form, not editable.
            self._presenter.edit_pronunciation(index, row.spelling)
            return
        manual = row.source == "manual_phones"
        initial = " ".join(row.phones) if manual else row.spelling
        draft = self._presenter.current.draft
        answer = TextDialog(
            self.winfo_toplevel(), title="Edit pronunciation",
            prompt="Space-separated phones:" if manual else "Sounds like:",
            initial=initial,
        ).ask()
        # A refresh may have replaced the draft or the row during the dialog.
        current = self._presenter.current.draft
        if (
            current is not None and draft is not None and current.serial == draft.serial
            and index < len(self._rows) and self._rows[index] == row
            and answer is not None and (text := answer.strip()) and text != initial
        ):
            self._presenter.edit_pronunciation(index, text)

    def _remove(self) -> None:
        index = self._table.selected()
        if index is not None:
            self._presenter.remove_pronunciation(index)


def _pronunciation_row(value: Pronunciation) -> tuple[str, ...]:
    status = (
        "authored"
        if value.source == "manual_phones"
        else "ready"
        if value.phones
        else "not generated yet"
    )
    return (
        _SOURCE_NAMES[value.source], value.spelling, " ".join(value.phones) or "-", status
    )


class _CorrectionHistoryGrid(ctk.CTkFrame):
    """Dialog outcomes on one row, distinct from automatic applications."""

    def __init__(self, master: Any) -> None:
        super().__init__(master, fg_color="transparent")
        self.grid_columnconfigure(0, weight=1)
        outcomes = ctk.CTkFrame(self, corner_radius=FIELD_RADIUS, fg_color=TABLE_BAND)
        outcomes.grid(row=0, column=0, sticky="ew")
        outcomes.grid_columnconfigure(0, weight=1)
        self._heading = ctk.CTkLabel(
            outcomes, text="", anchor="w", justify="left", font=heading_font(18),
            wraplength=540,
        )
        self._heading.grid(row=0, column=0, padx=8, pady=(4, 2), sticky="ew")
        self._counts = ctk.CTkFrame(outcomes, fg_color="transparent")
        self._counts.grid(row=1, column=0, padx=8, pady=(2, 6), sticky="ew")
        self._counts.grid_columnconfigure((0, 2, 3, 4, 5), weight=1)
        ctk.CTkLabel(self._counts, text="→", font=heading_font(16), height=24).grid(
            row=0, column=1, padx=4
        )
        self._count_values: list[ctk.CTkLabel] = []
        self._count_font = heading_font(16)
        automatic = ctk.CTkFrame(self, corner_radius=FIELD_RADIUS, fg_color=TABLE_BAND)
        automatic.grid(row=1, column=0, pady=(6, 0), sticky="ew")
        ctk.CTkLabel(automatic, text="Applied automatically", font=heading_font(14)).grid(
            row=0, column=0, padx=(8, 6), pady=4
        )
        self._automatic_value = ctk.CTkLabel(automatic, text="", font=self._count_font)
        self._automatic_value.grid(row=0, column=1, padx=(0, 8), pady=4)

    def render(self, title: str, history: CorrectionHistory) -> None:
        apply_options(self._heading, text=f"Correction dialog outcomes: {title}")
        if not self._count_values:
            # Build these once; only their values change on live learning updates.
            for index, (caption, _) in enumerate(history.dialog_counts):
                cell = ctk.CTkFrame(self._counts, fg_color="transparent")
                # Leave column one for the arrow from offered to the dialog outcomes.
                cell.grid(row=0, column=index + (index > 0), padx=3)
                ctk.CTkLabel(cell, text=caption, text_color=MUTED_COLOR, height=24).grid(
                    row=0, column=0, padx=(0, 4)
                )
                value = ctk.CTkLabel(cell, text="", font=self._count_font, height=24)
                value.grid(row=0, column=1)
                self._count_values.append(value)
        for label, (_, count) in zip(self._count_values, history.dialog_counts, strict=True):
            apply_options(label, text=str(count))
        apply_options(self._automatic_value, text=str(history.applied_automatically))


class _TabEditor(ctk.CTkFrame):
    """The fields and extra parts of one tab, built once and reused."""

    def __init__(self, master: Any, presenter: ManagerPresenter, name: TabName) -> None:
        super().__init__(master, fg_color="transparent")
        self._presenter = presenter
        self._name = name
        self.grid_columnconfigure(0, weight=1)
        form = _FieldForm(self, presenter)
        form.grid(row=1 if name == "corrections" else 0, column=0, sticky="ew")
        self._form = form
        self._pronunciations: _PronunciationTable | None = None
        self._save: PillButton | None = None
        self._discard: PillButton | None = None
        self._context: Table | None = None
        self._history: _CorrectionHistoryGrid | None = None
        self._context_help: ctk.CTkLabel | None = None
        if name == "vocabulary":
            form.add_category()
            form.add_text("written", "Written form")
            form.add_choice("capitalization", "Capitalization", CAPITALIZATION_OPTIONS)
            form.add_choice("join_left", "Left spacing", JOIN_OPTIONS)
            form.add_choice("join_right", "Right spacing", JOIN_OPTIONS)
            form.add_boost("boost", "Boost")
            form.add_check("auto_replace", "Automatically replace")
            self._pronunciations = _PronunciationTable(self, presenter)
            self._pronunciations.grid(row=1, column=0, pady=(10, 0), sticky="ew")
        elif name == "replacements":
            form.add_category()
            form.add_text("written", "Written form")
            form.add_list("forms", "Spoken forms", "A spoken form, as recognized")
            form.add_choice("capitalization", "Capitalization", CAPITALIZATION_OPTIONS)
            form.add_choice("join_left", "Left spacing", JOIN_OPTIONS)
            form.add_choice("join_right", "Right spacing", JOIN_OPTIONS)
        elif name == "punctuation":
            form.add_category()
            form.add_list("spoken", "Spoken forms", "A spoken form, as recognized")
            form.add_output("output", "Output")
            form.add_choice("join_left", "Left spacing", PUNCTUATION_JOIN_OPTIONS)
            form.add_choice("join_right", "Right spacing", PUNCTUATION_JOIN_OPTIONS)
        else:
            self._history = _CorrectionHistoryGrid(self)
            self._history.grid(row=0, column=0, pady=(0, 6), sticky="ew")
            form.add_boost("boost", "Boost")
            form.add_check("disabled", "Disabled", caption="Stop suggesting it; keep its history")
            ctk.CTkLabel(self, text="Context words", anchor="w").grid(
                row=2, column=0, pady=(10, 0), sticky="w"
            )
            self._context = Table(
                self,
                (
                    ("Word", 110), ("Bucket", 75), ("Selected", 70), ("Rejected", 70),
                    ("Strength", 80), ("Can affect scoring?", 160),
                ),
                # Keep the save row in view at the standard window size with the taller header.
                height=7, sortable=True,
            )
            self._context.grid(row=3, column=0, sticky="ew")
            self._context_help = ctk.CTkLabel(
                self, text="", anchor="w", justify="left", wraplength=500,
                text_color=MUTED_COLOR,
            )
            self._context_help.grid(row=4, column=0, pady=(5, 0), sticky="ew")
        if presenter.tabs[name].save_noun:
            # Draft actions belong to the entry, not the window's status footer.
            buttons = ctk.CTkFrame(self, fg_color="transparent")
            buttons.grid(row=5 if name == "corrections" else 3, column=0,
                         pady=(12, 0), sticky="e")
            self._save = PillButton(buttons, text="", width=150, command=presenter.save,
                                    outlined=True, takefocus=False)
            self._save.grid(row=0, column=0, padx=(0, 6))
            self._discard = PillButton(
                buttons, text="Discard changes", width=128, command=presenter.cancel,
                outlined=True, takefocus=False,
            )
            self._discard.grid(row=0, column=1)

    def show(self, view: EditorView, enabled: bool) -> None:
        assert view.draft is not None
        self._form.show(view, enabled)
        if self._pronunciations is not None:
            self._pronunciations.render(view.draft, enabled)
        if self._history is not None:
            assert view.history is not None
            assert self._context is not None and self._context_help is not None
            self._history.render(view.title, view.history)
            self._context.render(view.history.context)
            apply_options(self._context_help, text=view.history.context_help)
        if self._save is not None:
            apply_options(
                self._save,
                text=self._presenter.tabs[self._name].save_label(view.draft),
                **draft_button_options("save", self._presenter.can_save),
            )
        if self._discard is not None:
            editing = (view.draft.dirty or view.draft.ref is None) and not (
                self._presenter.current.saving
            )
            apply_options(self._discard, **draft_button_options("discard", editing))


class ManagerWindow(ManagerWindowBase):
    """The Vocabulary Manager: one resizable, modal window owned by the main window."""

    window_title = "Vocabulary Manager"
    search_placeholder = "Search words, forms, aliases, and ids"
    tab_labels = TAB_LABELS
    tab_descriptions = TAB_DESCRIPTIONS
    presenter: ManagerPresenter

    def __init__(
        self,
        master: Any,
        presenter: ManagerPresenter,
        **options: Any,
    ) -> None:
        super().__init__(master, presenter, **options)

    def _make_editor(self, name: str) -> _TabEditor:
        return _TabEditor(self._editor_host, self.presenter, cast(TabName, name))

    def _build_footer_buttons(self, bar: ctk.CTkFrame) -> None:
        self._retry_disable = self._button(
            bar, "Retry disable", self.presenter.retry_disable, 0, 1
        )
        self._apply = self._build_apply_button(bar, 4)

    def _footer_buttons(self) -> tuple[tuple[PillButton, bool], ...]:
        presenter = self.presenter
        state = presenter.state
        return (
            (self._retry, state.can_retry),
            (self._retry_disable, bool(presenter.tab_states["replacements"].retry_disable)
             and state.active == "replacements"),
            (self._reload, state.needs_reload),
            (self._folder, state.needs_reload or state.can_retry),
            (self._apply, state.active == "punctuation"
             or state.apply in {"unapplied", "error", "applying"}),
        )

    def _footer_warnings(self) -> list[str]:
        return [self.presenter.state.warning, *self._apply_warnings()]

    def _after_footer(self) -> None:
        self._enable(self._apply, self._apply_enabled())

    def _render_extra(self) -> None:
        if self.presenter.state.choosing_word:
            self._ask_word(self.presenter.state.choosing_word)

    def _ask_word(self, key: str) -> None:
        self._asking = True
        try:
            chosen = ChoiceDialog(
                self, title="Add as sounds like",
                prompt="Add the heard spelling as a pronunciation of:",
                options=self.presenter.word_choices,
            ).ask()
        finally:
            self._asking = False
        if chosen is None:
            self.presenter.cancel_word_choice()
        else:
            self.presenter.add_sounds_like(key, chosen)

    def _folder_path(self) -> Path | None:
        data = self.presenter.data
        if data is None:
            return None
        paths: Mapping[str, str] = {
            "vocabulary": data.vocabulary_path,
            "replacements": data.replacements_path,
            "punctuation": str(data.punctuation.path),
            "corrections": data.corrections_status.path,
        }
        return Path(paths[self.presenter.state.active]).parent


__all__ = ["ManagerWindow"]
