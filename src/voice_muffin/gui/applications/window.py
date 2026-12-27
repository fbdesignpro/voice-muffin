# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The Applications window: its two tab editors over the shared manager chrome.

It renders presenter state and turns widget events into intents. It validates
nothing, reads no file, and calls no store.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import customtkinter as ctk

from ..buttons import PillButton
from ..manager.base_window import ManagerWindowBase, draft_button_options
from ..manager.fields import FieldForm
from ..manager.model import EditorView
from ..manager.widgets import ColumnChoiceDialog, apply_options
from .presenter import ApplicationsPresenter
from .tabs import TAB_DESCRIPTIONS, TAB_LABELS, TYPING_OPTIONS, typing_label


class _Editor(ctk.CTkFrame):
    """One tab's fields with the entry's own Save and Discard buttons."""

    def __init__(self, master: Any, presenter: ApplicationsPresenter, name: str) -> None:
        super().__init__(master, fg_color="transparent")
        self._presenter = presenter
        self._name = name
        self.grid_columnconfigure(0, weight=1)
        form = FieldForm(self, presenter.edit)
        form.grid(row=0, column=0, sticky="ew")
        self._form = form
        if name == "settings":
            data = presenter.data
            default = "smart" if data is None else data.default_typing
            form.add_text("label", "Name")
            # Any of them matches, so their order means nothing: no Up and Down.
            form.add_list(
                "programs", "Program names", "A program name, as in code or chrome",
                height=4, edit_button=True, reorder=False,
                edit_title="Edit program name", edit_prompt="Program name, as in code or chrome:",
            )
            form.add_list(
                "title_contains", "Window title contains",
                "Text in the window title, as  - Google Docs",
                height=3, edit_button=True, reorder=False,
                edit_title="Edit window title text", edit_prompt="Text in the window title:",
            )
            form.add_radio(
                "typing", "Dictation typing",
                tuple((value, typing_label(value, default)) for value, _ in TYPING_OPTIONS),
            )
            form.add_check(
                "cell_entry", "Grid cells",
                caption="Type into a selected grid cell as a fresh entry",
            )
            form.add_multiline("note", "Note")
        else:
            # The destination as one tight block, broadest first; the name to
            # type sits last, beside the buttons that save it.
            form.add_readonly("app_name", "Program", tight=True)
            form.add_readonly("title", "Saved window title", tight=True)
            form.add_readonly("executable", "Program file", tight=True)
            form.add_text("phrase", "Spoken name (after “switch to”)", gap=14)
        # Draft actions belong to the entry, not the window's status footer.
        buttons = ctk.CTkFrame(self, fg_color="transparent")
        buttons.grid(row=1, column=0, pady=(12, 0), sticky="e")
        self._save = PillButton(buttons, text="", width=170, command=presenter.save,
                                outlined=True, takefocus=False)
        self._save.grid(row=0, column=0, padx=(0, 6))
        self._discard = PillButton(
            buttons, text="Discard changes", width=128, command=presenter.cancel,
            outlined=True, takefocus=False,
        )
        self._discard.grid(row=0, column=1)

    def show(self, view: EditorView, enabled: bool) -> None:
        draft = view.draft
        assert draft is not None
        self._form.show(view, enabled)
        apply_options(
            self._save,
            text=self._presenter.tab.save_label(draft),
            **draft_button_options("save", self._presenter.can_save),
        )
        editing = (draft.dirty or draft.ref is None) and not self._presenter.current.saving
        apply_options(self._discard, **draft_button_options("discard", editing))


class ApplicationsWindow(ManagerWindowBase):
    """The Applications manager: one resizable, modal window owned by the main window."""

    window_title = "Applications"
    search_placeholder = "Search names, programs, titles, and notes"
    tab_labels = TAB_LABELS
    tab_descriptions = TAB_DESCRIPTIONS
    category_buttons = False
    presenter: ApplicationsPresenter

    def __init__(self, master: Any, presenter: ApplicationsPresenter, **options: Any) -> None:
        super().__init__(master, presenter, **options)

    def _make_editor(self, name: str) -> _Editor:
        return _Editor(self._editor_host, self.presenter, name)

    def _render_extra(self) -> None:
        if self.presenter.state.choosing_window:
            self._ask_window()

    def _ask_window(self) -> None:
        self._asking = True
        try:
            # Wide and tall, so long program paths and titles read in full.
            chosen = ColumnChoiceDialog(
                self, title="Open windows",
                prompt=(
                    "Which window should the new override bring up? Its program is what"
                    " “switch to” opens; its title picks the window when several are open."
                ),
                columns=(("Application", 180), ("Program file", 520), ("Window title", 380)),
                options=self.presenter.window_choices,
                size=(1140, 840),
            ).ask()
        finally:
            self._asking = False
        if chosen is None:
            self.presenter.cancel_window_choice()
        else:
            self.presenter.pick_window(chosen)

    def _folder_path(self) -> Path | None:
        data = self.presenter.data
        if data is None:
            return None
        return data.snapshot.file(
            "settings" if self.presenter.state.active == "settings" else "switch_names"
        ).path.parent


__all__ = ["ApplicationsWindow"]
