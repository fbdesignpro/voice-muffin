# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""A manager window's chrome: modality, placement, tab strip, list, editor and footer.

A concrete manager window supplies its tab labels, its editors, and any footer
buttons of its own. The window renders presenter state and turns widget events
into intents; it validates nothing, reads no file, and calls no store.
"""

from __future__ import annotations

import re
import sys
import tkinter
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import Any, Literal

import customtkinter as ctk

from .. import messagebox
from ..buttons import PillButton
from ..cards import Card
from ..flat_widgets import DottedPaper
from ..fonts import heading_font
from ..layout import IslandScrollableFrame, LayoutOptionMenu
from ..monitor import WorkArea, fitted_geometry, kept_geometry, work_area, work_area_at
from ..placed_window import PlacedToplevel
from ..plain_widgets import PlainLabel
from ..text_fields import TextEntry
from ..theme import (
    CARD_INSET,
    CARD_SHADOW,
    DIM,
    GUTTER,
    INK,
    ISLAND_PAD,
    OUTER_PAD,
    SURFACE,
    TAB_GAP,
    display_font,
    install_ctk_theme,
    scrollbar_options,
)
from ..title_bar import TitleBar, WindowCaption, window_caption
from .core import DraftManagerPresenter
from .fields import set_menu
from .model import ALL_FILTER, EditorView
from .problem_model import LoadFailure, Problem, ProblemAction
from .problems_view import PROBLEM_COLORS, ProblemsDialog
from .widgets import CategoryTree, ChoiceDialog, TextDialog, apply_options

# The size the window opens at and the smallest it can be: every editor fits with its
# messages, so Save is never out of view. A monitor with less room than that limits
# both to what it has, and only there does the editor scroll.
STANDARD_SIZE = (1080, 880)


def draft_button_options(role: Literal["save", "discard"], enabled: bool) -> dict[str, Any]:
    """Role and state of an editor's own Save or Discard button.

    Save moves an edit forward (gold) and Discard throws it away (red), so
    they look it; an idle one is a plain outline, so a red button never sits
    there doing nothing.
    """

    if not enabled:
        return {"role": "plain", "state": "disabled"}
    return {"role": "primary" if role == "save" else "danger", "state": "normal"}


# How much of the window's corner must be on a screen for it to be reachable.
_VISIBLE_MARGIN = 60
_GEOMETRY_RE = re.compile(r"([0-9]+x[0-9]+)(?:([+-]-?[0-9]+)([+-]-?[0-9]+))?")
ERROR_COLOR = PROBLEM_COLORS["error"]
WARNING_COLOR = PROBLEM_COLORS["attention"]
MUTED_COLOR = DIM
# How long the manager waits before asking again for a runtime still loading.
_WAITING_RETRY_MS = 1000


class LoadFailurePanel(DottedPaper):
    """Covers the whole window while there is nothing to manage."""

    def __init__(self, master: Any, *, on_open: Callable[[str], None],
                 on_retry: Callable[[], None]) -> None:
        super().__init__(master)
        self._on_open = on_open
        self._failure: LoadFailure | None = None
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)
        card = Card(self)
        card.grid(row=0, column=0)
        self._title = PlainLabel(card, text="", font=display_font(18))
        self._title.grid(row=1, column=0, padx=40, pady=(26, 0))
        self._effect = PlainLabel(card, text="", wraplength=640)
        self._effect.grid(row=2, column=0, padx=40, pady=4)
        self._detail = PlainLabel(card, text="", wraplength=640, text_color=MUTED_COLOR)
        self._detail.grid(row=3, column=0, padx=40, pady=4)
        self._bar = ctk.CTkFrame(card, fg_color="transparent")
        self._bar.grid(row=4, column=0, pady=(10, 28))
        self._open = PillButton(
            self._bar, text="", width=110, command=self._opened, role="primary", takefocus=False,
        )
        self._open.grid(row=0, column=0, padx=4)
        self._retry = PillButton(self._bar, text="Retry", width=110, command=on_retry,
                                 outlined=True, takefocus=False)
        self._retry.grid(row=0, column=1, padx=4)

    def show(self, failure: LoadFailure | None) -> None:
        if failure == self._failure:
            return
        self._failure = failure
        if failure is None:
            self.grid_forget()
            return
        self._title.configure(text=failure.title)
        self._effect.configure(text=failure.effect)
        self._detail.configure(text=failure.detail)
        for button, visible in (
            (self._open, bool(failure.opens)), (self._retry, not failure.waiting)
        ):
            (button.grid if visible else button.grid_remove)()
        self._open.configure(text=f"Open {failure.opens}")
        # Over everything under the title bar, which stays usable.
        self.grid(row=1, column=0, columnspan=2, rowspan=3, sticky="nsew")
        # Canvas.lift only raises drawn items.
        tkinter.Misc.tkraise(self)

    def _opened(self) -> None:
        if self._failure is not None:
            self._on_open(self._failure.path)


class ManagerWindowBase(PlacedToplevel):
    """One resizable, modal management window owned by the main window."""

    window_title = ""
    search_placeholder = ""
    tab_labels: Mapping[str, str] = {}
    tab_descriptions: Mapping[str, str] = {}
    # A manager whose entries never have categories of their own shows no category bar.
    category_buttons = True
    # The size it opens at and its smallest size; a manager with a larger editor
    # asks for more.
    standard_size: tuple[int, int] = STANDARD_SIZE
    # The tab's one-line description, under the title at the header's left.
    _DESCRIPTION_GRID: Mapping[str, Any] = {
        "row": 1, "column": 0, "columnspan": 4, "padx": ISLAND_PAD, "pady": (2, 10),
        "sticky": "w",
    }
    # Beside search and the filter, and the category bar under them; each hides
    # on a tab that cannot use it.
    _ADD_GRID: Mapping[str, Any] = {
        "row": 0, "column": 1, "rowspan": 2, "padx": (0, 12), "pady": (11, 4), "sticky": "nsew",
    }
    _CATEGORY_BAR_GRID: Mapping[str, Any] = {
        "row": 2, "column": 0, "columnspan": 2, "padx": 9, "pady": 2, "sticky": "ew",
    }
    presenter: DraftManagerPresenter[Any]

    def __init__(
        self,
        master: Any,
        presenter: DraftManagerPresenter[Any],
        *,
        geometry: str = "",
        on_closed: Callable[[str], None] = lambda _geometry: None,
        open_folder: Callable[[Path], None] = lambda _path: None,
        open_file: Callable[[Path], None] = lambda _path: None,
    ) -> None:
        # Before any widget: CTk reads its theme as each one is created.
        install_ctk_theme()
        super().__init__(master)
        self.presenter = presenter
        self._on_closed = on_closed
        self._open_folder_callback = open_folder
        self._open_file_callback = open_file
        self._problems_dialog: ProblemsDialog | None = None
        self._waiting_after: str | None = None
        # How the main window is kept out of reach; empty while it is not.
        self._modal = ""
        self._after_close: Callable[[], None] | None = None
        # True once closing hands over to a follow-up (shutting down), so the
        # owner starts nothing new because of this close.
        self.continuing = False
        self._render_after: str | None = None
        self._asking = False
        self._closed = False
        self._editors: dict[str, Any] = {}
        self._shown_editor: str | None = None
        self._action_signature: object = None
        self.title(self.window_title)
        width, height = self.standard_size
        # With its own caption, a window's size includes the title bar, so the
        # standard room for the editors needs that much more. Not its smallest
        # size: Tk enforces that around the native caption, which the strip replaces.
        self._size = (width, height + (TitleBar.HEIGHT if sys.platform == "win32" else 0))
        self.open_at(*self._starting_place(geometry), self.standard_size)
        self.protocol("WM_DELETE_WINDOW", presenter.request_close)
        self._build()
        presenter.state.status = "Loading…"
        presenter.open()
        self.schedule_render()
        self.bind("<Destroy>", self._destroyed, add="+")
        self.bind("<Map>", self._mapped, add="+")
        self._make_modal()
        if self._caption is not None:
            self._caption.install()
            # The opening size was applied around the native caption. Once the
            # frame change is done, apply the size again for the strip to take
            # the caption's rows rather than grow the window.
            self._caption.after_frame_change(self._resize_for_caption)

    # -- what a concrete manager window supplies -----------------------------------

    def _make_editor(self, name: str) -> Any:
        """The editor of one tab; it has `show(view, enabled)` and is built once."""

        raise NotImplementedError

    def _build_footer_buttons(self, bar: ctk.CTkFrame) -> None:
        """Create footer buttons of this manager's own."""

    def _footer_buttons(self) -> tuple[tuple[PillButton, bool], ...]:
        """Every footer button, in order, with whether it shows now."""

        state = self.presenter.state
        return (
            (self._retry, state.can_retry),
            (self._reload, state.needs_reload),
            (self._folder, state.needs_reload or state.can_retry),
        )

    def _footer_warnings(self) -> list[str]:
        return [self.presenter.state.warning]

    def _after_footer(self) -> None:
        """Called after the footer is rendered."""

    def _render_extra(self) -> None:
        """Called at the end of each render, when no question is being asked."""

    def _folder_path(self) -> Path | None:
        """The folder of the active tab's file, for Open folder."""

        return None

    # -- apply, for a manager whose edits wait for it -------------------------------

    def _build_apply_button(self, bar: ctk.CTkFrame, column: int) -> PillButton:
        return self._button(bar, "Apply changes", self.presenter.apply, 0, column)

    def _apply_warnings(self) -> list[str]:
        state = self.presenter.state
        subject = self.presenter.apply_subject
        if state.apply == "applying":
            return ["Applying changes…"]
        if state.apply == "unapplied" and subject is not None:
            return [subject.footer]
        if state.apply == "error":
            return [f"Not applied: {state.apply_error}"]
        return []

    def _apply_enabled(self) -> bool:
        return self.presenter.state.apply in {"unapplied", "error"}

    # -- modality --------------------------------------------------------------

    def _make_modal(self) -> None:
        if self.master.winfo_viewable():
            # Owned by the main window, so it can never end up behind it. An owned
            # window of a hidden one would be hidden too, hence the condition.
            self.transient(self.master)
        self._hold_main_window()

    def _hold_main_window(self) -> None:
        """Disable the main window; also again, where a system dialog re-enabled it."""

        if self._closed:
            return
        try:
            # Not a Tk grab: the choice and input dialogs grab too, and closing one
            # of them would let go of this one.
            if not self.master.attributes("-disabled"):
                self.master.attributes("-disabled", True)
            self._modal = "disabled"
        except tkinter.TclError:
            # Only Windows can disable a window; elsewhere a grab is all there is.
            self._modal = "grab"
            if self.grab_current() is None and self.winfo_viewable():
                self.grab_set()

    def _release_main_window(self) -> None:
        modal, self._modal = self._modal, ""
        try:
            if modal == "disabled":
                self.master.attributes("-disabled", False)
            elif modal == "grab":
                self.grab_release()
        except tkinter.TclError:
            # The whole application is being torn down; nothing is left to release.
            pass

    def _destroyed(self, event: Any) -> None:
        # Whatever ended this window, the main one must be usable again.
        if event.widget is self and self._modal:
            self._closed = True
            self._release_main_window()

    # -- caption ---------------------------------------------------------------

    def _mapped(self, event: Any) -> None:
        # Tk recreates the decorated window for a few wm commands; follow it.
        if event.widget is self and self._caption is not None:
            self._caption.install()

    def _resize_for_caption(self) -> None:
        caption = self._caption
        if caption is not None and not caption.failed and not self._closed:
            self.geometry(self._start)

    def _report_caption(self, exc: BaseException, context: str) -> None:
        report = getattr(self.master, "_report_gui_exception", None)
        if callable(report):
            report(type(exc), exc, exc.__traceback__, context=f"manager {context}")
        elif sys.stderr is not None:
            print(f"manager {context}: {type(exc).__name__}: {exc}", file=sys.stderr)

    # -- size and place --------------------------------------------------------

    def _starting_place(self, geometry: str) -> tuple[str, WorkArea]:
        """Where to open, and on which monitor: never smaller than the standard size.

        A saved position whose monitor is gone is dropped; the size is still useful.
        """

        width, height = self._size
        match = _GEOMETRY_RE.fullmatch(geometry)
        if match is not None:
            size, horizontal, vertical = match.groups()
            saved_width, saved_height = (int(value) for value in size.split("x"))
            width, height = max(width, saved_width), max(height, saved_height)
            if horizontal is not None:
                # Tk writes a screen left of the primary one as "+-1920".
                x, y = (int(value.removeprefix("+")) for value in (horizontal, vertical))
                if self._is_visible(x, y):
                    area = work_area_at(x + _VISIBLE_MARGIN, y + _VISIBLE_MARGIN, self)
                    return kept_geometry(width, height, x, y, area), area
        area = work_area(self.master)
        return fitted_geometry(width, height, area), area

    def _is_visible(self, x: int, y: int) -> bool:
        left, top = self.winfo_vrootx(), self.winfo_vrooty()
        return (
            left <= x < left + self.winfo_vrootwidth() - _VISIBLE_MARGIN
            and top <= y < top + self.winfo_vrootheight() - _VISIBLE_MARGIN
        )

    # -- building --------------------------------------------------------------

    def _build(self) -> None:
        # Rows: title bar (Windows only), header card, list and editor, footer.
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(2, weight=1)
        self._caption: WindowCaption | None = window_caption(
            self, title=self.window_title, on_close=self.presenter.request_close,
            report=self._report_caption,
            # Tk cannot minimize a window owned by another, as this one is
            # whenever the main window shows.
            buttons=("maximize", "close") if self.master.winfo_viewable()
            else ("minimize", "maximize", "close"),
        )
        if self._caption is not None:
            self._caption.title_bar.grid(row=0, column=0, columnspan=2, sticky="ew")
        # Under every row but the title bar's, whose caption clicks must reach Windows.
        backdrop = DottedPaper(self)
        backdrop.grid(row=1, column=0, columnspan=2, rowspan=3, sticky="nsew")
        backdrop.send_to_back()
        header = Card(self)
        header.grid(row=1, column=0, columnspan=2, padx=OUTER_PAD, pady=(OUTER_PAD, 0),
                    sticky="ew")
        # Title and tabs at the left, over the tab's description; the problems
        # alert takes the right end.
        header.grid_columnconfigure(2, weight=1)
        self._header_title = PlainLabel(
            header, text=self.window_title, anchor="w", height=28, text_color=INK,
            font=display_font(18),
        )
        self._header_title.grid(row=0, column=0, padx=(ISLAND_PAD, 0), pady=(10, 0), sticky="w")
        navigation = ctk.CTkFrame(header, fg_color="transparent")
        navigation.grid(row=0, column=1, padx=(16, 0), pady=(10, 0), sticky="w")
        self._nav_buttons: dict[str, PillButton] = {}
        navigation_font = heading_font(13)
        for column, name in enumerate(self.presenter.tab_names):
            button = PillButton(
                navigation, text=self.tab_labels[name], height=32, font=navigation_font,
                command=partial(self._select_tab, name), inset=10, takefocus=False,
            )
            button.configure(selected=name == self.presenter.state.active)
            button.grid(row=0, column=column, padx=(TAB_GAP if column else 0, 0))
            self._nav_buttons[name] = button
        self._problems_button = PillButton(
            header, text="", width=120, height=30, inset=10, command=self._open_problems,
            takefocus=False,
        )
        self._tab_description = ctk.CTkFrame(header, fg_color="transparent")
        self._tab_description.grid(**self._DESCRIPTION_GRID)
        # The prefix and explanation share one unwrapped line, with only the prefix bold.
        self._tab_description_prefix = ctk.CTkLabel(
            self._tab_description, text="", height=20, text_color=MUTED_COLOR,
            font=ctk.CTkFont(size=13, weight="bold"), wraplength=0,
        )
        self._tab_description_prefix.grid(row=0, column=0, padx=(0, 4))
        self._tab_description_body = ctk.CTkLabel(
            self._tab_description, text="", height=20, text_color=MUTED_COLOR,
            font=ctk.CTkFont(size=13), wraplength=0,
        )
        self._tab_description_body.grid(row=0, column=1)

        left = Card(self)
        left.grid(row=2, column=0, padx=(OUTER_PAD, GUTTER // 2), pady=GUTTER, sticky="nsew")
        left.grid_rowconfigure(3, weight=1)
        left.grid_columnconfigure(0, weight=1)
        self._search = TextEntry(left, width=260, placeholder_text=self.search_placeholder)
        self._search.grid(row=0, column=0, padx=12, pady=(11, 4), sticky="ew")
        self._search.bind("<KeyRelease>", lambda _event: self._searched())
        self._filter_tags: dict[str, str] = {}
        self._filter = LayoutOptionMenu(
            left, values=[""],
            command=lambda label: self.presenter.set_filter(
                self._filter_tags.get(label, ALL_FILTER)
            ),
        )
        self._filter.grid(row=1, column=0, padx=12, pady=4, sticky="ew")
        self._add = PillButton(
            left, text="Add entry", width=96, command=self.presenter.add, role="primary",
            takefocus=False,
        )
        self._add.grid(**self._ADD_GRID)
        buttons = self._category_bar = ctk.CTkFrame(left, fg_color="transparent")
        if self.category_buttons:
            buttons.grid(**self._CATEGORY_BAR_GRID)
        self._new_category = self._button(
            buttons, "Add category", self._create_category, 0, 0, width=80
        )
        self._rename_category = self._button(buttons, "Rename", self._rename, 0, 1, width=80)
        self._delete_category = self._button(
            buttons, "Delete category", self._delete, 0, 2, width=80
        )
        self._move = self._button(buttons, "Move to…", self._move_entry, 0, 3, width=80)
        self._tree = CategoryTree(
            left,
            on_record=self.presenter.select,
            on_category=self.presenter.select_category,
            on_toggle=self.presenter.toggle_category,
        )
        self._tree.grid(row=3, column=0, columnspan=2, padx=12, pady=(5, 14), sticky="nsew")

        editor = Card(self)
        editor.grid(row=2, column=1, padx=(GUTTER // 2, OUTER_PAD), pady=GUTTER, sticky="nsew")
        editor.grid_columnconfigure(0, weight=1)
        editor.grid_rowconfigure(0, weight=1)
        # The editor scrolls inside its card, clear of the rounded corners.
        right = IslandScrollableFrame(
            editor, pad=ISLAND_PAD - CARD_INSET, scrollbar=scrollbar_options(SURFACE),
            fg_color=SURFACE,
        )
        right.grid(row=0, column=0, padx=CARD_INSET, pady=(CARD_INSET, CARD_INSET + CARD_SHADOW),
                   sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        self._editor_host = right
        self._problem = self._message(right, ERROR_COLOR)
        self._title = ctk.CTkLabel(
            right, text="", anchor="w", height=34, font=heading_font(24)
        )
        self._title.grid(row=1, column=0, sticky="ew")
        self._subtitle = self._message(right, MUTED_COLOR)
        self._read_only = self._message(right, MUTED_COLOR)
        # Above the fields: what went wrong and what can be done must not be
        # found only by scrolling past them.
        self._error = self._message(right, ERROR_COLOR)
        self._actions = ctk.CTkFrame(right, fg_color="transparent")
        self._actions.grid(row=5, column=0, pady=(6, 0), sticky="w")
        self._notes = self._message(right, MUTED_COLOR)
        # Instructions, not an aside: in the text colour, a size up from the notes.
        # Narrower than the messages: the larger text must not reach the edge.
        self._help = ctk.CTkLabel(
            right, text="", anchor="w", justify="left", wraplength=540,
            font=ctk.CTkFont(size=15),
        )

        footer = Card(self)
        footer.grid(row=3, column=0, columnspan=2, padx=OUTER_PAD, pady=(0, OUTER_PAD),
                    sticky="ew")
        footer.grid_columnconfigure(0, weight=1)
        self._status = ctk.CTkLabel(footer, text="", anchor="w", justify="left", wraplength=560)
        self._status.grid(row=0, column=0, padx=ISLAND_PAD, pady=(6, 8), sticky="ew")
        self._warning = ctk.CTkLabel(
            footer, text="", anchor="w", justify="left", wraplength=560, text_color=WARNING_COLOR
        )
        bar = ctk.CTkFrame(footer, fg_color="transparent")
        self._footer_bar = bar
        self._retry = self._button(bar, "Retry", self.presenter.retry, 0, 0)
        self._build_footer_buttons(bar)
        self._reload = self._button(bar, "Reload files", self.presenter.reload_files, 0, 2)
        self._folder = self._button(bar, "Open folder", self._show_folder, 0, 3)
        self._failure = LoadFailurePanel(
            self, on_open=self._open_source, on_retry=self.presenter.retry
        )

    @staticmethod
    def _button(
        master: Any, text: str, command: Callable[[], object], row: int, column: int,
        *, width: int = 96,
    ) -> PillButton:
        button = PillButton(master, text=text, width=width, height=28, inset=10, command=command,
                            outlined=True, takefocus=False)
        button.grid(row=row, column=column, padx=2, pady=2)
        return button

    @staticmethod
    def _message(master: Any, color: Any) -> ctk.CTkLabel:
        # Wraps inside the editor pane at the managers' standard 1080-wide window.
        return ctk.CTkLabel(
            master, text="", anchor="w", justify="left", wraplength=560, text_color=color
        )

    # -- rendering ---------------------------------------------------------------

    def schedule_render(self) -> None:
        """Coalesce renders: one worker result may change state several times."""

        if self._closed or self._render_after is not None:
            return
        self._render_after = self.after_idle(self._render)

    def _render(self) -> None:
        self._render_after = None
        if self._closed:
            return
        state = self.presenter.state
        if state.closed:
            self._finish_close()
            return
        self._hold_main_window()
        if self._caption is not None:
            self._caption.check()
        self._failure.show(state.load_failure)
        self._wait_for_runtime(state.load_failure)
        self._render_navigation()
        self._render_problems()
        self._render_list()
        self._render_editor()
        self._render_footer()
        if state.guard and not self._asking:
            self._ask_guard(state.guard)
        elif not self._asking:
            self._render_extra()

    def _wait_for_runtime(self, failure: LoadFailure | None) -> None:
        if failure is None or not failure.waiting or self._waiting_after is not None:
            return

        def again() -> None:
            self._waiting_after = None
            if not self._closed:
                self.presenter.refresh()

        self._waiting_after = self.after(_WAITING_RETRY_MS, again)

    def _render_problems(self) -> None:
        problems = self.presenter.problems()
        if problems:
            worst = "error" if any(v.severity == "error" for v in problems) else "attention"
            noun = "problem" if len(problems) == 1 else "problems"
            apply_options(
                self._problems_button,
                # A count alone reads as a status; this says there is something to do.
                text=f"⚠ {len(problems)} {noun} - click here to resolve",
                role="danger" if worst == "error" else "warning",
            )
        # Configure the alert before mapping it; do not remember a grid call
        # while hidden, or CTk's DPI-scaling replay can reveal a blank button.
        self._show(
            self._problems_button, bool(problems),
            row=0, column=3, padx=(0, ISLAND_PAD), pady=(10, 0), sticky="e",
        )
        if self._problems_dialog is not None:
            self._problems_dialog.render(problems, self.presenter.state.status)

    def _render_list(self) -> None:
        presenter = self.presenter
        items, tab = presenter.current.items, presenter.tab
        if self._search.get() != items.search:
            self._search.delete(0, "end")
            if items.search:
                self._search.insert(0, items.search)
        self._filter_tags = {label: tag for tag, label in tab.filters}
        apply_options(self._filter, values=list(self._filter_tags))
        set_menu(
            self._filter,
            next(
                (label for label, tag in self._filter_tags.items() if tag == items.filter),
                tab.filters[0][1],
            ),
        )
        self._tree.render(
            items.groups(), items.selection, items.selected_category,
            headings=tab.group_headings,
        )
        chosen = next(
            (v for v in items.categories if v.id == items.selected_category), None
        )
        # Nothing on a locked tab can be saved, so nothing offers to start an edit.
        usable = presenter.data is not None and not presenter.locked
        editable = chosen is not None and chosen.editable and tab.has_categories and usable
        self._enable(self._new_category, tab.has_categories and usable)
        self._enable(self._rename_category, editable)
        self._enable(self._delete_category, editable)
        apply_options(self._add, text=tab.add_label)
        self._enable(self._add, tab.can_add and usable)
        ref = items.selection
        self._enable(self._move, tab.has_categories and ref is not None and usable)
        # A tab that can never add, or never has categories to edit, shows no
        # button for it; search and the filter widen into the freed room.
        self._show(self._add, tab.can_add, **self._ADD_GRID)
        self._show(
            self._category_bar, self.category_buttons and tab.has_categories,
            **self._CATEGORY_BAR_GRID,
        )

    def _render_editor(self) -> None:
        presenter = self.presenter
        view = presenter.editor()
        draft = view.draft
        apply_options(self._title, text=view.title)
        # Learned corrections already show their pair on the dialog-outcomes heading.
        self._show(self._title, view.history is None, row=1, column=0, sticky="ew")
        self._show_text(self._subtitle, view.subtitle, 2)
        self._show_text(self._problem, presenter.problem(), 0)
        self._show_text(self._read_only, "" if draft is None else draft.read_only, 3)
        self._show_text(self._error, "" if draft is None else draft.error, 4)
        self._show_text(self._notes, "\n".join(view.notes), 6)
        # The subtitle's row: help shows only without a draft, the subtitle only with one.
        self._show_text(self._help, view.help, 2)
        if view.help:
            self._help.grid_configure(pady=(10, 0))
        wanted = presenter.state.active if draft is not None else None
        if wanted != self._shown_editor:
            if self._shown_editor is not None:
                self._editors[self._shown_editor].grid_forget()
            if wanted is not None:
                editor = self._editors.get(wanted)
                if editor is None:
                    editor = self._make_editor(wanted)
                    self._editors[wanted] = editor
                editor.grid(row=7, column=0, pady=6, sticky="ew")
            self._shown_editor = wanted
        if wanted is not None and draft is not None:
            # An editable-looking field of a read-only record would be a lie.
            enabled = not (draft.read_only or presenter.current.saving or presenter.locked)
            self._editors[wanted].show(view, enabled)
        self._render_actions(view)

    def _render_actions(self, view: EditorView) -> None:
        blocked = self.presenter.current.saving or self.presenter.locked
        signature = (view.actions, blocked)
        if signature == self._action_signature:
            return
        self._action_signature = signature
        for child in self._actions.winfo_children():
            child.destroy()
        for column, action in enumerate(view.actions):
            button = self._button(
                self._actions, action.label,
                partial(self._run_action, action.id, action.confirm), 0, column,
            )
            self._enable(button, action.enabled and not blocked)
        # An emptied frame keeps its last size, which would leave a blank row.
        self._show(self._actions, bool(view.actions), row=5, column=0, pady=(6, 0), sticky="w")

    def _render_footer(self) -> None:
        presenter = self.presenter
        state = presenter.state
        status = state.status or ("Unsaved changes." if presenter.dirty else "Ready")
        apply_options(self._status, text=f"{status}    {presenter.entry_count()}")
        warning = "\n".join(value for value in self._footer_warnings() if value)
        apply_options(self._warning, text=warning)
        self._show(
            self._warning, bool(warning), row=1, column=0, padx=ISLAND_PAD, pady=(0, 8), sticky="ew"
        )
        buttons = self._footer_buttons()
        for column, (button, visible) in enumerate(buttons):
            self._show(button, visible, row=0, column=column, padx=2, pady=2)
        # An empty CTkFrame retains its requested size after its last child is hidden.
        self._show(
            self._footer_bar, any(visible for _, visible in buttons),
            row=0, column=1, rowspan=2, padx=10, pady=6,
        )
        self._after_footer()

    @staticmethod
    def _enable(button: PillButton, enabled: bool) -> None:
        apply_options(button, state="normal" if enabled else "disabled")

    @staticmethod
    def _show(widget: Any, visible: bool, **grid_options: Any) -> None:
        if bool(widget.grid_info()) != visible:
            if visible:
                widget.grid(**grid_options)
            else:
                # grid_remove leaves CTk's cached grid call intact across scaling changes.
                widget.grid_forget()

    @staticmethod
    def _show_text(label: ctk.CTkLabel, text: str, row: int) -> None:
        if text:
            apply_options(label, text=text)
        ManagerWindowBase._show(label, bool(text), row=row, column=0, pady=1, sticky="ew")

    # -- events --------------------------------------------------------------------

    def _render_navigation(self) -> None:
        # Use the presenter's active tab, which does not move until a guard is resolved.
        active = self.presenter.state.active
        for name, button in self._nav_buttons.items():
            apply_options(button, selected=name == active)
        description = self.tab_descriptions.get(active, "")
        # A manager may leave a tab undescribed; then the line takes no room.
        self._show(self._tab_description, bool(description), **self._DESCRIPTION_GRID)
        apply_options(self._tab_description_prefix, text=f"{self.tab_labels[active]}:")
        apply_options(self._tab_description_body, text=description)

    def _select_tab(self, name: str) -> None:
        self.presenter.select_tab(name)
        self._render_navigation()

    def _searched(self) -> None:
        if self._search.get() != self.presenter.current.items.search:
            self.presenter.set_search(self._search.get())

    def _run_action(self, action: str, confirm: str) -> None:
        if confirm and not messagebox.askokcancel(self.window_title, confirm, parent=self):
            return
        self.presenter.run_action(action)

    def _create_category(self) -> None:
        label = self._ask_text("New category", "Name of the new category:")
        if label:
            self.presenter.create_category(label)

    def _rename(self) -> None:
        category = self._selected_category()
        if category is None:
            return
        label = self._ask_text("Rename category", f"New name for {category.label!r}:")
        if label:
            self.presenter.rename_category(category.id, label)

    def _delete(self) -> None:
        category = self._selected_category()
        if category is None:
            return
        count = sum(
            group.total
            for group in self.presenter.current.items.groups()
            if group.category.id == category.id
        )
        move_to: str | None = None
        if count:
            # Entries are never deleted with their category; they move first.
            move_to = self._ask_category(
                f"{category.label!r} has {count} entries. Move them to:", exclude=category.id
            )
            if move_to is None:
                return
        elif not messagebox.askokcancel(
            self.window_title, f"Delete the empty category {category.label!r}?", parent=self
        ):
            return
        self.presenter.delete_category(category.id, move_to)

    def _move_entry(self) -> None:
        ref = self.presenter.current.items.selection
        if ref is None:
            return
        target = self._ask_category("Move this entry to:")
        if target is not None:
            self.presenter.move_entry(ref, target)

    def _selected_category(self) -> Any:
        items = self.presenter.current.items
        return next((v for v in items.categories if v.id == items.selected_category), None)

    def _ask_category(self, prompt: str, *, exclude: str = "") -> str | None:
        categories = [
            (value.id, value.label)
            for value in self.presenter.current.items.categories
            if value.id != exclude
        ]

        def options(search: str) -> list[tuple[str, str]]:
            return [v for v in categories if search.casefold() in v[1].casefold()]

        return ChoiceDialog(self, title="Category", prompt=prompt, options=options).ask()

    def _ask_text(self, title: str, prompt: str) -> str:
        return (TextDialog(self, title=title, prompt=prompt).ask() or "").strip()

    def _ask_guard(self, why: str) -> None:
        self._asking = True
        try:
            answer = messagebox.askyesnocancel(
                "Unsaved changes",
                f"This entry has unsaved changes. Save them before {why}?",
                parent=self,
            )
        finally:
            self._asking = False
        self.presenter.resolve_guard(
            "stay" if answer is None else "save" if answer else "discard"
        )
        if answer is None:
            # A close that was declined must not resume on the next one.
            self._after_close = None

    def _show_folder(self) -> None:
        folder = self._folder_path()
        if folder is not None:
            self._open(self._open_folder_callback, folder)

    # -- problems --------------------------------------------------------------------

    def _open_problems(self) -> None:
        if self._problems_dialog is None:
            self._problems_dialog = ProblemsDialog(
                self, on_action=self._fix_problem, on_closed=self._problems_closed
            )
        self._problems_dialog.render(self.presenter.problems(), self.presenter.state.status)
        self._problems_dialog.lift()
        self._problems_dialog.focus_force()

    def _problems_closed(self) -> None:
        had_focus = self._has_focus()
        self._problems_dialog = None
        if had_focus:
            self.focus_force()

    def _has_focus(self) -> bool:
        """Whether the user is in this application now.

        Focus is handed on only then: taking it while they work elsewhere would
        send their typing and dictation to this window instead.
        """

        return self.focus_displayof() is not None

    def _fix_problem(self, problem: Problem, action: ProblemAction) -> None:
        if action.id == "open_file":
            self._open(self._open_file_callback, Path(problem.path))
            return
        if action.id == "open_folder":
            self._open(self._open_folder_callback, Path(problem.path).parent)
            return
        parent = self if self._problems_dialog is None else self._problems_dialog
        if action.confirm and not messagebox.askokcancel("Problems", action.confirm, parent=parent):
            return
        if action.id == "show_unavailable" and self._problems_dialog is not None:
            # What it shows is in the window behind the list.
            self._problems_dialog.close()
        self.presenter.run_problem_action(problem, action)

    def _open_source(self, path: str) -> None:
        failure = self.presenter.state.load_failure
        folder = failure is not None and failure.opens == "folder"
        self._open(self._open_folder_callback if folder else self._open_file_callback, Path(path))

    def _open(self, opener: Callable[[Path], None], path: Path) -> None:
        try:
            opener(path)
        except OSError as exc:
            self.presenter.state.status = f"Could not open {path}: {exc}"
            self.schedule_render()

    # -- lifecycle -----------------------------------------------------------------

    def close_then(self, callback: Callable[[], None]) -> None:
        """Close with the usual unsaved-change question, then continue."""

        self._after_close = callback
        self.presenter.request_close()

    def bring_forward(self) -> None:
        self.deiconify()
        self.lift()
        self.focus_force()

    def _finish_close(self) -> None:
        self._closed = True
        geometry = self.reached_geometry
        had_focus = self._has_focus()
        # Before this window goes: Windows activates another program instead of a
        # main window that is still disabled when its modal window is destroyed.
        self._release_main_window()
        callback, self._after_close = self._after_close, None
        self.continuing = callback is not None
        self.destroy()
        if had_focus and self.master.winfo_viewable():
            self.master.focus_force()
        self._on_closed(geometry)
        if callback is not None:
            callback()


__all__ = [
    "ERROR_COLOR",
    "MUTED_COLOR",
    "STANDARD_SIZE",
    "WARNING_COLOR",
    "LoadFailurePanel",
    "ManagerWindowBase",
    "draft_button_options",
]
