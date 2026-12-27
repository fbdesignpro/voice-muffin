# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Reusable Tk parts of a management window: category tree, lists, and dialogs.

The tree and the tables are single native widgets on purpose: every Tk window
costs time to map, so a row per widget would make a large catalog slow to show.
"""

from __future__ import annotations

import tkinter
from collections.abc import Callable, Sequence
from functools import partial
from tkinter import ttk
from typing import Any, Literal

import customtkinter as ctk
from customtkinter.windows.widgets.scaling import ScalingTracker

from ..buttons import PillButton
from ..cards import ListFrame
from ..dialogs import PAD, QuestionDialog
from ..fonts import heading_font
from ..layout import LayoutScrollbar
from ..plain_widgets import PlainLabel
from ..text_fields import TextEntry
from ..theme import (
    ACCENT,
    ACCENT_TEXT,
    DIM,
    FIELD,
    FIELD_EDGE,
    INK,
    SURFACE,
    TAN,
    scrollbar_options,
)
from .model import CategoryGroup, RecordRef


def themed(color: Any) -> str:
    """Resolve one CustomTkinter light/dark color pair for a native widget."""

    if isinstance(color, (tuple, list)):
        return str(color[1 if ctk.get_appearance_mode() == "Dark" else 0])
    return str(color)


_UNSET: object = object()


def apply_options(widget: Any, **options: object) -> None:
    """Configure only what changed: CTk redraws the whole widget on every call.

    Every keystroke renders the editor, so repainting unchanged fields would be
    felt while typing.
    """

    cache: dict[str, object] = widget.__dict__.setdefault("_manager_options", {})
    changed = {name: value for name, value in options.items() if cache.get(name, _UNSET) != value}
    if changed:
        widget.configure(**changed)
        # A failed Tk operation must remain eligible for the next render.
        cache.update(changed)


def native_font(scaling: float, size: int = 13, *, heading: bool = False) -> tuple[str, int]:
    """The theme font at one DPI factor; native widgets do not scale themselves."""

    family = str((heading_font(size) if heading else ctk.CTkFont()).cget("family"))
    # A negative Tk size is in pixels, which is what the DPI factor multiplies.
    return family, -round(size * scaling)


class _FollowsScaling:
    """Keeps a CTk container's native widgets at its window's scaling and theme.

    CustomTkinter creates a window at the main monitor's scaling and corrects its
    own widgets once it is on another one, or is dragged there. Native widgets are
    left as they were unless the container passes the change on.
    """

    _native_scaling = 0.0

    def _start_scaling(self) -> None:
        """Called once the native widgets exist."""

        self._native_scaling = ScalingTracker.get_widget_scaling(self)
        self._style_natives(self._native_scaling, 1.0)

    def _set_scaling(self, new_widget_scaling: float, new_window_scaling: float) -> None:
        super()._set_scaling(new_widget_scaling, new_window_scaling)  # type: ignore[misc]
        before = self._native_scaling
        # Zero while the container is still being built.
        if before and before != new_widget_scaling:
            self._native_scaling = new_widget_scaling
            self._style_natives(new_widget_scaling, new_widget_scaling / before)

    def _set_appearance_mode(self, mode_string: str) -> None:
        super()._set_appearance_mode(mode_string)  # type: ignore[misc]
        # Windows can turn dark while the window is open.
        if self._native_scaling:
            self._style_natives(self._native_scaling, 1.0)

    def _style_natives(self, scaling: float, ratio: float) -> None:
        """Set every colour, and every size at `scaling`, which is `ratio` times what it was."""

        raise NotImplementedError


def _scale_columns(tree: ttk.Treeview, ratio: float) -> None:
    # Relative, so a width the user has dragged stays what they made it.
    if ratio != 1.0:
        for name in ("#0", *tree.cget("columns")):
            tree.column(name, width=round(int(tree.column(name, "width")) * ratio))


def style_tables(master: Any, scaling: float) -> str:
    """Give native tables the current theme's colors; returns the style name.

    One style per scaling: a ttk style is shared by every window that names it,
    and two windows can be on two monitors.
    """

    background = themed(SURFACE)
    text = themed(INK)
    # Selection is the gold rollover colour, with dark text in both modes.
    selected = themed(ACCENT)
    # Column headings wear a card title's band, so they never read as one of
    # the paler category rows below them.
    header = themed(TAN)
    style = ttk.Style(master)
    # The Windows native themes ignore Treeview colors; "clam" honors them.
    if style.theme_use() != "clam":
        style.theme_use("clam")
    name = f"VoiceMuffin{round(scaling * 100)}.Treeview"
    font = native_font(scaling)
    # The ListFrame around it draws the outline. A ttk field always keeps a border,
    # which would cut the headings off from the band they sit in.
    style.layout(name, [
        ("Treeview.background", {"sticky": "nsew"}), ("Treeview.treearea", {"sticky": "nsew"}),
    ])
    style.configure(
        name, background=background, fieldbackground=background, foreground=text, font=font,
        rowheight=round(-font[1] * 1.8),
    )
    style.map(
        name,
        background=[("selected", selected)],
        foreground=[("selected", themed(ACCENT_TEXT))],
    )
    style.configure(
        f"{name}.Heading", background=header, foreground=text, relief="flat",
        font=native_font(scaling, heading=True), bordercolor=header, lightcolor=header,
        darkcolor=header,
    )
    # A sortable heading lights up like every other rollover.
    style.map(
        f"{name}.Heading", background=[("active", selected)],
        foreground=[("active", themed(ACCENT_TEXT))],
    )
    return name


def _framed_tree(master: Any, **options: Any) -> tuple[ListFrame, ttk.Treeview]:
    """A native tree or table with its auto-hiding scrollbar in one rounded outline."""

    frame = ListFrame(master)
    tree = ttk.Treeview(frame, selectmode="browse", **options)
    # Without a small height of its own the bar would set a short table's height.
    bar = LayoutScrollbar(frame, command=tree.yview, height=20, **scrollbar_options(SURFACE))
    bar.grid(row=0, column=1, padx=(0, 2), pady=6, sticky="ns")
    tree.configure(yscrollcommand=bar.set)
    frame.hold(tree)

    def headings_moved(_event: object) -> None:
        # ttk publishes no heading height; find the last line that is one.
        limit = min(tree.winfo_height(), round(60 * frame._get_widget_scaling()))
        pixels = 1 + next((y for y in range(limit - 1, -1, -1)
                           if tree.identify_region(10, y) == "heading"), -1)
        frame.set_heading(pixels)
        # The bar runs beside the rows only, clear of the headings' band.
        top = round((tree.winfo_y() + pixels) / frame._get_widget_scaling())
        # ``grid`` and not ``grid_configure``: CTk scales only the former.
        bar.grid(row=0, column=1, padx=(0, 2), pady=(max(top, 6), 6), sticky="ns")

    tree.bind("<Configure>", headings_moved, add="+")
    return frame, tree


# Category headings sit on the field beige, darker under the pointer.
_CATEGORY_BACKGROUND = FIELD
_CATEGORY_HOVER_BACKGROUND = FIELD_EDGE
_CATEGORY_TAG = "category"
_CATEGORY_HOVER_TAG = "category_hover"


def _listbox(master: Any, **options: Any) -> tkinter.Listbox:
    return tkinter.Listbox(
        master, exportselection=False, relief="flat", highlightthickness=0, **options,
    )


def _style_listbox(listbox: tkinter.Listbox, scaling: float) -> None:
    listbox.configure(
        background=themed(SURFACE), foreground=themed(INK),
        # Selected rows read like the tables' and the tree's: dark on gold.
        selectbackground=themed(ACCENT), selectforeground=themed(ACCENT_TEXT),
        # Listbox has no text padding; a flat border in its own colour gives the
        # words breathing room.
        font=native_font(scaling), borderwidth=round(5 * scaling),
    )


class CategoryTree(_FollowsScaling, ctk.CTkFrame):
    """Collapsible categories with their entries, keyed by stable identity.

    A category is a selectable heading, not an entry: its whole row toggles it,
    and it has no source/status.
    """

    def __init__(
        self,
        master: Any,
        *,
        on_record: Callable[[RecordRef], None],
        on_category: Callable[[str], None],
        on_toggle: Callable[[str, bool], None],
    ) -> None:
        super().__init__(master, fg_color="transparent")
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)
        self._on_record = on_record
        self._on_category = on_category
        self._on_toggle = on_toggle
        frame, self._tree = _framed_tree(self, columns=("status",))
        frame.grid(row=0, column=0, sticky="nsew")
        self._tree.heading("#0", text="Entry", anchor="w")
        self._tree.heading("status", text="Source / status", anchor="w")
        scaling = ScalingTracker.get_widget_scaling(self)
        self._tree.column("#0", width=round(200 * scaling), stretch=True)
        # Wide enough for "Built-in (1 of 2 overridden)".
        self._tree.column("status", width=round(180 * scaling), stretch=False)
        self._records: dict[str, RecordRef] = {}
        self._categories: dict[str, str] = {}
        self._groups: tuple[CategoryGroup, ...] | None = None
        self._headings = True
        self._hovered: str | None = None
        self._updating = False
        # The selection the last render made; its event is not a user's choice.
        self._rendered: tuple[str, ...] = ()
        self._tree.bind("<Button-1>", self._pressed)
        self._tree.bind("<Motion>", self._motion)
        self._tree.bind("<Leave>", lambda _event: self._hover(None))
        self._tree.bind("<<TreeviewSelect>>", self._selected)
        self._tree.bind("<<TreeviewOpen>>", lambda _event: self._toggled(True))
        self._tree.bind("<<TreeviewClose>>", lambda _event: self._toggled(False))
        self._start_scaling()

    def _style_natives(self, scaling: float, ratio: float) -> None:
        self._tree.configure(style=style_tables(self, scaling))
        self._tree.tag_configure(_CATEGORY_TAG, background=themed(_CATEGORY_BACKGROUND))
        self._tree.tag_configure(
            _CATEGORY_HOVER_TAG, background=themed(_CATEGORY_HOVER_BACKGROUND)
        )
        _scale_columns(self._tree, ratio)

    def render(
        self,
        groups: Sequence[CategoryGroup],
        selection: RecordRef | None,
        category: str | None,
        *,
        headings: bool = True,
    ) -> None:
        """Rebuild only when the rows changed, then follow the selection.

        Without `headings`, the entries are listed at the top level, unfolded.
        """

        self._updating = True
        try:
            contents = tuple(groups)
            if _rows_of(contents) != _rows_of(self._groups) or headings != self._headings:
                self._headings = headings
                self._rebuild(contents)
            elif headings:
                # Only a change of the model moves a category. While a search
                # holds every group open, what the user clicked shut stays shut.
                for item, before, after in zip(
                    self._categories, self._groups or (), contents, strict=True
                ):
                    if before.expanded != after.expanded:
                        self._tree.item(item, open=after.expanded)
            self._groups = contents
            wanted = next(
                (item for item, ref in self._records.items() if ref == selection), None
            )
            if wanted is None and selection is None:
                wanted = next(
                    (item for item, value in self._categories.items() if value == category), None
                )
            current = self._tree.selection()
            if wanted is None:
                self._tree.selection_set(())
            elif current != (wanted,):
                self._tree.selection_set((wanted,))
                parent = self._tree.parent(wanted)
                # `see` would open a category the user has just collapsed.
                if not parent or self._tree.item(parent, "open"):
                    self._tree.see(wanted)
            self._rendered = tuple(self._tree.selection())
        finally:
            # Tk delivers selection events later, so clear the guard after them.
            self.after_idle(self._rendered_done)

    def _rendered_done(self) -> None:
        self._updating = False

    def _rebuild(self, groups: Sequence[CategoryGroup]) -> None:
        top = self._tree.yview()[0]
        self._hovered = None
        self._tree.delete(*self._tree.get_children())
        self._records, self._categories = {}, {}
        for group in groups:
            parent = ""
            if self._headings:
                parent = self._tree.insert(
                    "", "end", text=f"{group.category.label} ({group.total})",
                    open=group.expanded, tags=(_CATEGORY_TAG,),
                )
                self._categories[parent] = group.category.id
            for row in group.rows:
                item = self._tree.insert(parent, "end", text=row.label, values=(row.status,))
                self._records[item] = row.ref
        self._tree.yview_moveto(top)

    def _motion(self, event: Any) -> None:
        item = self._tree.identify_row(event.y)
        self._hover(item if item in self._categories else None)

    def _hover(self, item: str | None) -> None:
        if self._hovered == item:
            return
        if self._hovered is not None:
            self._tree.item(self._hovered, tags=(_CATEGORY_TAG,))
        self._hovered = item
        if item is not None:
            # Only change the hovered row; ttk's selected-state style still wins.
            self._tree.item(item, tags=(_CATEGORY_HOVER_TAG,))

    def _pressed(self, event: Any) -> str | None:
        """Toggle a category wherever its row is clicked; entries keep Tk's handling."""

        item = self._tree.identify_row(event.y)
        category = self._categories.get(item)
        if category is None:
            return None
        expanded = not self._tree.item(item, "open")
        self._tree.item(item, open=expanded)
        self._tree.focus_set()
        self._tree.focus(item)
        self._on_toggle(category, expanded)
        self._on_category(category)
        # Tk's own handling would toggle it a second time at the indicator.
        return "break"

    def _selected(self, _event: object) -> None:
        chosen = self._tree.selection()
        # The idle guard alone is not enough: Tk may deliver the event of a
        # rendered selection after it, and acting on it would, for example,
        # select the category again and drop a draft just started with Add.
        if self._updating or not chosen or tuple(chosen) == self._rendered:
            return
        ref = self._records.get(chosen[0])
        if ref is not None:
            self._on_record(ref)
        elif chosen[0] in self._categories:
            self._on_category(self._categories[chosen[0]])

    def _toggled(self, expanded: bool) -> None:
        category = self._categories.get(self._tree.focus())
        if category is not None and not self._updating:
            self._on_toggle(category, expanded)


def _rows_of(groups: tuple[CategoryGroup, ...] | None) -> object:
    return groups and tuple((value.category, value.rows, value.total) for value in groups)


class TextListEditor(_FollowsScaling, ctk.CTkFrame):
    """A list of short texts, edited by activating a row or with an Edit button.

    `edit_button` replaces the "double-click" hint with an Edit button;
    `reorder` offers Up and Down, for lists whose order means something.
    """

    def __init__(
        self, master: Any, *, noun: str, on_change: Callable[[tuple[str, ...]], None],
        height: int = 10,
        edit_button: bool = False,
        reorder: bool = True,
        edit_title: str = "Edit spoken form",
        edit_prompt: str = "Spoken form, as recognized:",
        hint: str = "",
    ) -> None:
        super().__init__(master, fg_color="transparent")
        self._on_change = on_change
        self._edit_title = edit_title
        self._edit_prompt = edit_prompt
        self._values: tuple[str, ...] = ()
        # The row an edit of this list just touched, kept in view by its render.
        self._touched: int | None = None
        self.grid_columnconfigure(0, weight=1)
        # Outlined, so it reads as a list rather than loose lines of text.
        box = ListFrame(self)
        self._list = _listbox(box, height=height)
        box.hold(self._list)
        if not edit_button:
            ctk.CTkLabel(self, text="Double-click or F2 to edit a row", height=18).grid(
                row=0, column=0, columnspan=2, sticky="w"
            )
        box.grid(row=1, column=0, sticky="ew")
        self._list.bind("<Double-Button-1>", self._edit_at)
        self._list.bind("<F2>", lambda _event: self._edit_selected())
        self._list.bind("<MouseWheel>", self._wheel)
        # Without a small height of its own the bar would set the row's height.
        self._bar = LayoutScrollbar(
            box, command=self._list.yview, height=20, **scrollbar_options(SURFACE)
        )
        self._bar.grid(row=0, column=1, padx=(0, 2), pady=6, sticky="ns")
        self._list.configure(yscrollcommand=self._bar.set)
        # Add leads the text box it adds from, right under the list, rather than
        # sitting in the side column apart from it.
        adder = ctk.CTkFrame(self, fg_color="transparent")
        adder.grid(row=2, column=0, columnspan=2, pady=(4, 0), sticky="sew" if hint else "ew")
        adder.grid_columnconfigure(1, weight=1)
        add = PillButton(adder, text="Add", width=76, height=28, command=self._add,
                         outlined=True, takefocus=False)
        add.grid(row=0, column=0, padx=(0, 6))
        self._entry = TextEntry(adder, placeholder_text=noun)
        self._entry.grid(row=0, column=1, sticky="ew")
        self._entry.bind("<Return>", lambda _event: self._add())
        if hint:
            ctk.CTkLabel(
                self, text=hint, anchor="w", height=16, font=ctk.CTkFont(size=11),
                text_color=DIM,
            ).grid(row=3, column=0, columnspan=2, sticky="w")
        buttons = ctk.CTkFrame(self, fg_color="transparent")
        buttons.grid(row=1, column=2, rowspan=3 if hint else 2, padx=(6, 0), sticky="n")
        self._buttons = [add]
        actions: list[tuple[str, Callable[[], object]]] = []
        if edit_button:
            actions.append(("Edit", self._edit_selected))
        actions.append(("Remove", self._remove))
        if reorder:
            actions += [("Up", lambda: self._move(-1)), ("Down", lambda: self._move(1))]
        for row, (text, command) in enumerate(actions):
            button = PillButton(buttons, text=text, width=76, height=26, command=command,
                                outlined=True, takefocus=False)
            button.grid(row=row, column=0)
            self._buttons.append(button)
        self._start_scaling()

    def _style_natives(self, scaling: float, ratio: float) -> None:
        # The height is counted in rows, so it follows the font by itself.
        _style_listbox(self._list, scaling)

    def render(self, values: Sequence[str], enabled: bool) -> None:
        new = tuple(values)
        if new != self._values or self._list.size() != len(new):
            chosen, top = self._index(), self._list.yview()[0]
            self._list.configure(state="normal")
            self._list.delete(0, "end")
            self._list.insert("end", *new)
            self._values = new
            if self._touched is not None and new:
                # Another record starts at the top; an edit stays where it was made.
                self._list.yview_moveto(top)
                self._list.see(min(self._touched, len(new) - 1))
            self._touched = None
            if chosen is not None and new:
                self._list.selection_set(min(chosen, len(new) - 1))
        state: Literal["normal", "disabled"] = "normal" if enabled else "disabled"
        self._list.configure(state=state)
        apply_options(self._entry, state=state)
        for button in self._buttons:
            apply_options(button, state=state)

    def _index(self) -> int | None:
        chosen = self._list.curselection()  # type: ignore[no-untyped-call]
        return int(chosen[0]) if chosen else None

    def _changed(self, values: tuple[str, ...], touched: int) -> None:
        self._touched = touched
        self._on_change(values)

    def _wheel(self, event: Any) -> str | None:
        """Scroll a long list alone; a short one leaves the wheel to the editor."""

        if self._list.yview() == (0.0, 1.0):
            return None
        self._list.yview_scroll(-round(event.delta / 40), "units")
        # The scrollable editor around the list listens to every wheel event.
        return "break"

    def _set_text(self, text: str) -> None:
        self._entry.delete(0, "end")
        self._entry.insert(0, text)

    def _add(self) -> None:
        text = self._entry.get().strip()
        if text:
            self._set_text("")
            self._changed((*self._values, text), len(self._values))

    def _edit_at(self, event: Any) -> str:
        if self._list.cget("state") != "normal" or not self._values:
            return "break"
        index = self._list.nearest(event.y)
        bounds = self._list.bbox(index)
        # Nearest also returns the last row for clicks in the blank area below it.
        if bounds is not None and bounds[1] <= event.y < bounds[1] + bounds[3]:
            self._list.selection_clear(0, "end")
            self._list.selection_set(index)
            self._edit_selected()
        return "break"

    def _edit_selected(self) -> str:
        index = self._index()
        if index is not None and self._list.cget("state") == "normal":
            values = self._values
            old = values[index]
            answer = TextDialog(
                self.winfo_toplevel(), title=self._edit_title,
                prompt=self._edit_prompt, initial=old,
            ).ask()
            # A publication may refresh the row while the edit dialog is open.
            if (
                self._values == values and answer is not None
                and (text := answer.strip()) and text != old
            ):
                self._changed((*values[:index], text, *values[index + 1 :]), index)
        return "break"

    def _remove(self) -> None:
        index = self._index()
        if index is not None:
            self._changed((*self._values[:index], *self._values[index + 1 :]), index)

    def _move(self, step: int) -> None:
        index = self._index()
        if index is None or not 0 <= index + step < len(self._values):
            return
        values = list(self._values)
        values[index], values[index + step] = values[index + step], values[index]
        self._list.selection_clear(0, "end")
        self._list.selection_set(index + step)
        self._changed(tuple(values), index + step)


class Table(_FollowsScaling, ctk.CTkFrame):
    """A table with sortable headings or an intent to edit an activated row."""

    def __init__(
        self,
        master: Any,
        columns: Sequence[tuple[str, int]],
        *,
        height: int = 6,
        sortable: bool = False,
        on_edit: Callable[[int], None] | None = None,
    ) -> None:
        super().__init__(master, fg_color="transparent")
        if sortable and on_edit is not None:
            # Editable indices identify draft rows, so their display order must be stable.
            raise ValueError("an editable table cannot sort its rows")
        self.grid_columnconfigure(0, weight=1)
        names = tuple(name for name, _width in columns)
        frame, self._tree = _framed_tree(self, columns=names, show="headings", height=height)
        for index, (name, width) in enumerate(columns):
            if sortable:
                self._tree.heading(name, text=name, command=partial(self._sort, index))
            else:
                self._tree.heading(name, text=name)
            self._tree.heading(name, anchor="w")
            self._tree.column(
                name,
                width=round(width * ScalingTracker.get_widget_scaling(self)),
                stretch=index == len(columns) - 1,
            )
        frame.grid(row=0, column=0, sticky="ew")
        self._rows: tuple[tuple[str, ...], ...] = ()
        self._order: tuple[int, bool] | None = None
        if on_edit is not None:
            self._tree.bind("<Double-Button-1>", lambda event: self._edit_at(event, on_edit))
            self._tree.bind("<F2>", lambda _event: self._edit_selected(on_edit))
        self._start_scaling()

    def _style_natives(self, scaling: float, ratio: float) -> None:
        self._tree.configure(style=style_tables(self, scaling))
        _scale_columns(self._tree, ratio)

    def render(self, rows: Sequence[tuple[str, ...]]) -> None:
        new = tuple(rows)
        if new == self._rows:
            return
        chosen = self.selected()
        self._rows = new
        self._fill(new if self._order is None else self._sorted())
        if chosen is not None and self._order is None and new:
            self.select(min(chosen, len(new) - 1))

    def selected(self) -> int | None:
        chosen = self._tree.selection()
        return self._tree.index(chosen[0]) if chosen else None

    def select(self, index: int) -> None:
        items = self._tree.get_children()
        if 0 <= index < len(items):
            self._tree.selection_set((items[index],))

    def _edit_at(self, event: Any, on_edit: Callable[[int], None]) -> str:
        item = self._tree.identify_row(event.y)
        if item:
            self._tree.selection_set((item,))
            on_edit(self._tree.index(item))
        return "break"

    def _edit_selected(self, on_edit: Callable[[int], None]) -> str:
        index = self.selected()
        if index is not None:
            on_edit(index)
        return "break"

    def _fill(self, rows: Sequence[tuple[str, ...]]) -> None:
        self._tree.delete(*self._tree.get_children())
        for row in rows:
            self._tree.insert("", "end", values=row)

    def _sort(self, column: int) -> None:
        descending = self._order == (column, False)
        self._order = (column, descending)
        self._fill(self._sorted())

    def _sorted(self) -> list[tuple[str, ...]]:
        assert self._order is not None
        column, descending = self._order

        def key(row: tuple[str, ...]) -> tuple[int, float, str]:
            try:
                return (0, float(row[column]), "")
            except ValueError:
                return (1, 0.0, row[column].casefold())

        return sorted(self._rows, key=key, reverse=descending)


class TextDialog(QuestionDialog):
    """Ask for one line of text.

    Not CTk's own input dialog: that one can only open on the main monitor, which
    for a modal question may be a screen the user is not looking at.
    """

    def __init__(self, master: Any, *, title: str, prompt: str, initial: str = "") -> None:
        super().__init__(master, title=title)
        self.open_over(master, 370, 164)
        PlainLabel(self.card, text=prompt, anchor="w", justify="left", wraplength=330).grid(
            row=0, column=0, padx=PAD, pady=(PAD - 2, 4), sticky="ew"
        )
        self.card.grid_rowconfigure(2, weight=1)
        self._entry = self._first = TextEntry(self.card)
        self._entry.grid(row=1, column=0, padx=PAD, pady=4, sticky="ew")
        if initial:
            self._entry.insert(0, initial)
            self._entry.select_range(0, "end")
        self._add_buttons(3, "OK", self._accept)
        self.transient(master)

    def _accept(self) -> None:
        self.result = self._entry.get()
        self.destroy()


class ChoiceDialog(_FollowsScaling, QuestionDialog):
    """A searchable pick from a list."""

    def __init__(
        self,
        master: Any,
        *,
        title: str,
        prompt: str,
        options: Callable[[str], Sequence[tuple[str, str]]],
    ) -> None:
        super().__init__(master, title=title)
        self.open_over(master, 390, 420)
        # Not `_options`: that is a Tk method every widget call goes through.
        self._choices = options
        self._ids: list[str] = []
        self.card.grid_rowconfigure(2, weight=1)
        PlainLabel(self.card, text=prompt, anchor="w", justify="left", wraplength=350).grid(
            row=0, column=0, padx=PAD, pady=(PAD - 2, 4), sticky="ew"
        )
        self._search = self._first = TextEntry(self.card, placeholder_text="Search…")
        self._search.grid(row=1, column=0, padx=PAD, pady=4, sticky="ew")
        self._search.bind("<KeyRelease>", lambda _event: self._fill())
        box = ListFrame(self.card)
        box.grid(row=2, column=0, padx=PAD, pady=4, sticky="nsew")
        self._list = _listbox(box)
        box.hold(self._list)
        self._list.bind("<Double-Button-1>", lambda _event: self._choose())
        self._add_buttons(3, "Choose", self._choose)
        self._fill()
        self.transient(master)
        self._start_scaling()

    def _style_natives(self, scaling: float, ratio: float) -> None:
        _style_listbox(self._list, scaling)

    def _fill(self) -> None:
        self._ids = []
        self._list.delete(0, "end")
        for identifier, label in self._choices(self._search.get()):
            self._ids.append(identifier)
            self._list.insert("end", label)
        if self._ids:
            self._list.selection_set(0)

    def _choose(self) -> None:
        chosen = self._list.curselection()  # type: ignore[no-untyped-call]
        if chosen:
            self.result = self._ids[int(chosen[0])]
            self.destroy()


class ColumnChoiceDialog(_FollowsScaling, QuestionDialog):
    """A searchable pick from rows shown in columns, in the order the options give."""

    def __init__(
        self,
        master: Any,
        *,
        title: str,
        prompt: str,
        columns: Sequence[tuple[str, int]],
        options: Callable[[str], Sequence[tuple[str, tuple[str, ...]]]],
        size: tuple[int, int],
    ) -> None:
        super().__init__(master, title=title)
        self.open_over(master, *size)
        self._choices = options
        self.card.grid_rowconfigure(2, weight=1)
        PlainLabel(
            self.card, text=prompt, anchor="w", justify="left", wraplength=size[0] - 2 * PAD
        ).grid(row=0, column=0, padx=PAD, pady=(PAD - 2, 4), sticky="ew")
        self._search = self._first = TextEntry(self.card, placeholder_text="Search…")
        self._search.grid(row=1, column=0, padx=PAD, pady=4, sticky="ew")
        self._search.bind("<KeyRelease>", lambda _event: self._fill())
        names = tuple(name for name, _width in columns)
        frame, self._tree = _framed_tree(self.card, columns=names, show="headings")
        frame.grid(row=2, column=0, padx=PAD, pady=4, sticky="nsew")
        scaling = ScalingTracker.get_widget_scaling(self)
        for index, (name, width) in enumerate(columns):
            self._tree.heading(name, text=name, anchor="w")
            # The last column takes the room the window has beyond the given widths.
            self._tree.column(
                name, width=round(width * scaling), stretch=index == len(columns) - 1
            )
        self._tree.bind("<Double-Button-1>", self._double_click)
        self._add_buttons(3, "Choose", self._choose)
        self._fill()
        self.transient(master)
        self._start_scaling()

    def _style_natives(self, scaling: float, ratio: float) -> None:
        self._tree.configure(style=style_tables(self, scaling))
        _scale_columns(self._tree, ratio)

    def _fill(self) -> None:
        self._tree.delete(*self._tree.get_children())
        for identifier, cells in self._choices(self._search.get()):
            self._tree.insert("", "end", iid=identifier, values=cells)
        rows = self._tree.get_children()
        if rows:
            self._tree.selection_set((rows[0],))

    def _double_click(self, event: Any) -> str:
        # A double click on a heading or a divider is not a choice.
        if self._tree.identify_region(event.x, event.y) == "cell":
            self._choose()
        return "break"

    def _choose(self) -> None:
        chosen = self._tree.selection()
        if chosen:
            self.result = str(chosen[0])
            self.destroy()


__all__ = [
    "CategoryTree",
    "ChoiceDialog",
    "ColumnChoiceDialog",
    "Table",
    "TextDialog",
    "TextListEditor",
    "apply_options",
    "native_font",
    "style_tables",
    "themed",
]
