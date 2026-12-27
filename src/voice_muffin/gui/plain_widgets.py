# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""One-window text widgets that keep CustomTkinter's colours, fonts, and scaling.

Every Tk widget is a native window on Windows, and mapping costs roughly 0.6 ms
per window each time a page is shown. A ``CTkLabel`` is three windows (frame,
canvas, label) whose canvas only paints a background that transparent labels
never show, so text-heavy pages use these single-window replacements instead.
"""

from __future__ import annotations

import tkinter
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

import customtkinter as ctk
from customtkinter.windows.widgets.appearance_mode import CTkAppearanceModeBaseClass
from customtkinter.windows.widgets.scaling import CTkScalingBaseClass

from .theme import DIM, FIELD_EDGE, SURFACE

Color: TypeAlias = str | tuple[str, str]
Anchor: TypeAlias = Literal["w", "e", "center"]
CellStyle: TypeAlias = Literal["body", "header", "muted"]
LabelAnchor: TypeAlias = Literal["nw", "n", "ne", "w", "center", "e", "sw", "s", "se"]
Justify: TypeAlias = Literal["left", "center", "right"]

MUTED_TEXT_COLOR: Color = DIM
RULE_COLOR: Color = FIELD_EDGE
_JUSTIFY: dict[Anchor, Justify] = {
    "w": "left", "e": "right", "center": "center",
}


def master_color(master: Any) -> Color:
    """Return the colour a transparent CTk widget shows over ``master``."""

    # Mirrors CTkBaseClass._detect_color_of_master so plain widgets blend into
    # exactly the surface a CTkLabel in the same place would have painted.
    widget = master
    while widget is not None:
        # Plain Tk surfaces (islands, graph paper) publish their CTk colour pair.
        surface: Color | None = getattr(widget, "surface_color", None)
        if surface is not None:
            return surface
        if isinstance(
            widget, (ctk.CTkBaseClass, ctk.CTk, ctk.CTkToplevel, ctk.CTkScrollableFrame)
        ):
            color = widget.cget("fg_color")
            if color is not None and color != "transparent":
                return color
            # A scrollable frame sits in a canvas inside its own outer frame.
            widget = (
                widget.master.master.master
                if isinstance(widget, ctk.CTkScrollableFrame)
                else widget.master
            )
            continue
        try:
            return str(widget.cget("bg"))
        except Exception:  # noqa: BLE001 -- unknown containers fall back like CTk does.
            break
    return SURFACE


class _CtkPlumbing(CTkAppearanceModeBaseClass, CTkScalingBaseClass):
    """Appearance and DPI callbacks plus CTk-style logical grid padding."""

    # Listed before the tkinter base so grid() and destroy() resolve here.
    _grid_options: dict[str, Any]

    def _init_plumbing(self) -> None:
        self._grid_options = {}
        CTkAppearanceModeBaseClass.__init__(self)
        CTkScalingBaseClass.__init__(self, scaling_type="widget")

    def grid(self, cnf: Mapping[str, Any] | None = None, **kwargs: Any) -> None:
        # Padding is logical like a CTk widget's; the merged options are kept so
        # a DPI change can rescale them and grid() can restore after grid_remove().
        self._grid_options.update(cnf or {}, **kwargs)
        tkinter.Grid.grid_configure(self, **self._apply_argument_scaling(self._grid_options))

    grid_configure = grid

    def grid_forget(self) -> None:
        self._grid_options = {}
        tkinter.Grid.grid_forget(self)

    def _set_scaling(self, new_widget_scaling: float, new_window_scaling: float) -> None:
        CTkScalingBaseClass._set_scaling(self, new_widget_scaling, new_window_scaling)
        # A removed widget picks up the new padding when grid() shows it again.
        if self._grid_options and self.winfo_manager() == "grid":
            tkinter.Grid.grid_configure(self, **self._apply_argument_scaling(self._grid_options))
        self._refresh_scaling()

    def _set_appearance_mode(self, mode_string: str) -> None:
        CTkAppearanceModeBaseClass._set_appearance_mode(self, mode_string)
        self._refresh_colors()

    def _refresh_scaling(self) -> None:
        raise NotImplementedError

    def _refresh_colors(self) -> None:
        raise NotImplementedError

    def _release(self) -> None:
        """Drop external callbacks; subclasses extend this."""

    def destroy(self) -> None:
        CTkAppearanceModeBaseClass.destroy(self)
        CTkScalingBaseClass.destroy(self)
        self._release()
        tkinter.BaseWidget.destroy(self)


def _linespace(widget: Any, font: object) -> int:
    return int(widget.tk.call("font", "metrics", font, "-displayof", str(widget), "-linespace"))


class PlainLabel(_CtkPlumbing, tkinter.Label):
    """A transparent CTkLabel look-alike built from one native window."""

    _OWN_OPTIONS = frozenset({"text_color", "font", "wraplength", "height", "bg_color"})

    def __init__(
        self,
        master: Any,
        *,
        text: str = "",
        height: int = 28,
        font: ctk.CTkFont | tuple[Any, ...] | None = None,
        text_color: Color | None = None,
        bg_color: Color | None = None,
        anchor: LabelAnchor = "center",
        justify: Justify = "center",
        wraplength: int = 0,
        inset: int = 0,
    ) -> None:
        tkinter.Label.__init__(
            self, master, text=text, anchor=anchor, justify=justify,
            borderwidth=0, highlightthickness=0, padx=0, pady=0, takefocus=0,
        )
        self._init_plumbing()
        self._text_color: Color = (
            ctk.ThemeManager.theme["CTkLabel"]["text_color"] if text_color is None else text_color
        )
        # An explicit background paints a band (an inverted title); otherwise blend in.
        self._bg_color = master_color(master) if bg_color is None else bg_color
        self._font = ctk.CTkFont() if font is None else font
        self._height = height
        self._wraplength = wraplength
        self._inset = inset
        self._pady = 0
        if isinstance(self._font, ctk.CTkFont):
            self._font.add_size_configure_callback(self._refresh_scaling)
        self._refresh_scaling()
        self._refresh_colors()

    def _refresh_scaling(self) -> None:
        tkinter.Label.configure(
            self, font=self._apply_font_scaling(self._font),
            wraplength=self._apply_widget_scaling(self._wraplength),
            padx=self._apply_widget_scaling(self._inset),
        )
        self._fit_height()

    def _fit_height(self) -> None:
        # CTkLabel centres text in a canvas at least ``height`` tall and grows
        # past it for wrapped text; equal internal padding reproduces both.
        # Tk computes a label's requested size synchronously on configure.
        natural = self.winfo_reqheight() - 2 * self._pady
        # Tk pads labels symmetrically, so an odd spare pixel rounds up to keep
        # at least the minimum height.
        spare = self._apply_widget_scaling(self._height) - natural
        pady = max(0, (spare + 1) // 2)
        if pady != self._pady:
            tkinter.Label.configure(self, pady=pady)
            self._pady = pady

    def _refresh_colors(self) -> None:
        tkinter.Label.configure(
            self,
            fg=self._apply_appearance_mode(self._text_color),
            bg=self._apply_appearance_mode(self._bg_color),
        )

    def configure(  # type: ignore[override]
        self, cnf: Mapping[str, Any] | None = None, **kwargs: Any,
    ) -> Any:
        """Accept CTkLabel option names alongside plain tkinter ones."""

        options = {**(cnf or {}), **kwargs}
        if not options:
            return tkinter.Label.configure(self)
        own = {name: options.pop(name) for name in self._OWN_OPTIONS & options.keys()}
        if options:
            tkinter.Label.configure(self, **options)
            if "text" in options and not own.keys() & {"font", "height", "wraplength"}:
                self._fit_height()
        if "font" in own and isinstance(self._font, ctk.CTkFont):
            self._font.remove_size_configure_callback(self._refresh_scaling)
        self._font = own.get("font", self._font)
        if "font" in own and isinstance(self._font, ctk.CTkFont):
            self._font.add_size_configure_callback(self._refresh_scaling)
        self._height = own.get("height", self._height)
        self._wraplength = own.get("wraplength", self._wraplength)
        if own.keys() & {"font", "height", "wraplength"}:
            self._refresh_scaling()
        if own.keys() & {"text_color", "bg_color"}:
            self._text_color = own.get("text_color", self._text_color)
            self._bg_color = own.get("bg_color", self._bg_color)
            self._refresh_colors()
        return None

    config = configure  # type: ignore[assignment]

    def cget(self, key: str) -> Any:
        if key == "text_color":
            return self._text_color
        if key == "bg_color":
            return self._bg_color
        if key == "font":
            return self._font
        if key == "height":
            return self._height
        if key == "wraplength":
            return self._wraplength
        return tkinter.Label.cget(self, key)

    def _release(self) -> None:
        if isinstance(self._font, ctk.CTkFont):
            self._font.remove_size_configure_callback(self._refresh_scaling)


@dataclass(frozen=True)
class TextStyle:
    """Font and colours for a run of RichText; sizes are logical pixels."""

    size: int
    color: Color | None = None
    bold: bool = False
    underline: bool = False
    background: Color | None = None


class RichText(_CtkPlumbing, tkinter.Text):
    """Read-only styled text on one native window, following CTk colours and scaling.

    Styles become tags whose fonts and colours are re-applied on DPI and
    light/dark changes; callers lay out paragraphs with ordinary text tags.
    """

    def __init__(
        self,
        master: Any,
        *,
        base_size: int | None = None,
        on_rescale: Callable[[], None] | None = None,
    ) -> None:
        tkinter.Text.__init__(
            self, master, width=1, height=1, wrap="word", borderwidth=0,
            highlightthickness=0, padx=0, pady=0, takefocus=0, state="disabled",
            undo=False,
        )
        self._init_plumbing()
        self._bg_color = master_color(master)
        self._text_color: Color = ctk.ThemeManager.theme["CTkLabel"]["text_color"]
        self._family = ctk.ThemeManager.theme["CTkFont"]["family"]
        self._base_size = base_size or ctk.ThemeManager.theme["CTkFont"]["size"]
        self._styles: dict[TextStyle, str] = {}
        self._on_rescale = on_rescale
        self._refresh_scaling()
        self._refresh_colors()

    def style(self, style: TextStyle) -> str:
        """Return the tag drawing ``style``, creating it on first use."""

        tag = self._styles.get(style)
        if tag is None:
            tag = f"style{len(self._styles)}"
            self._styles[style] = tag
            self._apply_style(tag, style, fonts=True, colors=True)
        return tag

    def font(self, size: int, *, bold: bool = False, underline: bool = False) -> tuple[Any, ...]:
        """Return the scaled Tk font description for a logical size."""

        weight = "bold" if bold else "normal"
        return (
            self._family,
            round(-abs(size) * self._get_widget_scaling()),
            f"{weight} roman {'underline' if underline else ''}".rstrip(),
        )

    def linespace(self, size: int, *, bold: bool = False) -> int:
        return _linespace(self, self.font(size, bold=bold))

    def measure(self, text: str, size: int, *, bold: bool = False) -> int:
        return int(self.tk.call(
            "font", "measure", self.font(size, bold=bold), "-displayof", str(self), text,
        ))

    def content_height(self) -> int:
        """Pixel height of all display lines at the widget's current width."""

        # Callers keep content free of a trailing newline, so "end" adds no
        # empty line; "update" forces line metrics for the current width.
        # tkinter returns a bare int or a 1-tuple depending on option count.
        result: Any = self.count("1.0", "end", "update", "ypixels")
        if isinstance(result, tuple):
            result = result[0]
        return int(result or 0)

    def replace_content(self, write: Callable[[], None]) -> None:
        """Run ``write`` against empty, temporarily editable content."""

        tkinter.Text.configure(self, state="normal")
        try:
            self.delete("1.0", "end")
            write()
        finally:
            tkinter.Text.configure(self, state="disabled")

    def _apply_style(self, tag: str, style: TextStyle, *, fonts: bool, colors: bool) -> None:
        options: dict[str, Any] = {}
        if fonts:
            options["font"] = self.font(style.size, bold=style.bold, underline=style.underline)
        if colors:
            if style.color is not None:
                options["foreground"] = self._apply_appearance_mode(style.color)
            if style.background is not None:
                options["background"] = self._apply_appearance_mode(style.background)
        if options:
            self.tag_configure(tag, **options)

    def _refresh_scaling(self) -> None:
        tkinter.Text.configure(self, font=self.font(self._base_size))
        for style, tag in self._styles.items():
            self._apply_style(tag, style, fonts=True, colors=False)
        if self._on_rescale is not None:
            self._on_rescale()

    def _refresh_colors(self) -> None:
        tkinter.Text.configure(
            self,
            bg=self._apply_appearance_mode(self._bg_color),
            fg=self._apply_appearance_mode(self._text_color),
        )
        for style, tag in self._styles.items():
            self._apply_style(tag, style, fonts=False, colors=True)


@dataclass(frozen=True)
class TableColumn:
    """Size columns by their contents, or give each a share of the available width."""

    # Raw pixels, like the Tk grid ``minsize`` this replaces: content width
    # already follows display scaling, so the floor deliberately does not.
    min_width: int = 0
    # Logical (left, right) padding around cell text, or around a rule.
    pad: tuple[int, int] = (8, 8)
    rule: bool = False  # a separator column holding a vertical rule
    weight: int = 0


@dataclass(frozen=True)
class TableCell:
    column: int
    text: str = ""
    key: Hashable | None = None  # set to update the text later
    span: int = 1
    anchor: Anchor = "e"
    style: CellStyle = "body"


@dataclass(frozen=True)
class TableRow:
    cells: tuple[TableCell, ...] = ()
    height: int = 20  # logical minimum content height
    pady: tuple[int, int] = (1, 1)
    rule: bool = False  # a horizontal rule across the table instead of cells
    key: Hashable | None = None  # set to toggle visibility later
    visible: bool = True
    band: bool = False  # a faint fill behind the whole row, its padding included


@dataclass(frozen=True)
class _PlacedCell:
    item: int
    row: int
    cell: TableCell


class CanvasTable(_CtkPlumbing, tkinter.Canvas):
    """A text table with aligned columns and rules, drawn on one native window."""

    def __init__(
        self,
        master: Any,
        *,
        columns: Sequence[TableColumn],
        rows: Sequence[TableRow],
        vertical_rule_rows: tuple[int, int] | None = None,
        rule_width: int = 2,
        rule_inset: int = 10,
        text_color: Color | None = None,
        muted_color: Color = MUTED_TEXT_COLOR,
        rule_color: Color = RULE_COLOR,
        horizontal_rule_width: float | None = None,
        horizontal_rule_color: Color | None = None,
        band_color: Color | None = None,
    ) -> None:
        tkinter.Canvas.__init__(
            self, master, width=1, height=1, borderwidth=0, highlightthickness=0, takefocus=0,
        )
        self._init_plumbing()
        self._columns = tuple(columns)
        self._total_weight = sum(column.weight for column in columns)
        self._fitted: dict[int, int] = {}
        if self._total_weight:
            self.bind("<Configure>", lambda _event: self._relayout())
        self._rows = tuple(rows)
        self._vertical_rule_rows = vertical_rule_rows
        self._rule_width = rule_width
        self._horizontal_rule_width = (
            rule_width if horizontal_rule_width is None else horizontal_rule_width
        )
        self._rule_inset = rule_inset
        text = ctk.ThemeManager.theme["CTkLabel"]["text_color"] if text_color is None else text_color
        self._colors: dict[str, Color] = {
            "body": text, "header": text, "muted": muted_color,
            "vertical_rule": rule_color, "horizontal_rule": horizontal_rule_color or rule_color,
        }
        if band_color is not None:
            self._colors["band"] = band_color
        self._bg_color = master_color(master)
        self._ctk_fonts = {"body": ctk.CTkFont(), "header": ctk.CTkFont(weight="bold")}
        self._fonts: dict[str, Any] = {}
        self._linespaces: dict[str, int] = {}
        self._row_visible = [row.visible for row in self._rows]
        self._row_index = {
            row.key: index for index, row in enumerate(self._rows) if row.key is not None
        }
        self._cells: list[_PlacedCell] = []
        self._items: dict[Hashable, int] = {}
        self._texts: dict[int, str] = {}
        self._styles: dict[int, CellStyle] = {}
        self._extents: dict[int, tuple[int, int]] = {}
        self._hrules: dict[int, int] = {}
        self._vrules: dict[int, int] = {}
        self._bands: dict[int, int] = {}
        self._geometry: tuple[tuple[int, ...], tuple[int, ...]] | None = None
        for index, row in enumerate(self._rows):
            state: Literal["normal", "hidden"] = "normal" if row.visible else "hidden"
            if row.band:
                # Created before the row's text and rules, so it lies beneath them.
                self._bands[index] = self.create_rectangle(
                    0, 0, 0, 0, width=0, outline="", tags=("band",), state=state,
                )
            if row.rule:
                self._hrules[index] = self.create_rectangle(
                    0, 0, 0, 0, width=0, outline="", tags=("rule", "horizontal_rule"), state=state,
                )
            for cell in row.cells:
                item = self.create_text(
                    0, 0, text=cell.text, anchor=cell.anchor, justify=_JUSTIFY[cell.anchor],
                    tags=(cell.style,), state=state,
                )
                self._cells.append(_PlacedCell(item, index, cell))
                self._texts[item] = cell.text
                self._styles[item] = cell.style
                if cell.key is not None:
                    self._items[cell.key] = item
        if vertical_rule_rows is not None:
            for index, column in enumerate(self._columns):
                if column.rule:
                    self._vrules[index] = self.create_rectangle(
                        0, 0, 0, 0, width=0, outline="", tags=("rule", "vertical_rule"),
                    )
        # Keep section dividers continuous across the lighter column rules.
        self.tag_raise("horizontal_rule")
        # Spanning cells claim width only after single cells have sized columns.
        self._cells.sort(key=lambda placed: placed.cell.span)
        self._refresh_scaling()
        self._refresh_colors()

    def text(self, key: Hashable) -> str:
        return self._texts[self._items[key]]

    def item(self, key: Hashable) -> int:
        """Return the canvas item drawing the keyed cell."""

        return self._items[key]

    def column_bounds(self, column: int) -> tuple[int, int]:
        """Return the current left and right pixel edges of ``column``."""

        assert self._geometry is not None
        widths = self._geometry[0]
        left = sum(widths[:column])
        return left, left + widths[column]

    def row_visible(self, key: Hashable) -> bool:
        return self._row_visible[self._row_index[key]]

    def set_texts(self, texts: Mapping[Hashable, str]) -> None:
        """Change only differing texts, then re-lay out once if any changed."""

        changed = False
        for key, text in texts.items():
            item = self._items[key]
            if self._texts[item] == text:
                continue
            self.itemconfigure(item, text=text)
            self._texts[item] = text
            self._measure(item)
            changed = True
        if changed:
            self._relayout()

    def set_row_visible(self, key: Hashable, visible: bool) -> None:
        index = self._row_index[key]
        if self._row_visible[index] == visible:
            return
        self._row_visible[index] = visible
        state: Literal["normal", "hidden"] = "normal" if visible else "hidden"
        for placed in self._cells:
            if placed.row == index:
                self.itemconfigure(placed.item, state=state)
        for shapes in (self._hrules, self._bands):
            if index in shapes:
                self.itemconfigure(shapes[index], state=state)
        self._relayout()

    def _refresh_scaling(self) -> None:
        for style, font in self._ctk_fonts.items():
            self._fonts[style] = self._apply_font_scaling(font)
            self._linespaces[style] = _linespace(self, self._fonts[style])
        self._fonts["muted"] = self._fonts["body"]
        self._linespaces["muted"] = self._linespaces["body"]
        for style in ("body", "header", "muted"):
            self.itemconfigure(style, font=self._fonts[style])
        self._fitted.clear()
        for item in self._texts:
            self._measure(item)
        self._geometry = None
        self._relayout()

    def _refresh_colors(self) -> None:
        tkinter.Canvas.configure(self, bg=self._apply_appearance_mode(self._bg_color))
        for tag, color in self._colors.items():
            self.itemconfigure(tag, fill=self._apply_appearance_mode(color))

    def _measure(self, item: int) -> None:
        # Font metrics work for hidden items too, unlike canvas bbox.
        style = self._styles[item]
        lines = self._texts[item].split("\n")
        width = max(
            int(self.tk.call("font", "measure", self._fonts[style], "-displayof", str(self), line))
            for line in lines
        )
        self._extents[item] = (width, self._linespaces[style] * len(lines))

    def _weighted_widths(self) -> list[int]:
        # Round cumulative edges so the final rule and bands reach the exact right edge.
        width = self.winfo_width()
        if width <= 1:
            width = self._apply_widget_scaling(self._total_weight)
        widths = []
        weight = left = 0
        for column in self._columns:
            weight += column.weight
            right = round(width * weight / self._total_weight)
            widths.append(right - left)
            left = right
        return widths

    def _fit_text(self, item: int, available: int) -> None:
        """Keep unusually large counts legible without widening their column."""
        font = self._fonts[self._styles[item]]
        size = abs(font[1])
        measured = self._extents[item][0]
        if measured > available:
            size = max(1, int(size * available / measured))
        if self._fitted.get(item, abs(font[1])) != size:
            self.itemconfigure(item, font=(font[0], -size, *font[2:]))
            self._fitted[item] = size

    def _relayout(self) -> None:
        """Size columns and rows from visible text, then move items if that changed."""

        scale = self._apply_widget_scaling
        rule = scale(self._rule_width)
        horizontal = max(1, round(scale(self._horizontal_rule_width)))
        widths = self._weighted_widths() if self._total_weight else [
            max(column.min_width, rule + scale(column.pad[0]) + scale(column.pad[1]))
            if column.rule else column.min_width
            for column in self._columns
        ]
        visible = [placed for placed in self._cells if self._row_visible[placed.row]]
        for placed in visible:
            first = placed.cell.column
            last = first + placed.cell.span - 1
            padding = scale(self._columns[first].pad[0]) + scale(self._columns[last].pad[1])
            available = sum(widths[first:last + 1]) - padding
            if self._total_weight:
                self._fit_text(placed.item, available)
            elif self._extents[placed.item][0] > available:
                widths[last] += self._extents[placed.item][0] - available
        contents = [horizontal if row.rule else scale(row.height) for row in self._rows]
        for placed in visible:
            contents[placed.row] = max(contents[placed.row], self._extents[placed.item][1])
        heights = [
            contents[index] + scale(row.pady[0]) + scale(row.pady[1])
            if self._row_visible[index] else 0
            for index, row in enumerate(self._rows)
        ]
        geometry = (tuple(widths), tuple(heights))
        if geometry == self._geometry:
            return
        self._geometry = geometry
        lefts = [sum(widths[:index]) for index in range(len(widths))]
        tops = [sum(heights[:index]) for index in range(len(heights))]
        total_width, total_height = sum(widths), sum(heights)
        for placed in visible:
            cell = placed.cell
            left = lefts[cell.column]
            last = cell.column + cell.span - 1
            right = lefts[last] + widths[last]
            x = (
                left + scale(self._columns[cell.column].pad[0]) if cell.anchor == "w"
                else right - scale(self._columns[last].pad[1]) if cell.anchor == "e"
                else (left + right) // 2
            )
            row = self._rows[placed.row]
            y = tops[placed.row] + scale(row.pady[0]) + contents[placed.row] // 2
            self.coords(placed.item, x, y)
        for index, item in self._bands.items():
            self.coords(item, 0, tops[index], total_width, tops[index] + heights[index])
        inset = scale(self._rule_inset)
        for index, item in self._hrules.items():
            y = tops[index] + scale(self._rows[index].pady[0])
            self.coords(item, inset, y, total_width - inset, y + horizontal)
        if self._vertical_rule_rows is not None:
            first_row, last_row = self._vertical_rule_rows
            top = tops[first_row] + inset
            bottom = tops[last_row] + heights[last_row] - inset
            for index, item in self._vrules.items():
                x = lefts[index] + (widths[index] - rule) // 2
                self.coords(item, x, top, x + rule, bottom)
        # A weighted table follows its parent's grid, never negotiating a wider one.
        tkinter.Canvas.configure(self, width=1 if self._total_weight else total_width,
                                 height=total_height)


__all__ = [
    "MUTED_TEXT_COLOR",
    "RULE_COLOR",
    "CanvasTable",
    "CellStyle",
    "PlainLabel",
    "RichText",
    "TableCell",
    "TableColumn",
    "TableRow",
    "TextStyle",
    "master_color",
]
