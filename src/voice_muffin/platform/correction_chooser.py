# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Platform-neutral contracts and geometry for the correction chooser."""

from __future__ import annotations

import math
import re
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, TypeAlias

from voice_muffin.context.model import Rect
from voice_muffin.core.config import LexiconChooserConfig
from voice_muffin.core.grid import GRID_ALPHABET, FontScaleMultipliers, pixel_font_scale
from voice_muffin.core.show_numbers import show_target_numbers
from voice_muffin.platform.caret_geometry import CaretAnchor
from voice_muffin.platform.correction_text import (
    build_utf16_index_map,
    expand_span_to_graphemes,
    grapheme_boundaries,
)

CHOOSER_ACKNOWLEDGEMENT_TIMEOUT_MS = 1000
# A second click on the same column-view alternative this soon after an
# accepted one is the rest of a double-click and is dropped (M132D C111).
CHOOSER_DOUBLE_CLICK_MS = 500
# The reason tag a row shows. `spelling` marks a catalog spelling variant
# (gray/grey): the same word written another way, not a different word.
# `sound-alike` marks a shipped close-sounding word (M200).
CorrectionSource: TypeAlias = Literal[
    "undo", "vocabulary", "learned", "homophone", "spelling", "sound-alike"
]
CORRECTION_SOURCES: frozenset[str] = frozenset(
    {"undo", "vocabulary", "learned", "homophone", "spelling", "sound-alike"}
)
CorrectionChooserAction: TypeAlias = Literal["show", "hide", "scroll", "stop", "notice", "update"]
NO_CORRECTION_CANDIDATES_NOTICE = "No correction alternatives found"
CorrectionChooserAckStatus: TypeAlias = Literal[
    "ready",
    "shown",
    "hidden",
    "stopped",
    "stale",
    "unavailable",
    "failed",
    "timeout",
]
# A prompt panel is "centered" in its work area rather than placed at the caret.
ChooserPlacementKind: TypeAlias = Literal["below", "above", "clamped", "centered"]


def numbered_labels(count: int) -> tuple[str, ...]:
    """The numbered list's labels: decimal strings of the Show number sequence.

    Labels are strings in both views, so one type carries a row number or a
    Grid symbol through offers, choices, events and devtools (C128).
    """
    return tuple(str(number) for number in show_target_numbers(count))


@dataclass(frozen=True)
class CorrectionChooserRow:
    """One exact candidate sentence and its explicit label mapping."""

    choice_index: int
    label: str
    text: str
    changed_span: tuple[int, int]
    source: CorrectionSource

    def __post_init__(self) -> None:
        if type(self.choice_index) is not int or self.choice_index < 0:
            raise ValueError("chooser row choice_index must be a non-negative integer")
        if not isinstance(self.label, str) or not self.label:
            raise ValueError("chooser row label must be a non-empty string")
        if not isinstance(self.text, str):
            raise TypeError("chooser row text must be a string")
        _validate_span(self.text, self.changed_span)
        if self.source not in CORRECTION_SOURCES:
            raise ValueError(f"unsupported chooser row source: {self.source!r}")


@dataclass(frozen=True)
class CorrectionChooserColumn:
    """One contested stretch of the column view's text and the rows stacked above it."""

    span: tuple[int, int]  # into CorrectionChooserColumnView.text
    rows: tuple[int, ...]  # choice indices, best first


@dataclass(frozen=True)
class CorrectionChooserColumnView:
    """The whole target text once, with each contested stretch as a column (M132D)."""

    text: str
    columns: tuple[CorrectionChooserColumn, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text:
            raise ValueError("chooser column view needs its text")
        if not isinstance(self.columns, tuple) or not self.columns or not all(
            isinstance(column, CorrectionChooserColumn) for column in self.columns
        ):
            raise ValueError("chooser column view needs a nonempty column tuple")
        previous_end = 0
        for column in self.columns:
            _validate_span(self.text, column.span)
            start, end = column.span
            if start == end or start < previous_end:
                raise ValueError("chooser columns must be nonempty, ordered and disjoint")
            previous_end = end
            if not isinstance(column.rows, tuple) or not column.rows or any(
                type(index) is not int or index < 0 for index in column.rows
            ):
                raise ValueError("chooser column rows must be a nonempty index tuple")


ChooserPanelStyle: TypeAlias = Literal["strong", "body", "dim"]


@dataclass(frozen=True)
class ChooserPanelSection:
    """A captioned block of a panel: a small label over styled lines of text."""

    label: str
    lines: tuple[tuple[ChooserPanelStyle, str], ...]


@dataclass(frozen=True)
class ChooserPanel:
    """A large prompt centred over a dimmed work area instead of a list near the caret.

    The snapshot's rows become its action tiles, in order: a row's text is
    what to say, `notes` holds one small line under each, and only tiles
    marked in `clickable` take clicks (a spoken-only action has no click
    form). A click on the dimmed area outside the panel cancels. An `alert`
    footer stands out: it answers something the user just said.
    """

    heading: str
    sections: tuple[ChooserPanelSection, ...]
    actions_label: str
    notes: tuple[str, ...]
    clickable: tuple[bool, ...]
    footer: str
    alert: bool = False

    def __post_init__(self) -> None:
        if not self.heading or not isinstance(self.sections, tuple) or not all(
            isinstance(section, ChooserPanelSection) for section in self.sections
        ):
            raise ValueError("chooser panel needs a heading and a section tuple")
        if len(self.notes) != len(self.clickable):
            raise ValueError("chooser panel notes and clickable marks must pair up")


@dataclass(frozen=True)
class CorrectionChooserSnapshot:
    """Replace-only chooser offer at a strictly increasing renderer epoch.

    With `column_view` the rows are the columns' alternatives, each row's text
    its whole column after that one edit (C93), and `picks` the picked rows;
    a pick change is redrawn in place through `update`, never a new snapshot.
    """

    epoch: int
    anchor: CaretAnchor
    rows: tuple[CorrectionChooserRow, ...]
    show_sources: bool = True
    column_view: CorrectionChooserColumnView | None = None
    picks: tuple[int, ...] = ()
    panel: ChooserPanel | None = None

    def __post_init__(self) -> None:
        if type(self.epoch) is not int or self.epoch <= 0:
            raise ValueError("chooser snapshot epoch must be a positive integer")
        if not isinstance(self.anchor, CaretAnchor):
            raise TypeError("chooser snapshot anchor must be a CaretAnchor")
        if not isinstance(self.rows, tuple) or not self.rows:
            raise ValueError("chooser snapshot rows must be a nonempty tuple")
        if not all(isinstance(row, CorrectionChooserRow) for row in self.rows):
            raise TypeError("chooser snapshot rows must contain CorrectionChooserRow values")
        indices = tuple(row.choice_index for row in self.rows)
        if indices != tuple(range(len(self.rows))):
            raise ValueError("chooser row choice indices must match their offered positions")
        labels = tuple(row.label for row in self.rows)
        if len(set(labels)) != len(labels):
            raise ValueError("chooser row labels must be unique")
        view = self.column_view
        if self.panel is not None:
            if view is not None:
                raise ValueError("a chooser panel cannot also be a column view")
            if len(self.panel.notes) != len(self.rows):
                raise ValueError("a chooser panel needs one note per row")
        if view is None:
            if self.picks:
                raise ValueError("only the column view carries picks")
            if labels != numbered_labels(len(self.rows)):
                raise ValueError("chooser row labels must use the stable Show number sequence")
            return
        if not isinstance(view, CorrectionChooserColumnView):
            raise TypeError("chooser column view must be a CorrectionChooserColumnView")
        if [index for column in view.columns for index in column.rows] != list(range(len(self.rows))):
            raise ValueError("every chooser row must sit in exactly one column, in column order")
        # Labels run through the Grid alphabet column by column, best row first (C94).
        if labels != tuple(GRID_ALPHABET[:len(self.rows)]):
            raise ValueError("column-view labels must follow the Grid alphabet")
        validate_chooser_picks(view, self.picks)


@dataclass(frozen=True)
class CorrectionChooserPicks:
    """The picked rows of the open column view, redrawn in place (C112)."""

    epoch: int
    picks: tuple[int, ...]

    def __post_init__(self) -> None:
        if type(self.epoch) is not int or self.epoch <= 0:
            raise ValueError("chooser picks epoch must be a positive integer")
        if not isinstance(self.picks, tuple) or any(
            type(index) is not int or index < 0 for index in self.picks
        ):
            raise ValueError("chooser picks must be a tuple of row indices")


def validate_chooser_picks(view: CorrectionChooserColumnView, picks: tuple[int, ...]) -> None:
    """Picks are listed rows, at most one per column."""
    column_of = {index: number for number, column in enumerate(view.columns) for index in column.rows}
    if not isinstance(picks, tuple) or any(index not in column_of for index in picks):
        raise ValueError("chooser picks must name listed rows")
    if len({column_of[index] for index in picks}) != len(picks):
        raise ValueError("chooser picks allow at most one row per column")


@dataclass(frozen=True)
class CorrectionChooserChoice:
    epoch: int
    choice_index: int
    label: str
    window_handle: int
    screen_point: tuple[int, int]
    input_timestamp_ms: int
    # The column view's Done button is a hit target of its own (C130); it
    # names no row, so it carries index 0 and no label.
    target: Literal["row", "done"] = "row"

    def __post_init__(self) -> None:
        for name in ("epoch", "window_handle"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"chooser choice {name} must be a positive integer")
        if self.target == "done":
            if self.label != "" or self.choice_index != 0:
                raise ValueError("a done choice carries no row or label")
        elif self.target != "row":
            raise ValueError(f"unsupported chooser choice target: {self.target!r}")
        elif not isinstance(self.label, str) or not self.label:
            raise ValueError("chooser choice label must be a non-empty string")
        if type(self.choice_index) is not int or self.choice_index < 0:
            raise ValueError("chooser choice index must be non-negative")
        if (
            not isinstance(self.screen_point, tuple)
            or len(self.screen_point) != 2
            or any(type(value) is not int for value in self.screen_point)
        ):
            raise TypeError("chooser choice screen_point must be an integer pair")
        if type(self.input_timestamp_ms) is not int or self.input_timestamp_ms < 0:
            raise ValueError("chooser choice input timestamp must be non-negative")


@dataclass(frozen=True)
class CorrectionChooserInputObservation:
    # `ignored_up`: a column-view release on no target, or away from its press;
    # the open chooser stays open (C139). The one-shot list reports `cancelled`.
    kind: Literal["down", "accepted_up", "cancelled", "ignored_up", "scroll_up", "wheel"]
    epoch: int
    window_handle: int
    screen_point: tuple[int, int]
    input_timestamp_ms: int

    def __post_init__(self) -> None:
        if self.kind not in {"down", "accepted_up", "cancelled", "ignored_up", "scroll_up", "wheel"}:
            raise ValueError("invalid chooser input observation")
        if self.epoch <= 0 or self.window_handle <= 0 or self.input_timestamp_ms < 0:
            raise ValueError("invalid chooser input identity")


@dataclass(frozen=True)
class CorrectionChooserTextLayout:
    """Serializable offset evidence for one shaped chooser row."""

    epoch: int
    choice_index: int
    text: str
    changed_span: tuple[int, int]
    display_span: tuple[int, int]
    line_spans: tuple[tuple[int, int, int, int], ...]
    grapheme_boundaries: tuple[int, ...]
    deletion_marker_adjusted: bool = False
    text_stack: Literal["uniscribe"] = "uniscribe"
    native_errors: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if type(self.epoch) is not int or self.epoch <= 0:
            raise ValueError("chooser text layout epoch must be positive")
        if type(self.choice_index) is not int or self.choice_index < 0:
            raise ValueError("chooser text layout choice index must be non-negative")
        _validate_span(self.text, self.changed_span)
        _validate_span(self.text, self.display_span)
        if self.text_stack != "uniscribe":
            raise ValueError("chooser text layout must identify the Uniscribe stack")
        expected_display_span = expand_span_to_graphemes(self.text, self.changed_span)
        if self.display_span != expected_display_span:
            raise ValueError("chooser display span must follow grapheme boundaries")
        expected_deletion_adjustment = (
            self.changed_span[0] == self.changed_span[1]
            and self.display_span != self.changed_span
        )
        if type(self.deletion_marker_adjusted) is not bool:
            raise TypeError("chooser deletion-marker adjustment must be a boolean")
        if self.deletion_marker_adjusted != expected_deletion_adjustment:
            raise ValueError("chooser deletion-marker evidence does not match its spans")
        if self.grapheme_boundaries != grapheme_boundaries(self.text):
            raise ValueError("chooser text layout grapheme boundaries do not match text")
        if not isinstance(self.line_spans, tuple) or not self.line_spans:
            raise ValueError("chooser text layout requires complete line-span evidence")
        if not isinstance(self.native_errors, tuple) or not all(
            isinstance(error, str) for error in self.native_errors
        ):
            raise TypeError("chooser native errors must be a text tuple")
        mapping = build_utf16_index_map(self.text)
        previous_end = 0
        for line in self.line_spans:
            if not isinstance(line, tuple) or len(line) != 4:
                raise TypeError("chooser line spans must contain four offsets")
            py_start, py_end, utf16_start, utf16_end = line
            if py_start != previous_end or not py_start <= py_end:
                raise ValueError("chooser line spans must be ordered and contiguous")
            if mapping.to_utf16(py_start) != utf16_start:
                raise ValueError("chooser line UTF-16 start does not match Python start")
            if mapping.to_utf16(py_end) != utf16_end:
                raise ValueError("chooser line UTF-16 end does not match Python end")
            previous_end = py_end
        if self.line_spans and previous_end != len(self.text):
            raise ValueError("chooser line spans must retain the complete row text")


# ---------------------------------------------------------------------------
# Column view layout (M132D). Pure, so every platform tests it with a fake
# measure; the Windows painter only draws what it returns.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ColumnLayoutPiece:
    """Anchor text placed on one line: a run of text between columns, or one column's slot."""

    kind: Literal["text", "slot"]
    span: tuple[int, int]  # into the view text
    rect: Rect  # content coordinates; a slot is as wide as its widest alternative
    lines: tuple[tuple[int, int], ...]  # wrapped spans into the view text, one per text line
    column: int | None = None


@dataclass(frozen=True)
class ColumnLayoutAlternative:
    """One row stacked above its column; its rectangle is its hit target."""

    choice_index: int
    column: int
    rect: Rect  # content coordinates, the slot's full width
    label_width: int
    text_x: int  # content x where the row's text starts, after its label
    lines: tuple[tuple[int, int], ...]  # wrapped spans into the row's text


@dataclass(frozen=True)
class ColumnLayoutLine:
    top: int  # top of the band of alternatives above the line's text
    band_height: int
    text_top: int
    text_height: int


@dataclass(frozen=True)
class ColumnLayout:
    content_width: int
    content_height: int
    line_height: int
    lines: tuple[ColumnLayoutLine, ...]
    pieces: tuple[ColumnLayoutPiece, ...]
    alternatives: tuple[ColumnLayoutAlternative, ...]  # by choice index
    # Room kept clear on both sides of every slot, so a column's band reaches
    # that far past it; two neighbouring slots' bands meet exactly.
    slot_margin: int = 0


ColumnMeasure: TypeAlias = Callable[[str], int]
# Grapheme-safe line spans of a text at a width; never drops a suffix.
ColumnWrap: TypeAlias = Callable[[str, int], tuple[tuple[int, int], ...]]


def layout_column_view(
    view: CorrectionChooserColumnView,
    rows: Sequence[CorrectionChooserRow],
    measure: ColumnMeasure,
    wrap: ColumnWrap,
    *,
    content_width: int,
    line_height: int,
    alternative_gap: int,
    label_gap: int,
    label_padding: int = 0,
    slot_margin: int = 0,
) -> ColumnLayout:
    """Lay the text out as words and column slots, each column's alternatives stacked above it.

    Lines fill greedily. A slot is as wide as its text or its widest
    alternative and never splits; one wider than the content takes a line of
    its own and wraps inside itself, as do its alternatives. Each line
    reserves a band as tall as its tallest stack; a line with no column has
    none. Nothing is truncated (C104-C106). With a `slot_margin`, a slot's
    band reaches that far past it on both sides, even at a line's edge, and
    the next word starts as far again beyond the band's edge; two
    neighbouring slots' bands meet, so they share one edge.
    """
    for name, value in (("content_width", content_width), ("line_height", line_height)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"column layout {name} must be a positive integer")
    for name, value in (
        ("alternative_gap", alternative_gap), ("label_gap", label_gap), ("label_padding", label_padding),
        ("slot_margin", slot_margin),
    ):
        if type(value) is not int or value < 0:
            raise ValueError(f"column layout {name} must be a non-negative integer")
    if any(row.choice_index != index for index, row in enumerate(rows)):
        raise ValueError("column layout rows must be indexed by choice")
    text = view.text

    def width_of(value: str) -> int:
        return max(0, measure(value)) if value else 0

    def label_box(index: int) -> int:
        return width_of(rows[index].label) + 2 * label_padding

    # Atoms in text order: words of the text between columns, and one slot per column.
    atoms: list[tuple[Literal["text", "slot"], int, int, int | None]] = []

    def words(start: int, end: int) -> None:
        atoms.extend(("text", start + match.start(), start + match.end(), None)
                     for match in re.finditer(r"\S+", text[start:end]))

    cursor = 0
    for number, column in enumerate(view.columns):
        words(cursor, column.span[0])
        atoms.append(("slot", column.span[0], column.span[1], number))
        cursor = column.span[1]
    words(cursor, len(text))

    space = width_of(" ")
    if slot_margin:
        # A band edge stands in for the word space, so it gets at least half a space each side.
        slot_margin = max(slot_margin, (space + 1) // 2)
    Placed = tuple[tuple[Literal["text", "slot"], int, int, int | None], int, int, tuple[tuple[int, int], ...]]
    placed_lines: list[list[Placed]] = [[]]
    heights: list[int] = [line_height]
    x = 0
    previous_end = 0
    previous_kind: Literal["text", "slot"] | None = None  # the line's last atom
    # The widest a slot can be and still keep its margins inside the content.
    slot_room = max(1, content_width - 2 * slot_margin)
    for atom in atoms:
        kind, start, end, column_number = atom
        separator = text[previous_end:start]
        previous_end = end
        margin = slot_margin if kind == "slot" else 0
        if kind == "slot":
            assert column_number is not None
            natural = max(width_of(text[start:end]), *(
                label_box(index) + label_gap + width_of(rows[index].text)
                for index in view.columns[column_number].rows
            ))
        else:
            natural = width_of(text[start:end])
        natural = max(1, natural)
        room = slot_room if kind == "slot" else content_width
        if natural > room:
            # Too wide for any line: a line of its own, wrapped inside itself (C106).
            if placed_lines[-1]:
                placed_lines.append([])
                heights.append(line_height)
            spans = tuple((start + a, start + b) for a, b in wrap(text[start:end], room))
            placed_lines[-1].append((atom, margin, room, spans))
            heights[-1] = line_height * max(1, len(spans))
            placed_lines.append([])
            heights.append(line_height)
            x, previous_kind = 0, None
            continue
        if not placed_lines[-1]:
            gap = margin
        elif slot_margin and (kind == "slot" or previous_kind == "slot"):
            gap = 2 * slot_margin  # one margin each side of a band edge
        else:
            gap = space * len(separator) if separator else 0
        if placed_lines[-1] and x + gap + natural + margin > content_width:
            placed_lines.append([])
            heights.append(line_height)
            x, gap = 0, margin
        placed_lines[-1].append((atom, x + gap, natural, ((start, end),)))
        x += gap + natural
        previous_kind = kind
    if not placed_lines[-1] and len(placed_lines) > 1:
        placed_lines.pop()
        heights.pop()

    def alternative_lines(index: int, width: int) -> tuple[tuple[int, int], ...]:
        value = rows[index].text
        area = max(1, width - label_box(index) - label_gap)
        if width_of(value) <= area:
            return ((0, len(value)),)
        return wrap(value, area)

    lines: list[ColumnLayoutLine] = []
    pieces: list[ColumnLayoutPiece] = []
    alternatives: list[ColumnLayoutAlternative] = []
    y = 0
    for placed, text_height in zip(placed_lines, heights, strict=True):
        stacks = [
            (column_number, slot_x, slot_width,
             [(index, alternative_lines(index, slot_width)) for index in view.columns[column_number].rows])
            for (kind, _start, _end, column_number), slot_x, slot_width, _spans in placed
            if kind == "slot" and column_number is not None
        ]
        # A stack is its alternatives with a gap above each, including one over the text.
        band = max((sum(len(spans) * line_height + alternative_gap for _index, spans in stack)
                    for *_slot, stack in stacks), default=0)
        text_top = y + band
        lines.append(ColumnLayoutLine(y, band, text_top, text_height))
        # Neighbouring words on a line are one piece, drawn as one run.
        run: list[int] | None = None  # start, end, x, right edge
        for (kind, start, end, column_number), left, width, spans in placed:
            if kind == "text" and len(spans) == 1:
                if run is None:
                    run = [start, end, left, left + width]
                else:
                    run[1], run[3] = end, left + width
                continue
            if run is not None:
                pieces.append(_text_run(run, text_top, text_height))
                run = None
            pieces.append(ColumnLayoutPiece(
                kind, (start, end), Rect(left, text_top, width, text_height), spans,
                column_number if kind == "slot" else None,
            ))
        if run is not None:
            pieces.append(_text_run(run, text_top, text_height))
        for column_number, slot_x, slot_width, stack in stacks:
            bottom = text_top - alternative_gap
            for index, spans in stack:  # best nearest the word
                height = max(1, len(spans)) * line_height
                box = label_box(index)
                alternatives.append(ColumnLayoutAlternative(
                    index, column_number, Rect(slot_x, bottom - height, slot_width, height),
                    box, slot_x + box + label_gap, spans,
                ))
                bottom -= height + alternative_gap
        y = text_top + text_height + alternative_gap
    return ColumnLayout(
        content_width, max(1, y - alternative_gap), line_height, tuple(lines), tuple(pieces),
        tuple(sorted(alternatives, key=lambda value: value.choice_index)), slot_margin,
    )


# Text roles of a prompt panel; the renderer gives each a face, size and colour.
PanelTextRole: TypeAlias = Literal[
    "heading", "label", "strong", "body", "dim", "tile", "note", "footer",
]
# Measures text in a role: its size on one line, or wrapped to a width.
PanelMeasure: TypeAlias = Callable[[PanelTextRole, str, "int | None"], tuple[int, int]]


@dataclass(frozen=True)
class PanelText:
    role: PanelTextRole
    text: str
    rect: Rect  # panel-local
    wrapped: bool
    centered: bool = False


@dataclass(frozen=True)
class PanelLayout:
    """Panel-local geometry of a prompt panel; the tiles are its only targets."""

    width: int
    height: int
    heading_band: Rect
    footer_band: Rect
    rules: tuple[Rect, ...]
    texts: tuple[PanelText, ...]
    tiles: tuple[tuple[int, Rect], ...]  # row index, tile


def layout_chooser_panel(
    panel: ChooserPanel,
    tile_texts: Sequence[str],
    measure: PanelMeasure,
    *,
    width: int,
    scale: Callable[[int], int],
) -> PanelLayout:
    """Stack a panel: a heading band, captioned sections between rules, the
    action tiles under their caption (wrapping onto more rows if needed), and a
    footer band. `scale` turns design units into pixels.
    """
    if type(width) is not int or width <= 0:
        raise ValueError("chooser panel width must be a positive integer")
    if len(tile_texts) != len(panel.notes):
        raise ValueError("chooser panel needs one tile text per note")
    pad = scale(24)
    inner = max(1, width - 2 * pad)
    texts: list[PanelText] = []
    rules: list[Rect] = []

    def place(role: PanelTextRole, text: str, y: int) -> int:
        """Wrap `text` across the inner width at `y`; returns its height."""
        _width, height = measure(role, text, inner)
        texts.append(PanelText(role, text, Rect(pad, y, inner, max(1, height)), True))
        return max(1, height)

    band_pad = scale(14)
    _width, heading_height = measure("heading", panel.heading, inner)
    heading_band = Rect(0, 0, width, max(1, heading_height) + 2 * band_pad)
    texts.append(PanelText(
        "heading", panel.heading, Rect(pad, band_pad, inner, max(1, heading_height)), True,
    ))
    y = heading_band.height + scale(20)
    for number, section in enumerate(panel.sections):
        if number:
            rules.append(Rect(pad, y, inner, max(1, scale(1))))
            y += scale(16)
        y += place("label", section.label.upper(), y) + scale(6)
        for role, line in section.lines:
            y += place(role, line, y) + scale(2)
        y += scale(14)
    if panel.sections:
        rules.append(Rect(pad, y, inner, max(1, scale(1))))
        y += scale(16)
    y += place("label", panel.actions_label.upper(), y) + scale(8)
    tile_pad_x, tile_pad_y, gap = scale(16), scale(8), scale(12)
    sizes = [
        (measure("tile", text, None), measure("note", note, None))
        for text, note in zip(tile_texts, panel.notes, strict=True)
    ]
    tile_height = max(
        (said[1] + note[1] + 2 * tile_pad_y + scale(2) for said, note in sizes), default=0,
    )
    tiles: list[tuple[int, Rect]] = []
    x = pad
    for index, ((said, note), text, note_text) in enumerate(
        zip(sizes, tile_texts, panel.notes, strict=True)
    ):
        tile_width = min(inner, max(said[0], note[0]) + 2 * tile_pad_x)
        if x > pad and x + tile_width > pad + inner:
            # The next row of tiles.
            x, y = pad, y + tile_height + gap
        tile = Rect(x, y, tile_width, tile_height)
        tiles.append((index, tile))
        texts.append(PanelText("tile", text, Rect(
            x + tile_pad_x, y + tile_pad_y, tile_width - 2 * tile_pad_x, said[1],
        ), False))
        texts.append(PanelText("note", note_text, Rect(
            x + tile_pad_x, y + tile_pad_y + said[1] + scale(2), tile_width - 2 * tile_pad_x, note[1],
        ), False))
        x += tile_width + gap
    if tiles:
        y += tile_height
    y += scale(24)
    _width, footer_text_height = measure("footer", panel.footer, inner)
    footer_band = Rect(0, y, width, max(1, footer_text_height) + 2 * scale(10))
    texts.append(PanelText("footer", panel.footer, Rect(
        pad, y + scale(10), inner, max(1, footer_text_height),
    ), True, centered=True))
    return PanelLayout(
        width, footer_band.y + footer_band.height, heading_band, footer_band,
        tuple(rules), tuple(texts), tuple(tiles),
    )


def _text_run(run: list[int], top: int, height: int) -> ColumnLayoutPiece:
    start, end, left, right = run
    return ColumnLayoutPiece("text", (start, end), Rect(left, top, max(1, right - left), height), ((start, end),))


def column_hit_rects(
    layout: ColumnLayout, *, origin: tuple[int, int], viewport_top: int, viewport_height: int,
) -> tuple[tuple[int, Rect], ...]:
    """Each alternative's visible part in popup coordinates; anchor text and gaps hit nothing (C110)."""
    origin_x, origin_y = origin
    rects: list[tuple[int, Rect]] = []
    for alternative in layout.alternatives:
        top = origin_y + alternative.rect.y - viewport_top
        visible_top = max(top, origin_y)
        visible_bottom = min(top + alternative.rect.height, origin_y + viewport_height)
        if visible_bottom > visible_top:
            rects.append((alternative.choice_index, Rect(
                origin_x + alternative.rect.x, visible_top, alternative.rect.width,
                visible_bottom - visible_top,
            )))
    return tuple(rects)


@dataclass(frozen=True)
class ColumnPopupSize:
    """The column view popup's height and where its scrolled content sits inside it."""

    height: int
    content_origin_y: int  # popup-local top of the content viewport
    viewport_height: int
    overflow: bool  # the content scrolls, between the two scroll controls


def size_column_popup(
    content_height: int, *, max_height: int, vertical_margin: int, scroll_height: int, footer_height: int,
) -> ColumnPopupSize:
    """Fit the column view's content, margins and Done footer under `max_height`, scrolling only on overflow."""
    for name, value in (("content_height", content_height), ("max_height", max_height)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"column popup {name} must be a positive integer")
    for name, value in (
        ("vertical_margin", vertical_margin), ("scroll_height", scroll_height), ("footer_height", footer_height),
    ):
        if type(value) is not int or value < 0:
            raise ValueError(f"column popup {name} must be a non-negative integer")
    overflow = content_height + 2 * vertical_margin + footer_height > max_height
    controls = 2 * scroll_height if overflow else 0
    height = min(max_height, content_height + 2 * vertical_margin + controls + footer_height)
    # Done sits in a footer outside the scrolled content, reachable at any offset (C109).
    viewport_height = max(1, height - 2 * vertical_margin - controls - footer_height)
    return ColumnPopupSize(
        height, vertical_margin + (scroll_height if overflow else 0), viewport_height, overflow,
    )


@dataclass(frozen=True)
class CorrectionChooserColumnLayout:
    """Serializable geometry of one painted column view (V43)."""

    epoch: int
    text: str
    layout: ColumnLayout
    # Popup-local position of content (0, 0) before scrolling, and the scroll.
    origin: tuple[int, int]
    scroll_position: int
    picks: tuple[int, ...]
    done_rect: Rect | None  # popup-local

    def __post_init__(self) -> None:
        if type(self.epoch) is not int or self.epoch <= 0:
            raise ValueError("chooser column layout epoch must be positive")
        if not isinstance(self.layout, ColumnLayout):
            raise TypeError("chooser column layout must carry a ColumnLayout")
        if self.done_rect is not None:
            _validate_rect(self.done_rect, field="chooser done button")


@dataclass(frozen=True)
class ChooserPlacement:
    popup_rect: Rect
    work_area: Rect
    placement: ChooserPlacementKind

    def __post_init__(self) -> None:
        _validate_rect(self.popup_rect, field="chooser popup")
        _validate_rect(self.work_area, field="chooser work area")
        if self.placement not in {"below", "above", "clamped", "centered"}:
            raise ValueError(f"unsupported chooser placement: {self.placement!r}")


@dataclass(frozen=True)
class CorrectionChooserAck:
    action: CorrectionChooserAction
    status: CorrectionChooserAckStatus
    requested_epoch: int | None = None
    rendered_epoch: int | None = None
    window_handle: int | None = None
    completed_at_monotonic: float = 0.0
    elapsed_ms: float = 0.0
    detail: str = ""
    popup_rect: Rect | None = None
    work_area: Rect | None = None
    dpi: int | None = None
    placement: ChooserPlacementKind | None = None
    layout_ms: float = 0.0
    paint_ms: float = 0.0
    present_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.action not in {"show", "hide", "scroll", "stop", "notice", "update"}:
            raise ValueError(f"unsupported chooser action: {self.action!r}")
        if self.status not in {
            "ready",
            "shown",
            "hidden",
            "stopped",
            "stale",
            "unavailable",
            "failed",
            "timeout",
        }:
            raise ValueError(f"unsupported chooser acknowledgement status: {self.status!r}")
        for name in ("requested_epoch", "rendered_epoch", "window_handle", "dpi"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"chooser acknowledgement {name} must be positive or None")
        for name in (
            "completed_at_monotonic",
            "elapsed_ms",
            "layout_ms",
            "paint_ms",
            "present_ms",
        ):
            value = getattr(self, name)
            if (
                not isinstance(value, int | float)
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"chooser acknowledgement {name} must be non-negative")
        if not isinstance(self.detail, str):
            raise TypeError("chooser acknowledgement detail must be text")
        if self.popup_rect is not None:
            _validate_rect(self.popup_rect, field="chooser acknowledgement popup")
        if self.work_area is not None:
            _validate_rect(self.work_area, field="chooser acknowledgement work area")
        if self.placement not in {None, "below", "above", "clamped", "centered"}:
            raise ValueError("chooser acknowledgement placement is invalid")

    @property
    def accepted(self) -> bool:
        return self.status in {"ready", "shown", "hidden", "stopped"}


@dataclass(frozen=True)
class CorrectionChooserDiagnostics:
    available: bool
    running: bool = False
    visible: bool = False
    window_handle: int | None = None
    current_epoch: int | None = None
    popup_rect: Rect | None = None
    work_area: Rect | None = None
    dpi: int | None = None
    scroll_position: int = 0
    rejected_stale_clicks: int = 0
    commands_processed: int = 0
    coalesced_scrolls: int = 0
    failures: int = 0
    last_error: str = ""
    requested_prose_face: str = ""
    resolved_prose_face: str = ""
    prose_font_fallback: bool = False
    prose_font_detail: str = ""
    font_size_px: int | None = None
    selected_multiplier: int | float | None = None
    effective_font_px: int | None = None
    layouts: tuple[CorrectionChooserTextLayout, ...] = ()
    column_layout: CorrectionChooserColumnLayout | None = None

    def __post_init__(self) -> None:
        for name in ("available", "running", "visible", "prose_font_fallback"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"chooser diagnostic {name} must be a boolean")
        for name in ("window_handle", "current_epoch", "dpi", "font_size_px", "effective_font_px"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"chooser diagnostic {name} must be positive or None")
        for name in (
            "scroll_position",
            "rejected_stale_clicks",
            "commands_processed",
            "coalesced_scrolls",
            "failures",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"chooser diagnostic {name} must be non-negative")
        if self.selected_multiplier is not None and (
            not isinstance(self.selected_multiplier, int | float)
            or isinstance(self.selected_multiplier, bool)
            or not math.isfinite(self.selected_multiplier)
            or self.selected_multiplier <= 0
        ):
            raise ValueError("chooser selected font multiplier must be positive")
        for name in (
            "last_error",
            "requested_prose_face",
            "resolved_prose_face",
            "prose_font_detail",
        ):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"chooser diagnostic {name} must be text")
        if not isinstance(self.layouts, tuple) or not all(
            isinstance(layout, CorrectionChooserTextLayout) for layout in self.layouts
        ):
            raise TypeError("chooser diagnostic layouts must be a text-layout tuple")
        if self.column_layout is not None and not isinstance(
            self.column_layout, CorrectionChooserColumnLayout
        ):
            raise TypeError("chooser diagnostic column layout has the wrong type")
        if self.popup_rect is not None:
            _validate_rect(self.popup_rect, field="chooser diagnostic popup")
        if self.work_area is not None:
            _validate_rect(self.work_area, field="chooser diagnostic work area")


class CorrectionChooserRenderer(Protocol):
    def start(self) -> CorrectionChooserDiagnostics: ...

    def show(self, snapshot: CorrectionChooserSnapshot) -> CorrectionChooserAck: ...

    def hide(self) -> CorrectionChooserAck: ...

    def update(self, picks: CorrectionChooserPicks) -> CorrectionChooserAck: ...

    def show_notice(
        self, anchor: CaretAnchor, text: str, duration_s: float,
    ) -> CorrectionChooserAck: ...

    def drain_choices(self) -> tuple[CorrectionChooserChoice, ...]: ...

    def drain_input_observations(self) -> tuple[CorrectionChooserInputObservation, ...]: ...

    def diagnostics(self) -> CorrectionChooserDiagnostics: ...

    def stop(self, deadline_monotonic: float) -> bool: ...


class UnavailableCorrectionChooserRenderer:
    """Cross-platform null renderer with truthful acknowledgements."""

    def __init__(
        self,
        diagnostic: str = "correction_chooser_renderer_unavailable",
        *,
        max_choices: int = 99,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(diagnostic, str) or not diagnostic:
            raise ValueError("chooser renderer diagnostic must not be empty")
        if type(max_choices) is not int or not 0 < max_choices <= 99:
            raise ValueError("chooser renderer max_choices must be between 1 and 99")
        self._diagnostic = _bounded_detail(diagnostic)
        self._max_choices = max_choices
        self._monotonic = monotonic
        self._stopped = False

    def start(self) -> CorrectionChooserDiagnostics:
        return self.diagnostics()

    def show(self, snapshot: CorrectionChooserSnapshot) -> CorrectionChooserAck:
        validate_chooser_snapshot(snapshot, max_choices=self._max_choices)
        return CorrectionChooserAck(
            "show",
            "unavailable",
            requested_epoch=snapshot.epoch,
            completed_at_monotonic=max(0.0, self._monotonic()),
            detail=self._diagnostic,
        )

    def hide(self) -> CorrectionChooserAck:
        return CorrectionChooserAck(
            "hide",
            "unavailable",
            completed_at_monotonic=max(0.0, self._monotonic()),
            detail=self._diagnostic,
        )

    def update(self, picks: CorrectionChooserPicks) -> CorrectionChooserAck:
        return CorrectionChooserAck(
            "update",
            "unavailable",
            requested_epoch=picks.epoch,
            completed_at_monotonic=max(0.0, self._monotonic()),
            detail=self._diagnostic,
        )

    def show_notice(
        self, anchor: CaretAnchor, text: str, duration_s: float,
    ) -> CorrectionChooserAck:
        validate_chooser_notice(anchor, text, duration_s)
        return CorrectionChooserAck(
            "notice",
            "unavailable",
            completed_at_monotonic=max(0.0, self._monotonic()),
            detail=self._diagnostic,
        )

    def drain_choices(self) -> tuple[CorrectionChooserChoice, ...]:
        return ()

    def drain_input_observations(self) -> tuple[CorrectionChooserInputObservation, ...]:
        return ()

    def diagnostics(self) -> CorrectionChooserDiagnostics:
        return CorrectionChooserDiagnostics(False, last_error=self._diagnostic)

    def stop(self, deadline_monotonic: float) -> bool:
        _validate_deadline(deadline_monotonic)
        self._stopped = True
        return True


def create_correction_chooser_renderer(
    chooser_config: LexiconChooserConfig | None = None,
    *,
    live: bool = True,
    acknowledgement_timeout_ms: int = CHOOSER_ACKNOWLEDGEMENT_TIMEOUT_MS,
    monotonic: Callable[[], float] = time.monotonic,
) -> CorrectionChooserRenderer:
    """Create the native renderer lazily and keep platform imports isolated."""

    selected = chooser_config or LexiconChooserConfig()
    if type(acknowledgement_timeout_ms) is not int or acknowledgement_timeout_ms <= 0:
        raise ValueError("chooser acknowledgement timeout must be a positive integer")
    if not live:
        return UnavailableCorrectionChooserRenderer(
            "correction_chooser_renderer_unavailable:dryrun",
            max_choices=selected.max_choices,
            monotonic=monotonic,
        )
    if sys.platform != "win32":
        return UnavailableCorrectionChooserRenderer(
            f"correction_chooser_renderer_unavailable:platform={sys.platform}",
            max_choices=selected.max_choices,
            monotonic=monotonic,
        )
    try:
        from voice_muffin.platform.windows.correction_chooser import (
            WindowsCorrectionChooserRenderer,
        )

        return WindowsCorrectionChooserRenderer(
            font_size_px=selected.font_size_px,
            font_scale_multipliers=selected.font_scale_multipliers,
            max_choices=selected.max_choices,
            acknowledgement_timeout_ms=acknowledgement_timeout_ms,
            monotonic=monotonic,
        )
    # Factories degrade truthfully when an optional native dependency fails to load.
    except Exception as error:  # noqa: BLE001
        return UnavailableCorrectionChooserRenderer(
            "correction_chooser_renderer_construction_failed:"
            f"{type(error).__name__}:{error}",
            max_choices=selected.max_choices,
            monotonic=monotonic,
        )


def validate_chooser_snapshot(
    snapshot: CorrectionChooserSnapshot,
    *,
    max_choices: int,
) -> None:
    """Reject invalid or over-limit offers before any native command is posted."""

    if not isinstance(snapshot, CorrectionChooserSnapshot):
        raise TypeError("chooser show request must be a CorrectionChooserSnapshot")
    if type(max_choices) is not int or not 0 < max_choices <= 99:
        raise ValueError("chooser max_choices must be between 1 and 99")
    if len(snapshot.rows) > max_choices:
        raise ValueError(
            f"chooser snapshot has {len(snapshot.rows)} rows; configured limit is {max_choices}"
        )


def validate_chooser_notice(anchor: CaretAnchor, text: str, duration_s: float) -> None:
    """Reject malformed transient notices before any native command is posted."""

    if not isinstance(anchor, CaretAnchor):
        raise TypeError("chooser notice anchor must be a CaretAnchor")
    if not isinstance(text, str) or not text.strip() or "\n" in text:
        raise ValueError("chooser notice text must be one nonempty line")
    if (
        isinstance(duration_s, bool)
        or not isinstance(duration_s, int | float)
        or not math.isfinite(duration_s)
        or duration_s <= 0
    ):
        raise ValueError("chooser notice duration must be a positive number")


def chooser_text_layout_evidence(
    snapshot: CorrectionChooserSnapshot,
    row: CorrectionChooserRow,
    line_spans: tuple[tuple[int, int], ...],
    *,
    native_errors: tuple[str, ...] = (),
) -> CorrectionChooserTextLayout:
    """Create exact Python/UTF-16 evidence for retained native line analyses."""

    mapping = build_utf16_index_map(row.text)
    converted = tuple(
        (start, end, mapping.to_utf16(start), mapping.to_utf16(end))
        for start, end in line_spans
    )
    display_span = expand_span_to_graphemes(row.text, row.changed_span)
    return CorrectionChooserTextLayout(
        snapshot.epoch,
        row.choice_index,
        row.text,
        row.changed_span,
        display_span,
        converted,
        grapheme_boundaries(row.text),
        deletion_marker_adjusted=(
            row.changed_span[0] == row.changed_span[1]
            and display_span != row.changed_span
        ),
        native_errors=native_errors,
    )


def effective_chooser_font_px(
    font_size_px: int,
    dpi: int,
    multipliers: FontScaleMultipliers,
) -> tuple[int | float, int]:
    """Select the chooser-owned threshold once; DPI must not be applied again."""

    if type(font_size_px) is not int or font_size_px <= 0:
        raise ValueError("chooser font_size_px must be a positive integer")
    multiplier = pixel_font_scale(dpi, multipliers)
    return multiplier, max(1, round(font_size_px * multiplier))


def place_correction_chooser(
    anchor: Rect,
    popup_size: tuple[int, int],
    work_area: Rect,
    *,
    gap_px: int = 6,
) -> ChooserPlacement:
    """Place below, flip above, then constrain to one monitor's work area."""

    _validate_rect(anchor, field="chooser anchor")
    _validate_rect(work_area, field="chooser work area")
    if (
        not isinstance(popup_size, tuple)
        or len(popup_size) != 2
        or any(type(value) is not int or value <= 0 for value in popup_size)
    ):
        raise ValueError("chooser popup size must contain two positive integers")
    if type(gap_px) is not int or gap_px < 0:
        raise ValueError("chooser placement gap must be a non-negative integer")
    requested_width, requested_height = popup_size
    width = min(requested_width, work_area.width)
    height = min(requested_height, work_area.height)
    below_y = anchor.y + anchor.height + gap_px
    above_y = anchor.y - gap_px - height
    work_bottom = work_area.y + work_area.height
    below_room = work_bottom - below_y
    above_room = anchor.y - gap_px - work_area.y
    if requested_height <= below_room:
        y = below_y
        placement: ChooserPlacementKind = "below"
    elif requested_height <= above_room:
        y = above_y
        placement = "above"
    else:
        placement = "clamped"
        y = below_y if below_room >= above_room else above_y
    max_x = work_area.x + work_area.width - width
    max_y = work_area.y + work_area.height - height
    x = min(max(anchor.x, work_area.x), max_x)
    y = min(max(y, work_area.y), max_y)
    return ChooserPlacement(Rect(x, y, width, height), work_area, placement)


def hit_test_chooser_rows(
    point: tuple[int, int],
    row_rects: tuple[tuple[int, Rect], ...],
) -> int | None:
    """Return one choice index from the same rectangles used for painting."""

    if (
        not isinstance(point, tuple)
        or len(point) != 2
        or any(type(value) is not int for value in point)
    ):
        raise TypeError("chooser hit-test point must be an integer pair")
    x, y = point
    for choice_index, rect in row_rects:
        if type(choice_index) is not int or choice_index < 0:
            raise ValueError("chooser hit map contains an invalid choice index")
        _validate_rect(rect, field="chooser hit map")
        if rect.x <= x < rect.x + rect.width and rect.y <= y < rect.y + rect.height:
            return choice_index
    return None


def _validate_span(text: str, span: tuple[int, int]) -> None:
    if (
        not isinstance(span, tuple)
        or len(span) != 2
        or any(type(value) is not int for value in span)
    ):
        raise TypeError("chooser changed_span must be an integer pair")
    start, end = span
    if not 0 <= start <= end <= len(text):
        raise ValueError("chooser changed_span is outside row text")


def _validate_rect(rect: Rect, *, field: str) -> None:
    if not isinstance(rect, Rect):
        raise TypeError(f"{field} must be a Rect")
    if any(
        not isinstance(getattr(rect, name), int)
        or isinstance(getattr(rect, name), bool)
        for name in ("x", "y", "width", "height")
    ):
        raise TypeError(f"{field} coordinates must be integers")
    if rect.width <= 0 or rect.height <= 0:
        raise ValueError(f"{field} must have positive dimensions")


def _validate_deadline(value: float) -> None:
    if (
        not isinstance(value, int | float)
        or isinstance(value, bool)
        or math.isnan(value)
    ):
        raise TypeError("chooser stop deadline must be numeric")


def _bounded_detail(value: str) -> str:
    return " ".join(str(value).split())[:512]


__all__ = [
    "CHOOSER_ACKNOWLEDGEMENT_TIMEOUT_MS",
    "CHOOSER_DOUBLE_CLICK_MS",
    "CORRECTION_SOURCES",
    "NO_CORRECTION_CANDIDATES_NOTICE",
    "ChooserPanel",
    "ChooserPanelSection",
    "ChooserPanelStyle",
    "ChooserPlacement",
    "ChooserPlacementKind",
    "ColumnLayout",
    "ColumnLayoutAlternative",
    "ColumnLayoutLine",
    "ColumnLayoutPiece",
    "ColumnPopupSize",
    "CorrectionChooserAck",
    "CorrectionChooserAckStatus",
    "CorrectionChooserAction",
    "CorrectionChooserChoice",
    "CorrectionChooserColumn",
    "CorrectionChooserColumnLayout",
    "CorrectionChooserColumnView",
    "CorrectionChooserDiagnostics",
    "CorrectionChooserInputObservation",
    "CorrectionChooserPicks",
    "CorrectionChooserRenderer",
    "CorrectionChooserRow",
    "CorrectionChooserSnapshot",
    "CorrectionChooserTextLayout",
    "CorrectionSource",
    "PanelLayout",
    "PanelMeasure",
    "PanelText",
    "PanelTextRole",
    "UnavailableCorrectionChooserRenderer",
    "chooser_text_layout_evidence",
    "column_hit_rects",
    "create_correction_chooser_renderer",
    "effective_chooser_font_px",
    "hit_test_chooser_rows",
    "layout_chooser_panel",
    "layout_column_view",
    "numbered_labels",
    "place_correction_chooser",
    "size_column_popup",
    "validate_chooser_notice",
    "validate_chooser_picks",
    "validate_chooser_snapshot",
]
