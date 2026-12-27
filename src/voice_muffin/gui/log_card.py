# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Recognition log cards, each drawn as one text widget.

A card used to be a grid of ~40 CTkLabels and frames, about 130 native
windows, and mapping those dominated every switch to the Logs page. The title
and body now live in one RichText laid out with tab stops and tags; only the
tone strip, status, Copy button, and copy feedback remain separate widgets.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import customtkinter as ctk

from .buttons import PillButton
from .logs import GuiLogCard, GuiLogCardLine, GuiLogRecord, curate_log_card
from .plain_widgets import Color, PlainLabel, RichText, TextStyle
from .theme import DANGER, DIM, INFO, INK, SUCCESS, WARNING

TONE_COLORS: dict[str, Color] = {
    "success": SUCCESS,
    "warning": WARNING,
    "error": DANGER,
    "info": INFO,
    "muted": DIM,
}
# Section headers identify categories; status and result colors retain outcomes.
SECTION_HEADER_COLORS: dict[str, Color] = {
    "recognition": SUCCESS,
    "quality": TONE_COLORS["success"],
}
# The module is imported before CTk installs the theme. Use semantic ink directly.
_TITLE_COLOR: Color = INK
_LATENCY_COLOR: Color = DIM
_LABEL_COLOR: Color = INK
_DETAIL_COLOR: Color = DIM
_STRONG_COLOR: Color = INK
_FEEDBACK_COLOR: Color = DIM

# Logical sizes, kept from the widget grid this replaces.
_TITLE_SIZE = 17
_LATENCY_SIZE = 11
_BODY_SIZE = 12
_HEADLINE_SIZE = 13
_STATUS_SIZE = 12
_FEEDBACK_SIZE = 11
_HEADER_TOP = 6
_HEADER_HEIGHT = 28  # status and Copy row
_FEEDBACK_HEIGHT = 16
_ROW_HEIGHT = 18
_SECTION_MIN_WIDTH = 150
_SECTION_GAP = 10
_LABEL_MIN_WIDTH = 92
_LABEL_GAP = 8
_COPY_WIDTH = 72
_TITLE_GAP = 8  # between a wrapped title and the status
_BODY_RIGHT_INSET = 6
_BOTTOM_PAD = 5
_TEXT_PADY = 3  # keeps the text off the card's rounded border
# The 1-px CTkFrame rules this replaces never painted (CTk draws nothing that
# thin), so sections are divided by a thin blank line rather than a visible
# rule; the smallest font gives Tk's thinnest line, two pixels.
_SEPARATOR_STYLE = TextStyle(1)


@dataclass(frozen=True)
class CardRun:
    text: str
    style: TextStyle


@dataclass(frozen=True)
class CardRow:
    """One body line: optional section title, label, and inline value pieces."""

    section: CardRun | None
    label: CardRun
    value: tuple[CardRun, ...]  # drawn separated by single spaces
    size: int  # logical font size of the value, which sets the row height


@dataclass(frozen=True)
class CardLayout:
    title: tuple[CardRun, ...]
    rows: tuple[CardRow | None, ...]  # None draws a separator between sections


def latency_text(card: GuiLogCard) -> str:
    if card.execution_start_latency_ms is None:
        return ""
    return f" ({round(card.execution_start_latency_ms)}ms)"


def status_text(card: GuiLogCard) -> str:
    return card.terminal_status.replace("_", " ").upper()


def card_layout(card: GuiLogCard) -> CardLayout:
    """Project a curated card into styled runs, independent of any widget."""

    title = [CardRun(card.title, TextStyle(_TITLE_SIZE, _TITLE_COLOR, bold=True))]
    latency = latency_text(card)
    if latency:
        # A title-sized space reproduces the gap the separate latency label had.
        title.append(CardRun(" ", TextStyle(_TITLE_SIZE)))
        title.append(CardRun(latency, TextStyle(_LATENCY_SIZE, _LATENCY_COLOR)))
    rows: list[CardRow | None] = []
    for index, section in enumerate(card.sections):
        if index:
            rows.append(None)
        color = SECTION_HEADER_COLORS.get(section.section_id, TONE_COLORS["info"])
        for position, line in enumerate(section.lines):
            rows.append(CardRow(
                section=(
                    CardRun(section.title, TextStyle(_BODY_SIZE, color)) if position == 0 else None
                ),
                label=CardRun(
                    f"{line.label}:" if line.label else "", TextStyle(_BODY_SIZE, _LABEL_COLOR),
                ),
                value=_value_runs(line),
                size=_HEADLINE_SIZE if line.role == "headline" else _BODY_SIZE,
            ))
    return CardLayout(tuple(title), tuple(rows))


def _value_runs(line: GuiLogCardLine) -> tuple[CardRun, ...]:
    """Split a line into accent, emphasis, neutral trace, and colored result."""

    detail_color: Color = (
        TONE_COLORS[line.tone] if line.tone in {"warning", "error"} else _DETAIL_COLOR
    )
    color = detail_color if line.role == "detail" else _STRONG_COLOR
    size = _HEADLINE_SIZE if line.role == "headline" else _BODY_SIZE
    runs: list[CardRun] = []
    sentence = line.sentence
    if line.accent_text is not None and line.accent_tone is not None:
        runs.append(CardRun(line.accent_text, TextStyle(size, TONE_COLORS[line.accent_tone])))
        sentence = sentence.removeprefix(line.accent_text).lstrip()
    bold = line.emphasis_style == "bold"
    whole_sentence_is_emphasized = line.emphasis_text == sentence
    if (
        line.emphasis_text is not None
        and sentence.startswith(line.emphasis_text)
        and not whole_sentence_is_emphasized
    ):
        runs.append(CardRun(
            line.emphasis_text, TextStyle(size, color, bold=bold, underline=not bold),
        ))
        sentence = sentence.removeprefix(line.emphasis_text).lstrip()
    result_text = line.error_text or line.success_text
    if result_text is not None and sentence.endswith(result_text):
        # Keep the recognition/coordinate trace neutral; color only its outcome.
        prefix = sentence.removesuffix(result_text).rstrip()
        if prefix:
            runs.append(CardRun(prefix, TextStyle(size, color)))
        sentence = result_text
        color = TONE_COLORS["error" if line.error_text is not None else "success"]
        whole_sentence_is_emphasized = False
    if sentence:
        runs.append(CardRun(sentence, TextStyle(
            size,
            color,
            bold=whole_sentence_is_emphasized and bold,
            underline=whole_sentence_is_emphasized and not bold,
        )))
    return tuple(runs)


class LogCardView:
    """One persistent log card; a new revision rewrites its text in place."""

    def __init__(
        self,
        frame: ctk.CTkFrame,
        record: GuiLogRecord,
        *,
        feedback_text: str,
        on_copy: Callable[[], None],
    ) -> None:
        self.frame = frame
        self._card: GuiLogCard | None = None
        self._layout: CardLayout | None = None
        self._fit_width = 0
        self._fitted_height = -1
        card = curate_log_card(record)
        tone = TONE_COLORS[card.terminal_tone]
        frame.grid_columnconfigure(1, weight=1)
        self._strip = ctk.CTkFrame(frame, width=7, height=1, corner_radius=4, fg_color=tone)
        self._strip.grid(row=0, column=0, sticky="ns", padx=(6, 8), pady=7)
        self._strip.grid_propagate(False)
        self._strip_color = tone
        # The text spans the header columns; status and Copy sit over its top
        # right, and the title's right margin keeps it clear of them.
        self._text = RichText(frame, base_size=_BODY_SIZE, on_rescale=self._relayout)
        self._text.grid(
            row=0, column=1, columnspan=3, padx=(2, 12), pady=_TEXT_PADY, sticky="nsew",
        )
        status = status_text(card)
        self._status = PlainLabel(
            frame, text=status, text_color=tone, font=ctk.CTkFont(size=_STATUS_SIZE),
            height=_HEADER_HEIGHT,
        )
        self._status.grid(row=0, column=2, padx=8, pady=(_HEADER_TOP, 0), sticky="ne")
        self._status_state: tuple[str, Color] = (status, tone)
        PillButton(
            frame, text="Copy", width=_COPY_WIDTH, height=_HEADER_HEIGHT, command=on_copy,
            outlined=True, takefocus=False,
        ).grid(row=0, column=3, padx=(4, 12), pady=(_HEADER_TOP, 0), sticky="ne")
        self._feedback = PlainLabel(
            frame, text=feedback_text, height=_FEEDBACK_HEIGHT, font=ctk.CTkFont(size=_FEEDBACK_SIZE),
            text_color=_FEEDBACK_COLOR,
        )
        self._feedback.grid(
            row=0, column=2, columnspan=2, padx=(4, 16),
            pady=(_HEADER_TOP + _HEADER_HEIGHT, 0), sticky="ne",
        )
        if not feedback_text:
            self._feedback.grid_remove()
        self._feedback_text = feedback_text
        self._text.bind("<Configure>", self._on_configure, add="+")
        self._render(card)
        self._card = card

    @property
    def text(self) -> RichText:
        return self._text

    def plain_text(self) -> str:
        """Return the drawn card text, for diagnostics and tests."""

        return str(self._text.get("1.0", "end-1c"))

    def update(self, record: GuiLogRecord) -> None:
        """Apply a newer revision; visually identical revisions change nothing."""

        card = curate_log_card(record)
        if self._card is not None and card == replace(self._card, revision=card.revision):
            # For example only hidden diagnostics changed.
            self._card = card
            return
        try:
            self._render(card)
        except Exception:
            # The retry must redraw rather than trust partially applied content.
            self._card = None
            raise
        self._card = card

    def set_feedback(self, text: str) -> None:
        if text == self._feedback_text:
            return
        self._feedback.configure(text=text)
        if text:
            self._feedback.grid()
        else:
            self._feedback.grid_remove()
        moved = bool(text) != bool(self._feedback_text)
        self._feedback_text = text
        if moved:
            # Visible feedback takes a row under Copy, so the body moves down.
            self._relayout()

    def _render(self, card: GuiLogCard) -> None:
        tone = TONE_COLORS[card.terminal_tone]
        if tone != self._strip_color:
            self._strip.configure(fg_color=tone)
            self._strip_color = tone
        status = (status_text(card), tone)
        if status != self._status_state:
            self._status.configure(text=status[0], text_color=tone)
            self._status_state = status
        layout = card_layout(card)
        self._text.replace_content(lambda: self._write(layout))
        self._layout = layout
        self._relayout()

    def _write(self, layout: CardLayout) -> None:
        text = self._text
        # Each paragraph's closing newline carries its paragraph tag, so Tk
        # applies that paragraph's spacing and margins to the whole line.
        paragraphs: list[tuple[str, list[tuple[str, TextStyle]]]] = [
            ("title", [(run.text, run.style) for run in layout.title]),
        ]
        for row in layout.rows:
            if row is None:
                paragraphs.append(("separator", [("", _SEPARATOR_STYLE)]))
                continue
            label_style = row.label.style
            pieces: list[tuple[str, TextStyle]] = []
            if row.section is not None:
                pieces.append((row.section.text, row.section.style))
            pieces += [("\t", label_style), (row.label.text, label_style), ("\t", label_style)]
            for index, run in enumerate(row.value):
                if index:
                    pieces.append((" ", TextStyle(run.style.size)))
                # A value's own line breaks continue in the value column.
                pieces.append((run.text.replace("\n", "\n\t\t"), run.style))
            paragraphs.append((f"row{row.size}", pieces))
        for index, (paragraph, pieces) in enumerate(paragraphs):
            for chunk, style in pieces:
                if chunk:
                    text.insert("end", chunk, (text.style(style), paragraph))
            if index < len(paragraphs) - 1:
                # No trailing newline after the last paragraph, so measuring to
                # "end" counts no empty line.
                text.insert("end", "\n", (text.style(pieces[-1][1]), paragraph))

    def _relayout(self) -> None:
        """Recompute pixel tab stops, spacing, and margins, then fit the height."""

        layout = self._layout
        if layout is None:
            return  # RichText reports its first scaling before content exists.
        text = self._text
        scale = text._apply_widget_scaling
        # Like the grid this replaces, columns grow to this card's widest
        # section title and label rather than overflowing a fixed tab stop.
        section_width = max(
            [scale(_SECTION_MIN_WIDTH)] + [
                text.measure(row.section.text, row.section.style.size)
                for row in layout.rows if row is not None and row.section is not None
            ]
        )
        label_width = max(
            [scale(_LABEL_MIN_WIDTH)] + [
                text.measure(row.label.text, row.label.style.size)
                for row in layout.rows if row is not None
            ]
        )
        label_stop = section_width + scale(_SECTION_GAP)
        value_stop = label_stop + label_width + scale(_LABEL_GAP)
        text.configure(tabs=(label_stop, value_stop))

        # The title line is centered in the 28-unit status/Copy row, and a
        # visible copy-feedback line below it pushes the body down.
        title_height = max(
            text.linespace(_TITLE_SIZE, bold=True), text.linespace(_LATENCY_SIZE),
        )
        spare = max(0, scale(_HEADER_HEIGHT) - title_height)
        below = spare - spare // 2 + scale(1)
        if self._feedback_text:
            below += scale(_FEEDBACK_HEIGHT)
        text.tag_configure(
            "title",
            spacing1=scale(_HEADER_TOP) - scale(_TEXT_PADY) + spare // 2,
            spacing3=below,
            # Measured here rather than read from the status label, which may
            # not have applied a new DPI scale yet when this text rescales.
            rmargin=(
                text.measure(self._status_state[0], _STATUS_SIZE)
                + scale(8 + 8 + 4 + _COPY_WIDTH)
                + scale(_TITLE_GAP)
            ),
        )
        for size in (_BODY_SIZE, _HEADLINE_SIZE):
            line_height = max(text.linespace(size, bold=True), text.linespace(_BODY_SIZE))
            spare = max(0, scale(_ROW_HEIGHT) - line_height)
            text.tag_configure(
                f"row{size}",
                spacing1=spare // 2,
                spacing3=spare - spare // 2,
                lmargin2=value_stop,  # wrapped values continue in the value column
                rmargin=scale(_BODY_RIGHT_INSET),
            )
        self._fit()

    def _on_configure(self, event: Any) -> None:
        # Height changes from fitting also fire Configure; only a new width
        # re-wraps text, so fitting cannot feed back into itself.
        if event.width != self._fit_width:
            self._fit_width = event.width
            self._fit()

    def _fit(self) -> None:
        """Size the card's row to the text's wrapped height at its current width."""

        text = self._text
        if text.winfo_width() <= 1:
            return  # Not laid out yet; the first Configure fits it.
        scale = text._apply_widget_scaling
        # The grid row includes the text's padding; the bottom pad is text
        # background, so the widget is never shorter than its content and
        # never scrolls internally under the mouse wheel.
        height = (
            text.content_height() + scale(_BOTTOM_PAD) + scale(_TEXT_PADY)
        )
        if height == self._fitted_height:
            return
        self.frame.grid_rowconfigure(0, minsize=height)
        self._fitted_height = height
        text.yview_moveto(0)


__all__ = [
    "SECTION_HEADER_COLORS",
    "TONE_COLORS",
    "CardLayout",
    "CardRow",
    "CardRun",
    "LogCardView",
    "card_layout",
    "latency_text",
    "status_text",
]
