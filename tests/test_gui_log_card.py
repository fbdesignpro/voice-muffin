# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from tkinter import TclError
from typing import Any

import pytest

from voice_muffin.gui import log_card
from voice_muffin.gui.log_card import TONE_COLORS, CardRow, card_layout
from voice_muffin.gui.logs import GuiLogCard, GuiLogCardLine, GuiLogCardSection

# Native windows per card, including the card frame. Each costs roughly 0.6 ms
# whenever Logs is shown (1.5 ms the first time), so this is a responsiveness
# budget, not a style choice: the label grid this replaced used about 130.
_CARD_WINDOW_BUDGET = 12
_LONG_VALUE = "Exact diagnostic evidence that is long enough to wrap " * 6


def _line(line_id: str, label: str, sentence: str, **options: Any) -> GuiLogCardLine:
    defaults: dict[str, Any] = {"role": "detail", "tone": "muted"}
    return GuiLogCardLine(line_id=line_id, label=label, sentence=sentence, **{**defaults, **options})


def _card(
    *sections: GuiLogCardSection,
    tone: str = "success",
    status: str = "success",
    latency: float | None = 123.4,
    title: str = '"open the report"',
) -> GuiLogCard:
    return GuiLogCard(
        stable_key=(1, "u1"), revision=1, terminal_status=status, terminal_tone=tone,  # type: ignore[arg-type]
        title=title, execution_start_latency_ms=latency, transcript=title,
        transcript_length=len(title), sections=sections,
    )


def _rows(card: GuiLogCard) -> list[CardRow]:
    return [row for row in card_layout(card).rows if row is not None]


def test_layout_titles_each_section_once_and_separates_sections() -> None:
    card = _card(
        GuiLogCardSection("recognition", "Fast recognizer", "success", (
            _line("a", "Heard", "one"), _line("b", "Decision", "two"),
        )),
        GuiLogCardSection("context", "Context", "info", (_line("c", "", "three"),)),
    )

    layout = card_layout(card)

    assert [None if row is None else row.label.text for row in layout.rows] == [
        "Heard:", "Decision:", None, "",
    ]
    sections = [row.section for row in layout.rows if row is not None]
    assert sections[0] is not None and sections[0].text == "Fast recognizer"
    assert sections[0].style.color == log_card.SECTION_HEADER_COLORS["recognition"]
    assert sections[1] is None
    # Sections without a dedicated header colour use the info tone.
    assert sections[2] is not None and sections[2].style.color == TONE_COLORS["info"]


def test_layout_title_carries_latency_only_when_measured() -> None:
    timed = card_layout(_card(latency=123.4)).title
    assert [run.text.strip() for run in timed if run.text.strip()] == ['"open the report"', "(123ms)"]
    assert timed[0].style.bold
    assert timed[-1].style.size < timed[0].style.size
    assert [run.text for run in card_layout(_card(latency=None)).title] == ['"open the report"']


def test_layout_splits_accent_emphasis_and_plain_text() -> None:
    line = _line(
        "context.left", "Before", "Captured: The meeting moved. More text",
        tone="info", accent_text="Captured:", accent_tone="info",
        emphasis_text="The meeting moved.",
    )
    (row,) = _rows(_card(GuiLogCardSection("context", "Context", "info", (line,))))

    assert [run.text for run in row.value] == ["Captured:", "The meeting moved.", "More text"]
    accent, emphasis, rest = row.value
    assert accent.style.color == TONE_COLORS["info"]
    assert emphasis.style.bold and not emphasis.style.underline
    assert not rest.style.bold


@pytest.mark.parametrize("style", ["bold", "underline"])
def test_layout_emphasizes_a_whole_headline_sentence(style: str) -> None:
    line = _line(
        "recognition.general", "Heard", '"open"', role="headline", tone="success",
        emphasis_text='"open"', emphasis_style=style,
    )
    (row,) = _rows(_card(GuiLogCardSection("recognition", "Fast", "success", (line,))))

    (run,) = row.value
    assert row.size == run.style.size > _rows(_card(GuiLogCardSection(
        "x", "X", "info", (_line("d", "L", "detail"),),
    )))[0].size
    assert (run.style.bold, run.style.underline) == (style == "bold", style == "underline")


@pytest.mark.parametrize(
    ("options", "outcome", "color"),
    [
        ({"error_text": "Error: No such cell"}, "Error: No such cell", TONE_COLORS["error"]),
        ({"success_text": "Clicked C7J"}, "Clicked C7J", TONE_COLORS["success"]),
    ],
)
def test_layout_colors_only_the_outcome_after_a_neutral_trace(
    options: dict[str, str], outcome: str, color: str | tuple[str, str],
) -> None:
    line = _line("execution.grid", "Grid", f'"c seven j" → C7J → {outcome}', role="headline",
                 **options)
    (row,) = _rows(_card(GuiLogCardSection("execution", "Execution", "info", (line,))))

    trace, result = row.value
    assert trace.text == '"c seven j" → C7J →'
    assert trace.style.color == log_card._STRONG_COLOR
    assert (result.text, result.style.color) == (outcome, color)


@pytest.mark.parametrize("tone", ["warning", "error"])
def test_layout_colors_warning_and_error_details_by_tone(tone: str) -> None:
    line = _line("execution.warning", "Warning", "Clipboard paste was refused", tone=tone)
    (row,) = _rows(_card(GuiLogCardSection("execution", "Execution", tone, (line,))))

    assert row.value[0].style.color == TONE_COLORS[tone]


@pytest.mark.parametrize(
    "check",
    ["_check_card_structure_and_fit", "_check_card_updates", "_check_card_theme_and_scaling"],
)
def test_real_card_in_subprocess(check: str) -> None:
    # Tk/CTk retain native interpreter/font state. Isolate real windows so later
    # GUI tests cannot encounter handles belonging to a destroyed interpreter.
    result = subprocess.run(
        [sys.executable, "-c",
         ("import sys, pytest; from tests import test_gui_log_card as checks\n"
          "try:\n    getattr(checks, sys.argv[1])()\n"
          "except pytest.skip.Exception as exc:\n    print('TK_SKIP:', exc)\n"), check],
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    if result.stdout.startswith("TK_SKIP:"):
        pytest.skip(result.stdout)


def _rich_card(*, tone: str = "success", status: str = "success", label: str = "Heard",
               value: str = _LONG_VALUE) -> GuiLogCard:
    return _card(
        GuiLogCardSection("recognition", "Fast recognizer", "success", (
            _line("recognition.general", "Heard", '"open"', role="headline", tone="success",
                  emphasis_text='"open"'),
            _line("recognition.alt", label, value),
        )),
        GuiLogCardSection("execution", "Execution", tone, (
            _line("execution.grid", "Grid", '"c seven j" → C7J → Clicked C7J', role="headline",
                  success_text="Clicked C7J"),
        )),
        tone=tone,
        status=status,
        title='"Open the quarterly report and then send it to everyone on the finance team" ' * 2,
    )


def _open_card(card: GuiLogCard):  # type: ignore[no-untyped-def]
    import customtkinter as ctk

    from voice_muffin.devtools.profile_gui import sample_record

    try:
        root = ctk.CTk()
    except TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    root.withdraw()
    # Mapped but transparent: geometry and wrapping need a shown window.
    root.wm_attributes("-alpha", 0)
    root.geometry("900x700")
    root.deiconify()
    cards = {"current": card}
    log_card.curate_log_card = lambda _record: cards["current"]  # type: ignore[assignment]
    frame = ctk.CTkFrame(root, height=1, border_width=1)
    frame.pack(fill="x", padx=10, pady=10)
    view = log_card.LogCardView(frame, sample_record(1), feedback_text="", on_copy=lambda: None)
    root.update()
    return root, frame, view, cards


def _descendants(widget) -> list[Any]:  # type: ignore[no-untyped-def]
    found: list[Any] = []
    pending = [widget]
    while pending:
        current = pending.pop()
        found.append(current)
        pending.extend(current.winfo_children())
    return found


def _value_start(text, row_text: str) -> int:  # type: ignore[no-untyped-def]
    """Return the x pixel where ``row_text``'s line starts its value column."""
    index = text.search(row_text, "1.0")
    line = index.split(".")[0]
    value = text.search("\t", f"{line}.0 lineend", backwards=True)
    return int(text.bbox(f"{value} + 1c")[0])


def _check_card_structure_and_fit() -> None:
    root, frame, view, _cards = _open_card(_rich_card(label="A much longer diagnostic label"))
    try:
        text = view.text
        assert len(_descendants(frame)) <= _CARD_WINDOW_BUDGET
        assert [widget for widget in _descendants(frame) if widget.winfo_class() == "Text"] == [text]

        # Fitted to the wrapped content at the real width, so the card never
        # scrolls internally and the page scroll still receives the wheel.
        assert text.yview() == (0.0, 1.0)
        assert frame.winfo_height() >= text.content_height()
        text.event_generate("<MouseWheel>", delta=-120, x=10, y=10)
        root.update()
        assert text.yview() == (0.0, 1.0)

        # A long label widens its column: every value starts at the same x,
        # and a wrapped value continues in the value column.
        starts = {_value_start(text, marker) for marker in ('"open"', "Exact diagnostic", '"c seven')}
        assert len(starts) == 1
        value_x = starts.pop()
        label = "A much longer diagnostic label:"
        last = text.index(f"{text.search(label, '1.0')} + {len(label) - 1} chars")
        label_x, _y, label_width, _height = text.bbox(last)
        assert label_x + label_width < value_x
        wrapped_line = text.search("Exact diagnostic", "1.0")
        line_number = int(wrapped_line.split(".")[0])
        assert text.count(f"{line_number}.0", f"{line_number}.0 lineend", "displaylines")[0] >= 1
        second_display_line = text.index(f"{line_number}.0 + 1 display lines display linestart")
        assert text.bbox(second_display_line)[0] == value_x

        # The wrapped title stays clear of the status and Copy controls.
        title_right = max(
            text.bbox(f"1.{column}")[0] for column in range(len(text.get("1.0", "1.0 lineend")))
            if text.bbox(f"1.{column}") is not None
        )
        status_left = view._status.winfo_x() - text.winfo_x()
        assert title_right < status_left
        assert text.count("1.0", "1.0 lineend", "displaylines")[0] >= 1  # the title wrapped
    finally:
        root.destroy()


def _check_card_updates() -> None:
    root, frame, view, cards = _open_card(_rich_card())
    try:
        text = view.text
        before = frame.winfo_height()
        first_body = text.dlineinfo("2.0")[1]
        view.set_feedback("Copied")
        root.update()
        # Visible copy feedback takes a line under Copy and pushes the body down.
        assert text.dlineinfo("2.0")[1] > first_body
        assert frame.winfo_height() > before
        view.set_feedback("")
        root.update()
        assert (text.dlineinfo("2.0")[1], frame.winfo_height()) == (first_body, before)

        from voice_muffin.devtools.profile_gui import sample_record

        record = sample_record(1)
        rewrites: list[object] = []
        original = text.replace_content
        text.replace_content = lambda write: (rewrites.append(write), original(write))[1]
        # A revision that changes nothing visible leaves the text alone.
        view.update(replace(record, revision=2, explanation=replace(record.explanation, revision=2)))
        assert rewrites == []
        cards["current"] = _rich_card(tone="error", status="failed", value="short")
        view.update(replace(record, revision=3, explanation=replace(record.explanation, revision=3)))
        root.update()
        assert len(rewrites) == 1
        assert view.text is text
        assert view._status.cget("text") == "FAILED"
        assert view._status.cget("fg") == view._status._apply_appearance_mode(TONE_COLORS["error"])
        assert "short" in view.plain_text()
        assert frame.winfo_height() < before  # refitted to the shorter content
        assert text.yview() == (0.0, 1.0)
    finally:
        root.destroy()


def _check_card_theme_and_scaling() -> None:
    root, frame, view, _cards = _open_card(_rich_card())
    try:
        text = view.text
        success = TONE_COLORS["success"]
        tagged = [tag for tag in text.tag_names("1.0") if tag.startswith("style")]
        assert tagged
        for mode, index in (("dark", 1), ("light", 0)):
            text._set_appearance_mode(mode)
            assert text.cget("bg") == frame.cget("fg_color")[index]
            result = text.search("Clicked C7J", "1.0")
            result_tags = [tag for tag in text.tag_names(result) if tag.startswith("style")]
            assert text.tag_cget(result_tags[0], "foreground") == text._apply_appearance_mode(success)
            title_tag = tagged[0]
            assert text.tag_cget(title_tag, "foreground") == log_card._TITLE_COLOR[index]

        height = frame.winfo_height()
        tabs = [int(stop) for stop in text.cget("tabs")]
        scaling = text._get_widget_scaling()
        text._set_scaling(scaling * 2, scaling * 2)
        root.update()
        assert [int(stop) for stop in text.cget("tabs")] > tabs
        assert frame.winfo_height() > height
        assert text.yview() == (0.0, 1.0)
    finally:
        root.destroy()
