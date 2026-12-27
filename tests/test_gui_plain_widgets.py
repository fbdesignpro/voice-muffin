# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import subprocess
import sys
import tkinter
from datetime import date
from tkinter import TclError

import pytest

from voice_muffin.gui.plain_widgets import (
    MUTED_TEXT_COLOR,
    RULE_COLOR,
    CanvasTable,
    PlainLabel,
    TableCell,
    TableColumn,
    TableRow,
)
from voice_muffin.gui.theme import TABLE_BAND
from voice_muffin.gui.usage_stats import UsageStats
from voice_muffin.gui.usage_table import PHYSICAL_NOTE_KEY, UsageStatsTable

# Upper bound on native windows in the Home page. Each costs roughly 0.6 ms
# whenever Home is shown (1.5 ms the first time), and Home is rebuilt by Tk on
# every page switch, so this is a responsiveness budget rather than a style
# choice. Raise it only with a measured reason; Home had ~360 before CTk labels
# and the ~180-window statistics grid were replaced.
_HOME_WINDOW_BUDGET = 120


@pytest.mark.parametrize(
    "check", ["_check_plain_label", "_check_canvas_table", "_check_usage_table",
              "_check_home_window_budget"],
)
def test_real_widgets_in_subprocess(check: str) -> None:
    # Tk/CTk retain native interpreter/font state. Isolate real windows so later
    # GUI tests cannot encounter handles belonging to a destroyed interpreter.
    result = subprocess.run(
        [sys.executable, "-c",
         ("import sys, pytest; from tests import test_gui_plain_widgets as checks\n"
          "try:\n    getattr(checks, sys.argv[1])()\n"
          "except pytest.skip.Exception as exc:\n    print('TK_SKIP:', exc)\n"), check],
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    if result.stdout.startswith("TK_SKIP:"):
        pytest.skip(result.stdout)


def _root():  # type: ignore[no-untyped-def]
    import customtkinter as ctk

    try:
        root = ctk.CTk()
    except TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    root.withdraw()
    return root


def _mode_color(widget, color):  # type: ignore[no-untyped-def]
    return widget._apply_appearance_mode(color)


def _registered(widget) -> bool:  # type: ignore[no-untyped-def]
    import customtkinter as ctk

    callbacks = [
        callback
        for callbacks in ctk.ScalingTracker.window_widgets_dict.values()
        for callback in callbacks
    ]
    return (
        widget._set_appearance_mode in ctk.AppearanceModeTracker.callback_list
        and widget._set_scaling in callbacks
    )


def _check_plain_label() -> None:
    import customtkinter as ctk

    root = _root()
    try:
        card = ctk.CTkFrame(root)
        card.pack()
        label = PlainLabel(card, text="one", height=20)
        label.grid(row=0, column=0, padx=10, pady=(1, 6))
        reference = ctk.CTkLabel(card, text="one", height=20)
        reference.grid(row=1, column=0)
        root.update_idletasks()
        scaling = label._get_widget_scaling()

        assert label.winfo_children() == []
        # Blends into the card exactly like a transparent CTkLabel.
        assert label.cget("bg") == _mode_color(card, card.cget("fg_color"))
        assert label.cget("fg") == _mode_color(
            card, ctk.ThemeManager.theme["CTkLabel"]["text_color"]
        )
        # Honors the minimum height for short text and grows with wrapped text,
        # at several scales so both even and odd spare heights occur. Tk pads
        # labels symmetrically, so an odd spare pixel rounds up by one.
        for trial in (scaling, 1.0, 1.25):
            for widget in (label, reference):
                widget._set_scaling(trial, trial)
            for text in ("one", "one\ntwo", "one"):
                label.configure(text=text)
                reference.configure(text=text)
                root.update_idletasks()
                assert 0 <= label.winfo_reqheight() - reference.winfo_reqheight() <= 1
                assert label.winfo_reqheight() >= int(20 * trial)
        for widget in (label, reference):
            widget._set_scaling(scaling, scaling)

        label.configure(text_color=("#010203", "#040506"))
        label._set_appearance_mode("dark")
        assert label.cget("fg") == "#040506"
        assert label.cget("bg") == card.cget("fg_color")[1]
        label._set_appearance_mode("light")
        assert label.cget("fg") == "#010203"
        assert label.cget("bg") == card.cget("fg_color")[0]

        # Grid padding is logical like a CTk widget's and follows DPI changes,
        # including while the label is removed from the grid.
        assert label.grid_info()["padx"] == int(10 * scaling)
        label._set_scaling(2.0, 2.0)
        assert label.grid_info()["padx"] == 20
        assert label.grid_info()["pady"] == (2, 12)
        assert "-26" in str(tkinter.Label.cget(label, "font"))
        label.grid_remove()
        label._set_scaling(1.0, 1.0)
        label.grid()
        assert label.grid_info()["padx"] == 10
        assert label.grid_info()["row"] == 0

        assert _registered(label)
        label.destroy()
        assert not _registered(label)
    finally:
        root.destroy()


def _table(master, **options):  # type: ignore[no-untyped-def]
    columns = (
        TableColumn(40, pad=(4, 10)),
        TableColumn(12, pad=(5, 5), rule=True),
        TableColumn(30),
        TableColumn(30),
    )
    rows = (
        TableRow(
            (TableCell(2, "Group", key="group", span=2, anchor="center", style="header"),),
            pady=(2, 0),
        ),
        TableRow((TableCell(2, "Count", key="sub", anchor="center", style="muted"),)),
        TableRow((
            TableCell(0, "Alpha", anchor="w", key="alpha"),
            TableCell(2, "7", key="a1"),
            TableCell(3, "12,345", key="a2"),
        )),
        TableRow(rule=True, pady=(3, 3)),
        TableRow(
            (
                TableCell(0, "Beta", anchor="w"),
                TableCell(2, "310", key="b1"),
                TableCell(3, "1", key="b2"),
            ),
            band=True,
        ),
        TableRow(
            (TableCell(0, "", key="note", span=4, anchor="w"),), key="note", visible=False,
            band=True,
        ),
    )
    return CanvasTable(
        master, columns=columns, rows=rows, vertical_rule_rows=(0, 4), band_color=TABLE_BAND,
        **options,
    )


def _check_canvas_table() -> None:
    import customtkinter as ctk

    root = _root()
    try:
        card = ctk.CTkFrame(root)
        card.pack()
        table = _table(card)
        table.grid(row=0, column=0)

        def box(key):  # type: ignore[no-untyped-def]
            return table.bbox(table.item(key))

        assert table.winfo_children() == []
        # Right-aligned cells in a column share their right edge.
        assert box("a1")[2] == box("b1")[2]
        assert box("a2")[2] == box("b2")[2]
        # A centred header sits over the middle of the columns it spans.
        left, _ = table.column_bounds(2)
        _, right = table.column_bounds(3)
        header_x, _ = table.coords(table.item("group"))
        assert abs(header_x - (left + right) / 2) <= 1

        # A value wider than its column widens it without overlapping neighbours.
        width = table.winfo_reqwidth()
        table.set_texts({"a1": "1234567890123"})
        assert table.winfo_reqwidth() > width
        assert box("a1")[2] == box("b1")[2]
        assert box("a1")[2] < box("a2")[0]
        assert box("alpha")[2] < box("a1")[0]

        # Unchanged texts do not touch the canvas.
        calls: list[object] = []
        original = table.itemconfigure

        def counting(*args, **kwargs):  # type: ignore[no-untyped-def]
            calls.append(args)
            return original(*args, **kwargs)

        table.itemconfigure = counting
        table.set_texts({"a1": "1234567890123", "b2": "1"})
        assert calls == []
        del table.itemconfigure

        # Multi-line cells grow their row and stay right-aligned.
        height = table.winfo_reqheight()
        table.set_texts({"b2": "first\nsecond"})
        assert table.winfo_reqheight() > height
        assert box("a2")[2] == box("b2")[2]
        table.set_texts({"b2": "1"})
        assert table.winfo_reqheight() == height

        # A band fills its whole row, padding included, beneath the row's text.
        beta_band, note_band = table.find_withtag("band")
        bx0, by0, bx1, by1 = table.coords(beta_band)
        _, ty0, _, ty1 = box("b1")
        assert (bx0, bx1) == (0, table.winfo_reqwidth())
        assert by0 <= ty0 and ty1 <= by1
        assert table.find_overlapping(*box("b1"))[0] == beta_band

        # Hidden rows take no space until shown, their bands included.
        assert table.itemcget(note_band, "state") == "hidden"
        assert table.itemcget(table.item("note"), "state") == "hidden"
        table.set_texts({"note": "Shown later"})
        assert table.winfo_reqheight() == height
        table.set_row_visible("note", True)
        assert table.row_visible("note")
        assert table.itemcget(note_band, "state") == "normal"
        assert table.winfo_reqheight() > height
        table.set_row_visible("note", False)
        assert table.winfo_reqheight() == height

        # Appearance changes recolour the surface, text, and rules.
        rules = table.find_withtag("rule")
        assert len(rules) == 2  # one horizontal, one vertical
        text_color = ctk.ThemeManager.theme["CTkLabel"]["text_color"]
        for mode, index in (("dark", 1), ("light", 0)):
            table._set_appearance_mode(mode)
            assert table.cget("bg") == card.cget("fg_color")[index]
            assert table.itemcget(table.item("a1"), "fill") == text_color[index]
            assert table.itemcget(table.item("sub"), "fill") == MUTED_TEXT_COLOR[index]
            assert all(table.itemcget(rule, "fill") == RULE_COLOR[index] for rule in rules)
            assert table.itemcget(beta_band, "fill") == TABLE_BAND[index]

        # DPI changes rescale fonts, padding, and rule thickness.
        width = table.winfo_reqwidth()
        table._set_scaling(3.0, 3.0)
        assert "-39" in str(table.itemcget(table.item("a1"), "font"))
        assert table.winfo_reqwidth() > width
        x0, y0, x1, y1 = table.coords(table.find_withtag("rule")[0])
        assert min(x1 - x0, y1 - y0) == 6
        assert box("a1")[2] == box("b1")[2]

        # Section rules can scale and change colour independently of the columns.
        section = ("#774422", "#aa8855")
        custom = _table(card, rule_width=1, horizontal_rule_width=2.5,
                        horizontal_rule_color=section)
        custom._set_scaling(2.0, 2.0)
        horizontal, = custom.find_withtag("horizontal_rule")
        vertical, = custom.find_withtag("vertical_rule")
        _, top, _, bottom = custom.coords(horizontal)
        left, _, right, _ = custom.coords(vertical)
        assert (bottom - top, right - left) == (5, 2)
        for mode, index in (("dark", 1), ("light", 0)):
            custom._set_appearance_mode(mode)
            assert custom.itemcget(horizontal, "fill") == section[index]
            assert custom.itemcget(vertical, "fill") == RULE_COLOR[index]

        assert _registered(table)
        table.destroy()
        assert not _registered(table)
    finally:
        root.destroy()


def _check_usage_table() -> None:
    import customtkinter as ctk

    root = _root()
    try:
        card = ctk.CTkFrame(root)
        card.pack()
        stats = UsageStats.empty(date(2026, 8, 28))
        for audio_ms in (500.0, 90_000.0):
            stats = stats.add("text", audio_ms, today=date(2026, 8, 28))

        gated = UsageStatsTable(card, physical_keys=False)
        gated.render(stats, physical_status="performance_not_verified")
        assert gated.text(("text", "today", "count")) == "2"
        assert gated.text(("total", "all_time", "audio")) == "1m 30s"
        assert gated.text(("voice_muffin_keys", "today", "count")) == "0"
        with pytest.raises(KeyError):
            gated.item(("physical_keys", "today", "count"))
        # The note explains a failing physical monitor, never a gated-off one.
        assert not gated.row_visible(PHYSICAL_NOTE_KEY)
        # Counts and durations line up on the right edge of their columns.
        for metric in ("count", "audio"):
            edges = {
                gated.bbox(gated.item((category, "month", metric)))[2]
                for category in ("total", "text", "command", "false_start", "awaken_check")
            }
            assert len(edges) == 1

        enabled = UsageStatsTable(card, physical_keys=True)
        enabled.render(stats, physical_status="hook_failed")
        assert enabled.row_visible(PHYSICAL_NOTE_KEY)
        assert enabled.text(PHYSICAL_NOTE_KEY) == "Physical key monitoring unavailable: hook_failed"
        enabled.render(stats, physical_status="ready")
        assert not enabled.row_visible(PHYSICAL_NOTE_KEY)
        assert enabled.text(("physical_keys", "all_time", "count")) == "0"
    finally:
        root.destroy()


def _check_home_window_budget() -> None:
    import customtkinter as ctk

    from voice_muffin.gui.flat_widgets import PaperScrollableFrame
    from voice_muffin.gui.layout import GuiLayout
    from voice_muffin.gui.preferences import GuiPreferences
    from voice_muffin.gui.presenter import Presenter
    from voice_muffin.gui.shell import VoiceMuffinShell

    shell = object.__new__(VoiceMuffinShell)
    try:
        ctk.CTk.__init__(shell)
    except TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    try:
        shell.withdraw()
        shell._preferences = GuiPreferences()
        shell._show_home_diagnostics = False
        shell._presenter = Presenter()
        shell._home_page = PaperScrollableFrame(shell, layout=GuiLayout(shell))
        shell._home_page.pack(fill="both", expand=True)
        shell._build_home_page()

        windows = 0
        pending = list(shell._home_page.winfo_children())
        while pending:
            widget = pending.pop()
            # Menus are posted on demand, not mapped with the page.
            if not isinstance(widget, tkinter.Menu):
                windows += 1
            pending.extend(widget.winfo_children())
        assert windows <= _HOME_WINDOW_BUDGET, windows
    finally:
        shell.destroy()
