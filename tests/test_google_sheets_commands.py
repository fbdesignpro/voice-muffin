# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import pytest

from voice_muffin.commands.loader import load_command_packs
from voice_muffin.commands.model import Chord, CommandSpec, OpKeyTap, OpSleep
from voice_muffin.commands.resolver import CommandResolver, TextResolution
from voice_muffin.context.model import ContextSnapshot, WindowCatalog, WindowInfo, WindowRef
from voice_muffin.recognition.grammar import grammar_words_for_specs

SHEETS_TITLE = "Budget - Google Sheets - Google Chrome"
SELECT_ROW = Chord("space", frozenset({"shift"}))
SELECT_COLUMN = Chord("space", frozenset({"ctrl"}))
INSERT = Chord("equal", frozenset({"ctrl", "alt"}))
DELETE = Chord("minus", frozenset({"ctrl", "alt"}))
# Each first move is the one that cannot stall at the sheet's top-left edge.
ROW_COLLAPSE = [Chord("right"), Chord("left")]
COLUMN_COLLAPSE = [Chord("down"), Chord("up")]


@pytest.fixture(scope="module")
def specs() -> tuple[CommandSpec, ...]:
    loaded = load_command_packs("config/commands")
    assert not loaded.has_errors, loaded.diagnostics
    return loaded.specs


def _resolve(specs: tuple[CommandSpec, ...], text: str, title: str) -> TextResolution:
    active = WindowRef("test", "active")
    snapshot = ContextSnapshot(
        snapshot_id="sheets-context",
        windows=WindowCatalog(
            active_window=active,
            windows=(WindowInfo(ref=active, app_name="chrome", title=title, is_active=True),),
        ),
    )
    return CommandResolver(specs).resolve(text, "sheets", snapshot)


@pytest.mark.parametrize(
    ("text", "command_id", "select", "edit", "count"),
    [
        ("insert row", "apps.google_sheets.insert_rows", SELECT_ROW, INSERT, 1),
        ("insert three rows", "apps.google_sheets.insert_rows", SELECT_ROW, INSERT, 3),
        ("insert rows 3", "apps.google_sheets.insert_rows", SELECT_ROW, INSERT, 3),
        ("delete row", "apps.google_sheets.delete_rows", SELECT_ROW, DELETE, 1),
        ("delete 2 rows", "apps.google_sheets.delete_rows", SELECT_ROW, DELETE, 2),
        ("delete rows five", "apps.google_sheets.delete_rows", SELECT_ROW, DELETE, 5),
        ("insert column", "apps.google_sheets.insert_columns", SELECT_COLUMN, INSERT, 1),
        ("insert four columns", "apps.google_sheets.insert_columns", SELECT_COLUMN, INSERT, 4),
        ("delete column", "apps.google_sheets.delete_columns", SELECT_COLUMN, DELETE, 1),
        ("delete columns two", "apps.google_sheets.delete_columns", SELECT_COLUMN, DELETE, 2),
    ],
)
def test_sheets_commands_select_the_line_then_repeat_the_sheets_shortcut(
    specs: tuple[CommandSpec, ...],
    text: str,
    command_id: str,
    select: Chord,
    edit: Chord,
    count: int,
) -> None:
    result = _resolve(specs, text, SHEETS_TITLE)

    assert result.rejection_reason is None
    assert result.matches[0].command_id == command_id
    assert result.plan is not None
    steps = [op for op in result.plan.ops if isinstance(op, (OpKeyTap, OpSleep))]
    assert len(steps) == 6
    *collapse, collapse_pause, selection, select_pause, action = steps
    # Shift+Space / Ctrl+Space on an already selected line deselects it, so the
    # selection first collapses to one cell by a there-and-back move along the line.
    assert all(isinstance(tap, OpKeyTap) and tap.repeat == 1 for tap in collapse)
    expected_collapse = ROW_COLLAPSE if select == SELECT_ROW else COLUMN_COLLAPSE
    assert [tap.chord for tap in collapse if isinstance(tap, OpKeyTap)] == expected_collapse
    # Sheets acts on whole selected rows or columns, so selection must precede the
    # edit, and it applies selections asynchronously, so each step needs a pause or
    # the edit key intermittently opens Sheets' insert/delete cells menu.
    assert isinstance(collapse_pause, OpSleep) and collapse_pause.ms > 0
    assert isinstance(selection, OpKeyTap) and (selection.chord, selection.repeat) == (select, 1)
    assert isinstance(select_pause, OpSleep) and select_pause.ms > 0
    assert isinstance(action, OpKeyTap) and (action.chord, action.repeat) == (edit, count)


@pytest.mark.parametrize(
    "title", ["Untitled - Notepad", "Report - Google Docs - Google Chrome", ""]
)
@pytest.mark.parametrize("text", ["insert row", "delete row", "delete three columns"])
def test_sheets_commands_do_not_apply_outside_google_sheets(
    specs: tuple[CommandSpec, ...], title: str, text: str
) -> None:
    result = _resolve(specs, text, title)

    assert not any(match.command_id.startswith("apps.google_sheets.") for match in result.matches)


@pytest.mark.parametrize(
    ("text", "command_id"),
    [("delete line", "core.editing.delete_lines"), ("delete three", "core.editing.delete_char")],
)
def test_existing_delete_commands_still_win_inside_google_sheets(
    specs: tuple[CommandSpec, ...], text: str, command_id: str
) -> None:
    result = _resolve(specs, text, SHEETS_TITLE)

    assert result.matches[0].command_id == command_id


def test_sheets_command_words_enter_the_recognition_grammar(
    specs: tuple[CommandSpec, ...],
) -> None:
    sheets = tuple(spec for spec in specs if spec.id.startswith("apps.google_sheets."))
    words = grammar_words_for_specs(sheets, directive_specs=())

    assert {"insert", "delete", "row", "rows", "column", "columns"} <= set(words)
