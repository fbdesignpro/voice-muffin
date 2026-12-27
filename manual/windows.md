# Windows and tabs

## Bring a window forward

Say **“switch to Notepad”** to bring an open Notepad window to the front.
You can also use words from a window title. Choose a distinctive part of the
title when several windows belong to the same app. The window must already
be open. You can [give it a nickname](customize.md#window-nicknames).

| Say | What Windows receives |
| --- | --- |
| “Switch” | Alt+Tab to return to the previous window |
| “Switch two” | Hold Alt while pressing Tab twice |
| “Swap” or “swap two” | Ctrl+Tab once or twice to move through tabs |
| “Re swap” | Ctrl+Shift+Tab to move back a tab |

To change the active window, say **“maximize window”**, **“restore window”**,
**“minimize window”** or **“close window”**. Save your work before closing.
Apps choose their own tab order and how to handle unsaved changes.

## Press a shortcut

Say **“press control shift s”** to send Ctrl+Shift+S. Try **“control right”**
to move forward one word or **“shift down two”** to extend a selection by
two lines in a text editor. For function keys use **“F twelve”** or
**“F ten repeat three”**. “F twenty three” means F23.

You can also say **“copy”**, **“paste”**, **“find”** or **“undo”**. These
use the application's own shortcuts, so the focused control matters.

## Chain several actions

Put compatible commands in one utterance without “and” between them.
The [command reference](commands.md) marks which commands can be chained.

- **“Copy tab paste”** copies a selection, tabs to the next field and pastes it.
- **“Home shift down two copy”** moves to the start of the line, extends a
  selection and copies it.
- **“Up five paste bold enter”** sends four shortcuts in order. In a blank
  spreadsheet, copy a cell containing `Total` and start at A10. The first
  two actions move to A5 and paste `Total`. The last two toggle bold and
  press Enter. With the usual settings the selection ends at A6.

Practice in a scratch document. If a shortcut opens a dialog or moves focus,
check where you landed before saying the next command. For a routine that
needs a delay, [make a macro](customize.md#macros).

## Google Sheets

From the spreadsheet grid, select a cell and say **“insert three rows”**
or **“insert column”**. Rows are added above the current row, columns to
the left. **“Delete rows two”** removes two rows starting at the current row.
These actions replace any existing selection. Specify a count explicitly
to affect more than one row or column.

Finish editing the cell first. These commands use Sheets shortcuts in
windows whose title includes ` - Google Sheets`. Dictating into a selected
cell replaces its contents. To change just part of the text, enter edit
mode in Sheets first.
