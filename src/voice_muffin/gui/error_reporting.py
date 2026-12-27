# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Persistent callback diagnostics, including windowed launches without stderr."""

from __future__ import annotations

import os
import subprocess
import sys
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType

from voice_muffin.core.file_replace import replace_file
from voice_muffin.core.user_data import user_data_dir

_MAX_REPORT_BYTES = 1_048_576
# ERROR_NO_ASSOCIATION: no application is associated with the file's type.
_NO_ASSOCIATION = 1155


def gui_log_folder() -> Path:
    """Return the shared folder for persistent GUI diagnostics and state."""

    return user_data_dir()


def print_gui_notice(message: str) -> None:
    """A terminal detached after launch cannot decide whether the GUI exits."""
    if sys.stderr is not None:
        try:
            print(message, file=sys.stderr, flush=True)
        except (OSError, ValueError):
            pass  # The pipe or console can close while the window keeps running.


def open_gui_log_folder(
    *,
    opener: Callable[[str], object] | None = None,
) -> Path:
    """Create the diagnostics folder and ask Windows Explorer to display it."""

    folder = gui_log_folder()
    folder.mkdir(parents=True, exist_ok=True)
    open_folder(folder, opener=opener)
    return folder


def open_folder(folder: Path, *, opener: Callable[[str], object] | None = None) -> None:
    """Show one existing folder in the file manager."""

    selected_opener = opener if opener is not None else getattr(os, "startfile", None)
    if selected_opener is None:
        raise OSError("opening the log folder requires Windows Explorer")
    # startfile uses the registered directory handler and returns immediately.
    selected_opener(str(folder))


def open_file(path: Path, *, opener: Callable[[str], object] | None = None) -> None:
    """Open one existing file in the program the user edits such files with."""

    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist")
    selected_opener = opener if opener is not None else getattr(os, "startfile", None)
    if selected_opener is None:
        raise OSError("opening a file requires Windows Explorer")
    try:
        selected_opener(str(path))
    except OSError as exc:
        if getattr(exc, "winerror", None) != _NO_ASSOCIATION:
            raise
        # A computer that never opened a .json file has no program for one.
        subprocess.Popen(["notepad.exe", str(path)])


def write_gui_error(
    exc_type: type[BaseException],
    exc: BaseException,
    tb: TracebackType | None,
    *,
    context: str,
    path: Path | None = None,
) -> Path:
    """Append exact evidence and keep one previous log to bound repeat failures."""

    report_path = path or gui_log_folder() / "gui-errors.log"
    report = (
        f"\nvoice_muffin_gui_error time={datetime.now(UTC).isoformat()} {context}\n"
        + "".join(traceback.format_exception(exc_type, exc, tb))
    ).encode("utf-8", errors="backslashreplace")
    append_gui_report(report_path, report)
    return report_path


def write_microphone_diagnostic(line: str, *, path: Path | None = None) -> Path:
    """Keep changed volume evidence available in windowed and portable launches."""
    report_path = path or gui_log_folder() / "microphone.log"
    report = f"{datetime.now(UTC).isoformat()} {line}\n".encode()
    append_gui_report(report_path, report)
    return report_path


def append_gui_report(path: Path, report: bytes) -> None:
    """Keep one predecessor and append the entire record, including large tracebacks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if path.stat().st_size + len(report) > _MAX_REPORT_BYTES:
            replace_file(path, path.with_name(path.name + ".1"))
    except (FileNotFoundError, PermissionError):
        # Another process may hold a readable log open on Windows. Keep appending
        # if rotation is unavailable; the actual write still reports any error.
        pass
    with path.open("ab") as output:
        output.write(report)


def write_gui_font_diagnostic(line: str, *, path: Path | None = None) -> Path:
    """Retain the latest startup font evidence even for the windowed executable."""
    report_path = path or gui_log_folder() / "gui-fonts.log"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(f"{datetime.now(UTC).isoformat()} {line}\n", encoding="utf-8")
    return report_path
