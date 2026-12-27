# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The top-level windows a person could pick from, without a running runtime.

Used by the Applications window's "Add from open window": plain window
enumeration, no accessibility calls and no session.
"""

from __future__ import annotations

import ntpath
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass

from voice_muffin.context.model import WindowInfo


@dataclass(frozen=True)
class OpenWindow:
    title: str
    # The executable's name without ".exe", lowercased, as application entries name it.
    app_name: str
    executable: str


@dataclass(frozen=True)
class OpenWindows:
    windows: tuple[OpenWindow, ...] = ()
    # Why there is no list at all; empty when the list is complete.
    unavailable: str = ""


def pickable_windows(
    windows: tuple[WindowInfo, ...], *, exclude_process_id: int | None
) -> tuple[OpenWindow, ...]:
    """Visible titled windows of a known program, Voice Muffin's own left out."""

    picked: dict[tuple[str, str], OpenWindow] = {}
    for window in windows:
        executable = window.app_id or ""
        if (
            not window.is_visible
            or not window.title.strip()
            or not ntpath.isabs(executable)
            or (exclude_process_id is not None and window.process_id == exclude_process_id)
        ):
            continue
        entry = OpenWindow(window.title, window.app_name, executable)
        # One row per program and title: a program's twin windows are one choice.
        picked.setdefault((executable.casefold(), window.title), entry)
    # By program, then program file, and only then title: a program's windows sit together.
    return tuple(sorted(picked.values(), key=lambda value: (
        value.app_name.casefold(), value.executable.casefold(), value.title.casefold(),
    )))


def list_open_windows(
    *,
    exclude_process_id: int | None = None,
    capture: Callable[[], tuple[WindowInfo, ...]] | None = None,
) -> OpenWindows:
    """The open windows now; another platform says it has no list yet."""

    own = os.getpid() if exclude_process_id is None else exclude_process_id
    if capture is None:
        if sys.platform != "win32":
            return OpenWindows(unavailable="Picking an open window works on Windows only.")
        from voice_muffin.platform.windows.window_catalog import WindowCatalogReader

        def capture() -> tuple[WindowInfo, ...]:
            result = WindowCatalogReader().capture(None)
            if not result.enumeration_succeeded:
                raise OSError("; ".join(result.errors) or "window enumeration failed")
            return result.catalog.windows

    try:
        windows = capture()
    except OSError as exc:
        return OpenWindows(unavailable=f"The open windows could not be listed: {exc}")
    return OpenWindows(pickable_windows(windows, exclude_process_id=own))


__all__ = ["OpenWindow", "OpenWindows", "list_open_windows", "pickable_windows"]
