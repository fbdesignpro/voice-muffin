# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""A toplevel that opens where it should and at its own size, on whichever monitor."""

from __future__ import annotations

from typing import Any

import customtkinter as ctk

from .assets import set_window_icon
from .monitor import WorkArea, kept_geometry, minimum_size, work_area

# How long a window may take to reach its size before whatever it has is accepted.
_PLACING_MS = 3000
# A drag moves a window many times a second; its monitor is looked at less often.
_FOLLOW_MONITOR_MS = 250


class PlacedToplevel(ctk.CTkToplevel):
    """Every Voice Muffin window that can open on a monitor other than the main one's.

    CTk creates a window at the main monitor's scaling and corrects it once it is
    elsewhere, by resizing it to the size it last saw. A window still on its way has
    only had CTk's default size, so it would collapse to that: too small to use, and
    with a saved position, every time.
    """

    # CTk may call `_set_scaling` while its own constructor runs.
    _placed = True
    _wanted = (200, 200)
    _smallest = (0, 0)
    _area: WorkArea
    _start = ""
    _monitor_after: str | None = None

    def __init__(self, master: Any, **kwargs: Any) -> None:
        super().__init__(master, **kwargs)
        set_window_icon(self)

    def open_at(self, geometry: str, area: WorkArea, smallest: tuple[int, int]) -> None:
        """Open with this geometry on the monitor with this area.

        It can never be made smaller than `smallest`, or than what the monitor it is
        on has room for, whichever is less.
        """

        width, height = geometry.split("+", 1)[0].split("x")
        self._start, self._area, self._smallest = geometry, area, smallest
        self._wanted, self._placed = (int(width), int(height)), False
        self.minsize(*minimum_size(smallest, area))
        self.geometry(geometry)
        self.bind("<Configure>", self._configured, add="+")
        self.after(_PLACING_MS, self._accept_size)

    def open_over(self, owner: Any, width: int, height: int) -> None:
        """Open in the middle of `owner`, so on its monitor and in front of the user."""

        area = work_area(owner)
        width, height = minimum_size((width, height), area)
        x = owner.winfo_rootx() + (owner.winfo_width() - round(width * area.scaling)) // 2
        y = owner.winfo_rooty() + (owner.winfo_height() - round(height * area.scaling)) // 2
        self.open_at(kept_geometry(width, height, x, y, area), area, (width, height))

    @property
    def reached_geometry(self) -> str:
        """Its geometry now, or the one it opened with if it never had its size.

        A size the window never reached is not one the user chose: saving it would
        make an accident of opening permanent.
        """

        # CTk's own geometry is logical. winfo_geometry is in physical pixels,
        # which CTk would scale again, so the window would grow at every reopen.
        return str(self.geometry()) if self._placed else self._start

    def _set_scaling(self, new_widget_scaling: float, new_window_scaling: float) -> None:
        if not self._placed:
            self._current_width, self._current_height = self._wanted
        super()._set_scaling(new_widget_scaling, new_window_scaling)

    def _configured(self, event: Any) -> None:
        # A toplevel also hears every widget inside it.
        if event.widget is not self:
            return
        if not self._placed:
            scaling = self._get_window_scaling()
            width, height = (round(value * scaling) for value in self._wanted)
            self._placed = (
                scaling == self._area.scaling
                and abs(event.width - width) <= 2
                and abs(event.height - height) <= 2
            )
        if self._monitor_after is None:
            self._monitor_after = self.after(_FOLLOW_MONITOR_MS, self._follow_monitor)

    def _follow_monitor(self) -> None:
        """Keep the smallest size at what the monitor the window is on has room for."""

        self._monitor_after = None
        area = work_area(self)
        if area != self._area and self._placed:
            self._area = area
            self.minsize(*minimum_size(self._smallest, area))

    def _accept_size(self) -> None:
        # A window manager may refuse the size; from here on it is the user's.
        self._placed = True


__all__ = ["PlacedToplevel"]
