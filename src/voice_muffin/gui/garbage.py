# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Runs garbage collection from Tk's event loop only.

Python can start a collection on any bytecode, also inside the window procedures
that Windows calls while Tk is running (``custom_frame``, ``window_resize``).
Dropping a Tk image, font or variable there calls Tk, which loses the thread state
Tkinter saved and ends the process with a fatal PyEval_RestoreThread error. Pausing
collection inside a procedure is too late: one already due starts on its first
bytecode. So automatic collection stays off while the GUI runs, and a Tk timer,
where such a call is safe, takes over its schedule.
"""

from __future__ import annotations

import gc
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

_INTERVAL_MS = 200
# A full collection walks everything alive, 10 to 20 ms with a manager open.
_FULL_INTERVAL_S = 60.0


@contextmanager
def manual_collection() -> Iterator[None]:
    """Keep automatic collection off, from before the first window to after the last."""

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


class TkGarbageCollector:
    """Collects what Python's own thresholds say is due, on a timer of ``root``."""

    def __init__(self, root: Any) -> None:
        self._root = root
        self._full_at = time.monotonic()
        root.after(_INTERVAL_MS, self._tick)

    def _tick(self) -> None:
        self._root.after(_INTERVAL_MS, self._tick)
        self.collect_due()

    def collect_due(self) -> int | None:
        """Collect the oldest generation that is due and return it."""

        due = [count > limit for count, limit in zip(gc.get_count(), gc.get_threshold(), strict=True)]
        now = time.monotonic()
        if due[2] and now - self._full_at >= _FULL_INTERVAL_S:
            self._full_at = now
            generation = 2
        elif due[1]:
            generation = 1
        elif due[0]:
            generation = 0
        else:
            return None
        gc.collect(generation)
        return generation


__all__ = ["TkGarbageCollector", "manual_collection"]
