# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TypeAlias

CaptureProgressReporter: TypeAlias = Callable[[str], None]


class _CaptureProgressState(threading.local):
    reporter: CaptureProgressReporter | None = None


_STATE = _CaptureProgressState()


@contextmanager
def capture_progress_scope(
    reporter: CaptureProgressReporter,
) -> Iterator[None]:
    """Bind one best-effort progress reporter to the current capture worker."""

    previous = _STATE.reporter
    _STATE.reporter = reporter
    try:
        yield
    finally:
        _STATE.reporter = previous


def report_capture_progress(stage: str) -> None:
    """Publish a non-sensitive capture breadcrumb without affecting capture."""

    reporter = _STATE.reporter
    if reporter is None:
        return
    try:
        reporter(stage)
    except Exception:  # noqa: BLE001 - diagnostics must remain best effort
        # Diagnostics must never turn a usable platform result into a failure.
        return


__all__ = [
    "CaptureProgressReporter",
    "capture_progress_scope",
    "report_capture_progress",
]
