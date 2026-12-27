# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""A short per-profile lock serializing cooperating settings writers (M138).

Independent of the shared lifetime data lock, which allows many copies at
once and so cannot order their saves. Held only around the final
compare-and-publish step, never while a model loads. A text editor does not
take it; the byte comparison inside the lock detects such edits.
"""

from __future__ import annotations

import hashlib
import os
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

_DEFAULT_TIMEOUT_S = 5.0
_RETRY_S = 0.02
_guard = threading.Lock()
_process_locks: dict[str, threading.Lock] = {}


def settings_lock_path(data_root: Path) -> Path:
    """Beside the data lock, outside the data folder, so it never blocks its removal."""

    key = hashlib.sha256(os.path.normcase(str(data_root.absolute())).encode("utf-8")).hexdigest()
    return data_root.parent / f".voice-muffin-settings-{key}.lock"


@contextmanager
def settings_writer_lock(data_root: Path, *, timeout: float = _DEFAULT_TIMEOUT_S) -> Iterator[None]:
    """Exclusive across threads and processes; raises TimeoutError when contended."""

    key = os.path.normcase(str(data_root.absolute()))
    with _guard:
        local = _process_locks.setdefault(key, threading.Lock())
    if not local.acquire(timeout=timeout):
        raise TimeoutError(f"another save of the settings in {data_root} is in progress")
    try:
        location = settings_lock_path(data_root)
        location.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(location, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            _lock(descriptor, time.monotonic() + timeout, data_root)
            try:
                yield
            finally:
                _unlock(descriptor)
        finally:
            os.close(descriptor)
    finally:
        local.release()


def _lock(descriptor: int, deadline: float, data_root: Path) -> None:
    while True:
        try:
            if sys.platform == "win32":
                import msvcrt

                os.lseek(descriptor, 0, os.SEEK_SET)
                msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except OSError:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"another Voice Muffin copy is saving the settings in {data_root}"
                ) from None
            time.sleep(_RETRY_S)


def _unlock(descriptor: int) -> None:
    if sys.platform == "win32":
        import msvcrt

        os.lseek(descriptor, 0, os.SEEK_SET)
        msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(descriptor, fcntl.LOCK_UN)


__all__ = ["settings_lock_path", "settings_writer_lock"]
