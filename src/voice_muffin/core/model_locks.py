# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Nonblocking profile writer and generation reader locks, including same-process peers."""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import BinaryIO, Self

from .model_integrity import plain

if sys.platform == "win32":
    import ctypes
    import msvcrt
    from ctypes import wintypes

    from .data_lock import _Overlapped
else:
    import fcntl

_guard = threading.Lock()
_held: dict[Path, int] = {}


class Busy(OSError):
    pass


def _lock(stream: BinaryIO, exclusive: bool) -> None:
    if sys.platform == "win32":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = wintypes.HANDLE(msvcrt.get_osfhandle(stream.fileno()))
        if not kernel.LockFileEx(handle, 3 if exclusive else 1, 0, 1, 0,
                                 ctypes.byref(_Overlapped())):
            if ctypes.get_last_error() == 33:
                raise Busy("lock conflict")
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        try:
            fcntl.flock(stream, fcntl.LOCK_NB | (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH))
        except BlockingIOError as exc:
            raise Busy("lock conflict") from exc


class Lock:
    """One file handle per lease. Closing it releases the OS lock even on process death."""

    def __init__(self, path: Path, *, exclusive: bool, create: bool = False):
        self.path = plain(path).absolute()
        with _guard:
            count = _held.get(self.path, 0)
            if count < 0 or (exclusive and count):
                raise Busy(f"lock conflict: {path}")
            self.stream = path.open("a+b" if create else "rb")
            try:
                _lock(self.stream, exclusive)
            except BaseException:
                self.stream.close()
                raise
            _held[self.path] = -1 if exclusive else count + 1

    def close(self) -> None:
        with _guard:
            if not self.stream.closed:
                self.stream.close()
                count = _held.pop(self.path)
                if count > 1:
                    _held[self.path] = count - 1

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
