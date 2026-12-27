# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Cross-session Windows data lock. A process holds it until its last writer exits."""

from __future__ import annotations

import ctypes
import hashlib
import os
import sys
import threading
from ctypes import wintypes
from pathlib import Path
from typing import Any

_guard = threading.RLock()
_locks: dict[Path, _DataLock] = {}
_unacknowledged: set[str] = set()


class _Overlapped(ctypes.Structure):
    _fields_ = [
        ("internal", ctypes.c_size_t), ("internal_high", ctypes.c_size_t),
        ("offset", wintypes.DWORD), ("offset_high", wintypes.DWORD),
        ("event", wintypes.HANDLE),
    ]


class _DataLock:
    kernel: Any
    handle: int
    exclusive: bool

    def __init__(self, root: Path) -> None:
        if sys.platform != "win32":
            raise OSError("Windows data locks are unavailable")
        key = hashlib.sha256(str(root).encode("utf-8")).hexdigest()
        location = root.parent / f".voice-muffin-data-{key}.lock"
        location.parent.mkdir(parents=True, exist_ok=True)
        if location.is_symlink() or location.is_junction():
            raise ValueError(f"redirected Voice Muffin data lock: {location}")
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel = kernel
        kernel.CreateFileW.argtypes = [
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
        ]
        kernel.CreateFileW.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.LockFileEx.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
                                     wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(_Overlapped)]
        kernel.UnlockFileEx.argtypes = [wintypes.HANDLE, wintypes.DWORD,
                                       wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(_Overlapped)]
        self.handle = kernel.CreateFileW(str(location), 0xC0000000, 3, None, 4, 0x80, None)
        if self.handle == ctypes.c_void_p(-1).value:
            raise OSError("could not open Voice Muffin personal data lock")
        self.exclusive = False
        if not self.lock(False, offset=1):
            self.close()
            raise PermissionError("Voice Muffin personal data is in use or transitioning")
        acquired = self.lock(False)
        self.unlock(offset=1)
        if not acquired:
            self.close()
            raise PermissionError("Voice Muffin personal data is in use for deletion")

    def lock(self, exclusive: bool, *, offset: int = 0) -> bool:
        result = self.kernel.LockFileEx(self.handle, 3 if exclusive else 1,
                                        0, 1, 0, ctypes.byref(_Overlapped(offset=offset)))
        if result and offset == 0:
            self.exclusive = exclusive
        return bool(result)

    def unlock(self, *, offset: int = 0) -> None:
        if not self.kernel.UnlockFileEx(self.handle, 0, 1, 0,
                                        ctypes.byref(_Overlapped(offset=offset))):
            raise OSError("could not unlock Voice Muffin personal data")

    def upgrade(self) -> bool:
        if self.exclusive:
            return True
        # A separate transition byte prevents another upgrader or opener from
        # racing the shared -> exclusive transition. Existing readers retain
        # their shared data lock, so they always veto deletion.
        if not self.lock(True, offset=1):
            return False
        try:
            self.unlock()
            if self.lock(True):
                # Retain the transition gate for the entire exclusive period.
                return True
            if not self.lock(False):
                raise PermissionError("could not restore shared data lock")
            return False
        finally:
            if not self.exclusive:
                self.unlock(offset=1)

    def downgrade(self) -> None:
        if not self.exclusive:
            return
        try:
            self.unlock()
            if not self.lock(False):
                raise PermissionError("could not restore shared data lock")
        finally:
            self.unlock(offset=1)

    def close(self) -> None:
        self.kernel.CloseHandle(self.handle)


def _key(root: Path) -> Path:
    return Path(os.path.normcase(str(root.resolve())))


def ensure_shared(root: Path) -> None:
    if sys.platform == "win32":
        with _guard:
            key = _key(root)
            if key not in _locks:
                _locks[key] = _DataLock(key)


def acquire_exclusive(root: Path) -> bool:
    if sys.platform != "win32":
        return False
    with _guard:
        ensure_shared(root)
        return _locks[_key(root)].upgrade()


def downgrade(root: Path) -> None:
    with _guard:
        if (lock := _locks.get(_key(root))) is not None:
            lock.downgrade()


def release(root: Path) -> None:
    with _guard:
        if (lock := _locks.pop(_key(root), None)) is not None:
            lock.close()


def release_all() -> None:
    with _guard:
        for lock in _locks.values():
            lock.close()
        _locks.clear()
        _unacknowledged.clear()


def note_unacknowledged_writer(name: str) -> None:
    # A retired writer may finish late, after its environment was dropped.
    with _guard:
        _unacknowledged.add(name)


def unacknowledged_writers() -> tuple[str, ...]:
    with _guard:
        return tuple(sorted(_unacknowledged))
