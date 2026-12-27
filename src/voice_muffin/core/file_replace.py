# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Atomic file replacement that survives another process holding the destination open.

`os.replace` is the usual last step of a temp-file write. On Windows it is the
legacy rename (`MoveFileExW`), which is refused with `ERROR_ACCESS_DENIED`
while *any* other handle to the destination exists, even one opened with full
sharing. Antivirus and indexing services open a file moments after it is
written, so replacing a store twice in quick succession failed intermittently
(measured 2026-10-01: 28 of 3000 replaces under the system temp folder, each
denial lasting about 2 ms).

A rename with POSIX semantics has no such restriction: the old file is unlinked
and lives on until its last handle closes, exactly as on Linux and macOS.
"""

from __future__ import annotations

import ctypes
import functools
import os
import sys
from pathlib import Path
from typing import Any

# winnt.h / winbase.h values for CreateFileW and SetFileInformationByHandle.
_DELETE = 0x00010000
_FILE_SHARE_READ_WRITE_DELETE = 0x00000007
_OPEN_EXISTING = 3
# Rename a symbolic link itself, never its target, as `os.replace` does.
_FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000
_FILE_RENAME_INFO_EX = 22
_FILE_RENAME_FLAG_REPLACE_IF_EXISTS = 0x00000001
_FILE_RENAME_FLAG_POSIX_SEMANTICS = 0x00000002
_ERROR_FILE_EXISTS = 80
_ERROR_ALREADY_EXISTS = 183


class _FileRenameInfo(ctypes.Structure):
    """`FILE_RENAME_INFO`; `file_name` really extends past the declared one character."""

    _fields_ = (
        ("flags", ctypes.c_uint32),
        ("root_directory", ctypes.c_void_p),
        ("file_name_length", ctypes.c_uint32),
        ("file_name", ctypes.c_wchar * 1),
    )


def replace_file(source: Path, destination: Path) -> None:
    """Move `source` over `destination` atomically, replacing it when it exists.

    Raises the same `OSError` as `os.replace` when the move cannot be made.
    """

    if _replace_with_posix_semantics(source, destination):
        return
    # Reached on every non-Windows platform, and on Windows whenever the POSIX
    # rename is refused: a file system without it (FAT, exFAT, most network
    # shares), a Windows older than 10 1607, or a genuine failure. The legacy
    # rename then either succeeds or raises the error the caller reports.
    os.replace(source, destination)


def move_if_absent(source: Path, destination: Path) -> None:
    """Move `source` to `destination` atomically only if nothing exists there.

    Raises FileExistsError when another writer created the destination first;
    that file is left untouched. Both paths must be on the same volume.
    """

    if sys.platform == "win32":
        error = _posix_rename(source, destination, replace=False)
        if error == 0:
            return
        if error in (_ERROR_FILE_EXISTS, _ERROR_ALREADY_EXISTS):
            raise FileExistsError(f"destination already exists: {destination}")
        # The legacy rename never replaces an existing file on Windows.
        os.rename(source, destination)
        return
    # A hard link fails if the name exists; then drop the temporary name.
    os.link(source, destination)
    os.unlink(source)


def _replace_with_posix_semantics(source: Path, destination: Path) -> bool:
    """Try the Windows POSIX-semantics rename; False means it was not performed."""

    if sys.platform != "win32":
        return False
    return _posix_rename(source, destination, replace=True) == 0


def _posix_rename(source: Path, destination: Path, *, replace: bool) -> int:
    """The Windows POSIX-semantics rename: 0 when done, else the Windows error code.

    The code is returned rather than left in the thread's last-error slot,
    which the following CloseHandle may overwrite.
    """

    if sys.platform != "win32":
        return -1
    kernel32 = _kernel32()
    # The rename target is resolved by the kernel, not against this process's
    # working directory, so it must be absolute.
    name = os.path.abspath(destination).encode("utf-16-le")
    name_offset = _FileRenameInfo.file_name.offset
    size = max(ctypes.sizeof(_FileRenameInfo), name_offset + len(name) + 2)
    buffer = ctypes.create_string_buffer(size)
    info = _FileRenameInfo.from_buffer(buffer)
    info.flags = _FILE_RENAME_FLAG_POSIX_SEMANTICS | (
        _FILE_RENAME_FLAG_REPLACE_IF_EXISTS if replace else 0
    )
    info.root_directory = None
    info.file_name_length = len(name)
    ctypes.memmove(ctypes.addressof(buffer) + name_offset, name, len(name))
    handle = kernel32.CreateFileW(
        os.fspath(source),
        _DELETE,
        _FILE_SHARE_READ_WRITE_DELETE,
        None,
        _OPEN_EXISTING,
        _FILE_FLAG_OPEN_REPARSE_POINT,
        None,
    )
    if handle is None or handle == ctypes.c_void_p(-1).value:
        return ctypes.get_last_error() or -1
    try:
        if kernel32.SetFileInformationByHandle(handle, _FILE_RENAME_INFO_EX, buffer, size):
            return 0
        return ctypes.get_last_error() or -1
    finally:
        kernel32.CloseHandle(handle)


@functools.cache
def _kernel32() -> Any:
    if sys.platform != "win32":
        raise OSError("kernel32 is only available on Windows")
    library = ctypes.WinDLL("kernel32", use_last_error=True)
    library.CreateFileW.argtypes = (
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    )
    library.CreateFileW.restype = ctypes.c_void_p
    library.SetFileInformationByHandle.argtypes = (
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint32,
    )
    library.SetFileInformationByHandle.restype = ctypes.c_int
    library.CloseHandle.argtypes = (ctypes.c_void_p,)
    library.CloseHandle.restype = ctypes.c_int
    return library


__all__ = ["move_if_absent", "replace_file"]
