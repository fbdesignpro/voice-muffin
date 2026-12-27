# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Give CPython's fatal-error reporter a destination in a windowed process."""

from __future__ import annotations

import ctypes
import os
from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def capture_missing_stderr(report_fd: int) -> Iterator[None]:
    """Attach only a missing C stderr. A console or redirected pipe keeps its output."""
    crt = ctypes.CDLL("ucrtbase")
    iob = crt.__acrt_iob_func
    iob.argtypes = (ctypes.c_uint,)
    iob.restype = ctypes.c_void_p
    fileno = crt._fileno
    fileno.argtypes = (ctypes.c_void_p,)
    fileno.restype = ctypes.c_int
    stderr = iob(2)
    if fileno(stderr) >= 0:
        yield
        return

    # Detached pythonw has _fileno(stderr) == -2. dup2 onto fd 2 leaves that
    # FILE* unchanged. Py_FatalError writes to its fileno and disables faulthandler.
    reopen = crt._wfreopen_s
    reopen.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_wchar_p,
                       ctypes.c_wchar_p, ctypes.c_void_p)
    reopen.restype = ctypes.c_int

    def open_null_stream() -> None:
        stream = ctypes.c_void_p()
        error = reopen(ctypes.byref(stream), os.devnull, "abN", stderr)
        if error:
            raise OSError(error, os.strerror(error), os.devnull)

    # freopen_s opens disk files with restrictive sharing. Attach to NUL first,
    # then duplicate the already shareable report so it stays readable while running.
    open_null_stream()
    os.dup2(report_fd, fileno(stderr), inheritable=False)
    try:
        yield
    finally:
        # Release the report for uninstall and leave the CRT a valid stream
        # for any native messages during interpreter teardown.
        open_null_stream()
