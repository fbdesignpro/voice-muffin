# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Run a command on a Windows desktop of its own, where its windows are never shown.

The GUI tests open real windows. On the user's desktop those flash on the screen
and take the keyboard focus, and with it whatever is being typed or dictated. A
window on another desktop can do neither.
"""

from __future__ import annotations

import os
import subprocess
import sys
import uuid
from collections.abc import Sequence

_POLL_MS = 100
# How long an interrupted command gets to clean up before it is ended.
_INTERRUPT_GRACE_MS = 5_000


class PrivateDesktopError(OSError):
    """The command was not started; nothing has run."""


def run_on_private_desktop(command: Sequence[str]) -> int:
    """Run `command` to its end with this process's streams; returns its exit code.

    Raises `PrivateDesktopError` only before anything has started, so a caller
    may then run the command in the ordinary way without running it twice.
    """

    if sys.platform != "win32":
        raise PrivateDesktopError("private desktops exist on Windows only")
    import ctypes
    from ctypes import wintypes

    class StartupInfo(ctypes.Structure):
        _fields_ = (
            ("cb", wintypes.DWORD), ("reserved", wintypes.LPWSTR),
            ("desktop", wintypes.LPWSTR), ("title", wintypes.LPWSTR),
            ("x", wintypes.DWORD), ("y", wintypes.DWORD),
            ("x_size", wintypes.DWORD), ("y_size", wintypes.DWORD),
            ("x_chars", wintypes.DWORD), ("y_chars", wintypes.DWORD),
            ("fill", wintypes.DWORD), ("flags", wintypes.DWORD),
            ("show", wintypes.WORD), ("cb_reserved2", wintypes.WORD),
            ("reserved2", ctypes.c_void_p), ("stdin", wintypes.HANDLE),
            ("stdout", wintypes.HANDLE), ("stderr", wintypes.HANDLE),
        )

    class ProcessInformation(ctypes.Structure):
        _fields_ = (
            ("process", wintypes.HANDLE), ("thread", wintypes.HANDLE),
            ("process_id", wintypes.DWORD), ("thread_id", wintypes.DWORD),
        )

    class ExtendedLimits(ctypes.Structure):
        # JOBOBJECT_EXTENDED_LIMIT_INFORMATION; only the flags are ever set.
        _fields_ = (
            ("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64),
            ("flags", wintypes.DWORD), ("minimum", ctypes.c_size_t),
            ("maximum", ctypes.c_size_t), ("processes", wintypes.DWORD),
            ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD),
            ("scheduling", wintypes.DWORD), ("io", ctypes.c_uint64 * 6),
            ("memory", ctypes.c_size_t * 4),
        )

    # Private instances: prototypes set on the shared `ctypes.windll` would
    # change them for every other caller in the process.
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle, dword, flag = wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL
    user32.CreateDesktopW.argtypes = (
        wintypes.LPCWSTR, wintypes.LPCWSTR, ctypes.c_void_p, dword, dword, ctypes.c_void_p,
    )
    user32.CreateDesktopW.restype = handle
    user32.CloseDesktop.argtypes = (handle,)
    kernel32.GetCurrentProcess.restype = handle
    kernel32.GetStdHandle.argtypes = (dword,)
    kernel32.GetStdHandle.restype = handle
    kernel32.DuplicateHandle.argtypes = (
        handle, handle, handle, ctypes.POINTER(handle), dword, flag, dword,
    )
    kernel32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    kernel32.CreateJobObjectW.restype = handle
    kernel32.SetInformationJobObject.argtypes = (handle, ctypes.c_int, ctypes.c_void_p, dword)
    kernel32.AssignProcessToJobObject.argtypes = (handle, handle)
    kernel32.CreateProcessW.argtypes = (
        wintypes.LPCWSTR, wintypes.LPWSTR, ctypes.c_void_p, ctypes.c_void_p, flag, dword,
        ctypes.c_void_p, wintypes.LPCWSTR, ctypes.POINTER(StartupInfo),
        ctypes.POINTER(ProcessInformation),
    )
    kernel32.ResumeThread.argtypes = (handle,)
    kernel32.WaitForSingleObject.argtypes = (handle, dword)
    kernel32.TerminateProcess.argtypes = (handle, wintypes.UINT)
    kernel32.GetExitCodeProcess.argtypes = (handle, ctypes.POINTER(dword))
    kernel32.CloseHandle.argtypes = (handle,)

    def failure(what: str) -> PrivateDesktopError:
        return PrivateDesktopError(f"{what} failed: {ctypes.FormatError(ctypes.get_last_error())}")

    # One per run: runs at the same time must not see each other's windows.
    name = f"voice-muffin-tests-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    generic_all = 0x10000000
    desktop = user32.CreateDesktopW(name, None, None, 0, generic_all, None)
    if not desktop:
        raise failure("creating a private desktop")
    opened: list[int] = []
    info = ProcessInformation()
    try:
        startup = StartupInfo(cb=ctypes.sizeof(StartupInfo), desktop=name)
        for field, number in (("stdin", -10), ("stdout", -11), ("stderr", -12)):
            # `subprocess` cannot name a desktop, so it cannot pass these on either.
            copy = handle()
            own = kernel32.GetCurrentProcess()
            stream = kernel32.GetStdHandle(number & 0xFFFFFFFF)
            same_access = 2
            if stream and kernel32.DuplicateHandle(
                own, stream, own, ctypes.byref(copy), 0, True, same_access
            ):
                setattr(startup, field, copy.value)
                opened.append(int(copy.value or 0))
        startup.flags = 0x100 if opened else 0  # STARTF_USESTDHANDLES
        job = kernel32.CreateJobObjectW(None, None)
        if job:
            opened.append(int(job))
            # KILL_ON_JOB_CLOSE: if this process ends, however it ends, so do the
            # tests. Nobody could see them run on, let alone close their windows.
            limits = ExtendedLimits(flags=0x2000)
            kernel32.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
        for stream_object in (sys.stdout, sys.stderr):
            if stream_object is not None:
                stream_object.flush()
        line = ctypes.create_unicode_buffer(subprocess.list2cmdline(command))
        create_suspended = 0x4
        if not kernel32.CreateProcessW(
            None, line, None, None, True, create_suspended, None, None,
            ctypes.byref(startup), ctypes.byref(info),
        ):
            raise failure("starting the command")
        opened += [int(info.process), int(info.thread)]
        if job:
            # Before its first instruction, so nothing it starts can escape.
            kernel32.AssignProcessToJobObject(job, info.process)
        kernel32.ResumeThread(info.thread)
        try:
            # In slices: a single endless wait would not notice Ctrl+C.
            while kernel32.WaitForSingleObject(info.process, _POLL_MS):
                pass
        except KeyboardInterrupt:
            # The console sent it to the command too; let it finish its report.
            if kernel32.WaitForSingleObject(info.process, _INTERRUPT_GRACE_MS):
                kernel32.TerminateProcess(info.process, 130)
            raise
        code = dword()
        kernel32.GetExitCodeProcess(info.process, ctypes.byref(code))
        return int(code.value)
    finally:
        for value in opened:
            kernel32.CloseHandle(value)
        user32.CloseDesktop(desktop)


__all__ = ["PrivateDesktopError", "run_on_private_desktop"]
