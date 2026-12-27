# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Local reference client. One child, one model, one RPC at a time."""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import Future
from pathlib import Path
from typing import Any

from muffin_whisper import protocol
from muffin_whisper.protocol import Record


def clean_environment() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if k.upper() in {"SYSTEMROOT", "WINDIR", "TEMP", "TMP", "COMSPEC", "SYSTEMDRIVE"}}
    env.update(PYINSTALLER_RESET_ENVIRONMENT="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1", PATH="")
    return env


def command(exe: Path | None, flag: str) -> tuple[list[str], Path, dict[str, str]]:
    """Arguments, working folder and environment for the frozen decoder, or for None
    (a source checkout) this package under the current interpreter."""
    env = clean_environment()
    if exe is not None:
        exe = exe.resolve(strict=True)
        return [str(exe), flag], exe.parent, env
    # A venv's python.exe is a launcher that runs the base interpreter as a second
    # process, whose PID the replies would report. Start the base interpreter directly;
    # __PYVENV_LAUNCHER__ is how that launcher tells it to use the venv.
    base = Path(getattr(sys, "_base_executable", sys.executable))
    if base != Path(sys.executable):
        env["__PYVENV_LAUNCHER__"] = sys.executable
    # -I keeps the working folder and PYTHON* variables out of sys.path; -B matches
    # PYTHONDONTWRITEBYTECODE, which -I would ignore.
    return [str(base), "-I", "-B", "-m", "muffin_whisper", flag], base.parent, env


def discover(exe: Path | None) -> Record:
    if sys.platform != "win32":
        raise OSError("Windows only")
    args, cwd, env = command(exe, "--devices")
    result = subprocess.run(args, capture_output=True, cwd=cwd, env=env, timeout=8,
                            creationflags=subprocess.CREATE_NO_WINDOW, check=True)
    return json.loads(result.stdout)


class Job:
    """An unshared, non-inherited Windows job. Closing the last handle kills its members."""

    kernel: Any
    handle: ctypes.c_void_p

    def __init__(self, process: subprocess.Popen[bytes]):
        if sys.platform != "win32":
            raise OSError("Windows only")
        c = ctypes
        self.kernel = kernel = c.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.restype = c.c_void_p
        self.handle = c.c_void_p(kernel.CreateJobObjectW(None, None))
        # JOBOBJECT_EXTENDED_LIMIT_INFORMATION on Windows AMD64.
        limits = c.create_string_buffer(144)
        c.c_uint32.from_buffer(limits, 16).value = 0x2000  # KILL_ON_JOB_CLOSE
        if (not self.handle or not kernel.SetInformationJobObject(
                self.handle, 9, c.byref(limits), len(limits))
                or not kernel.AssignProcessToJobObject(
                    self.handle, c.c_void_p(int(vars(process)["_handle"])))):
            error = c.WinError(c.get_last_error())
            self.close()
            raise error

    def close(self) -> None:
        if self.handle:
            self.kernel.CloseHandle(self.handle)
            self.handle = ctypes.c_void_p()


class Peer:
    proc: subprocess.Popen[bytes]
    job: Job
    lock: threading.Lock
    sequence: int
    version: str

    def __init__(self, exe: Path | None, version: str):
        if sys.platform != "win32":
            raise OSError("Windows only")
        self.version = version
        self.loaded: Record = {}
        self.sequence = 0
        self.lock = threading.Lock()
        self.errors: deque[bytes] = deque(maxlen=32)
        args, cwd, env = command(exe, "--stdio")
        self.proc = subprocess.Popen(
            args, cwd=cwd, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            self.job = Job(self.proc)
        except BaseException:
            self.proc.kill()
            self.proc.wait(timeout=2)
            raise
        threading.Thread(target=self._drain, daemon=True).start()

    def _drain(self) -> None:
        assert self.proc.stderr
        while chunk := self.proc.stderr.read(2048):
            self.errors.append(chunk)

    def call(self, op: str, *, pcm: bytes = b"", timeout: float = 10, **params: Any) -> Record:
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("request in progress")
        try:
            self.sequence += 1
            msg = dict(op=op, id=self.sequence, **params)
            if op == "transcribe":
                msg["pcm_bytes"] = len(pcm)
            protocol.request(msg)
            sent: Future[None] = Future()
            received: Future[Record] = Future()

            def exchange() -> None:
                try:
                    assert self.proc.stdin and self.proc.stdout
                    protocol.send(self.proc.stdin, msg, pcm)
                    sent.set_result(None)
                    received.set_result(protocol.read(self.proc.stdout))
                except Exception as exc:  # noqa: BLE001 - report pipe errors to the caller.
                    (received if sent.done() else sent).set_exception(exc)

            threading.Thread(target=exchange, daemon=True).start()
            end = time.monotonic() + timeout
            sent.result(min(3, timeout))
            data = received.result(max(0, end - time.monotonic()))
            expected = msg if op == "load" else self.loaded
            result = protocol.response(data, msg, self.version, expected)
            if "pid" in result and result["pid"] != self.proc.pid:
                raise ValueError("wrong decoder PID")
            if op == "load":
                self.loaded = msg
            return result
        except Exception as exc:
            self.job.close()
            detail = b"".join(self.errors).decode(errors="replace")
            raise RuntimeError(f"{op}: {type(exc).__name__} {exc} {detail}") from exc
        finally:
            self.lock.release()

    def stop(self, deadline: float) -> bool:
        """Return whether graceful. Raise if termination could not be confirmed."""
        graceful = False
        try:
            if self.proc.poll() is None:
                self.call("close", timeout=min(1, max(0, deadline - time.monotonic())))
                self.proc.wait(timeout=min(1, max(0, deadline - time.monotonic())))
                graceful = True
        except (RuntimeError, subprocess.TimeoutExpired):
            pass
        finally:
            self.job.close()
        self.proc.wait(timeout=max(0, deadline - time.monotonic()))
        return graceful
