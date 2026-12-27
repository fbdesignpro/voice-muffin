# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Local Windows install identity and single-instance activation, before SDK startup."""

from __future__ import annotations

import ctypes
import hashlib
import os
import re
import sys
import tempfile
import time
from collections.abc import Mapping
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from xml.etree import ElementTree

from voice_muffin.core.user_data import USER_DATA_FOLDER_NAME, data_root_path
from voice_muffin.release_identity import PACK_ID

Kind = Literal["installed", "portable", "onedir"]


def canonical(path: Path) -> Path:
    return Path(os.path.normcase(str(path.resolve())))


def within(path: Path, root: Path) -> bool:
    return canonical(path).is_relative_to(canonical(root))


def disjoint(a: Path, b: Path) -> None:
    if within(a, b) or within(b, a):
        raise ValueError(f"overlapping application and data roots: {a}, {b}")


def known_local_appdata() -> Path:
    if sys.platform != "win32":
        raise OSError("Windows known folder is unavailable")
    # Resolve the user's known folder, not a caller-controlled environment variable.
    shell = ctypes.WinDLL("shell32", use_last_error=True)
    buffer = ctypes.create_unicode_buffer(32768)
    if shell.SHGetFolderPathW(None, 0x001C, None, 0, buffer):
        raise OSError("could not resolve Local AppData known folder")
    return Path(buffer.value)


def registered(root: Path) -> bool:
    if sys.platform != "win32":
        return False
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            "Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\" + PACK_ID) as key:
            location = winreg.QueryValueEx(key, "InstallLocation")[0]
            command = winreg.QueryValueEx(key, "UninstallString")[0]
        match = re.fullmatch(r'\s*"([^"]+)"\s+--uninstall\s*', command, re.IGNORECASE)
        return (match is not None and canonical(Path(location)) == canonical(root)
                and canonical(Path(match[1])) == canonical(root / "Update.exe"))
    except (OSError, ValueError, TypeError):
        return False


@dataclass(frozen=True)
class InstallLayout:
    kind: Kind
    root: Path
    current: Path

    @property
    def updater(self) -> Path:
        return self.root / "Update.exe"


def inspect_layout(executable: Path, local_appdata: Path | None = None) -> InstallLayout:
    executable = executable.absolute()
    current = executable.parent
    root = current.parent
    managed_parent = current.name.casefold() == "current" and (root / "Update.exe").exists()
    plain = InstallLayout("onedir", root if managed_parent else current, current)
    if PACK_ID.casefold() == USER_DATA_FOLDER_NAME.casefold():
        raise ValueError("install and personal data folder identities must differ")
    if current.name.casefold() != "current" or executable.name.casefold() != "voicemuffin.exe":
        return plain
    marker = root / ".portable"
    expected = (local_appdata or known_local_appdata()) / PACK_ID
    data = data_root_path()
    if marker.exists():
        disjoint(root, expected)
        disjoint(root, data)
    elif canonical(root) != canonical(expected):
        return plain
    else:
        disjoint(root, data)
    required = [executable, current / "sq.version", root / "Update.exe", root / "Voice Muffin.exe"]
    if (canonical(root) != Path(os.path.normcase(str(root.absolute())))
            or any(not p.is_file() or not within(p, root)
                   or canonical(p) != Path(os.path.normcase(str(p.absolute()))) for p in required)):
        return plain
    try:
        xml = ElementTree.fromstring((current / "sq.version").read_bytes())
        ids = [n.text for n in xml.iter() if n.tag.rsplit("}", 1)[-1].lower() == "id"]
        if ids != [PACK_ID]:
            return plain
    except (OSError, ValueError, ElementTree.ParseError):
        return plain
    packages = root / "packages"
    if (packages.exists() and (not packages.is_dir() or not within(packages, root)
            or canonical(packages) != Path(os.path.normcase(str(packages.absolute()))))):
        raise ValueError(f"redirected managed packages path: {packages}")
    if marker.is_file():
        if not within(marker, root):
            raise ValueError("redirected portable marker")
        try:
            with tempfile.NamedTemporaryFile(dir=root, prefix="vm-write-check-"):
                pass
            if packages.exists():
                with tempfile.NamedTemporaryFile(dir=packages, prefix="vm-write-check-"):
                    pass
        except OSError as exc:
            raise ValueError("Extract Voice Muffin into its own writable portable directory") from exc
        return InstallLayout("portable", root, current)
    if registered(root):
        try:
            with tempfile.NamedTemporaryFile(dir=root, prefix="vm-write-check-"):
                pass
        except OSError as exc:
            raise ValueError("The installed root is not writable") from exc
        return InstallLayout("installed", root, current)
    return plain


def validate_report_path(path: Path, current: Path) -> Path:
    report = path.resolve()
    root = current.parent if current.name.casefold() == "current" else current
    if within(report, root):
        raise ValueError(f"verification report cannot be inside application root: {report}")
    return report


def _within_checked(path: Path, root: Path) -> bool:
    try:
        return within(path, root)
    except (OSError, RuntimeError) as exc:
        # Fail closed: an unresolvable location cannot be proven separate.
        raise ValueError(f"cannot establish that {path} is outside {root}: {exc}") from exc


def validate_fixed_paths(root: Path) -> None:
    """Root separation and the fixed personal files, before any personal writer starts."""

    from voice_muffin.platform.windows.installed_uninstall import ROOT_FILES

    data = data_root_path()
    disjoint(data, root)
    for name in ROOT_FILES:
        if _within_checked(data / name, root):
            raise ValueError(f"user data {name} resolves inside application root: {(data / name).resolve()}")


def validate_effective_mapping(raw: Mapping[str, Any], root: Path) -> None:
    """Reject writable locations of one (base or merged) mapping inside the managed root.

    Called by the configuration loader before it opens any personal store, so
    the values checked are exactly the values used.
    """

    from voice_muffin.platform.windows.installed_uninstall import STORE_FILES

    data = data_root_path()
    disjoint(data, root)
    for table, default in (("lexicon", "lexicon"), ("commands", "commands"),
                           ("applications", "applications"), ("transcription", "transcription")):
        key = "punctuation_user_dir" if table == "transcription" else "data_dir"
        section = raw.get(table, {})
        value = section.get(key, "") if isinstance(section, Mapping) else ""
        # A wrongly typed value is left for configuration validation to report.
        configured = value.strip() if isinstance(value, str) else ""
        target = Path(configured) if configured else data / default
        setting = f"{table}.{key}"
        if _within_checked(target, root):
            raise ValueError(f"{setting} resolves inside application root: {target.resolve()}")
        for name in STORE_FILES[default]:
            if _within_checked(target / name, root):
                raise ValueError(f"{setting} resolves inside application root: {(target / name).resolve()}")
    debug = raw.get("debug", {})
    for key, value in (debug.items() if isinstance(debug, Mapping) else ()):
        if (key.endswith(("_path", "_dir")) and isinstance(value, str) and value.strip()
                and value != "debug_runs" and _within_checked(Path(value), root)):
            raise ValueError(f"debug.{key} resolves inside application root: {Path(value).resolve()}")


class InstanceElection:
    """Session-local mutex and auto-reset event; secondary never starts a worker."""

    kernel: Any
    event: int
    mutex: int
    primary: bool
    mapping: int
    pid_address: int

    def __init__(self, root: Path) -> None:
        if sys.platform != "win32":
            raise OSError("Windows instance election is unavailable")
        key = hashlib.sha256(str(canonical(root)).encode()).hexdigest()
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel = kernel
        kernel.CreateEventW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
        kernel.CreateEventW.restype = wintypes.HANDLE
        kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
        kernel.CreateMutexW.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.SetEvent.argtypes = [wintypes.HANDLE]
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        self.event = kernel.CreateEventW(None, False, False, f"Local\\VM.Show.{key}")
        if not self.event:
            raise OSError("could not create installed show event")
        self.mutex = kernel.CreateMutexW(None, True, f"Local\\VM.Instance.{key}")
        exists = ctypes.get_last_error() == 183
        if not self.mutex:
            kernel.CloseHandle(self.event)
            raise OSError("could not create installed instance mutex")
        kernel.ReleaseMutex.argtypes = [wintypes.HANDLE]
        self.primary = not exists or kernel.WaitForSingleObject(self.mutex, 0) in (0, 0x80)
        # Share only the primary PID, locally in this session, so a secondary
        # grants foreground permission to that process, not every application.
        kernel.CreateFileMappingW.argtypes = [
            wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
            wintypes.DWORD, wintypes.DWORD, wintypes.LPCWSTR,
        ]
        kernel.CreateFileMappingW.restype = wintypes.HANDLE
        kernel.MapViewOfFile.argtypes = [wintypes.HANDLE, wintypes.DWORD,
                                        wintypes.DWORD, wintypes.DWORD, ctypes.c_size_t]
        kernel.MapViewOfFile.restype = ctypes.c_void_p
        kernel.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
        self.mapping = kernel.CreateFileMappingW(ctypes.c_void_p(-1), None, 4, 0, 4,
                                                  f"Local\\VM.Pid.{key}")
        self.pid_address = kernel.MapViewOfFile(self.mapping, 2, 0, 0, 4) if self.mapping else 0
        if not self.pid_address:
            self.close()
            raise OSError("could not map the primary process identity")
        pid = wintypes.DWORD.from_address(self.pid_address)
        if self.primary:
            pid.value = os.getpid()
        else:
            deadline = time.monotonic() + 0.5
            while not pid.value and time.monotonic() < deadline:
                time.sleep(0.01)
            if pid.value:
                ctypes.WinDLL("user32").AllowSetForegroundWindow(pid.value)
            if not kernel.SetEvent(self.event):
                self.close()
                raise OSError("could not signal the running Voice Muffin")

    def requested(self) -> bool:
        return self.kernel.WaitForSingleObject(self.event, 0) == 0

    def close(self) -> None:
        if self.pid_address:
            if self.primary:
                wintypes.DWORD.from_address(self.pid_address).value = 0
            self.kernel.UnmapViewOfFile(self.pid_address)
        if self.mapping:
            self.kernel.CloseHandle(self.mapping)
        if self.primary:
            self.kernel.ReleaseMutex(self.mutex)
        self.kernel.CloseHandle(self.mutex)
        self.kernel.CloseHandle(self.event)


active_layout: InstallLayout | None = None
active_election: InstanceElection | None = None
startup_events: list[tuple[str, Any]] = []


def show_requested() -> bool:
    return active_election is not None and active_election.requested()
