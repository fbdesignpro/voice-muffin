# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Atomic file replacement, including a destination another process holds open on Windows."""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from voice_muffin.core import file_replace
from voice_muffin.core.file_replace import replace_file

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows rename semantics")


@contextmanager
def held_open(path: Path) -> Iterator[None]:
    """Hold `path` open the way a scanner does: for reading, sharing read, write, and delete.

    Python's own `open` never shares delete, which blocks every rename; a
    scanner's handle only blocks the legacy one.
    """

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32.CreateFileW.argtypes = (
        ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
    )
    kernel32.CreateFileW.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
    generic_read, share_read_write_delete, open_existing = 0x80000000, 0x7, 3
    handle = kernel32.CreateFileW(
        str(path), generic_read, share_read_write_delete, None, open_existing, 0, None
    )
    if handle is None or handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())  # type: ignore[attr-defined]
    try:
        yield
    finally:
        kernel32.CloseHandle(handle)


def _pair(folder: Path, *, existing: str | None) -> tuple[Path, Path]:
    source = folder / ".store.json.new.tmp"
    source.write_text("new", encoding="utf-8")
    destination = folder / "store.json"
    if existing is not None:
        destination.write_text(existing, encoding="utf-8")
    return source, destination


def test_an_existing_destination_is_replaced_and_the_source_consumed(tmp_path: Path) -> None:
    source, destination = _pair(tmp_path, existing="old")
    replace_file(source, destination)
    assert destination.read_text(encoding="utf-8") == "new"
    assert not source.exists()


def test_a_missing_destination_is_created(tmp_path: Path) -> None:
    source, destination = _pair(tmp_path, existing=None)
    replace_file(source, destination)
    assert destination.read_text(encoding="utf-8") == "new"
    assert not source.exists()


def test_a_relative_destination_resolves_against_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pair(tmp_path, existing="old")
    monkeypatch.chdir(tmp_path)
    replace_file(Path(".store.json.new.tmp"), Path("store.json"))
    assert (tmp_path / "store.json").read_text(encoding="utf-8") == "new"


def test_a_failed_move_raises_and_leaves_the_destination_alone(tmp_path: Path) -> None:
    _, destination = _pair(tmp_path, existing="old")
    with pytest.raises(FileNotFoundError):
        replace_file(tmp_path / "never-written.tmp", destination)
    assert destination.read_text(encoding="utf-8") == "old"


def test_the_plain_rename_is_used_when_posix_semantics_are_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # FAT, exFAT, and most network shares refuse the POSIX-semantics rename.
    monkeypatch.setattr(file_replace, "_replace_with_posix_semantics", lambda *_: False)
    # Recorded, not performed: a real legacy rename over a just-written file
    # is exactly what a scanner intermittently denies on Windows.
    moves: list[tuple[Path, Path]] = []
    monkeypatch.setattr(file_replace.os, "replace", lambda *paths: moves.append(paths))
    source, destination = _pair(tmp_path, existing="old")
    replace_file(source, destination)
    assert moves == [(source, destination)]


@windows_only
def test_a_destination_another_handle_holds_open_is_still_replaced(tmp_path: Path) -> None:
    source, destination = _pair(tmp_path, existing="old")
    with held_open(destination):
        # `os.replace` is refused here with WinError 5 for as long as the handle exists.
        replace_file(source, destination)
        assert destination.read_text(encoding="utf-8") == "new"
    assert not source.exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["store.json"]


def test_move_if_absent_creates_the_destination(tmp_path: Path) -> None:
    source, destination = _pair(tmp_path, existing=None)
    file_replace.move_if_absent(source, destination)
    assert destination.read_text(encoding="utf-8") == "new"
    assert not source.exists()


def test_move_if_absent_never_replaces_an_existing_file(tmp_path: Path) -> None:
    source, destination = _pair(tmp_path, existing="winner")
    with pytest.raises(FileExistsError):
        file_replace.move_if_absent(source, destination)
    # The other writer's file and our stage both survive for the caller to report.
    assert destination.read_text(encoding="utf-8") == "winner"
    assert source.read_text(encoding="utf-8") == "new"


@windows_only
def test_move_if_absent_falls_back_to_a_non_replacing_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Filesystems without the POSIX rename still never overwrite here.
    # ERROR_INVALID_FUNCTION is what such a file system reports.
    monkeypatch.setattr(file_replace, "_posix_rename", lambda *_a, **_k: 1)
    source, destination = _pair(tmp_path, existing="winner")
    with pytest.raises(FileExistsError):
        file_replace.move_if_absent(source, destination)
    assert destination.read_text(encoding="utf-8") == "winner"
    second = tmp_path / "second"
    second.mkdir()
    fresh, target = _pair(second, existing=None)
    file_replace.move_if_absent(fresh, target)
    assert target.read_text(encoding="utf-8") == "new"
