# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Exact tree and bounded archive checks shared by the builder and managed store."""

from __future__ import annotations

import hashlib
import os
import stat
import zipfile
from collections.abc import Callable, Iterable
from pathlib import Path

from .model_catalog import Archive, File, safe_name, unique_paths

CHUNK = 1024 * 1024


def plain(path: Path) -> Path:
    # resolve() alone would silently accept redirects inside the profile.
    for part in (*reversed(path.absolute().parents), path.absolute()):
        try:
            info = part.lstat()
        except FileNotFoundError:
            break
        if (stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise OSError(f"redirected path: {part}")
        if not stat.S_ISDIR(info.st_mode) and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1):
            raise OSError(f"not a private regular file: {part}")
    return path


def digest(path: Path, limit: int | None = None) -> str:
    with path.open("rb") as stream:
        if limit is None:
            return hashlib.file_digest(stream, "sha256").hexdigest()
        result = hashlib.sha256()
        while limit and (chunk := stream.read(min(CHUNK, limit))):
            result.update(chunk)
            limit -= len(chunk)
        return result.hexdigest()


def check_file(path: Path, file: File) -> None:
    size = plain(path).stat().st_size
    if size != file.size:
        raise ValueError(f"{path}: expected_bytes={file.size} actual_bytes={size}")
    actual = digest(path)
    if actual != file.sha256:
        raise ValueError(f"{path}: hash_mismatch expected_sha256={file.sha256} actual_sha256={actual}")


def inventory(root: Path, *, source: bool = False) -> set[str]:
    names: set[str] = set()

    def visit(folder: Path) -> None:
        for path in folder.iterdir():
            if plain(path).is_dir():
                if not source or path.name not in {".cache", "__pycache__"}:
                    visit(path)
            else:
                names.add(path.relative_to(root).as_posix())

    visit(plain(root))
    return names


def check_tree(root: Path, files: Iterable[File], *, source: bool = False) -> None:
    pins = tuple(files)
    expected = {f.name for f in pins}
    actual = inventory(root, source=source)
    if expected != actual:
        raise ValueError(f"{root}: missing={sorted(expected-actual)} extra={sorted(actual-expected)}")
    for file in pins:
        check_file(root / file.name, file)


def extract(path: Path, archive: Archive, root: Path, *,
            check: Callable[[int], None] = lambda _count: None) -> None:
    """Verify first, then stream only reviewed members to exclusive destinations."""
    check_file(path, archive.file)
    with zipfile.ZipFile(path) as package:
        wanted = {m.path for m in archive.members}
        entries = package.infolist()
        names: list[str] = []
        dirs: set[str] = set()
        for item in entries:
            name = item.filename.removesuffix("/")
            safe_name(name)
            if item.orig_filename != item.filename:
                raise ValueError(f"ambiguous archive path: {item.orig_filename}")
            kind = stat.S_IFMT(item.external_attr >> 16)
            if item.is_dir():
                if (kind not in (0, stat.S_IFDIR) or name.casefold() in dirs or
                        (archive.tags is None and not any(n.startswith(name + "/") for n in wanted))):
                    raise ValueError(f"unexpected directory: {name}")
                dirs.add(name.casefold())
            elif kind in (0, stat.S_IFREG):
                names.append(name)
            else:
                raise ValueError(f"non-regular member: {name}")
        unique_paths(names)
        if (dirs.intersection(n.casefold() for n in names) or not wanted <= set(names)
                or (archive.tags is None and wanted != set(names))):
            raise ValueError("unexpected archive inventory")
        for member in archive.members:
            file = member.installed
            if package.getinfo(member.path).file_size != file.size:
                raise ValueError(f"expanded size differs: {member.path}")
            target = plain(root / file.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            remaining = file.size
            with package.open(member.path) as src, target.open("xb") as dst:
                while chunk := src.read(min(CHUNK, remaining + 1)):
                    check(len(chunk))
                    remaining -= len(chunk)
                    if remaining < 0:
                        raise ValueError(f"expansion limit: {member.path}")
                    dst.write(chunk)
                dst.flush()
                os.fsync(dst.fileno())
            check_file(target, file)
