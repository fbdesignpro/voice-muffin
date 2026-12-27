# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Installed-only uninstall authorization and owned personal-data cleanup."""

from __future__ import annotations

import ctypes
import os
import re
import stat
import subprocess
import sys
import time
import uuid
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from voice_muffin.core.data_lock import acquire_exclusive, downgrade, unacknowledged_writers
from voice_muffin.core.user_data import data_root_path
from voice_muffin.platform.windows.install_layout import (
    InstallLayout,
    canonical,
    disjoint,
    inspect_layout,
    within,
)

if TYPE_CHECKING:
    from voice_muffin.core.config import AppConfig

STORE_FILES = {
    "lexicon": ("vocabulary.json", "replacements.json", "corrections.json",
                "corrections-debug.jsonl", "corrections-debug.1.jsonl"),
    "commands": ("commands.json",),
    "applications": ("application-settings.json", "switch-names.json"),
    "transcription": ("punctuation.json",),
}
ROOT_FILES = (
    # The personal settings overlay (M138); deleted only when the user asks.
    "settings.toml",
    "gui-preferences.json", "usage-stats.json", "startup-timings.json",
    "last-startup-error.txt", "gui-fonts.log", "gui-errors.log", "gui-errors.log.1",
    "microphone.log", "microphone.log.1", "gui-activity.jsonl", "gui-activity.jsonl.1",
    "gui-faults.log", "gui-faults.log.1",
)


# Store folders per table: the default ones under the data root plus the
# effective configured ones. A snapshot taken from the validated running
# configuration, never a second parse of the base file (M138).
StoreInventory = Mapping[str, frozenset[Path]]


def store_inventory(config: AppConfig | None, root: Path) -> dict[str, frozenset[Path]]:
    """Default and effective store folders; without a loaded config, the defaults only."""

    values = {} if config is None else {
        "lexicon": config.lexicon.data_dir,
        "commands": config.commands.data_dir,
        "applications": config.applications.data_dir,
        "transcription": config.transcription.punctuation_user_dir,
    }
    result: dict[str, frozenset[Path]] = {}
    for table in STORE_FILES:
        paths = {root / table}
        value = values.get(table, "")
        if value:
            paths.add(Path(value).absolute())
        result[table] = frozenset(paths)
    return result


def _owned_path(path: Path, root: Path) -> bool:
    # Preserve reserved downloads even when a store was configured there.
    return (within(path, root) and not within(path, root / "models")
            and not within(path, root / "runtimes") and not within(path, root / ".downloads"))


def _check_path(path: Path, root: Path) -> None:
    if not _owned_path(path, root):
        raise ValueError(f"unsafe data deletion path: {path}")
    # Check every path component, including existing redirected ancestors and
    # aliases to another location inside the same data root.
    for part in (path, *path.parents):
        if part == root.parent:
            break
        attributes = 0
        try:
            attributes = getattr(part.lstat(), "st_file_attributes", 0)
        except FileNotFoundError:
            pass
        if (attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT or part.is_symlink()
                or part.is_junction() or canonical(part) != Path(
                os.path.normcase(str(part.absolute())))):
            raise ValueError(f"redirected data deletion path: {part}")


def external_folders(inventory: StoreInventory, root: Path) -> list[Path]:
    return sorted(p for paths in inventory.values() for p in paths if not _owned_path(p, root))


def delete_owned(inventory: StoreInventory, root: Path, removed: list[str], kept: list[str]) -> None:
    _check_path(root, root)
    directories = set()
    candidates: set[Path] = {root / name for name in ROOT_FILES}
    for table, folders in sorted(inventory.items()):
        for folder in folders:
            if not _owned_path(folder, root):
                kept.append(str(folder))
                continue
            _check_path(folder, root)
            directories.add(folder)
            for name in STORE_FILES[table]:
                candidates.add(folder / name)
                if name.endswith(".json") and folder.is_dir():
                    pattern = re.compile(re.escape(name) + r"\.bak(?:[2-9]|[1-9]\d+)?$")
                    candidates.update(p for p in folder.iterdir() if pattern.fullmatch(p.name))
    for path in sorted(candidates):
        _check_path(path, root)
        if path.exists():
            if not path.is_file():
                raise ValueError(f"owned entry is not a regular file: {path}")
            try:
                path.unlink()
            except OSError as exc:
                raise OSError(f"could not remove {path}: {exc}") from exc
            removed.append(str(path))
    for folder in sorted(directories | {root}, key=lambda p: len(p.parts), reverse=True):
        _check_path(folder, root)
        if folder.is_dir():
            remaining = list(folder.iterdir())
            if remaining:
                kept.extend(str(p) for p in remaining)
            else:
                folder.rmdir()


def delete_downloads(root: Path, removed: list[str], kept: list[str]) -> None:
    """Check all readers before removing either marker. Never recurse over user folders."""
    from voice_muffin.core.model_catalog import GPU_RUNTIME, SMALL
    from voice_muffin.core.model_integrity import plain
    from voice_muffin.core.model_store import Store, read_json

    if not acquire_exclusive(root):
        raise PermissionError("Download profile is in use")
    stores = [Store(root, asset) for asset in (SMALL, GPU_RUNTIME)]
    control = stores[0].control
    directories = {control}
    with stores[0].writer() as writer:
        with ExitStack() as readers:
            paths = [path for store in stores for path in store.authorized_removal(readers, kept)]
            for service in ("huggingface", "github", "pypi"):
                path = plain(control / f"{service}.json")
                if path.exists():
                    record = read_json(path)
                    if set(record) != {"expires_utc"} or type(record["expires_utc"]) not in (int, float):
                        raise ValueError(f"invalid download control: {path}")
                    paths.append(path)
            # Close only the readers before unlinking their lock files on Windows.
            # Exclusive profile ownership still prevents new selections.
            snapshots = {p: plain(p).stat() for p in paths}
        for path, before in snapshots.items():
            now = plain(path).stat()
            if (before.st_ino, before.st_size, before.st_mtime_ns) != (
                    now.st_ino, now.st_size, now.st_mtime_ns):
                raise ValueError(f"changed download: {path}")
        for path in paths:
            plain(path).unlink()
            removed.append(str(path))
            directories.update(p for p in path.parents if p != root and p.is_relative_to(root)
                               and p not in (root / "models", root / "runtimes"))
    plain(writer.path).unlink()
    removed.append(str(writer.path))
    for directory in sorted(directories, key=lambda p: len(p.parts), reverse=True):
        if plain(directory).is_dir():
            if any(directory.iterdir()):
                kept.append(str(directory))
            else:
                directory.rmdir()


def revalidate(layout: InstallLayout) -> None:
    if layout.kind != "installed" or inspect_layout(Path(sys.executable)) != layout:
        raise ValueError("installed application identity changed")
    disjoint(layout.root, data_root_path())


def launch_updater(layout: InstallLayout) -> None:
    revalidate(layout)
    subprocess.Popen([str(layout.updater), "uninstall"], cwd=str(layout.root.parent),
                     creationflags=0x00000008 | 0x00000200, close_fds=True)


def report_failure(layout: InstallLayout, error: BaseException, removed: list[str],
                   kept: list[str]) -> str:
    root = data_root_path()
    message = (
        f"Uninstall failed: {type(error).__name__}: {error}\n"
        + "Removed:\n" + ("\n".join(removed) or "(none)")
        + "\nKept:\n" + ("\n".join(kept) or "(none recorded)")
    )
    folder = root.parent / "Voice Muffin Uninstall Reports"
    try:
        disjoint(folder, root)
        disjoint(folder, layout.root)
        if canonical(folder) != Path(os.path.normcase(str(folder.absolute()))):
            raise ValueError(f"redirected report folder: {folder}")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"uninstall-{uuid.uuid4().hex}.txt"
        with path.open("x", encoding="utf-8") as file:
            file.write(message)
        return f"{message}\nReport: {path}"
    except (OSError, ValueError) as exc:
        return f"{message}\nReport could not be written: {exc}"


def show_failure(message: str) -> None:
    if sys.platform == "win32":
        ctypes.WinDLL("user32").MessageBoxW(None, message, "Voice Muffin uninstall", 0x10)
    else:
        print(message, file=sys.stderr)


@dataclass
class UninstallIntent:
    layout: InstallLayout
    inventory: StoreInventory
    delete: bool
    request_id: str
    deadline: float
    root: Path
    downloads: bool = False
    consumed: bool = False

    def cancel(self) -> None:
        if not self.consumed:
            self.consumed = True
            if self.delete or self.downloads:
                downgrade(self.root)

    def complete(self, request_id: str, errors: tuple[str, ...]) -> bool:
        if self.consumed or request_id != self.request_id:
            return False
        self.consumed = True
        removed: list[str] = []
        kept: list[str] = []
        try:
            if time.monotonic() >= self.deadline:
                raise TimeoutError("writer completion arrived after uninstall shutdown deadline")
            if errors:
                raise RuntimeError("; ".join(errors))
            revalidate(self.layout)
            if writers := unacknowledged_writers():
                raise RuntimeError(f"Unacknowledged retired writers: {writers}")
            if self.delete or self.downloads:
                if canonical(data_root_path()) != canonical(self.root):
                    raise ValueError("personal data root changed")
                if not acquire_exclusive(self.root):
                    raise PermissionError("personal data is in use")
                # The inventory the user authorized, never a newer or larger one.
                if self.downloads:
                    delete_downloads(self.root, removed, kept)
                if self.delete:
                    delete_owned(self.inventory, self.root, removed, kept)
            if time.monotonic() >= self.deadline:
                raise TimeoutError("uninstall deadline elapsed before handoff")
            launch_updater(self.layout)
            return True
        except Exception as exc:  # noqa: BLE001 -- stop on any cleanup or launch failure.
            show_failure(report_failure(self.layout, exc, removed, kept))
            return False
        # Keep the exclusive process lock until process exit.

    def timeout(self, error: str) -> None:
        if self.consumed:
            return
        self.cancel()
        show_failure(report_failure(self.layout, TimeoutError(error), [], []))


def make_intent(layout: InstallLayout, inventory: StoreInventory, delete: bool,
                request_id: str, deadline: float,
                current: StoreInventory | None = None, *, downloads: bool = False) -> UninstallIntent:
    """`current` is the inventory now in force; a change since the dialog aborts."""

    revalidate(layout)
    if current is not None and dict(current) != dict(inventory):
        raise ValueError("Your Voice Muffin data locations changed while the dialog was open. "
                         "Nothing was deleted; choose Uninstall again.")
    root = data_root_path()
    if unacknowledged_writers():
        raise PermissionError("A Voice Muffin writer has not acknowledged termination.")
    if (delete or downloads) and not acquire_exclusive(root):
        raise PermissionError("Your Voice Muffin data is in use by another copy.")
    return UninstallIntent(layout, inventory, delete, request_id, deadline, root, downloads)


def uninstall_dialog(owner: Any, layout: InstallLayout, inventory: StoreInventory) -> tuple[bool, bool] | None:
    from tkinter import BooleanVar

    import customtkinter as ctk

    from voice_muffin.gui.dialogs import PAD, CardDialog, button_row, dialog_heading
    from voice_muffin.gui.plain_widgets import PlainLabel
    from voice_muffin.gui.theme import checkbox_options

    window = CardDialog(owner, title="Uninstall Voice Muffin", on_close=lambda: finish(False))
    window.transient(owner)
    card = window.card
    root = data_root_path()
    delete = BooleanVar(window, False)
    downloads = BooleanVar(window, False)
    result: list[tuple[bool, bool] | None] = [None]
    external = external_folders(inventory, root)
    explanation = (
        f"Personal data folder:\n{root}\n\n"
        "Optional deletion removes your personal settings (settings.toml), vocabulary, "
        "replacements, learned corrections, commands, application settings, punctuation, "
        "preferences, statistics and GUI logs. "
        "Deleting downloads removes managed files and partial downloads only. "
        "Manual models are kept. Download locations:\n"
        f"{root / 'models/.managed/small'}\n{root / 'runtimes/.managed/gpu'}\n{root / '.downloads'}"
    )
    if external:
        explanation += "\n\nExternal locations kept:\n" + "\n".join(map(str, external))
    dialog_heading(card, "Uninstall Voice Muffin").grid(
        row=0, column=0, padx=PAD, pady=(PAD - 2, 4), sticky="w")
    PlainLabel(card, text=explanation, wraplength=520, justify="left", anchor="nw").grid(
        row=1, column=0, padx=PAD, sticky="nw")
    status = PlainLabel(card, text="", wraplength=520, justify="left", anchor="w")

    def check_deletion() -> bool:
        if not delete.get() and not downloads.get():
            return True
        try:
            if unacknowledged_writers() or not acquire_exclusive(root):
                raise PermissionError("Your data is in use by another copy or writer.")
            downgrade(root)
            status.configure(text="")
            return True
        except (OSError, ValueError) as exc:
            delete.set(False)
            downloads.set(False)
            status.configure(text=f"{exc} You can still uninstall and keep your data.")
            return False

    for row, (text, variable) in enumerate((
        ("Delete my Voice Muffin data", delete),
        ("Delete downloaded models and GPU runtime", downloads),
    ), start=2):
        ctk.CTkCheckBox(card, text=text, variable=variable, command=check_deletion,
                        **checkbox_options()).grid(
            row=row, column=0, padx=PAD, pady=(12 if row == 2 else 4, 0), sticky="w")
    status.grid(row=4, column=0, padx=PAD, pady=4, sticky="w")
    card.grid_rowconfigure(4, weight=1)

    def finish(confirmed: bool) -> None:
        if confirmed and not check_deletion():
            return
        if confirmed:
            result[0] = bool(delete.get()), bool(downloads.get())
        window.destroy()

    button_row(card, 5, (("Cancel", lambda: finish(False), "plain"),
                         ("Uninstall", lambda: finish(True), "danger")))
    window.bind("<Escape>", lambda _e: finish(False))
    window.open_over(owner, 560, 470)
    window.grab_set()
    owner.wait_window(window)
    return result[0]
