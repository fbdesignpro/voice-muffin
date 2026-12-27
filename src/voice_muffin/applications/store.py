# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The one writer of the user's application files, and the snapshot everyone reads.

The running environment owns the store; the Applications manager borrows it
and voice teaching writes through it, so two writers of one file never exist.
Every change publishes a new immutable snapshot: captures read its rules,
utterances pin its typing, and the session republishes its switch names.
A file that did not load is never written over; only "start over", which keeps
a numbered backup, replaces it.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeAlias

from voice_muffin.commands.application_preferences import (
    ApplicationPreference,
    ApplicationPreferenceSnapshot,
)
from voice_muffin.core.json_store import (
    StoreChangedOnDiskError,
    StoreFailureCause,
    StoreUnusableError,
    disk_revision,
    failure_cause,
    read_json_document,
    write_backup,
    write_json_document,
)
from voice_muffin.core.user_data import user_data_dir

from .catalog import BuiltinApplicationCatalog
from .documents import (
    SETTINGS_FILE_NAME,
    SWITCH_NAMES_FILE_NAME,
    ApplicationSettings,
    inherit_builtin,
    settings_from_data,
    settings_to_data,
    switch_names_from_data,
    switch_names_to_data,
)
from .effective import ApplicationCatalog
from .model import APPLICATION_MAX_COUNT, ApplicationDefinition

if TYPE_CHECKING:
    from voice_muffin.core.config import AppConfig

ApplicationFile: TypeAlias = Literal["settings", "switch_names"]
APPLICATION_FILES: tuple[ApplicationFile, ...] = ("settings", "switch_names")
ChangeListener: TypeAlias = Callable[[], None]


def applications_data_dir(configured: str = "") -> Path:
    """The folder of the user's application files: the setting, or the per-user one."""

    root = user_data_dir()
    return Path(configured) if configured else root / "applications"


@dataclass(frozen=True)
class FileState:
    """Whether one file loaded; a file that did not is locked against writes."""

    path: Path
    cause: StoreFailureCause | None = None
    error: str = ""

    @property
    def usable(self) -> bool:
        return self.cause is None


@dataclass(frozen=True)
class ApplicationsSnapshot:
    revision: int
    builtin: BuiltinApplicationCatalog
    settings: ApplicationSettings
    catalog: ApplicationCatalog
    switch_names: ApplicationPreferenceSnapshot
    settings_file: FileState
    switch_names_file: FileState

    @property
    def stale_ids(self) -> tuple[str, ...]:
        return self.settings.stale_ids(self.builtin)

    def file(self, which: ApplicationFile) -> FileState:
        return self.settings_file if which == "settings" else self.switch_names_file


class ApplicationStore:
    """Owns `application-settings.json` and `switch-names.json` in one folder."""

    def __init__(self, builtin: BuiltinApplicationCatalog, data_dir: Path) -> None:
        user_data_dir()  # Explicit developer store paths must also take the shared lock.
        self._builtin = builtin
        self.data_dir = data_dir
        self.settings_path = data_dir / SETTINGS_FILE_NAME
        self.switch_names_path = data_dir / SWITCH_NAMES_FILE_NAME
        self._lock = threading.RLock()
        self._closed = False
        # The exact bytes last read or written, to notice another program's edit.
        self._disk: dict[ApplicationFile, str | None] = {}
        self._change_callback: ChangeListener | None = None
        self._listeners: list[ChangeListener] = []
        self._snapshot = self._load(revision=0)

    @classmethod
    def from_app_config(
        cls, config: AppConfig, *, data_dir: Path | None = None
    ) -> ApplicationStore:
        """`data_dir` is a developer override of `[applications] data_dir`."""

        return cls(
            config.application_catalog,
            data_dir if data_dir is not None else applications_data_dir(
                config.applications.data_dir
            ),
        )

    # -- reading --------------------------------------------------------------

    def snapshot(self) -> ApplicationsSnapshot:
        return self._snapshot

    @property
    def closed(self) -> bool:
        return self._closed

    def path(self, which: ApplicationFile) -> Path:
        return self.settings_path if which == "settings" else self.switch_names_path

    def reload(self) -> None:
        """Read both files again, as after another program changed them."""

        with self._lock:
            self._require_open()
            self._snapshot = self._load(revision=self._snapshot.revision + 1)
        self._notify()

    def _load(self, *, revision: int) -> ApplicationsSnapshot:
        settings = ApplicationSettings()
        settings_state = FileState(self.settings_path)
        try:
            self._disk["settings"] = disk_revision(self.settings_path)
            if self.settings_path.is_file():
                settings = settings_from_data(
                    read_json_document(self.settings_path, noun="application settings"),
                    self._builtin,
                    context=self.settings_path.name,
                )
        except (OSError, TypeError, ValueError) as exc:
            # Never treat an unreadable file as empty: it stays locked instead.
            settings_state = FileState(self.settings_path, failure_cause(exc), str(exc))
        names: tuple[ApplicationPreference, ...] = ()
        names_state = FileState(self.switch_names_path)
        try:
            self._disk["switch_names"] = disk_revision(self.switch_names_path)
            if self.switch_names_path.is_file():
                names = switch_names_from_data(
                    read_json_document(self.switch_names_path, noun="switch names"),
                    context=self.switch_names_path.name,
                )
        except (OSError, TypeError, ValueError) as exc:
            names_state = FileState(self.switch_names_path, failure_cause(exc), str(exc))
        return ApplicationsSnapshot(
            revision=revision,
            builtin=self._builtin,
            settings=settings,
            catalog=settings.effective(self._builtin),
            switch_names=ApplicationPreferenceSnapshot(names, available=names_state.usable),
            settings_file=settings_state,
            switch_names_file=names_state,
        )

    # -- the user's settings ----------------------------------------------------

    def save_application(self, entry: ApplicationDefinition) -> None:
        """Add or replace one of the user's own entries."""

        def change(settings: ApplicationSettings) -> ApplicationSettings:
            if entry.id in self._builtin.ids:
                raise ValueError(f"{entry.id!r} is a built-in application id")
            if entry.behaviors.docs_accessibility:
                raise ValueError("only the built-in Google Docs entry checks Docs")
            if settings.entry(entry.id) is None and (
                len(settings.entries) >= APPLICATION_MAX_COUNT
            ):
                raise ValueError(f"there can be at most {APPLICATION_MAX_COUNT} applications")
            return settings.with_entry(entry)

        self._change_settings(change)

    def delete_application(self, entry_id: str) -> None:
        def change(settings: ApplicationSettings) -> ApplicationSettings:
            if settings.entry(entry_id) is None:
                raise KeyError(f"no application of yours is called {entry_id!r}")
            return settings.without_entry(entry_id)

        self._change_settings(change)

    def save_builtin(self, entry: ApplicationDefinition) -> None:
        """Change a built-in entry; changing it back to its default removes the change."""

        def change(settings: ApplicationSettings) -> ApplicationSettings:
            builtin = self._builtin_entry(entry.id)
            stored = replace(
                entry,
                behaviors=replace(entry.behaviors, docs_accessibility=False),
            )
            if inherit_builtin(stored, builtin) == builtin:
                return settings.without_override(entry.id)
            return settings.with_override(stored)

        self._change_settings(change)

    def set_builtin_disabled(self, entry_id: str, disabled: bool) -> None:
        def change(settings: ApplicationSettings) -> ApplicationSettings:
            self._builtin_entry(entry_id)
            return settings.with_disabled(entry_id, disabled)

        self._change_settings(change)

    def restore_builtin(self, entry_id: str) -> None:
        """Back to the default: the change and the disabled mark both go."""

        def change(settings: ApplicationSettings) -> ApplicationSettings:
            self._builtin_entry(entry_id)
            return settings.without_override(entry_id).with_disabled(entry_id, False)

        self._change_settings(change)

    def remove_stale(self, entry_id: str) -> None:
        """Drop a kept change to a built-in entry this version no longer has."""

        def change(settings: ApplicationSettings) -> ApplicationSettings:
            if entry_id in self._builtin.ids or entry_id not in settings.stale_ids(
                self._builtin
            ):
                raise KeyError(f"{entry_id!r} is not a stale built-in change")
            return settings.without_override(entry_id).with_disabled(entry_id, False)

        self._change_settings(change)

    def _builtin_entry(self, entry_id: str) -> ApplicationDefinition:
        entry = self._builtin.entry(entry_id)
        if entry is None:
            raise KeyError(f"no built-in application is called {entry_id!r}")
        return entry

    def _change_settings(
        self, change: Callable[[ApplicationSettings], ApplicationSettings]
    ) -> None:
        with self._lock:
            self._require_writable("settings")
            current = self._snapshot
            updated = change(current.settings)
            # Validate the combination before anything reaches the disk.
            catalog = updated.effective(self._builtin)
            write_json_document(self.settings_path, settings_to_data(updated))
            self._disk["settings"] = disk_revision(self.settings_path)
            self._snapshot = replace(
                current, revision=current.revision + 1, settings=updated, catalog=catalog
            )
        self._notify()

    # -- switch names -----------------------------------------------------------------

    def save_switch_name(
        self, entry: ApplicationPreference, *, replacing: str | None = None
    ) -> None:
        """Add or replace one name; `replacing` renames in the same write."""

        with self._lock:
            self._require_writable("switch_names")
            current = self._snapshot
            entries = tuple(
                value
                for value in current.switch_names.entries
                if value.phrase not in {entry.phrase, replacing}
            )
            self._write_switch_names(current, (*entries, entry))
        self._notify()

    def delete_switch_name(self, phrase: str) -> None:
        with self._lock:
            self._require_writable("switch_names")
            current = self._snapshot
            if current.switch_names.find(phrase) is None:
                raise KeyError(f"no switch name {phrase!r}")
            entries = tuple(v for v in current.switch_names.entries if v.phrase != phrase)
            self._write_switch_names(current, entries)
        self._notify()

    def _write_switch_names(
        self, current: ApplicationsSnapshot, entries: tuple[ApplicationPreference, ...]
    ) -> None:
        ordered = tuple(sorted(entries, key=lambda value: value.phrase))
        write_json_document(self.switch_names_path, switch_names_to_data(ordered))
        self._disk["switch_names"] = disk_revision(self.switch_names_path)
        self._snapshot = replace(
            current,
            revision=current.revision + 1,
            switch_names=ApplicationPreferenceSnapshot(ordered),
        )

    # -- repair ---------------------------------------------------------------------------

    def start_over(self, which: ApplicationFile) -> Path | None:
        """Replace a file that did not load with an empty one; the old one is kept aside."""

        with self._lock:
            self._require_open()
            path = self.path(which)
            backup = write_backup(path)
            if which == "settings":
                write_json_document(path, settings_to_data(ApplicationSettings()))
            else:
                write_json_document(path, switch_names_to_data(()))
            self._snapshot = self._load(revision=self._snapshot.revision + 1)
        self._notify()
        return backup

    # -- owners and listeners ------------------------------------------------------------

    def set_change_callback(self, callback: ChangeListener | None) -> None:
        """The running session's one slot; it reads `snapshot()` when called."""

        with self._lock:
            self._change_callback = callback

    def add_publication_listener(self, listener: ChangeListener) -> Callable[[], None]:
        """Report every new snapshot; returns the unsubscribe call."""

        with self._lock:
            self._listeners.append(listener)

        def remove() -> None:
            with self._lock:
                if listener in self._listeners:
                    self._listeners.remove(listener)

        return remove

    def close(self) -> None:
        """Stop writing; a replacement owner may now open the same files."""

        with self._lock:
            self._closed = True
            self._change_callback = None
            self._listeners.clear()

    def _notify(self) -> None:
        # Outside the lock: a callback may read the snapshot or post a message,
        # and two notices arriving out of order still read the newest snapshot.
        with self._lock:
            callbacks = (
                *(() if self._change_callback is None else (self._change_callback,)),
                *self._listeners,
            )
        for callback in callbacks:
            callback()

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("the application store is closed")

    def _require_writable(self, which: ApplicationFile) -> None:
        self._require_open()
        path = self.path(which)
        if not self._snapshot.file(which).usable:
            raise StoreUnusableError(path)
        if disk_revision(path) != self._disk.get(which):
            raise StoreChangedOnDiskError(path)


__all__ = [
    "APPLICATION_FILES",
    "ApplicationFile",
    "ApplicationStore",
    "ApplicationsSnapshot",
    "FileState",
    "applications_data_dir",
]
