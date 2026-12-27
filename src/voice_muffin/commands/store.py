# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The authoring store of `commands.json`: validated, atomic edits of the user layer.

Configuration-scoped like the punctuation store: a save writes the file and
nothing else. Recognition uses it once the environment is rebuilt (Apply, or
the next start). Every write first compiles the whole effective catalog it
would produce, with the same code the runtime uses.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from voice_muffin.commands.loader import (
    CommandDeclaration,
    DeclarationKind,
    PackDiagnostic,
)
from voice_muffin.commands.user_layer import (
    EMPTY_USER_DOCUMENT,
    USER_ID_PREFIX,
    BaseSources,
    CommandCatalog,
    CommandUserDocument,
    UserCommand,
    behaves_like_builtin,
    behavioral_digest,
    command_user_path,
    command_user_to_data,
    compose_catalog,
    document_bytes,
    parse_user_document,
    read_base_sources,
    read_user_bytes,
    user_document_problem,
)
from voice_muffin.core.categories import (
    GENERAL_CATEGORY_ID,
    Category,
    CategoryLayout,
    available_categories,
    generate_stable_id,
    with_moved_entry,
    with_new_category,
    with_renamed_category,
    without_category,
)
from voice_muffin.core.json_store import (
    StoreChangedOnDiskError,
    StoreFailureCause,
    StoreUnusableError,
    disk_revision,
    failure_cause,
    write_backup,
    write_json_document,
)
from voice_muffin.directives.catalog import DirectiveCatalog

if TYPE_CHECKING:
    from voice_muffin.core.config import AppConfig, CommandsConfig


class CommandValidationError(ValueError):
    """An edit that would introduce an error into the effective commands."""

    def __init__(self, diagnostics: tuple[PackDiagnostic, ...]) -> None:
        self.diagnostics = diagnostics
        # Draft fields an editor can highlight, as the diagnostics name them.
        self.fields = tuple(
            dict.fromkeys(value.field for value in diagnostics if value.field is not None)
        )
        super().__init__("\n".join(value.message for value in diagnostics))


@dataclass(frozen=True)
class CommandAuthoring:
    """The immutable view one manager refresh works from."""

    catalog: CommandCatalog
    base: BaseSources
    # Empty while the document cannot be used; nothing is saved over it then.
    user: CommandUserDocument
    path: Path
    revision: int = 0
    error: str = ""
    cause: StoreFailureCause | None = None

    @property
    def usable(self) -> bool:
        return not self.error

    @property
    def builtin_categories(self) -> tuple[Category, ...]:
        return self.base.tree.categories

    @property
    def categories(self) -> tuple[Category, ...]:
        return available_categories(self.user.layout, self.builtin_categories)

    @property
    def builtins(self) -> tuple[CommandDeclaration, ...]:
        return self.base.tree.declarations

    def builtin(self, entry_id: str) -> CommandDeclaration | None:
        return next((value for value in self.builtins if value.id == entry_id), None)

    @property
    def stale_ids(self) -> tuple[str, ...]:
        return self.user.stale_ids({value.id for value in self.builtins})

    @property
    def digest(self) -> str:
        return self.catalog.digest


class CommandStore:
    """Validated edits of one `commands.json`; every save is one atomic write."""

    def __init__(
        self,
        packs_dir: str,
        data_dir: str,
        directive_catalog: DirectiveCatalog,
    ) -> None:
        self._packs_dir = packs_dir
        self._data_dir = data_dir
        self._directive_catalog = directive_catalog
        self._path = command_user_path(data_dir)
        self._lock = threading.RLock()
        self._revision = 0
        self._unusable = False
        self._disk: str | None = None
        self._authoring = self._read()

    @classmethod
    def from_config(cls, config: AppConfig) -> CommandStore:
        return cls.from_commands(config.commands, config.directive_catalog)

    @classmethod
    def from_commands(
        cls, commands: CommandsConfig, directive_catalog: DirectiveCatalog
    ) -> CommandStore:
        return cls(commands.packs_dir, commands.data_dir, directive_catalog)

    @property
    def path(self) -> Path:
        return self._path

    def authoring(self) -> CommandAuthoring:
        with self._lock:
            return self._authoring

    def reload(self) -> CommandAuthoring:
        with self._lock:
            self._revision += 1
            self._authoring = self._read()
            return self._authoring

    # -- entries -----------------------------------------------------------

    def new_user_id(self, text: str) -> str:
        """A fresh `user.` id derived from display text (usually the first phrase)."""

        with self._lock:
            authoring = self._authoring
            taken = {
                *(value.id for value in authoring.builtins),
                *(value.id for value in authoring.user.entries),
                *authoring.stale_ids,
            }
            return USER_ID_PREFIX + generate_stable_id(
                text or "command", {value.removeprefix(USER_ID_PREFIX) for value in taken}
            )

    def save_user(
        self,
        entry_id: str,
        kind: DeclarationKind,
        definition: Mapping[str, object],
        *,
        category: str | None = None,
    ) -> CommandAuthoring:
        """Create or replace one of the user's own commands or formatters."""

        with self._lock:
            user = self._authoring.user
            existing = user.entry(entry_id)
            if existing is not None and existing.kind != kind:
                raise ValueError(f"{entry_id!r} is a {existing.kind}, not a {kind}")
            if self._authoring.builtin(entry_id) is not None:
                raise ValueError(f"{entry_id!r} is a built-in command")
            entries = (
                *(value for value in user.entries if value.id != entry_id),
                UserCommand(entry_id, kind, dict(definition)),
            )
            if category is None:
                category = (
                    user.layout.category_of(entry_id) if existing is not None
                    else GENERAL_CATEGORY_ID
                )
            layout = with_moved_entry(
                user.layout, entry_id, category, self._authoring.builtin_categories
            )
            return self._write(replace(user, entries=entries, layout=layout), (entry_id,))

    def save_override(
        self,
        entry_id: str,
        definition: Mapping[str, object],
        *,
        category: str | None = None,
    ) -> CommandAuthoring:
        """Change a built-in; saved back to its default, the override goes away.

        `category` lists it elsewhere in the same write; None keeps where it is.
        """

        with self._lock:
            builtin = self._require_builtin(entry_id)
            user = self._authoring.user
            overrides = dict(user.overrides)
            if behaves_like_builtin(
                builtin, definition, self._directive_catalog, source=self._path
            ):
                # An override that changes nothing would still call it customized.
                overrides.pop(entry_id, None)
            else:
                overrides[entry_id] = dict(definition)
            layout = user.layout
            if category is not None:
                layout = self._placed(layout, builtin, category)
            return self._write(replace(user, overrides=overrides, layout=layout), (entry_id,))

    def delete_user(self, entry_id: str) -> CommandAuthoring:
        with self._lock:
            user = self._authoring.user
            if user.entry(entry_id) is None:
                raise KeyError(f"unknown user command: {entry_id!r}")
            return self._write(
                replace(
                    user,
                    entries=tuple(value for value in user.entries if value.id != entry_id),
                    layout=user.layout.without(entry_id),
                ),
                (),
            )

    def set_builtin_disabled(self, entry_id: str, disabled: bool) -> CommandAuthoring:
        with self._lock:
            self._require_builtin(entry_id)
            user = self._authoring.user
            changed = user.disabled | {entry_id} if disabled else user.disabled - {entry_id}
            # Enabling again rechecks it against everything enabled meanwhile.
            return self._write(replace(user, disabled=changed), (entry_id,))

    def restore_builtin(self, entry_id: str) -> CommandAuthoring:
        """Back to the built-in definition, enabled, in its own category."""

        with self._lock:
            self._require_builtin(entry_id)
            user = self._authoring.user
            return self._write(
                replace(
                    user,
                    overrides={k: v for k, v in user.overrides.items() if k != entry_id},
                    disabled=user.disabled - {entry_id},
                    layout=user.layout.without(entry_id),
                ),
                (entry_id,),
            )

    # -- files that did not load, and changes nothing uses -----------------------

    def start_over(self) -> Path | None:
        """Set a document that failed to load aside and begin empty; returns its backup."""

        with self._lock:
            if not self._unusable:
                raise RuntimeError(f"{self._path} loaded; nothing to start over")
            if disk_revision(self._path) != self._disk:
                # Repaired or released meanwhile: what is there now was never read.
                raise StoreChangedOnDiskError(self._path)
            backup = write_backup(self._path)
            self._unusable = False
            try:
                self._write(EMPTY_USER_DOCUMENT, (), validate=False)
            except Exception:
                self._unusable = True
                raise
            return backup

    def remove_stale(self, entry_id: str) -> CommandAuthoring:
        """Forget a change to a built-in this version does not have."""

        with self._lock:
            if entry_id not in self._authoring.stale_ids:
                raise KeyError(f"unknown unused change: {entry_id!r}")
            return self._write(self._authoring.user.without_stale(entry_id), ())

    # -- categories ----------------------------------------------------------

    def create_category(self, category_id: str, label: str) -> CommandAuthoring:
        return self._edit_layout(
            lambda layout, builtin: with_new_category(layout, category_id, label, builtin)
        )

    def rename_category(self, category_id: str, label: str) -> CommandAuthoring:
        return self._edit_layout(
            lambda layout, builtin: with_renamed_category(layout, category_id, label, builtin)
        )

    def delete_category(
        self, category_id: str, *, move_to: str | None = None
    ) -> CommandAuthoring:
        return self._edit_layout(
            lambda layout, builtin: without_category(layout, category_id, move_to, builtin)
        )

    def move_entry(self, entry_id: str, category_id: str) -> CommandAuthoring:
        """Move a user entry, or list a built-in elsewhere; behavior never changes."""

        with self._lock:
            builtin = self._authoring.builtin(entry_id)
            if builtin is None and self._authoring.user.entry(entry_id) is None:
                raise KeyError(f"unknown command: {entry_id!r}")

            def move(layout: CategoryLayout, categories: tuple[Category, ...]) -> CategoryLayout:
                if builtin is not None:
                    return self._placed(layout, builtin, category_id)
                return with_moved_entry(layout, entry_id, category_id, categories)

            return self._edit_layout(move)

    def _placed(
        self, layout: CategoryLayout, builtin: CommandDeclaration, category_id: str
    ) -> CategoryLayout:
        if category_id == builtin.category:
            # Back in its own pack's category: nothing to remember.
            return layout.without(builtin.id)
        return with_moved_entry(
            layout, builtin.id, category_id, self._authoring.builtin_categories
        )

    def preview(self, user: CommandUserDocument) -> CommandCatalog:
        """The effective catalog a hypothetical document would produce; writes nothing."""

        with self._lock:
            return self._candidate(user)

    # -- internals -----------------------------------------------------------

    def _edit_layout(
        self,
        change: Callable[[CategoryLayout, tuple[Category, ...]], CategoryLayout],
    ) -> CommandAuthoring:
        with self._lock:
            user = self._authoring.user
            layout = change(user.layout, self._authoring.builtin_categories)
            return self._write(replace(user, layout=layout), ())

    def _require_builtin(self, entry_id: str) -> CommandDeclaration:
        builtin = self._authoring.builtin(entry_id)
        if builtin is None:
            raise KeyError(f"unknown built-in command: {entry_id!r}")
        return builtin

    def _candidate(self, user: CommandUserDocument) -> CommandCatalog:
        base = self._authoring.base
        return compose_catalog(
            self._packs_dir,
            self._data_dir,
            base,
            self._path,
            user,
            behavioral_digest(base.root, base.sources, document_bytes(user)),
            self._directive_catalog,
        )

    def _write(
        self,
        user: CommandUserDocument,
        touched: tuple[str, ...],
        *,
        validate: bool = True,
    ) -> CommandAuthoring:
        candidate = self._candidate(user)
        if validate:
            _require_no_new_errors(self._authoring.catalog, candidate, touched)
        if self._unusable:
            # What the file holds was never in memory, so a save would replace
            # all of it with the one edit.
            raise StoreUnusableError(self._path)
        if disk_revision(self._path) != self._disk:
            raise StoreChangedOnDiskError(self._path)
        write_json_document(self._path, command_user_to_data(user))
        self._disk = disk_revision(self._path)
        self._revision += 1
        self._authoring = CommandAuthoring(
            candidate, self._authoring.base, user, self._path, self._revision
        )
        return self._authoring

    def _read(self) -> CommandAuthoring:
        base = read_base_sources(self._packs_dir)
        self._unusable = False
        content = read_user_bytes(self._path)
        self._disk = disk_revision(self._path) if not isinstance(content, OSError) else None
        digest = behavioral_digest(base.root, base.sources, content)
        try:
            user = parse_user_document(content, base.tree)
        except (OSError, TypeError, ValueError) as exc:
            self._unusable = True
            catalog = compose_catalog(
                self._packs_dir,
                self._data_dir,
                base,
                self._path,
                None,
                digest,
                self._directive_catalog,
                user_problem=user_document_problem(self._path, exc),
            )
            return CommandAuthoring(
                catalog,
                base,
                EMPTY_USER_DOCUMENT,
                self._path,
                self._revision,
                f"{self._path}: {type(exc).__name__}: {exc}",
                failure_cause(exc),
            )
        catalog = compose_catalog(
            self._packs_dir,
            self._data_dir,
            base,
            self._path,
            user,
            digest,
            self._directive_catalog,
        )
        return CommandAuthoring(catalog, base, user, self._path, self._revision)


def _require_no_new_errors(
    current: CommandCatalog, candidate: CommandCatalog, touched: tuple[str, ...]
) -> None:
    """Refuse an edit that breaks the entry it touches or adds any error.

    Errors already there elsewhere (a conflict a built-in update caused, say)
    do not block fixing other entries.
    """

    errors = tuple(value for value in candidate.diagnostics if value.severity == "error")
    involved = tuple(value for value in errors if set(value.ids) & set(touched))
    before = sum(1 for value in current.diagnostics if value.severity == "error")
    if involved:
        raise CommandValidationError(involved)
    if len(errors) > before:
        raise CommandValidationError(errors)


__all__ = [
    "CommandAuthoring",
    "CommandStore",
    "CommandValidationError",
]
