# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The user's layer over the shipped spoken punctuation, and its authoring store.

The user document holds declarations, never a second matcher: it resolves with
the base catalog into one immutable `SpokenPunctuationCatalog`, which is
exactly what the compiler and the renderer already consume. The catalog is
configuration-scoped, so a save here reaches recognition only when the
environment is rebuilt.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, TypeAlias, cast

from voice_muffin.core.categories import (
    EMPTY_LAYOUT,
    GENERAL_CATEGORY_ID,
    Category,
    CategoryLayout,
    available_categories,
    located_error,
    user_categories_from_data,
    user_categories_to_data,
    validate_membership,
    with_moved_entry,
    with_new_category,
    with_renamed_category,
    without_category,
)
from voice_muffin.core.json_store import (
    StoreChangedOnDiskError,
    StoreConflictError,
    StoreFailureCause,
    StoreFormatError,
    StoreLocaleError,
    StoreUnusableError,
    disk_revision,
    failure_cause,
    read_json_document,
    write_backup,
    write_json_document,
)
from voice_muffin.core.user_data import user_data_dir
from voice_muffin.transcription.punctuation import (
    DEFAULT_SPOKEN_PUNCTUATION_DIR,
    SpokenPunctuationCatalog,
    SpokenPunctuationEntry,
    build_spoken_punctuation_catalog,
    load_default_spoken_punctuation_catalog,
    load_spoken_punctuation_catalog,
    spoken_punctuation_entry_from_data,
)

if TYPE_CHECKING:
    from voice_muffin.core.config import TranscriptionConfig

PUNCTUATION_FOLDER_NAME = "transcription"
PUNCTUATION_FILE_NAME = "punctuation.json"

# Where an effective record comes from, as the manager and the tool name it.
PunctuationStatus: TypeAlias = Literal["base", "user", "overridden", "suppressed"]


def punctuation_data_dir(configured: str | Path = "") -> Path:
    """Resolve the punctuation folder, honoring `[transcription] punctuation_user_dir`."""

    if not isinstance(configured, str | Path):
        raise TypeError("punctuation_user_dir must be a path or a string")
    trimmed = str(configured).strip()
    if trimmed:
        user_data_dir()  # Configured stores also participate in the process data lock.
        return Path(trimmed)
    return user_data_dir() / PUNCTUATION_FOLDER_NAME


@dataclass(frozen=True)
class PunctuationUserDocument:
    """Everything `punctuation.json` declares, validated against one base catalog."""

    locale: str
    # Membership covers new entries and overrides; their ids never collide.
    layout: CategoryLayout = EMPTY_LAYOUT
    entries: tuple[SpokenPunctuationEntry, ...] = ()
    overrides: tuple[SpokenPunctuationEntry, ...] = ()
    disabled: frozenset[str] = frozenset()
    # Overrides (each with its category) and disabled ids of base entries this
    # version does not have. Skipped, reported, and written back: an update that
    # drops one entry must not cost the user every other one.
    stale_overrides: tuple[tuple[SpokenPunctuationEntry, str], ...] = ()
    stale_disabled: frozenset[str] = frozenset()

    @property
    def stale_ids(self) -> tuple[str, ...]:
        return tuple(
            sorted({entry.id for entry, _category in self.stale_overrides} | self.stale_disabled)
        )

    def entry(self, entry_id: str) -> SpokenPunctuationEntry | None:
        return next(
            (value for value in (*self.entries, *self.overrides) if value.id == entry_id), None
        )


def punctuation_user_from_data(
    raw: object,
    base: SpokenPunctuationCatalog,
) -> PunctuationUserDocument:
    """Parse the user document strictly against the base catalog it modifies."""

    context = "punctuation user document"
    root = _require_mapping(raw, context)
    _require_exact_keys(
        root,
        {"schema_version", "locale", "categories", "entries", "overrides", "disabled"},
        context,
    )
    if root["schema_version"] != 1 or type(root["schema_version"]) is not int:
        raise StoreFormatError(f"{context} schema version must be 1")
    locale = root["locale"]
    if not isinstance(locale, str) or locale.casefold() != base.locale.casefold():
        raise StoreLocaleError(
            f"{context} locale {locale!r} differs from the base catalog locale {base.locale!r}"
        )
    shipped = base.layout.categories
    categories = user_categories_from_data(root["categories"], shipped=shipped, context=context)
    base_ids = {value.id for value in base.entries}
    membership: dict[str, str] = {}
    entries = _entries_from_data(root["entries"], "entries", membership)
    for entry in entries:
        if entry.id in base_ids:
            raise ValueError(
                f"punctuation entry {entry.id!r} collides with a base entry; "
                "declare it under overrides instead"
            )
    places: dict[str, str] = {}
    declared = _entries_from_data(root["overrides"], "overrides", places)
    overrides = tuple(value for value in declared if value.id in base_ids)
    membership.update((value.id, places[value.id]) for value in overrides)
    available = {value.id for value in (*shipped, *categories)}
    # A category can be deleted while nothing shows the entries it is kept for.
    stale_overrides = tuple(
        (value, places[value.id] if places[value.id] in available else GENERAL_CATEGORY_ID)
        for value in declared
        if value.id not in base_ids
    )
    disabled = root["disabled"]
    if not isinstance(disabled, list) or not all(isinstance(value, str) for value in disabled):
        raise TypeError(f"{context} disabled must be a string list")
    if len(disabled) != len(set(disabled)):
        raise ValueError(f"{context} disabled contains a duplicate id")
    layout = CategoryLayout(categories, membership)
    validate_membership(layout, membership, shipped, context="punctuation entry")
    return PunctuationUserDocument(
        locale=base.locale,
        layout=layout,
        entries=entries,
        overrides=overrides,
        disabled=frozenset(disabled) & base_ids,
        stale_overrides=stale_overrides,
        stale_disabled=frozenset(disabled) - base_ids,
    )


def _entries_from_data(
    raw: object,
    key: str,
    membership: dict[str, str],
) -> tuple[SpokenPunctuationEntry, ...]:
    declarations = _require_mapping(raw, f"punctuation {key}")
    result: list[SpokenPunctuationEntry] = []
    for entry_id, value in declarations.items():
        context = f"punctuation {key} {entry_id!r}"
        fields = dict(_require_mapping(value, context))
        if "category" not in fields:
            raise ValueError(f"{context} is missing key(s): category")
        category = fields.pop("category")
        if not isinstance(category, str):
            raise TypeError(f"{context} category must be a string")
        result.append(spoken_punctuation_entry_from_data(entry_id, fields))
        membership[entry_id] = category
    return tuple(result)


def punctuation_user_to_data(document: PunctuationUserDocument) -> dict[str, object]:
    def listed(
        entries: tuple[SpokenPunctuationEntry, ...],
        stale: Mapping[str, str] = MappingProxyType({}),
    ) -> dict[str, object]:
        return {
            entry.id: {
                "category": stale.get(entry.id) or document.layout.category_of(entry.id),
                "spoken": list(entry.spoken_patterns),
                "output": entry.output,
                "join_left": entry.join_left,
                "join_right": entry.join_right,
            }
            for entry in sorted(entries, key=lambda value: value.id)
        }

    return {
        "schema_version": 1,
        "locale": document.locale,
        "categories": user_categories_to_data(document.layout),
        "entries": listed(document.entries),
        "overrides": listed(
            (*document.overrides, *(entry for entry, _category in document.stale_overrides)),
            {entry.id: category for entry, category in document.stale_overrides},
        ),
        "disabled": sorted(document.disabled | document.stale_disabled),
    }


def resolve_spoken_punctuation(
    base: SpokenPunctuationCatalog,
    user: PunctuationUserDocument,
) -> SpokenPunctuationCatalog:
    """Lay the user document over the base catalog and validate the combined result."""

    # An untouched user layer must be exactly the base catalog, object for object.
    if not user.entries and not user.overrides and not user.disabled:
        return base
    overrides = {value.id: value for value in user.overrides}
    entries = (
        *(
            overrides.get(value.id, value)
            for value in base.entries
            if value.id not in user.disabled
        ),
        *user.entries,
    )
    if not entries:
        # Turning conversion off as a whole is a guideline, not an empty catalog.
        raise ValueError(
            "every punctuation entry is disabled; use the spoken_punctuation_enabled "
            "guideline to turn punctuation conversion off"
        )
    membership = dict(base.layout.membership)
    membership.update(user.layout.membership)
    return build_spoken_punctuation_catalog(
        base.locale,
        entries,
        CategoryLayout((*base.layout.categories, *user.layout.categories), membership),
    )


def load_base_spoken_punctuation(transcription: TranscriptionConfig) -> SpokenPunctuationCatalog:
    """Load the configured base catalog; a custom directory replaces the shipped one."""

    if Path(transcription.punctuation_dir) == DEFAULT_SPOKEN_PUNCTUATION_DIR:
        return load_default_spoken_punctuation_catalog()
    return load_spoken_punctuation_catalog(transcription.punctuation_dir)


def load_effective_spoken_punctuation(
    transcription: TranscriptionConfig,
    *,
    data_dir: Path | None = None,
) -> SpokenPunctuationCatalog:
    """The catalog the runtime uses; an invalid user document is an error, never skipped."""

    user_data_dir()  # Lock before opening even an explicitly overridden user store.
    base = load_base_spoken_punctuation(transcription)
    path = (
        punctuation_data_dir(transcription.punctuation_user_dir)
        if data_dir is None
        else data_dir
    ) / PUNCTUATION_FILE_NAME
    if not path.is_file():
        return base
    try:
        return resolve_spoken_punctuation(
            base,
            punctuation_user_from_data(
                read_json_document(path, noun="punctuation user document"), base
            ),
        )
    except (TypeError, ValueError) as exc:
        raise located_error(exc, path) from exc


@dataclass(frozen=True)
class PunctuationRecord:
    """One row of the authoring view: a base entry, a user entry, or a modified base entry."""

    id: str
    status: PunctuationStatus
    category: str
    # What recognition would use; for a suppressed entry, what restoring brings back.
    entry: SpokenPunctuationEntry
    base: SpokenPunctuationEntry | None = None
    override: SpokenPunctuationEntry | None = None


@dataclass(frozen=True)
class PunctuationAuthoring:
    """The immutable view one manager refresh works from."""

    base: SpokenPunctuationCatalog
    user: PunctuationUserDocument
    # None while the user document cannot be used; nothing partial is activated.
    effective: SpokenPunctuationCatalog | None
    path: Path
    revision: int = 0
    error: str = ""
    # Why the document could not be used; None while there is no error.
    cause: StoreFailureCause | None = None

    @property
    def categories(self) -> tuple[Category, ...]:
        return available_categories(self.user.layout, self.base.layout.categories)

    @property
    def records(self) -> tuple[PunctuationRecord, ...]:
        overrides = {value.id: value for value in self.user.overrides}
        result: list[PunctuationRecord] = []
        for entry in self.base.entries:
            override = overrides.get(entry.id)
            status: PunctuationStatus = (
                "suppressed"
                if entry.id in self.user.disabled
                else "overridden"
                if override is not None
                else "base"
            )
            result.append(
                PunctuationRecord(
                    id=entry.id,
                    status=status,
                    category=(
                        self.user.layout.category_of(entry.id)
                        if override is not None
                        else self.base.layout.category_of(entry.id)
                    ),
                    entry=override or entry,
                    base=entry,
                    override=override,
                )
            )
        result.extend(
            PunctuationRecord(
                entry.id, "user", self.user.layout.category_of(entry.id), entry
            )
            for entry in self.user.entries
        )
        return tuple(result)

    def record(self, entry_id: str) -> PunctuationRecord | None:
        return next((value for value in self.records if value.id == entry_id), None)


PunctuationCheck = Callable[[PunctuationAuthoring], None]


class PunctuationStore:
    """Validated edits of one `punctuation.json`; every save is one atomic write."""

    def __init__(self, base: SpokenPunctuationCatalog, *, data_dir: Path) -> None:
        if not isinstance(base, SpokenPunctuationCatalog):
            raise TypeError("a base SpokenPunctuationCatalog is required")
        user_data_dir()
        self._base = base
        self._path = data_dir / PUNCTUATION_FILE_NAME
        self._lock = threading.RLock()
        self._revision = 0
        self._unusable = False
        self._disk: str | None = None
        self._authoring = self._read()

    @classmethod
    def from_config(
        cls,
        transcription: TranscriptionConfig,
        *,
        data_dir: Path | None = None,
    ) -> PunctuationStore:
        return cls(
            load_base_spoken_punctuation(transcription),
            data_dir=(
                punctuation_data_dir(transcription.punctuation_user_dir)
                if data_dir is None
                else data_dir
            ),
        )

    @property
    def path(self) -> Path:
        return self._path

    def authoring(self) -> PunctuationAuthoring:
        with self._lock:
            return self._authoring

    def reload(self) -> PunctuationAuthoring:
        with self._lock:
            self._revision += 1
            self._authoring = self._read()
            return self._authoring

    # -- entries -----------------------------------------------------------

    def save(
        self,
        entry: SpokenPunctuationEntry,
        *,
        category: str | None = None,
        check: PunctuationCheck | None = None,
    ) -> PunctuationAuthoring:
        """Save a user entry, or a whole-entry override when the id names a base entry."""

        if not isinstance(entry, SpokenPunctuationEntry):
            raise TypeError("a SpokenPunctuationEntry is required")
        with self._lock:
            user = self._authoring.user
            if entry.id in user.stale_ids:
                # It would collide with its own built-in if that one returned.
                raise ValueError(
                    f"punctuation id {entry.id!r} is kept for a built-in entry this version "
                    "does not have; remove that change first"
                )
            default = next((value for value in self._base.entries if value.id == entry.id), None)
            is_override = default is not None
            current = user.overrides if is_override else user.entries
            updated = (*(value for value in current if value.id != entry.id), entry)
            if category is None:
                # A new override starts where its base entry is; an existing
                # record keeps its membership.
                category = (
                    user.layout.category_of(entry.id)
                    if entry.id in user.layout.membership
                    else self._base.layout.category_of(entry.id)
                    if is_override
                    else GENERAL_CATEGORY_ID
                )
            layout = with_moved_entry(
                user.layout, entry.id, category, self._base.layout.categories
            )
            if entry == default and category == self._base.layout.category_of(entry.id):
                # Edited back to its default: an override that changes nothing
                # would still call the entry customized.
                updated = tuple(value for value in updated if value.id != entry.id)
                layout = layout.without(entry.id)
            return self._write(
                replace(user, overrides=updated, layout=layout)
                if is_override
                else replace(user, entries=updated, layout=layout),
                check,
            )

    def remove(
        self, entry_id: str, *, check: PunctuationCheck | None = None
    ) -> PunctuationAuthoring:
        """Delete a user entry; a base entry can only be suppressed."""

        with self._lock:
            user = self._authoring.user
            if all(value.id != entry_id for value in user.entries):
                raise KeyError(f"unknown user punctuation entry: {entry_id!r}")
            return self._write(
                replace(
                    user,
                    entries=tuple(value for value in user.entries if value.id != entry_id),
                    layout=user.layout.without(entry_id),
                ),
                check,
            )

    def suppress(
        self, entry_id: str, *, check: PunctuationCheck | None = None
    ) -> PunctuationAuthoring:
        with self._lock:
            self._require_base(entry_id)
            user = self._authoring.user
            return self._write(replace(user, disabled=user.disabled | {entry_id}), check)

    def enable(
        self, entry_id: str, *, check: PunctuationCheck | None = None
    ) -> PunctuationAuthoring:
        """Undo suppression alone; an override the user made is kept."""

        with self._lock:
            self._require_base(entry_id)
            user = self._authoring.user
            return self._write(replace(user, disabled=user.disabled - {entry_id}), check)

    def restore(
        self, entry_id: str, *, check: PunctuationCheck | None = None
    ) -> PunctuationAuthoring:
        """Return a base entry to its shipped form, dropping suppression and override."""

        with self._lock:
            self._require_base(entry_id)
            user = self._authoring.user
            return self._write(
                replace(
                    user,
                    overrides=tuple(
                        value for value in user.overrides if value.id != entry_id
                    ),
                    disabled=user.disabled - {entry_id},
                    layout=user.layout.without(entry_id),
                ),
                check,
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
                self._write(PunctuationUserDocument(self._base.locale))
            except Exception:
                self._unusable = True
                raise
            return backup

    def remove_stale(self, entry_id: str) -> PunctuationAuthoring:
        """Forget a change to a base entry this version does not have."""

        with self._lock:
            user = self._authoring.user
            if entry_id not in user.stale_ids:
                raise KeyError(f"unknown unused change: {entry_id!r}")
            return self._write(
                replace(
                    user,
                    stale_overrides=tuple(
                        value for value in user.stale_overrides if value[0].id != entry_id
                    ),
                    stale_disabled=user.stale_disabled - {entry_id},
                )
            )

    # -- categories ----------------------------------------------------------

    def create_category(self, category_id: str, label: str) -> PunctuationAuthoring:
        return self._edit_layout(
            lambda layout, shipped: with_new_category(layout, category_id, label, shipped)
        )

    def rename_category(self, category_id: str, label: str) -> PunctuationAuthoring:
        return self._edit_layout(
            lambda layout, shipped: with_renamed_category(layout, category_id, label, shipped)
        )

    def delete_category(
        self, category_id: str, *, move_to: str | None = None
    ) -> PunctuationAuthoring:
        return self._edit_layout(
            lambda layout, shipped: without_category(layout, category_id, move_to, shipped)
        )

    def move_entry(self, entry_id: str, category_id: str) -> PunctuationAuthoring:
        with self._lock:
            if self._authoring.user.entry(entry_id) is None:
                raise KeyError(
                    f"{entry_id!r} is not a user punctuation entry or override; "
                    "a built-in entry keeps its category until it is customized"
                )
            return self._edit_layout(
                lambda layout, shipped: with_moved_entry(layout, entry_id, category_id, shipped)
            )

    # -- internals -----------------------------------------------------------

    def _edit_layout(
        self,
        change: Callable[[CategoryLayout, tuple[Category, ...]], CategoryLayout],
    ) -> PunctuationAuthoring:
        with self._lock:
            user = self._authoring.user
            return self._write(
                replace(user, layout=change(user.layout, self._base.layout.categories))
            )

    def _require_base(self, entry_id: str) -> None:
        if all(value.id != entry_id for value in self._base.entries):
            raise KeyError(f"unknown base punctuation entry: {entry_id!r}")

    def preview(self, user: PunctuationUserDocument) -> SpokenPunctuationCatalog:
        """Validate a hypothetical user document without writing anything."""

        return resolve_spoken_punctuation(self._base, user)

    def _write(
        self,
        user: PunctuationUserDocument,
        check: PunctuationCheck | None = None,
    ) -> PunctuationAuthoring:
        if check is not None:
            check(self._authoring)
        # The whole effective catalog is validated before anything is written.
        effective = resolve_spoken_punctuation(self._base, user)
        if self._unusable:
            # What the file holds was never in memory, so a save would replace
            # all of it with the one edit.
            raise StoreUnusableError(self._path)
        if disk_revision(self._path) != self._disk:
            raise StoreChangedOnDiskError(self._path)
        write_json_document(self._path, punctuation_user_to_data(user))
        self._disk = disk_revision(self._path)
        self._revision += 1
        self._authoring = PunctuationAuthoring(
            self._base, user, effective, self._path, self._revision
        )
        return self._authoring

    def _read(self) -> PunctuationAuthoring:
        empty = PunctuationUserDocument(self._base.locale)
        self._unusable = False
        try:
            self._disk = disk_revision(self._path)
            if self._disk is None:
                return PunctuationAuthoring(
                    self._base, empty, self._base, self._path, self._revision
                )
            user = punctuation_user_from_data(
                read_json_document(self._path, noun="punctuation user document"), self._base
            )
            _require_distinct_forms(user)
            try:
                effective = resolve_spoken_punctuation(self._base, user)
            except ValueError as exc:
                raise StoreConflictError(str(exc)) from exc
        except (OSError, TypeError, ValueError) as exc:
            self._unusable = True
            return PunctuationAuthoring(
                self._base,
                empty,
                None,
                self._path,
                self._revision,
                f"{self._path}: {type(exc).__name__}: {exc}",
                failure_cause(exc),
            )
        return PunctuationAuthoring(self._base, user, effective, self._path, self._revision)


def _require_distinct_forms(user: PunctuationUserDocument) -> None:
    """Tell the document's own mistake from a conflict with the built-in entries."""

    owners: dict[tuple[str, ...], str] = {}
    for entry in (*user.entries, *user.overrides):
        if entry.id in user.disabled:
            continue
        for form in entry.normalized_patterns:
            if form in owners:
                raise ValueError(
                    f"a spoken form is ambiguous between {owners[form]!r} and {entry.id!r}"
                )
            owners[form] = entry.id


def _require_mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{context} must be a JSON object")
    return cast(Mapping[str, object], value)


def _require_exact_keys(
    value: Mapping[str, object], required: set[str], context: str
) -> None:
    missing = sorted(required - set(value))
    unknown = sorted(set(value) - required)
    if missing:
        raise StoreFormatError(f"{context} is missing key(s): {', '.join(missing)}")
    if unknown:
        raise StoreFormatError(f"{context} has unknown key(s): {', '.join(unknown)}")


__all__ = [
    "PUNCTUATION_FILE_NAME",
    "PUNCTUATION_FOLDER_NAME",
    "PunctuationAuthoring",
    "PunctuationRecord",
    "PunctuationStatus",
    "PunctuationStore",
    "PunctuationUserDocument",
    "load_base_spoken_punctuation",
    "load_effective_spoken_punctuation",
    "punctuation_data_dir",
    "punctuation_user_from_data",
    "punctuation_user_to_data",
    "resolve_spoken_punctuation",
]
