# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The user's two application files: settings over the built-in entries, and switch names.

`application-settings.json` holds the user's own entries, their whole-record
changes to built-in entries (`overrides`), and the built-in entries they turned
off (`disabled`). A change to a built-in entry this version no longer has is
kept and written back unchanged, so it returns with the entry; it is reported
and can be removed. `switch-names.json` holds the remembered "switch to" names.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from voice_muffin.commands.application_preferences import ApplicationPreference
from voice_muffin.core.json_store import StoreConflictError, StoreFormatError

from .catalog import BuiltinApplicationCatalog
from .effective import ApplicationCatalog, EffectiveApplication
from .model import (
    APPLICATION_MAX_COUNT,
    ApplicationDefinition,
    application_from_data,
    application_to_data,
)

SETTINGS_FILE_NAME = "application-settings.json"
SWITCH_NAMES_FILE_NAME = "switch-names.json"
SETTINGS_SCHEMA_VERSION = 1
SWITCH_NAMES_SCHEMA_VERSION = 1
_SETTINGS_KEYS = frozenset({"schema_version", "applications", "overrides", "disabled"})
_SWITCH_NAMES_KEYS = frozenset({"schema_version", "switch_names"})
_SWITCH_NAME_KEYS = frozenset({"phrase", "executable", "title", "app_name"})


def inherit_builtin(
    entry: ApplicationDefinition, builtin: ApplicationDefinition
) -> ApplicationDefinition:
    """A changed built-in entry keeps the behavior only built-in entries may have."""

    return replace(
        entry,
        behaviors=replace(
            entry.behaviors, docs_accessibility=builtin.behaviors.docs_accessibility
        ),
    )


@dataclass(frozen=True)
class ApplicationSettings:
    """The user's layer over the built-in entries, exactly as stored."""

    entries: tuple[ApplicationDefinition, ...] = ()
    overrides: Mapping[str, ApplicationDefinition] = field(
        default_factory=lambda: MappingProxyType({})
    )
    disabled: frozenset[str] = frozenset()

    def entry(self, entry_id: str) -> ApplicationDefinition | None:
        return next((value for value in self.entries if value.id == entry_id), None)

    def stale_ids(self, builtin: BuiltinApplicationCatalog) -> tuple[str, ...]:
        """Changed or disabled built-in ids this version does not have."""

        return tuple(sorted((set(self.overrides) | self.disabled) - builtin.ids))

    def effective(self, builtin: BuiltinApplicationCatalog) -> ApplicationCatalog:
        """The entries in force: built-in ones as changed and not disabled, then the user's."""

        shipped = tuple(
            EffectiveApplication(
                inherit_builtin(self.overrides[entry.id], entry)
                if entry.id in self.overrides
                else entry,
                True,
            )
            for entry in builtin.entries
            if entry.id not in self.disabled
        )
        return ApplicationCatalog(
            (*shipped, *(EffectiveApplication(entry, False) for entry in self.entries))
        )

    def with_entry(self, entry: ApplicationDefinition) -> ApplicationSettings:
        others = tuple(value for value in self.entries if value.id != entry.id)
        return replace(self, entries=tuple(sorted((*others, entry), key=lambda v: v.id)))

    def without_entry(self, entry_id: str) -> ApplicationSettings:
        return replace(self, entries=tuple(v for v in self.entries if v.id != entry_id))

    def with_override(self, entry: ApplicationDefinition) -> ApplicationSettings:
        return replace(self, overrides=MappingProxyType({**self.overrides, entry.id: entry}))

    def without_override(self, entry_id: str) -> ApplicationSettings:
        return replace(
            self,
            overrides=MappingProxyType(
                {key: value for key, value in self.overrides.items() if key != entry_id}
            ),
        )

    def with_disabled(self, entry_id: str, disabled: bool) -> ApplicationSettings:
        values = self.disabled | {entry_id} if disabled else self.disabled - {entry_id}
        return replace(self, disabled=frozenset(values))


def settings_from_data(
    raw: Mapping[str, object], builtin: BuiltinApplicationCatalog, *, context: str
) -> ApplicationSettings:
    """Parse strictly; a user id that a built-in entry already has is a conflict."""

    if set(raw) != _SETTINGS_KEYS:
        raise StoreFormatError(
            f"{context} must have exactly: {', '.join(sorted(_SETTINGS_KEYS))}"
        )
    if raw["schema_version"] != SETTINGS_SCHEMA_VERSION or type(
        raw["schema_version"]
    ) is not int:
        raise StoreFormatError(f"{context} schema_version must be {SETTINGS_SCHEMA_VERSION}")
    applications = _mapping(raw["applications"], f"{context} applications")
    overrides = _mapping(raw["overrides"], f"{context} overrides")
    disabled = raw["disabled"]
    if not isinstance(disabled, list) or not all(isinstance(v, str) for v in disabled):
        raise TypeError(f"{context} disabled must be a list of ids")
    if len(set(disabled)) != len(disabled):
        raise ValueError(f"{context} disabled lists an id twice")
    entries = tuple(
        application_from_data(entry_id, value, builtin=False, context=context)
        for entry_id, value in sorted(applications.items())
    )
    if len(entries) > APPLICATION_MAX_COUNT:
        raise ValueError(f"{context} has more than {APPLICATION_MAX_COUNT} applications")
    clashes = sorted({entry.id for entry in entries} & builtin.ids)
    if clashes:
        raise StoreConflictError(
            f"{context}: your application id {clashes[0]!r} is also a built-in one"
        )
    return ApplicationSettings(
        entries=entries,
        overrides=MappingProxyType({
            entry_id: application_from_data(entry_id, value, builtin=False, context=context)
            for entry_id, value in sorted(overrides.items())
        }),
        disabled=frozenset(disabled),
    )


def settings_to_data(settings: ApplicationSettings) -> dict[str, object]:
    return {
        "schema_version": SETTINGS_SCHEMA_VERSION,
        "applications": {
            entry.id: application_to_data(entry, builtin=False) for entry in settings.entries
        },
        "overrides": {
            entry_id: application_to_data(entry, builtin=False)
            for entry_id, entry in sorted(settings.overrides.items())
        },
        "disabled": sorted(settings.disabled),
    }


def switch_names_from_data(
    raw: Mapping[str, object], *, context: str
) -> tuple[ApplicationPreference, ...]:
    if set(raw) != _SWITCH_NAMES_KEYS:
        raise StoreFormatError(
            f"{context} must have exactly: {', '.join(sorted(_SWITCH_NAMES_KEYS))}"
        )
    if raw["schema_version"] != SWITCH_NAMES_SCHEMA_VERSION or type(
        raw["schema_version"]
    ) is not int:
        raise StoreFormatError(
            f"{context} schema_version must be {SWITCH_NAMES_SCHEMA_VERSION}"
        )
    values = raw["switch_names"]
    if not isinstance(values, list):
        raise TypeError(f"{context} switch_names must be a list")
    entries: list[ApplicationPreference] = []
    for index, value in enumerate(values):
        item = _mapping(value, f"{context} switch name {index}")
        if set(item) != _SWITCH_NAME_KEYS:
            raise ValueError(
                f"{context} switch name {index} must have exactly: "
                f"{', '.join(sorted(_SWITCH_NAME_KEYS))}"
            )
        entries.append(ApplicationPreference(**item))  # type: ignore[arg-type]
    if len({entry.phrase for entry in entries}) != len(entries):
        raise ValueError(f"{context} lists one switch name twice")
    return tuple(sorted(entries, key=lambda entry: entry.phrase))


def switch_names_to_data(entries: tuple[ApplicationPreference, ...]) -> dict[str, object]:
    return {
        "schema_version": SWITCH_NAMES_SCHEMA_VERSION,
        "switch_names": [
            {
                "phrase": entry.phrase,
                "executable": entry.executable,
                "title": entry.title,
                "app_name": entry.app_name,
            }
            for entry in sorted(entries, key=lambda value: value.phrase)
        ],
    }


def _mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise TypeError(f"{context} must be an object with text keys")
    return value


__all__ = [
    "SETTINGS_FILE_NAME",
    "SWITCH_NAMES_FILE_NAME",
    "ApplicationSettings",
    "inherit_builtin",
    "settings_from_data",
    "settings_to_data",
    "switch_names_from_data",
    "switch_names_to_data",
]
