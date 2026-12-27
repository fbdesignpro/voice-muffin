# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The built-in application entries shipped with Voice Muffin.

They live in one YAML file inside a catalog directory, located like the other
shipped catalogs so the source tree, an installed wheel, and the portable
build all find it. The user's own entries and changes are a separate layer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import yaml

from voice_muffin.core.categories import (
    load_strict_yaml,
    locate_shipped_directory,
    mark_builtin_catalog_failure,
)

from .model import (
    APPLICATION_MAX_COUNT,
    ApplicationDefinition,
    application_from_data,
    application_to_data,
)

DEFAULT_APPLICATIONS_DIR = Path("config/applications")
APPLICATIONS_FILE_NAME = "applications.yaml"
APPLICATIONS_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class BuiltinApplicationCatalog:
    entries: tuple[ApplicationDefinition, ...] = ()
    semantic_digest: str = ""
    schema_version: int = APPLICATIONS_SCHEMA_VERSION

    def __post_init__(self) -> None:
        ids = [entry.id for entry in self.entries]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate built-in application id")
        if len(ids) > APPLICATION_MAX_COUNT:
            raise ValueError(f"more than {APPLICATION_MAX_COUNT} built-in applications")
        if not self.semantic_digest:
            object.__setattr__(self, "semantic_digest", _digest(self.entries))

    def entry(self, entry_id: str) -> ApplicationDefinition | None:
        return next((value for value in self.entries if value.id == entry_id), None)

    @property
    def ids(self) -> frozenset[str]:
        return frozenset(entry.id for entry in self.entries)


def application_catalog_from_data(raw: object, *, context: str) -> BuiltinApplicationCatalog:
    if not isinstance(raw, dict) or set(raw) != {"schema_version", "applications"}:
        raise ValueError(f"{context} must have exactly schema_version and applications")
    if raw["schema_version"] != APPLICATIONS_SCHEMA_VERSION or type(
        raw["schema_version"]
    ) is not int:
        raise ValueError(f"{context} schema_version must be {APPLICATIONS_SCHEMA_VERSION}")
    applications = raw["applications"]
    if not isinstance(applications, dict) or not all(
        isinstance(key, str) for key in applications
    ):
        raise TypeError(f"{context} applications must be a mapping of id to entry")
    entries = tuple(
        application_from_data(entry_id, value, builtin=True, context=context)
        for entry_id, value in applications.items()
    )
    return BuiltinApplicationCatalog(entries)


def load_application_catalog(directory: str | Path) -> BuiltinApplicationCatalog:
    """Read one complete built-in catalog; a custom directory is never merged with ours."""

    path = Path(directory) / APPLICATIONS_FILE_NAME
    try:
        text = path.read_text(encoding="utf-8")
        try:
            raw = load_strict_yaml(text)
        except yaml.YAMLError as exc:
            raise ValueError(f"invalid YAML in {path}: {exc}") from exc
        return application_catalog_from_data(raw, context=str(path))
    except (OSError, TypeError, ValueError) as exc:
        # A repair UI must say the file is built in, not offer to edit it.
        mark_builtin_catalog_failure(exc, Path(directory))
        raise


def locate_default_application_catalog() -> Path:
    return locate_shipped_directory(DEFAULT_APPLICATIONS_DIR)


def load_default_application_catalog() -> BuiltinApplicationCatalog:
    return load_application_catalog(locate_default_application_catalog())


def _digest(entries: tuple[ApplicationDefinition, ...]) -> str:
    canonical = {
        "schema_version": APPLICATIONS_SCHEMA_VERSION,
        "applications": {
            entry.id: application_to_data(entry, builtin=True) for entry in entries
        },
    }
    encoded = json.dumps(
        canonical, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode()
    return sha256(b"voice-muffin.applications.v1\0" + encoded).hexdigest()


__all__ = [
    "APPLICATIONS_FILE_NAME",
    "APPLICATIONS_SCHEMA_VERSION",
    "DEFAULT_APPLICATIONS_DIR",
    "BuiltinApplicationCatalog",
    "application_catalog_from_data",
    "load_application_catalog",
    "load_default_application_catalog",
    "locate_default_application_catalog",
]
