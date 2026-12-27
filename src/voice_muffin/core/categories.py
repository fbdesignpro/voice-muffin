# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Authoring categories shared by every categorized catalog.

A category is organizational metadata only. It never reaches a matcher, a
score, a semantic digest, or `configuration_generation`; it exists so a person
can find and group what they authored. Shipped catalogs declare one category
per YAML file, and user stores declare theirs inside the one JSON document they
already write atomically.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, TypeAlias, cast

import yaml

CategoryLayer: TypeAlias = Literal["builtin", "shipped", "user"]

# The reserved category every user layer has without declaring it.
GENERAL_CATEGORY_ID = "general"
GENERAL_CATEGORY_LABEL = "General"

# Resource ceilings, not authoring targets.
CATEGORY_MAX_COUNT = 256
CATEGORY_MAX_ID_CHARS = 64
CATEGORY_MAX_LABEL_CHARS = 64

_STABLE_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_LOCALE_RE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})+$")
# Labels are single-line display text, under the same rule as authored text.
_NONINLINE_CATEGORIES = frozenset({"Cc", "Zl", "Zp"})


@dataclass(frozen=True)
class Category:
    """One group of authored entries, identified by an id that outlives its label."""

    id: str
    label: str
    layer: CategoryLayer = "user"

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not _STABLE_ID_RE.fullmatch(self.id):
            raise ValueError(f"category id must be stable: {self.id!r}")
        if len(self.id) > CATEGORY_MAX_ID_CHARS:
            raise ValueError(f"category id exceeds the character bound: {self.id!r}")
        if not isinstance(self.label, str):
            raise TypeError(f"category {self.id!r} label must be a string")
        if not self.label or self.label.strip() != self.label:
            raise ValueError(f"category {self.id!r} label must be nonempty and trimmed")
        if any(unicodedata.category(value) in _NONINLINE_CATEGORIES for value in self.label):
            raise ValueError(f"category {self.id!r} label must be single-line text")
        if len(self.label) > CATEGORY_MAX_LABEL_CHARS:
            raise ValueError(f"category {self.id!r} label exceeds the character bound")
        if self.layer not in {"builtin", "shipped", "user"}:
            raise ValueError(f"unknown category layer: {self.layer!r}")
        if (self.id == GENERAL_CATEGORY_ID) != (self.layer == "builtin"):
            raise ValueError(
                f"category id {self.id!r} is reserved"
                if self.id == GENERAL_CATEGORY_ID
                else f"category {self.id!r} is not built in"
            )

    @property
    def editable(self) -> bool:
        return self.layer == "user"


GENERAL_CATEGORY = Category(GENERAL_CATEGORY_ID, GENERAL_CATEGORY_LABEL, "builtin")


@dataclass(frozen=True)
class CategoryLayout:
    """Immutable category definitions and entry membership of one catalog layer."""

    categories: tuple[Category, ...] = ()
    membership: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.categories, tuple):
            raise TypeError("category definitions must be a tuple")
        object.__setattr__(self, "membership", MappingProxyType(dict(self.membership)))

    def __hash__(self) -> int:
        return hash((self.categories, tuple(sorted(self.membership.items()))))

    def category(self, category_id: str) -> Category | None:
        return next((value for value in self.categories if value.id == category_id), None)

    def category_of(self, entry_id: str) -> str:
        """The entry's category; an entry no one placed belongs to General."""

        return self.membership.get(entry_id, GENERAL_CATEGORY_ID)

    def entries_in(self, category_id: str) -> tuple[str, ...]:
        return tuple(sorted(key for key, value in self.membership.items() if value == category_id))

    def placing(self, entry_id: str, category_id: str) -> CategoryLayout:
        return CategoryLayout(self.categories, {**self.membership, entry_id: category_id})

    def without(self, entry_id: str) -> CategoryLayout:
        kept = {key: value for key, value in self.membership.items() if key != entry_id}
        return CategoryLayout(self.categories, kept)


EMPTY_LAYOUT = CategoryLayout()


def available_categories(
    user: CategoryLayout,
    shipped: tuple[Category, ...] = (),
) -> tuple[Category, ...]:
    """Every category a user entry of this catalog may reference, General first."""

    return (GENERAL_CATEGORY, *shipped, *user.categories)


def validate_categories(
    user: Iterable[Category],
    shipped: tuple[Category, ...] = (),
    *,
    context: str = "categories",
) -> None:
    """Enforce the rules that span one catalog's categories rather than one of them."""

    ids: dict[str, str] = {GENERAL_CATEGORY_ID: "the reserved General category"}
    labels: dict[str, str] = {GENERAL_CATEGORY_LABEL.casefold(): GENERAL_CATEGORY_ID}
    for value in shipped:
        ids[value.id] = "a built-in category"
        labels[value.label.casefold()] = value.id
    count = 0
    for value in user:
        count += 1
        previous = ids.get(value.id)
        if previous is not None:
            raise ValueError(f"{context}: category id {value.id!r} is already used by {previous}")
        ids[value.id] = "another category"
        owner = labels.get(value.label.casefold())
        if owner is not None:
            raise ValueError(
                f"{context}: category {value.id!r} label {value.label!r} "
                f"is already used by category {owner!r}"
            )
        labels[value.label.casefold()] = value.id
    if count > CATEGORY_MAX_COUNT:
        raise ValueError(f"{context}: more than {CATEGORY_MAX_COUNT} categories")


def validate_membership(
    layout: CategoryLayout,
    entry_ids: Iterable[str],
    shipped: tuple[Category, ...] = (),
    *,
    context: str = "entry",
) -> None:
    """Every entry must reference a category that exists; nothing is moved silently."""

    known = {value.id for value in available_categories(layout, shipped)}
    for entry_id in entry_ids:
        category_id = layout.membership.get(entry_id)
        if category_id is None:
            raise ValueError(f"{context} {entry_id!r} has no category")
        if category_id not in known:
            raise ValueError(f"{context} {entry_id!r} references unknown category {category_id!r}")


def with_new_category(
    layout: CategoryLayout,
    category_id: str,
    label: str,
    shipped: tuple[Category, ...] = (),
) -> CategoryLayout:
    """Add an empty user category."""

    categories = (*layout.categories, Category(category_id, label))
    validate_categories(categories, shipped, context=f"category {category_id!r}")
    return CategoryLayout(
        tuple(sorted(categories, key=lambda value: value.id)), layout.membership
    )


def with_renamed_category(
    layout: CategoryLayout,
    category_id: str,
    label: str,
    shipped: tuple[Category, ...] = (),
) -> CategoryLayout:
    """Change a label; the id, and so every reference to it, stays."""

    _require_user_category(layout, category_id, shipped)
    categories = tuple(
        Category(value.id, label) if value.id == category_id else value
        for value in layout.categories
    )
    validate_categories(categories, shipped, context=f"category {category_id!r}")
    return CategoryLayout(categories, layout.membership)


def without_category(
    layout: CategoryLayout,
    category_id: str,
    move_to: str | None = None,
    shipped: tuple[Category, ...] = (),
) -> CategoryLayout:
    """Remove a user category that is empty, or whose entries are explicitly moved."""

    _require_user_category(layout, category_id, shipped)
    members = layout.entries_in(category_id)
    if members and move_to is None:
        raise ValueError(
            f"category {category_id!r} still has {len(members)} entries; "
            "move them to another category first"
        )
    if move_to is not None:
        if move_to == category_id:
            raise ValueError(f"category {category_id!r} cannot receive its own entries")
        _require_known(layout, move_to, shipped)
    membership = {
        key: (move_to if value == category_id and move_to is not None else value)
        for key, value in layout.membership.items()
    }
    return CategoryLayout(
        tuple(value for value in layout.categories if value.id != category_id), membership
    )


def with_moved_entry(
    layout: CategoryLayout,
    entry_id: str,
    category_id: str,
    shipped: tuple[Category, ...] = (),
) -> CategoryLayout:
    """Move one entry; only its membership changes."""

    _require_known(layout, category_id, shipped)
    return layout.placing(entry_id, category_id)


def _require_known(
    layout: CategoryLayout, category_id: str, shipped: tuple[Category, ...]
) -> None:
    if all(value.id != category_id for value in available_categories(layout, shipped)):
        raise KeyError(f"unknown category: {category_id!r}")


def _require_user_category(
    layout: CategoryLayout, category_id: str, shipped: tuple[Category, ...]
) -> None:
    _require_known(layout, category_id, shipped)
    if layout.category(category_id) is None:
        raise ValueError(f"category {category_id!r} is read-only")


def generate_stable_id(text: str, taken: Iterable[str], *, prefix: str = "") -> str:
    """Derive a readable stable id from display text, never colliding with `taken`."""

    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "_", folded.casefold()).strip("_")
    stem = f"{prefix}{slug}"[: CATEGORY_MAX_ID_CHARS - 8].strip("_")
    if not stem or not stem[0].isalpha():
        stem = f"c_{stem}".rstrip("_") if stem else "entry"
    used = set(taken)
    if stem not in used:
        return stem
    number = 2
    while f"{stem}_{number}" in used:
        number += 1
    return f"{stem}_{number}"


# ---------------------------------------------------------------------------
# User stores


def user_categories_from_data(
    raw: object,
    *,
    shipped: tuple[Category, ...] = (),
    context: str,
) -> tuple[Category, ...]:
    """Parse a user document's `categories` mapping of id to label."""

    mapping = _require_mapping(raw, f"{context} categories")
    result = tuple(
        Category(category_id, cast(str, label)) for category_id, label in mapping.items()
    )
    validate_categories(result, shipped, context=context)
    return tuple(sorted(result, key=lambda value: value.id))


def user_categories_to_data(layout: CategoryLayout) -> dict[str, str]:
    return {
        value.id: value.label
        for value in sorted(layout.categories, key=lambda value: value.id)
    }


# ---------------------------------------------------------------------------
# Shipped category files


class _UniqueKeyLoader(yaml.SafeLoader):
    """YAML without silent overrides: a repeated key is an authoring error."""


def _construct_unique_mapping(
    loader: _UniqueKeyLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> dict[object, object]:
    loader.flatten_mapping(node)
    result: dict[object, object] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in result
        except TypeError as exc:
            raise TypeError("category file YAML keys must be scalar") from exc
        if duplicate:
            raise ValueError(f"duplicate key: {key!r}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


@dataclass(frozen=True)
class CategoryDocument:
    """One shipped category file: its declared category and its raw declarations."""

    source: str
    locale: str
    category: Category
    declarations: Mapping[str, object]


def category_document_from_data(
    raw: object,
    *,
    declarations_key: str,
    noun: str,
    source: str = "",
) -> CategoryDocument:
    root = _require_mapping(raw, f"{noun} catalog")
    _require_exact_keys(
        root,
        {"schema_version", "locale", "category", declarations_key},
        f"{noun} catalog",
    )
    if root["schema_version"] != 1 or type(root["schema_version"]) is not int:
        raise ValueError(f"{noun} schema version must be 1")
    locale = root["locale"]
    if not isinstance(locale, str) or not _LOCALE_RE.fullmatch(locale):
        raise ValueError(f"{noun} locale is invalid")
    declared = _require_mapping(root["category"], f"{noun} category")
    _require_exact_keys(declared, {"id", "label"}, f"{noun} category")
    return CategoryDocument(
        source=source,
        locale=locale,
        category=Category(
            cast(str, declared["id"]), cast(str, declared["label"]), "shipped"
        ),
        declarations=_require_mapping(root[declarations_key], declarations_key),
    )


def read_category_directory(
    directory: str | Path,
    *,
    declarations_key: str,
    noun: str,
) -> tuple[CategoryDocument, ...]:
    """Read every category file of one shipped catalog, in filename order.

    The filename is for human organization: identity comes from each file's
    declared category. A missing directory is an error rather than an empty
    catalog, so a mistyped path can never silently disable a whole catalog.
    """

    root = Path(directory)
    try:
        return _read_category_files(root, declarations_key=declarations_key, noun=noun)
    except (OSError, TypeError, ValueError) as exc:
        # A note rather than a type of its own, so every caller still catches what
        # it always did; only a surface that can open the folder asks which it was.
        exc.add_note(f"{_CATALOG_NOTE}{root}")
        raise


_CATALOG_NOTE = "built-in catalog: "


def mark_builtin_catalog_failure(exc: BaseException, location: Path) -> None:
    """Note that a load failed on a built-in catalog, so a repair UI says so."""

    exc.add_note(f"{_CATALOG_NOTE}{location}")


def load_strict_yaml(text: str) -> object:
    """Parse authored YAML; a repeated key is an error, never a silent override."""

    return yaml.load(text, Loader=_UniqueKeyLoader)


def failed_catalog_directory(exc: BaseException) -> Path | None:
    """The built-in directory a load failed on, if it failed on one."""

    for note in getattr(exc, "__notes__", ()):
        if note.startswith(_CATALOG_NOTE):
            return Path(note.removeprefix(_CATALOG_NOTE))
    return None


def _read_category_files(
    root: Path, *, declarations_key: str, noun: str
) -> tuple[CategoryDocument, ...]:
    if not root.is_dir():
        raise FileNotFoundError(f"{noun} category directory not found: {root}")
    documents: list[CategoryDocument] = []
    for path in sorted(root.glob("*.yaml"), key=lambda value: value.name):
        try:
            raw: Any = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
            documents.append(
                category_document_from_data(
                    raw, declarations_key=declarations_key, noun=noun, source=str(path)
                )
            )
        except yaml.YAMLError as exc:
            raise ValueError(f"{path}: invalid {noun} YAML: {exc}") from exc
        except (TypeError, ValueError) as exc:
            raise located_error(exc, path) from exc
    return tuple(documents)


def located_error(exc: Exception, where: object) -> TypeError | ValueError:
    """Name the file behind a validation error.

    Rebuilt rather than re-raised as its own type: a subclass such as
    UnicodeDecodeError cannot be constructed from a message.
    """

    message = f"{where}: {exc}"
    return TypeError(message) if isinstance(exc, TypeError) else ValueError(message)


def layout_from_documents(
    documents: Iterable[CategoryDocument],
    *,
    noun: str,
) -> tuple[str | None, CategoryLayout]:
    """Aggregate category files: one locale, and unique category and entry ids."""

    locale: tuple[str, str] | None = None
    categories: dict[str, CategoryDocument] = {}
    labels: dict[str, CategoryDocument] = {}
    membership: dict[str, str] = {}
    sources: dict[str, str] = {}
    for document in documents:
        if locale is None:
            locale = (document.locale, document.source)
        elif document.locale.casefold() != locale[0].casefold():
            raise ValueError(
                _located(
                    f"{noun} locale {document.locale!r} differs from {locale[0]!r}",
                    document.source,
                    locale[1],
                )
            )
        category = document.category
        for owner, value, what in (
            (categories.get(category.id), category.id, "id"),
            (labels.get(category.label.casefold()), category.label, "label"),
        ):
            if owner is not None:
                raise ValueError(
                    _located(
                        f"{noun} category {what} {value!r} is declared twice",
                        document.source,
                        owner.source,
                    )
                )
        categories[category.id] = document
        labels[category.label.casefold()] = document
        for entry_id in document.declarations:
            if entry_id in membership:
                raise ValueError(
                    _located(
                        f"{noun} id {entry_id!r} is declared twice",
                        document.source,
                        sources[entry_id],
                    )
                )
            membership[entry_id] = category.id
            sources[entry_id] = document.source
    if len(categories) > CATEGORY_MAX_COUNT:
        raise ValueError(f"{noun} catalog has more than {CATEGORY_MAX_COUNT} categories")
    return (
        None if locale is None else locale[0],
        CategoryLayout(tuple(value.category for value in categories.values()), membership),
    )


def _located(message: str, *sources: str) -> str:
    named = [value for value in sources if value]
    return f"{message}: {' and '.join(dict.fromkeys(named))}" if named else message


def locate_shipped_directory(relative: Path) -> Path:
    """Find a shipped category directory in the working tree, source tree, or install."""

    if relative.is_dir():
        return relative
    source_path = Path(__file__).resolve().parents[3] / relative
    if source_path.is_dir():
        return source_path
    installed = _locate_installed_directory(relative)
    if installed is not None:
        return installed
    missing = FileNotFoundError(
        f"Shipped catalog directory not found in source or installed data: {relative}"
    )
    missing.add_note(f"{_CATALOG_NOTE}{relative}")
    raise missing


def _locate_installed_directory(relative: Path) -> Path | None:
    try:
        installed_distribution = distribution("voice-muffin")
    except PackageNotFoundError:
        return None
    direct = Path(str(installed_distribution.locate_file(relative.as_posix())))
    if direct.is_dir():
        return direct
    expected_parts = relative.parts
    # Wheel data files land beside the interpreter prefix, so the directory is
    # found through any one category file the manifest lists inside it.
    for installed_file in installed_distribution.files or ():
        parts = installed_file.parts
        if len(parts) <= len(expected_parts) or parts[-1].rpartition(".")[2] != "yaml":
            continue
        if parts[-len(expected_parts) - 1 : -1] != expected_parts:
            continue
        candidate = Path(str(installed_distribution.locate_file(installed_file)))
        if candidate.is_file():
            return candidate.parent
    return None


def _require_mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{context} must be a mapping")
    if not all(isinstance(key, str) for key in value):
        raise TypeError(f"{context} keys must be strings")
    return cast(Mapping[str, object], value)


def _require_exact_keys(
    value: Mapping[str, object], required: set[str], context: str
) -> None:
    missing = sorted(required - set(value))
    unknown = sorted(set(value) - required)
    if missing:
        raise ValueError(f"{context} is missing key(s): {', '.join(missing)}")
    if unknown:
        raise ValueError(f"{context} has unknown key(s): {', '.join(unknown)}")


__all__ = [
    "CATEGORY_MAX_COUNT",
    "CATEGORY_MAX_ID_CHARS",
    "CATEGORY_MAX_LABEL_CHARS",
    "EMPTY_LAYOUT",
    "GENERAL_CATEGORY",
    "GENERAL_CATEGORY_ID",
    "GENERAL_CATEGORY_LABEL",
    "Category",
    "CategoryDocument",
    "CategoryLayer",
    "CategoryLayout",
    "available_categories",
    "category_document_from_data",
    "failed_catalog_directory",
    "generate_stable_id",
    "layout_from_documents",
    "load_strict_yaml",
    "locate_shipped_directory",
    "located_error",
    "mark_builtin_catalog_failure",
    "read_category_directory",
    "user_categories_from_data",
    "user_categories_to_data",
    "validate_categories",
    "validate_membership",
    "with_moved_entry",
    "with_new_category",
    "with_renamed_category",
    "without_category",
]
