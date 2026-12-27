# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The user's layer over the built-in command packs: `commands.json`.

The document holds declarations, never a second matcher. Built-in pack
declarations and the user's changes resolve into one ordered declaration list
that the loader's compiler turns into the specs the runtime uses. The catalog is
configuration-scoped: a save reaches recognition only when the environment is
rebuilt (Apply, or the next start).
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

from voice_muffin.commands.loader import (
    CommandDeclaration,
    CompiledDeclarations,
    DeclarationKind,
    PackDiagnostic,
    PackLoadResult,
    PackTree,
    compile_declarations,
    definition_from_data,
    pack_file_paths,
    read_pack_sources,
    resolve_packs_dir,
)
from voice_muffin.commands.model import CommandSpec
from voice_muffin.core.categories import (
    EMPTY_LAYOUT,
    Category,
    CategoryLayout,
    user_categories_from_data,
    user_categories_to_data,
    validate_membership,
)
from voice_muffin.core.json_store import StoreDamagedError, StoreFormatError
from voice_muffin.core.user_data import user_data_dir
from voice_muffin.directives.catalog import DirectiveCatalog, DirectiveCatalogIdentity

COMMANDS_FOLDER_NAME = "commands"
COMMANDS_FILE_NAME = "commands.json"
USER_ID_PREFIX = "user."
# User ids live in their own namespace, so they never meet a built-in id or a
# generated `#variant-N` id.
_USER_ID_RE = re.compile(r"^user\.[a-z0-9_]+$")
_DOCUMENT_KEYS = frozenset(
    {
        "schema_version",
        "categories",
        "commands",
        "formatters",
        "overrides",
        "disabled",
        "builtin_categories",
    }
)
_ENTRY_KEYS = frozenset({"category", "definition"})
_DOCUMENT_NOUN = "commands user document"


def command_data_dir(configured: str | Path = "") -> Path:
    """Resolve the folder of `commands.json`, honoring `[commands] data_dir`."""

    if not isinstance(configured, str | Path):
        raise TypeError("commands.data_dir must be a path or a string")
    trimmed = str(configured).strip()
    if trimmed:
        user_data_dir()  # Configured stores also participate in the process data lock.
        return Path(trimmed)
    return user_data_dir() / COMMANDS_FOLDER_NAME


def command_user_path(configured: str | Path = "") -> Path:
    return command_data_dir(configured) / COMMANDS_FILE_NAME


@dataclass(frozen=True)
class UserCommand:
    """One command or formatter the user made, with its definition as stored."""

    id: str
    kind: DeclarationKind
    definition: Mapping[str, object]


@dataclass(frozen=True)
class CommandUserDocument:
    """Everything `commands.json` declares; definitions stay JSON until compiled.

    Keeping definitions as stored means one malformed entry is an error on that
    entry, not a document nobody can open, and an override of a built-in this
    version no longer has is written back untouched.
    """

    # User categories; membership covers user entries and moved built-ins.
    layout: CategoryLayout = EMPTY_LAYOUT
    entries: tuple[UserCommand, ...] = ()
    overrides: Mapping[str, Mapping[str, object]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    disabled: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "overrides", MappingProxyType(dict(self.overrides)))

    def entry(self, entry_id: str) -> UserCommand | None:
        return next((value for value in self.entries if value.id == entry_id), None)

    @property
    def entry_ids(self) -> frozenset[str]:
        return frozenset(value.id for value in self.entries)

    def builtin_categories(self) -> dict[str, str]:
        """Where built-ins are listed instead of their pack's category."""

        users = self.entry_ids
        return {
            key: value for key, value in self.layout.membership.items() if key not in users
        }

    def stale_ids(self, builtin_ids: frozenset[str] | set[str]) -> tuple[str, ...]:
        """Changes to built-ins this version does not have: kept, reported, removable."""

        referenced = (
            set(self.overrides) | set(self.disabled) | set(self.builtin_categories())
        )
        return tuple(sorted(referenced - set(builtin_ids)))

    def without_stale(self, entry_id: str) -> CommandUserDocument:
        return replace(
            self,
            overrides={k: v for k, v in self.overrides.items() if k != entry_id},
            disabled=self.disabled - {entry_id},
            layout=self.layout.without(entry_id),
        )


EMPTY_USER_DOCUMENT = CommandUserDocument()


def command_user_from_data(
    raw: object,
    *,
    builtin_categories: tuple[Category, ...] = (),
) -> CommandUserDocument:
    """Parse the document's structure strictly; definitions are checked at compile time."""

    context = _DOCUMENT_NOUN
    root = _require_mapping(raw, context)
    _require_exact_keys(root, set(_DOCUMENT_KEYS), context)
    if root["schema_version"] != 1 or type(root["schema_version"]) is not int:
        raise StoreFormatError(f"{context} schema version must be 1")
    categories = user_categories_from_data(
        root["categories"], shipped=builtin_categories, context=context
    )
    membership: dict[str, str] = {}
    entries: list[UserCommand] = []
    for section, kind in (("commands", "command"), ("formatters", "formatter")):
        for entry_id, value in _require_mapping(root[section], f"{context} {section}").items():
            if not _USER_ID_RE.fullmatch(entry_id):
                raise ValueError(
                    f"{context} {section}: id {entry_id!r} must look like "
                    f"'{USER_ID_PREFIX}name' (lowercase letters, digits, underscores)"
                )
            if entry_id in membership:
                raise ValueError(f"{context}: id {entry_id!r} is declared twice")
            entry_context = f"{context} {section} {entry_id!r}"
            entry = _require_mapping(value, entry_context)
            _require_exact_keys(entry, set(_ENTRY_KEYS), entry_context)
            category = entry["category"]
            if not isinstance(category, str):
                raise TypeError(f"{entry_context} category must be a string")
            membership[entry_id] = category
            entries.append(
                UserCommand(
                    entry_id,
                    cast(DeclarationKind, kind),
                    _json_mapping(entry["definition"], f"{entry_context} definition"),
                )
            )
    overrides = {
        entry_id: _json_mapping(value, f"{context} override {entry_id!r}")
        for entry_id, value in _require_mapping(root["overrides"], f"{context} overrides").items()
    }
    disabled = root["disabled"]
    if not isinstance(disabled, list) or not all(isinstance(value, str) for value in disabled):
        raise TypeError(f"{context} disabled must be a list of strings")
    if len(disabled) != len(set(disabled)):
        raise ValueError(f"{context} disabled contains a duplicate id")
    for entry_id, category in _require_mapping(
        root["builtin_categories"], f"{context} builtin_categories"
    ).items():
        if not isinstance(category, str):
            raise TypeError(f"{context} builtin_categories {entry_id!r} must be a string")
        if entry_id in membership:
            raise ValueError(
                f"{context}: {entry_id!r} is a user entry; its category is on the entry"
            )
        membership[entry_id] = category
    layout = CategoryLayout(categories, membership)
    validate_membership(layout, membership, builtin_categories, context="command")
    return CommandUserDocument(
        layout=layout,
        entries=tuple(entries),
        overrides=overrides,
        disabled=frozenset(disabled),
    )


def command_user_to_data(document: CommandUserDocument) -> dict[str, object]:
    def section(kind: DeclarationKind) -> dict[str, object]:
        return {
            entry.id: {
                "category": document.layout.category_of(entry.id),
                "definition": dict(entry.definition),
            }
            for entry in sorted(document.entries, key=lambda value: value.id)
            if entry.kind == kind
        }

    return {
        "schema_version": 1,
        "categories": user_categories_to_data(document.layout),
        "commands": section("command"),
        "formatters": section("formatter"),
        "overrides": {key: dict(value) for key, value in sorted(document.overrides.items())},
        "disabled": sorted(document.disabled),
        "builtin_categories": dict(sorted(document.builtin_categories().items())),
    }


def resolve_declarations(
    base: PackTree,
    user: CommandUserDocument,
    user_path: Path,
) -> tuple[tuple[CommandDeclaration, ...], tuple[PackDiagnostic, ...]]:
    """Lay the user document over the built-in declarations, in compile order.

    Built-ins keep their pack order with an override in its place; user entries
    come last, so a collision with a built-in is reported on the user's entry.
    """

    diagnostics: list[PackDiagnostic] = []
    declarations: list[CommandDeclaration] = []
    moved = user.builtin_categories()
    for declaration in base.declarations:
        if declaration.id in user.disabled:
            continue
        category = moved.get(declaration.id, declaration.category)
        override = user.overrides.get(declaration.id)
        if override is None:
            declarations.append(replace(declaration, category=category))
            continue
        # An override is self-contained: the pack's defaults are written into it.
        schema, problems = definition_from_data(
            declaration.kind, override, source=user_path, declared_id=declaration.id
        )
        diagnostics.extend(problems)
        if schema is not None:
            declarations.append(
                CommandDeclaration(declaration.id, declaration.kind, schema, user_path, category)
            )
    for entry in user.entries:
        schema, problems = definition_from_data(
            entry.kind, entry.definition, source=user_path, declared_id=entry.id
        )
        diagnostics.extend(problems)
        if schema is not None:
            declarations.append(
                CommandDeclaration(
                    entry.id, entry.kind, schema, user_path, user.layout.category_of(entry.id)
                )
            )
    builtin_ids = {value.id for value in base.declarations}
    diagnostics.extend(
        PackDiagnostic(
            user_path,
            entry_id,
            "warning",
            f"{entry_id!r} changes a built-in command this version does not have",
            code="stale",
        )
        for entry_id in user.stale_ids(builtin_ids)
    )
    return tuple(declarations), tuple(diagnostics)


@dataclass(frozen=True)
class CommandCatalog:
    """The effective commands one configuration selects, and how they were made."""

    # As configured (never resolved), so identities compare across install trees.
    packs_dir: str
    data_dir: str
    root: Path
    user_path: Path
    base: PackTree
    # None while the document cannot be used; it then blocks the whole catalog.
    user: CommandUserDocument | None
    declarations: tuple[CommandDeclaration, ...]
    compiled: CompiledDeclarations
    diagnostics: tuple[PackDiagnostic, ...]
    digest: str
    directive_catalog_identity: DirectiveCatalogIdentity

    @property
    def has_errors(self) -> bool:
        return any(value.severity == "error" for value in self.diagnostics)

    @property
    def specs(self) -> tuple[CommandSpec, ...]:
        # The runtime contract is all or nothing: one error and no spec loads.
        return () if self.has_errors else self.compiled.specs

    def load_result(self) -> PackLoadResult:
        return PackLoadResult(
            specs=self.specs,
            diagnostics=self.diagnostics,
            directive_catalog_identity=self.directive_catalog_identity,
        )

    def loaded_for(
        self, packs_dir: str, data_dir: str, directive_catalog: DirectiveCatalog
    ) -> bool:
        return (
            self.packs_dir == packs_dir
            and self.data_dir == data_dir
            and self.directive_catalog_identity == directive_catalog.identity
        )


@dataclass(frozen=True)
class BaseSources:
    """The built-in packs as read: their bytes, for identity, and their parse."""

    root: Path
    sources: Mapping[Path, bytes | OSError]
    tree: PackTree


def read_base_bytes(packs_dir: str) -> tuple[Path, Mapping[Path, bytes | OSError]]:
    """The built-in packs' bytes only: cheap enough to identify them on every load."""

    root = resolve_packs_dir(packs_dir)
    sources: dict[Path, bytes | OSError] = {}
    if root.is_dir():
        for path in pack_file_paths(root):
            try:
                sources[path] = path.read_bytes()
            except OSError as exc:
                sources[path] = exc
    return root, MappingProxyType(sources)


def parse_base(root: Path, sources: Mapping[Path, bytes | OSError]) -> BaseSources:
    tree = read_pack_sources(root, sources) if root.is_dir() else _missing_tree(root)
    return BaseSources(root, sources, tree)


def read_base_sources(packs_dir: str) -> BaseSources:
    return parse_base(*read_base_bytes(packs_dir))


def read_user_bytes(user_path: Path) -> bytes | OSError | None:
    """The document's bytes; None when there is none, which is an empty layer."""

    try:
        return user_path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        return exc


def parse_user_document(
    content: bytes | OSError | None, base: PackTree
) -> CommandUserDocument:
    """Parse the stored bytes; raises OSError, TypeError or ValueError when unusable."""

    if content is None:
        return EMPTY_USER_DOCUMENT
    if isinstance(content, OSError):
        raise content
    return command_user_from_data(_parse_json(content), builtin_categories=base.categories)


def document_bytes(user: CommandUserDocument) -> bytes:
    """What a candidate document would hash as, without writing it."""

    return json.dumps(command_user_to_data(user), sort_keys=True, ensure_ascii=False).encode(
        "utf-8"
    )


def load_effective_commands(
    packs_dir: str,
    data_dir: str,
    *,
    directive_catalog: DirectiveCatalog,
) -> CommandCatalog:
    """Read, resolve and compile once; never raises for what the files contain.

    The digest hashes exactly the bytes compiled, so the identity a session
    reports always describes the commands it runs. Results are memoized by
    those bytes: loading the same configuration again only rereads and hashes.
    """

    root, sources = read_base_bytes(packs_dir)
    user_path = command_user_path(data_dir)
    user_bytes = read_user_bytes(user_path)
    digest = behavioral_digest(root, sources, user_bytes)
    # Without a document nothing compiled mentions its path, so every folder
    # without one (each test has its own) shares the compiled built-ins.
    key = (
        str(root),
        "" if user_bytes is None else str(user_path),
        digest,
        directive_catalog.identity,
    )
    with _CACHE_LOCK:
        cached = _CACHE.get(key)
    if cached is not None:
        if (cached.packs_dir, cached.data_dir, cached.user_path) == (
            packs_dir, data_dir, user_path
        ):
            return cached
        return replace(cached, packs_dir=packs_dir, data_dir=data_dir, user_path=user_path)
    base = parse_base(root, sources)
    user: CommandUserDocument | None
    problem: PackDiagnostic | None = None
    try:
        user = parse_user_document(user_bytes, base.tree)
    except (OSError, TypeError, ValueError) as exc:
        user, problem = None, user_document_problem(user_path, exc)
    catalog = compose_catalog(
        packs_dir,
        data_dir,
        base,
        user_path,
        user,
        digest,
        directive_catalog,
        user_problem=problem,
    )
    with _CACHE_LOCK:
        if len(_CACHE) >= _CACHE_SIZE:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = catalog
    return catalog


def user_document_problem(user_path: Path, exc: Exception) -> PackDiagnostic:
    return PackDiagnostic(
        user_path,
        None,
        "error",
        f"{user_path}: {type(exc).__name__}: {exc}",
        code="user_document",
    )


def compose_catalog(
    packs_dir: str,
    data_dir: str,
    base: BaseSources,
    user_path: Path,
    user: CommandUserDocument | None,
    digest: str,
    directive_catalog: DirectiveCatalog,
    *,
    user_problem: PackDiagnostic | None = None,
) -> CommandCatalog:
    """Resolve and compile one base and one user document (None: it failed to load)."""

    diagnostics: list[PackDiagnostic] = list(base.tree.diagnostics)
    if user_problem is not None:
        diagnostics.append(user_problem)
    declarations: tuple[CommandDeclaration, ...] = ()
    if user is not None:
        declarations, resolved = resolve_declarations(base.tree, user, user_path)
        diagnostics.extend(resolved)
    compiled = compile_declarations(declarations, directive_catalog)
    diagnostics.extend(compiled.diagnostics)
    return CommandCatalog(
        packs_dir=packs_dir,
        data_dir=data_dir,
        root=base.root,
        user_path=user_path,
        base=base.tree,
        user=user,
        declarations=declarations,
        compiled=compiled,
        diagnostics=tuple(diagnostics),
        digest=digest,
        directive_catalog_identity=directive_catalog.identity,
    )


def behaves_like_builtin(
    builtin: CommandDeclaration,
    definition: Mapping[str, object],
    directive_catalog: DirectiveCatalog,
    *,
    source: Path,
) -> bool:
    """True when a definition compiles to exactly what the built-in compiles to.

    Packs inject their `slot_defaults` into every command, used or not, while an
    override carries only the slots it uses, so the built-in's unused inherited
    slots are ignored. No other unused slot is: one can change how an utterance
    is routed.
    """

    schema, problems = definition_from_data(
        builtin.kind, definition, source=source, declared_id=builtin.id
    )
    if schema is None or problems:
        return False
    candidate = compile_declarations(
        (CommandDeclaration(builtin.id, builtin.kind, schema, source, builtin.category),),
        directive_catalog,
    )
    original = compile_declarations((builtin,), directive_catalog)
    if candidate.has_errors or original.has_errors:
        return False
    own = set(getattr(builtin.definition, "slots", None) or {})
    inherited = set(builtin.slot_defaults) - own
    kept = {name for spec in candidate.specs for name in spec.slots}
    trimmed = tuple(
        replace(
            spec,
            slots={
                name: slot
                for name, slot in spec.slots.items()
                if name not in inherited or name in kept
            },
        )
        for spec in original.specs
    )
    return trimmed == candidate.specs


def behavioral_digest(
    root: Path,
    sources: Mapping[Path, bytes | OSError],
    user_bytes: bytes | OSError | None,
) -> str:
    """Identity of what the commands do, not of how they are organized.

    Built-in packs count by their bytes. The user document counts by its
    definitions, overrides and disabled ids only, so moving an entry to another
    category or renaming a category never asks for an apply.
    """

    digest = hashlib.sha256()
    if not root.is_dir():
        digest.update(b"unavailable-command-packs\0")
        digest.update(root.as_posix().encode("utf-8"))
    for path, content in sources.items():
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(
            content if isinstance(content, bytes) else f"unreadable:{content}".encode()
        )
        digest.update(b"\0")
    digest.update(b"user\0")
    if user_bytes is None:
        digest.update(_NO_DOCUMENT)
    elif isinstance(user_bytes, OSError):
        digest.update(f"unreadable:{user_bytes}".encode())
    else:
        digest.update(_user_behavior(user_bytes))
    return digest.hexdigest()


def _user_behavior(content: bytes) -> bytes:
    try:
        root = _require_mapping(_parse_json(content), _DOCUMENT_NOUN)
        behavior: dict[str, object] = {
            section: {
                entry_id: _require_mapping(value, section)["definition"]
                for entry_id, value in _require_mapping(root[section], section).items()
            }
            for section in ("commands", "formatters")
        }
        behavior["overrides"] = dict(_require_mapping(root["overrides"], "overrides"))
        behavior["disabled"] = sorted(cast(list[str], root["disabled"]))
        if not any(behavior.values()):
            # Only categories and moves: the same commands as no document at all.
            return _NO_DOCUMENT
        return json.dumps(behavior, sort_keys=True, ensure_ascii=False).encode("utf-8")
    except (KeyError, TypeError, ValueError):
        # Not a document whose behavior can be read: its bytes are its identity.
        return b"raw\0" + content


_NO_DOCUMENT = b"missing"


def _parse_json(content: bytes) -> object:
    # utf-8-sig: a hand edit saved by a Windows editor may carry a BOM.
    text = content.decode("utf-8-sig")
    try:
        return json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise StoreDamagedError(f"invalid JSON: {exc}") from exc


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _missing_tree(root: Path) -> PackTree:
    message = (
        f"Packs directory not found: {root}"
        if not root.exists()
        else f"Packs path is not a directory: {root}"
    )
    return PackTree(root, (), (PackDiagnostic(root, None, "error", message, code="io"),))


def _json_mapping(value: object, context: str) -> Mapping[str, object]:
    mapping = _require_mapping(value, context)
    # A copy, so nothing outside can change a definition after it was checked.
    return MappingProxyType(json.loads(json.dumps(mapping)))


def _require_mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{context} must be a JSON object")
    if not all(isinstance(key, str) for key in value):
        raise TypeError(f"{context} keys must be strings")
    return cast(Mapping[str, object], value)


def _require_exact_keys(value: Mapping[str, object], required: set[str], context: str) -> None:
    missing = sorted(required - set(value))
    unknown = sorted(set(value) - required)
    if missing:
        raise StoreFormatError(f"{context} is missing key(s): {', '.join(missing)}")
    if unknown:
        raise StoreFormatError(f"{context} has unknown key(s): {', '.join(unknown)}")


_CACHE_SIZE = 16
_CACHE: dict[tuple[object, ...], CommandCatalog] = {}
_CACHE_LOCK = threading.Lock()


__all__ = [
    "COMMANDS_FILE_NAME",
    "COMMANDS_FOLDER_NAME",
    "EMPTY_USER_DOCUMENT",
    "USER_ID_PREFIX",
    "BaseSources",
    "CommandCatalog",
    "CommandUserDocument",
    "UserCommand",
    "behaves_like_builtin",
    "behavioral_digest",
    "command_data_dir",
    "command_user_from_data",
    "command_user_path",
    "command_user_to_data",
    "compose_catalog",
    "document_bytes",
    "load_effective_commands",
    "parse_base",
    "parse_user_document",
    "read_base_bytes",
    "read_base_sources",
    "read_user_bytes",
    "resolve_declarations",
    "user_document_problem",
]
