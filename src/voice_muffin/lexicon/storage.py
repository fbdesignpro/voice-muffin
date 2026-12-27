# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Strict JSON persistence for the per-user lexicon stores.

The shipped catalogs are authored YAML; the user stores are program-written on
every GUI edit and every correction, so they are JSON with an atomic temp-file
replace, matching the repository's other user-writable files.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from voice_muffin.core.categories import (
    EMPTY_LAYOUT,
    CategoryLayout,
    user_categories_from_data,
    user_categories_to_data,
    validate_membership,
)
from voice_muffin.core.config import (
    LEXICON_MAX_CONTEXT_WORDS_LIMIT,
    LEXICON_MAX_LEARNED_ENTRIES_LIMIT,
)
from voice_muffin.core.json_store import (
    BACKUP_SUFFIX,
    StoreFormatError,
    read_json_document,
    write_backup,
    write_json_document,
)
from voice_muffin.core.user_data import user_data_dir
from voice_muffin.lexicon.learning import (
    CONTEXT_BUCKET_NAMES,
    CORRECTION_COUNTER_NAMES,
    CorrectionCounts,
    CountingBasis,
    LearnedCorrection,
)
from voice_muffin.lexicon.model import (
    LEXICON_SCHEMA_VERSION,
    USER_REPLACEMENT_MAX_ENTRIES,
    VOCABULARY_MAX_ENTRIES,
    LearnedCorrectionKind,
    LexiconSchemaVersion,
    Pronunciation,
    PronunciationSource,
    UserReplacementEntry,
    VocabularyEntry,
    builtin_member,
    builtin_member_id,
    is_builtin_member,
    is_supported_lexicon_locale,
    validate_user_replacement_entries,
    validate_vocabulary_entries,
)
from voice_muffin.lexicon.scoring import ContextCountTable
from voice_muffin.transcription.replacements import (
    NO_BUILTIN_CHANGES,
    BuiltinReplacementChanges,
    ReplacementCapitalization,
    ReplacementJoin,
)

LEXICON_FOLDER_NAME = "lexicon"
VOCABULARY_FILE_NAME = "vocabulary.json"
USER_REPLACEMENTS_FILE_NAME = "replacements.json"
CORRECTIONS_FILE_NAME = "corrections.json"
CORRECTIONS_DEBUG_FILE_NAME = "corrections-debug.jsonl"
CORRECTIONS_DEBUG_ROLLOVER_FILE_NAME = "corrections-debug.1.jsonl"
# The debug log rolls over to exactly one predecessor at this size.
CORRECTIONS_DEBUG_MAX_BYTES = 1_000_000

_VOCABULARY_REQUIRED = frozenset({"written", "category"})
_VOCABULARY_OPTIONAL = frozenset(
    {
        "capitalization",
        "join_left",
        "join_right",
        "boost",
        "auto_replace",
        "pronunciations",
    }
)
_PRONUNCIATION_REQUIRED = frozenset({"source"})
_PRONUNCIATION_OPTIONAL = frozenset({"spelling", "phones", "identity"})
_REPLACEMENT_REQUIRED = frozenset({"forms", "written"})
_REPLACEMENT_OPTIONAL = frozenset({"capitalization", "join_left", "join_right"})
# Program-written, so every field is always present.
_CORRECTION_KEYS = frozenset(
    {
        "heard",
        "heard_phones",
        "phones_identity",
        "replacement",
        "kind",
        "vocabulary_id",
        "counts",
        "first_seen",
        "last_selected",
        "context",
        "override",
    }
)
_BASIS_KEYS = frozenset({"rules", "near_window_tokens", "far_window_tokens", "stopwords"})
_OVERRIDE_KEYS = frozenset({"boost", "disabled"})


def lexicon_data_dir(configured: str | Path = "") -> Path:
    """Resolve the lexicon folder, honoring the `[lexicon] data_dir` override."""

    if not isinstance(configured, str | Path):
        raise TypeError("lexicon data_dir must be a path or a string")
    trimmed = str(configured).strip()
    if trimmed:
        user_data_dir()  # Configured stores also participate in the process data lock.
        return Path(trimmed)
    return user_data_dir() / LEXICON_FOLDER_NAME


# ---------------------------------------------------------------------------
# Vocabulary


def vocabulary_from_data(
    raw: object,
) -> tuple[str, tuple[VocabularyEntry, ...], CategoryLayout]:
    """Parse `vocabulary.json` strictly into its locale, entries, and categories."""

    root = _require_mapping(raw, "vocabulary store")
    _require_keys(
        root,
        required={"schema_version", "locale", "categories", "entries"},
        optional=frozenset(),
        context="vocabulary store",
        error=StoreFormatError,
    )
    locale = _require_locale(root, "vocabulary store")
    _require_schema_version(root, "vocabulary store")
    declarations = _require_mapping(root["entries"], "vocabulary entries")
    if len(declarations) > VOCABULARY_MAX_ENTRIES:
        raise ValueError("vocabulary exceeds the entry bound")
    categories = user_categories_from_data(root["categories"], context="vocabulary store")
    membership: dict[str, str] = {}
    entries: list[VocabularyEntry] = []
    for entry_id, raw_entry in declarations.items():
        context = f"vocabulary entry {entry_id!r}"
        entry = _require_mapping(raw_entry, context)
        _require_keys(
            entry,
            required=set(_VOCABULARY_REQUIRED),
            optional=_VOCABULARY_OPTIONAL,
            context=context,
        )
        membership[entry_id] = _require_str(entry, "category", context)
        entries.append(
            VocabularyEntry(
                id=entry_id,
                written=_require_str(entry, "written", context),
                capitalization=cast(
                    ReplacementCapitalization,
                    _optional_str(entry, "capitalization", "normal", context),
                ),
                join_left=cast(
                    ReplacementJoin,
                    _optional_str(entry, "join_left", "policy", context),
                ),
                join_right=cast(
                    ReplacementJoin,
                    _optional_str(entry, "join_right", "policy", context),
                ),
                boost=_optional_number(entry, "boost", 0.0, context),
                auto_replace=_optional_bool(entry, "auto_replace", True, context),
                pronunciations=_pronunciations_from_data(
                    entry.get("pronunciations", []), context
                ),
            )
        )
    result = tuple(entries)
    validate_vocabulary_entries(result)
    layout = CategoryLayout(categories, membership)
    validate_membership(layout, membership, context="vocabulary entry")
    return locale, result, layout


def _pronunciations_from_data(
    raw: object,
    context: str,
) -> tuple[Pronunciation, ...]:
    if not isinstance(raw, list):
        raise TypeError(f"{context} pronunciations must be a list")
    result: list[Pronunciation] = []
    for index, value in enumerate(raw):
        item_context = f"{context} pronunciation {index}"
        item = _require_mapping(value, item_context)
        _require_keys(
            item,
            required=set(_PRONUNCIATION_REQUIRED),
            optional=_PRONUNCIATION_OPTIONAL,
            context=item_context,
        )
        phones = item.get("phones", [])
        if not isinstance(phones, list) or not all(
            isinstance(phone, str) for phone in phones
        ):
            raise TypeError(f"{item_context} phones must be a string list")
        result.append(
            Pronunciation(
                source=cast(
                    PronunciationSource, _require_str(item, "source", item_context)
                ),
                spelling=_optional_str(item, "spelling", "", item_context),
                phones=tuple(cast(list[str], phones)),
                identity=_optional_str(item, "identity", "", item_context),
            )
        )
    return tuple(result)


def vocabulary_to_data(
    *,
    locale: str,
    entries: Sequence[VocabularyEntry],
    layout: CategoryLayout = EMPTY_LAYOUT,
    schema_version: LexiconSchemaVersion = LEXICON_SCHEMA_VERSION,
) -> dict[str, object]:
    """Serialize the vocabulary back to the exact shape the loader accepts."""

    return {
        "schema_version": schema_version,
        "locale": locale,
        "categories": user_categories_to_data(layout),
        "entries": {
            entry.id: {
                "category": layout.category_of(entry.id),
                "written": entry.written,
                "capitalization": entry.capitalization,
                "join_left": entry.join_left,
                "join_right": entry.join_right,
                "boost": entry.boost,
                "auto_replace": entry.auto_replace,
                "pronunciations": [
                    {
                        "source": value.source,
                        "spelling": value.spelling,
                        "phones": list(value.phones),
                        "identity": value.identity,
                    }
                    for value in entry.pronunciations
                ],
            }
            for entry in sorted(entries, key=lambda value: value.id)
        },
    }


# ---------------------------------------------------------------------------
# User replacements


@dataclass(frozen=True)
class UserReplacementDocument:
    """Everything `replacements.json` declares."""

    locale: str
    entries: tuple[UserReplacementEntry, ...] = ()
    # Membership covers user entries and moved built-in ones (`builtin_member`).
    layout: CategoryLayout = EMPTY_LAYOUT
    builtin_changes: BuiltinReplacementChanges = NO_BUILTIN_CHANGES
    # Changes to entries the selected catalog does not have: skipped, reported,
    # and written back, so an update that drops one entry costs nothing else.
    stale_changes: BuiltinReplacementChanges = NO_BUILTIN_CHANGES


def user_replacements_from_data(
    raw: object,
    shipped_layout: CategoryLayout = EMPTY_LAYOUT,
) -> UserReplacementDocument:
    """Parse `replacements.json`: the shipped catalog's entry shape, in JSON.

    An entry may sit in a category of the selected shipped catalog without
    redeclaring it, and changes to built-in entries name their ids, so that
    catalog's layout is needed to resolve both.
    """

    shipped = shipped_layout.categories
    root = _require_mapping(raw, "user replacement store")
    _require_keys(
        root,
        required={
            "schema_version", "locale", "categories", "replacements",
            "overrides", "disabled", "builtin_categories",
        },
        optional=frozenset(),
        context="user replacement store",
        error=StoreFormatError,
    )
    locale = _require_locale(root, "user replacement store")
    _require_schema_version(root, "user replacement store")
    declarations = _require_mapping(root["replacements"], "user replacements")
    if len(declarations) > USER_REPLACEMENT_MAX_ENTRIES:
        raise ValueError("user replacements exceed the entry bound")
    categories = user_categories_from_data(
        root["categories"], shipped=shipped, context="user replacement store"
    )
    membership: dict[str, str] = {}
    entries: list[UserReplacementEntry] = []
    for entry_id, raw_entry in declarations.items():
        context = f"user replacement {entry_id!r}"
        fields = dict(_require_mapping(raw_entry, context))
        if "category" not in fields:
            raise ValueError(f"{context} is missing key(s): category")
        membership[entry_id] = _require_str(fields, "category", context)
        del fields["category"]
        entries.append(_replacement_from_data(entry_id, fields, context))
    result = tuple(entries)
    validate_user_replacement_entries(result)
    overrides = _require_mapping(root["overrides"], "built-in replacement overrides")
    disabled = root["disabled"]
    if not isinstance(disabled, list) or not all(isinstance(value, str) for value in disabled):
        raise TypeError("disabled built-in replacements must be a string list")
    if len(disabled) != len(set(disabled)):
        raise ValueError("disabled built-in replacements contain a duplicate id")
    moved = _require_mapping(root["builtin_categories"], "built-in replacement categories")
    for entry_id in moved:
        place = _require_str(moved, entry_id, "built-in replacement categories")
        # Where a missing entry was listed means nothing, so it is let go.
        if entry_id in shipped_layout.membership:
            membership[builtin_member(entry_id)] = place
    layout = CategoryLayout(categories, membership)
    validate_membership(layout, membership, shipped, context="replacement")
    changes = BuiltinReplacementChanges(
        tuple(
            _replacement_from_data(entry_id, value, f"replacement override {entry_id!r}")
            for entry_id, value in sorted(overrides.items())
        ),
        frozenset(disabled),
    )
    current, stale = changes.split(shipped_layout.membership)
    return UserReplacementDocument(locale, result, layout, current, stale)


def _replacement_from_data(entry_id: str, raw: object, context: str) -> UserReplacementEntry:
    entry = _require_mapping(raw, context)
    _require_keys(
        entry,
        required=set(_REPLACEMENT_REQUIRED),
        optional=_REPLACEMENT_OPTIONAL,
        context=context,
    )
    forms = entry["forms"]
    if (
        not isinstance(forms, list)
        or not forms
        or not all(isinstance(value, str) for value in forms)
    ):
        raise TypeError(f"{context} forms must be a nonempty string list")
    return UserReplacementEntry(
        id=entry_id,
        forms=tuple(cast(list[str], forms)),
        written=_require_str(entry, "written", context),
        capitalization=cast(
            ReplacementCapitalization,
            _optional_str(entry, "capitalization", "normal", context),
        ),
        join_left=cast(
            ReplacementJoin,
            _optional_str(entry, "join_left", "policy", context),
        ),
        join_right=cast(
            ReplacementJoin,
            _optional_str(entry, "join_right", "policy", context),
        ),
    )


def _replacement_to_data(entry: UserReplacementEntry) -> dict[str, object]:
    return {
        "forms": list(entry.forms),
        "written": entry.written,
        "capitalization": entry.capitalization,
        "join_left": entry.join_left,
        "join_right": entry.join_right,
    }


def user_replacements_to_data(
    *,
    locale: str,
    entries: Sequence[UserReplacementEntry],
    layout: CategoryLayout = EMPTY_LAYOUT,
    builtin_changes: BuiltinReplacementChanges = NO_BUILTIN_CHANGES,
    stale_changes: BuiltinReplacementChanges = NO_BUILTIN_CHANGES,
    schema_version: LexiconSchemaVersion = LEXICON_SCHEMA_VERSION,
) -> dict[str, object]:
    return {
        "schema_version": schema_version,
        "locale": locale,
        "categories": user_categories_to_data(layout),
        "replacements": {
            entry.id: {
                "category": layout.category_of(entry.id),
                **_replacement_to_data(entry),
            }
            for entry in sorted(entries, key=lambda value: value.id)
        },
        "overrides": {
            entry.id: _replacement_to_data(entry)
            for entry in (*builtin_changes.overrides, *stale_changes.overrides)
        },
        "disabled": sorted(builtin_changes.disabled | stale_changes.disabled),
        # Beside the overrides, not inside them: moving a built-in entry must
        # not look like a change to what it matches.
        "builtin_categories": {
            builtin_member_id(member): category
            for member, category in sorted(layout.membership.items())
            if is_builtin_member(member)
        },
    }


# ---------------------------------------------------------------------------
# Learned corrections (M132)


def corrections_from_data(
    raw: object,
) -> tuple[str, CountingBasis, tuple[LearnedCorrection, ...]]:
    """Parse `corrections.json` strictly into its locale, basis, and entries.

    Anything past the reviewed entry ceiling is a malformed document. A valid
    store above the *configured* `max_entries` is not an error here: the store
    reports it as over capacity and never erases user controls to fit.
    """

    root = _require_mapping(raw, "corrections store")
    _require_keys(
        root,
        required={"schema_version", "locale", "counting_basis", "entries"},
        optional=frozenset(),
        context="corrections store",
        error=StoreFormatError,
    )
    locale = _require_locale(root, "corrections store")
    _require_schema_version(root, "corrections store")
    basis_data = _require_mapping(root["counting_basis"], "corrections counting basis")
    _require_keys(
        basis_data,
        required=set(_BASIS_KEYS),
        optional=frozenset(),
        context="corrections counting basis",
    )
    for name in ("rules", "near_window_tokens", "far_window_tokens"):
        if type(basis_data[name]) is not int:
            raise TypeError(f"corrections counting basis {name} must be an integer")
    basis = CountingBasis(
        rules=cast(int, basis_data["rules"]),
        near_window_tokens=cast(int, basis_data["near_window_tokens"]),
        far_window_tokens=cast(int, basis_data["far_window_tokens"]),
        stopwords=_require_str(basis_data, "stopwords", "corrections counting basis"),
    )
    declarations = _require_mapping(root["entries"], "corrections entries")
    if len(declarations) > LEXICON_MAX_LEARNED_ENTRIES_LIMIT:
        raise ValueError("corrections exceed the reviewed entry ceiling")
    entries: list[LearnedCorrection] = []
    for key, raw_entry in declarations.items():
        entries.append(_correction_from_data(key, raw_entry))
    return locale, basis, tuple(entries)


def _correction_from_data(key: str, raw: object) -> LearnedCorrection:
    context = f"learned correction {key!r}"
    entry = _require_mapping(raw, context)
    _require_keys(
        entry,
        required=set(_CORRECTION_KEYS),
        optional=frozenset(),
        context=context,
    )
    phones = entry["heard_phones"]
    if not isinstance(phones, list) or not all(isinstance(value, str) for value in phones):
        raise TypeError(f"{context} heard_phones must be a string list")
    identity = entry["phones_identity"]
    if identity is not None and not isinstance(identity, str):
        raise TypeError(f"{context} phones_identity must be a string or null")
    vocabulary_id = entry["vocabulary_id"]
    if vocabulary_id is not None and not isinstance(vocabulary_id, str):
        raise TypeError(f"{context} vocabulary_id must be a string or null")
    last_selected = entry["last_selected"]
    if last_selected is not None and not isinstance(last_selected, str):
        raise TypeError(f"{context} last_selected must be a string or null")
    counts_data = _require_mapping(entry["counts"], f"{context} counts")
    _require_keys(
        counts_data,
        required=set(CORRECTION_COUNTER_NAMES),
        optional=frozenset(),
        context=f"{context} counts",
    )
    for name in CORRECTION_COUNTER_NAMES:
        # A boolean is an int to Python and would otherwise count as 0 or 1.
        if type(counts_data[name]) is not int:
            raise TypeError(f"{context} count {name} must be an integer")
    tables_data = _require_mapping(entry["context"], f"{context} context")
    _require_keys(
        tables_data,
        required=set(CONTEXT_BUCKET_NAMES),
        optional=frozenset(),
        context=f"{context} context",
    )
    tables: dict[str, ContextCountTable] = {}
    for bucket in CONTEXT_BUCKET_NAMES:
        words = _require_mapping(tables_data[bucket], f"{context} context {bucket}")
        if len(words) > LEXICON_MAX_CONTEXT_WORDS_LIMIT:
            raise ValueError(f"{context} context {bucket} exceeds the reviewed word ceiling")
        if not all(isinstance(pair, list) for pair in words.values()):
            raise TypeError(f"{context} context {bucket} counts must be [selected, rejected]")
        try:
            # Validated here, once: the entry and its projection share the table.
            tables[bucket] = ContextCountTable(words)
        except ValueError as exc:
            raise ValueError(f"{context} context {bucket}: {exc}") from exc
    override = _require_mapping(entry["override"], f"{context} override")
    _require_keys(
        override,
        required=set(_OVERRIDE_KEYS),
        optional=frozenset(),
        context=f"{context} override",
    )
    boost = override["boost"]
    if isinstance(boost, bool) or not isinstance(boost, int | float):
        raise TypeError(f"{context} override boost must be a number")
    disabled = override["disabled"]
    if type(disabled) is not bool:
        raise TypeError(f"{context} override disabled must be a boolean")
    return LearnedCorrection(
        key=key,
        heard=_require_str(entry, "heard", context),
        replacement=_require_str(entry, "replacement", context),
        kind=cast(LearnedCorrectionKind, _require_str(entry, "kind", context)),
        first_seen=_require_str(entry, "first_seen", context),
        vocabulary_id=vocabulary_id,
        heard_phones=tuple(cast(list[str], phones)),
        phones_identity=identity,
        counts=CorrectionCounts(**{name: cast(int, counts_data[name]) for name in CORRECTION_COUNTER_NAMES}),
        last_selected=last_selected,
        near=tables["near"],
        sentence=tables["sentence"],
        far=tables["far"],
        override_boost=float(boost),
        override_disabled=disabled,
    )


def corrections_to_data(
    *,
    locale: str,
    basis: CountingBasis,
    entries: Sequence[LearnedCorrection],
    schema_version: LexiconSchemaVersion = LEXICON_SCHEMA_VERSION,
) -> dict[str, object]:
    """Serialize learned corrections back to the exact shape the loader accepts."""

    return {
        "schema_version": schema_version,
        "locale": locale,
        "counting_basis": basis.to_data(),
        "entries": {
            entry.key: {
                "heard": entry.heard,
                "heard_phones": list(entry.heard_phones),
                "phones_identity": entry.phones_identity,
                "replacement": entry.replacement,
                "kind": entry.kind,
                "vocabulary_id": entry.vocabulary_id,
                "counts": entry.counts.to_data(),
                "first_seen": entry.first_seen,
                "last_selected": entry.last_selected,
                "context": {
                    bucket: {word: list(pair) for word, pair in entry.table(bucket).items()}
                    for bucket in CONTEXT_BUCKET_NAMES
                },
                "override": {
                    "boost": entry.override_boost,
                    "disabled": entry.override_disabled,
                },
            }
            for entry in sorted(entries, key=lambda value: value.key)
        },
    }


# ---------------------------------------------------------------------------
# Shared strict-parsing helpers


def _require_mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{context} must be a JSON object")
    if not all(isinstance(key, str) for key in value):
        raise TypeError(f"{context} keys must be strings")
    return cast(Mapping[str, object], value)


def _require_keys(
    value: Mapping[str, object],
    *,
    required: set[str],
    optional: frozenset[str] | set[str],
    context: str,
    error: type[ValueError] = ValueError,
) -> None:
    actual = set(value)
    missing = sorted(required - actual)
    unknown = sorted(actual - required - set(optional))
    if missing:
        raise error(f"{context} is missing key(s): {', '.join(missing)}")
    if unknown:
        raise error(f"{context} has unknown key(s): {', '.join(unknown)}")


def _require_schema_version(root: Mapping[str, object], context: str) -> None:
    version = root["schema_version"]
    if type(version) is not int or version != LEXICON_SCHEMA_VERSION:
        raise StoreFormatError(
            f"{context} schema version must be {LEXICON_SCHEMA_VERSION}"
        )


def _require_locale(root: Mapping[str, object], context: str) -> str:
    locale = root["locale"]
    if not is_supported_lexicon_locale(locale):
        raise ValueError(f"{context} locale is invalid")
    return cast(str, locale)


def _require_str(value: Mapping[str, object], key: str, context: str) -> str:
    result = value[key]
    if not isinstance(result, str):
        raise TypeError(f"{context} {key} must be a string")
    return result


def _optional_str(
    value: Mapping[str, object],
    key: str,
    default: str,
    context: str,
) -> str:
    if key not in value:
        return default
    return _require_str(value, key, context)


def _optional_bool(
    value: Mapping[str, object],
    key: str,
    default: bool,
    context: str,
) -> bool:
    if key not in value:
        return default
    result = value[key]
    if type(result) is not bool:
        raise TypeError(f"{context} {key} must be a boolean")
    return result


def _optional_number(
    value: Mapping[str, object],
    key: str,
    default: float,
    context: str,
) -> float:
    if key not in value:
        return default
    result = value[key]
    if isinstance(result, bool) or not isinstance(result, int | float):
        raise TypeError(f"{context} {key} must be a number")
    return float(result)


__all__ = [
    "BACKUP_SUFFIX",
    "CORRECTIONS_DEBUG_FILE_NAME",
    "CORRECTIONS_DEBUG_MAX_BYTES",
    "CORRECTIONS_DEBUG_ROLLOVER_FILE_NAME",
    "CORRECTIONS_FILE_NAME",
    "LEXICON_FOLDER_NAME",
    "USER_REPLACEMENTS_FILE_NAME",
    "VOCABULARY_FILE_NAME",
    "UserReplacementDocument",
    "corrections_from_data",
    "corrections_to_data",
    "lexicon_data_dir",
    "read_json_document",
    "user_replacements_from_data",
    "user_replacements_to_data",
    "vocabulary_from_data",
    "vocabulary_to_data",
    "write_backup",
    "write_json_document",
]
