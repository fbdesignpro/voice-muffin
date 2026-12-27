# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Literal, TypeAlias, cast

from voice_muffin.core.categories import (
    EMPTY_LAYOUT,
    CategoryDocument,
    CategoryLayout,
    category_document_from_data,
    layout_from_documents,
    locate_shipped_directory,
    located_error,
    read_category_directory,
)
from voice_muffin.spoken_normalization import normalize_utterance

SpokenPunctuationSchemaVersion: TypeAlias = Literal[1]
PunctuationJoin: TypeAlias = Literal["policy", "preserve", "join"]

# One YAML file per category; the files together are one base catalog.
DEFAULT_SPOKEN_PUNCTUATION_DIR = Path("config/transcription/punctuation")
SPOKEN_PUNCTUATION_MAX_ENTRIES = 32
# This is a resource ceiling for bounded matching, not a catalog design target.
# Leave ample room for recognizer aliases while keeping worst-case work finite.
SPOKEN_PUNCTUATION_MAX_PATTERNS = 128
SPOKEN_PUNCTUATION_MAX_PATTERN_TOKENS = 4
SPOKEN_PUNCTUATION_MAX_OUTPUT_CHARS = 4

# Line feed and the literal space are the only whitespace an entry may output.
# The Windows delivery path already realizes line feed as a VK_RETURN tap
# rather than a Unicode packet
# (`_text_delivery_segments` in platform/windows/keyboard.py), so an embedded
# break behaves exactly like pressing Enter in the target: it accepts an
# autocomplete, triggers auto-indent, and sends in a chat app. That is the
# deliberate v1 semantic — a single global realization instead of a per-target
# decision. Tabs stay forbidden because entry output must never manufacture
# the inferred word spacing that the join/boundary layer owns; the explicit
# spoken space alias is the one intentional exception.
SPOKEN_PUNCTUATION_ALLOWED_WHITESPACE = frozenset({" ", "\n"})

_STABLE_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_LOCALE_RE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})+$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_NONSPACE_RE = re.compile(r"\S+")


@dataclass(frozen=True)
class SpokenToken:
    normalized: str
    start: int
    end: int

    def __post_init__(self) -> None:
        if not isinstance(self.normalized, str) or not self.normalized:
            raise ValueError("spoken token must have a normalized value")
        if self.start < 0 or self.end <= self.start:
            raise ValueError("spoken token span must be nonempty")


@dataclass(frozen=True)
class SpokenPunctuationEntry:
    id: str
    spoken_patterns: tuple[str, ...]
    output: str
    join_left: PunctuationJoin
    join_right: PunctuationJoin

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not _STABLE_ID_RE.fullmatch(self.id):
            raise ValueError("spoken-punctuation id must be stable")
        if not isinstance(self.spoken_patterns, tuple) or not self.spoken_patterns:
            raise ValueError("spoken punctuation needs at least one spoken form")
        normalized: list[tuple[str, ...]] = []
        for pattern in self.spoken_patterns:
            if not isinstance(pattern, str):
                raise TypeError("spoken forms must be strings")
            tokens = normalize_utterance(pattern)
            if not tokens:
                raise ValueError("spoken forms must not be empty")
            if len(tokens) > SPOKEN_PUNCTUATION_MAX_PATTERN_TOKENS:
                raise ValueError("a spoken form exceeds the token bound")
            normalized.append(tokens)
        if len(normalized) != len(set(normalized)):
            raise ValueError("the entry contains a duplicate spoken form")
        if (
            not isinstance(self.output, str)
            or not self.output
            or len(self.output) > SPOKEN_PUNCTUATION_MAX_OUTPUT_CHARS
            or (
                any(character.isspace() for character in self.output)
                and self.output not in SPOKEN_PUNCTUATION_ALLOWED_WHITESPACE
            )
        ):
            raise ValueError("spoken-punctuation output is invalid or oversized")
        for side in ("join_left", "join_right"):
            if getattr(self, side) not in {"policy", "preserve", "join"}:
                raise ValueError(f"spoken-punctuation {side} is invalid")

    @property
    def normalized_patterns(self) -> tuple[tuple[str, ...], ...]:
        return tuple(normalize_utterance(value) for value in self.spoken_patterns)


@dataclass(frozen=True)
class SpokenPunctuationCatalogIdentity:
    schema_version: SpokenPunctuationSchemaVersion
    locale: str
    semantic_digest: str

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("spoken-punctuation schema version must be 1")
        if not isinstance(self.locale, str) or not _LOCALE_RE.fullmatch(self.locale):
            raise ValueError("spoken-punctuation locale is invalid")
        if not isinstance(self.semantic_digest, str) or not _SHA256_RE.fullmatch(
            self.semantic_digest
        ):
            raise ValueError("spoken-punctuation digest must be a lowercase SHA-256")


@dataclass(frozen=True)
class SpokenPunctuationCatalog:
    identity: SpokenPunctuationCatalogIdentity
    entries: tuple[SpokenPunctuationEntry, ...]
    # Authoring metadata only: regrouping entries is never a different catalog.
    layout: CategoryLayout = field(default=EMPTY_LAYOUT, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.identity, SpokenPunctuationCatalogIdentity):
            raise TypeError("spoken-punctuation catalog identity is invalid")
        if not isinstance(self.entries, tuple) or not self.entries:
            raise ValueError("spoken-punctuation entries must be a nonempty tuple")
        if len(self.entries) > SPOKEN_PUNCTUATION_MAX_ENTRIES:
            raise ValueError(
                "spoken-punctuation catalog exceeds the entry bound of "
                f"{SPOKEN_PUNCTUATION_MAX_ENTRIES}"
            )
        if not all(isinstance(value, SpokenPunctuationEntry) for value in self.entries):
            raise TypeError("spoken-punctuation catalog contains an invalid entry")
        ids = tuple(value.id for value in self.entries)
        if len(ids) != len(set(ids)):
            raise ValueError("spoken-punctuation ids must be unique")
        patterns: dict[tuple[str, ...], str] = {}
        pattern_count = 0
        for entry in self.entries:
            for pattern in entry.normalized_patterns:
                pattern_count += 1
                previous = patterns.get(pattern)
                if previous is not None:
                    raise ValueError(
                        "a spoken form is ambiguous between "
                        f"{previous!r} and {entry.id!r}"
                    )
                patterns[pattern] = entry.id
        if pattern_count > SPOKEN_PUNCTUATION_MAX_PATTERNS:
            raise ValueError(
                "spoken-punctuation catalog exceeds the spoken form bound of "
                f"{SPOKEN_PUNCTUATION_MAX_PATTERNS}"
            )
        expected = spoken_punctuation_semantic_digest(
            schema_version=self.identity.schema_version,
            locale=self.identity.locale,
            entries=self.entries,
        )
        if expected != self.identity.semantic_digest:
            raise ValueError("spoken-punctuation digest differs from its declarations")

    @property
    def locale(self) -> str:
        return self.identity.locale

    def entry_for(self, entry_id: str) -> SpokenPunctuationEntry:
        try:
            return next(value for value in self.entries if value.id == entry_id)
        except StopIteration as exc:
            raise KeyError(f"unknown spoken-punctuation id: {entry_id!r}") from exc


@dataclass(frozen=True)
class SpokenPunctuationMatch:
    entry: SpokenPunctuationEntry
    token_start: int
    token_end: int
    character_start: int
    character_end: int

    def __post_init__(self) -> None:
        if not isinstance(self.entry, SpokenPunctuationEntry):
            raise TypeError("spoken-punctuation match entry is invalid")
        if self.token_start < 0 or self.token_end <= self.token_start:
            raise ValueError("spoken-punctuation token span is invalid")
        if self.character_start < 0 or self.character_end <= self.character_start:
            raise ValueError("spoken-punctuation character span is invalid")


def load_spoken_punctuation_catalog(
    directory: str | Path,
) -> SpokenPunctuationCatalog:
    """Load the base catalog from its category files."""

    return _catalog_from_documents(
        read_category_directory(
            directory, declarations_key="spoken_punctuation", noun="spoken-punctuation"
        )
    )


def load_default_spoken_punctuation_catalog() -> SpokenPunctuationCatalog:
    return load_spoken_punctuation_catalog(locate_default_spoken_punctuation_catalog())


def locate_default_spoken_punctuation_catalog() -> Path:
    return locate_shipped_directory(DEFAULT_SPOKEN_PUNCTUATION_DIR)


def spoken_punctuation_catalog_from_data(raw: object) -> SpokenPunctuationCatalog:
    """Parse one category document as a complete catalog of its own."""

    return _catalog_from_documents(
        (
            category_document_from_data(
                raw, declarations_key="spoken_punctuation", noun="spoken-punctuation"
            ),
        )
    )


def _catalog_from_documents(
    documents: Iterable[CategoryDocument],
) -> SpokenPunctuationCatalog:
    # The version-1 bounds cover the whole catalog, never one category file.
    documents = tuple(documents)
    locale, layout = layout_from_documents(documents, noun="spoken-punctuation")
    count = sum(len(value.declarations) for value in documents)
    if locale is None or not count or count > SPOKEN_PUNCTUATION_MAX_ENTRIES:
        raise ValueError(
            "spoken_punctuation is empty or exceeds its bound of "
            f"{SPOKEN_PUNCTUATION_MAX_ENTRIES} entries"
        )
    entries: list[SpokenPunctuationEntry] = []
    owners: dict[tuple[str, ...], tuple[str, str]] = {}
    for document in documents:
        for entry_id, raw_entry in document.declarations.items():
            try:
                entry = spoken_punctuation_entry_from_data(entry_id, raw_entry)
            except (TypeError, ValueError) as exc:
                if not document.source:
                    raise
                raise located_error(exc, f"{document.source}: {entry_id!r}") from exc
            for pattern in entry.normalized_patterns:
                previous = owners.get(pattern)
                if previous is not None and document.source:
                    raise ValueError(
                        f"spoken-punctuation phrase {' '.join(pattern)!r} is ambiguous "
                        f"between {previous[0]!r} and {entry_id!r} "
                        f"({previous[1]} and {document.source})"
                    )
                owners[pattern] = (entry_id, document.source)
            entries.append(entry)
    return build_spoken_punctuation_catalog(locale, tuple(entries), layout)


def spoken_punctuation_entry_from_data(
    entry_id: str,
    raw_entry: object,
) -> SpokenPunctuationEntry:
    """Parse one declaration; the base files and the user document share its shape."""

    context = f"spoken punctuation {entry_id!r}"
    entry = _require_mapping(raw_entry, context)
    _require_exact_keys(
        entry,
        required={"spoken", "output", "join_left", "join_right"},
        context=context,
    )
    spoken = entry["spoken"]
    if (
        not isinstance(spoken, list)
        or not spoken
        or not all(isinstance(value, str) for value in spoken)
    ):
        raise TypeError(f"{context} spoken must be a nonempty string list")
    output = entry["output"]
    join_left = entry["join_left"]
    join_right = entry["join_right"]
    if not isinstance(output, str):
        raise TypeError(f"{context} output must be a string")
    if not isinstance(join_left, str) or not isinstance(join_right, str):
        raise TypeError(f"{context} joins must be strings")
    return SpokenPunctuationEntry(
        id=entry_id,
        spoken_patterns=tuple(spoken),
        output=output,
        join_left=cast(PunctuationJoin, join_left),
        join_right=cast(PunctuationJoin, join_right),
    )


def build_spoken_punctuation_catalog(
    locale: str,
    entries: tuple[SpokenPunctuationEntry, ...],
    layout: CategoryLayout = EMPTY_LAYOUT,
) -> SpokenPunctuationCatalog:
    """Construct a catalog whose identity is computed from its own declarations."""

    digest = spoken_punctuation_semantic_digest(
        schema_version=1,
        locale=locale,
        entries=entries,
    )
    return SpokenPunctuationCatalog(
        SpokenPunctuationCatalogIdentity(1, locale, digest),
        entries,
        layout,
    )


def spoken_punctuation_semantic_digest(
    *,
    schema_version: SpokenPunctuationSchemaVersion,
    locale: str,
    entries: tuple[SpokenPunctuationEntry, ...],
) -> str:
    canonical = {
        "schema_version": schema_version,
        "locale": locale,
        "spoken_punctuation": [
            {
                "id": entry.id,
                "spoken": sorted(entry.spoken_patterns),
                "output": entry.output,
                "join_left": entry.join_left,
                "join_right": entry.join_right,
            }
            for entry in sorted(entries, key=lambda value: value.id)
        ],
    }
    encoded = json.dumps(
        canonical,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return sha256(b"voice-muffin.spoken-punctuation.v1\0" + encoded).hexdigest()


def tokenize_spoken_text(text: str) -> tuple[SpokenToken, ...]:
    if not isinstance(text, str):
        raise TypeError("spoken text must be a string")
    return tuple(
        SpokenToken(match.group(0).casefold(), match.start(), match.end())
        for match in _NONSPACE_RE.finditer(text)
    )


def find_spoken_punctuation(
    text: str,
    catalog: SpokenPunctuationCatalog,
) -> tuple[SpokenPunctuationMatch, ...]:
    if not isinstance(catalog, SpokenPunctuationCatalog):
        raise TypeError("spoken-punctuation matching requires a catalog")
    tokens = tokenize_spoken_text(text)
    patterns = sorted(
        ((pattern, entry) for entry in catalog.entries for pattern in entry.normalized_patterns),
        key=lambda value: (-len(value[0]), value[1].id, value[0]),
    )
    matches: list[SpokenPunctuationMatch] = []
    index = 0
    normalized = tuple(value.normalized for value in tokens)
    while index < len(tokens):
        selected: tuple[tuple[str, ...], SpokenPunctuationEntry] | None = None
        for pattern, entry in patterns:
            if normalized[index : index + len(pattern)] == pattern:
                selected = pattern, entry
                break
        if selected is None:
            index += 1
            continue
        pattern, entry = selected
        end = index + len(pattern)
        matches.append(
            SpokenPunctuationMatch(
                entry=entry,
                token_start=index,
                token_end=end,
                character_start=tokens[index].start,
                character_end=tokens[end - 1].end,
            )
        )
        index = end
    return tuple(matches)


def spoken_punctuation_vocabulary(
    catalog: SpokenPunctuationCatalog | None = None,
) -> tuple[str, ...]:
    selected = catalog or load_default_spoken_punctuation_catalog()
    return tuple(
        sorted(
            {
                token
                for entry in selected.entries
                for pattern in entry.normalized_patterns
                for token in pattern
            }
        )
    )


def _require_mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{context} must be a mapping")
    if not all(isinstance(key, str) for key in value):
        raise TypeError(f"{context} keys must be strings")
    return cast(Mapping[str, object], value)


def _require_exact_keys(
    value: Mapping[str, object],
    *,
    required: set[str],
    context: str,
) -> None:
    actual = set(value)
    missing = sorted(required - actual)
    unknown = sorted(actual - required)
    if missing:
        raise ValueError(f"{context} is missing key(s): {', '.join(missing)}")
    if unknown:
        raise ValueError(f"{context} has unknown key(s): {', '.join(unknown)}")


__all__ = [
    "DEFAULT_SPOKEN_PUNCTUATION_DIR",
    "SPOKEN_PUNCTUATION_ALLOWED_WHITESPACE",
    "SPOKEN_PUNCTUATION_MAX_ENTRIES",
    "SPOKEN_PUNCTUATION_MAX_OUTPUT_CHARS",
    "SPOKEN_PUNCTUATION_MAX_PATTERNS",
    "SPOKEN_PUNCTUATION_MAX_PATTERN_TOKENS",
    "PunctuationJoin",
    "SpokenPunctuationCatalog",
    "SpokenPunctuationCatalogIdentity",
    "SpokenPunctuationEntry",
    "SpokenPunctuationMatch",
    "SpokenPunctuationSchemaVersion",
    "SpokenToken",
    "build_spoken_punctuation_catalog",
    "find_spoken_punctuation",
    "load_default_spoken_punctuation_catalog",
    "load_spoken_punctuation_catalog",
    "locate_default_spoken_punctuation_catalog",
    "spoken_punctuation_catalog_from_data",
    "spoken_punctuation_entry_from_data",
    "spoken_punctuation_semantic_digest",
    "spoken_punctuation_vocabulary",
    "tokenize_spoken_text",
]
