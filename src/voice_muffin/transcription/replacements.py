# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import json
import re
import unicodedata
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

ReplacementSchemaVersion: TypeAlias = Literal[1]
ReplacementCapitalization: TypeAlias = Literal["normal", "literal"]
# The spoken-punctuation catalog's join vocabulary minus "preserve": a written
# target is ordinary text, so it never needs to force a space that the boundary
# layer would otherwise drop.
ReplacementJoin: TypeAlias = Literal["policy", "join"]
# Where an entry came from. The two stores are independent keyspaces, so a user
# entry may reuse a shipped entry's id; `(layer, id)` is the identity evidence
# reports.
ReplacementLayer: TypeAlias = Literal["shipped", "user"]

# One YAML file per category; the files together are one shipped catalog.
DEFAULT_REPLACEMENTS_DIR = Path("config/transcription/replacements")
# An empty directory declares no locale, so an empty catalog borrows this one.
_EMPTY_CATALOG_LOCALE = "en-US"

# Version-1 resource ceilings. They bound worst-case load and match work; they
# are not catalog design targets.
REPLACEMENT_MAX_ENTRIES = 4_096
REPLACEMENT_MAX_FORMS = 16_384
REPLACEMENT_MAX_FORMS_PER_ENTRY = 32
REPLACEMENT_MAX_FORM_TOKENS = 16
REPLACEMENT_MAX_FORM_CHARS = 256
REPLACEMENT_MAX_WRITTEN_CHARS = 256

# Hard matching barriers. A form can never contain a line break, but the text
# handed to the matcher is post-spoken-punctuation, where "three new line d" has
# already become "three" + line feed + "d". Its whitespace-delimited tokens are
# adjacent even though the dictation was not, so the original character gaps
# between candidate tokens must be inspected before a multi-token form wins.
REPLACEMENT_LINE_BREAK_CHARACTERS = frozenset(
    {"\r", "\n", "\u0085", "\u2028", "\u2029"}
)

_STABLE_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_LOCALE_RE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})+$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_NONSPACE_RE = re.compile(r"\S+")
# Catalog text is inline text only. Cc covers tab, carriage return, line feed,
# and next-line; Zl and Zp are the Unicode line and paragraph separators.
_NONINLINE_CATEGORIES = frozenset({"Cc", "Zl", "Zp"})


def reject_noninline_characters(value: str, context: str) -> None:
    """Enforce the shared inline-text rule for every authored or user catalog."""

    for character in value:
        if unicodedata.category(character) in _NONINLINE_CATEGORIES:
            raise ValueError(
                f"{context} must not contain tabs, line breaks, or control characters"
            )


def _normalize_form(form: str) -> tuple[str, ...]:
    """Case-fold one catalog form into the token tuple the matcher compares."""

    return tuple(token.casefold() for token in form.split())


@dataclass(frozen=True)
class _ReplacementToken:
    normalized: str
    start: int
    end: int


@dataclass(frozen=True)
class _IndexedForm:
    entry: ReplacementEntry
    form: str
    tokens: tuple[str, ...]
    layer: ReplacementLayer = "shipped"


@dataclass(frozen=True)
class _FormBucket:
    """Every form sharing one first token, keyed for one lookup per length."""

    # Distinct token counts, longest first. Bucketing by first token alone is
    # not enough: a catalog may legitimately put all 16,384 forms behind one
    # leading word, and a linear bucket scan would then cost the whole catalog
    # at every input position. Looking the slice up by length instead bounds
    # the work at REPLACEMENT_MAX_FORM_TOKENS lookups, whatever the catalog.
    lengths: tuple[int, ...]
    forms: Mapping[tuple[str, ...], _IndexedForm]


@dataclass(frozen=True)
class ReplacementEntry:
    id: str
    forms: tuple[str, ...]
    written: str
    capitalization: ReplacementCapitalization = "normal"
    join_left: ReplacementJoin = "policy"
    join_right: ReplacementJoin = "policy"

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not _STABLE_ID_RE.fullmatch(self.id):
            raise ValueError("replacement id must be stable")
        if not isinstance(self.forms, tuple) or not self.forms:
            raise ValueError("replacement entry needs immutable forms")
        if len(self.forms) > REPLACEMENT_MAX_FORMS_PER_ENTRY:
            raise ValueError("replacement entry exceeds the form bound")
        normalized: list[tuple[str, ...]] = []
        for form in self.forms:
            if not isinstance(form, str):
                raise TypeError("replacement forms must be strings")
            reject_noninline_characters(form, f"replacement form {form!r}")
            if not form or form.strip() != form:
                raise ValueError("replacement forms must be nonempty and trimmed")
            if len(form) > REPLACEMENT_MAX_FORM_CHARS:
                raise ValueError("replacement form exceeds the character bound")
            tokens = _normalize_form(form)
            if not tokens:
                raise ValueError("replacement forms must be nonempty and trimmed")
            if len(tokens) > REPLACEMENT_MAX_FORM_TOKENS:
                raise ValueError("replacement form exceeds the token bound")
            normalized.append(tokens)
        # Case-fold equivalence, not string equality: two forms that reach the
        # matcher as the same token sequence are a duplicate, not two aliases.
        if len(normalized) != len(set(normalized)):
            raise ValueError("replacement entry contains a duplicate form")
        if not isinstance(self.written, str) or not self.written:
            raise ValueError("replacement written target must be a nonempty string")
        reject_noninline_characters(self.written, "replacement written target")
        if self.written.strip() != self.written:
            raise ValueError("replacement written target must not be padded")
        if len(self.written) > REPLACEMENT_MAX_WRITTEN_CHARS:
            raise ValueError("replacement written target exceeds the character bound")
        if self.capitalization not in {"normal", "literal"}:
            raise ValueError("replacement capitalization is invalid")
        for side in ("join_left", "join_right"):
            if getattr(self, side) not in {"policy", "join"}:
                raise ValueError(f"replacement {side} is invalid")

    @property
    def normalized_forms(self) -> tuple[tuple[str, ...], ...]:
        return tuple(_normalize_form(value) for value in self.forms)


@dataclass(frozen=True)
class ReplacementCatalogIdentity:
    schema_version: ReplacementSchemaVersion
    locale: str
    semantic_digest: str

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("replacement schema version must be 1")
        if not isinstance(self.locale, str) or not _LOCALE_RE.fullmatch(self.locale):
            raise ValueError("replacement locale is invalid")
        if not isinstance(self.semantic_digest, str) or not _SHA256_RE.fullmatch(
            self.semantic_digest
        ):
            raise ValueError("replacement digest must be a lowercase SHA-256")


@dataclass(frozen=True)
class ShadowedReplacementForm:
    """One shipped form a user entry took over, kept so it is never silent."""

    form: str
    shipped_entry_id: str
    user_entry_id: str


@dataclass(frozen=True)
class BuiltinReplacementChanges:
    """What the user changed about the built-in entries themselves.

    An override replaces its built-in entry whole, forms included, under the
    same id. A disabled entry matches nothing, and keeps its override for when
    it is enabled again.
    """

    overrides: tuple[ReplacementEntry, ...] = ()
    disabled: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not isinstance(self.overrides, tuple) or not all(
            isinstance(value, ReplacementEntry) for value in self.overrides
        ):
            raise TypeError("built-in replacement overrides must be a tuple of entries")
        ids = tuple(value.id for value in self.overrides)
        if len(ids) != len(set(ids)):
            raise ValueError("built-in replacement override ids must be unique")
        if not isinstance(self.disabled, frozenset) or not all(
            isinstance(value, str) for value in self.disabled
        ):
            raise TypeError("disabled built-in replacements must be a frozenset of ids")

    @property
    def is_empty(self) -> bool:
        return not self.overrides and not self.disabled

    def override(self, entry_id: str) -> ReplacementEntry | None:
        return next((value for value in self.overrides if value.id == entry_id), None)

    def with_override(self, entry: ReplacementEntry) -> BuiltinReplacementChanges:
        kept = (value for value in self.overrides if value.id != entry.id)
        return BuiltinReplacementChanges(
            tuple(sorted((*kept, entry), key=lambda value: value.id)), self.disabled
        )

    def without_override(self, entry_id: str) -> BuiltinReplacementChanges:
        return BuiltinReplacementChanges(
            tuple(value for value in self.overrides if value.id != entry_id), self.disabled
        )

    def with_disabled(self, entry_id: str, disabled: bool) -> BuiltinReplacementChanges:
        return BuiltinReplacementChanges(
            self.overrides,
            self.disabled | {entry_id} if disabled else self.disabled - {entry_id},
        )

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(sorted({value.id for value in self.overrides} | self.disabled))

    def without(self, entry_id: str) -> BuiltinReplacementChanges:
        return self.without_override(entry_id).with_disabled(entry_id, False)

    def split(
        self, known: Iterable[str]
    ) -> tuple[BuiltinReplacementChanges, BuiltinReplacementChanges]:
        """These changes as those to entries that exist, and those to entries that do not."""

        ids = frozenset(known)
        return (
            BuiltinReplacementChanges(
                tuple(value for value in self.overrides if value.id in ids), self.disabled & ids
            ),
            BuiltinReplacementChanges(
                tuple(value for value in self.overrides if value.id not in ids),
                self.disabled - ids,
            ),
        )

    def apply(self, entries: tuple[ReplacementEntry, ...]) -> tuple[ReplacementEntry, ...]:
        """The built-in layer as matching sees it."""

        known = {value.id for value in entries}
        for entry_id in (*(value.id for value in self.overrides), *sorted(self.disabled)):
            if entry_id not in known:
                raise ValueError(f"{entry_id!r} names no built-in replacement")
        overrides = {value.id: value for value in self.overrides}
        return tuple(
            overrides.get(value.id, value) for value in entries if value.id not in self.disabled
        )


NO_BUILTIN_CHANGES = BuiltinReplacementChanges()
# How validation messages name a layer; the GUI shows them as they are.
_LAYER_NAMES: Mapping[str, str] = {"shipped": "built-in", "user": "user"}


@dataclass(frozen=True)
class EffectiveReplacementCatalog:
    """The shipped catalog plus the user layer, as the matcher sees them.

    `shipped` is the built-in layer after the user's own overrides and disabled
    ids. The two layers are indexed together so one leftmost-longest pass selects
    across both. A user form that case-folds equal to a shipped form shadows it:
    the shipped form leaves the index and is recorded, while the rest of that
    shipped entry keeps working.
    """

    locale: str
    shipped: tuple[ReplacementEntry, ...]
    user: tuple[ReplacementEntry, ...] = ()
    # Ids of the `shipped` entries that are the user's overrides. An override
    # keeps its built-in id and layer, so only this says it is not the default.
    customized: frozenset[str] = frozenset()
    # Derived lookup state: every form bucketed by its first normalized token,
    # plus what the user layer displaced. Both restate the entries, so they stay
    # out of equality and hashing.
    shadowed: tuple[ShadowedReplacementForm, ...] = field(
        init=False,
        compare=False,
        default=(),
    )
    _index: Mapping[str, _FormBucket] = field(
        init=False,
        repr=False,
        compare=False,
        default_factory=dict,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.locale, str) or not _LOCALE_RE.fullmatch(self.locale):
            raise ValueError("replacement locale is invalid")
        for name in ("shipped", "user"):
            values = getattr(self, name)
            if not isinstance(values, tuple):
                raise TypeError(f"replacement {name} entries must be a tuple")
            if not all(isinstance(value, ReplacementEntry) for value in values):
                raise TypeError(f"replacement {name} layer contains an invalid entry")
        if not isinstance(self.customized, frozenset) or not self.customized <= {
            value.id for value in self.shipped
        }:
            raise ValueError("customized replacement ids must name built-in entries")
        for layer, entries in (("shipped", self.shipped), ("user", self.user)):
            if len(entries) > REPLACEMENT_MAX_ENTRIES:
                raise ValueError(f"{_LAYER_NAMES[layer]} replacements exceeds the entry bound")
            ids = tuple(value.id for value in entries)
            if len(ids) != len(set(ids)):
                raise ValueError(f"{_LAYER_NAMES[layer]} replacement ids must be unique")
        candidates: dict[tuple[str, ...], _IndexedForm] = {}
        shadowed: list[ShadowedReplacementForm] = []
        form_count = 0
        # User forms are indexed last so a collision resolves in their favour;
        # within one layer a collision is still an authoring error.
        for layer, entries in (
            ("shipped", self.shipped),
            ("user", self.user),
        ):
            owners: dict[tuple[str, ...], str] = {}
            for entry in entries:
                for form, tokens in zip(
                    entry.forms, entry.normalized_forms, strict=True
                ):
                    form_count += 1
                    previous = owners.get(tokens)
                    if previous is not None:
                        # A form may never silently select between two entries of
                        # one layer, even when both share a written target.
                        raise ValueError(
                            f"{_LAYER_NAMES[layer]} replacement form is ambiguous between "
                            f"{previous!r} and {entry.id!r}"
                        )
                    owners[tokens] = entry.id
                    displaced = candidates.get(tokens)
                    if displaced is not None:
                        shadowed.append(
                            ShadowedReplacementForm(
                                form=displaced.form,
                                shipped_entry_id=displaced.entry.id,
                                user_entry_id=entry.id,
                            )
                        )
                    candidates[tokens] = _IndexedForm(
                        entry,
                        form,
                        tokens,
                        cast(ReplacementLayer, layer),
                    )
        if form_count > REPLACEMENT_MAX_FORMS:
            raise ValueError("replacement catalog exceeds the form bound")
        buckets: dict[str, dict[tuple[str, ...], _IndexedForm]] = {}
        for tokens, indexed in candidates.items():
            buckets.setdefault(tokens[0], {})[tokens] = indexed
        object.__setattr__(
            self,
            "shadowed",
            tuple(
                sorted(
                    shadowed,
                    key=lambda value: (
                        value.form,
                        value.shipped_entry_id,
                        value.user_entry_id,
                    ),
                )
            ),
        )
        object.__setattr__(
            self,
            "_index",
            {
                token: _FormBucket(
                    tuple(sorted({len(value) for value in forms}, reverse=True)),
                    dict(sorted(forms.items())),
                )
                for token, forms in sorted(buckets.items())
            },
        )

    @property
    def form_count(self) -> int:
        """Matchable forms, so a shadowed shipped form is counted once."""

        return sum(len(bucket.forms) for bucket in self._index.values())


@dataclass(frozen=True)
class ReplacementCatalog:
    identity: ReplacementCatalogIdentity
    entries: tuple[ReplacementEntry, ...]
    # Authoring metadata only: regrouping entries is never a different catalog.
    layout: CategoryLayout = field(default=EMPTY_LAYOUT, repr=False, compare=False)
    # Derived lookup state. It restates `entries`, so it stays out of equality,
    # hashing, and the semantic digest. Building it here means a render with no
    # user layer reuses the loaded index rather than composing one.
    effective: EffectiveReplacementCatalog = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.identity, ReplacementCatalogIdentity):
            raise TypeError("replacement catalog identity is invalid")
        if not isinstance(self.entries, tuple):
            raise TypeError("replacement entries must be a tuple")
        if not all(isinstance(value, ReplacementEntry) for value in self.entries):
            raise TypeError("replacement catalog contains an invalid entry")
        object.__setattr__(
            self,
            "effective",
            EffectiveReplacementCatalog(self.identity.locale, self.entries),
        )
        expected = replacement_semantic_digest(
            schema_version=self.identity.schema_version,
            locale=self.identity.locale,
            entries=self.entries,
        )
        if expected != self.identity.semantic_digest:
            raise ValueError("replacement digest differs from its declarations")

    @property
    def locale(self) -> str:
        return self.identity.locale

    @property
    def form_count(self) -> int:
        return sum(len(entry.forms) for entry in self.entries)

    def entry_for(self, entry_id: str) -> ReplacementEntry:
        try:
            return next(value for value in self.entries if value.id == entry_id)
        except StopIteration as exc:
            raise KeyError(f"unknown replacement id: {entry_id!r}") from exc


def effective_replacement_catalog(
    shipped: ReplacementCatalog,
    user_entries: tuple[ReplacementEntry, ...] = (),
    changes: BuiltinReplacementChanges = NO_BUILTIN_CHANGES,
) -> EffectiveReplacementCatalog:
    """Lay the user replacement store over one shipped catalog.

    Given a lexicon snapshot, call its `effective_replacements` instead, so the
    built-in changes it carries cannot be left out.
    """

    if not isinstance(shipped, ReplacementCatalog):
        raise TypeError("an effective catalog needs a shipped ReplacementCatalog")
    if not isinstance(user_entries, tuple):
        raise TypeError("user replacement entries must be a tuple")
    # An empty user layer must be exactly the shipped catalog, byte for byte and
    # object for object, so no store makes an untouched render do more work.
    if not user_entries and changes.is_empty:
        return shipped.effective
    return EffectiveReplacementCatalog(
        shipped.identity.locale,
        changes.apply(shipped.entries),
        user_entries,
        # A disabled override matches nothing, so it is not in the layer at all.
        customized=frozenset(value.id for value in changes.overrides) - changes.disabled,
    )


@dataclass(frozen=True)
class ReplacementMatch:
    entry: ReplacementEntry
    form: str
    token_start: int
    token_end: int
    character_start: int
    character_end: int
    layer: ReplacementLayer = "shipped"

    def __post_init__(self) -> None:
        if not isinstance(self.entry, ReplacementEntry):
            raise TypeError("replacement match entry is invalid")
        if not isinstance(self.form, str) or self.form not in self.entry.forms:
            raise ValueError("replacement match form must be a configured form")
        if self.token_start < 0 or self.token_end <= self.token_start:
            raise ValueError("replacement token span is invalid")
        if self.character_start < 0 or self.character_end <= self.character_start:
            raise ValueError("replacement character span is invalid")
        if self.layer not in {"shipped", "user"}:
            raise ValueError(f"unsupported replacement layer: {self.layer!r}")


def load_replacement_catalog(
    directory: str | Path,
    *,
    locale: str = _EMPTY_CATALOG_LOCALE,
) -> ReplacementCatalog:
    """Load one shipped catalog from its category files.

    An empty directory is the supported way to ship no substitutions; it has
    no file to declare a locale, so the caller's applies.
    """

    return _catalog_from_documents(
        read_category_directory(
            directory, declarations_key="replacements", noun="replacement"
        ),
        locale=locale,
    )


def load_default_replacement_catalog() -> ReplacementCatalog:
    return load_replacement_catalog(locate_default_replacement_catalog())


def locate_default_replacement_catalog() -> Path:
    return locate_shipped_directory(DEFAULT_REPLACEMENTS_DIR)


def replacement_catalog_from_data(raw: object) -> ReplacementCatalog:
    """Parse one category document as a complete catalog of its own."""

    document = category_document_from_data(
        raw, declarations_key="replacements", noun="replacement"
    )
    return _catalog_from_documents((document,), locale=document.locale)


def _catalog_from_documents(
    documents: Iterable[CategoryDocument],
    *,
    locale: str,
) -> ReplacementCatalog:
    # Resource limits bound the whole catalog, never one category file, so
    # splitting a file can neither tighten nor loosen what matching accepts.
    documents = tuple(documents)
    declared_locale, layout = layout_from_documents(documents, noun="replacement")
    selected_locale = declared_locale or locale
    if sum(len(value.declarations) for value in documents) > REPLACEMENT_MAX_ENTRIES:
        raise ValueError("replacements exceeds the entry bound")
    entries: list[ReplacementEntry] = []
    owners: dict[tuple[str, ...], tuple[str, str]] = {}
    for document in documents:
        for entry_id, raw_entry in document.declarations.items():
            try:
                entry = _entry_from_data(entry_id, raw_entry)
            except (TypeError, ValueError) as exc:
                if not document.source:
                    raise
                raise located_error(exc, f"{document.source}: {entry_id!r}") from exc
            for tokens in entry.normalized_forms:
                previous = owners.get(tokens)
                if previous is not None and document.source:
                    raise ValueError(
                        f"shipped replacement form {' '.join(tokens)!r} is ambiguous "
                        f"between {previous[0]!r} and {entry_id!r} "
                        f"({previous[1]} and {document.source})"
                    )
                owners[tokens] = (entry_id, document.source)
            entries.append(entry)
    frozen_entries = tuple(entries)
    digest = replacement_semantic_digest(
        schema_version=1,
        locale=selected_locale,
        entries=frozen_entries,
    )
    return ReplacementCatalog(
        ReplacementCatalogIdentity(1, selected_locale, digest),
        frozen_entries,
        layout,
    )


def _entry_from_data(entry_id: str, raw_entry: object) -> ReplacementEntry:
    entry = _require_mapping(raw_entry, f"replacement {entry_id!r}")
    _require_keys(
        entry,
        required={"forms", "written", "capitalization"},
        optional={"join_left", "join_right"},
        context=f"replacement {entry_id!r}",
    )
    forms = entry["forms"]
    if (
        not isinstance(forms, list)
        or not forms
        or not all(isinstance(value, str) for value in forms)
    ):
        raise TypeError(f"replacement {entry_id!r} forms must be a nonempty string list")
    written = entry["written"]
    if not isinstance(written, str):
        raise TypeError(f"replacement {entry_id!r} written must be a string")
    capitalization = entry["capitalization"]
    if not isinstance(capitalization, str):
        raise TypeError(f"replacement {entry_id!r} capitalization must be a string")
    # Omitted join metadata is the same declaration as an explicit "policy",
    # so both reach the same entry and the same semantic digest.
    join_left = entry.get("join_left", "policy")
    join_right = entry.get("join_right", "policy")
    if not isinstance(join_left, str) or not isinstance(join_right, str):
        raise TypeError(f"replacement {entry_id!r} joins must be strings")
    return ReplacementEntry(
        id=entry_id,
        forms=tuple(forms),
        written=written,
        capitalization=cast(ReplacementCapitalization, capitalization),
        join_left=cast(ReplacementJoin, join_left),
        join_right=cast(ReplacementJoin, join_right),
    )


def replacement_semantic_digest(
    *,
    schema_version: ReplacementSchemaVersion,
    locale: str,
    entries: tuple[ReplacementEntry, ...],
) -> str:
    canonical = {
        "schema_version": schema_version,
        "locale": locale,
        "replacements": [
            {
                "id": entry.id,
                "forms": sorted(entry.forms),
                "written": entry.written,
                "capitalization": entry.capitalization,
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
    return sha256(b"voice-muffin.replacements.v1\0" + encoded).hexdigest()


def find_replacement_matches(
    text: str,
    catalog: ReplacementCatalog | EffectiveReplacementCatalog,
) -> tuple[ReplacementMatch, ...]:
    """Return deterministic leftmost-longest, non-overlapping catalog matches."""

    if not isinstance(text, str):
        raise TypeError("replacement matching requires text")
    if isinstance(catalog, ReplacementCatalog):
        catalog = catalog.effective
    if not isinstance(catalog, EffectiveReplacementCatalog):
        raise TypeError("replacement matching requires a catalog")
    tokens = _tokenize(text)
    normalized = tuple(value.normalized for value in tokens)
    matches: list[ReplacementMatch] = []
    index = 0
    while index < len(tokens):
        selected = _select_form(text, tokens, normalized, index, catalog)
        if selected is None:
            index += 1
            continue
        end = index + len(selected.tokens)
        matches.append(
            ReplacementMatch(
                entry=selected.entry,
                form=selected.form,
                token_start=index,
                token_end=end,
                character_start=tokens[index].start,
                character_end=tokens[end - 1].end,
                layer=selected.layer,
            )
        )
        # One pass only: the matcher never rescans text a written target would
        # generate, so advancing past the selection is final.
        index = end
    return tuple(matches)


def _select_form(
    text: str,
    tokens: tuple[_ReplacementToken, ...],
    normalized: tuple[str, ...],
    index: int,
    catalog: EffectiveReplacementCatalog,
) -> _IndexedForm | None:
    bucket = catalog._index.get(normalized[index])
    if bucket is None:
        return None
    remaining = len(tokens) - index
    # Longest first, and a catalog-wide collision check already guarantees at
    # most one form per token slice, so the first hit is the selected match.
    for length in bucket.lengths:
        if length > remaining:
            continue
        candidate = bucket.forms.get(normalized[index : index + length])
        if candidate is None:
            continue
        # A barrier rejects only this candidate; a shorter form that clears the
        # barrier may still match at the same position.
        if _crosses_line_break(text, tokens, index, index + length):
            continue
        return candidate
    return None


def _crosses_line_break(
    text: str,
    tokens: tuple[_ReplacementToken, ...],
    start: int,
    end: int,
) -> bool:
    for position in range(start, end - 1):
        gap = text[tokens[position].end : tokens[position + 1].start]
        if any(character in REPLACEMENT_LINE_BREAK_CHARACTERS for character in gap):
            return True
    return False


def _tokenize(text: str) -> tuple[_ReplacementToken, ...]:
    return tuple(
        _ReplacementToken(match.group(0).casefold(), match.start(), match.end())
        for match in _NONSPACE_RE.finditer(text)
    )


def _require_mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{context} must be a mapping")
    if not all(isinstance(key, str) for key in value):
        raise TypeError(f"{context} keys must be strings")
    return cast(Mapping[str, object], value)


def _require_keys(
    value: Mapping[str, object],
    *,
    required: set[str],
    optional: frozenset[str] | set[str],
    context: str,
) -> None:
    actual = set(value)
    missing = sorted(required - actual)
    unknown = sorted(actual - required - set(optional))
    if missing:
        raise ValueError(f"{context} is missing key(s): {', '.join(missing)}")
    if unknown:
        raise ValueError(f"{context} has unknown key(s): {', '.join(unknown)}")


__all__ = [
    "DEFAULT_REPLACEMENTS_DIR",
    "NO_BUILTIN_CHANGES",
    "REPLACEMENT_LINE_BREAK_CHARACTERS",
    "REPLACEMENT_MAX_ENTRIES",
    "REPLACEMENT_MAX_FORMS",
    "REPLACEMENT_MAX_FORMS_PER_ENTRY",
    "REPLACEMENT_MAX_FORM_CHARS",
    "REPLACEMENT_MAX_FORM_TOKENS",
    "REPLACEMENT_MAX_WRITTEN_CHARS",
    "BuiltinReplacementChanges",
    "EffectiveReplacementCatalog",
    "ReplacementCapitalization",
    "ReplacementCatalog",
    "ReplacementCatalogIdentity",
    "ReplacementEntry",
    "ReplacementJoin",
    "ReplacementLayer",
    "ReplacementMatch",
    "ReplacementSchemaVersion",
    "ShadowedReplacementForm",
    "effective_replacement_catalog",
    "find_replacement_matches",
    "load_default_replacement_catalog",
    "load_replacement_catalog",
    "locate_default_replacement_catalog",
    "reject_noninline_characters",
    "replacement_catalog_from_data",
    "replacement_semantic_digest",
]
