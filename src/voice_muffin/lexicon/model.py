# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Immutable value objects for the per-user lexicon stores and their identity."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Literal, TypeAlias

from voice_muffin.core.categories import (
    EMPTY_LAYOUT,
    Category,
    CategoryLayout,
    available_categories,
)
from voice_muffin.core.json_store import STORE_FAILURE_CAUSES, StoreFailureCause
from voice_muffin.lexicon.scoring import NO_LEARNED_EVIDENCE, LearnedEvidence
from voice_muffin.transcription.replacements import (
    NO_BUILTIN_CHANGES,
    REPLACEMENT_MAX_ENTRIES,
    REPLACEMENT_MAX_FORM_TOKENS,
    REPLACEMENT_MAX_WRITTEN_CHARS,
    BuiltinReplacementChanges,
    EffectiveReplacementCatalog,
    ReplacementCapitalization,
    ReplacementCatalog,
    ReplacementEntry,
    ReplacementJoin,
    effective_replacement_catalog,
    reject_noninline_characters,
    replacement_semantic_digest,
)

LexiconSchemaVersion: TypeAlias = Literal[1]
LEXICON_SCHEMA_VERSION: LexiconSchemaVersion = 1

# The three user stores; the lexicon generation covers all three. The first
# two are user-authored; "corrections" is learned (M132).
LexiconStoreName: TypeAlias = Literal["vocabulary", "replacements", "corrections"]
LEXICON_STORE_NAMES: tuple[LexiconStoreName, ...] = (
    "vocabulary",
    "replacements",
    "corrections",
)

LexiconLoadFailure: TypeAlias = Literal["unreadable", "invalid"]
# `edited` is an explicit user change (entries, controls, deletions);
# `learned` and `refreshed` are automatic and leave an open chooser valid;
# `reset` is an explicit or counting-basis reset of learned statistics.
LexiconChangeReason: TypeAlias = Literal[
    "loaded", "reloaded", "edited", "learned", "refreshed", "reset"
]
LEXICON_CHANGE_REASONS: frozenset[str] = frozenset(
    {"loaded", "reloaded", "edited", "learned", "refreshed", "reset"}
)
# The reasons that invalidate an open `correct that` offer.
INVALIDATING_CHANGE_REASONS: frozenset[str] = frozenset({"reloaded", "edited", "reset"})

# A learned correction either refines a vocabulary entry the user authored, or
# stands alone as a pair of ordinary words: a `homophone` chooses between two
# different words, a `variant` between two spellings of one word (M132B), and a
# `sound_alike` between two words that merely sound close (M200).
LearnedCorrectionKind: TypeAlias = Literal["vocabulary", "homophone", "variant", "sound_alike"]
LEARNED_CORRECTION_KINDS: frozenset[str] = frozenset(
    {"vocabulary", "homophone", "variant", "sound_alike"}
)

# `auto` is generated from `written`, `sounds_like` is a user respelling, and
# `recorded` comes from recognizer hypotheses (M134). For all three the spelling
# is the truth and the phones are a regenerable cache. `manual_phones` inverts
# that: the phones are the truth and are never rewritten.
PronunciationSource: TypeAlias = Literal[
    "auto",
    "sounds_like",
    "recorded",
    "manual_phones",
]
PRONUNCIATION_SOURCES: frozenset[str] = frozenset(
    {"auto", "sounds_like", "recorded", "manual_phones"}
)
SPELLING_BACKED_SOURCES: frozenset[str] = frozenset(
    {"auto", "sounds_like", "recorded"}
)

# Version-1 resource ceilings. They bound worst-case load, storage, and match
# work; they are not authoring targets.
VOCABULARY_MAX_ENTRIES = 4_096
VOCABULARY_MAX_PRONUNCIATIONS = 8
VOCABULARY_MAX_PHONES = 64
VOCABULARY_MAX_SPELLING_CHARS = REPLACEMENT_MAX_WRITTEN_CHARS
VOCABULARY_MAX_SPELLING_TOKENS = REPLACEMENT_MAX_FORM_TOKENS
USER_REPLACEMENT_MAX_ENTRIES = REPLACEMENT_MAX_ENTRIES
# Additive score term in logit units. The GUI presents five steps inside it.
VOCABULARY_BOOST_LIMIT = 2.0

# A store that does not exist contributes a fixed digest rather than a hash of
# nothing, so an absent store and an empty one stay distinguishable in evidence.
ABSENT_STORE_DIGEST = "0" * 64

# Same stable-identifier rule as the shipped replacement catalog: an id is a
# durable key for learned evidence and GUI edits, never a display string.
_STABLE_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_LOCALE_RE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})+$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def is_stable_lexicon_id(value: object) -> bool:
    return isinstance(value, str) and _STABLE_ID_RE.fullmatch(value) is not None


def is_supported_lexicon_locale(value: object) -> bool:
    return isinstance(value, str) and _LOCALE_RE.fullmatch(value) is not None


@dataclass(frozen=True)
class Pronunciation:
    """One way a vocabulary entry may be heard, plus the phones it resolves to."""

    source: PronunciationSource
    spelling: str = ""
    phones: tuple[str, ...] = ()
    identity: str = ""

    def __post_init__(self) -> None:
        if self.source not in PRONUNCIATION_SOURCES:
            raise ValueError(f"unsupported pronunciation source: {self.source!r}")
        if not isinstance(self.spelling, str):
            raise TypeError("pronunciation spelling must be a string")
        if self.source in SPELLING_BACKED_SOURCES:
            if not self.spelling or self.spelling.strip() != self.spelling:
                raise ValueError(
                    "a spelling-backed pronunciation needs a trimmed, nonempty spelling"
                )
            reject_noninline_characters(self.spelling, "pronunciation spelling")
            if len(self.spelling) > VOCABULARY_MAX_SPELLING_CHARS:
                raise ValueError("pronunciation spelling exceeds the character bound")
            if len(self.spelling.split()) > VOCABULARY_MAX_SPELLING_TOKENS:
                raise ValueError("pronunciation spelling exceeds the token bound")
        elif self.spelling:
            # A spelling beside manual phones would look authoritative while
            # never being regenerated from, so the truth lives in one place.
            raise ValueError("manual phones must not carry a spelling")
        if not isinstance(self.phones, tuple):
            raise TypeError("pronunciation phones must be a tuple")
        if len(self.phones) > VOCABULARY_MAX_PHONES:
            raise ValueError("pronunciation exceeds the phone bound")
        for phone in self.phones:
            if not isinstance(phone, str):
                raise TypeError("pronunciation phones must be strings")
            # A phone may be several code points (an affricate), never several
            # whitespace-separated tokens.
            if not phone or phone.split() != [phone]:
                raise ValueError("a phone must be one nonempty whitespace-free token")
            reject_noninline_characters(phone, "pronunciation phone")
        if not isinstance(self.identity, str):
            raise TypeError("pronunciation identity must be a string")
        if self.source == "manual_phones" and not self.phones:
            raise ValueError("manual phones must not be empty")
        if not self.phones and self.identity:
            raise ValueError("an unpronounced entry must not claim a provider identity")

    @property
    def is_spelling_backed(self) -> bool:
        return self.source in SPELLING_BACKED_SOURCES

    def is_stale(self, provider_identity: str) -> bool:
        """True when these phones were not produced by the live provider."""

        if not provider_identity:
            return False
        return not self.phones or self.identity != provider_identity


@dataclass(frozen=True)
class VocabularyEntry:
    """One user-authored word: its written form, its controls, and how it sounds."""

    id: str
    written: str
    capitalization: ReplacementCapitalization = "normal"
    join_left: ReplacementJoin = "policy"
    join_right: ReplacementJoin = "policy"
    boost: float = 0.0
    auto_replace: bool = True
    pronunciations: tuple[Pronunciation, ...] = ()

    def __post_init__(self) -> None:
        if not is_stable_lexicon_id(self.id):
            raise ValueError("vocabulary id must be stable")
        if not isinstance(self.written, str) or not self.written:
            raise ValueError("vocabulary written target must be a nonempty string")
        reject_noninline_characters(self.written, "vocabulary written target")
        if self.written.strip() != self.written:
            raise ValueError("vocabulary written target must not be padded")
        if len(self.written) > REPLACEMENT_MAX_WRITTEN_CHARS:
            raise ValueError("vocabulary written target exceeds the character bound")
        if len(self.written.split()) > VOCABULARY_MAX_SPELLING_TOKENS:
            raise ValueError("vocabulary written target exceeds the token bound")
        if self.capitalization not in {"normal", "literal"}:
            raise ValueError("vocabulary capitalization is invalid")
        for side in ("join_left", "join_right"):
            if getattr(self, side) not in {"policy", "join"}:
                raise ValueError(f"vocabulary {side} is invalid")
        if isinstance(self.boost, bool) or not isinstance(self.boost, int | float):
            raise TypeError("vocabulary boost must be a number")
        if not math.isfinite(self.boost) or abs(self.boost) > VOCABULARY_BOOST_LIMIT:
            raise ValueError(
                "vocabulary boost must be within "
                f"+/-{VOCABULARY_BOOST_LIMIT} logit units"
            )
        # An authored 0 and an authored 0.0 are the same preference, so the
        # digest must not distinguish an integer literal from a float one.
        object.__setattr__(self, "boost", float(self.boost))
        if type(self.auto_replace) is not bool:
            raise TypeError("vocabulary auto_replace must be a boolean")
        if not isinstance(self.pronunciations, tuple):
            raise TypeError("vocabulary pronunciations must be a tuple")
        if len(self.pronunciations) > VOCABULARY_MAX_PRONUNCIATIONS:
            raise ValueError("vocabulary entry exceeds the pronunciation bound")
        keys: list[tuple[str, str, tuple[str, ...]]] = []
        automatic = 0
        for pronunciation in self.pronunciations:
            if not isinstance(pronunciation, Pronunciation):
                raise TypeError(
                    "vocabulary pronunciations must be Pronunciation values"
                )
            if pronunciation.source == "auto":
                automatic += 1
            keys.append(
                (
                    pronunciation.source,
                    pronunciation.spelling.casefold(),
                    pronunciation.phones,
                )
            )
        if len(keys) != len(set(keys)):
            raise ValueError("vocabulary entry contains a duplicate pronunciation")
        # `auto` is derived from `written`, so a second one could only disagree
        # with the first.
        if automatic > 1:
            raise ValueError(
                "vocabulary entry has more than one automatic pronunciation"
            )

    @property
    def spellings(self) -> tuple[str, ...]:
        return tuple(
            value.spelling
            for value in self.pronunciations
            if value.is_spelling_backed
        )


@dataclass(frozen=True)
class LearnedMatchEntry:
    """One learned correction, in the shape the matcher consumes.

    M132 owns `corrections.json`; this is the value it will hand the index, so
    that milestone adds a source rather than a second matcher. A
    `kind = vocabulary` entry is evidence *about* a vocabulary entry and has no
    target of its own: the written form, capitalization, join metadata, and
    `auto_replace` permission always come from the current vocabulary entry,
    and `replacement` here is only a display cache.
    """

    id: str
    heard: str
    replacement: str = ""
    kind: LearnedCorrectionKind = "homophone"
    vocabulary_id: str | None = None
    # `heard` is the truth and these are a cache, exactly like a
    # spelling-backed vocabulary pronunciation.
    heard_phones: tuple[str, ...] = ()
    phones_identity: str = ""
    evidence: LearnedEvidence = NO_LEARNED_EVIDENCE
    override_boost: float = 0.0
    override_disabled: bool = False
    # Whether the user has chosen this correction at least once (M132). Only
    # such an entry, or a disabled one, becomes a matcher route; any other is
    # evidence only, so a rejection can never rank its alternative higher. The
    # store always sets it from `last_selected`; the default models a route.
    was_selected: bool = True

    def __post_init__(self) -> None:
        if not is_stable_lexicon_id(self.id):
            raise ValueError("learned correction id must be stable")
        if not isinstance(self.heard, str) or not self.heard.strip():
            raise ValueError("a learned correction needs the text that was heard")
        reject_noninline_characters(self.heard, "learned correction heard text")
        if len(self.heard) > REPLACEMENT_MAX_WRITTEN_CHARS:
            raise ValueError("learned correction heard text exceeds the character bound")
        if self.kind not in LEARNED_CORRECTION_KINDS:
            raise ValueError(f"unknown learned correction kind: {self.kind!r}")
        if not isinstance(self.replacement, str):
            raise TypeError("learned correction replacement must be a string")
        if self.replacement:
            reject_noninline_characters(
                self.replacement, "learned correction replacement"
            )
        if self.kind == "vocabulary":
            if not is_stable_lexicon_id(self.vocabulary_id):
                raise ValueError("a linked learned correction needs a vocabulary id")
        else:
            # A homophone, variant or sound-alike pair carries its own target, so a
            # vocabulary link would give it two and let a learned route bypass
            # the entry's controls.
            if self.vocabulary_id is not None:
                raise ValueError(f"a {self.kind} learned correction must not be linked")
            if not self.replacement:
                raise ValueError(f"a {self.kind} learned correction needs a replacement")
        if not isinstance(self.heard_phones, tuple):
            raise TypeError("learned correction phones must be a tuple")
        if len(self.heard_phones) > VOCABULARY_MAX_PHONES:
            raise ValueError("learned correction exceeds the phone bound")
        if not isinstance(self.phones_identity, str):
            raise TypeError("learned correction phones identity must be a string")
        if not self.heard_phones and self.phones_identity:
            raise ValueError(
                "an unpronounced learned correction must not claim a provider identity"
            )
        if not isinstance(self.evidence, LearnedEvidence):
            raise TypeError("learned correction evidence is invalid")
        if isinstance(self.override_boost, bool) or not isinstance(
            self.override_boost, int | float
        ):
            raise TypeError("learned correction override boost must be a number")
        if not math.isfinite(self.override_boost) or abs(
            self.override_boost
        ) > VOCABULARY_BOOST_LIMIT:
            raise ValueError(
                "learned correction override boost must be within "
                f"+/-{VOCABULARY_BOOST_LIMIT} logit units"
            )
        object.__setattr__(self, "override_boost", float(self.override_boost))
        if type(self.override_disabled) is not bool:
            raise TypeError("learned correction override disabled must be a boolean")
        if type(self.was_selected) is not bool:
            raise TypeError("learned correction was_selected must be a boolean")

    @property
    def is_route(self) -> bool:
        """Whether the matcher may reach this entry on its own spelling or phones."""

        return self.was_selected or self.override_disabled


# The user replacement layer reuses the shipped entry type so both layers are
# validated by exactly one set of rules, and M126 can concatenate them into one
# effective catalog without converting anything.
UserReplacementEntry: TypeAlias = ReplacementEntry


@dataclass(frozen=True)
class LexiconLoadError:
    """One store that could not be used, kept beside the stores that could."""

    store: LexiconStoreName
    path: str
    failure: LexiconLoadFailure
    message: str
    cause: StoreFailureCause = "content"

    def __post_init__(self) -> None:
        if self.store not in LEXICON_STORE_NAMES:
            raise ValueError(f"unknown lexicon store: {self.store!r}")
        if self.failure not in {"unreadable", "invalid"}:
            raise ValueError(f"unknown lexicon load failure: {self.failure!r}")
        if self.cause not in STORE_FAILURE_CAUSES:
            raise ValueError(f"unknown lexicon load failure cause: {self.cause!r}")
        for name in ("path", "message"):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"lexicon load error {name} must be a string")
        if not self.message:
            raise ValueError("lexicon load error needs a message")


@dataclass(frozen=True)
class LexiconGeneration:
    """Identity of the store *contents*, separate from configuration identity.

    A store changes after every correction, so it must never participate in
    `configuration_generation`, which is a cross-stage basis check over authored
    configuration.
    """

    vocabulary_digest: str
    replacements_digest: str
    corrections_digest: str = ABSENT_STORE_DIGEST
    value: str = field(init=False, default="")

    def __post_init__(self) -> None:
        digests = {
            "vocabulary": self.vocabulary_digest,
            "replacements": self.replacements_digest,
            "corrections": self.corrections_digest,
        }
        for name, digest in digests.items():
            if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
                raise ValueError(f"{name} digest must be a lowercase SHA-256")
        encoded = json.dumps(
            digests,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        object.__setattr__(
            self,
            "value",
            "lexicon-generation:"
            + sha256(b"voice-muffin.lexicon.v1\0" + encoded).hexdigest(),
        )


@dataclass(frozen=True)
class LexiconSnapshot:
    """The immutable store contents one render or one chooser offer works from."""

    locale: str
    generation: LexiconGeneration
    vocabulary: tuple[VocabularyEntry, ...] = ()
    replacements: tuple[UserReplacementEntry, ...] = ()
    load_errors: tuple[LexiconLoadError, ...] = ()
    # The matcher's projection of `corrections.json` (M132), key-ordered. Only
    # entries whose vocabulary link resolves are here; `generation` covers them.
    learned: tuple[LearnedMatchEntry, ...] = ()
    # Advances on user edits, explicit reloads, and resets, never on learning
    # or a phone refresh: an open chooser offer stays valid exactly while it
    # is unchanged. Not part of `generation`, which is matching identity.
    validity_revision: int = 0
    # The user's overrides of built-in literals, and the ones they disabled.
    builtin_changes: BuiltinReplacementChanges = NO_BUILTIN_CHANGES
    # Derived lookup state; it restates `vocabulary`, so it stays out of
    # equality, hashing, and every digest.
    _vocabulary_index: Mapping[str, VocabularyEntry] = field(
        init=False,
        repr=False,
        compare=False,
        default_factory=dict,
    )

    def __post_init__(self) -> None:
        if not is_supported_lexicon_locale(self.locale):
            raise ValueError("lexicon locale is invalid")
        if not isinstance(self.generation, LexiconGeneration):
            raise TypeError("lexicon generation is invalid")
        for name, expected in (
            ("vocabulary", VocabularyEntry),
            ("replacements", ReplacementEntry),
            ("load_errors", LexiconLoadError),
            ("learned", LearnedMatchEntry),
        ):
            values = getattr(self, name)
            if not isinstance(values, tuple):
                raise TypeError(f"lexicon {name} must be a tuple")
            if not all(isinstance(value, expected) for value in values):
                raise TypeError(f"lexicon {name} contains an invalid value")
        validate_vocabulary_entries(self.vocabulary)
        validate_user_replacement_entries(self.replacements)
        if len({entry.id for entry in self.learned}) != len(self.learned):
            raise ValueError("learned correction ids must be unique")
        if type(self.validity_revision) is not int or self.validity_revision < 0:
            raise ValueError("lexicon validity revision must be a non-negative integer")
        if not isinstance(self.builtin_changes, BuiltinReplacementChanges):
            raise TypeError("lexicon built-in changes are invalid")
        object.__setattr__(
            self,
            "_vocabulary_index",
            {entry.id: entry for entry in self.vocabulary},
        )

    @property
    def has_errors(self) -> bool:
        return bool(self.load_errors)

    @property
    def is_empty(self) -> bool:
        return (
            not self.vocabulary
            and not self.replacements
            and not self.learned
            and self.builtin_changes.is_empty
        )

    def effective_replacements(self, shipped: ReplacementCatalog) -> EffectiveReplacementCatalog:
        """What matching uses: the built-in catalog with everything this snapshot changes."""

        return effective_replacement_catalog(shipped, self.replacements, self.builtin_changes)

    def vocabulary_entry(self, entry_id: str) -> VocabularyEntry | None:
        return self._vocabulary_index.get(entry_id)

    def load_error(self, store: LexiconStoreName) -> LexiconLoadError | None:
        return next(
            (value for value in self.load_errors if value.store == store),
            None,
        )


# User literals and overrides of built-in ones share one category layout, so a
# category can be deleted with everything in it moved. A user entry may reuse a
# built-in id, so an override's key takes a prefix no stable id can have.
_BUILTIN_MEMBER_PREFIX = "builtin:"


def builtin_member(entry_id: str) -> str:
    return f"{_BUILTIN_MEMBER_PREFIX}{entry_id}"


def is_builtin_member(member: str) -> bool:
    return member.startswith(_BUILTIN_MEMBER_PREFIX)


def builtin_member_id(member: str) -> str:
    return member.removeprefix(_BUILTIN_MEMBER_PREFIX)


# The stores a person authors, and so the only ones with categories.
AuthoredStoreName: TypeAlias = Literal["vocabulary", "replacements"]
AUTHORED_STORE_NAMES: tuple[AuthoredStoreName, ...] = ("vocabulary", "replacements")


@dataclass(frozen=True)
class LexiconAuthoring:
    """What an authoring view reads: one snapshot plus its organization.

    The snapshot alone is what matching consumes. Categories live beside it and
    never inside it, so a category move leaves every generation digest as it
    was; `publication_revision` is what tells an editor something changed.
    """

    snapshot: LexiconSnapshot
    vocabulary_layout: CategoryLayout = EMPTY_LAYOUT
    replacement_layout: CategoryLayout = EMPTY_LAYOUT
    shipped_replacement_layout: CategoryLayout = EMPTY_LAYOUT
    publication_revision: int = 0
    # Changes to built-in literals this version does not have. Nothing uses them;
    # they are kept in the file until the user removes them.
    stale_builtins: BuiltinReplacementChanges = NO_BUILTIN_CHANGES

    def layout(self, store: AuthoredStoreName) -> CategoryLayout:
        return self.vocabulary_layout if store == "vocabulary" else self.replacement_layout

    def shipped_categories(self, store: AuthoredStoreName) -> tuple[Category, ...]:
        # Custom vocabulary has no shipped layer.
        return () if store == "vocabulary" else self.shipped_replacement_layout.categories

    def categories(self, store: AuthoredStoreName) -> tuple[Category, ...]:
        return available_categories(self.layout(store), self.shipped_categories(store))

    def builtin_category(self, entry_id: str) -> str:
        """Where a built-in literal is listed; an override may sit elsewhere."""

        moved = self.replacement_layout.membership.get(builtin_member(entry_id))
        return self.shipped_replacement_layout.category_of(entry_id) if moved is None else moved

    def entry_count(self, store: AuthoredStoreName, category_id: str) -> int:
        """Entries listed under one category; an override counts only where it was moved."""

        members = self.layout(store).entries_in(category_id)
        if store == "vocabulary":
            return len(members)
        own = sum(1 for value in members if not is_builtin_member(value))
        return own + sum(
            1
            for entry_id in self.shipped_replacement_layout.membership
            if self.builtin_category(entry_id) == category_id
        )

    def replacement(self, entry_id: str) -> UserReplacementEntry | None:
        return next(
            (value for value in self.snapshot.replacements if value.id == entry_id), None
        )


def validate_vocabulary_entries(entries: tuple[VocabularyEntry, ...]) -> None:
    """Enforce the vocabulary invariants that span entries, not one entry."""

    if len(entries) > VOCABULARY_MAX_ENTRIES:
        raise ValueError("vocabulary exceeds the entry bound")
    ids = tuple(entry.id for entry in entries)
    if len(ids) != len(set(ids)):
        raise ValueError("vocabulary ids must be unique")
    # Two entries that render the same word cannot be told apart by the user,
    # by learned evidence, or in the chooser.
    written = tuple(entry.written.casefold() for entry in entries)
    if len(written) != len(set(written)):
        raise ValueError("vocabulary written targets must be unique")


def validate_user_replacement_entries(
    entries: tuple[UserReplacementEntry, ...],
) -> None:
    """Enforce the shipped catalog's cross-entry rules inside the user layer."""

    if len(entries) > USER_REPLACEMENT_MAX_ENTRIES:
        raise ValueError("user replacements exceed the entry bound")
    ids = tuple(entry.id for entry in entries)
    if len(ids) != len(set(ids)):
        raise ValueError("user replacement ids must be unique")
    owners: dict[tuple[str, ...], str] = {}
    for entry in entries:
        for tokens in entry.normalized_forms:
            previous = owners.get(tokens)
            if previous is not None:
                # A form may never silently select between two entries, even
                # when both happen to share one written target.
                raise ValueError(
                    "user replacement form is ambiguous between "
                    f"{previous!r} and {entry.id!r}"
                )
            owners[tokens] = entry.id


def vocabulary_semantic_digest(
    *,
    schema_version: LexiconSchemaVersion,
    locale: str,
    entries: tuple[VocabularyEntry, ...],
) -> str:
    """Hash the vocabulary's meaning, stable under key and pronunciation order."""

    canonical = {
        "schema_version": schema_version,
        "locale": locale,
        "entries": [
            {
                "id": entry.id,
                "written": entry.written,
                "capitalization": entry.capitalization,
                "join_left": entry.join_left,
                "join_right": entry.join_right,
                "boost": entry.boost,
                "auto_replace": entry.auto_replace,
                # Cached phones are included deliberately: the matcher consumes
                # them, so two snapshots that would match differently must never
                # share one generation.
                "pronunciations": sorted(
                    (
                        {
                            "source": value.source,
                            "spelling": value.spelling,
                            "phones": list(value.phones),
                            "identity": value.identity,
                        }
                        for value in entry.pronunciations
                    ),
                    key=lambda value: (
                        str(value["source"]),
                        str(value["spelling"]),
                        tuple(value["phones"]),
                        str(value["identity"]),
                    ),
                ),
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
    return sha256(b"voice-muffin.lexicon.vocabulary.v1\0" + encoded).hexdigest()


def user_replacement_semantic_digest(
    *,
    schema_version: LexiconSchemaVersion,
    locale: str,
    entries: tuple[UserReplacementEntry, ...],
    builtin_changes: BuiltinReplacementChanges = NO_BUILTIN_CHANGES,
) -> str:
    """Reuse the shipped catalog's canonicalization for the user layer.

    Overrides and disabled ids decide matches too, so two snapshots that differ
    only in them must never share one generation.
    """

    own, overrides = (
        replacement_semantic_digest(
            schema_version=schema_version, locale=locale, entries=values
        )
        for values in (entries, builtin_changes.overrides)
    )
    encoded = json.dumps(
        {"entries": own, "overrides": overrides, "disabled": sorted(builtin_changes.disabled)},
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return sha256(b"voice-muffin.lexicon.replacements.v1\0" + encoded).hexdigest()


def lexicon_generation_for(
    *,
    locale: str,
    vocabulary: tuple[VocabularyEntry, ...],
    replacements: tuple[UserReplacementEntry, ...],
    corrections_digest: str = ABSENT_STORE_DIGEST,
    builtin_changes: BuiltinReplacementChanges = NO_BUILTIN_CHANGES,
) -> LexiconGeneration:
    return LexiconGeneration(
        vocabulary_digest=vocabulary_semantic_digest(
            schema_version=LEXICON_SCHEMA_VERSION,
            locale=locale,
            entries=vocabulary,
        ),
        replacements_digest=user_replacement_semantic_digest(
            schema_version=LEXICON_SCHEMA_VERSION,
            locale=locale,
            entries=replacements,
            builtin_changes=builtin_changes,
        ),
        corrections_digest=corrections_digest,
    )


def empty_lexicon_snapshot(locale: str) -> LexiconSnapshot:
    """The snapshot an untouched or unusable lexicon folder produces."""

    return LexiconSnapshot(
        locale=locale,
        generation=lexicon_generation_for(
            locale=locale,
            vocabulary=(),
            replacements=(),
        ),
    )


__all__ = [
    "ABSENT_STORE_DIGEST",
    "AUTHORED_STORE_NAMES",
    "INVALIDATING_CHANGE_REASONS",
    "LEARNED_CORRECTION_KINDS",
    "LEXICON_CHANGE_REASONS",
    "LEXICON_SCHEMA_VERSION",
    "LEXICON_STORE_NAMES",
    "PRONUNCIATION_SOURCES",
    "SPELLING_BACKED_SOURCES",
    "USER_REPLACEMENT_MAX_ENTRIES",
    "VOCABULARY_BOOST_LIMIT",
    "VOCABULARY_MAX_ENTRIES",
    "VOCABULARY_MAX_PHONES",
    "VOCABULARY_MAX_PRONUNCIATIONS",
    "VOCABULARY_MAX_SPELLING_CHARS",
    "VOCABULARY_MAX_SPELLING_TOKENS",
    "AuthoredStoreName",
    "LearnedCorrectionKind",
    "LearnedMatchEntry",
    "LexiconAuthoring",
    "LexiconChangeReason",
    "LexiconGeneration",
    "LexiconLoadError",
    "LexiconLoadFailure",
    "LexiconSchemaVersion",
    "LexiconSnapshot",
    "LexiconStoreName",
    "Pronunciation",
    "PronunciationSource",
    "UserReplacementEntry",
    "VocabularyEntry",
    "builtin_member",
    "builtin_member_id",
    "empty_lexicon_snapshot",
    "is_builtin_member",
    "is_stable_lexicon_id",
    "is_supported_lexicon_locale",
    "lexicon_generation_for",
    "user_replacement_semantic_digest",
    "validate_user_replacement_entries",
    "validate_vocabulary_entries",
    "vocabulary_semantic_digest",
]
