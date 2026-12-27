# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Learned corrections: the persisted entry, its canonical key, and the update rules (M132).

Pure and deterministic. `corrections.json` is updated in place (settled
decision 10): a resolved `correct that` offer is reduced to at most one update
per canonical key, the updates are applied to immutable entries, and the store
bound is enforced by eviction. Nothing here touches a file, a clock, or a
provider; the caller supplies the timestamp and the prepared phones.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import cached_property
from hashlib import sha256
from typing import TYPE_CHECKING, Literal, TypeAlias

from voice_muffin.lexicon.common_words import WordList
from voice_muffin.lexicon.matcher import spelling_key
from voice_muffin.lexicon.model import (
    ABSENT_STORE_DIGEST,
    LEARNED_CORRECTION_KINDS,
    VOCABULARY_BOOST_LIMIT,
    VOCABULARY_MAX_PHONES,
    VOCABULARY_MAX_SPELLING_TOKENS,
    LearnedCorrectionKind,
    LearnedMatchEntry,
    LexiconSchemaVersion,
    is_stable_lexicon_id,
)
from voice_muffin.lexicon.scoring import (
    EMPTY_CONTEXT_BUCKETS,
    LEXICON_COUNTING_RULES,
    ContextBuckets,
    ContextCountTable,
    LearnedEvidence,
    context_word_llr,
    validated_context_words,
)
from voice_muffin.phonetics.matching import lexical_words
from voice_muffin.transcription.replacements import (
    REPLACEMENT_MAX_WRITTEN_CHARS,
    reject_noninline_characters,
)

if TYPE_CHECKING:
    from voice_muffin.core.config import LexiconLearningConfig, LexiconScoringConfig

CONTEXT_BUCKET_NAMES: tuple[str, ...] = ("near", "sentence", "far")
CORRECTION_COUNTER_NAMES: tuple[str, ...] = (
    "offered",
    "selected",
    "rejected",
    "dismissed",
    "reverted",
    "auto_applied",
)

# Why a resolved offer did or did not change the store.
LearningDisposition: TypeAlias = Literal[
    "updated",
    "unchanged",
    "disabled",
    "store_full",
    "store_invalid",
    "migration_blocked",
    "counting_basis_changed",
    "no_learnable_identity",
]
LEARNING_DISPOSITIONS: frozenset[str] = frozenset(
    {
        "updated",
        "unchanged",
        "disabled",
        "store_full",
        "store_invalid",
        "migration_blocked",
        "counting_basis_changed",
        "no_learnable_identity",
    }
)

# `recognition`: the heard text is what the recognizer produced (retained
# evidence). `observed`: only document text was available (a standing
# selection, or evidence a transform dropped), so it is labelled as such.
HeardSource: TypeAlias = Literal["recognition", "observed"]

_KEY_RE = re.compile(r"^lc_[0-9a-f]{64}$")
_STOPWORDS_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"

ContextTable: TypeAlias = Mapping[str, tuple[int, int]]
_EMPTY_TABLE: ContextTable = ContextCountTable.trusted({})


def utc_timestamp(moment: datetime) -> str:
    """The one timestamp format the store writes: second precision, UTC, `Z`."""

    if moment.tzinfo is None:
        raise ValueError("a learned-correction timestamp must be timezone-aware")
    return moment.astimezone(UTC).strftime(_TIMESTAMP_FORMAT)


def is_valid_timestamp(value: object) -> bool:
    if not isinstance(value, str) or _TIMESTAMP_RE.fullmatch(value) is None:
        return False
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


# ---------------------------------------------------------------------------
# Counting basis


@dataclass(frozen=True)
class CountingBasis:
    """Everything that decides which word lands in which bucket.

    Stored as readable fields, not one hash, so a reset can name what changed.
    Scoring-only settings (weights, smoothing, clipping, thresholds) are
    deliberately absent: they reinterpret the same counts.
    """

    rules: int
    near_window_tokens: int
    far_window_tokens: int
    stopwords: str

    def __post_init__(self) -> None:
        for name in ("rules", "near_window_tokens", "far_window_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"counting basis {name} must be a positive integer")
        if not isinstance(self.stopwords, str) or (
            _STOPWORDS_DIGEST_RE.fullmatch(self.stopwords) is None
        ):
            raise ValueError("counting basis stopwords must be sha256:<digest>")

    def to_data(self) -> dict[str, object]:
        return {
            "rules": self.rules,
            "near_window_tokens": self.near_window_tokens,
            "far_window_tokens": self.far_window_tokens,
            "stopwords": self.stopwords,
        }

    def differing_fields(self, other: CountingBasis) -> tuple[str, ...]:
        return tuple(
            name
            for name in ("rules", "near_window_tokens", "far_window_tokens", "stopwords")
            if getattr(self, name) != getattr(other, name)
        )

    def describe(self) -> str:
        return (
            f"rules={self.rules} near={self.near_window_tokens} "
            f"far={self.far_window_tokens} stopwords={self.stopwords[:19]}"
        )


def counting_basis_for(
    scoring: LexiconScoringConfig,
    stopwords: WordList,
) -> CountingBasis:
    return CountingBasis(
        rules=LEXICON_COUNTING_RULES,
        near_window_tokens=scoring.near_window_tokens,
        far_window_tokens=scoring.far_window_tokens,
        stopwords=f"sha256:{stopwords.semantic_digest}",
    )


# ---------------------------------------------------------------------------
# Canonical identity


def correction_target(
    kind: LearnedCorrectionKind,
    *,
    vocabulary_id: str | None,
    replacement: str,
) -> str:
    """A vocabulary entry is identified by its stable id, a homophone or variant by its word."""

    if kind == "vocabulary":
        if vocabulary_id is None:
            raise ValueError("a vocabulary correction target needs its id")
        return vocabulary_id
    return spelling_key(replacement)


def correction_key(kind: LearnedCorrectionKind, heard: str, target: str) -> str:
    """The canonical key: never position, casing, provider, or a display cache.

    `spelling_key` folds case, whitespace, and apostrophes but keeps other
    punctuation, so "C++" and "C" stay distinct heard forms.
    """

    if kind not in LEARNED_CORRECTION_KINDS:
        raise ValueError(f"unknown learned correction kind: {kind!r}")
    encoded = json.dumps(
        ["correction", kind, spelling_key(heard), target],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return "lc_" + sha256(
        b"voice-muffin.lexicon.correction-key.v1\0" + encoded
    ).hexdigest()


def is_correction_key(value: object) -> bool:
    return isinstance(value, str) and _KEY_RE.fullmatch(value) is not None


@dataclass(frozen=True)
class LearningIdentity:
    """What one offered row would teach: a heard form, its target, and its context.

    Built by the M129 engine for each candidate, in the candidate's own
    recognition coordinates, so one offer may teach several different spans.
    """

    heard: str
    heard_phones: tuple[str, ...]
    phones_identity: str
    target_kind: LearnedCorrectionKind
    target_id: str
    replacement: str
    source_span: tuple[int, int]
    context: ContextBuckets
    segment_index: int | None = None
    heard_source: HeardSource = "recognition"

    @property
    def key(self) -> str:
        target = (
            self.target_id
            if self.target_kind == "vocabulary"
            else spelling_key(self.replacement)
        )
        return correction_key(self.target_kind, self.heard, target)


# ---------------------------------------------------------------------------
# Persisted entry


@dataclass(frozen=True)
class CorrectionCounts:
    offered: int = 0
    selected: int = 0
    rejected: int = 0
    dismissed: int = 0
    reverted: int = 0
    # Usage only: silence is not approval, so it never feeds scoring.
    auto_applied: int = 0

    def __post_init__(self) -> None:
        for name in CORRECTION_COUNTER_NAMES:
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"correction count {name} must be a non-negative integer")

    def to_data(self) -> dict[str, int]:
        return {name: getattr(self, name) for name in CORRECTION_COUNTER_NAMES}


ZERO_COUNTS = CorrectionCounts()


def _frozen_table(value: Mapping[str, tuple[int, int]], name: str) -> ContextTable:
    # A table already validated (every replace() of an entry) is shared as is.
    if isinstance(value, ContextCountTable):
        return value
    if not isinstance(value, Mapping):
        raise TypeError(f"learned context {name} must be a mapping")
    try:
        return ContextCountTable(value)
    except ValueError as exc:
        raise ValueError(f"learned context {name}: {exc}") from exc


@dataclass(frozen=True)
class LearnedCorrection:
    """One learned correction exactly as `corrections.json` stores it.

    A `vocabulary` entry is evidence about a user vocabulary entry: its
    `replacement` is only a display cache, and the written form, casing,
    joins, and `auto_replace` permission always come from that entry.
    """

    key: str
    heard: str
    replacement: str
    kind: LearnedCorrectionKind
    first_seen: str
    vocabulary_id: str | None = None
    heard_phones: tuple[str, ...] = ()
    # Null when no phones are cached; the matcher's "" appears only in the
    # projection.
    phones_identity: str | None = None
    counts: CorrectionCounts = ZERO_COUNTS
    last_selected: str | None = None
    near: ContextTable = _EMPTY_TABLE
    sentence: ContextTable = _EMPTY_TABLE
    far: ContextTable = _EMPTY_TABLE
    override_boost: float = 0.0
    override_disabled: bool = False

    def __post_init__(self) -> None:
        if self.kind not in LEARNED_CORRECTION_KINDS:
            raise ValueError(f"unknown learned correction kind: {self.kind!r}")
        for name in ("heard", "replacement"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"learned correction {name} must be nonempty text")
            reject_noninline_characters(value, f"learned correction {name}")
            if len(value) > REPLACEMENT_MAX_WRITTEN_CHARS:
                raise ValueError(f"learned correction {name} exceeds the character bound")
            if len(value.split()) > VOCABULARY_MAX_SPELLING_TOKENS:
                raise ValueError(f"learned correction {name} exceeds the token bound")
        if self.kind == "vocabulary":
            if not is_stable_lexicon_id(self.vocabulary_id):
                raise ValueError("a vocabulary learned correction needs a stable vocabulary id")
        elif self.vocabulary_id is not None:
            raise ValueError(f"a {self.kind} learned correction must not be linked")
        if not is_correction_key(self.key):
            raise ValueError("learned correction key must be lc_<sha256>")
        expected = correction_key(
            self.kind,
            self.heard,
            correction_target(
                self.kind,
                vocabulary_id=self.vocabulary_id,
                replacement=self.replacement,
            ),
        )
        if self.key != expected:
            raise ValueError("learned correction key does not match its contents")
        if not isinstance(self.heard_phones, tuple):
            raise TypeError("learned correction phones must be a tuple")
        if len(self.heard_phones) > VOCABULARY_MAX_PHONES:
            raise ValueError("learned correction exceeds the phone bound")
        for phone in self.heard_phones:
            if not isinstance(phone, str) or not phone or phone.split() != [phone]:
                raise ValueError("a learned phone must be one nonempty token")
            reject_noninline_characters(phone, "learned correction phone")
        if self.heard_phones:
            if not isinstance(self.phones_identity, str) or not self.phones_identity:
                raise ValueError("cached learned phones need their provider identity")
        elif self.phones_identity is not None:
            raise ValueError("an unpronounced learned correction must have a null identity")
        if not isinstance(self.counts, CorrectionCounts):
            raise TypeError("learned correction counts are invalid")
        if not is_valid_timestamp(self.first_seen):
            raise ValueError("learned correction first_seen is not a UTC timestamp")
        if self.last_selected is not None and not is_valid_timestamp(self.last_selected):
            raise ValueError("learned correction last_selected is not a UTC timestamp")
        for name in CONTEXT_BUCKET_NAMES:
            table = _frozen_table(getattr(self, name), name)
            for word, (selected, rejected) in table.items():
                # Presence is counted once per event, so it cannot outrun events.
                if selected > self.counts.selected or rejected > self.counts.rejected:
                    raise ValueError(
                        f"learned context {name} word {word!r} exceeds its event totals"
                    )
            object.__setattr__(self, name, table)
        boost = self.override_boost
        if isinstance(boost, bool) or not isinstance(boost, int | float):
            raise TypeError("learned correction override boost must be a number")
        if not math.isfinite(boost) or abs(boost) > VOCABULARY_BOOST_LIMIT:
            raise ValueError(
                "learned correction override boost must be within "
                f"+/-{VOCABULARY_BOOST_LIMIT} logit units"
            )
        object.__setattr__(self, "override_boost", float(boost))
        if type(self.override_disabled) is not bool:
            raise TypeError("learned correction override disabled must be a boolean")

    @property
    def target(self) -> str:
        return correction_target(
            self.kind, vocabulary_id=self.vocabulary_id, replacement=self.replacement
        )

    @property
    def was_selected(self) -> bool:
        return self.last_selected is not None

    @property
    def pinned(self) -> bool:
        """A user control that eviction must never remove (disable, or a boost)."""

        return self.override_disabled or self.override_boost != 0.0

    @property
    def support(self) -> int:
        return self.counts.selected + self.counts.rejected

    def table(self, bucket: str) -> ContextTable:
        if bucket not in CONTEXT_BUCKET_NAMES:
            raise ValueError(f"unknown context bucket: {bucket!r}")
        value: ContextTable = getattr(self, bucket)
        return value

    @cached_property
    def evidence(self) -> LearnedEvidence:
        return LearnedEvidence(
            selected=self.counts.selected,
            rejected=self.counts.rejected,
            near=self.near,
            sentence=self.sentence,
            far=self.far,
        )

    @cached_property
    def matching_digest(self) -> str:
        """Hash of everything matching reads; usage counts and timestamps excluded.

        Cached per immutable entry, so a learning update rehashes only the
        entries it replaced.
        """

        canonical = {
            "key": self.key,
            "kind": self.kind,
            "heard": self.heard,
            "vocabulary_id": self.vocabulary_id,
            "replacement": self.replacement,
            "heard_phones": list(self.heard_phones),
            "phones_identity": self.phones_identity,
            "selected": self.counts.selected,
            "rejected": self.counts.rejected,
            "was_selected": self.was_selected,
            "context": {
                name: [[word, *pair] for word, pair in self.table(name).items()]
                for name in CONTEXT_BUCKET_NAMES
            },
            "override_boost": self.override_boost,
            "override_disabled": self.override_disabled,
        }
        encoded = json.dumps(
            canonical, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        ).encode("utf-8")
        return sha256(b"voice-muffin.lexicon.correction-entry.v1\0" + encoded).hexdigest()

    @cached_property
    def projection(self) -> LearnedMatchEntry:
        """The matcher's view; cached so unchanged entries are reused by identity."""

        return LearnedMatchEntry(
            id=self.key,
            heard=self.heard,
            replacement=self.replacement,
            kind=self.kind,
            vocabulary_id=self.vocabulary_id,
            heard_phones=self.heard_phones,
            phones_identity=self.phones_identity or "",
            evidence=self.evidence,
            override_boost=self.override_boost,
            override_disabled=self.override_disabled,
            was_selected=self.was_selected,
        )


def zeroed_for_basis(entry: LearnedCorrection) -> LearnedCorrection:
    """Reset statistics collected under another counting basis.

    Identity, phones, `first_seen`, `last_selected`, and overrides survive:
    `last_selected` records that the user chose the entry, which is not a
    bucket statistic, and keeps a chosen heard form reachable as a route.
    """

    return replace(
        entry,
        counts=ZERO_COUNTS,
        near=_EMPTY_TABLE,
        sentence=_EMPTY_TABLE,
        far=_EMPTY_TABLE,
    )


def corrections_semantic_digest(
    *,
    schema_version: LexiconSchemaVersion,
    locale: str,
    basis: CountingBasis,
    entries: Iterable[LearnedCorrection],
) -> str:
    """Compose the store digest from cached per-entry digests in key order.

    No projected entry means nothing for matching to read, which is exactly
    what an absent store means too.
    """

    ordered = sorted(entries, key=lambda value: value.key)
    if not ordered:
        return ABSENT_STORE_DIGEST
    digest = sha256(b"voice-muffin.lexicon.corrections.v1\0")
    digest.update(
        json.dumps(
            {"schema_version": schema_version, "locale": locale, "basis": basis.to_data()},
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    )
    for entry in ordered:
        digest.update(f"\n{entry.key}:{entry.matching_digest}".encode("ascii"))
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# One resolved offer


@dataclass(frozen=True)
class OfferRow:
    """One displayed chooser row, as far as learning is concerned."""

    kind: str
    final_span: tuple[int, int]
    learning: tuple[LearningIdentity, ...] = ()

    @property
    def is_undo(self) -> bool:
        return self.kind == "undo"


@dataclass(frozen=True)
class ResolvedOffer:
    """The immutable learning input for one offer, derived from runtime values.

    Never parsed from explanation text or the debug log.
    """

    offer_id: str
    owner_utterance_id: str
    rows: tuple[OfferRow, ...]
    resolution: str
    # Every applied row; the column view applies several picks as one edit (C133).
    chosen_indices: tuple[int, ...] = ()
    mutation_success: bool = False
    reason: str = ""
    execution_id: str | None = None
    counting_basis: CountingBasis | None = None
    # The words of the offer's text the engine pronounced, when that
    # preparation succeeded; learning fills missing entry phones from them.
    prepared_phones: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    prepared_identity: str = ""
    context_provenance: str = ""
    text: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.chosen_indices, tuple) or any(
            type(index) is not int or not 0 <= index < len(self.rows)
            for index in self.chosen_indices
        ) or len(set(self.chosen_indices)) != len(self.chosen_indices):
            raise ValueError("resolved offer chosen indices must be distinct rows")
        if self.mutation_success and not self.chosen_indices:
            raise ValueError("a successful resolved offer must name its chosen rows")

    @property
    def succeeded(self) -> bool:
        return self.mutation_success and bool(self.chosen_indices)


LearningRole: TypeAlias = Literal["selected", "rejected", "reverted", "exposed", "dismissed"]
# Explicit reversion stays negative; a selection beats an ordinary rejection.
_ROLE_RANK: dict[str, int] = {
    "reverted": 0,
    "selected": 1,
    "rejected": 2,
    "exposed": 3,
    "dismissed": 3,
}


@dataclass(frozen=True)
class KeyUpdate:
    """At most one update per canonical key per offer."""

    key: str
    identity: LearningIdentity
    role: LearningRole
    selected_context: ContextBuckets = EMPTY_CONTEXT_BUCKETS
    rejected_context: ContextBuckets = EMPTY_CONTEXT_BUCKETS

    @property
    def creates(self) -> bool:
        """Only real preference evidence may create an entry (plan section 3)."""

        return self.role in {"selected", "rejected", "reverted"}


def _overlaps(first: tuple[int, int], second: tuple[int, int]) -> bool:
    # Half-open spans: touching endpoints do not overlap.
    return first[0] < second[1] and second[0] < first[1]


def _union(first: ContextBuckets, second: ContextBuckets) -> ContextBuckets:
    return ContextBuckets(
        near=(*first.near, *second.near),
        sentence=(*first.sentence, *second.sentence),
        far=(*first.far, *second.far),
    )


def reduce_offer(offer: ResolvedOffer) -> tuple[KeyUpdate, ...]:
    """Reduce one resolved offer to at most one update per canonical key.

    Only displayed rows participate. A successful ordinary choice selects its
    row; displayed alternatives overlapping its span are rejected; the rest
    are exposure. A successful undo row reverts its own decisions and, by the
    same overlap rule, rejects the alternatives it beat. An unchosen undo row
    is never trained as an alternative. Anything else is a dismissal.

    Several applied rows (the column view) each select or revert; a row is
    rejected when it overlaps any of them. Rejection is by span, not by
    column: in a merged column, picking one word leaves the other word's rows
    as exposure, since the user never saw them lose (C118).
    """

    roles: dict[str, LearningRole] = {}
    identities: dict[str, LearningIdentity] = {}
    selected: dict[str, ContextBuckets] = {}
    rejected: dict[str, ContextBuckets] = {}

    def note(identity: LearningIdentity, role: LearningRole) -> None:
        key = identity.key
        identities.setdefault(key, identity)
        current = roles.get(key)
        if current is None or _ROLE_RANK[role] < _ROLE_RANK[current]:
            roles[key] = role
        # Presence is unioned per bucket across repeated occurrences of a key.
        if role == "selected":
            selected[key] = _union(selected.get(key, EMPTY_CONTEXT_BUCKETS), identity.context)
        elif role in {"rejected", "reverted"}:
            rejected[key] = _union(rejected.get(key, EMPTY_CONTEXT_BUCKETS), identity.context)

    if not offer.succeeded:
        for row in offer.rows:
            for identity in row.learning:
                note(identity, "dismissed")
    else:
        chosen = [offer.rows[index] for index in offer.chosen_indices]
        for row in chosen:
            for identity in row.learning:
                note(identity, "reverted" if row.is_undo else "selected")
        for index, row in enumerate(offer.rows):
            if index in offer.chosen_indices:
                continue
            if row.is_undo:
                role: LearningRole = "exposed"
            else:
                beaten = any(_overlaps(row.final_span, value.final_span) for value in chosen)
                role = "rejected" if beaten else "exposed"
            for identity in row.learning:
                note(identity, role)

    updates: list[KeyUpdate] = []
    for key in sorted(roles):
        role = roles[key]
        updates.append(
            KeyUpdate(
                key=key,
                identity=identities[key],
                role=role,
                selected_context=selected.get(key, EMPTY_CONTEXT_BUCKETS) if role == "selected" else EMPTY_CONTEXT_BUCKETS,
                rejected_context=(
                    rejected.get(key, EMPTY_CONTEXT_BUCKETS)
                    if role in {"rejected", "reverted"}
                    else EMPTY_CONTEXT_BUCKETS
                ),
            )
        )
    return tuple(updates)


# ---------------------------------------------------------------------------
# Applying updates

KeyOutcome: TypeAlias = Literal["created", "updated", "not_stored", "not_retained"]


@dataclass(frozen=True)
class KeyDelta:
    """What one offer did to one key, for the learning event and the debug log."""

    key: str
    kind: LearnedCorrectionKind
    heard: str
    heard_source: HeardSource
    replacement: str
    role: LearningRole
    outcome: KeyOutcome
    offered: int = 0
    selected: int = 0
    rejected: int = 0
    dismissed: int = 0
    reverted: int = 0
    phones_filled: bool = False


@dataclass(frozen=True)
class LearningApplication:
    """The entries after one application, and everything worth reporting about it."""

    entries: Mapping[str, LearnedCorrection]
    deltas: tuple[KeyDelta, ...] = ()
    evicted: tuple[str, ...] = ()
    not_retained: tuple[str, ...] = ()
    store_full: bool = False
    over_capacity: bool = False
    changed_matching: bool = False
    changed_persisted: bool = False


def joined_phones(heard: str, phones: Mapping[str, tuple[str, ...]]) -> tuple[str, ...]:
    """Per-word prepared phones for a heard spelling, only when every word has some."""

    words = lexical_words(heard)
    if not words:
        return ()
    result: list[str] = []
    for word in words:
        word_phones = phones.get(word.text.casefold(), ())
        if not word_phones:
            # Incomplete phrase phones are not a pronunciation of the heard key.
            return ()
        result.extend(word_phones)
    if len(result) > VOCABULARY_MAX_PHONES:
        return ()
    return tuple(result)


def _add_presence(
    table: ContextTable, words: tuple[str, ...], *, selected: bool
) -> ContextTable:
    if not words:
        return table
    # Only the new words need checking; the table was validated when built.
    validated_context_words(tuple(word for word in words if word not in table))
    updated = dict(table)
    for word in words:
        chosen, refused = updated.get(word, (0, 0))
        updated[word] = (chosen + 1, refused) if selected else (chosen, refused + 1)
    return ContextCountTable.trusted(dict(sorted(updated.items())))


def trim_context(
    table: ContextTable,
    *,
    limit: int,
    selected_events: int,
    rejected_events: int,
    smoothing: float,
) -> ContextTable:
    """Keep the `limit` words carrying the most evidence: lowest |llr| x support goes first."""

    if len(table) <= limit:
        return table

    def weight(item: tuple[str, tuple[int, int]]) -> tuple[float, str]:
        word, (chosen, refused) = item
        llr = context_word_llr(
            chosen,
            refused,
            selected_events=selected_events,
            rejected_events=rejected_events,
            smoothing=smoothing,
        )
        return abs(llr) * (chosen + refused), word

    ranked = sorted(table.items(), key=weight)
    return ContextCountTable.trusted(dict(sorted(ranked[len(ranked) - limit :])))


def _eviction_order(entry: LearnedCorrection) -> tuple[int, str, int, str]:
    # Never-selected first, then least recently selected, then least support.
    return (
        1 if entry.was_selected else 0,
        entry.last_selected or "",
        entry.support,
        entry.key,
    )


def _updated_entry(
    entry: LearnedCorrection,
    update: KeyUpdate,
    *,
    now: str,
    context_words: bool,
) -> LearnedCorrection:
    counts = entry.counts
    role = update.role
    counts = replace(
        counts,
        offered=counts.offered + 1,
        selected=counts.selected + (role == "selected"),
        rejected=counts.rejected + (role in {"rejected", "reverted"}),
        reverted=counts.reverted + (role == "reverted"),
        dismissed=counts.dismissed + (role == "dismissed"),
    )
    tables = {name: entry.table(name) for name in CONTEXT_BUCKET_NAMES}
    if context_words:
        for name in CONTEXT_BUCKET_NAMES:
            tables[name] = _add_presence(
                tables[name], update.selected_context.words_for(name), selected=True
            )
            tables[name] = _add_presence(
                tables[name], update.rejected_context.words_for(name), selected=False
            )
    replacement = entry.replacement
    if entry.kind == "vocabulary" and update.identity.replacement.strip():
        # The display cache follows the vocabulary entry's current written form.
        replacement = update.identity.replacement
    return replace(
        entry,
        counts=counts,
        replacement=replacement,
        last_selected=now if role == "selected" else entry.last_selected,
        near=tables["near"],
        sentence=tables["sentence"],
        far=tables["far"],
    )


def _new_entry(update: KeyUpdate, *, now: str) -> LearnedCorrection:
    identity = update.identity
    return LearnedCorrection(
        key=update.key,
        heard=identity.heard,
        replacement=identity.replacement,
        kind=identity.target_kind,
        vocabulary_id=identity.target_id if identity.target_kind == "vocabulary" else None,
        first_seen=now,
    )


def apply_updates(
    entries: Mapping[str, LearnedCorrection],
    updates: Sequence[KeyUpdate],
    *,
    learning: LexiconLearningConfig,
    scoring: LexiconScoringConfig,
    now: str,
    prepared_phones: Mapping[str, tuple[str, ...]] | None = None,
    prepared_identity: str = "",
) -> LearningApplication:
    """Apply one offer's updates, then enforce the context and entry bounds."""

    result: dict[str, LearnedCorrection] = dict(entries)
    phones = prepared_phones or {}
    deltas: list[KeyDelta] = []
    touched: set[str] = set()
    created: set[str] = set()
    pinned_existing = sum(1 for value in entries.values() if value.pinned)
    # A full store of user controls admits nothing new; existing keys still learn.
    store_full = pinned_existing >= learning.max_entries
    refused: set[str] = set()
    for update in sorted(updates, key=lambda value: value.key):
        identity = update.identity
        existing = result.get(update.key)
        if existing is None:
            if not update.creates:
                deltas.append(
                    KeyDelta(
                        update.key, identity.target_kind, identity.heard,
                        identity.heard_source, identity.replacement, update.role,
                        "not_stored",
                    )
                )
                continue
            if store_full:
                refused.add(update.key)
                continue
            existing = _new_entry(update, now=now)
            created.add(update.key)
        entry = _updated_entry(
            existing, update, now=now, context_words=learning.context_words
        )
        filled = False
        if prepared_identity and not (
            entry.heard_phones and entry.phones_identity == prepared_identity
        ):
            heard_phones = joined_phones(entry.heard, phones)
            if heard_phones:
                entry = replace(
                    entry, heard_phones=heard_phones, phones_identity=prepared_identity
                )
                filled = True
        # Trimming ranks words against the entry's own post-update totals.
        trimmed = {
            name: trim_context(
                entry.table(name),
                limit=learning.max_context_words_per_bucket,
                selected_events=entry.counts.selected,
                rejected_events=entry.counts.rejected,
                smoothing=scoring.context_smoothing,
            )
            for name in CONTEXT_BUCKET_NAMES
        }
        entry = replace(
            entry,
            near=trimmed["near"],
            sentence=trimmed["sentence"],
            far=trimmed["far"],
        )
        result[update.key] = entry
        touched.add(update.key)
        deltas.append(
            KeyDelta(
                key=update.key,
                kind=entry.kind,
                heard=identity.heard,
                heard_source=identity.heard_source,
                replacement=entry.replacement,
                role=update.role,
                outcome="created" if update.key in created else "updated",
                offered=1,
                selected=int(update.role == "selected"),
                rejected=int(update.role in {"rejected", "reverted"}),
                dismissed=int(update.role == "dismissed"),
                reverted=int(update.role == "reverted"),
                phones_filled=filled,
            )
        )
    evicted: list[str] = []
    excess = len(result) - learning.max_entries
    if excess > 0:
        victims = sorted(
            (value for value in result.values() if not value.pinned),
            key=_eviction_order,
        )[:excess]
        for victim in victims:
            del result[victim.key]
            evicted.append(victim.key)
    not_retained = sorted(refused | (created & set(evicted)))
    evicted_existing = tuple(sorted(key for key in evicted if key not in created))
    # A key created and evicted in the same update was never stored.
    final_deltas = tuple(
        replace(delta, outcome="not_retained")
        if delta.key in not_retained and delta.outcome == "created"
        else delta
        for delta in deltas
    )
    final_deltas = (
        *final_deltas,
        *(
            KeyDelta(
                update.key, update.identity.target_kind, update.identity.heard,
                update.identity.heard_source, update.identity.replacement,
                update.role, "not_retained",
            )
            for update in updates
            if update.key in refused
        ),
    )
    changed_keys = {
        key
        for key in touched
        if key in result and (key not in entries or result[key] != entries[key])
    }
    removed = set(entries) - set(result)
    changed_persisted = bool(changed_keys or removed)
    changed_matching = bool(removed) or any(
        key not in entries or result[key].matching_digest != entries[key].matching_digest
        for key in changed_keys
    )
    return LearningApplication(
        entries=result,
        deltas=tuple(sorted(final_deltas, key=lambda value: value.key)),
        evicted=evicted_existing,
        not_retained=tuple(not_retained),
        store_full=bool(refused),
        over_capacity=len(result) > learning.max_entries,
        changed_matching=changed_matching,
        changed_persisted=changed_persisted,
    )


def with_auto_applied(entry: LearnedCorrection, count: int = 1) -> LearnedCorrection:
    """A usage-only update: never a matching change."""

    return replace(
        entry,
        counts=replace(entry.counts, auto_applied=entry.counts.auto_applied + count),
    )


def debug_record(
    offer: ResolvedOffer,
    *,
    at: str,
    disposition: LearningDisposition,
    deltas: Sequence[KeyDelta],
    candidates: Sequence[Mapping[str, object]] = (),
) -> dict[str, object]:
    """One `corrections-debug.jsonl` line: deliberately dumb, never read by the product."""

    return {
        "at": at,
        "offer_id": offer.offer_id,
        "utterance_id": offer.owner_utterance_id,
        "execution_id": offer.execution_id,
        "resolution": offer.resolution,
        "reason": offer.reason,
        "chosen": list(offer.chosen_indices),
        "mutation_success": offer.mutation_success,
        "learning": disposition,
        "text": offer.text,
        "context_provenance": offer.context_provenance,
        "counting_basis": (
            None if offer.counting_basis is None else offer.counting_basis.to_data()
        ),
        "candidates": [dict(value) for value in candidates],
        "deltas": [
            {
                "key": delta.key,
                "kind": delta.kind,
                "heard": delta.heard,
                "heard_source": delta.heard_source,
                "replacement": delta.replacement,
                "role": delta.role,
                "outcome": delta.outcome,
                "offered": delta.offered,
                "selected": delta.selected,
                "rejected": delta.rejected,
                "dismissed": delta.dismissed,
                "reverted": delta.reverted,
                "phones_filled": delta.phones_filled,
            }
            for delta in deltas
        ],
    }


__all__ = [
    "CONTEXT_BUCKET_NAMES",
    "CORRECTION_COUNTER_NAMES",
    "LEARNING_DISPOSITIONS",
    "ZERO_COUNTS",
    "ContextTable",
    "CorrectionCounts",
    "CountingBasis",
    "HeardSource",
    "KeyDelta",
    "KeyOutcome",
    "KeyUpdate",
    "LearnedCorrection",
    "LearningApplication",
    "LearningDisposition",
    "LearningIdentity",
    "LearningRole",
    "OfferRow",
    "ResolvedOffer",
    "apply_updates",
    "correction_key",
    "correction_target",
    "corrections_semantic_digest",
    "counting_basis_for",
    "debug_record",
    "is_correction_key",
    "is_valid_timestamp",
    "joined_phones",
    "reduce_offer",
    "trim_context",
    "utc_timestamp",
    "with_auto_applied",
    "zeroed_for_basis",
]
