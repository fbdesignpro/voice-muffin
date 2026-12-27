# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The pure phonetic matcher: heard spans in, scored candidates out.

Deterministic and side-effect free. It never calls a pronunciation provider;
phones arrive as an argument so the caller can prepare them on a worker under
its own deadline and degrade to the sources that need no phones when the
provider is unavailable.

Matching runs in two halves because M128 scores one utterance under two
scoring contexts (the continuity guess and the captured fallback) inside a
single proposal deadline:

    build_span_matches(...)   phone work; independent of context
    score_span_matches(...)   the formula, the guards, and the selection

`match_segment` runs both for callers that only ever have one context.
`build_close_span_matches` and `score_close_span_matches` are the
chooser-only close-vocabulary pass (M200); dictation never runs them.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal, TypeAlias

from voice_muffin.lexicon.common_words import WordList, empty_word_list, fold_word
from voice_muffin.lexicon.model import (
    VOCABULARY_BOOST_LIMIT,
    LearnedCorrectionKind,
    LearnedMatchEntry,
    LexiconSnapshot,
    VocabularyEntry,
)
from voice_muffin.lexicon.scoring import (
    EMPTY_SCORING_CONTEXT,
    NO_LEARNED_EVIDENCE,
    ContextBuckets,
    LearnedEvidence,
    LexiconScoringContext,
    ScoreComponents,
    context_buckets_for,
    score_candidate,
    score_close_vocabulary,
    scoring_context_words,
)
from voice_muffin.phonetics.matching import Word, lexical_words
from voice_muffin.phonetics.pronunciation import Phones
from voice_muffin.phonetics.sound_distance import (
    SOUND_ALIKE_MAX_UNIT_EDITS,
    PhoneDistances,
    weighted_similarity,
)
from voice_muffin.transcription.replacements import (
    ReplacementCapitalization,
    ReplacementJoin,
)

if TYPE_CHECKING:
    from voice_muffin.core.config import LexiconConfig

# Phones are interned to single code points so RapidFuzz compares plain
# strings instead of tuples. The Basic Multilingual Plane's private use area
# holds 6,400 of them, far past any language's phone inventory; the mapping is
# internal to one index and is never serialized.
_PRIVATE_USE_START = 0xE000
_PRIVATE_USE_LIMIT = 0xF900

# `homophone` and `variant` are catalog pairs and `sound_alike` a shipped
# sound-alike pair (M200), all built only by `correct that`.
LexiconEntrySource: TypeAlias = Literal[
    "vocabulary", "learned", "homophone", "variant", "sound_alike"
]

# Why a candidate ended up where it did. Every candidate carries exactly one.
LexiconDisposition: TypeAlias = Literal[
    "applied",
    "near_miss",
    "below_offer",
    "offer_only_entry",
    "offer_only_global",
    "suppressed_by_learned_disable",
    "common_word_guard",
    "fuzzy_too_short",
    "lost_overlap",
]

# Dispositions that keep a candidate available to `correct that` (M131).
OFFERED_DISPOSITIONS: frozenset[str] = frozenset(
    {
        "near_miss",
        "offer_only_entry",
        "offer_only_global",
        "common_word_guard",
        "lost_overlap",
    }
)


@dataclass(frozen=True)
class MatchPronunciation:
    """One way a target may be heard, ready for comparison."""

    phones: Phones
    interned: str
    spelling: str = ""
    source: str = "auto"
    # Set when this way of hearing the target came from a learned correction
    # rather than from the entry the user authored.
    learned_id: str | None = None


@dataclass(frozen=True)
class ExactSpelling:
    """A spelling that matches outright, with the punctuation it must keep.

    Spans are runs of lexical words, which stop at punctuation, so "C++" would
    otherwise reach the matcher as "C" and exact status would be granted to
    every standalone "c". The spelling is split into its lexical core and the
    punctuation before and after it; the core finds candidate spans and the
    affixes must then appear verbatim around them in the heard text.
    """

    key: str
    core: str
    prefix: str
    prefix_length: int
    suffix: str
    suffix_length: int
    pronunciation: MatchPronunciation


@dataclass(frozen=True)
class LinkedLearned:
    """A learned entry's evidence about one heard form of a target."""

    learned_id: str
    evidence: LearnedEvidence = NO_LEARNED_EVIDENCE
    override_boost: float = 0.0
    disabled: bool = False
    kind: LearnedCorrectionKind = "vocabulary"


@dataclass(frozen=True)
class MatchTarget:
    """One replaceable thing: a vocabulary entry, or a learned homophone or variant pair.

    A vocabulary entry absorbs every learned entry linked to it, so a learned
    route can never bypass the entry's own controls by construction.
    """

    entry_source: LexiconEntrySource
    entry_id: str
    written: str
    capitalization: ReplacementCapitalization = "normal"
    join_left: ReplacementJoin = "policy"
    join_right: ReplacementJoin = "policy"
    boost: float = 0.0
    auto_replace: bool = True
    learned_kind: LearnedCorrectionKind | None = None
    pronunciations: tuple[MatchPronunciation, ...] = ()
    exact_spellings: tuple[ExactSpelling, ...] = ()
    # Learned entries by the spelling key of the heard form they describe.
    linked: Mapping[str, LinkedLearned] = field(default_factory=dict)
    # The same learned entries by id, for a match that came through their phones.
    learned_by_id: Mapping[str, LinkedLearned] = field(default_factory=dict)


@dataclass(frozen=True)
class LexiconIndex:
    """Immutable match state derived from one snapshot; build it once per generation."""

    targets: tuple[MatchTarget, ...] = ()
    phone_codes: Mapping[str, str] = field(default_factory=dict)
    # Exact spellings by the spelling key of their lexical core.
    by_core: Mapping[str, tuple[tuple[MatchTarget, ExactSpelling], ...]] = field(
        default_factory=dict
    )
    # Parallel arrays rather than per-pair comparison: one batched RapidFuzz
    # call per span beats several thousand calls from Python. They are ordered
    # by phone count so a query can take the contiguous slice of lengths that
    # could still reach `minimum_similarity` and compare against nothing else.
    pronunciation_strings: tuple[str, ...] = ()
    pronunciation_owners: tuple[tuple[MatchTarget, MatchPronunciation], ...] = ()
    pronunciation_lengths: tuple[int, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not self.targets


@dataclass(frozen=True)
class SpanMatch:
    """A heard span paired with a target, before any context is applied."""

    token_start: int
    token_end: int
    start: int
    end: int
    heard: str
    heard_words: tuple[str, ...]
    heard_phones: Phones
    target: MatchTarget
    matched: MatchPronunciation
    p: float
    exact: bool


@dataclass(frozen=True)
class LexiconCandidate:
    """One scored proposal, carrying everything a later stage needs to act on it."""

    start: int
    end: int
    token_start: int
    token_end: int
    heard: str
    heard_phones: Phones
    phones_identity: str
    entry_source: LexiconEntrySource
    entry_id: str
    learned_id: str | None
    learned_kind: LearnedCorrectionKind | None
    written: str
    capitalization: ReplacementCapitalization
    join_left: ReplacementJoin
    join_right: ReplacementJoin
    matched_spelling: str
    matched_source: str
    matched_phones: Phones
    p: float
    components: ScoreComponents
    context: ContextBuckets
    disposition: LexiconDisposition
    no_op: bool = False
    # Found by sound closeness for `correct that` (M200), not by the matcher:
    # an ordinary vocabulary row whose score has the close-vocabulary formula.
    close: bool = False
    # The heard text is one of the target's spellings, not a sound match; a
    # sound match can also reach p = 1.0, so p alone cannot tell them apart.
    exact: bool = False

    @property
    def score(self) -> float:
        return self.components.score

    @property
    def is_applied(self) -> bool:
        return self.disposition == "applied"

    @property
    def is_offered(self) -> bool:
        return self.disposition in OFFERED_DISPOSITIONS


@dataclass(frozen=True)
class LexiconSegmentMatches:
    """Every candidate for one directive segment, with its outcome on it.

    One authoritative tuple: a later stage that vetoes a candidate replaces its
    disposition rather than keeping two lists in step.
    """

    candidates: tuple[LexiconCandidate, ...] = ()

    @property
    def applied(self) -> tuple[LexiconCandidate, ...]:
        return tuple(value for value in self.candidates if value.is_applied)

    @property
    def offered(self) -> tuple[LexiconCandidate, ...]:
        return tuple(value for value in self.candidates if value.is_offered)

    @property
    def is_empty(self) -> bool:
        return not self.candidates


def spelling_key(value: str) -> str:
    """The one identity for a spelling: case-folded whitespace tokens.

    The M113 catalog's convention, so punctuation is part of a spelling ("C++"
    is not "C") while spacing and case are not ("Cooper  Netties" is "cooper
    netties"). Typographic apostrophes fold to ASCII, as recognizers differ.
    Exact matching and learned heard keys both use it, so a correction learned
    with phones and one learned without produce the same key.
    """

    return " ".join(fold_word(value).split())


def _exact_spelling(
    spelling: str, pronunciation: MatchPronunciation
) -> ExactSpelling | None:
    words = lexical_words(spelling)
    if not words:
        # Nothing lexical to anchor a span on, so it can never be heard exactly.
        return None
    prefix = spelling[: words[0].start]
    suffix = spelling[words[-1].end :]
    return ExactSpelling(
        key=spelling_key(spelling),
        core=spelling_key(spelling[words[0].start : words[-1].end]),
        prefix=fold_word(prefix),
        prefix_length=len(prefix),
        suffix=fold_word(suffix),
        suffix_length=len(suffix),
        pronunciation=pronunciation,
    )


def _intern(phones: Iterable[str], codes: dict[str, str]) -> str:
    interned: list[str] = []
    for phone in phones:
        code = codes.get(phone)
        if code is None:
            if len(codes) >= _PRIVATE_USE_LIMIT - _PRIVATE_USE_START:
                raise ValueError("the lexicon index exceeded the interned phone bound")
            code = chr(_PRIVATE_USE_START + len(codes))
            codes[phone] = code
        interned.append(code)
    return "".join(interned)


def _intern_query(phones: Iterable[str], index: LexiconIndex) -> str:
    """Intern a heard span without mutating the index.

    A phone no entry uses cannot match one, so any unused code point will do;
    it only has to stay distinct within this one comparison.
    """

    overflow = len(index.phone_codes)
    local: dict[str, str] = {}
    interned: list[str] = []
    for phone in phones:
        code = index.phone_codes.get(phone) or local.get(phone)
        if code is None:
            code = chr(_PRIVATE_USE_START + overflow + len(local))
            local[phone] = code
        interned.append(code)
    return "".join(interned)


def _learned_pronunciation(
    entry: LearnedMatchEntry, codes: dict[str, str]
) -> MatchPronunciation:
    return MatchPronunciation(
        phones=entry.heard_phones,
        interned=_intern(entry.heard_phones, codes) if entry.heard_phones else "",
        spelling=entry.heard,
        source="learned",
        learned_id=entry.id,
    )


def build_lexicon_index(
    snapshot: LexiconSnapshot,
    learned: Sequence[LearnedMatchEntry] | None = None,
) -> LexiconIndex:
    """Turn a snapshot plus learned history into the state matching reads.

    `learned` defaults to the snapshot's own learned projection (M132); passing
    it explicitly is how fixtures and the correction engine supply a filtered
    copy.
    """

    history = snapshot.learned if learned is None else learned
    codes: dict[str, str] = {}
    linked_by_vocabulary: dict[str, list[LearnedMatchEntry]] = {}
    pairs: list[LearnedMatchEntry] = []
    known = {entry.id for entry in snapshot.vocabulary}
    for entry in history:
        if entry.kind == "vocabulary":
            # An orphan is a hand-edited file's leftover; it has no target and
            # is dropped rather than guessed at.
            if entry.vocabulary_id is None or entry.vocabulary_id not in known:
                continue
            linked_by_vocabulary.setdefault(entry.vocabulary_id, []).append(entry)
        elif entry.is_route:
            pairs.append(entry)
        # A never-selected homophone or variant has no target of its own: its
        # evidence reaches the catalog pair through `score_catalog_pair` only.

    targets: list[MatchTarget] = []
    for vocabulary_entry in snapshot.vocabulary:
        targets.append(
            _vocabulary_target(
                vocabulary_entry,
                codes,
                tuple(linked_by_vocabulary.get(vocabulary_entry.id, ())),
            )
        )
    for pair_entry in pairs:
        targets.append(_learned_pair_target(pair_entry, codes))

    by_core: dict[str, list[tuple[MatchTarget, ExactSpelling]]] = {}
    sortable: list[tuple[int, MatchTarget, MatchPronunciation]] = []
    for target in targets:
        for exact in target.exact_spellings:
            by_core.setdefault(exact.core, []).append((target, exact))
        for pronunciation in target.pronunciations:
            if pronunciation.phones:
                sortable.append((len(pronunciation.phones), target, pronunciation))
    # Stable sort on the phone count alone, so entries of one length keep the
    # order they were built in and matching stays deterministic.
    sortable.sort(key=lambda value: value[0])
    return LexiconIndex(
        targets=tuple(targets),
        phone_codes=codes,
        by_core={key: tuple(value) for key, value in by_core.items()},
        pronunciation_strings=tuple(value[2].interned for value in sortable),
        pronunciation_owners=tuple((value[1], value[2]) for value in sortable),
        pronunciation_lengths=tuple(value[0] for value in sortable),
    )


def _linked_from(entry: LearnedMatchEntry) -> LinkedLearned:
    return LinkedLearned(
        learned_id=entry.id,
        evidence=entry.evidence,
        override_boost=entry.override_boost,
        disabled=entry.override_disabled,
        kind=entry.kind,
    )


def _vocabulary_target(
    entry: VocabularyEntry,
    codes: dict[str, str],
    learned: tuple[LearnedMatchEntry, ...],
) -> MatchTarget:
    own = [
        MatchPronunciation(
            phones=value.phones,
            interned=_intern(value.phones, codes),
            spelling=value.spelling,
            source=value.source,
        )
        for value in entry.pronunciations
    ]
    # The written form matches exactly even without an automatic
    # pronunciation spelled like it.
    written = next(
        (
            value
            for value in own
            if value.spelling and spelling_key(value.spelling) == spelling_key(entry.written)
        ),
        MatchPronunciation(phones=(), interned="", spelling=entry.written, source="written"),
    )
    exact: dict[str, ExactSpelling] = {}
    for spelling, pronunciation in (
        (entry.written, written),
        *((value.spelling, value) for value in own if value.spelling),
    ):
        candidate = _exact_spelling(spelling, pronunciation)
        # The entry's own spellings are registered first and win a shared key,
        # so a learned form that repeats one is not mistaken for a learned route.
        if candidate is not None and candidate.key not in exact:
            exact[candidate.key] = candidate
    pronunciations = list(own)
    linked: dict[str, LinkedLearned] = {}
    by_id: dict[str, LinkedLearned] = {}
    for learned_entry in learned:
        link = _linked_from(learned_entry)
        linked[spelling_key(learned_entry.heard)] = link
        by_id[learned_entry.id] = link
        if not learned_entry.is_route:
            # Evidence only until chosen once (M132): an exact route would rank
            # a rejected alternative higher than before it was rejected. Its
            # prior and context still apply whenever the entry's own routes
            # match this heard text.
            continue
        route = _learned_pronunciation(learned_entry, codes)
        # A learned heard form matches exactly even with no phones at all, which
        # keeps corrections working while pronunciation is unavailable. It stays
        # registered when disabled, so the suppression is visible in evidence.
        candidate = _exact_spelling(learned_entry.heard, route)
        if candidate is not None and candidate.key not in exact:
            exact[candidate.key] = candidate
        # A disabled form offers no phonetic route: its phones would otherwise
        # keep producing matches on neighbouring heard forms it cannot suppress.
        if learned_entry.heard_phones and not learned_entry.override_disabled:
            pronunciations.append(route)
    return MatchTarget(
        entry_source="vocabulary",
        entry_id=entry.id,
        written=entry.written,
        capitalization=entry.capitalization,
        join_left=entry.join_left,
        join_right=entry.join_right,
        boost=entry.boost,
        auto_replace=entry.auto_replace,
        pronunciations=tuple(pronunciations),
        exact_spellings=tuple(exact.values()),
        linked=linked,
        learned_by_id=by_id,
    )


def _learned_pair_target(
    entry: LearnedMatchEntry,
    codes: dict[str, str],
) -> MatchTarget:
    """A chosen homophone or spelling-variant pair as a target of its own."""

    route = _learned_pronunciation(entry, codes)
    link = _linked_from(entry)
    exact = _exact_spelling(entry.heard, route)
    return MatchTarget(
        entry_source="learned",
        entry_id=entry.id,
        written=entry.replacement,
        # A learned pair has no vocabulary entry behind it, so it carries no
        # authored casing or join preference of its own.
        capitalization="normal",
        boost=0.0,
        auto_replace=True,
        learned_kind=entry.kind,
        pronunciations=(
            (route,) if entry.heard_phones and not entry.override_disabled else ()
        ),
        exact_spellings=(exact,) if exact is not None else (),
        linked={spelling_key(entry.heard): link},
        learned_by_id={entry.id: link},
    )


def phones_current(
    snapshot: LexiconSnapshot,
    learned: Sequence[LearnedMatchEntry],
    identity: str,
) -> bool:
    """Whether every cached phone already carries `identity`, so filtering is a no-op."""

    for entry in snapshot.vocabulary:
        for pronunciation in entry.pronunciations:
            if pronunciation.phones and (not identity or pronunciation.identity != identity):
                return False
    return all(
        not entry.heard_phones or (identity and entry.phones_identity == identity)
        for entry in learned
    )


def compatible_index(
    snapshot: LexiconSnapshot,
    learned: Sequence[LearnedMatchEntry] | None = None,
    identity: str = "",
    *,
    current: LexiconIndex | None = None,
) -> LexiconIndex:
    """The index `correct that` matches with: stale phonetic routes stripped.

    Authored and learned exact spellings survive; stale phones and stale
    `manual_phones` do not. When nothing is stale the filter would change
    nothing, so `current` (the index already built from the same inputs) is
    returned as is rather than rebuilt on the command path.
    """

    history = tuple(snapshot.learned if learned is None else learned)
    if phones_current(snapshot, history, identity):
        return current if current is not None else build_lexicon_index(snapshot, history)
    vocabulary = tuple(replace(entry, pronunciations=tuple(
        pronunciation if identity and pronunciation.identity == identity
        else replace(pronunciation, phones=(), identity="")
        for pronunciation in entry.pronunciations
        if pronunciation.source != "manual_phones"
        or (identity and pronunciation.identity == identity)
    )) for entry in snapshot.vocabulary)
    filtered = tuple(
        entry if identity and entry.phones_identity == identity
        else replace(entry, heard_phones=(), phones_identity="")
        for entry in history
    )
    return build_lexicon_index(replace(snapshot, vocabulary=vocabulary), filtered)


def _affixes_present(text: str, start: int, end: int, exact: ExactSpelling) -> bool:
    """Whether the spelling's own punctuation surrounds this span verbatim."""

    before = start - exact.prefix_length
    after = end + exact.suffix_length
    if before < 0 or after > len(text):
        return False
    return (
        fold_word(text[before:start]) == exact.prefix
        and fold_word(text[end:after]) == exact.suffix
    )


def build_span_matches(
    text: str,
    index: LexiconIndex,
    phones: Mapping[str, Phones] | None = None,
    *,
    config: LexiconConfig,
) -> tuple[SpanMatch, ...]:
    """Find every (span, target) pair worth scoring. Independent of context."""

    from rapidfuzz import process
    from rapidfuzz.distance import Levenshtein

    if index.is_empty or not config.enabled:
        return ()
    heard_phones = phones or {}
    words = lexical_words(text)
    minimum = config.scoring.minimum_similarity
    best: dict[tuple[int, int, str, str, str], SpanMatch] = {}
    for start in range(len(words)):
        span_phones: Phones = ()
        phones_broken = False
        for end in range(start, min(len(words), start + config.max_span_tokens)):
            # Line breaks and embedded objects are absolute barriers: a span
            # may never reach across one.
            if words[end].run != words[start].run:
                break
            heard_words = tuple(
                word.text.casefold() for word in words[start : end + 1]
            )
            core_start, core_end = words[start].start, words[end].end
            for target, exact in index.by_core.get(
                spelling_key(text[core_start:core_end]), ()
            ):
                if not _affixes_present(text, core_start, core_end, exact):
                    continue
                match_start = core_start - exact.prefix_length
                match_end = core_end + exact.suffix_length
                _keep(
                    best,
                    SpanMatch(
                        token_start=start,
                        token_end=end + 1,
                        start=match_start,
                        end=match_end,
                        heard=text[match_start:match_end],
                        heard_words=heard_words,
                        heard_phones=(),
                        target=target,
                        matched=exact.pronunciation,
                        p=1.0,
                        exact=True,
                    ),
                )
            if phones_broken:
                continue
            word_phones = heard_phones.get(words[end].text.casefold(), ())
            if not word_phones:
                # Every longer span starting here would contain the same
                # unpronounceable word, so fuzzy matching stops rather than
                # comparing a hole.
                phones_broken = True
                continue
            span_phones = (*span_phones, *word_phones)
            query = _intern_query(span_phones, index)
            # A unit-cost edit distance cannot make up a length difference, so
            # only pronunciations between these lengths can reach the cutoff.
            low = bisect_left(index.pronunciation_lengths, len(span_phones) * minimum)
            high = bisect_right(index.pronunciation_lengths, len(span_phones) / minimum)
            if low >= high:
                continue
            # Sorted by index, not by score: `extract` orders ties by score
            # alone, and the matcher's output must not depend on that.
            for _, similarity, offset in sorted(
                process.extract(
                    query,
                    index.pronunciation_strings[low:high],
                    scorer=Levenshtein.normalized_similarity,
                    score_cutoff=minimum,
                    limit=None,
                ),
                key=lambda found: found[2],
            ):
                target, pronunciation = index.pronunciation_owners[low + offset]
                _keep(
                    best,
                    SpanMatch(
                        token_start=start,
                        token_end=end + 1,
                        start=core_start,
                        end=core_end,
                        heard=text[core_start:core_end],
                        heard_words=heard_words,
                        heard_phones=span_phones,
                        target=target,
                        matched=pronunciation,
                        p=float(similarity),
                        exact=False,
                    ),
                )
    return tuple(best[key] for key in sorted(best))


def _keep(
    best: dict[tuple[int, int, str, str, str], SpanMatch], match: SpanMatch
) -> None:
    """Keep the most similar pronunciation per (span, target, learned route).

    Which learned route matched decides which evidence `_linked_for` attaches,
    so routes cannot be ranked on similarity alone here: two learned forms with
    identical phones and opposite histories would be settled by input order.
    Each route survives to scoring, and `_one_per_target` picks the winner once
    prior, context, boost, and learned eligibility are known. The entry's own
    pronunciations share one slot, because nothing but `p` tells them apart.
    """

    key = (
        match.start,
        match.end,
        match.target.entry_source,
        match.target.entry_id,
        match.matched.learned_id or "",
    )
    current = best.get(key)
    if current is None or match.p > current.p or (
        match.p == current.p and match.exact and not current.exact
    ):
        best[key] = match


def build_close_span_matches(
    text: str,
    index: LexiconIndex,
    phones: Mapping[str, Phones] | None,
    table: PhoneDistances,
    *,
    config: LexiconConfig,
) -> tuple[SpanMatch, ...]:
    """Vocabulary pronunciations that sound close to a span, for `correct that` only (M200).

    The spans `build_span_matches` walks, each word pronounced. A cheap
    unit-cost cutoff of two phone edits picks survivors, which are then
    measured by the weighted distance and kept from
    `sound_alikes.vocabulary_min_similarity` up. Only a vocabulary entry's
    own pronunciations take part: a learned route is the matcher's.
    """

    from rapidfuzz import process
    from rapidfuzz.distance import Levenshtein

    settings = config.sound_alikes
    if index.is_empty or not config.enabled or not settings.enabled or not phones:
        return ()
    words = lexical_words(text)
    reach = SOUND_ALIKE_MAX_UNIT_EDITS
    best: dict[tuple[int, int, str, str, str], SpanMatch] = {}
    for start in range(len(words)):
        span_phones: Phones = ()
        for end in range(start, min(len(words), start + config.max_span_tokens)):
            if words[end].run != words[start].run:
                break
            word_phones = phones.get(words[end].text.casefold(), ())
            if not word_phones:
                break
            span_phones = (*span_phones, *word_phones)
            # Two unit edits cannot make up more than two phones of length.
            low = bisect_left(index.pronunciation_lengths, len(span_phones) - reach)
            high = bisect_right(index.pronunciation_lengths, len(span_phones) + reach)
            if low >= high:
                continue
            query = _intern_query(span_phones, index)
            for _, _distance, offset in sorted(
                process.extract(
                    query,
                    index.pronunciation_strings[low:high],
                    scorer=Levenshtein.distance,
                    score_cutoff=reach,
                    limit=None,
                ),
                key=lambda found: found[2],
            ):
                target, pronunciation = index.pronunciation_owners[low + offset]
                if target.entry_source != "vocabulary" or pronunciation.learned_id is not None:
                    continue
                similarity = weighted_similarity(span_phones, pronunciation.phones, table)
                if similarity < settings.vocabulary_min_similarity:
                    continue
                core_start, core_end = words[start].start, words[end].end
                _keep(
                    best,
                    SpanMatch(
                        token_start=start,
                        token_end=end + 1,
                        start=core_start,
                        end=core_end,
                        heard=text[core_start:core_end],
                        heard_words=tuple(word.text.casefold() for word in words[start : end + 1]),
                        heard_phones=span_phones,
                        target=target,
                        matched=pronunciation,
                        p=similarity,
                        exact=False,
                    ),
                )
    return tuple(best[key] for key in sorted(best))


def score_close_span_matches(
    matches: Sequence[SpanMatch],
    text: str,
    *,
    context: LexiconScoringContext = EMPTY_SCORING_CONTEXT,
    utterance_before: str = "",
    utterance_after: str = "",
    config: LexiconConfig,
    phones_identity: str = "",
    stopwords: frozenset[str] = frozenset(),
) -> tuple[LexiconCandidate, ...]:
    """Score close-vocabulary matches; every one is offered, the score only ranks.

    No bar and no common-word penalty (M200 P2): the penalty is what hides
    GitHub behind "get hub". A heard form the user disabled stays suppressed.
    """

    words = lexical_words(text)
    scoring = config.scoring
    settings = config.sound_alikes
    outside = scoring_context_words(
        context=context,
        utterance_before=utterance_before,
        utterance_after=utterance_after,
        scoring=scoring,
        stopwords=stopwords,
    )
    result: list[LexiconCandidate] = []
    for match in matches:
        # A row that writes its own text back is no alternative.
        if match.heard == match.target.written:
            continue
        linked = _linked_for(match)
        evidence = linked.evidence if linked is not None else NO_LEARNED_EVIDENCE
        boost = match.target.boost + (linked.override_boost if linked else 0.0)
        boost = max(-VOCABULARY_BOOST_LIMIT, min(VOCABULARY_BOOST_LIMIT, boost))
        buckets = context_buckets_for(
            segment_words=words,
            token_start=match.token_start,
            token_end=match.token_end,
            scoring=scoring,
            stopwords=stopwords,
            context_words=outside,
        )
        components = score_close_vocabulary(
            similarity=match.p, min_similarity=settings.vocabulary_min_similarity,
            weight=settings.weight, boost=boost, buckets=buckets, evidence=evidence,
            scoring=scoring,
        )
        disabled = linked is not None and linked.disabled
        result.append(
            LexiconCandidate(
                start=match.start,
                end=match.end,
                token_start=match.token_start,
                token_end=match.token_end,
                heard=match.heard,
                heard_phones=match.heard_phones,
                phones_identity=phones_identity,
                entry_source=match.target.entry_source,
                entry_id=match.target.entry_id,
                learned_id=linked.learned_id if linked is not None else None,
                learned_kind=match.target.learned_kind,
                written=match.target.written,
                capitalization=match.target.capitalization,
                join_left=match.target.join_left,
                join_right=match.target.join_right,
                matched_spelling=match.matched.spelling,
                matched_source=match.matched.source,
                matched_phones=match.matched.phones,
                p=match.p,
                components=components,
                context=buckets,
                disposition="suppressed_by_learned_disable" if disabled else "near_miss",
                close=True,
            )
        )
    return tuple(result)


def score_span_matches(
    matches: Sequence[SpanMatch],
    text: str,
    *,
    context: LexiconScoringContext = EMPTY_SCORING_CONTEXT,
    utterance_before: str = "",
    utterance_after: str = "",
    config: LexiconConfig,
    common_words: WordList | None = None,
    phones_identity: str = "",
    stopwords: frozenset[str] = frozenset(),
) -> LexiconSegmentMatches:
    """Apply the formula, the guards, and the overlap selection to one context."""

    words = lexical_words(text)
    scoring = config.scoring
    vocabulary = common_words if common_words is not None else empty_word_list()
    # Everything outside this segment is tokenized once; only the near/sentence
    # split inside the segment depends on the individual span.
    outside = scoring_context_words(
        context=context,
        utterance_before=utterance_before,
        utterance_after=utterance_after,
        scoring=scoring,
        stopwords=stopwords,
    )
    scored: list[LexiconCandidate] = []
    for match in matches:
        linked = _linked_for(match)
        evidence = linked.evidence if linked is not None else NO_LEARNED_EVIDENCE
        boost = match.target.boost + (linked.override_boost if linked else 0.0)
        boost = max(-VOCABULARY_BOOST_LIMIT, min(VOCABULARY_BOOST_LIMIT, boost))
        # Computed for every candidate, not only those with history: the first
        # correction of a fresh entry is learned from exactly these buckets.
        buckets = context_buckets_for(
            segment_words=words,
            token_start=match.token_start,
            token_end=match.token_end,
            scoring=scoring,
            stopwords=stopwords,
            context_words=outside,
        )
        components = score_candidate(
            p=match.p,
            boost=boost,
            heard_words=match.heard_words,
            buckets=buckets,
            evidence=evidence,
            scoring=scoring,
            common_words=vocabulary,
        )
        # Judged on the text, not on how the match was found: a learned route
        # that wins over the exact spelling still changes no character.
        no_op = match.heard == match.target.written
        scored.append(
            LexiconCandidate(
                start=match.start,
                end=match.end,
                token_start=match.token_start,
                token_end=match.token_end,
                heard=match.heard,
                heard_phones=match.heard_phones,
                phones_identity=phones_identity if match.heard_phones else "",
                entry_source=match.target.entry_source,
                entry_id=match.target.entry_id,
                learned_id=linked.learned_id if linked is not None else None,
                learned_kind=match.target.learned_kind,
                written=match.target.written,
                capitalization=match.target.capitalization,
                join_left=match.target.join_left,
                join_right=match.target.join_right,
                matched_spelling=match.matched.spelling,
                matched_source=match.matched.source,
                matched_phones=match.matched.phones,
                p=match.p,
                components=components,
                context=buckets,
                disposition=_initial_disposition(
                    match, linked, evidence, components, config, no_op=no_op,
                    common_words=vocabulary,
                ),
                no_op=no_op,
                exact=match.exact,
            )
        )
    return LexiconSegmentMatches(candidates=_select(_one_per_target(scored)))


def _one_per_target(
    scored: Sequence[LexiconCandidate],
) -> list[LexiconCandidate]:
    """Reduce the routes `_keep` preserved to one candidate per (span, target).

    A route allowed to apply beats one that is only offered, so a learned form
    still earning its selections never holds back the entry's own pronunciation;
    within a rank the higher score wins. Every remaining key is content, never
    input order, so the result is the same however the learned entries arrive.
    """

    def rank(value: LexiconCandidate) -> tuple[int, float, float, str, str, str]:
        return (
            0 if value.is_applied else 1 if value.is_offered else 2,
            -value.components.score,
            -value.p,
            value.learned_id or "",
            value.matched_source,
            value.matched_spelling,
        )

    winners: dict[tuple[int, int, str, str], LexiconCandidate] = {}
    for candidate in scored:
        key = (candidate.start, candidate.end, candidate.entry_source, candidate.entry_id)
        current = winners.get(key)
        if current is None or rank(candidate) < rank(current):
            winners[key] = candidate
    return list(winners.values())


def _linked_for(match: SpanMatch) -> LinkedLearned | None:
    """The learned entry whose evidence applies to this match, if any.

    Evidence is specific to one heard form: it applies when the heard text *is*
    that form, or when the match came through that form's own phones. A
    learned entry about "cube and eighties" says nothing about "Kubernetes".
    """

    linked = match.target.linked.get(spelling_key(match.heard))
    if linked is None and match.matched.learned_id is not None:
        linked = match.target.learned_by_id.get(match.matched.learned_id)
    return linked


def _initial_disposition(
    match: SpanMatch,
    linked: LinkedLearned | None,
    evidence: LearnedEvidence,
    components: ScoreComponents,
    config: LexiconConfig,
    *,
    no_op: bool = False,
    common_words: WordList | None = None,
) -> LexiconDisposition:
    scoring = config.scoring
    vocabulary = common_words if common_words is not None else empty_word_list()
    # The common-word penalty exists to stop ordinary words being rewritten. A
    # no-op rewrites nothing, so it is judged without the penalty; otherwise an
    # already-correct "Go" or "Swift" would land in `common_word_guard` and lose
    # the literal-casing protection the applied set gives it (M128).
    score = (
        components.score_without_common_word_penalty if no_op else components.score
    )
    if linked is not None and linked.disabled:
        # Disable is per heard form: the entry keeps matching its other forms.
        return "suppressed_by_learned_disable"
    # Settled decision 8: only an imperfect phonetic match needs a minimum
    # number of heard phones. Identical phones are identical however few there
    # are, and discarding them would remove even the offer.
    if match.p < 1.0 and len(match.heard_phones) < scoring.min_fuzzy_phones:
        return "fuzzy_too_short"
    if score < scoring.offer_threshold:
        return "below_offer"
    # The entry's own permission is the more actionable reason, so it is
    # reported ahead of the global switch when both would apply.
    if not match.target.auto_replace:
        return "offer_only_entry"
    if match.matched.learned_id is not None and not _learned_may_apply(
        match, evidence, components, config, vocabulary, no_op=no_op
    ):
        return "offer_only_entry"
    if not config.auto_replace:
        return "offer_only_global"
    if score < scoring.apply_threshold:
        if (
            components.common_word_penalty
            and components.score_without_common_word_penalty >= scoring.apply_threshold
        ):
            return "common_word_guard"
        return "near_miss"
    if (
        linked is not None
        and match.matched.learned_id is None
        and not no_op
        and _single_ordinary_word(match, vocabulary)
        and not _meets_homophone_condition(components, config)
    ):
        # L4 (M200 P5), the entry's own pronunciation or spelling: history
        # attached by heard spelling may not alone carry one ordinary word
        # ("sight" -> Site) over the bar. A match that applies on its own
        # strength still applies, so a selection never stops a word applying.
        alone = score_candidate(
            p=match.p,
            boost=max(-VOCABULARY_BOOST_LIMIT, min(VOCABULARY_BOOST_LIMIT, match.target.boost)),
            heard_words=match.heard_words,
            scoring=scoring,
            common_words=vocabulary,
        )
        if alone.score < scoring.apply_threshold:
            return "offer_only_entry"
    return "applied"


def _single_ordinary_word(match: SpanMatch, common_words: WordList) -> bool:
    """Whether a vocabulary match was heard as one word the common-word list holds."""

    # Asked of the list, not read from a nonzero penalty: a penalty of 0 is a
    # valid setting and must not switch the L4 rule off.
    return (
        match.target.entry_source == "vocabulary"
        and len(match.heard_words) == 1
        and common_words.covers_every_word(match.heard_words)
    )


def _meets_homophone_condition(components: ScoreComponents, config: LexiconConfig) -> bool:
    """The words around the match argue for it, on enough real history."""

    return (
        components.context > 0
        and components.context_support >= config.learning.homophone_min_context_events
    )


def _learned_may_apply(
    match: SpanMatch,
    evidence: LearnedEvidence,
    components: ScoreComponents,
    config: LexiconConfig,
    common_words: WordList | None = None,
    *,
    no_op: bool = False,
) -> bool:
    """Silence is not approval: a learned route earns automatic application.

    Applies to a homophone, a spelling variant, and a linked entry matched
    through its learned heard form alike: a correction chosen once is offered,
    not yet applied.
    """

    if evidence.selected < config.learning.auto_apply_min_selected:
        return False
    if match.target.learned_kind == "variant":
        # A spelling preference holds across sentences, so it needs no context,
        # but only for the spelling pair that was learned: matching its phones
        # can reach a different word ("chilly" through chili -> chilli). The
        # matched spelling is the learned heard form; compared as spellings, so
        # the exact route works without phones and p == 1.0 proves nothing.
        return spelling_key(match.heard) == spelling_key(match.matched.spelling)
    if match.target.learned_kind in {"homophone", "sound_alike"}:
        # A homophone is a context decision by nature and must never become
        # unconditional: the words around it must argue for the replacement,
        # and that argument must rest on real history. A chosen sound-alike
        # follows the homophone rules for now (M200 P3).
        return _meets_homophone_condition(components, config)
    if (
        not no_op
        and common_words is not None
        and _single_ordinary_word(match, common_words)
    ):
        # L4 (M200 P5), the learned route: one ordinary heard word ("get" ->
        # Git) is a homophone decision too, whatever entry it leads to.
        return _meets_homophone_condition(components, config)
    return True


def _select(candidates: Sequence[LexiconCandidate]) -> tuple[LexiconCandidate, ...]:
    """Resolve overlaps between the candidates that are allowed to apply.

    Near-misses may overlap each other and the winners freely; they are
    evidence, not edits.
    """

    eligible = [value for value in candidates if value.disposition == "applied"]
    eligible.sort(
        key=lambda value: (
            -value.components.score,
            -(value.end - value.start),
            value.start,
            value.entry_id,
        )
    )
    taken: list[LexiconCandidate] = []
    lost: set[int] = set()
    for candidate in eligible:
        if any(
            candidate.start < other.end and other.start < candidate.end
            for other in taken
        ):
            lost.add(id(candidate))
            continue
        taken.append(candidate)
    resolved = tuple(
        replace(value, disposition="lost_overlap") if id(value) in lost else value
        for value in candidates
    )
    return tuple(
        sorted(
            resolved,
            key=lambda value: (
                value.start,
                value.end,
                value.entry_source,
                value.entry_id,
                value.learned_id or "",
            ),
        )
    )


def match_segment(
    text: str,
    index: LexiconIndex,
    phones: Mapping[str, Phones] | None = None,
    *,
    context: LexiconScoringContext = EMPTY_SCORING_CONTEXT,
    utterance_before: str = "",
    utterance_after: str = "",
    config: LexiconConfig,
    common_words: WordList | None = None,
    phones_identity: str = "",
    stopwords: frozenset[str] = frozenset(),
) -> LexiconSegmentMatches:
    """Match and score one directive segment under one scoring context."""

    matches = build_span_matches(text, index, phones, config=config)
    return score_span_matches(
        matches,
        text,
        context=context,
        utterance_before=utterance_before,
        utterance_after=utterance_after,
        config=config,
        common_words=common_words,
        phones_identity=phones_identity,
        stopwords=stopwords,
    )


def span_words(text: str) -> tuple[Word, ...]:
    """The tokenization the matcher and the bucket rules share."""

    return lexical_words(text)


__all__ = [
    "OFFERED_DISPOSITIONS",
    "ExactSpelling",
    "LexiconCandidate",
    "LexiconDisposition",
    "LexiconEntrySource",
    "LexiconIndex",
    "LexiconSegmentMatches",
    "LinkedLearned",
    "MatchPronunciation",
    "MatchTarget",
    "SpanMatch",
    "build_close_span_matches",
    "build_lexicon_index",
    "build_span_matches",
    "compatible_index",
    "match_segment",
    "phones_current",
    "score_close_span_matches",
    "score_span_matches",
    "span_words",
    "spelling_key",
]
