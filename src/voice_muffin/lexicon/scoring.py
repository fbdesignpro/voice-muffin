# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The lexicon scoring formula and the context it is scored against.

One implementation of the formula under "Data contracts > Scoring", returning
every component so evidence can show why a candidate was applied, offered, or
dropped. The formula is a smoothed naive-Bayes log-likelihood ratio over the
words surrounding a match: a word seen equally often in selected and rejected
corrections contributes about zero, so function words cancel themselves out.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, TypeAlias

from voice_muffin.lexicon.common_words import WordList, empty_word_list, fold_word
from voice_muffin.phonetics.matching import Word, lexical_words

if TYPE_CHECKING:
    # Annotations only; importing the lexicon package should not pull in the
    # whole configuration module at runtime.
    from voice_muffin.core.config import LexiconScoringConfig
    from voice_muffin.lexicon.word_frequencies import WordFrequencies

# The bound on each side of the insertion point, in characters. M132's
# `counting_basis` records it, because moving it changes which words land in
# which bucket and therefore invalidates collected statistics.
LEXICON_CONTEXT_MAX_CHARS = 1_024

# Bumped whenever tokenization, the scoring-context bound, or the bucket rules
# change. M132's `counting_basis.rules` reads this constant rather than
# defining its own, so an edit here forces the reset it is meant to force.
# 2 (M132): bucket words fold typographic apostrophes (`fold_word`).
LEXICON_COUNTING_RULES = 2

LexiconContextSource: TypeAlias = Literal["captured", "continuity", "none"]
LEXICON_CONTEXT_SOURCES: frozenset[str] = frozenset(
    {"captured", "continuity", "none"}
)

# A sentence ends at one of these, or at any line break. Deliberately crude:
# the split only decides whether a word counts as "same sentence" or "further
# back", and both buckets feed the same formula with different weights.
_SENTENCE_TERMINATORS = frozenset({".", "!", "?", "\r", "\n", "\u2028", "\u2029"})


@dataclass(frozen=True)
class LexiconScoringContext:
    """The text around the insertion point, as the consumer already derived it.

    Immutable and bounded so the same object can be scored now, retained with
    the last dictation, and reused when a later correction learns from exactly
    the context the matcher saw.
    """

    before_text: str = ""
    after_text: str = ""
    source: LexiconContextSource = "none"

    def __post_init__(self) -> None:
        for name in ("before_text", "after_text"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise TypeError(f"scoring context {name} must be a string")
            if len(value) > LEXICON_CONTEXT_MAX_CHARS:
                raise ValueError(
                    f"scoring context {name} exceeds {LEXICON_CONTEXT_MAX_CHARS} "
                    "characters; use LexiconScoringContext.bounded"
                )
        if self.source not in LEXICON_CONTEXT_SOURCES:
            raise ValueError(f"unknown scoring context source: {self.source!r}")
        # "No context" must mean no context. Text beside that source would be
        # scored while evidence claimed none was available.
        if self.source == "none" and (self.before_text or self.after_text):
            raise ValueError("a scoring context with no source must carry no text")

    @classmethod
    def bounded(
        cls,
        before_text: str = "",
        after_text: str = "",
        source: LexiconContextSource = "captured",
    ) -> LexiconScoringContext:
        """Keep the text nearest the insertion point and drop the rest."""

        return cls(
            before_text=before_text[-LEXICON_CONTEXT_MAX_CHARS:],
            after_text=after_text[:LEXICON_CONTEXT_MAX_CHARS],
            source=source,
        )

    @property
    def is_empty(self) -> bool:
        return not self.before_text and not self.after_text


EMPTY_SCORING_CONTEXT = LexiconScoringContext()


@dataclass(frozen=True)
class ContextBuckets:
    """The case-folded words around one candidate's span, by distance bucket."""

    near: tuple[str, ...] = ()
    sentence: tuple[str, ...] = ()
    far: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("near", "sentence", "far"):
            value = getattr(self, name)
            if not isinstance(value, tuple) or not all(
                isinstance(word, str) for word in value
            ):
                raise TypeError(f"context bucket {name} must be a tuple of strings")
            # Learned counts record whether a word was *present* in an event, so
            # a bucket is a set: a word said three times is still one piece of
            # evidence, and scoring it three times would triple its weight.
            object.__setattr__(self, name, tuple(dict.fromkeys(value)))

    @property
    def is_empty(self) -> bool:
        return not (self.near or self.sentence or self.far)

    def words_for(self, bucket: str) -> tuple[str, ...]:
        if bucket not in {"near", "sentence", "far"}:
            raise ValueError(f"unknown context bucket: {bucket!r}")
        words: tuple[str, ...] = getattr(self, bucket)
        return words


EMPTY_CONTEXT_BUCKETS = ContextBuckets()

# Each context word maps to (present_when_selected, present_when_rejected).
ContextCounts: TypeAlias = Mapping[str, tuple[int, int]]

CONTEXT_WORD_MAX_CHARS = 64
# Whitespace other than the joining newline, or a character in Unicode
# categories Cc, Zl, or Zp; see `_validated_counts`.
_BULK_WORD_INVALID_RE = re.compile(r"[^\S\n]|[\x00-\x09\x0b-\x1f\x7f-\x9f\u2028\u2029]")


class ContextCountTable(Mapping[str, tuple[int, int]]):
    """Validated, immutable learned context counts in word order (M132).

    Validated once, when built from untrusted data, and then shared by
    reference: a full learned store holds over a million context words, so
    replacing an entry, projecting it, and wrapping it in `LearnedEvidence`
    must not walk every word again.
    """

    __slots__ = ("_counts",)
    _counts: dict[str, tuple[int, int]]

    def __init__(self, counts: Mapping[str, object] | None = None) -> None:
        self._counts = _validated_counts(counts if counts is not None else {})

    @classmethod
    def trusted(cls, counts: dict[str, tuple[int, int]]) -> ContextCountTable:
        """Wrap counts derived only from validated tables and folded bucket words."""

        table = object.__new__(cls)
        table._counts = counts
        return table

    def __getitem__(self, word: str) -> tuple[int, int]:
        return self._counts[word]

    def __iter__(self) -> Iterator[str]:
        return iter(self._counts)

    def __len__(self) -> int:
        return len(self._counts)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, ContextCountTable):
            return self._counts == other._counts
        if isinstance(other, Mapping):
            return self._counts == dict(other.items())
        return NotImplemented

    def __hash__(self) -> int:
        # Immutable, so hashable: frozen dataclasses may hold it as a default.
        return hash(tuple(self._counts.items()))

    def __repr__(self) -> str:
        return f"ContextCountTable({self._counts!r})"


def validated_context_words(words: Sequence[str]) -> None:
    """Every word one folded, bounded, inline token; checked in one pass when possible."""

    if not words:
        return
    if not all(isinstance(word, str) and word for word in words):
        raise ValueError("a learned context word must be a nonempty string")
    joined = "\n".join(words)
    if (
        joined.count("\n") == len(words) - 1
        and _BULK_WORD_INVALID_RE.search(joined) is None
        and fold_word(joined) == joined
        and max(map(len, words)) <= CONTEXT_WORD_MAX_CHARS
    ):
        return
    for word in words:
        if len(word) > CONTEXT_WORD_MAX_CHARS or word.split() != [word]:
            raise ValueError(f"learned context word is not one inline token: {word!r}")
        if _BULK_WORD_INVALID_RE.search(word) is not None:
            raise ValueError(f"learned context word is not one inline token: {word!r}")
        if fold_word(word) != word:
            raise ValueError(f"learned context word must be folded: {word!r}")


def _validated_counts(value: Mapping[str, object]) -> dict[str, tuple[int, int]]:
    if not isinstance(value, Mapping):
        raise TypeError("learned context counts must be a mapping")
    validated_context_words(tuple(value))
    counts: dict[str, tuple[int, int]] = {}
    for word, pair in value.items():
        if (
            not isinstance(pair, tuple | list)
            or len(pair) != 2
            or type(pair[0]) is not int
            or type(pair[1]) is not int
            or pair[0] < 0
            or pair[1] < 0
        ):
            raise ValueError(
                f"learned context counts for {word!r} must be two non-negative integers"
            )
        if pair[0] == 0 and pair[1] == 0:
            # A stored word records presence in at least one event.
            raise ValueError(f"learned context word {word!r} has no presence")
        counts[word] = (pair[0], pair[1])
    return dict(sorted(counts.items()))


@dataclass(frozen=True)
class LearnedEvidence:
    """The learned history the formula reads; M132 supplies the real values."""

    selected: int = 0
    rejected: int = 0
    near: ContextCounts = field(default_factory=dict)
    sentence: ContextCounts = field(default_factory=dict)
    far: ContextCounts = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("selected", "rejected"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"learned evidence {name} must be a non-negative integer")
        for name in ("near", "sentence", "far"):
            counts = getattr(self, name)
            if not isinstance(counts, Mapping):
                raise TypeError(f"learned evidence {name} must be a mapping")
            if isinstance(counts, ContextCountTable):
                # Validated when the table was built; never walked twice.
                continue
            for word, pair in counts.items():
                if not isinstance(word, str) or not word:
                    raise ValueError("a learned context word must be a nonempty string")
                if (
                    not isinstance(pair, tuple)
                    or len(pair) != 2
                    or any(type(value) is not int or value < 0 for value in pair)
                ):
                    raise ValueError(
                        "a learned context count must be two non-negative integers"
                    )

    @property
    def events(self) -> int:
        return self.selected + self.rejected

    def counts_for(self, bucket: str) -> ContextCounts:
        if bucket not in {"near", "sentence", "far"}:
            raise ValueError(f"unknown context bucket: {bucket!r}")
        counts: ContextCounts = getattr(self, bucket)
        return counts


NO_LEARNED_EVIDENCE = LearnedEvidence()


@dataclass(frozen=True)
class ScoreComponents:
    """Every term of the formula, kept so evidence can explain the outcome."""

    p: float
    similarity: float
    prior: float
    context: float
    boost: float
    common_word_penalty: float
    z: float
    score: float
    # The most selected events any single word behind a positive context
    # contribution was present in. Per-word presence counts cannot be summed
    # across words, because one event records every word around it, so the
    # strongest single word is the honest lower bound on supporting events.
    context_support: int = 0
    # Catalog pairs only (M132B): the weighted log ratio of the two words'
    # counts, and those (target, heard) counts after the floor. The matcher
    # never has a frequency term, and a neutral pair has no counts.
    frequency: float = 0.0
    frequency_counts: tuple[int, int] | None = None

    @property
    def score_without_common_word_penalty(self) -> float:
        """What the candidate would have scored had every heard token not been ordinary.

        The matcher uses this to tell "the guard held it back" apart from "it
        simply was not similar enough".
        """

        if not self.common_word_penalty:
            return self.score
        return _logistic(self.z + self.common_word_penalty)


def _logistic(z: float) -> float:
    # math.exp overflows around z = -746; the logistic is flat long before that.
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exponential = math.exp(z)
    return exponential / (1.0 + exponential)


def phone_similarity_term(p: float, scoring: LexiconScoringConfig) -> float:
    """Rescale [minimum_similarity, 1] onto [-1, 1] so the midpoint sits at zero."""

    span = 1.0 - scoring.minimum_similarity
    return 2.0 * (p - scoring.minimum_similarity) / span - 1.0


def context_word_llr(
    selected: int,
    rejected: int,
    *,
    selected_events: int,
    rejected_events: int,
    smoothing: float,
) -> float:
    """One word's smoothed log-likelihood ratio; shared by scoring and bucket trimming."""

    return math.log(
        (selected + smoothing) / (selected_events + 2.0 * smoothing)
    ) - math.log((rejected + smoothing) / (rejected_events + 2.0 * smoothing))


@dataclass(frozen=True)
class ContextContribution:
    """One present context word's unweighted evidence, and whether its bucket counts it."""

    bucket: str
    word: str
    selected: int
    rejected: int
    llr: float
    counted: bool


def _bucket_weights(scoring: LexiconScoringConfig) -> dict[str, float]:
    return {
        "near": scoring.context_weight_near,
        "sentence": scoring.context_weight_sentence,
        "far": scoring.context_weight_far,
    }


def context_contributions(
    buckets: ContextBuckets,
    evidence: LearnedEvidence,
    scoring: LexiconScoringConfig,
) -> tuple[ContextContribution, ...]:
    """Every scored word's llr, marking the strongest few per bucket and sign as counted.

    One event records every word around it, so the words of one document all
    co-occur: summed without a limit, many weak far words outvoted the one near
    word (+2.1 against +0.56, M132 smoke 2026-09-25). Each bucket therefore
    counts its `context_top_words` strongest words for, and as many against.
    """

    if evidence.events == 0:
        return ()
    limit = scoring.context_top_words
    result: list[ContextContribution] = []
    for bucket, weight in _bucket_weights(scoring).items():
        if not weight:
            continue
        counts = evidence.counts_for(bucket)
        if not counts:
            continue
        present: list[tuple[str, int, int, float]] = []
        for word in buckets.words_for(bucket):
            pair = counts.get(word)
            if pair is None:
                continue
            selected, rejected = pair
            # A word seen once proves nothing; below the support floor it is
            # noise that the smoothing alone cannot bound.
            if selected + rejected < scoring.context_min_support:
                continue
            present.append((word, selected, rejected, context_word_llr(
                selected,
                rejected,
                selected_events=evidence.selected,
                rejected_events=evidence.rejected,
                smoothing=scoring.context_smoothing,
            )))
        supporting = sorted((v for v in present if v[3] > 0), key=lambda v: (-v[3], v[0]))
        opposing = sorted((v for v in present if v[3] < 0), key=lambda v: (v[3], v[0]))
        counted = {v[0] for v in supporting[:limit]} | {v[0] for v in opposing[:limit]}
        result.extend(
            ContextContribution(bucket, word, selected, rejected, llr, word in counted)
            for word, selected, rejected, llr in present
        )
    return tuple(result)


def _context_term(
    buckets: ContextBuckets,
    evidence: LearnedEvidence,
    scoring: LexiconScoringConfig,
) -> tuple[float, int]:
    """The clipped context term, and the selected events behind its positive part."""

    weights = _bucket_weights(scoring)
    total = 0.0
    support = 0
    for value in context_contributions(buckets, evidence, scoring):
        if not value.counted:
            continue
        total += weights[value.bucket] * value.llr
        if value.llr > 0:
            support = max(support, value.selected)
    return max(-scoring.context_clip, min(scoring.context_clip, total)), support


def _prior_term(evidence: LearnedEvidence, scoring: LexiconScoringConfig) -> float:
    """The smoothed log ratio of selections to rejections; 0 without history."""

    if not evidence.events:
        return 0.0
    return math.log(
        (evidence.selected + scoring.prior_smoothing)
        / (evidence.rejected + scoring.prior_smoothing)
    )


def score_candidate(
    *,
    p: float,
    boost: float = 0.0,
    heard_words: tuple[str, ...] = (),
    buckets: ContextBuckets = EMPTY_CONTEXT_BUCKETS,
    evidence: LearnedEvidence = NO_LEARNED_EVIDENCE,
    scoring: LexiconScoringConfig,
    common_words: WordList | None = None,
) -> ScoreComponents:
    """Score one candidate, returning every term the formula produced."""

    words = common_words if common_words is not None else empty_word_list()
    similarity = phone_similarity_term(p, scoring)
    # With no history both terms vanish, which is what a custom vocabulary
    # entry no correction has ever touched is supposed to score with.
    prior = _prior_term(evidence, scoring)
    context, support = _context_term(buckets, evidence, scoring)
    penalty = (
        scoring.common_word_penalty if words.covers_every_word(heard_words) else 0.0
    )
    z = scoring.similarity_weight * similarity + prior + context + boost - penalty
    return ScoreComponents(
        p=p,
        similarity=similarity,
        prior=prior,
        context=context,
        boost=boost,
        common_word_penalty=penalty,
        z=z,
        score=_logistic(z),
        context_support=support,
    )


def catalog_frequency_term(
    heard: str,
    target: str,
    frequencies: WordFrequencies | None,
    scoring: LexiconScoringConfig,
) -> tuple[float, tuple[int, int] | None]:
    """How much likelier the target is than the heard word, and the two counts behind it."""

    return frequency_term(heard, target, frequencies, scoring.catalog_frequency_weight)


def frequency_term(
    heard: str,
    target: str,
    frequencies: WordFrequencies | None,
    weight: float,
) -> tuple[float, tuple[int, int] | None]:
    """weight * ln(count(target) / count(heard)), and the counts; neutral where no count exists."""

    if frequencies is None:
        return 0.0, None
    heard_key, target_key = fold_word(heard), fold_word(target)
    # The source list splits every contraction at its apostrophe, so none has a
    # count of its own. The floor would make each one look like the rarest word
    # there is; such a pair stays neutral instead (C5).
    if "'" in heard_key or "'" in target_key:
        return 0.0, None
    # Only a single word has a count. A heard phrase (the recognized text behind
    # one visible word) would take the floor and hand its target a large,
    # meaningless boost.
    for key in (heard_key, target_key):
        words = lexical_words(key)
        if len(words) != 1 or words[0].start != 0 or words[0].end != len(key):
            return 0.0, None
    target_count, heard_count = frequencies.count(target_key), frequencies.count(heard_key)
    return (
        weight * math.log(target_count / heard_count),
        (target_count, heard_count),
    )


def score_catalog_pair(
    *, buckets: ContextBuckets, evidence: LearnedEvidence = NO_LEARNED_EVIDENCE,
    boost: float = 0.0, scoring: LexiconScoringConfig,
    frequency: float = 0.0, frequency_counts: tuple[int, int] | None = None,
) -> ScoreComponents:
    """Reviewed membership ranked by relative frequency; history contributes context only."""
    context, support = _context_term(buckets, evidence, scoring)
    z = frequency + context + boost
    return ScoreComponents(
        p=1.0, similarity=0.0, prior=0.0, context=context, boost=boost,
        common_word_penalty=0.0, z=z, score=_logistic(z), context_support=support,
        frequency=frequency, frequency_counts=frequency_counts,
    )


def sound_alike_similarity_term(similarity: float, min_similarity: float) -> float:
    """Rescale [min_similarity, 1] onto [-1, 1], as `phone_similarity_term` does for the matcher."""

    return 2.0 * (similarity - min_similarity) / (1.0 - min_similarity) - 1.0


def score_sound_alike(
    *, similarity: float, min_similarity: float, weight: float,
    buckets: ContextBuckets, evidence: LearnedEvidence = NO_LEARNED_EVIDENCE,
    boost: float = 0.0, context_weight: float = 1.0, scoring: LexiconScoringConfig,
    frequency: float = 0.0, frequency_counts: tuple[int, int] | None = None,
) -> ScoreComponents:
    """A shipped sound-alike pair (M200): sound closeness, relative frequency, scaled context.

    History adds context only, as for a catalog pair, and at `context_weight`:
    an unchosen sound-alike row still teaches, at a reduced rate (P4). `p`
    holds the similarity and `context` the scaled term.
    """
    term = sound_alike_similarity_term(similarity, min_similarity)
    context, support = _context_term(buckets, evidence, scoring)
    scaled = context_weight * context
    z = weight * term + frequency + scaled + boost
    return ScoreComponents(
        p=similarity, similarity=term, prior=0.0, context=scaled, boost=boost,
        common_word_penalty=0.0, z=z, score=_logistic(z), context_support=support,
        frequency=frequency, frequency_counts=frequency_counts,
    )


def score_close_vocabulary(
    *, similarity: float, min_similarity: float, weight: float, boost: float = 0.0,
    buckets: ContextBuckets, evidence: LearnedEvidence = NO_LEARNED_EVIDENCE,
    scoring: LexiconScoringConfig,
) -> ScoreComponents:
    """A custom vocabulary entry found by sound closeness (M200), for `correct that` only.

    The matcher's formula with the sound term rescaled from `min_similarity`
    and no common-word penalty: that penalty stops silent rewrites, and these
    rows are only ever offered, so the score ranks them and nothing else.
    """
    term = sound_alike_similarity_term(similarity, min_similarity)
    prior = _prior_term(evidence, scoring)
    context, support = _context_term(buckets, evidence, scoring)
    z = weight * term + prior + context + boost
    return ScoreComponents(
        p=similarity, similarity=term, prior=prior, context=context, boost=boost,
        common_word_penalty=0.0, z=z, score=_logistic(z), context_support=support,
    )


def _sentence_split(text: str, *, from_end: bool) -> tuple[str, str]:
    """Split `text` at the sentence boundary nearest the insertion point.

    Returns (same_sentence, further_away). `from_end` reads backwards for text
    before the caret; otherwise forwards for text after it.
    """

    if from_end:
        for index in range(len(text) - 1, -1, -1):
            if text[index] in _SENTENCE_TERMINATORS:
                return text[index + 1 :], text[: index + 1]
        return text, ""
    for index, character in enumerate(text):
        if character in _SENTENCE_TERMINATORS:
            return text[:index], text[index + 1 :]
    return text, ""


def _folded(words: tuple[Word, ...], stopwords: frozenset[str]) -> tuple[str, ...]:
    # `fold_word`, not bare casefold: recognizers differ in apostrophes, and a
    # typographic "don’t" must meet the stop list and learned counts as "don't".
    folded = (fold_word(word.text) for word in words)
    return tuple(word for word in folded if word not in stopwords)


@dataclass(frozen=True)
class ContextWords:
    """The bucket words that depend on the context, not on any one span.

    Every candidate in a segment shares these, so they are derived once and
    handed to each `context_buckets_for` call rather than re-tokenized per span.
    """

    sentence: tuple[str, ...] = ()
    far: tuple[str, ...] = ()


EMPTY_CONTEXT_WORDS = ContextWords()


def scoring_context_words(
    *,
    context: LexiconScoringContext = EMPTY_SCORING_CONTEXT,
    utterance_before: str = "",
    utterance_after: str = "",
    scoring: LexiconScoringConfig,
    stopwords: frozenset[str] = frozenset(),
) -> ContextWords:
    """Tokenize everything outside this segment once, for every candidate in it."""

    # The utterance's other segments: the matcher sees one directive segment at
    # a time, so siblings arrive as plain text.
    sentence_words = [
        *_folded(lexical_words(utterance_before), stopwords),
        *_folded(lexical_words(utterance_after), stopwords),
    ]
    same_before, earlier = _sentence_split(context.before_text, from_end=True)
    same_after, _ = _sentence_split(context.after_text, from_end=False)
    sentence_words.extend(_folded(lexical_words(same_before), stopwords))
    sentence_words.extend(_folded(lexical_words(same_after), stopwords))
    return ContextWords(
        sentence=tuple(sentence_words),
        far=_folded(lexical_words(earlier), stopwords)[-scoring.far_window_tokens :],
    )


def context_buckets_for(
    *,
    segment_words: tuple[Word, ...],
    token_start: int,
    token_end: int,
    context: LexiconScoringContext = EMPTY_SCORING_CONTEXT,
    utterance_before: str = "",
    utterance_after: str = "",
    scoring: LexiconScoringConfig,
    stopwords: frozenset[str] = frozenset(),
    context_words: ContextWords | None = None,
) -> ContextBuckets:
    """Bucket the words around one candidate's span by distance from it.

    `near` is the window inside the utterance, `sentence` is the rest of the
    utterance plus the captured text of the same sentence, and `far` reaches
    back through earlier captured sentences. The buckets are relative to *this*
    span, because one offer may correct several different spans.

    Pass `context_words` when several spans share one context; leaving it out
    derives them from the arguments, which is what M129 and M132 do where no
    matcher candidate exists.
    """

    outside = context_words
    if outside is None:
        outside = scoring_context_words(
            context=context,
            utterance_before=utterance_before,
            utterance_after=utterance_after,
            scoring=scoring,
            stopwords=stopwords,
        )
    window = scoring.near_window_tokens
    near_start = max(0, token_start - window)
    near_end = min(len(segment_words), token_end + window)
    near = _folded(
        (*segment_words[near_start:token_start], *segment_words[token_end:near_end]),
        stopwords,
    )
    rest_of_segment = (
        *segment_words[:near_start],
        *segment_words[near_end:],
    )
    return ContextBuckets(
        near=near,
        sentence=(*_folded(rest_of_segment, stopwords), *outside.sentence),
        far=outside.far,
    )


__all__ = [
    "CONTEXT_WORD_MAX_CHARS",
    "EMPTY_CONTEXT_BUCKETS",
    "EMPTY_CONTEXT_WORDS",
    "EMPTY_SCORING_CONTEXT",
    "LEXICON_CONTEXT_MAX_CHARS",
    "LEXICON_CONTEXT_SOURCES",
    "LEXICON_COUNTING_RULES",
    "NO_LEARNED_EVIDENCE",
    "ContextBuckets",
    "ContextContribution",
    "ContextCountTable",
    "ContextCounts",
    "ContextWords",
    "LearnedEvidence",
    "LexiconContextSource",
    "LexiconScoringContext",
    "ScoreComponents",
    "catalog_frequency_term",
    "context_buckets_for",
    "context_contributions",
    "context_word_llr",
    "frequency_term",
    "phone_similarity_term",
    "score_candidate",
    "score_catalog_pair",
    "score_close_vocabulary",
    "score_sound_alike",
    "scoring_context_words",
    "sound_alike_similarity_term",
    "validated_context_words",
]
