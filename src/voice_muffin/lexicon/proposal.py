# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""The lexicon proposal: phonetic candidates for one plan, before rendering.

Settled decision 2 keeps the renderer pure. Phonetic matching needs the native
pronunciation service, its cache, and its failure latch, so it runs here,
between `TextPlanCompiler.compile` and `TextRenderer.render`, and the renderer
receives the immutable result as input. On the dictation path the proposer
runs only on the proposal worker, under `proposal_deadline_ms`; developer tools
call it synchronously.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING, Literal, TypeAlias

from voice_muffin.lexicon.matcher import (
    LexiconIndex,
    LexiconSegmentMatches,
    build_lexicon_index,
    build_span_matches,
    compatible_index,
    score_span_matches,
    span_words,
)
from voice_muffin.lexicon.model import LearnedMatchEntry, LexiconSnapshot
from voice_muffin.lexicon.scoring import LexiconContextSource, LexiconScoringContext
from voice_muffin.phonetics.pronunciation import Phones, PronunciationService

if TYPE_CHECKING:
    from voice_muffin.core.config import LexiconConfig
    from voice_muffin.lexicon.common_words import WordList
    from voice_muffin.lexicon.sound_alikes import SoundAlikes
    from voice_muffin.transcription.model import TextPlan

# `ok` is the only status that carries candidates. Every other status means
# the phonetic pass was skipped and rendering proceeds without it.
LexiconProposalStatus: TypeAlias = Literal[
    "ok",
    "disabled",
    "empty",
    "provider_unavailable",
    "deadline_exceeded",
    "worker_busy",
    "worker_stalled",
    "store_invalid",
]
LEXICON_PROPOSAL_STATUSES: frozenset[str] = frozenset(
    {
        "ok",
        "disabled",
        "empty",
        "provider_unavailable",
        "deadline_exceeded",
        "worker_busy",
        "worker_stalled",
        "store_invalid",
    }
)


def lexicon_intrinsic_digest(text: str) -> str:
    """The identity a render checks its proposal's plan text against."""

    encoded = text.encode("utf-8", errors="surrogatepass")
    return sha256(b"voice-muffin.lexicon.intrinsic.v1\0" + encoded).hexdigest()


@dataclass(frozen=True)
class LexiconProposal:
    """Phonetic candidates for one plan, scored under one scoring context.

    Candidates are in raw-segment coordinates, one `LexiconSegmentMatches` per
    plan segment. Immutable, so a render basis retains it by reference and a
    replay reads exactly what the render read. `proposal_id` names the worker
    submission, which is shared by the primary and continuity-fallback
    proposals it produced.
    """

    proposal_id: str
    lexicon_generation: str
    scoring_context: LexiconScoringContext
    intrinsic_digest: str
    status: LexiconProposalStatus
    segments: tuple[LexiconSegmentMatches, ...] = ()
    elapsed_ms: float = 0.0
    phones_identity: str = ""
    # Why a skipped pass was skipped, in exact words (for example the
    # provider's own error), for diagnostics only.
    detail: str = ""

    def __post_init__(self) -> None:
        for name in ("proposal_id", "intrinsic_digest"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"lexicon proposal {name} must be a nonempty string")
        for name in ("lexicon_generation", "phones_identity", "detail"):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"lexicon proposal {name} must be a string")
        if not isinstance(self.scoring_context, LexiconScoringContext):
            raise TypeError("lexicon proposal scoring context is invalid")
        if self.status not in LEXICON_PROPOSAL_STATUSES:
            raise ValueError(f"unknown lexicon proposal status: {self.status!r}")
        if not isinstance(self.segments, tuple) or not all(
            isinstance(value, LexiconSegmentMatches) for value in self.segments
        ):
            raise TypeError("lexicon proposal segments must be a typed tuple")
        # A skipped pass must not smuggle candidates into a render.
        if self.status != "ok" and self.segments:
            raise ValueError("only an ok lexicon proposal may carry candidates")
        if (
            isinstance(self.elapsed_ms, bool)
            or not isinstance(self.elapsed_ms, int | float)
            or not math.isfinite(self.elapsed_ms)
            or self.elapsed_ms < 0
        ):
            raise ValueError("lexicon proposal elapsed_ms must be non-negative")
        object.__setattr__(self, "elapsed_ms", float(self.elapsed_ms))

    @property
    def context_source(self) -> LexiconContextSource:
        return self.scoring_context.source

    @property
    def is_ok(self) -> bool:
        return self.status == "ok"


def skipped_proposal(
    status: LexiconProposalStatus,
    *,
    proposal_id: str,
    intrinsic_text: str,
    scoring_context: LexiconScoringContext,
    lexicon_generation: str = "",
    elapsed_ms: float = 0.0,
    detail: str = "",
) -> LexiconProposal:
    """A proposal that records why the phonetic pass did not run."""

    if status == "ok":
        raise ValueError("a skipped lexicon proposal cannot be ok")
    return LexiconProposal(
        proposal_id=proposal_id,
        lexicon_generation=lexicon_generation,
        scoring_context=scoring_context,
        intrinsic_digest=lexicon_intrinsic_digest(intrinsic_text),
        status=status,
        elapsed_ms=elapsed_ms,
        detail=detail,
    )


def plan_segment_spans(plan: TextPlan) -> tuple[tuple[int, int], ...]:
    """The raw-segment character spans a proposal's segments correspond to."""

    spans = tuple(segment.character_span for segment in plan.segments)
    return spans or ((0, len(plan.intrinsic_text)),)


class LexiconProposer:
    """Pure: a plan, a snapshot, and scoring contexts in; proposals out.

    Pronunciation and phone similarity are independent of the scoring context,
    so they run once and only the formula runs per context: the continuity
    fallback's second context costs a fraction of a millisecond (M127).
    """

    def __init__(
        self,
        config: LexiconConfig,
        *,
        common_words: WordList | None = None,
        stopwords: frozenset[str] = frozenset(),
        learned: Sequence[LearnedMatchEntry] = (),
        clock: Callable[[], float] = time.monotonic,
        sound_alikes: SoundAlikes | None = None,
    ) -> None:
        self._config = config
        # Never matched here: held so the warm start can parse it ahead of
        # the first `correct that` (M200).
        self._sound_alikes = sound_alikes
        self._common_words = common_words
        # The explicit stop set (`WordList.words`), never the common-word list's
        # derived morphology: every producer of context buckets must agree.
        self._stopwords = frozenset(stopwords)
        # Learned entries come from each request's captured snapshot (M132).
        # This is a fixture seam only, empty in the runtime: extra entries
        # appended to every snapshot's own, fixed for this proposer, so the
        # index memo still keys on the snapshot generation alone.
        self._fixture_learned = tuple(learned)
        self._clock = clock
        # One-entry memos held as a single pair each, so a reader never sees
        # one key beside another's index.
        self._index_memo: tuple[str, LexiconIndex] | None = None
        # `correct that`'s stale-phone-filtered index, keyed on (generation,
        # provider identity). Filled only on the proposal worker; the consumer
        # thread reads it and never writes it.
        self._correction_memo: tuple[tuple[str, str], LexiconIndex] | None = None

    @property
    def config(self) -> LexiconConfig:
        return self._config

    @property
    def stopwords(self) -> frozenset[str]:
        return self._stopwords

    @property
    def sound_alikes(self) -> SoundAlikes | None:
        return self._sound_alikes

    def learned_for(self, snapshot: LexiconSnapshot) -> tuple[LearnedMatchEntry, ...]:
        """The learned entries one request matches with: the snapshot's own."""

        if not self._fixture_learned:
            return snapshot.learned
        return (*snapshot.learned, *self._fixture_learned)

    def short_circuit(
        self,
        snapshot: LexiconSnapshot,
    ) -> tuple[LexiconProposalStatus, str] | None:
        """The status and detail decidable from the snapshot alone, if any.

        Shared with the proposal worker, which answers these without its
        thread, so an empty or unusable lexicon costs dictation nothing.
        """

        if not self._config.enabled:
            return "disabled", ""
        vocabulary_error = snapshot.load_error("vocabulary")
        if vocabulary_error is not None:
            return "store_invalid", vocabulary_error.message
        # Only a homophone or variant learned entry that is a matcher route is
        # a target of its own; a linked one without its vocabulary entry is an
        # orphan the index drops, and a never-selected one is evidence only.
        if not snapshot.vocabulary and not any(
            entry.kind != "vocabulary" and entry.is_route
            for entry in self.learned_for(snapshot)
        ):
            return "empty", ""
        return None

    def index_for(self, snapshot: LexiconSnapshot) -> LexiconIndex:
        """Build the match index once per lexicon generation."""

        key = snapshot.generation.value
        memo = self._index_memo
        if memo is not None and memo[0] == key:
            return memo[1]
        index = build_lexicon_index(snapshot, self.learned_for(snapshot))
        self._index_memo = (key, index)
        return index

    def correction_index(
        self,
        snapshot: LexiconSnapshot,
        identity: str,
    ) -> LexiconIndex | None:
        """The memoized `correct that` index for exactly this snapshot and identity.

        Read-only, for the consumer thread; a miss means the engine builds one
        synchronously, exactly as it did before the memo existed.
        """

        memo = self._correction_memo
        if identity and memo is not None and memo[0] == (snapshot.generation.value, identity):
            return memo[1]
        return None

    def fill_correction_index(self, snapshot: LexiconSnapshot, identity: str) -> LexiconIndex:
        """Build the memo on the proposal worker, after the provider identity settled."""

        index = compatible_index(
            snapshot,
            self.learned_for(snapshot),
            identity,
            current=self.index_for(snapshot),
        )
        self._correction_memo = ((snapshot.generation.value, identity), index)
        return index

    def propose(
        self,
        plan: TextPlan,
        snapshot: LexiconSnapshot,
        scoring_contexts: Sequence[LexiconScoringContext],
        *,
        service: PronunciationService | None,
        proposal_id: str,
    ) -> tuple[LexiconProposal, ...]:
        """Return one proposal per scoring context, in the order given."""

        started = self._clock()
        contexts = tuple(scoring_contexts)
        if not contexts or not all(
            isinstance(value, LexiconScoringContext) for value in contexts
        ):
            raise ValueError("a lexicon proposal needs at least one scoring context")
        text = plan.intrinsic_text
        generation = snapshot.generation.value

        def skipped(status: LexiconProposalStatus, detail: str = "") -> tuple[LexiconProposal, ...]:
            elapsed = max(0.0, (self._clock() - started) * 1000.0)
            # Any non-ok status applies to every context of the request.
            return tuple(
                skipped_proposal(
                    status,
                    proposal_id=proposal_id,
                    intrinsic_text=text,
                    scoring_context=context,
                    lexicon_generation=generation,
                    elapsed_ms=elapsed,
                    detail=detail,
                )
                for context in contexts
            )

        early = self.short_circuit(snapshot)
        if early is not None:
            return skipped(*early)
        try:
            index = self.index_for(snapshot)
        except ValueError as exc:
            # The store loaded but cannot be indexed (the interned phone bound).
            return skipped("store_invalid", f"{type(exc).__name__}: {exc}")
        if index.is_empty:
            return skipped("empty")

        segments = tuple(
            (start, end, text[start:end]) for start, end in plan_segment_spans(plan)
        )
        phones: dict[str, Phones] = {}
        identity = ""
        degraded = ""
        # Exact spellings need no phones, so an index with nothing to compare
        # phonetically never waits on, or fails with, the native provider.
        if index.pronunciation_strings:
            spoken = tuple(
                dict.fromkeys(
                    word.text.casefold()
                    for _, _, segment_text in segments
                    for word in span_words(segment_text)
                )
            )
            if spoken:
                if service is None:
                    degraded = "no pronunciation service"
                else:
                    try:
                        # One batched call: every uncached word of the utterance.
                        pronounced = service.pronounce(spoken)
                    except RuntimeError as exc:
                        degraded = str(exc)
                    else:
                        phones = dict(zip(spoken, pronounced, strict=True))
                        identity = service.provider.identity
                if degraded and not index.by_core:
                    return skipped("provider_unavailable", degraded)

        matches = tuple(
            build_span_matches(segment_text, index, phones, config=self._config)
            for _, _, segment_text in segments
        )
        scored = tuple(
            tuple(
                score_span_matches(
                    segment_matches,
                    segment_text,
                    context=context,
                    # The matcher sees one directive segment at a time; its
                    # siblings are the rest of the utterance for the buckets.
                    utterance_before=text[:start],
                    utterance_after=text[end:],
                    config=self._config,
                    common_words=self._common_words,
                    phones_identity=identity,
                    stopwords=self._stopwords,
                )
                for (start, end, segment_text), segment_matches in zip(
                    segments, matches, strict=True
                )
            )
            for context in contexts
        )
        # Without phones only exact spellings can match. Unrelated phonetic
        # entries must not cost an unpronounced exact entry its match, but a
        # pass that found nothing still reports the provider failure.
        if degraded and not any(
            segment.candidates for variant in scored for segment in variant
        ):
            return skipped("provider_unavailable", degraded)
        elapsed = max(0.0, (self._clock() - started) * 1000.0)
        digest = lexicon_intrinsic_digest(text)
        return tuple(
            LexiconProposal(
                proposal_id=proposal_id,
                lexicon_generation=generation,
                scoring_context=context,
                intrinsic_digest=digest,
                status="ok",
                segments=segment_matches,
                elapsed_ms=elapsed,
                phones_identity=identity,
                detail=f"exact_only: {degraded}" if degraded else "",
            )
            for context, segment_matches in zip(contexts, scored, strict=True)
        )


__all__ = [
    "LEXICON_PROPOSAL_STATUSES",
    "LexiconProposal",
    "LexiconProposalStatus",
    "LexiconProposer",
    "lexicon_intrinsic_digest",
    "plan_segment_spans",
    "skipped_proposal",
]
