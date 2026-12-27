# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Pure, deterministic one-edit correction alternatives for M129."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import TYPE_CHECKING, Literal, Protocol

from voice_muffin.core.config import LexiconConfig
from voice_muffin.core.grid import GRID_ALPHABET
from voice_muffin.lexicon.common_words import WordList, fold_word
from voice_muffin.lexicon.correction_replay import (
    changed_effect,
    extract_edit,
    intrinsic_text,
    overlapping_suppression,
    undo_units,
)
from voice_muffin.lexicon.learning import LearningIdentity
from voice_muffin.lexicon.matcher import (
    LexiconCandidate,
    LexiconIndex,
    MatchPronunciation,
    SpanMatch,
    build_close_span_matches,
    build_span_matches,
    compatible_index,
    score_close_span_matches,
    score_span_matches,
    spelling_key,
)
from voice_muffin.lexicon.model import (
    LearnedCorrectionKind,
    LearnedMatchEntry,
    LexiconSnapshot,
)
from voice_muffin.lexicon.pronunciation_prep import PreparedPronunciations, PronunciationStatus
from voice_muffin.lexicon.scoring import (
    NO_LEARNED_EVIDENCE,
    ContextBuckets,
    LexiconScoringContext,
    ScoreComponents,
    catalog_frequency_term,
    context_buckets_for,
    frequency_term,
    score_catalog_pair,
    score_sound_alike,
)
from voice_muffin.lexicon.sound_alikes import SoundAlikes, SoundAlikesLoadError
from voice_muffin.lexicon.word_frequencies import WordFrequencies
from voice_muffin.phonetics.matching import Word, lexical_words
from voice_muffin.runtime.last_dictation import (
    LastDictationLexiconEvidence,
    is_tappable_record_text,
)
from voice_muffin.transcription.homophones import HomophoneCatalog
from voice_muffin.transcription.model import (
    REPLAY_MAX_PROBES,
    AddedLexiconDecision,
    RawRangeProbe,
    RenderBasis,
    RenderReplay,
)
from voice_muffin.transcription.renderer import replay_render

if TYPE_CHECKING:
    from voice_muffin.phonetics.sound_distance import PhoneDistances
    from voice_muffin.recognition.casing import CasingLexicon

CandidateKind = Literal["undo", "vocabulary", "learned", "homophone", "variant", "sound_alike"]
# Rows built from the reviewed catalog rather than found by the matcher. Its
# scoring uses (the catalog formula, bar and score base) mean exactly that.
CATALOG_KINDS: frozenset[str] = frozenset({"homophone", "variant"})
# Rows built from any shipped pair, reviewed or generated (M200): the uses
# that hold for every such row (duplicate routes, the overlap exemption, the
# authored-capital rule).
PAIR_KINDS: frozenset[str] = CATALOG_KINDS | {"sound_alike"}
# Learned pair history by (kind, heard key, replacement key).
_PairHistory = dict[tuple[str, str, str], LearnedMatchEntry]


class CorrectionReplay(Protocol):
    def __call__(
        self, basis: RenderBasis, suppressed: frozenset[str] = frozenset(),
        added: Sequence[AddedLexiconDecision] = (), *,
        probes: tuple[RawRangeProbe, ...] = (),
    ) -> RenderReplay: ...


@dataclass(frozen=True)
class CorrectionCandidate:
    kind: CandidateKind
    final_span: tuple[int, int]
    expected_visible: str
    applied_text: str
    resulting_text: str
    resulting_span: tuple[int, int]
    applied_text_source: Literal["replay", "case_pattern"]
    score: float
    components: ScoreComponents | None
    source_id: str
    learning: tuple[LearningIdentity, ...] = ()
    suppressed: tuple[str, ...] = ()
    undo_unit_kind: str | None = None
    score_base: str = "matcher"


@dataclass(frozen=True)
class CorrectionExclusion:
    reason: str
    kind: CandidateKind | None = None
    source_id: str = ""
    final_span: tuple[int, int] | None = None
    # What the source id cannot say: a catalog id is a hash, so the cutoff
    # names the exact pair and score it dropped.
    detail: str = ""


@dataclass(frozen=True)
class CorrectionColumn:
    """One contested stretch of the text and the rows listed above it (M132D)."""

    span: tuple[int, int]  # into the engine text, after re-forming
    text: str  # the engine text over `span`
    rows: tuple[int, ...]  # indices into `CorrectionCandidates.candidates`, best first


@dataclass(frozen=True)
class CorrectionCandidates:
    candidates: tuple[CorrectionCandidate, ...]
    exclusions: tuple[CorrectionExclusion, ...]
    pronunciation_status: PronunciationStatus
    replay_count: int
    view: Literal["flat", "column"] = "flat"
    # Column view only: the columns left to right, `candidates` in column
    # order, and one Grid symbol per candidate. The flat list has neither;
    # its numbers are assigned by the session.
    columns: tuple[CorrectionColumn, ...] = ()
    labels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.view == "flat":
            if self.columns or self.labels:
                raise ValueError("a flat correction list has no columns or labels")
            return
        if len(self.labels) != len(self.candidates) or len(set(self.labels)) != len(self.labels):
            raise ValueError("the column view needs one distinct label per candidate")
        if [index for column in self.columns for index in column.rows] != list(range(len(self.candidates))):
            raise ValueError("columns must list every candidate once, in column order")
        if any(left.span[1] > right.span[0] for left, right in pairwise(self.columns)):
            raise ValueError("columns must be disjoint and ordered left to right")
        for column in self.columns:
            a, b = column.span
            if len(column.text) != b - a or not all(
                a <= self.candidates[index].final_span[0] <= self.candidates[index].final_span[1] <= b
                for index in column.rows
            ):
                raise ValueError("a column must cover its text and every row's span")


@dataclass(frozen=True)
class _Offer:
    candidate: LexiconCandidate
    final_span: tuple[int, int]
    segment_index: int | None = None


def _identity(candidate: LexiconCandidate, segment: int | None) -> LearningIdentity:
    vocabulary = candidate.entry_source == "vocabulary"
    return LearningIdentity(
        # The exact spelling is kept either way; the canonical key folds it.
        # Without retained evidence it is document text, and labelled so.
        candidate.heard,
        candidate.heard_phones, candidate.phones_identity,
        "vocabulary" if vocabulary else _pair_learning_kind(candidate),
        candidate.entry_id if vocabulary else spelling_key(candidate.written),
        candidate.written, (candidate.start, candidate.end), candidate.context, segment,
        "recognition" if segment is not None else "observed",
    )


def _pair_learning_kind(candidate: LexiconCandidate) -> LearnedCorrectionKind:
    """What choosing a homophone, variant, sound-alike or learned-pair row teaches."""
    # A shipped sound-alike, or a route a chosen one became, teaches its own
    # kind (M200 P3): it is neither a reviewed homophone nor a spelling.
    if candidate.learned_kind == "sound_alike":
        return "sound_alike"
    if candidate.learned_kind != "variant":
        return "homophone"
    # A spelling preference is one learned pair. Another spelling reached
    # through that pair's phones ("chilly" via chili -> chilli) is a different
    # word: choosing it learns a homophone of its own, under the context rule.
    if (candidate.entry_source == "learned"
            and spelling_key(candidate.heard) != spelling_key(candidate.matched_spelling)):
        return "homophone"
    return "variant"


def _recognized_pair_kind(
    row_kind: str, heard: str, written: str, homophones: HomophoneCatalog,
) -> LearnedCorrectionKind:
    """What a catalog row teaches once its recognized text is known."""
    # The row was found from the visible word. An exact mapping normally
    # differs from it by casing alone; should the recognized text ever be
    # another word, the choice must not teach a context-free spelling
    # preference, so only a reviewed variant pair keeps the variant kind.
    if row_kind == "variant" and homophones.pair_kind(heard, written) == "variant":
        return "variant"
    return "homophone"


def _pair_history(learned: Sequence[LearnedMatchEntry]) -> _PairHistory:
    """Homophone and variant evidence, each under its own kind so the two never mix."""
    return {(entry.kind, spelling_key(entry.heard), spelling_key(entry.replacement)): entry
            for entry in sorted(learned, key=lambda value: value.id) if entry.kind != "vocabulary"}


def _pair_components(
    heard: str, target: str, entry: LearnedMatchEntry | None, buckets: ContextBuckets,
    config: LexiconConfig, frequencies: WordFrequencies | None,
) -> ScoreComponents:
    """Score one catalog pair: relative frequency, plus the pair's own context and boost."""
    term, counts = catalog_frequency_term(heard, target, frequencies, config.scoring)
    return score_catalog_pair(
        buckets=buckets, evidence=entry.evidence if entry else NO_LEARNED_EVIDENCE,
        boost=entry.override_boost if entry else 0.0, scoring=config.scoring,
        frequency=term, frequency_counts=counts,
    )


def case_pattern(visible: str, written: str, capitalization: str = "normal") -> str:
    """Fallback preserves authored casing unless the visible text has a clear pattern."""
    if capitalization == "literal":
        return written
    cased = [c for c in visible if c.lower() != c.upper()]
    if len(cased) >= 2 and all(c.isupper() for c in cased):
        return written.upper()
    if cased and cased[0].isupper() and all(c.islower() for c in cased[1:]):
        for index, char in enumerate(written):
            if char.lower() != char.upper():
                return written[:index] + char.upper() + written[index + 1:]
    return written


def _starts_sentence(text: str, start: int) -> bool:
    """Whether a word at `start` opens the text or a sentence."""
    before = text[:start].rstrip(" \t\"'“‘([{")
    return not before or before[-1] in ".!?…"


def _is_authored_spelling(
    visible: str, homophones: HomophoneCatalog, casing: CasingLexicon | None = None,
) -> bool:
    """Whether the visible word is exactly its catalog member's or casing lexicon's spelling, capitals included."""
    plain = visible.replace("’", "'")
    authored = homophones.authored(visible)
    if authored is not None and authored.replace("’", "'") == plain:
        return True
    # The casing lexicon writes "I've" and "Monday" with their capitals
    # anywhere (M200), so those capitals say nothing about position either.
    display = casing.entries.get(fold_word(visible)) if casing is not None else None
    return display is not None and display != display.casefold() and display == plain


@dataclass(frozen=True)
class _HeardWord:
    """One word a shipped sound-alike may replace: where it shows, and what was heard there."""

    final_span: tuple[int, int]
    heard: str
    # In the word's own text: the raw segment on the record path, else the visible text.
    start: int
    end: int
    token_start: int
    words: tuple[Word, ...]
    segment_index: int | None = None
    utterance_before: str = ""
    utterance_after: str = ""


def _sound_alike_offers(
    heard_words: Sequence[_HeardWord], *, sound_alikes: SoundAlikes, homophones: HomophoneCatalog,
    history: _PairHistory, context: LexiconScoringContext, config: LexiconConfig,
    pronunciations: PreparedPronunciations, stopwords: frozenset[str],
    frequencies: WordFrequencies | None, casing: CasingLexicon | None,
) -> tuple[_Offer, ...]:
    """Shipped sound-alike rows (M200): looked up by heard spelling, ranked by sound, frequency and context."""
    settings = config.sound_alikes
    floor = sound_alikes.header.min_similarity
    offers: list[_Offer] = []
    for item in heard_words:
        alikes = sound_alikes.lookup(item.heard)
        if not alikes:
            continue
        buckets = context_buckets_for(
            segment_words=item.words, token_start=item.token_start, token_end=item.token_start + 1,
            context=context, utterance_before=item.utterance_before,
            utterance_after=item.utterance_after, scoring=config.scoring, stopwords=stopwords,
        )
        phones = pronunciations.phones.get(item.heard.casefold(), ())
        for alike in alikes:
            target = alike.target
            # A reviewed pair keeps its catalog row and its own learning kind.
            if homophones.pair_kind(item.heard, target) is not None:
                continue
            entry = history.get(("sound_alike", spelling_key(item.heard), spelling_key(target)))
            if entry is not None and entry.override_disabled:
                continue
            frequency, counts = frequency_term(item.heard, target, frequencies, settings.frequency_weight)
            components = score_sound_alike(
                similarity=alike.similarity, min_similarity=floor, weight=settings.weight,
                buckets=buckets, evidence=entry.evidence if entry else NO_LEARNED_EVIDENCE,
                boost=entry.override_boost if entry else 0.0,
                context_weight=settings.context_weight, scoring=config.scoring,
                frequency=frequency, frequency_counts=counts,
            )
            # The file is folded; the display spelling is the casing lexicon's,
            # read now so the user's own casing entries count ("I've", not "i've").
            written = (casing.display_form(target) if casing is not None else None) or target
            offers.append(_Offer(LexiconCandidate(
                item.start, item.end, item.token_start, item.token_start + 1, item.heard, phones,
                pronunciations.identity if phones else "", "sound_alike",
                sound_alikes.target_id(target), entry.id if entry else None, "sound_alike",
                written, "normal", "policy", "policy", written, "sound_alike", (), alike.similarity,
                components, buckets, "near_miss",
            ), item.final_span, item.segment_index))
    return tuple(offers)


def _record_heard_words(
    text: str, evidence: LastDictationLexiconEvidence,
    mapped: dict[RawRangeProbe, tuple[int, int]],
) -> dict[tuple[int, int], _HeardWord]:
    """Visible word spans proven to show exactly one recognized word, by the check replay."""
    plan = evidence.render_basis.request.plan
    raw_text = evidence.raw_intrinsic_text
    visible = {(word.start, word.end) for word in lexical_words(text)}
    result: dict[tuple[int, int], _HeardWord] = {}
    for segment, part in enumerate(plan.segments):
        start, end = part.character_span
        raw = raw_text[start:end]
        words = lexical_words(raw)
        for index, word in enumerate(words):
            span = mapped.get(RawRangeProbe(segment, (word.start, word.end)))
            if span is not None and span in visible:
                result[span] = _HeardWord(
                    span, word.text, word.start, word.end, index, words, segment,
                    raw_text[:start], raw_text[end:],
                )
    return result


def _catalog_candidates(
    text: str, *, homophones: HomophoneCatalog, history: _PairHistory,
    context: LexiconScoringContext, config: LexiconConfig, pronunciations: PreparedPronunciations,
    stopwords: frozenset[str], frequencies: WordFrequencies | None,
) -> tuple[LexiconCandidate, ...]:
    """Offer reviewed membership with heard/target controls, ranked by frequency and context."""
    words = lexical_words(text)
    result: list[LexiconCandidate] = []
    for index, word in enumerate(words):
        heard = word.text.casefold()
        # The catalog is keyed on the folded word, so a typographic apostrophe
        # in the text ("they’re") still finds its set.
        key = fold_word(word.text)
        spellings = tuple(target for target in homophones.variant_lookup.get(key, ())
                          if fold_word(target) != key)
        own = {fold_word(target) for target in spellings}
        # A pair in one variant group is a spelling preference, even when the
        # two words also share a homophone set: it gets its variant row only.
        # Skipped here, not left to the duplicate pass, which would keep the
        # homophone row and let the choice learn under the wrong kind.
        others = tuple(target for target in homophones.lookup.get(key, ())
                       if fold_word(target) != key and fold_word(target) not in own)
        pairs: tuple[tuple[Literal["homophone", "variant"], str], ...] = (
            *(("variant", target) for target in spellings),
            *(("homophone", target) for target in others),
        )
        for kind, target in pairs:
            # Looked up under the row's own kind: homophone evidence never
            # feeds a variant row, nor the reverse.
            entry = history.get((kind, spelling_key(heard), spelling_key(target)))
            if entry is not None and entry.override_disabled:
                continue
            buckets = context_buckets_for(segment_words=words, token_start=index, token_end=index + 1,
                                          context=context, scoring=config.scoring, stopwords=stopwords)
            components = _pair_components(heard, target, entry, buckets, config, frequencies)
            phones = pronunciations.phones.get(heard, ())
            target_id = (homophones.variant_target_id(target) if kind == "variant"
                         else homophones.target_id(target))
            # Lookups fold case; the candidate keeps the exact observed spelling
            # (M132), and the learned key folds it again.
            result.append(LexiconCandidate(
                word.start, word.end, index, index + 1, word.text, phones,
                pronunciations.identity if phones else "", kind, target_id,
                entry.id if entry else None, kind, target, "normal", "policy", "policy",
                target, "catalog", (), 1.0, components, buckets, "near_miss",
            ))
    return tuple(result)


def _retained_offers(
    evidence: LastDictationLexiconEvidence, index: LexiconIndex, config: LexiconConfig,
    common_words: WordList, stopwords: frozenset[str],
) -> tuple[_Offer, ...]:
    """Re-resolve stable targets and rescore retained matches without needing fresh phones."""
    targets = {(target.entry_source, target.entry_id): target for target in index.targets}
    offers: list[_Offer] = []
    plan = evidence.render_basis.request.plan
    for retained in evidence.near_misses:
        old = retained.candidate
        target = targets.get((old.entry_source, old.entry_id))
        if target is None or retained.final_span is None or not retained.is_offered:
            continue
        a, b = retained.final_span
        if evidence.final_intrinsic_text[a:b] != retained.expected_visible:
            # A retained mapping is binding evidence, never a hint to search elsewhere.
            continue
        start, end = plan.segments[retained.segment_index].character_span
        raw = plan.intrinsic_text[start:end]
        match = SpanMatch(old.token_start, old.token_end, old.start, old.end, old.heard,
                          tuple(word.text.casefold() for word in lexical_words(old.heard)), old.heard_phones,
                          target, MatchPronunciation(old.matched_phones, "", old.matched_spelling,
                                                     old.matched_source, old.learned_id), old.p,
                          spelling_key(old.heard) == spelling_key(old.matched_spelling))
        scored = score_span_matches((match,), raw, context=evidence.scoring_context,
                                    utterance_before=plan.intrinsic_text[:start],
                                    utterance_after=plan.intrinsic_text[end:], config=config,
                                    common_words=common_words, phones_identity=old.phones_identity,
                                    stopwords=stopwords)
        for candidate in scored.candidates:
            if candidate.is_applied or candidate.is_offered:
                offers.append(_Offer(candidate, retained.final_span, retained.segment_index))
    return tuple(offers)


def build_correction_candidates(
    text: str, *, evidence: LastDictationLexiconEvidence | None = None,
    snapshot: LexiconSnapshot, learned: Sequence[LearnedMatchEntry] | None = None,
    context: LexiconScoringContext, pronunciations: PreparedPronunciations,
    homophones: HomophoneCatalog, config: LexiconConfig, common_words: WordList,
    frequencies: WordFrequencies | None = None,
    stopwords: frozenset[str] = frozenset(),
    replay: CorrectionReplay | None = None,
    index: LexiconIndex | None = None,
    sound_alikes: SoundAlikes | None = None,
    casing: CasingLexicon | None = None,
    phone_distances: PhoneDistances | None = None,
) -> CorrectionCandidates:
    """Enumerate, replay within the shared budget, then rank exact one-edit alternatives.

    `learned` defaults to the snapshot's own entries. `index` is the proposal
    worker's memoized `compatible_index` for this snapshot and identity; when
    absent it is built here, synchronously, exactly as before M132.
    `frequencies` ranks catalog pairs; without it every pair scores alike.
    `sound_alikes` is the shipped sound-alike source and `casing` its display
    spelling (M200); without the first there are no sound-alike rows.
    `phone_distances` enables the close-vocabulary pass, which also needs
    prepared phones.
    """
    exclusions: list[CorrectionExclusion] = []
    settings = config.sound_alikes
    shipped: SoundAlikes | None = None
    if settings.enabled:
        if sound_alikes is None:
            exclusions.append(CorrectionExclusion(
                "sound_alikes_unavailable", "sound_alike", detail="no sound-alike list for this locale"))
        else:
            try:
                sound_alikes.load()
                shipped = sound_alikes
            except SoundAlikesLoadError as exc:
                exclusions.append(CorrectionExclusion("sound_alikes_unavailable", "sound_alike", detail=str(exc)))
        if phone_distances is None:
            exclusions.append(CorrectionExclusion(
                "sound_alikes_unavailable", "vocabulary", detail="no phone-distance table for this locale"))
    # Close custom vocabulary (M200): vocabulary rows found by sound
    # closeness. Like vocabulary matching, it is skipped without phones.
    close_table = (phone_distances if settings.enabled and pronunciations.status == "ok"
                   else None)
    # P1: a narrow target (a selected word or two) gets a deep column of
    # sound-alikes; a wider one a few in all, the best by score.
    narrow = len(lexical_words(text)) <= settings.narrow_max_words
    built: list[CorrectionCandidate] = []
    replays = 0
    undo_replays = 0
    column_view = config.chooser.column_view
    replay_call = replay if replay is not None else replay_render
    if evidence is not None and evidence.final_intrinsic_text != text:
        exclusions.append(CorrectionExclusion("evidence_text_mismatch"))
        evidence = None
    learned = snapshot.learned if learned is None else tuple(learned)
    history = _pair_history(learned)
    if index is None:
        index = compatible_index(snapshot, learned, pronunciations.identity)
    active_context = evidence.scoring_context if evidence is not None else context
    # The user has just said the text is wrong, so the chooser lists weaker
    # matches than dictation keeps: one wrong phone in a word under nine phones
    # scores below `offer_threshold`. Dictation retention keeps that threshold.
    chooser = replace(config, scoring=replace(
        config.scoring,
        offer_threshold=min(config.scoring.offer_threshold, config.chooser.min_match_score),
    ))
    # Prepare raw matches before the check so every useful probe travels in that one replay.
    raw_matches: list[tuple[int, LexiconCandidate]] = []
    probes: set[RawRangeProbe] = set()
    if evidence is not None:
        plan = evidence.render_basis.request.plan
        for segment, part in enumerate(plan.segments):
            start, end = part.character_span
            raw = plan.intrinsic_text[start:end]
            words = lexical_words(raw)
            # Catalog routes need words; learned phrase probes are added only when matched.
            probes.update(RawRangeProbe(segment, (word.start, word.end)) for word in words)
            matches = score_span_matches(
                build_span_matches(raw, index, pronunciations.phones, config=config), raw,
                context=active_context, utterance_before=plan.intrinsic_text[:start],
                utterance_after=plan.intrinsic_text[end:], config=chooser, common_words=common_words,
                phones_identity=pronunciations.identity, stopwords=stopwords,
            )
            for candidate in matches.candidates:
                if not (candidate.is_applied or candidate.is_offered):
                    continue
                learned_route = candidate.entry_source == "learned" or candidate.matched_source == "learned"
                # Dictation retained vocabulary matches from `offer_threshold` up;
                # the chooser band below it exists only here, on recognized text.
                chooser_band = (candidate.entry_source == "vocabulary"
                                and candidate.score < config.scoring.offer_threshold)
                if learned_route or chooser_band:
                    raw_matches.append((segment, candidate))
                    probes.add(RawRangeProbe(segment, (candidate.start, candidate.end)))
            if close_table is not None:
                for candidate in _close_candidates(
                    raw, index, pronunciations, close_table, config, matches.candidates,
                    context=active_context, utterance_before=plan.intrinsic_text[:start],
                    utterance_after=plan.intrinsic_text[end:], stopwords=stopwords,
                ):
                    raw_matches.append((segment, candidate))
                    probes.add(RawRangeProbe(segment, (candidate.start, candidate.end)))
    check_ok = False
    mapped: dict[RawRangeProbe, tuple[int, int]] = {}
    if evidence is not None:
        ordered_probes = sorted(probes, key=lambda p: (p.segment_index, p.source_span))
        if len(ordered_probes) > REPLAY_MAX_PROBES:
            # Extremely large records retain undo and use case-pattern text past this bound.
            exclusions.append(CorrectionExclusion("probe_limit"))
        check = replay_call(evidence.render_basis, probes=tuple(ordered_probes[:REPLAY_MAX_PROBES]))
        replays += 1
        check_ok = check.proposal == evidence.render_basis.proposal
        if check_ok:
            mapped = {value.probe: value.final_span for value in check.mapped_probes if value.rebasable}
        for unit in undo_units(evidence.provenance):
            source_id = ",".join(sorted(unit.suppressed))
            if not check_ok:
                exclusions.append(CorrectionExclusion("undo_replay_mismatch", "undo", source_id))
                continue
            # The column view gives undo units their own allowance, so many
            # units can never leave kept rows unreplayed (C113); the flat list
            # keeps one budget shared with its rows.
            exhausted = (undo_replays >= config.chooser.max_choices if column_view
                         else replays >= 1 + config.chooser.max_choices)
            if exhausted:
                exclusions.append(CorrectionExclusion("undo_not_built", "undo", source_id))
                continue
            replay_result = replay_call(evidence.render_basis, unit.suppressed)
            replays += 1
            undo_replays += 1
            if replay_result.proposal is None:
                exclusions.append(CorrectionExclusion("undo_replay_failed", "undo", source_id))
                continue
            effect = changed_effect(evidence.render_basis.proposal, replay_result.proposal)
            if effect:
                exclusions.append(CorrectionExclusion("undo_" + effect, "undo", source_id))
                continue
            result = intrinsic_text(replay_result.proposal)
            edit = extract_edit(text, result, unit.spans)
            if edit is None or not is_tappable_record_text(result):
                exclusions.append(CorrectionExclusion("undo_no_change" if edit is None else "untappable", "undo", source_id))
                continue
            identities = tuple(_identity(value.candidate, value.segment_index)
                               for value in evidence.render_basis.proposal.lexicon_decisions
                               if value.decision_id in unit.suppressed)
            built.append(CorrectionCandidate(
                "undo", edit.final_span, edit.expected_visible, edit.applied_text, result,
                edit.resulting_span, "replay", 1.0, None, source_id, identities,
                tuple(sorted(unit.suppressed)), unit.kind, "undo_fixed",
            ))

    visible_matches = score_span_matches(
        build_span_matches(text, index, pronunciations.phones, config=config), text,
        context=active_context, config=chooser, common_words=common_words,
        phones_identity=pronunciations.identity, stopwords=stopwords,
    )
    offers: list[_Offer] = []
    if evidence is not None:
        offers.extend(_retained_offers(evidence, index, chooser, common_words, stopwords))
        for segment, candidate in raw_matches:
            span = mapped.get(RawRangeProbe(segment, (candidate.start, candidate.end)))
            if span is not None:
                offers.append(_Offer(candidate, span, segment))
    for candidate in visible_matches.candidates:
        if not (candidate.is_applied or candidate.is_offered):
            exclusions.append(CorrectionExclusion(candidate.disposition, candidate.entry_source,
                                                   candidate.entry_id, (candidate.start, candidate.end)))
        elif evidence is None or candidate.entry_source == "learned" or candidate.matched_source == "learned":
            offers.append(_Offer(candidate, (candidate.start, candidate.end)))
    if evidence is None and close_table is not None:
        offers.extend(_Offer(candidate, (candidate.start, candidate.end)) for candidate in _close_candidates(
            text, index, pronunciations, close_table, config, visible_matches.candidates,
            context=active_context, stopwords=stopwords,
        ))
    offers.extend(_Offer(candidate, (candidate.start, candidate.end)) for candidate in _catalog_candidates(
        text, homophones=homophones, history=history, context=active_context, config=config,
        pronunciations=pronunciations, stopwords=stopwords, frequencies=frequencies,
    ))
    sound_offers: tuple[_Offer, ...] = ()
    if shipped is not None:
        visible_words = lexical_words(text)
        heard_words: list[_HeardWord] = []
        if evidence is None:
            heard_words.extend(_HeardWord((word.start, word.end), word.text, word.start, word.end, index,
                                          visible_words) for index, word in enumerate(visible_words))
        else:
            # The pair is looked up and learned by its heard spelling, so a row
            # needs proof that the visible word is what was recognized; unlike a
            # catalog row it never falls back to the visible word here.
            recognized = _record_heard_words(text, evidence, mapped)
            for word in visible_words:
                found = recognized.get((word.start, word.end))
                if found is not None:
                    heard_words.append(found)
                elif shipped.lookup(word.text):
                    exclusions.append(CorrectionExclusion(
                        "sound_alike_heard_differs", "sound_alike", "", (word.start, word.end),
                        f"visible={word.text!r}"))
        sound_offers = _sound_alike_offers(
            heard_words, sound_alikes=shipped, homophones=homophones, history=history,
            context=active_context, config=config, pronunciations=pronunciations,
            stopwords=stopwords, frequencies=frequencies, casing=casing,
        )
    # Prefer recognition-side routes for identical visible spans; never infer an inverse by searching text.
    reverse = {span: probe for probe, span in mapped.items()}
    resolved: dict[tuple[str, str, tuple[int, int]], _Offer] = {}
    for offer in offers:
        candidate = offer.candidate
        probe = reverse.get(offer.final_span)
        if offer.segment_index is None and probe is not None and evidence is not None:
            part = evidence.render_basis.request.plan.segments[probe.segment_index]
            start, end = part.character_span
            raw = evidence.raw_intrinsic_text[start:end]
            a, b = probe.source_span
            words = lexical_words(raw)
            token_start = next((i for i, word in enumerate(words) if word.start >= a), 0)
            token_end = sum(word.end <= b for word in words)
            heard = raw[a:b]
            phones = tuple(phone for word in lexical_words(heard)
                           for phone in pronunciations.phones.get(word.text.casefold(), ()))
            # Incomplete phrase phones are not a pronunciation of the whole heard key.
            if any(not pronunciations.phones.get(word.text.casefold()) for word in lexical_words(heard)):
                phones = ()
            buckets = context_buckets_for(segment_words=words, token_start=token_start, token_end=token_end,
                                          context=active_context, utterance_before=evidence.raw_intrinsic_text[:start],
                                          utterance_after=evidence.raw_intrinsic_text[end:], scoring=config.scoring,
                                          stopwords=stopwords)
            candidate = replace(candidate, start=a, end=b, token_start=token_start, token_end=token_end,
                                heard=heard, heard_phones=phones, phones_identity=pronunciations.identity if phones else "",
                                context=buckets)
            if candidate.entry_source in CATALOG_KINDS:
                # Rescored against the recognized word: its count, and the
                # history kept under its spelling, may differ from the visible one's.
                pair_kind = _recognized_pair_kind(
                    candidate.entry_source, heard, candidate.written, homophones)
                entry = history.get((pair_kind, spelling_key(heard), spelling_key(candidate.written)))
                candidate = replace(candidate, learned_kind=pair_kind, components=_pair_components(
                    heard, candidate.written, entry, buckets, config, frequencies))
            offer = _Offer(candidate, offer.final_span, probe.segment_index)
        key = (candidate.entry_source, candidate.entry_id, offer.final_span)
        if key not in resolved or (resolved[key].segment_index is None and offer.segment_index is not None):
            resolved[key] = offer
    # Already anchored to what was heard; never re-anchored by visible span.
    for offer in sound_offers:
        resolved.setdefault((offer.candidate.entry_source, offer.candidate.entry_id, offer.final_span), offer)
    # The catalog bar runs once, here: after the record path rescored each pair
    # against the recognized word, and before any replay is spent on a row that
    # will not be listed.
    listed: list[_Offer] = []
    for offer in resolved.values():
        candidate = offer.candidate
        detail = f"{candidate.heard!r}->{candidate.written!r} score={candidate.score:.4f}"
        if candidate.entry_source in CATALOG_KINDS and candidate.score < config.chooser.min_catalog_score:
            exclusions.append(CorrectionExclusion(
                "below_min_catalog_score", candidate.entry_source, candidate.entry_id, offer.final_span, detail,
            ))
        elif candidate.entry_source == "sound_alike" and candidate.score < settings.min_score:
            exclusions.append(CorrectionExclusion(
                "below_min_sound_alike_score", "sound_alike", candidate.entry_id, offer.final_span, detail,
            ))
        elif candidate.entry_source == "sound_alike" and not narrow and candidate.score < settings.wide_min_score:
            # A wide target lists only sound-alikes this likely (P1).
            exclusions.append(CorrectionExclusion(
                "sound_alike_scope_limit", "sound_alike", candidate.entry_id, offer.final_span, detail,
            ))
        else:
            listed.append(offer)
    # This order also spends the replay budget, so matcher rows are rendered first.
    ordered = sorted(_without_weaker_overlaps(tuple(listed), config, exclusions),
                     key=lambda offer: _offer_order(offer, config))
    # Shipped sound-alikes kept in all for a wide target; narrow is unlimited.
    allowance = None if narrow else settings.wide_max_rows
    def build(offer: _Offer, *, replay_allowed: bool) -> CorrectionCandidate | None:
        """One offer as an exact one-edit row: replayed when allowed and possible, else case-pattern text."""
        nonlocal replays
        candidate = offer.candidate
        a, b = offer.final_span
        if not 0 <= a < b <= len(text):
            exclusions.append(CorrectionExclusion("candidate_invalid_span", candidate.entry_source, candidate.entry_id))
            return None
        source: Literal["replay", "case_pattern"] = "case_pattern"
        suppressed: frozenset[str] = frozenset()
        required: tuple[tuple[int, int], ...] = (offer.final_span,)
        if evidence is not None and check_ok and offer.segment_index is not None and replay_allowed:
            suppressed = overlapping_suppression(offer.segment_index, (candidate.start, candidate.end), evidence.provenance)
            replay_result = replay_call(evidence.render_basis, suppressed,
                                   (AddedLexiconDecision(offer.segment_index, candidate),))
            replays += 1
            if replay_result.proposal is None:
                exclusions.append(CorrectionExclusion("candidate_not_renderable", candidate.entry_source, candidate.entry_id, offer.final_span))
                return None
            effect = changed_effect(evidence.render_basis.proposal, replay_result.proposal)
            if effect:
                exclusions.append(CorrectionExclusion("candidate_" + effect, candidate.entry_source, candidate.entry_id, offer.final_span))
                return None
            result = intrinsic_text(replay_result.proposal)
            required += tuple(value.final_span for value in evidence.provenance if value.decision_id in suppressed)
            source = "replay"
        else:
            result = text[:a] + _pattern_text(text, a, b, candidate, homophones, casing) + text[b:]
        edit = extract_edit(text, result, required)
        if edit is None or not is_tappable_record_text(result):
            exclusions.append(CorrectionExclusion("candidate_no_change" if edit is None else "untappable",
                                                   candidate.entry_source, candidate.entry_id, offer.final_span))
            return None
        return CorrectionCandidate(
            candidate.entry_source, edit.final_span, edit.expected_visible, edit.applied_text, result,
            edit.resulting_span, source, candidate.score, candidate.components, candidate.entry_id,
            (_identity(candidate, offer.segment_index),), tuple(sorted(suppressed)),
            score_base=_score_base(candidate),
        )

    def replayed(offer: _Offer) -> bool:
        return evidence is not None and check_ok and offer.segment_index is not None

    def writes_itself(offer: _Offer) -> bool:
        """Whether a row would only write its own text back: no change, nothing suppressed."""
        a, b = offer.final_span
        if _pattern_text(text, a, b, offer.candidate, homophones, casing) != text[a:b]:
            return False
        if evidence is None or offer.segment_index is None:
            return True
        candidate = offer.candidate
        return not overlapping_suppression(
            offer.segment_index, (candidate.start, candidate.end), evidence.provenance)

    if column_view:
        return _column_candidates(
            text, ordered, built, exclusions, config,
            pre_replay_span=lambda offer: _pre_replay_span(text, offer, evidence if check_ok else None),
            build=lambda offer: build(offer, replay_allowed=True),
            replayed=replayed, writes_itself=writes_itself,
            replay_count=lambda: replays, pronunciation_status=pronunciations.status,
            per_column=(settings.narrow_column_max_choices if settings.enabled and narrow
                        else config.chooser.column_max_choices),
            allowance=allowance,
        )
    for offer in ordered:
        row = build(offer, replay_allowed=replays < 1 + config.chooser.max_choices)
        if row is not None:
            built.append(row)
    unique: dict[str, CorrectionCandidate] = {}
    spent = 0
    for value in sorted(built, key=lambda c: _row_order(c, config)):
        if value.resulting_text in unique:
            exclusions.append(CorrectionExclusion("duplicate_result", value.kind, value.source_id, value.final_span))
        elif len(unique) >= config.chooser.max_choices:
            exclusions.append(CorrectionExclusion("choice_limit", value.kind, value.source_id, value.final_span))
        elif value.kind == "sound_alike" and allowance is not None and spent >= allowance:
            # Counted on rows kept: a duplicate or a capped row spent nothing.
            exclusions.append(_exclusion("sound_alike_scope_limit", value, _allowance_detail(value, allowance)))
        else:
            _assert_exact(text, value)
            unique[value.resulting_text] = value
            spent += value.kind == "sound_alike"
    return CorrectionCandidates(tuple(unique.values()), tuple(exclusions), pronunciations.status, replays)


def _pattern_text(
    text: str, start: int, end: int, candidate: LexiconCandidate, homophones: HomophoneCatalog,
    casing: CasingLexicon | None = None,
) -> str:
    """A row's written form in the visible text's casing, for rows built without a replay."""
    capitalization = candidate.capitalization
    # A capital the heard member is authored with ("I", "I'll", "Mary")
    # says nothing about position: mid-sentence "I'll" -> "aisle", not "Aisle".
    if (candidate.entry_source in PAIR_KINDS and not _starts_sentence(text, start)
            and _is_authored_spelling(text[start:end], homophones, casing)):
        capitalization = "literal"
    return case_pattern(text[start:end], candidate.written, capitalization)


def _score_base(candidate: LexiconCandidate) -> str:
    """Which formula scored a row: the catalog's, a sound-alike's, or the matcher's."""
    if candidate.entry_source in CATALOG_KINDS:
        return "catalog_frequency"
    # A close-vocabulary row is a vocabulary row scored by sound closeness.
    if candidate.entry_source == "sound_alike" or candidate.close:
        return "sound_alike"
    return "matcher"


def _close_candidates(
    text: str, index: LexiconIndex, pronunciations: PreparedPronunciations, table: PhoneDistances,
    config: LexiconConfig, listed: Sequence[LexiconCandidate], *, context: LexiconScoringContext,
    utterance_before: str = "", utterance_after: str = "", stopwords: frozenset[str],
) -> tuple[LexiconCandidate, ...]:
    """Close-vocabulary rows for one text the matcher already ran on, less the ones it lists."""
    # The matcher's own row for the same span and entry wins: it carries the
    # entry's real score, and the user's history under its formula.
    matched = {(value.start, value.end, value.entry_id) for value in listed
               if value.entry_source == "vocabulary" and (value.is_applied or value.is_offered)}
    return tuple(
        candidate for candidate in score_close_span_matches(
            build_close_span_matches(text, index, pronunciations.phones, table, config=config), text,
            context=context, utterance_before=utterance_before, utterance_after=utterance_after,
            config=config, phones_identity=pronunciations.identity, stopwords=stopwords,
        )
        if candidate.is_offered and (candidate.start, candidate.end, candidate.entry_id) not in matched
    )


def _row_order(row: CorrectionCandidate, config: LexiconConfig) -> tuple[int, float, int, tuple[int, int], str, str]:
    """The flat list's best-first order of built rows, also the column view's order within a column."""
    return (_tier(row.kind, config), -row.score, _kind_order(row.kind),
            row.final_span, row.source_id, row.applied_text)


def _offer_order(offer: _Offer, config: LexiconConfig) -> tuple[int, float, int, tuple[int, int], str, str]:
    candidate = offer.candidate
    return (_tier(candidate.entry_source, config), -candidate.score,
            _kind_order(candidate.entry_source), offer.final_span, candidate.entry_id, candidate.written)


def _assert_exact(text: str, row: CorrectionCandidate) -> None:
    a, b = row.final_span
    assert text[a:b] == row.expected_visible
    assert row.resulting_text == text[:a] + row.applied_text + text[b:]


def _token_span(text: str, start: int, end: int) -> tuple[int, int]:
    """Widen to whole whitespace tokens, as `extract_edit` widens every built row."""
    while start > 0 and not text[start - 1].isspace():
        start -= 1
    while end < len(text) and not text[end].isspace():
        end += 1
    return start, end


def _pre_replay_span(
    text: str, offer: _Offer, evidence: LastDictationLexiconEvidence | None,
) -> tuple[int, int]:
    """Where a row will land before its replay: its span plus the decisions it would suppress.

    `evidence` is given only when the check replay matched, the one case in
    which the row is replayed and the suppressed spans become required.
    """
    spans = [offer.final_span]
    if evidence is not None and offer.segment_index is not None:
        candidate = offer.candidate
        suppressed = overlapping_suppression(
            offer.segment_index, (candidate.start, candidate.end), evidence.provenance)
        spans.extend(value.final_span for value in evidence.provenance if value.decision_id in suppressed)
    return _token_span(text, min(a for a, _ in spans), max(b for _, b in spans))


def _cap_columns(
    spans: Sequence[tuple[int, int]], *, per_column: int, overall: int,
    limited: Sequence[bool] = (), allowance: int | None = None,
) -> tuple[list[int], list[tuple[int, str]]]:
    """Keep rows in order while the column of kept rows each one joins stays within the caps.

    A column is the union of overlapping kept spans, so a row that would
    bridge two kept columns counts both; a bridging row cut by the cap
    leaves the columns apart (C89, C90, C126). A third cap, `allowance`,
    bounds the kept rows marked in `limited` (wide-scope sound-alikes, M200);
    a row cut by the other two spends none of it.
    """
    kept: list[int] = []
    dropped: list[tuple[int, str]] = []
    columns: list[tuple[tuple[int, int], int]] = []  # (span, rows), disjoint
    spent = 0
    for index, (a, b) in enumerate(spans):
        if len(kept) >= overall:
            dropped.append((index, "choice_limit"))
            continue
        joined = [column for column in columns if column[0][0] < b and a < column[0][1]]
        rows = 1 + sum(count for _, count in joined)
        if rows > per_column:
            dropped.append((index, "column_row_limit"))
            continue
        counted = index < len(limited) and limited[index]
        if counted and allowance is not None and spent >= allowance:
            dropped.append((index, "sound_alike_scope_limit"))
            continue
        spent += counted
        span = (min([a, *(column[0][0] for column in joined)]), max([b, *(column[0][1] for column in joined)]))
        columns = [column for column in columns if column not in joined] + [(span, rows)]
        kept.append(index)
    return kept, dropped


def _column_candidates(
    text: str, ordered: Sequence[_Offer], undo_rows: Sequence[CorrectionCandidate],
    exclusions: list[CorrectionExclusion], config: LexiconConfig, *,
    pre_replay_span: Callable[[_Offer], tuple[int, int]],
    build: Callable[[_Offer], CorrectionCandidate | None],
    replayed: Callable[[_Offer], bool],
    writes_itself: Callable[[_Offer], bool],
    replay_count: Callable[[], int], pronunciation_status: PronunciationStatus,
    per_column: int, allowance: int | None = None,
) -> CorrectionCandidates:
    """The column view (M132D): rows kept per contested stretch, each a single edit, labelled by column.

    `per_column` is the column cap for this offer (deeper for a narrow target,
    M200), and `allowance` bounds the shipped sound-alikes kept in all.
    """
    chooser = config.chooser
    # A learned route repeats the catalog route for the same written form; the
    # learned one carries the user's history, so it keeps the slot (C125).
    spans: list[tuple[_Offer, tuple[int, int]]] = []
    for offer in ordered:
        a, b = offer.final_span
        if not 0 <= a < b <= len(text):
            candidate = offer.candidate
            exclusions.append(CorrectionExclusion("candidate_invalid_span", candidate.entry_source, candidate.entry_id))
            continue
        spans.append((offer, pre_replay_span(offer)))
    learned = {(span, spelling_key(offer.candidate.written))
               for offer, span in spans if offer.candidate.entry_source == "learned"}
    items: list[tuple[tuple[int, float, int, tuple[int, int], str, str], tuple[int, int],
                      _Offer | CorrectionCandidate]] = []
    for offer, span in spans:
        candidate = offer.candidate
        if candidate.entry_source in PAIR_KINDS and (span, spelling_key(candidate.written)) in learned:
            exclusions.append(CorrectionExclusion("duplicate_route", candidate.entry_source,
                                                   candidate.entry_id, offer.final_span))
            continue
        # A row that changes nothing must never take a column's place from a
        # real alternative (a learned "write -> right" route matches the word
        # "right" itself and writes it back).
        if not replayed(offer):
            # Case-pattern text costs no replay, so it is built before any
            # slot is reserved, as the numbered list builds every row first.
            row = build(offer)
            if row is not None:
                items.append((_row_order(row, config), row.final_span, row))
            continue
        if writes_itself(offer):
            # Replayed rows are kept before they are built (C113); one that
            # can only write its own text back is dropped first, spending
            # neither a slot nor a replay.
            exclusions.append(_exclusion("candidate_no_change", offer))
            continue
        items.append((_offer_order(offer, config), span, offer))
    items.extend((_row_order(row, config), row.final_span, row) for row in undo_rows)
    items.sort(key=lambda item: item[0])
    # Rows are kept on pre-replay spans, so at most `max_choices` rows are
    # replayed whatever happens to them later: the replay bound is fixed
    # before any row replay is spent (C113).
    kept, dropped = _cap_columns([span for _, span, _ in items],
                                 per_column=per_column, overall=chooser.max_choices,
                                 limited=[_kind_of(value) == "sound_alike" for _, _, value in items],
                                 allowance=allowance)
    for index, reason in dropped:
        value = items[index][2]
        detail = _allowance_detail(value, allowance) if reason == "sound_alike_scope_limit" else ""
        exclusions.append(_exclusion(reason, value, detail))
    rows: list[CorrectionCandidate] = []
    for index in kept:
        value = items[index][2]
        row = value if isinstance(value, CorrectionCandidate) else build(value)
        if row is not None:  # a lost row is not replaced (C114)
            rows.append(row)
    unique: dict[str, CorrectionCandidate] = {}
    for row in sorted(rows, key=lambda value: _row_order(value, config)):
        if row.resulting_text in unique:
            exclusions.append(_exclusion("duplicate_result", row))
        else:
            _assert_exact(text, row)
            unique[row.resulting_text] = row
    survivors = list(unique.values())
    # A replay may widen a row into its neighbour: the cap is applied again on
    # the built spans, which re-forms the columns from the rows that remain (C114, C126).
    kept, dropped = _cap_columns([row.final_span for row in survivors],
                                 per_column=per_column, overall=chooser.max_choices)
    for index, reason in dropped:
        exclusions.append(_exclusion(reason, survivors[index]))
    groups: list[tuple[tuple[int, int], list[CorrectionCandidate]]] = []
    for row in sorted((survivors[index] for index in kept), key=lambda value: value.final_span[0]):
        a, b = row.final_span
        if groups and a < groups[-1][0][1]:
            span, members = groups[-1]
            groups[-1] = ((span[0], max(span[1], b)), [*members, row])
        else:
            groups.append(((a, b), [row]))
    candidates: list[CorrectionCandidate] = []
    columns: list[CorrectionColumn] = []
    for (a, b), members in groups:
        members.sort(key=lambda value: _row_order(value, config))
        columns.append(CorrectionColumn((a, b), text[a:b], tuple(range(len(candidates), len(candidates) + len(members)))))
        candidates.extend(members)
    # Configuration bounds `max_choices` by the alphabet while the view is on (C91).
    assert len(candidates) <= len(GRID_ALPHABET)
    return CorrectionCandidates(
        tuple(candidates), tuple(exclusions), pronunciation_status, replay_count(),
        "column", tuple(columns), tuple(GRID_ALPHABET[:len(candidates)]),
    )


def _kind_of(value: _Offer | CorrectionCandidate) -> str:
    return value.kind if isinstance(value, CorrectionCandidate) else value.candidate.entry_source


def _exclusion(reason: str, value: _Offer | CorrectionCandidate, detail: str = "") -> CorrectionExclusion:
    if isinstance(value, CorrectionCandidate):
        return CorrectionExclusion(reason, value.kind, value.source_id, value.final_span, detail)
    candidate = value.candidate
    return CorrectionExclusion(reason, candidate.entry_source, candidate.entry_id, value.final_span, detail)


def _allowance_detail(value: _Offer | CorrectionCandidate, allowance: int | None) -> str:
    """Why a wide-scope sound-alike scoring above the bar was still cut: the allowance was spent."""
    if isinstance(value, CorrectionCandidate):
        heard = value.learning[0].heard if value.learning else value.expected_visible
        written, score = value.applied_text, value.score
    else:
        heard, written, score = value.candidate.heard, value.candidate.written, value.candidate.score
    return f"{heard!r}->{written!r} score={score:.4f} wide_max_rows={allowance} spent"


def column_row_display(
    text: str, column: CorrectionColumn, candidate: CorrectionCandidate,
) -> CorrectionDisplay:
    """A row as its whole column's text after that one edit (C93); binding values stay on the candidate."""
    start, end = column.span
    a, b = candidate.final_span
    if not start <= a <= b <= end or text[a:b] != candidate.expected_visible:
        raise ValueError("a column row must replace text inside its column")
    shown = text[start:a] + candidate.applied_text + text[b:end]
    changed = (a - start, a - start + len(candidate.applied_text))
    return CorrectionDisplay(shown, changed, (start, start + len(shown)))


def _kind_order(kind: str) -> int:
    return ("undo", "vocabulary", "learned", "homophone", "variant", "sound_alike").index(kind)


def _tier(kind: str, config: LexiconConfig) -> int:
    # A catalog pair's score ranks it against other catalog pairs; it measures
    # nothing about this user's speech. So it ranks after every row backed by
    # the user's own vocabulary, history, or dictation. A pair the user chose
    # before is also a `learned` row.
    if kind == "sound_alike":
        # Generated, not reviewed: always last whatever `catalog_last` says, so
        # a shipped sound-alike can never displace a row listed before M200.
        return 2
    return 1 if config.chooser.catalog_last and kind in CATALOG_KINDS else 0


def _without_weaker_overlaps(
    offers: tuple[_Offer, ...], config: LexiconConfig, exclusions: list[CorrectionExclusion],
) -> tuple[_Offer, ...]:
    """Drop chooser-band rows that are a neighbouring span of a stronger row for the same entry."""
    kept: list[_Offer] = []
    for offer in offers:
        candidate = offer.candidate
        a, b = offer.final_span
        # Only rows below `offer_threshold` can be a mere neighbour ("to cooper"
        # beside "cooper netties"); dictation already resolved stronger overlaps.
        # Close-vocabulary rows have no bar and dictation never saw them ("to
        # get hub" beside "get hub"), so any of them can be a neighbour.
        below = candidate.close or candidate.score < config.scoring.offer_threshold
        weaker = candidate.entry_source not in PAIR_KINDS and below and any(
            other is not offer
            and (other.candidate.entry_source, other.candidate.entry_id) == (candidate.entry_source, candidate.entry_id)
            and other.final_span[0] < b and a < other.final_span[1]
            and other.candidate.score > candidate.score
            for other in offers
        )
        if weaker:
            exclusions.append(CorrectionExclusion("weaker_overlap", candidate.entry_source,
                                                   candidate.entry_id, offer.final_span))
        else:
            kept.append(offer)
    return tuple(kept)


@dataclass(frozen=True)
class CorrectionDisplay:
    text: str
    changed_span: tuple[int, int]
    source_span: tuple[int, int]


def correction_display(candidate: CorrectionCandidate, width: int = 80) -> CorrectionDisplay:
    """Elide on whitespace without truncating the replacement or changing binding text."""
    if width < 1:
        raise ValueError("display width must be positive")
    text = candidate.resulting_text
    a, b = candidate.resulting_span
    padding = max(0, width - (b - a)) // 2
    start, end = max(0, a - padding), min(len(text), b + padding)
    while start > 0 and not text[start - 1].isspace():
        start -= 1
    while end < len(text) and not text[end].isspace():
        end += 1
    prefix, suffix = ("…" if start else ""), ("…" if end < len(text) else "")
    return CorrectionDisplay(prefix + text[start:end] + suffix,
                             (a - start + len(prefix), b - start + len(prefix)), (start, end))
