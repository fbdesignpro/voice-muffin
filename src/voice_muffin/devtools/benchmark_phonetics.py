# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Measure complete nearby lookup with cold/warm caches and optional Vosk load.

Also hosts the lexicon modes:

* ``--lexicon`` times `build_lexicon_index` and `match_segment` at scale.
* ``--gate`` runs the M127 quality gate, the measurement that decides whether
  the phonetic matcher may rewrite dictation without asking. It exits nonzero
  when a limit is missed, in which case `[lexicon] auto_replace` must ship
  `false` and matches are retained for `correct that` instead of applied.
* ``--chooser`` reports where `correct that` lists each corpus replacement
  (row 1, first three, at all), where it lists each homophone fixture's
  intended catalog member, and how many matcher rows ordinary sentences get.
  Its sound-alike report (M200) does the same for the sound-alike source,
  switched on, and what that source changes in the figures before it.
  It is a measurement for tuning, with no limits and no exit status.
"""
from __future__ import annotations

import argparse
import json
import statistics
import threading
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Literal, Protocol

from voice_muffin.commands.slots import TextSlotResolver
from voice_muffin.context.model import (
    ContextSnapshot,
    SelectionContext,
    SurroundingTextContext,
    WindowCatalog,
    WindowInfo,
    WindowRef,
)
from voice_muffin.core.config import (
    DEFAULT_CONFIG_PATH,
    AppConfig,
    LexiconGateConfig,
    LexiconSoundAlikesConfig,
    load_config,
)
from voice_muffin.lexicon.common_words import fold_word
from voice_muffin.lexicon.correction_candidates import (
    CATALOG_KINDS,
    CorrectionCandidate,
    CorrectionCandidates,
    build_correction_candidates,
    column_row_display,
)
from voice_muffin.lexicon.matcher import (
    LexiconCandidate,
    LexiconIndex,
    build_lexicon_index,
    build_span_matches,
    compatible_index,
    match_segment,
    span_words,
)
from voice_muffin.lexicon.model import (
    LearnedMatchEntry,
    LexiconSnapshot,
    Pronunciation,
    VocabularyEntry,
    lexicon_generation_for,
)
from voice_muffin.lexicon.pronunciation_prep import prepare_pronunciations
from voice_muffin.lexicon.scoring import LearnedEvidence, LexiconScoringContext
from voice_muffin.lexicon.sound_alikes import SoundAlikes
from voice_muffin.lexicon.store import LexiconStore
from voice_muffin.phonetics.config import PhoneticsConfig
from voice_muffin.phonetics.pronunciation import Phones, PronunciationService
from voice_muffin.phonetics.sound_distance import PhoneDistances
from voice_muffin.transcription.homophones import HomophoneCatalog

DEFAULT_CORPUS_PATH = Path("tests/fixtures/lexicon-corpus")
# The plan's benchmark shape is a thirty-word utterance; the latency figure M128
# budgets its proposal deadline from is only meaningful at that length.
LEXICON_BENCHMARK_UTTERANCE = (
    "the deployment pipeline promoted a build to bench word 17 this morning "
    "and then waited for the health check to report a steady state before the "
    "team moved on again"
)


def benchmark(jobs: int, text: str, repeats: int) -> dict[str, object]:
    ref = WindowRef("benchmark", "editor")
    context = ContextSnapshot(
        windows=WindowCatalog(active_window=ref, windows=(WindowInfo(ref, is_active=True),)),
        selection=SelectionContext(text="", is_collapsed=True),
        surrounding_text=SurroundingTextContext(before=text[:2000], after=text[2000:4000]),
    )
    resolver = TextSlotResolver()
    _, diagnostics = resolver.resolve_with_diagnostics(("right",), context)
    samples: dict[str, list[float]] = {"cold": [], "cached": [], "new_query": []}
    for _ in range(repeats):
        service = PronunciationService(PhoneticsConfig(jobs=jobs))
        for phase, timings in samples.items():
            started = perf_counter()
            query = ("wright",) if phase == "new_query" else ("right",)
            _, evidence = resolver.resolve_phonetic(query, context, service, diagnostics)
            timings.append((perf_counter() - started) * 1000)
            if evidence.phonetic is None or evidence.phonetic.status == "unavailable":
                raise RuntimeError(str(evidence.phonetic))
    return {"jobs": jobs, "capture_chars": len(text[:4000]),
            **{phase: {"median_ms": statistics.median(values), "samples_ms": values}
               for phase, values in samples.items()}}


# --------------------------------------------------------------------------
# Lexicon scale benchmark
# --------------------------------------------------------------------------


def _synthetic_snapshot(entries: int) -> LexiconSnapshot:
    """A vocabulary of the planned worst-case size, with no phone caches."""

    vocabulary = tuple(
        VocabularyEntry(
            id=f"v_bench_{index:05d}",
            written=f"Benchword{index}",
            pronunciations=(
                Pronunciation("auto", f"Benchword{index}"),
                Pronunciation("sounds_like", f"bench word {index}"),
            ),
        )
        for index in range(entries)
    )
    return LexiconSnapshot(
        locale="en-US",
        generation=lexicon_generation_for(
            locale="en-US", vocabulary=vocabulary, replacements=()
        ),
        vocabulary=vocabulary,
    )


def _synthetic_learned(
    entries: int, snapshot: LexiconSnapshot, service: PronunciationService
) -> tuple[LearnedMatchEntry, ...]:
    """Half linked to a vocabulary entry, half standalone homophones, all pronounced.

    Every entry carries heard phones, as a learned correction does once its
    cache is filled, so each one adds a pronunciation the matcher must compare.
    Without them the learned half of the benchmark costs nothing but a
    dictionary lookup and the timing understates the real workload.
    """

    total = len(snapshot.vocabulary)
    heard = tuple(
        f"benched word {index}" if index % 2 == 0 and total else f"homophone {index}"
        for index in range(entries)
    )
    phones = service.pronounce(heard) if heard else ()
    identity = service.provider.identity
    learned: list[LearnedMatchEntry] = []
    for index, (spoken, heard_phones) in enumerate(zip(heard, phones, strict=True)):
        if index % 2 == 0 and total:
            target = snapshot.vocabulary[index % total]
            learned.append(
                LearnedMatchEntry(
                    id=f"lc_link_{index:05d}",
                    heard=spoken,
                    replacement=target.written,
                    kind="vocabulary",
                    vocabulary_id=target.id,
                    heard_phones=heard_phones,
                    phones_identity=identity if heard_phones else "",
                    evidence=LearnedEvidence(selected=3, rejected=1),
                )
            )
        else:
            learned.append(
                LearnedMatchEntry(
                    id=f"lc_homo_{index:05d}",
                    heard=spoken,
                    replacement=f"Homophone{index}",
                    kind="homophone",
                    heard_phones=heard_phones,
                    phones_identity=identity if heard_phones else "",
                    evidence=LearnedEvidence(selected=3, rejected=1),
                )
            )
    return tuple(learned)


def _pronounce_all(
    snapshot: LexiconSnapshot, service: PronunciationService
) -> LexiconSnapshot:
    from voice_muffin.lexicon.pronunciations import refresh_vocabulary_pronunciations

    refreshed = refresh_vocabulary_pronunciations(snapshot.vocabulary, service)
    if refreshed.failure is not None:
        raise RuntimeError(refreshed.failure)
    return replace(
        snapshot,
        vocabulary=refreshed.entries,
        generation=lexicon_generation_for(
            locale=snapshot.locale,
            vocabulary=refreshed.entries,
            replacements=snapshot.replacements,
            builtin_changes=snapshot.builtin_changes,
        ),
    )


def _phones_for(text: str, service: PronunciationService) -> dict[str, Phones]:
    spoken = tuple(dict.fromkeys(word.text.casefold() for word in span_words(text)))
    if not spoken:
        return {}
    return dict(zip(spoken, service.pronounce(spoken), strict=True))


def benchmark_lexicon(
    config: AppConfig, *, entries: int, learned_entries: int, repeats: int
) -> dict[str, object]:
    """Time index construction and matching at the plan's benchmark shape."""

    service = PronunciationService(config.phonetics)
    snapshot = _pronounce_all(_synthetic_snapshot(entries), service)
    learned = _synthetic_learned(learned_entries, snapshot, service)

    started = perf_counter()
    index = build_lexicon_index(snapshot, learned)
    index_ms = (perf_counter() - started) * 1000

    utterance = LEXICON_BENCHMARK_UTTERANCE
    cold: list[float] = []
    cached: list[float] = []
    for _ in range(repeats):
        fresh = PronunciationService(config.phonetics)
        started = perf_counter()
        phones = _phones_for(utterance, fresh)
        match_segment(
            utterance, index, phones,
            config=config.lexicon, common_words=config.common_words,
        )
        cold.append((perf_counter() - started) * 1000)

        warm = _phones_for(utterance, service)
        started = perf_counter()
        match_segment(
            utterance, index, warm,
            config=config.lexicon, common_words=config.common_words,
        )
        cached.append((perf_counter() - started) * 1000)
    return {
        "vocabulary_entries": entries,
        "learned_entries": learned_entries,
        "match_targets": len(index.targets),
        "pronunciations_compared": len(index.pronunciation_strings),
        "utterance_tokens": len(span_words(utterance)),
        "index_ms": index_ms,
        "cold": _summary(cold),
        "cached": _summary(cached),
    }


def _summary(samples: list[float]) -> dict[str, object]:
    ordered = sorted(samples)
    p95 = ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))]
    return {
        "median_ms": statistics.median(ordered),
        "p95_ms": p95,
        "samples_ms": samples,
    }


# --------------------------------------------------------------------------
# Quality gate
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ExpectedReplacement:
    start: int
    end: int
    entry_id: str


@dataclass(frozen=True)
class MixedSentence:
    text: str
    expected: tuple[ExpectedReplacement, ...]
    case_id: str = ""


@dataclass(frozen=True)
class GateCorpus:
    unchanged: tuple[str, ...] = ()
    mixed: tuple[MixedSentence, ...] = ()


@dataclass(frozen=True)
class GateOutcome:
    """What the gate measured, and every limit it missed."""

    unchanged_sentences: int = 0
    changed_sentences: int = 0
    mixed_sentences: int = 0
    expected: int = 0
    applied: int = 0
    correct: int = 0
    failures: tuple[str, ...] = ()

    @property
    def false_change_rate(self) -> float:
        if not self.unchanged_sentences:
            return 0.0
        return self.changed_sentences / self.unchanged_sentences

    @property
    def precision(self) -> float:
        # Nothing applied is not perfect precision; the recall floor exists so
        # that case cannot pass the gate, and reporting 0.0 keeps it honest.
        if not self.applied:
            return 0.0
        return self.correct / self.applied

    @property
    def recall(self) -> float:
        if not self.expected:
            return 0.0
        return self.correct / self.expected

    @property
    def passed(self) -> bool:
        return not self.failures


def load_gate_corpus(directory: Path) -> GateCorpus:
    unchanged = tuple(
        str(record["text"]) for record in _read_jsonl(directory / "unchanged.jsonl")
    )
    return GateCorpus(unchanged=unchanged, mixed=load_mixed(directory / "mixed.jsonl"))


def load_mixed(path: Path) -> tuple[MixedSentence, ...]:
    """Sentences with expected replacements: the gate's mixed set, or the near-miss set."""

    mixed: list[MixedSentence] = []
    for record in _read_jsonl(path):
        raw = record.get("expected", [])
        if not isinstance(raw, list):
            raise TypeError("a mixed corpus record's expected field must be a list")
        expected: list[ExpectedReplacement] = []
        for value in raw:
            if not isinstance(value, dict):
                raise TypeError("an expected replacement must be an object")
            expected.append(
                ExpectedReplacement(
                    start=int(value["start"]),
                    end=int(value["end"]),
                    entry_id=str(value["entry_id"]),
                )
            )
        mixed.append(
            MixedSentence(
                text=str(record["text"]),
                expected=tuple(expected),
                case_id=str(record.get("id", "")),
            )
        )
    return tuple(mixed)


def _read_jsonl(path: Path) -> tuple[dict[str, object], ...]:
    if not path.is_file():
        raise FileNotFoundError(f"corpus file is missing: {path}")
    records: list[dict[str, object]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("//"):
            continue
        try:
            record = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} line {number}: {exc}") from exc
        if not isinstance(record, dict) or "text" not in record:
            raise ValueError(f"{path} line {number}: a record needs a text field")
        records.append(record)
    return tuple(records)


def _rewrites(applied: tuple[LexiconCandidate, ...]) -> tuple[LexiconCandidate, ...]:
    return tuple(value for value in applied if not value.no_op)


def measure_gate(
    *,
    unchanged_applied: tuple[tuple[LexiconCandidate, ...], ...],
    mixed_applied: tuple[tuple[LexiconCandidate, ...], ...],
    mixed_expected: tuple[tuple[ExpectedReplacement, ...], ...],
    limits: LexiconGateConfig,
) -> GateOutcome:
    """The gate arithmetic, separated from the matching so it can be tested alone."""

    # A no-op is an applied *decision* that changes no character (it exists so
    # literal casing can protect already-correct text). The gate measures
    # rewrites, so no-ops count neither as false changes nor toward precision.
    unchanged_applied = tuple(_rewrites(applied) for applied in unchanged_applied)
    mixed_applied = tuple(_rewrites(applied) for applied in mixed_applied)
    changed = sum(1 for applied in unchanged_applied if applied)
    expected_total = sum(len(values) for values in mixed_expected)
    applied_total = 0
    correct_total = 0
    for applied, expected in zip(mixed_applied, mixed_expected, strict=True):
        wanted = {(value.start, value.end, value.entry_id) for value in expected}
        applied_total += len(applied)
        correct_total += sum(
            1
            for candidate in applied
            if (candidate.start, candidate.end, candidate.entry_id) in wanted
        )
    outcome = GateOutcome(
        unchanged_sentences=len(unchanged_applied),
        changed_sentences=changed,
        mixed_sentences=len(mixed_applied),
        expected=expected_total,
        applied=applied_total,
        correct=correct_total,
    )
    failures: list[str] = []
    if outcome.unchanged_sentences < limits.min_unchanged_sentences:
        failures.append(
            f"unchanged corpus has {outcome.unchanged_sentences} sentences, "
            f"below the required {limits.min_unchanged_sentences}"
        )
    if outcome.mixed_sentences < limits.min_mixed_sentences:
        failures.append(
            f"mixed corpus has {outcome.mixed_sentences} sentences, "
            f"below the required {limits.min_mixed_sentences}"
        )
    if outcome.false_change_rate > limits.max_false_change_rate:
        failures.append(
            f"false-change rate {outcome.false_change_rate:.4f} exceeds "
            f"{limits.max_false_change_rate:.4f}"
        )
    if outcome.precision < limits.min_precision:
        failures.append(
            f"precision {outcome.precision:.4f} is below {limits.min_precision:.4f}"
        )
    if outcome.recall < limits.min_recall:
        failures.append(
            f"recall {outcome.recall:.4f} is below {limits.min_recall:.4f}"
        )
    return replace(outcome, failures=tuple(failures))


def _applied_for(
    sentences: tuple[str, ...],
    index: LexiconIndex,
    service: PronunciationService,
    config: AppConfig,
) -> tuple[tuple[LexiconCandidate, ...], ...]:
    results: list[tuple[LexiconCandidate, ...]] = []
    for text in sentences:
        phones = _phones_for(text, service)
        results.append(
            match_segment(
                text,
                index,
                phones,
                config=config.lexicon,
                common_words=config.common_words,
                phones_identity=service.provider.identity,
            ).applied
        )
    return tuple(results)


def run_gate(
    config: AppConfig,
    corpus_path: Path,
    limits: LexiconGateConfig,
    service: PronunciationService | None = None,
) -> tuple[GateOutcome, GateCorpus]:
    corpus = load_gate_corpus(corpus_path)
    if service is None:
        service = PronunciationService(config.phonetics)
    index = build_lexicon_index(_corpus_snapshot(corpus_path, service))
    unchanged_applied = _applied_for(corpus.unchanged, index, service, config)
    mixed_applied = _applied_for(
        tuple(value.text for value in corpus.mixed), index, service, config
    )
    outcome = measure_gate(
        unchanged_applied=unchanged_applied,
        mixed_applied=mixed_applied,
        mixed_expected=tuple(value.expected for value in corpus.mixed),
        limits=limits,
    )
    return outcome, corpus


def _corpus_snapshot(corpus_path: Path, service: PronunciationService) -> LexiconSnapshot:
    """Load the corpus vocabulary and pronounce it in memory with the installed provider.

    Never through `LexiconStore.refresh_pronunciations`, which persists: a run
    under another eSpeak build would otherwise rewrite the tracked fixture.
    """

    store = LexiconStore(data_dir=corpus_path, locale="en-US")
    snapshot = store.snapshot()
    if snapshot.load_errors:
        raise RuntimeError(
            "corpus vocabulary failed to load: "
            + "; ".join(value.message for value in snapshot.load_errors)
        )
    return _pronounce_all(snapshot, service)


# --------------------------------------------------------------------------
# Chooser quality (report only)
# --------------------------------------------------------------------------

NEAR_MISS_FILE = "near-miss.jsonl"
HOMOPHONES_FILE = "homophones.jsonl"
MULTI_HOMOPHONES_FILE = "homophones-multi.jsonl"
UNCHANGED_FILE = "unchanged.jsonl"
# Rows the chooser shows that come from phonetic matching; undo needs a
# dictation record and catalog rows are not the matcher's doing.
_MATCHER_ROW_KINDS = frozenset({"vocabulary", "learned"})
# Exclusions that drop a built catalog row; the report names them for an unlisted case.
_CATALOG_CUTS = frozenset({"below_min_catalog_score", "choice_limit"})
# The column view can also drop an intended alternative at its own stages (M132D).
_COLUMN_CUTS = _CATALOG_CUTS | {"column_row_limit", "duplicate_route", "duplicate_result"}


@dataclass(frozen=True)
class ExpectedAlternative:
    """The wrong catalog word's span, and the member the chooser should offer for it."""

    start: int
    end: int
    replacement: str


@dataclass(frozen=True)
class HomophoneSentence:
    text: str
    expected: tuple[ExpectedAlternative, ...]
    case_id: str = ""


def load_homophones(path: Path) -> tuple[HomophoneSentence, ...]:
    """The homophone fixtures: the mixed format with a member in place of an entry id."""

    sentences: list[HomophoneSentence] = []
    for record in _read_jsonl(path):
        raw = record.get("expected", [])
        if not isinstance(raw, list) or not all(isinstance(value, dict) for value in raw):
            raise TypeError("a homophone record's expected field must be a list of objects")
        sentences.append(HomophoneSentence(
            text=str(record["text"]),
            expected=tuple(
                ExpectedAlternative(int(value["start"]), int(value["end"]), str(value["replacement"]))
                for value in raw
            ),
            case_id=str(record.get("id", "")),
        ))
    return tuple(sentences)


@dataclass(frozen=True)
class ChooserHit:
    """Where one expected replacement landed in the `correct that` chooser."""

    case_id: str
    entry_id: str
    text: str
    # 1-based row number, or None when the chooser did not list it.
    rank: int | None
    # The entry's best phone similarity anywhere in the text, offered or not.
    best_p: float | None
    rows: tuple[str, ...] = ()


@dataclass(frozen=True)
class CatalogHit:
    """Where one homophone fixture's intended member landed in the chooser."""

    case_id: str
    replacement: str
    text: str
    # 1-based row number, or None when the chooser did not list it.
    rank: int | None
    # Why a built row for it was dropped (reason and detail), or "" otherwise.
    excluded: str = ""
    rows: tuple[str, ...] = ()


@dataclass(frozen=True)
class ChooserOutcome:
    mixed: tuple[ChooserHit, ...] = ()
    near_miss: tuple[ChooserHit, ...] = ()
    unchanged_sentences: int = 0
    # Matcher rows listed for ordinary sentences: noise the user must read past.
    unchanged_rows: int = 0
    unchanged_with_rows: int = 0
    homophones: tuple[CatalogHit, ...] = ()
    homophone_sentences: int = 0
    # Catalog rows listed across the homophone sentences.
    homophone_catalog_rows: int = 0

    @property
    def catalog_rows_each(self) -> float:
        if not self.homophone_sentences:
            return 0.0
        return self.homophone_catalog_rows / self.homophone_sentences


class _Ranked(Protocol):
    @property
    def rank(self) -> int | None: ...


def chooser_rank(
    rows: Sequence[CorrectionCandidate], expected: ExpectedReplacement
) -> int | None:
    """The 1-based row that makes the expected replacement, if any."""

    for number, row in enumerate(rows, 1):
        start, end = row.final_span
        if (
            row.kind == "vocabulary"
            and row.source_id == expected.entry_id
            and start < expected.end
            and expected.start < end
        ):
            return number
    return None


def catalog_rank(
    rows: Sequence[CorrectionCandidate], expected: ExpectedAlternative
) -> int | None:
    """The 1-based row of the first catalog row writing the intended member over the span."""

    for number, row in enumerate(rows, 1):
        if row.kind in CATALOG_KINDS and writes_member(row, expected):
            return number
    return None


def writes_member(row: CorrectionCandidate, expected: ExpectedAlternative) -> bool:
    """Whether the row writes exactly the intended member over the expected word.

    The rest of the row's span must be unchanged. A row widened past the word
    (`their,` -> `there,`) still counts, which comparing its whole applied
    text would miss.
    """
    start, end = row.final_span
    if not start <= expected.start < expected.end <= end:
        return False
    head, tail = expected.start - start, end - expected.end
    old, new = row.expected_visible, row.applied_text
    if len(new) < head + tail:
        return False
    return (
        new[:head] == old[:head]
        and new[len(new) - tail:] == old[len(old) - tail:]
        and new[head:len(new) - tail].casefold() == expected.replacement.casefold()
    )


def hit_counts(hits: Sequence[_Ranked]) -> tuple[int, int, int]:
    """Rows at position 1, within the first three, and listed at all."""

    ranks = [value.rank for value in hits if value.rank is not None]
    return (
        sum(1 for rank in ranks if rank == 1),
        sum(1 for rank in ranks if rank <= 3),
        len(ranks),
    )


def _catalog_cut(
    catalog: HomophoneCatalog, result: CorrectionCandidates,
    expected: ExpectedAlternative, reasons: frozenset[str],
) -> str:
    """The exclusion that dropped the intended member over the expected word, or ""."""
    # Exclusions carry the target id, not the word, so match on the member's ids.
    key = fold_word(expected.replacement)
    ids = {catalog.target_id(key)} if key in catalog.lookup else set()
    if key in catalog.variant_lookup:
        ids.add(catalog.variant_target_id(key))
    for value in result.exclusions:
        span = value.final_span
        if (
            value.reason in reasons
            and value.source_id in ids
            and span is not None
            and span[0] < expected.end
            and expected.start < span[1]
        ):
            return f"{value.reason} {value.detail}".strip()
    return ""


def run_chooser(
    config: AppConfig,
    corpus_path: Path,
    service: PronunciationService | None = None,
) -> ChooserOutcome:
    """Run `correct that`'s engine on each corpus sentence as a standing selection."""

    corpus = load_gate_corpus(corpus_path)
    near_path = corpus_path / NEAR_MISS_FILE
    near_miss = load_mixed(near_path) if near_path.is_file() else ()
    homophones_path = corpus_path / HOMOPHONES_FILE
    homophones = load_homophones(homophones_path) if homophones_path.is_file() else ()
    if service is None:
        service = PronunciationService(config.phonetics)
    snapshot = _corpus_snapshot(corpus_path, service)
    index = compatible_index(snapshot, (), service.provider.identity)
    context = LexiconScoringContext.bounded("", "", "none")
    catalog = config.homophone_catalog
    # These figures are row positions in the numbered list; the column view
    # orders rows by column, so it is pinned off whatever the config ships.
    # Sound-alikes (M200) are pinned off too, so the figures stay comparable
    # with earlier milestones; their own report measures what they change.
    flat = replace(config.lexicon, chooser=replace(config.lexicon.chooser, column_view=False),
                   sound_alikes=replace(config.lexicon.sound_alikes, enabled=False))

    def result_for(text: str) -> CorrectionCandidates:
        return build_correction_candidates(
            text,
            snapshot=snapshot,
            learned=(),
            context=context,
            pronunciations=prepare_pronunciations(text, service),
            homophones=catalog,
            config=flat,
            common_words=config.common_words,
            frequencies=config.word_frequencies,
            stopwords=config.stopwords.words,
            index=index,
            sound_alikes=config.sound_alikes,
            casing=config.casing_lexicon,
            phone_distances=config.phone_distances,
        )

    def rows_for(text: str) -> tuple[CorrectionCandidate, ...]:
        return result_for(text).candidates

    def cut(result: CorrectionCandidates, expected: ExpectedAlternative) -> str:
        return _catalog_cut(catalog, result, expected, _CATALOG_CUTS)

    def catalog_hits() -> tuple[tuple[CatalogHit, ...], int]:
        result: list[CatalogHit] = []
        listed = 0
        for sentence in homophones:
            built = result_for(sentence.text)
            rows = built.candidates
            listed += sum(1 for row in rows if row.kind in CATALOG_KINDS)
            for expected in sentence.expected:
                rank = catalog_rank(rows, expected)
                result.append(CatalogHit(
                    case_id=sentence.case_id,
                    replacement=expected.replacement,
                    text=sentence.text,
                    rank=rank,
                    excluded="" if rank is not None else cut(built, expected),
                    rows=tuple(f"{row.kind}:{row.resulting_text}" for row in rows),
                ))
        return tuple(result), listed

    def best_p(text: str, entry_id: str) -> float | None:
        matches = [
            value.p
            for value in build_span_matches(
                text, index, _phones_for(text, service), config=config.lexicon
            )
            if value.target.entry_id == entry_id
        ]
        return max(matches) if matches else None

    def hits(sentences: Sequence[MixedSentence]) -> tuple[ChooserHit, ...]:
        result: list[ChooserHit] = []
        for sentence in sentences:
            rows = rows_for(sentence.text)
            for expected in sentence.expected:
                result.append(ChooserHit(
                    case_id=sentence.case_id,
                    entry_id=expected.entry_id,
                    text=sentence.text,
                    rank=chooser_rank(rows, expected),
                    best_p=best_p(sentence.text, expected.entry_id),
                    rows=tuple(f"{row.kind}:{row.resulting_text}" for row in rows),
                ))
        return tuple(result)

    noise = [
        sum(1 for row in rows_for(text) if row.kind in _MATCHER_ROW_KINDS)
        for text in corpus.unchanged
    ]
    homophone_hits, catalog_rows = catalog_hits()
    return ChooserOutcome(
        mixed=hits(corpus.mixed),
        near_miss=hits(near_miss),
        unchanged_sentences=len(noise),
        unchanged_rows=sum(noise),
        unchanged_with_rows=sum(1 for count in noise if count),
        homophones=homophone_hits,
        homophone_sentences=len(homophones),
        homophone_catalog_rows=catalog_rows,
    )


def _print_hits(label: str, values: Sequence[ChooserHit], *, every_case: bool) -> None:
    first, top_three, listed = hit_counts(values)
    print(f"  {label:<24}{len(values)}")
    print(f"    at row 1            {first}")
    print(f"    in the first three  {top_three}")
    print(f"    listed at all       {listed}")
    for value in values:
        if not every_case and value.rank == 1:
            continue
        rank = "-" if value.rank is None else str(value.rank)
        p = "-" if value.best_p is None else f"{value.best_p:.3f}"
        print(f"    {value.case_id or '?':<8} {value.entry_id:<18} p={p} row={rank}  {value.text!r}")
        if value.rank is None:
            print(f"             rows: {list(value.rows)}")


def _print_chooser(outcome: ChooserOutcome) -> None:
    print("lexicon chooser quality (report only); numbered list, "
          "vocabulary: corpus, learned history: none")
    _print_hits("mixed replacements", outcome.mixed, every_case=False)
    _print_hits("near-miss replacements", outcome.near_miss, every_case=True)
    print(f"  unchanged sentences   {outcome.unchanged_sentences}")
    print(f"    with matcher rows   {outcome.unchanged_with_rows}")
    mean = (
        outcome.unchanged_rows / outcome.unchanged_sentences
        if outcome.unchanged_sentences
        else 0.0
    )
    print(f"    matcher rows each   {mean:.2f}")
    if outcome.homophones:
        _print_catalog_hits(outcome)


def _print_catalog_hits(outcome: ChooserOutcome) -> None:
    values = outcome.homophones
    first, top_three, listed = hit_counts(values)
    print(f"  {'homophone alternatives':<24}{len(values)}")
    print(f"    at row 1            {first}")
    print(f"    in the first three  {top_three}")
    print(f"    listed at all       {listed}")
    for reason in sorted(_CATALOG_CUTS):
        cut = sum(1 for value in values if value.excluded.startswith(reason))
        print(f"    cut: {reason + ':':<26}{cut}")
    print(f"    catalog rows each   {outcome.catalog_rows_each:.2f}")
    for value in values:
        rank = "-" if value.rank is None else str(value.rank)
        print(f"    {value.case_id or '?':<8} {value.replacement:<12} row={rank}  {value.text!r}")
        if value.rank is None:
            print(f"             excluded: {value.excluded or 'no row built'}")
            print(f"             rows: {list(value.rows)}")


# --------------------------------------------------------------------------
# Column view (M132D, report only)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ColumnWordHit:
    """Where one intended alternative landed in the column view."""

    case_id: str
    replacement: str
    text: str
    # 0-based column holding the wrong word, and the 1-based place and label
    # of the intended alternative in it; None when it is not listed.
    column: int | None
    place: int | None
    label: str = ""
    # Another wrong word shares this (merged) column, so at most one of the
    # two can be fixed with one pick per column.
    shares_column: bool = False
    excluded: str = ""


@dataclass(frozen=True)
class ColumnSentence:
    case_id: str
    text: str
    # Every intended alternative listed; some legal set of picks (at most one
    # per column) gives the exact expected text; and that set needs a pick in
    # every column, which is when applying without "done" would fire (S14).
    listed: bool
    fixable: bool
    filled: bool
    columns: tuple[str, ...] = ()


@dataclass(frozen=True)
class ColumnSet:
    """The column view over one corpus file."""

    subset: str
    sentences: int = 0
    with_columns: int = 0
    columns: int = 0
    labels: int = 0
    # Columns over words that were not wrong: on the unchanged file, all of them.
    off_target: int = 0
    merged: int = 0
    # rows_per_column[n - 1]: columns listing n alternatives.
    rows_per_column: tuple[int, ...] = ()
    row_limit_cuts: int = 0
    words: tuple[ColumnWordHit, ...] = ()
    details: tuple[ColumnSentence, ...] = ()
    engine_ms: tuple[float, ...] = ()

    def each(self, value: int) -> float:
        return value / self.sentences if self.sentences else 0.0


@dataclass(frozen=True)
class ColumnOutcome:
    vocabulary: Literal["empty", "corpus"]
    learned: str = "none"
    sets: tuple[ColumnSet, ...] = ()


def column_fix(
    text: str, result: CorrectionCandidates, expected: Sequence[ExpectedAlternative],
) -> tuple[bool, bool]:
    """Whether at most one pick per column gives the exact expected text, and needs every column.

    Picks splice whole-column rows (C115), so the text between columns stays
    as typed: every wrong word must sit inside a column, and each column must
    either already read as expected or list a row that does. Case is ignored,
    as the fixtures' members are lowercase.
    """
    edits = sorted(expected, key=lambda value: value.start)
    target = text
    for edit in reversed(edits):
        target = target[:edit.start] + edit.replacement + target[edit.end:]
    spans = [column.span for column in result.columns]
    if any(not any(a <= edit.start and edit.end <= b for a, b in spans) for edit in edits):
        return False, False

    def shifted(offset: int) -> int:
        return offset + sum(len(edit.replacement) - (edit.end - edit.start) for edit in edits if edit.end <= offset)

    picks = 0
    for column in result.columns:
        a, b = column.span
        wanted = target[shifted(a):shifted(b)].casefold()
        if wanted == column.text.casefold():
            continue
        shown = {column_row_display(text, column, result.candidates[index]).text.casefold()
                 for index in column.rows}
        if wanted not in shown:
            return False, False
        picks += 1
    return True, picks == len(result.columns)


def _empty_snapshot() -> LexiconSnapshot:
    return LexiconSnapshot(
        locale="en-US",
        generation=lexicon_generation_for(locale="en-US", vocabulary=(), replacements=()),
    )


def run_column_chooser(
    config: AppConfig,
    corpus_path: Path,
    service: PronunciationService | None = None,
    *,
    vocabulary: Literal["empty", "corpus"],
) -> ColumnOutcome:
    """The column view over the unchanged, one-mistake and multi-mistake fixtures (M132D V46).

    No learned history in either run. The view is forced on whatever the
    configuration ships; every other chooser setting is the configured one.
    """
    if service is None:
        service = PronunciationService(config.phonetics)
    snapshot = _corpus_snapshot(corpus_path, service) if vocabulary == "corpus" else _empty_snapshot()
    index = compatible_index(snapshot, (), service.provider.identity)
    context = LexiconScoringContext.bounded("", "", "none")
    catalog = config.homophone_catalog
    # Sound-alikes pinned off as in `run_chooser`: these figures must equal
    # the pre-M200 baseline.
    lexicon = replace(config.lexicon, chooser=replace(config.lexicon.chooser, column_view=True),
                      sound_alikes=replace(config.lexicon.sound_alikes, enabled=False))

    def measure(subset: str, sentences: Sequence[HomophoneSentence]) -> ColumnSet:
        columns = labels = with_columns = off_target = merged = row_limit_cuts = 0
        sizes = [0] * max(1, lexicon.chooser.column_max_choices)
        words: list[ColumnWordHit] = []
        details: list[ColumnSentence] = []
        timings: list[float] = []
        for sentence in sentences:
            text = sentence.text
            started = perf_counter()
            result = build_correction_candidates(
                text, snapshot=snapshot, learned=(), context=context,
                pronunciations=prepare_pronunciations(text, service), homophones=catalog,
                config=lexicon, common_words=config.common_words,
                frequencies=config.word_frequencies, stopwords=config.stopwords.words, index=index,
                sound_alikes=config.sound_alikes, casing=config.casing_lexicon,
                phone_distances=config.phone_distances,
            )
            timings.append((perf_counter() - started) * 1000)
            columns += len(result.columns)
            labels += len(result.candidates)
            with_columns += bool(result.columns)
            row_limit_cuts += sum(1 for value in result.exclusions if value.reason == "column_row_limit")
            holders: list[int | None] = []
            for number, column in enumerate(result.columns):
                sizes[len(column.rows) - 1] += 1
                merged += len(column.text.split()) > 1
                a, b = column.span
                off_target += not any(a <= edit.start and edit.end <= b for edit in sentence.expected)
            for edit in sentence.expected:
                holder = next((number for number, column in enumerate(result.columns)
                               if column.span[0] <= edit.start and edit.end <= column.span[1]), None)
                holders.append(holder)
            for edit, holder in zip(sentence.expected, holders, strict=True):
                place = label = None
                if holder is not None:
                    rows = result.columns[holder].rows
                    found = next((number for number, row in enumerate(rows, 1)
                                  if writes_member(result.candidates[row], edit)), None)
                    if found is not None:
                        place, label = found, result.labels[rows[found - 1]]
                words.append(ColumnWordHit(
                    sentence.case_id, edit.replacement, text, holder, place, label or "",
                    shares_column=holder is not None and holders.count(holder) > 1,
                    excluded="" if place is not None else _catalog_cut(catalog, result, edit, _COLUMN_CUTS),
                ))
            if sentence.expected:
                fixable, filled = column_fix(text, result, sentence.expected)
                details.append(ColumnSentence(
                    sentence.case_id, text,
                    listed=all(value.place is not None for value in words[-len(sentence.expected):]),
                    fixable=fixable, filled=fixable and filled,
                    columns=tuple(
                        f"{column.text!r}: " + " | ".join(
                            f"{result.labels[row]} "
                            f"{column_row_display(text, column, result.candidates[row]).text}"
                            for row in column.rows)
                        for column in result.columns),
                ))
        return ColumnSet(
            subset, len(sentences), with_columns, columns, labels, off_target, merged,
            tuple(sizes), row_limit_cuts, tuple(words), tuple(details), tuple(timings),
        )

    unchanged = tuple(HomophoneSentence(text, (), f"u{number:03d}")
                      for number, text in enumerate(load_gate_corpus(corpus_path).unchanged))
    sets = [measure(UNCHANGED_FILE, unchanged)]
    for name in (HOMOPHONES_FILE, MULTI_HOMOPHONES_FILE):
        if (corpus_path / name).is_file():
            sets.append(measure(name, load_homophones(corpus_path / name)))
    return ColumnOutcome(vocabulary, "none", tuple(sets))


def _print_columns(outcome: ColumnOutcome) -> None:
    print(f"lexicon chooser column view (report only); vocabulary: {outcome.vocabulary}, "
          f"learned history: {outcome.learned}")
    for value in outcome.sets:
        print(f"  {value.subset:<24}{value.sentences} sentences")
        print(f"    with columns        {value.with_columns}")
        print(f"    columns             {value.columns} ({value.each(value.columns):.2f} each)")
        print(f"    labels              {value.labels} ({value.each(value.labels):.2f} each)")
        print(f"    on words not wrong  {value.off_target} ({value.each(value.off_target):.2f} each)")
        print(f"    merged columns      {value.merged}")
        sizes = "  ".join(f"{count}: {total}" for count, total in enumerate(value.rows_per_column, 1))
        print(f"    rows per column     {sizes}")
        print(f"    cut by column cap   {value.row_limit_cuts}")
        if value.engine_ms:
            print(f"    engine ms           mean {statistics.fmean(value.engine_ms):.2f}  "
                  f"max {max(value.engine_ms):.2f}")
        if not value.words:
            continue
        listed = [hit for hit in value.words if hit.place is not None]
        places = "  ".join(f"{place}: {sum(1 for hit in listed if hit.place == place)}"
                           for place in sorted({hit.place for hit in listed if hit.place is not None}))
        print(f"    intended listed     {len(listed)} of {len(value.words)}  (place {places})")
        print(f"    sharing a column    {sum(1 for hit in value.words if hit.shares_column)}")
        print(f"    every one listed    {sum(1 for row in value.details if row.listed)} of {len(value.details)}")
        print(f"    fixable             {sum(1 for row in value.details if row.fixable)} of {len(value.details)}")
        print(f"    fill share          {sum(1 for row in value.details if row.filled)} of {len(value.details)}")
        for hit in value.words:
            if hit.place is None or hit.shares_column:
                why = hit.excluded or ("shares a column" if hit.place is not None else "no row built")
                print(f"    {hit.case_id:<8} {hit.replacement:<10} {why}  {hit.text!r}")
        detailed = value.subset == MULTI_HOMOPHONES_FILE
        for row in value.details:
            if detailed or not row.fixable:
                state = "filled" if row.filled else "fixable" if row.fixable else "not fixable"
                print(f"    {row.case_id:<8} {state:<12} {row.text!r}")
                for column in row.columns:
                    print(f"             {column}")
    totals = {value.subset: value.columns for value in outcome.sets}
    if UNCHANGED_FILE in totals and HOMOPHONES_FILE in totals:
        print(f"  {UNCHANGED_FILE} + {HOMOPHONES_FILE} columns  "
              f"{totals[UNCHANGED_FILE] + totals[HOMOPHONES_FILE]}")


# --------------------------------------------------------------------------
# Sound-alikes (M200, report only)
# --------------------------------------------------------------------------

SOUND_ALIKES_FIXTURE = "sound-alikes.jsonl"
VOCABULARY_CLOSE_FILE = "vocabulary-close.jsonl"
MIXED_FILE = "mixed.jsonl"


@dataclass(frozen=True)
class PlaceHit:
    """Where one intended alternative landed in the column holding its word."""

    case_id: str
    wanted: str
    text: str
    # 1-based place in that column; None when it is not listed.
    place: int | None
    excluded: str = ""
    column: tuple[str, ...] = ()


@dataclass(frozen=True)
class SoundAlikeNoise:
    """Rows the source adds to ordinary sentences, which the user must read past."""

    vocabulary: str
    sentences: int
    sound_rows: int
    close_rows: int
    with_rows: int


@dataclass(frozen=True)
class Displacement:
    """One existing fixture with the source off, then on: what it moved."""

    subset: str
    sentences: int
    intended: int
    listed_off: int
    listed_on: int
    # Case ids whose intended row lost its listing, or moved to a later place.
    lost: tuple[str, ...] = ()
    moved: tuple[str, ...] = ()
    columns: tuple[int, int] = (0, 0)
    labels: tuple[int, int] = (0, 0)


@dataclass(frozen=True)
class SoundAlikeOutcome:
    settings: LexiconSoundAlikesConfig
    column_max_choices: int
    narrow: tuple[PlaceHit, ...] = ()
    wide: tuple[PlaceHit, ...] = ()
    narrow_rows: int = 0
    wide_rows: int = 0
    # wide_spread[n]: sentences whose kept sound-alike rows sit on n words.
    wide_spread: tuple[int, ...] = ()
    # rows_per_word[n - 1]: words of the wide sentences holding n sound-alike rows.
    rows_per_word: tuple[int, ...] = ()
    noise: tuple[SoundAlikeNoise, ...] = ()
    close: tuple[PlaceHit, ...] = ()
    displacement: tuple[Displacement, ...] = ()


def _column_place(
    result: CorrectionCandidates, start: int, end: int,
    accept: Callable[[CorrectionCandidate], bool],
) -> tuple[int | None, tuple[str, ...]]:
    """The 1-based place of the first accepted row in the column holding [start, end), and its rows."""
    for column in result.columns:
        a, b = column.span
        if a <= start and end <= b:
            rows = [result.candidates[index] for index in column.rows]
            place = next((number for number, row in enumerate(rows, 1) if accept(row)), None)
            return place, tuple(f"{row.kind}:{row.applied_text}" for row in rows)
    return None, ()


def _exclusion_for(result: CorrectionCandidates, source_ids: set[str], start: int, end: int) -> str:
    """Why a row from one of these sources over the span was dropped, or ""."""
    for value in result.exclusions:
        span = value.final_span
        if value.source_id in source_ids and span is not None and span[0] < end and start < span[1]:
            return f"{value.reason} {value.detail}".strip()
    return ""


def run_sound_alike_report(
    config: AppConfig,
    corpus_path: Path,
    service: PronunciationService | None = None,
    *,
    settings: LexiconSoundAlikesConfig | None = None,
    sound_alikes: SoundAlikes | None = None,
    phone_distances: PhoneDistances | None = None,
) -> SoundAlikeOutcome:
    """What the sound-alike source lists, and what it moves, in the column view (M200).

    The configured `[lexicon.sound_alikes]` values with the source switched
    on, unless `settings` replaces them; `sound_alikes` and `phone_distances`
    replace the shipped list and table, so tuning can compare others. No
    learned history, so `context_weight` plays no part.
    """
    if service is None:
        service = PronunciationService(config.phonetics)
    chosen = replace(settings or config.lexicon.sound_alikes, enabled=True)
    alikes = sound_alikes if sound_alikes is not None else config.sound_alikes
    table = phone_distances if phone_distances is not None else config.phone_distances
    view = replace(config.lexicon.chooser, column_view=True)
    on = replace(config.lexicon, chooser=view, sound_alikes=chosen)
    off = replace(config.lexicon, chooser=view, sound_alikes=replace(chosen, enabled=False))
    context = LexiconScoringContext.bounded("", "", "none")
    catalog = config.homophone_catalog
    snapshots = {"empty": _empty_snapshot(), "corpus": _corpus_snapshot(corpus_path, service)}
    indexes = {name: compatible_index(value, (), service.provider.identity) for name, value in snapshots.items()}

    def build(text: str, vocabulary: str, lexicon: object) -> CorrectionCandidates:
        return build_correction_candidates(
            text, snapshot=snapshots[vocabulary], learned=(), context=context,
            pronunciations=prepare_pronunciations(text, service), homophones=catalog,
            config=lexicon,  # type: ignore[arg-type]
            common_words=config.common_words, frequencies=config.word_frequencies,
            stopwords=config.stopwords.words, index=indexes[vocabulary], sound_alikes=alikes,
            casing=config.casing_lexicon, phone_distances=table,
        )

    def target_ids(word: str) -> set[str]:
        return {alikes.target_id(word)} if alikes is not None else set()

    def member(edit: ExpectedAlternative) -> Callable[[CorrectionCandidate], bool]:
        return lambda row: writes_member(row, edit)

    sentences = load_homophones(corpus_path / SOUND_ALIKES_FIXTURE)
    narrow: list[PlaceHit] = []
    wide: list[PlaceHit] = []
    narrow_rows = wide_rows = 0
    spread: dict[int, int] = {}
    per_word: dict[int, int] = {}
    for sentence in sentences:
        for edit in sentence.expected:
            word = sentence.text[edit.start:edit.end]
            alone = ExpectedAlternative(0, len(word), edit.replacement)
            result = build(word, "empty", on)
            narrow_rows += sum(row.kind == "sound_alike" for row in result.candidates)
            place, shown = _column_place(result, 0, len(word), member(alone))
            narrow.append(PlaceHit(
                sentence.case_id, edit.replacement, word, place,
                "" if place else _exclusion_for(result, target_ids(edit.replacement), 0, len(word)), shown,
            ))
        result = build(sentence.text, "empty", on)
        kept = [row.final_span for row in result.candidates if row.kind == "sound_alike"]
        wide_rows += len(kept)
        spread[len(set(kept))] = spread.get(len(set(kept)), 0) + 1
        for span in set(kept):
            per_word[kept.count(span)] = per_word.get(kept.count(span), 0) + 1
        for edit in sentence.expected:
            place, shown = _column_place(result, edit.start, edit.end, member(edit))
            wide.append(PlaceHit(
                sentence.case_id, edit.replacement, sentence.text, place,
                "" if place else _exclusion_for(result, target_ids(edit.replacement), edit.start, edit.end),
                shown,
            ))

    unchanged = load_gate_corpus(corpus_path).unchanged
    noise: list[SoundAlikeNoise] = []
    for vocabulary in ("empty", "corpus"):
        sound = close = with_rows = 0
        for text in unchanged:
            rows = build(text, vocabulary, on).candidates
            added = [row for row in rows if row.score_base == "sound_alike"]
            sound += sum(row.kind == "sound_alike" for row in added)
            close += sum(row.kind == "vocabulary" for row in added)
            with_rows += bool(added)
        noise.append(SoundAlikeNoise(vocabulary, len(unchanged), sound, close, with_rows))

    close_hits: list[PlaceHit] = []
    close_path = corpus_path / VOCABULARY_CLOSE_FILE
    for case in load_mixed(close_path) if close_path.is_file() else ():
        result = build(case.text, "corpus", on)
        for wanted in case.expected:
            entry = snapshots["corpus"].vocabulary_entry(wanted.entry_id)
            written = entry.written if entry is not None else wanted.entry_id
            # The `writes_member` rule: exactly the expected span, written as the entry.
            target = ExpectedAlternative(wanted.start, wanted.end, written)

            def writes_entry(row: CorrectionCandidate, target: ExpectedAlternative = target,
                             entry_id: str = wanted.entry_id) -> bool:
                return row.kind == "vocabulary" and row.source_id == entry_id and writes_member(row, target)

            place, shown = _column_place(result, wanted.start, wanted.end, writes_entry)
            close_hits.append(PlaceHit(
                case.case_id, wanted.entry_id, case.text, place,
                "" if place else _exclusion_for(result, {wanted.entry_id}, wanted.start, wanted.end),
                shown,
            ))

    def displaced(subset: str, cases: Sequence[tuple[str, str, Sequence[tuple[int, int, Callable[[CorrectionCandidate], bool]]]]]) -> Displacement:
        listed_off = listed_on = intended = 0
        lost: list[str] = []
        moved: list[str] = []
        columns = [0, 0]
        labels = [0, 0]
        for case_id, text, wanted in cases:
            before, after = build(text, "corpus", off), build(text, "corpus", on)
            columns[0] += len(before.columns)
            columns[1] += len(after.columns)
            labels[0] += len(before.candidates)
            labels[1] += len(after.candidates)
            for start, end, accept in wanted:
                intended += 1
                first, _ = _column_place(before, start, end, accept)
                second, _ = _column_place(after, start, end, accept)
                listed_off += first is not None
                listed_on += second is not None
                if first is not None and second is None:
                    lost.append(case_id)
                elif first is not None and second is not None and second > first:
                    moved.append(case_id)
        return Displacement(subset, len(cases), intended, listed_off, listed_on, tuple(lost), tuple(moved),
                            (columns[0], columns[1]), (labels[0], labels[1]))

    def entry_rule(entry_id: str) -> Callable[[CorrectionCandidate], bool]:
        return lambda row: row.kind == "vocabulary" and row.source_id == entry_id

    displacement = [displaced(UNCHANGED_FILE, [(f"u{number:03d}", text, ()) for number, text in enumerate(unchanged)])]
    for name in (MIXED_FILE, NEAR_MISS_FILE):
        if (corpus_path / name).is_file():
            displacement.append(displaced(name, [
                (sentence.case_id, sentence.text,
                 [(value.start, value.end, entry_rule(value.entry_id)) for value in sentence.expected])
                for sentence in load_mixed(corpus_path / name)
            ]))
    for name in (HOMOPHONES_FILE, MULTI_HOMOPHONES_FILE):
        if (corpus_path / name).is_file():
            displacement.append(displaced(name, [
                (sentence.case_id, sentence.text,
                 [(value.start, value.end, member(value)) for value in sentence.expected])
                for sentence in load_homophones(corpus_path / name)
            ]))
    # Sized to the deeper of the two caps, so an eight-row narrow column fits.
    depth = max(view.column_max_choices, chosen.narrow_column_max_choices)
    return SoundAlikeOutcome(
        chosen, view.column_max_choices, tuple(narrow), tuple(wide), narrow_rows, wide_rows,
        tuple(spread.get(count, 0) for count in range(max(spread, default=0) + 1)),
        tuple(per_word.get(count, 0) for count in range(1, depth + 1)),
        tuple(noise), tuple(close_hits), tuple(displacement),
    )


def _places(hits: Sequence[PlaceHit]) -> str:
    listed = [hit.place for hit in hits if hit.place is not None]
    places = "  ".join(f"{place}: {listed.count(place)}" for place in sorted(set(listed)))
    return f"{len(listed)} of {len(hits)}  (place {places})" if listed else f"0 of {len(hits)}"


def _print_misses(hits: Sequence[PlaceHit]) -> None:
    for hit in hits:
        if hit.place is None:
            print(f"    {hit.case_id:<8} {hit.wanted:<14} {hit.excluded or 'not built'}  {hit.text!r}")
            if hit.column:
                print(f"             column: {list(hit.column)}")


def _print_sound_alikes(outcome: SoundAlikeOutcome) -> None:
    value = outcome.settings
    print("lexicon sound-alikes (report only); column view, source on, learned history: none")
    print(f"  settings            narrow_max_words={value.narrow_max_words} "
          f"narrow_column_max_choices={value.narrow_column_max_choices} column_max_choices="
          f"{outcome.column_max_choices} wide_max_rows={value.wide_max_rows} "
          f"wide_min_score={value.wide_min_score:.2f} min_score={value.min_score:.2f} weight={value.weight} "
          f"frequency_weight={value.frequency_weight} vocabulary_min_similarity="
          f"{value.vocabulary_min_similarity:.2f}")
    count = len(outcome.narrow)
    print(f"  narrow scope (the wrong word alone)  {count}, vocabulary: empty")
    print(f"    intended listed     {_places(outcome.narrow)}")
    print(f"    sound-alike rows    {outcome.narrow_rows / count if count else 0.0:.2f} each")
    _print_misses(outcome.narrow)
    count = len(outcome.wide)
    print(f"  wide scope (the whole sentence)      {count}, vocabulary: empty")
    print(f"    intended listed     {_places(outcome.wide)}")
    print(f"    sound-alike rows    {outcome.wide_rows / count if count else 0.0:.2f} each")
    print("    words with rows     " + "  ".join(f"{words}: {total}" for words, total in enumerate(outcome.wide_spread)))
    print("    rows per word       " + "  ".join(f"{rows}: {total}"
                                                 for rows, total in enumerate(outcome.rows_per_word, 1)))
    _print_misses(outcome.wide)
    for noise in outcome.noise:
        each = noise.sentences or 1
        print(f"  noise, {UNCHANGED_FILE}, vocabulary: {noise.vocabulary}")
        print(f"    sound-alike rows    {noise.sound_rows} ({noise.sound_rows / each:.2f} each)")
        print(f"    close-vocab rows    {noise.close_rows} ({noise.close_rows / each:.2f} each)")
        print(f"    with either         {noise.with_rows} of {noise.sentences}")
    if outcome.close:
        print(f"  close vocabulary ({VOCABULARY_CLOSE_FILE}), vocabulary: corpus")
        print(f"    expected listed     {_places(outcome.close)}")
        _print_misses(outcome.close)
    print("  displacement, vocabulary: corpus, source off -> on")
    for shift in outcome.displacement:
        each = shift.sentences or 1
        print(f"    {shift.subset:<24}{shift.sentences} sentences  "
              f"columns {shift.columns[0] / each:.2f} -> {shift.columns[1] / each:.2f} each  "
              f"labels {shift.labels[0] / each:.2f} -> {shift.labels[1] / each:.2f} each")
        if shift.intended:
            print(f"      intended listed   {shift.listed_off} -> {shift.listed_on} of {shift.intended}  "
                  f"lost {len(shift.lost)}  moved later {len(shift.moved)}")
            for label, cases in (("lost", shift.lost), ("moved later", shift.moved)):
                if cases:
                    print(f"      {label + ':':<18}{' '.join(cases)}")


def _print_gate(outcome: GateOutcome, limits: LexiconGateConfig) -> None:
    print("lexicon quality gate")
    print(f"  unchanged sentences   {outcome.unchanged_sentences}")
    print(f"  sentences changed     {outcome.changed_sentences}")
    print(
        f"  false-change rate     {outcome.false_change_rate:.4f} "
        f"(limit {limits.max_false_change_rate:.4f})"
    )
    print(f"  mixed sentences       {outcome.mixed_sentences}")
    print(f"  expected replacements {outcome.expected}")
    print(f"  applied replacements  {outcome.applied}")
    print(f"  correct replacements  {outcome.correct}")
    print(
        f"  precision             {outcome.precision:.4f} "
        f"(limit {limits.min_precision:.4f})"
    )
    print(
        f"  recall                {outcome.recall:.4f} "
        f"(limit {limits.min_recall:.4f})"
    )
    if outcome.passed:
        print("  result                pass")
        return
    print("  result                FAIL")
    for failure in outcome.failures:
        print(f"    - {failure}")


def _limits_from(arguments: argparse.Namespace, config: AppConfig) -> LexiconGateConfig:
    shipped = config.lexicon.gate
    return replace(
        shipped,
        max_false_change_rate=(
            shipped.max_false_change_rate
            if arguments.max_false_change is None
            else arguments.max_false_change
        ),
        min_precision=(
            shipped.min_precision
            if arguments.min_precision is None
            else arguments.min_precision
        ),
        min_recall=(
            shipped.min_recall if arguments.min_recall is None else arguments.min_recall
        ),
    )


def main(argv: tuple[str, ...] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--recognition-load", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--lexicon", action="store_true", help="Benchmark the lexicon matcher."
    )
    parser.add_argument(
        "--entries", type=int, default=1000, help="--lexicon vocabulary size."
    )
    parser.add_argument(
        "--learned-entries", type=int, default=1000, help="--lexicon learned size."
    )
    parser.add_argument(
        "--gate", action="store_true", help="Run the M127 quality gate."
    )
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH)
    parser.add_argument("--max-false-change", type=float)
    parser.add_argument("--min-precision", type=float)
    parser.add_argument("--min-recall", type=float)
    parser.add_argument(
        "--chooser",
        action="store_true",
        help="Report where `correct that` lists each corpus replacement (no limits).",
    )
    args = parser.parse_args(argv)

    if args.gate or args.lexicon or args.chooser:
        config = load_config(args.config)
        if args.lexicon:
            print(
                json.dumps(
                    benchmark_lexicon(
                        config,
                        entries=args.entries,
                        learned_entries=args.learned_entries,
                        repeats=args.repeats,
                    ),
                    indent=2,
                )
            )
        if args.chooser:
            service = PronunciationService(config.phonetics)
            _print_chooser(run_chooser(config, args.corpus, service))
            # Both vocabularies, so the sheet's figures (empty) and the
            # review's (corpus vocabulary) can each be reproduced (S12).
            vocabularies: tuple[Literal["empty", "corpus"], ...] = ("empty", "corpus")
            for vocabulary in vocabularies:
                _print_columns(run_column_chooser(config, args.corpus, service, vocabulary=vocabulary))
            if (args.corpus / SOUND_ALIKES_FIXTURE).is_file():
                _print_sound_alikes(run_sound_alike_report(config, args.corpus, service))
        if args.gate:
            limits = _limits_from(args, config)
            outcome, _ = run_gate(config, args.corpus, limits)
            _print_gate(outcome, limits)
            # A failed gate is the signal to ship [lexicon] auto_replace = false,
            # so it must be visible to whatever ran this.
            raise SystemExit(0 if outcome.passed else 1)
        return

    root = Path(__file__).resolve().parents[3]
    text = (root / "README.md").read_text(encoding="utf-8")[:4000]
    stop = threading.Event()
    worker = None
    if args.recognition_load:
        from vosk import KaldiRecognizer, Model, SetLogLevel

        SetLogLevel(-1)
        model = Model(str(root / "models/vosk/vosk-model-small-en-us-0.15"))
        with wave.open(str(root / "tests/fixtures/audio/voice-muffin.wav"), "rb") as recording:
            rate = recording.getframerate()
            pcm = recording.readframes(recording.getnframes())

        def recognize() -> None:
            # Repeat recorded speech without pacing to measure CPU contention,
            # rather than involving a live microphone or changing application state.
            while not stop.is_set():
                recognizer = KaldiRecognizer(model, rate)
                for offset in range(0, len(pcm), 4000):
                    if stop.is_set():
                        return
                    recognizer.AcceptWaveform(pcm[offset:offset + 4000])
                recognizer.FinalResult()

        worker = threading.Thread(target=recognize, daemon=True)
        worker.start()
    try:
        result = {"recognition_load": args.recognition_load,
                  "results": [benchmark(jobs, text, args.repeats) for jobs in args.jobs]}
    finally:
        stop.set()
        if worker is not None:
            worker.join(timeout=10)
    output = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
